"""Exercise the real catalog tools through a checkpointed LangGraph ToolNode."""

import asyncio
import json
import threading
import unittest
from itertools import count
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langsmith import tracing_context

from catalog import CatalogService
from research_agent.services import CatalogRetrievalService, SearchCandidate, SearchResult
from research_agent.state import CatalogAgentState
from research_agent.tools import MAX_TOOL_RESULT_CHARS, build_catalog_tools

from test_services import fixture_catalog, product


class CatalogToolTests(unittest.IsolatedAsyncioTestCase):
    largest_result = 0

    @classmethod
    def setUpClass(cls):
        cls.retrieval = CatalogRetrievalService(CatalogService())

    @classmethod
    def tearDownClass(cls):
        print(f"Largest catalog ToolMessage content observed: {cls.largest_result} characters")

    def setUp(self):
        self.connect(self.retrieval)

    def connect(self, retrieval):
        self.tools = build_catalog_tools(retrieval)
        builder = StateGraph(CatalogAgentState)
        builder.add_node("tools", ToolNode(self.tools))
        builder.add_edge(START, "tools")
        builder.add_edge("tools", END)
        self.graph = builder.compile(checkpointer=InMemorySaver())
        self.config = {"configurable": {"thread_id": self.id()}}
        self.call_ids = count(1)

    async def call(self, name, *, user=None, initial=None, **args):
        call_id = f"test-call-{next(self.call_ids)}"
        messages = [HumanMessage(content=user)] if user is not None else []
        messages.append(AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}]))
        with tracing_context(enabled=False):
            state = await self.graph.ainvoke({**(initial or {}), "messages": messages}, self.config)
        reply = state["messages"][-1]
        self.assertIsInstance(reply, ToolMessage)
        self.assertEqual(reply.tool_call_id, call_id)
        self.assertEqual(reply.name, name)
        self.assertIsInstance(reply.content, str)
        self.assertLessEqual(len(reply.content), MAX_TOOL_RESULT_CHARS)
        type(self).largest_result = max(type(self).largest_result, len(reply.content))
        result = json.loads(reply.content)
        self.assertEqual(reply.status, "error" if result["status"] == "error" else "success")
        return result, state

    def test_model_facing_schemas_contain_only_business_arguments(self):
        expected = {
            "search_products": {"query": ("string", True)},
            "get_product_details": {"product_id": ("string", True)},
            "add_to_shortlist": {"product_id": ("string", True), "quantity": ("integer", True)},
            "get_shortlist": {"offset": ("integer", False)},
        }
        self.assertEqual(len(self.tools), 4)
        for bound_tool in self.tools:
            with self.subTest(tool=bound_tool.name):
                schema = bound_tool.tool_call_schema.model_json_schema()
                model_args = {
                    key: (details["type"], key in schema.get("required", []))
                    for key, details in schema["properties"].items()
                }
                self.assertEqual(model_args, expected[bound_tool.name])

    async def test_auto_selection_and_leading_zero_id(self):
        reply, state = await self.call("search_products", query="Gate Valve 50mm")
        self.assertEqual(reply["status"], "selected")
        self.assertEqual(reply["confidence"], "high")
        self.assertGreaterEqual(reply["candidates"][0]["score"], 0.55)
        self.assertNotIn("semantic_similarity", reply["candidates"][0])
        self.assertEqual(state["selected_product"]["id"], "P-0061")
        self.assertEqual(state["offered_ids"], ["P-0061"])
        self.assertIsNone(state["pending_clarification"])

        reply, state = await self.call("search_products", query="0090012")
        self.assertEqual(reply["candidates"][0]["id"], "0090012")
        self.assertEqual(reply["candidates"][0]["score"], 1.0)
        self.assertEqual(state["offered_ids"], ["0090012"])

    async def test_ambiguous_search_clears_selection_and_stores_visible_question(self):
        await self.call("search_products", query="P-0001")
        reply, state = await self.call("search_products", query="valve")
        self.assertEqual(reply["status"], "needs_clarification")
        self.assertEqual(reply["confidence"], "uncertain")
        self.assertEqual([item["option"] for item in reply["candidates"]], [1])
        self.assertEqual(state["offered_ids"], [item["id"] for item in reply["candidates"]])
        self.assertEqual(state["pending_clarification"], reply["question"])
        self.assertIsNone(state["selected_product"])

    async def test_duplicate_sku_and_numbered_clarification(self):
        reply, state = await self.call("search_products", query="sw-2g-13a", user="Find sw-2g-13a")
        self.assertEqual(reply["status"], "needs_clarification")
        self.assertIn("SKU", reply["question"])
        self.assertEqual({item["id"] for item in reply["candidates"]}, {"P-0030", "P-0031"})
        chosen = reply["candidates"][1]["id"]
        self.assertEqual(state["offered_ids"][1], chosen)

        details, state = await self.call("get_product_details", user=" 2 ", product_id=chosen)
        self.assertEqual(details["status"], "ok")
        self.assertEqual(details["id"], chosen)
        self.assertEqual(state["selected_product"]["id"], chosen)
        self.assertEqual(state["offered_ids"], [chosen])
        self.assertIsNone(state["pending_clarification"])

    async def test_exact_id_clarification_then_reducer_backed_add(self):
        result, _ = await self.call("search_products", query="sw-2g-13a")
        chosen = result["candidates"][0]["id"]
        reply, state = await self.call("get_product_details", user=chosen, product_id=chosen)
        self.assertEqual(reply["id"], chosen)
        self.assertEqual(state["offered_ids"], [chosen])
        added, state = await self.call("add_to_shortlist", product_id=chosen, quantity=2)
        self.assertEqual(added["status"], "added")
        self.assertEqual(state["shortlist"][0]["quantity"], 2)

    async def test_mismatched_unoffered_and_same_turn_choices_are_rejected(self):
        result, initial = await self.call("search_products", query="sw-2g-13a", user="1")
        first, second = (item["id"] for item in result["candidates"])
        for user, product_id in ((None, first), ("1", second), ("3", first), ("P-0001", "P-0001"), ("wrong", first)):
            with self.subTest(user=user, product_id=product_id):
                reply, state = await self.call("get_product_details", user=user, product_id=product_id)
                self.assertEqual(reply["code"], "invalid_choice")
                self.assertEqual(state["offered_ids"], initial["offered_ids"])
                self.assertEqual(state["pending_clarification"], initial["pending_clarification"])
                self.assertIsNone(state["selected_product"])

    async def test_no_results_clear_offers_and_selection_without_echoing_query(self):
        for previous in ("0090012", "sw-2g-13a"):
            with self.subTest(previous=previous):
                await self.call("search_products", query=previous)
                query = '"🧐\\\n' * 800
                reply, state = await self.call("search_products", query=query)
                self.assertEqual(reply["status"], "no_results")
                self.assertEqual(reply["candidates"], [])
                self.assertNotIn(query, reply["message"])
                self.assertIsNone(state["selected_product"])
                self.assertIsNone(state["pending_clarification"])
                self.assertEqual(state["offered_ids"], [])

    async def test_clarification_returns_at_most_five_numbered_candidates(self):
        self.connect(CatalogRetrievalService(fixture_catalog(*(
            product(f"{index:04d}", "Atlas Valve", "AV-01") for index in range(7, 0, -1)
        ))))
        reply, state = await self.call("search_products", query="Atlas Valve")
        self.assertEqual(reply["status"], "needs_clarification")
        self.assertEqual([choice["option"] for choice in reply["candidates"]], [1, 2, 3, 4, 5])
        self.assertEqual(state["offered_ids"], [choice["id"] for choice in reply["candidates"]])

    async def test_shortened_search_labels_question_and_removed_options_match_state(self):
        candidates = tuple(
            SearchCandidate(f"long-id-{index}-" + "x" * 130, 'Long 🧪 "label" ' * 70, "🧪" * 80, "Fixture", 0.65)
            for index in range(5)
        )
        fixture = SearchResult("needs_clarification", candidates, "Very long question. " * 300, margin=0.0)
        with patch.object(self.retrieval, "search_async", new=AsyncMock(return_value=fixture)):
            reply, state = await self.call("search_products", query="fixture query")
        self.assertTrue(reply["options_truncated"])
        self.assertTrue(reply["question_shortened"])
        self.assertIn("option number", reply["question"])
        self.assertEqual(state["pending_clarification"], reply["question"])
        self.assertGreater(len(reply["candidates"]), 0)
        self.assertLess(len(reply["candidates"]), 5)
        ids = [choice["id"] for choice in reply["candidates"]]
        self.assertEqual(state["offered_ids"], ids)
        self.assertEqual(ids, [hit.id for hit in candidates[:len(ids)]])
        self.assertTrue(all(choice["name_truncated"] and choice["code_truncated"] for choice in reply["candidates"]))

    async def test_impossible_response_does_not_authorize_undisplayed_id(self):
        long_id = "Z" * 2_100
        self.connect(CatalogRetrievalService(fixture_catalog(
            product("0001", "Atlas Valve", "AV-01"), product(long_id, "Pincer Clamp", "PC-02"),
        )))
        await self.call("search_products", query="0001")
        reply, state = await self.call("search_products", query=long_id)
        self.assertEqual(reply["code"], "response_too_large")
        self.assertEqual(state["selected_product"]["id"], "0001")
        self.assertEqual(state["offered_ids"], ["0001"])

    async def test_details_return_null_fields_and_shorten_gate_valve_description(self):
        reply, state = await self.call("get_product_details", product_id="0090012")
        self.assertEqual(reply["id"], "0090012")
        self.assertIsNone(reply["price"])
        self.assertEqual(reply["currency"], "MYR")
        self.assertNotIn("selected_product", state)
        reply, _ = await self.call("get_product_details", product_id="P-0008")
        self.assertIsNone(reply["stock"])

        full_row = self.retrieval.get_product("P-0061")
        reply, _ = await self.call("get_product_details", product_id="P-0061")
        for field in ("id", "name", "code", "price", "currency", "stock", "uom"):
            with self.subTest(field=field):
                self.assertEqual(reply[field], full_row[field])
        self.assertTrue(reply["description_truncated"])
        self.assertTrue(reply["description"].endswith("..."))
        self.assertTrue(full_row["description"].startswith(reply["description"][:-3]))

        reply, _ = await self.call("get_product_details", product_id="90012")
        self.assertEqual(reply["code"], "product_not_found")

    async def test_detail_lookup_preserves_its_own_selection_and_clears_unrelated_selection(self):
        await self.call("search_products", query="P-0001")
        _, state = await self.call("get_product_details", product_id="P-0001")
        self.assertEqual(state["offered_ids"], ["P-0001"])
        self.assertEqual(state["selected_product"]["id"], "P-0001")
        _, state = await self.call("get_product_details", product_id="P-0002")
        self.assertEqual(state["offered_ids"], [])
        self.assertIsNone(state["selected_product"])
        for product_id in ("P-0001", "P-0002"):
            reply, state = await self.call("add_to_shortlist", product_id=product_id, quantity=1)
            self.assertEqual(reply["code"], "unauthorized_product")
            self.assertEqual(state["shortlist"], [])

    async def test_repeated_updates_sum_quantities_and_other_rows_append(self):
        await self.call("search_products", query="P-0001")
        for quantity in (2, 3):
            reply, state = await self.call("add_to_shortlist", product_id="P-0001", quantity=quantity)
            self.assertEqual(reply["quantity_added"], quantity)
        self.assertEqual(state["shortlist"][0]["quantity"], 5)
        await self.call("search_products", query="0090012")
        _, state = await self.call("add_to_shortlist", product_id="0090012", quantity=4)
        self.assertEqual([item["id"] for item in state["shortlist"]], ["P-0001", "0090012"])
        self.assertIsNone(state["shortlist"][1]["unit_price"])
        reply, _ = await self.call("get_shortlist")
        self.assertEqual(reply["known_subtotals"], {"MYR": "9.25"})
        self.assertFalse(reply["total_complete"])
        self.assertEqual(reply["unpriced_lines"], 1)
        self.assertEqual(reply["total_quantity"], 9)

    async def test_invalid_quantities_and_product_ids_preserve_existing_shortlist(self):
        await self.call("search_products", query="P-0001")
        _, initial = await self.call("add_to_shortlist", product_id="P-0001", quantity=2)
        for quantity in (0, -2, 0.5, 2.0, True, "2", "unexpected input " * 500):
            with self.subTest(quantity=repr(quantity)[:32]):
                reply, state = await self.call("add_to_shortlist", product_id="P-0001", quantity=quantity)
                self.assertEqual(reply["code"], "invalid_quantity")
                self.assertEqual(state["shortlist"], initial["shortlist"])

        for product_id, code in (("P-0002", "unauthorized_product"), ("P-9999", "product_not_found")):
            with self.subTest(product_id=product_id):
                reply, state = await self.call("add_to_shortlist", product_id=product_id, quantity=1)
                self.assertEqual(reply["code"], code)
                self.assertEqual(state["shortlist"], initial["shortlist"])

        await self.call("search_products", query="sw-2g-13a")
        reply, state = await self.call("add_to_shortlist", product_id="P-0030", quantity=1)
        self.assertEqual(reply["code"], "clarification_required")
        self.assertEqual(state["shortlist"], initial["shortlist"])

    async def test_shortlist_totals_and_empty_result_require_no_catalog_access(self):
        rows = [
            {"id": "0001", "name": "One", "unit_price": 0.1, "currency": "MYR", "quantity": 3},
            {"id": "0002", "name": "Two", "unit_price": 0.2, "currency": "MYR", "quantity": 1},
            {"id": "0003", "name": "Three", "unit_price": 0.7, "currency": "USD", "quantity": 2},
        ]
        with (
            patch.object(self.retrieval, "get_product", side_effect=AssertionError("catalog lookup")),
            patch.object(self.retrieval, "search", side_effect=AssertionError("catalog search")),
        ):
            reply, _ = await self.call("get_shortlist")
            self.assertEqual(reply["status"], "ok")
            self.assertEqual(reply["items"], [])
            self.assertEqual(reply["known_subtotals"], {})
            self.assertEqual(reply["total_quantity"], 0)
            self.assertIsNone(reply["next_offset"])
            self.assertTrue(reply["total_complete"])
            reply, _ = await self.call("get_shortlist", initial={"shortlist": rows})
        self.assertEqual(reply["items"], rows)
        self.assertEqual(reply["known_subtotals"], {"MYR": "0.50", "USD": "1.40"})
        self.assertEqual(reply["line_count"], 3)
        self.assertEqual(reply["total_quantity"], 6)

    async def test_large_shortlist_paginates_complete_rows_and_full_totals(self):
        rows = [
            {"id": f"{i:04d}", "name": 'Long 🧪 "name" ' * 40, "unit_price": 0.1, "currency": "MYR", "quantity": 2}
            for i in range(40)
        ]
        reply, _ = await self.call("get_shortlist", initial={"shortlist": rows})
        seen = []
        while True:
            self.assertEqual(reply["line_count"], 40)
            self.assertEqual(reply["total_quantity"], 80)
            self.assertEqual(reply["known_subtotals"], {"MYR": "8.00"})
            self.assertTrue(reply["items"])
            for entry in reply["items"]:
                self.assertEqual((entry["quantity"], entry["unit_price"], entry["currency"]), (2, 0.1, "MYR"))
                self.assertTrue(entry["name_truncated"])
                seen.append(entry["id"])
            if reply["next_offset"] is None:
                break
            self.assertEqual(reply["next_offset"], len(seen))
            reply, _ = await self.call("get_shortlist", offset=reply["next_offset"])
        self.assertEqual(seen, [item["id"] for item in rows])

    async def test_invalid_offsets_and_oversized_bad_arguments_are_bounded(self):
        for offset in (-1, 1, True, 0.25, "0"):
            reply, state = await self.call("get_shortlist", offset=offset)
            self.assertEqual(reply["code"], "invalid_offset")
            self.assertEqual(state["shortlist"], [])
        reply, _ = await self.call("search_products", query={"malformed": "Z" * 5_000})
        self.assertEqual(reply["code"], "invalid_arguments")

    async def test_search_tool_runs_real_retrieval_off_event_loop(self):
        loop = asyncio.get_running_loop()
        event_loop_thread = threading.get_ident()
        started = asyncio.Event()
        release = threading.Event()
        search_threads = []

        class ObservedRetrieval(CatalogRetrievalService):
            def search(self, query, *, category=None):
                search_threads.append(threading.get_ident())
                loop.call_soon_threadsafe(started.set)
                if not release.wait(timeout=5):
                    raise AssertionError("The event loop could not release retrieval.")
                return super().search(query, category=category)

        self.connect(ObservedRetrieval(fixture_catalog(product("0001", "Atlas Valve", "AV-01"))))
        task = asyncio.create_task(self.call("search_products", query="Atlas Valve"))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            still_running = not task.done()
        finally:
            release.set()
            result, _ = await task
        self.assertTrue(still_running)
        self.assertEqual(len(search_threads), 1)
        self.assertNotEqual(search_threads[0], event_loop_thread)
        self.assertEqual(result["status"], "selected")
