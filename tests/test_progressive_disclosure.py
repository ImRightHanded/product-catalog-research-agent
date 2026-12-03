"""Offline checks for the catalog summary and opt-in category details."""

import json
import unittest
from collections import Counter
from copy import deepcopy

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langsmith import tracing_context

from catalog import CatalogService
from research_agent.agent import SYSTEM_PROMPT, build_agent, catalog_summary
from research_agent.services import CatalogRetrievalService
from research_agent.state import CatalogAgentState
from research_agent.tools import MAX_TOOL_RESULT_CHARS, build_catalog_tools, build_category_info_tool
from test_agent import ScriptedModel, call
from test_services import fixture_catalog, product


def tool_graph(retrieval):
    builder = StateGraph(CatalogAgentState)
    builder.add_node("tools", ToolNode((*build_catalog_tools(retrieval), build_category_info_tool(retrieval))))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    return builder.compile()


class ProgressiveDisclosureTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = CatalogService()
        cls.retrieval = CatalogRetrievalService(cls.catalog)
        cls.graph = tool_graph(cls.retrieval)

    async def category(self, name, *, graph=None, state=None, **arguments):
        graph = self.graph if graph is None else graph
        with tracing_context(enabled=False):
            result = await graph.ainvoke({
                **(state or {}), "messages": [call("load_category_info", "category", category=name, **arguments)],
            })
        message = result["messages"][-1]
        self.assertIsInstance(message, ToolMessage)
        self.assertEqual(message.tool_call_id, "category")
        self.assertLessEqual(len(message.content), MAX_TOOL_RESULT_CHARS)
        return json.loads(message.content), result

    async def test_catalog_summary_is_accurate_and_only_in_system_context(self):
        rows = self.catalog.all_products()
        summary = catalog_summary(self.retrieval)
        counts = Counter(row["category"] for row in rows)
        self.assertEqual(self.retrieval.category_counts(), counts)
        self.assertIn(f"{len(rows)} products across {len(counts)} categories", summary)
        for name, count in sorted(counts.items()):
            self.assertIn(f"{name} ({count})", summary)
        self.assertIn("load_category_info", summary)
        self.assertLess(len(summary), 1000)
        for field in ("id", "name", "code", "description"):
            for value in {row[field] for row in rows if len(row[field]) > 5}:
                self.assertNotIn(value, summary)

        model = ScriptedModel(responses=[AIMessage(content="The catalog has ten categories."), AIMessage(content="There are 63 products.")])
        agent = build_agent(model, retrieval=self.retrieval)
        config = {"configurable": {"thread_id": "category-summary"}}
        with tracing_context(enabled=False):
            await agent.ainvoke({"messages": [("user", "What product categories are available?")]}, config)
            state = await agent.ainvoke({"messages": [("user", "How many products?")]}, config)
        for request in model.requests:
            self.assertEqual(request[0].content, f"{SYSTEM_PROMPT}\n\n{summary}")
            self.assertEqual(sum(message.type == "system" for message in request), 1)
        self.assertFalse(any(isinstance(message, ToolMessage) for message in state["messages"]))
        self.assertFalse(any(message.type == "system" for message in state["messages"]))

    async def test_exact_categories_stay_distinct_and_keep_null_data(self):
        original = deepcopy(self.catalog.all_products())
        for category in ("Hand Tools", "Electrical", "Electricals", "Fasteners"):
            with self.subTest(category=category):
                response, _ = await self.category(category.lower())
                rows = [row for row in original if row["category"] == category]
                fields = ("id", "name", "code", "price", "currency", "stock", "uom")
                self.assertEqual(response["category"], category)
                self.assertEqual(response["product_count"], len(rows))
                self.assertEqual(response["products"], [{field: row[field] for field in fields} for row in rows])
                self.assertIsNone(response["next_offset"])
        self.assertEqual(self.catalog.all_products(), original)

    async def test_unknown_categories_and_invalid_offsets(self):
        response, _ = await self.category("Unlisted department")
        self.assertEqual(response["code"], "unknown_category")
        self.assertEqual(response["available_categories"], self.catalog.list_categories())
        for offset, code in ((-1, "invalid_offset"), (999, "invalid_offset"), ("1", "invalid_arguments")):
            with self.subTest(offset=offset):
                response, _ = await self.category("Hand Tools", offset=offset)
                self.assertEqual(response["code"], code)

    async def test_pagination_exposes_every_product_in_order(self):
        rows = [product(f"X-{n:04}", "Long 🔧 name " * 75, f"SKU-{n}-" + "λ" * 160) for n in range(18)]
        catalog = fixture_catalog(*rows)
        graph = tool_graph(CatalogRetrievalService(catalog))
        category = rows[0]["category"]
        seen = []
        offset = 0
        for page in range(len(rows)):
            reply, _ = await self.category(category, graph=graph, offset=offset)
            self.assertEqual(reply["product_count"], len(rows))
            self.assertEqual(reply["offset"], offset)
            self.assertTrue(reply["products"])
            self.assertTrue(all(item["name_truncated"] and item["code_truncated"] for item in reply["products"]))
            seen.extend(item["id"] for item in reply["products"])
            offset = reply["next_offset"]
            if offset is None:
                break
            self.assertEqual(offset, len(seen))
        self.assertGreater(page, 0)
        self.assertIsNone(offset)
        self.assertEqual(seen, [row["id"] for row in rows])
        self.assertEqual(catalog.all_products(), rows)

    async def test_category_does_not_modify_state_or_authorize_listed_products(self):
        initial = {
            "selected_product": {
                "id": "P-0001", "name": "Hex Bolt M12 x 50mm", "code": "FST-HB-M12X50",
                "price": 1.85, "currency": "MYR", "stock": 420,
            },
            "offered_ids": ["P-0001"], "pending_clarification": None,
            "shortlist": [{
                "id": "P-0001", "name": "Hex Bolt M12 x 50mm", "unit_price": 1.85,
                "currency": "MYR", "quantity": 2,
            }],
        }
        reply, state = await self.category("Electricals", state=initial)
        self.assertEqual({key: state[key] for key in initial}, initial)
        with tracing_context(enabled=False):
            result = await self.graph.ainvoke({
                **initial, "messages": [call("add_to_shortlist", "attempt", product_id=reply["products"][0]["id"], quantity=1)],
            })
        self.assertEqual(json.loads(result["messages"][-1].content)["code"], "unauthorized_product")
        self.assertEqual(result["shortlist"], initial["shortlist"])

        pending = {"selected_product": None, "offered_ids": ["P-0030", "P-0031"], "pending_clarification": "Which socket?"}
        _, state = await self.category("Hand Tools", state=pending)
        self.assertEqual({key: state[key] for key in pending}, pending)
