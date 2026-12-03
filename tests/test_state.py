"""Unit and offline integration tests for the catalog conversation state."""

import unittest
from copy import deepcopy
from typing import Annotated

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import InjectedState, ToolRuntime, tool
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from langsmith import tracing_context

from research_agent.state import MAX_SHORTLIST_QUANTITY, CatalogAgentState, ShortlistItem, add_shortlist_items


def item(product_id="0090012", quantity=1, unit_price=None) -> ShortlistItem:
    return {
        "id": product_id,
        "name": f"Product {product_id}",
        "unit_price": unit_price,
        "currency": "MYR",
        "quantity": quantity,
    }


class ShortlistReducerTests(unittest.TestCase):
    def test_add_one_to_empty_list_or_uninitialized_state(self):
        for existing in ([], None):
            with self.subTest(existing=existing):
                self.assertEqual(add_shortlist_items(existing, [item()]), [item()])

    def test_add_multiple_products_and_preserve_existing_order(self):
        existing = [item("P-0007"), item("P-0003")]
        update = [item("P-0003", 2), item("P-0001"), item("P-0002")]
        self.assertEqual(
            add_shortlist_items(existing, update),
            [item("P-0007"), item("P-0003", 3), item("P-0001"), item("P-0002")],
        )

    def test_two_additions_and_repeated_ids_inside_one_update(self):
        first = add_shortlist_items([], [item(quantity=2)])
        second = add_shortlist_items(first, [item(quantity=3)])
        self.assertEqual(second, [item(quantity=5)])
        self.assertEqual(
            add_shortlist_items(second, [item(quantity=4), item(quantity=6)]),
            [item(quantity=15)],
        )

    def test_ids_are_exact_and_unknown_price_is_preserved(self):
        first = item("0090012", 1)
        result = add_shortlist_items(
            [first, item("90012", 2, 10)],
            [item("0090012", 5, 8), item("P-0001"), item("p-0001")],
        )
        self.assertEqual(result, [item("0090012", 6), item("90012", 2, 10), item("P-0001"), item("p-0001")])
        self.assertIsNone(result[0]["unit_price"])

    def test_reducer_rejects_oversized_values_and_overflow_without_changing_input(self):
        original = [item(quantity=MAX_SHORTLIST_QUANTITY)]
        with self.assertRaises(ValueError):
            add_shortlist_items([], [item(quantity=MAX_SHORTLIST_QUANTITY + 1)])
        with self.assertRaises(ValueError):
            add_shortlist_items(original, [item(quantity=1)])
        self.assertEqual(original, [item(quantity=MAX_SHORTLIST_QUANTITY)])

    def test_replace_and_clear_shortlist(self):
        previous = [item(quantity=5)]
        replacement = [{"op": "replace", "items": [item("P-0007", 3), item("P-0007", 2)]}]
        self.assertEqual(add_shortlist_items(previous, replacement), [item("P-0007", 5)])
        self.assertEqual(add_shortlist_items(previous, [{"op": "replace", "items": []}]), [])
        self.assertEqual(add_shortlist_items(None, replacement), [item("P-0007", 5)])

    def test_empty_updates(self):
        for update in ([], None):
            with self.subTest(update=update):
                self.assertEqual(add_shortlist_items([item()], update), [item()])
                self.assertEqual(add_shortlist_items(None, update), [])

    def test_existing_and_incoming_rows_remain_detached(self):
        previous = [item()]
        update = [item(quantity=3), item("P-0007")]
        original_previous, original_update = deepcopy((previous, update))

        result = add_shortlist_items(previous, update)
        result[0]["quantity"] = 999
        result[1]["name"] = "changed"
        self.assertEqual(previous, original_previous)
        self.assertEqual(update, original_update)

        replace = [{"op": "replace", "items": [item("P-0007")]}]
        original_replace = deepcopy(replace)
        add_shortlist_items(previous, replace)[0]["quantity"] = 999
        self.assertEqual(replace, original_replace)

        add_shortlist_items(previous, [])[0]["quantity"] = 999
        self.assertEqual(previous, original_previous)

    def test_malformed_updates_raise_without_changing_state(self):
        previous = [item(quantity=2)]
        bad_updates = (
            {"op": "replace", "items": []},
            [{"op": "replace"}],
            [{"op": "replace", "items": "wrong type"}],
            [{"op": "clear", "items": []}],
            [{"op": "replace", "items": []}, item()],
            [item(), {"op": "replace", "items": []}],
            [{"op": "replace", "items": [item(quantity=0)]}],
            [{"id": "P-0001"}],
            [item(90012)],
            [item("")],
            [item(unit_price=True)],
            [item(unit_price=float("nan"))],
            *([item(), item(quantity=q)] for q in (0, -1, True, 1.5, "2")),
        )
        for update in bad_updates:
            with self.subTest(update=update):
                with self.assertRaises(ValueError):
                    add_shortlist_items(previous, update)
                self.assertEqual(previous, [item(quantity=2)])


class ShortlistGraphTests(unittest.TestCase):
    def test_langgraph_applies_command_deltas_and_replace(self):
        def add_more(_state):
            return Command(update={"shortlist": [item(quantity=3)]})

        builder = StateGraph(CatalogAgentState)
        builder.add_node("add_more", add_more)
        builder.add_edge(START, "add_more")
        builder.add_edge("add_more", END)
        graph = builder.compile(checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "shortlist-test"}}

        with tracing_context(enabled=False):
            result = graph.invoke({"messages": [("user", "Test")], "shortlist": [item(quantity=2)]}, config)
            self.assertEqual(result["shortlist"], [item(quantity=5)])

            graph.update_state(config, {"shortlist": [{"op": "replace", "items": [item("P-0007")]}]})
            self.assertEqual(graph.get_state(config).values["shortlist"], [item("P-0007")])

            graph.update_state(config, {"shortlist": [{"op": "replace", "items": []}]})
            self.assertEqual(graph.get_state(config).values["shortlist"], [])


class FrameworkSmokeTests(unittest.IsolatedAsyncioTestCase):
    async def test_offline_agent_invokes_middleware_and_injects_runtime_and_state(self):
        observed = []

        @tool
        async def state_probe(
            shortlist: Annotated[list[ShortlistItem], InjectedState("shortlist")],
            runtime: ToolRuntime,
        ) -> Command:
            """Probe state injection and command updates in the offline test."""
            observed.append((shortlist, runtime.tool_call_id))
            self.assertNotIn("selected_product", runtime.state)
            return Command(update={
                "shortlist": [item(quantity=2)],
                "messages": [ToolMessage(content="probe complete", tool_call_id=runtime.tool_call_id)],
            })

        class ScriptedChatModel(FakeMessagesListChatModel):
            def bind_tools(self, tools, **kwargs):
                return self

        class ProbeMiddleware(AgentMiddleware):
            async def awrap_model_call(self, request, handler):
                observed.append("model")
                return await handler(request)

            async def awrap_tool_call(self, request, handler):
                observed.append("tool")
                return await handler(request)

        call = AIMessage(content="", tool_calls=[{"name": "state_probe", "args": {}, "id": "probe-1"}])
        model = ScriptedChatModel(responses=[call, AIMessage(content="offline success")])
        with tracing_context(enabled=False):
            agent = create_agent(
                model,
                tools=[state_probe],
                state_schema=CatalogAgentState,
                middleware=[ProbeMiddleware()],
                checkpointer=InMemorySaver(),
            )
            result = await agent.ainvoke(
                {"messages": [{"role": "user", "content": "ping"}]},
                {"configurable": {"thread_id": "offline-smoke"}},
            )

        self.assertEqual(state_probe.tool_call_schema.model_json_schema()["properties"], {})
        self.assertEqual(observed, ["model", "tool", ([], "probe-1"), "model"])
        self.assertEqual(result["shortlist"], [item(quantity=2)])
        self.assertEqual([message.type for message in result["messages"]], ["human", "ai", "tool", "ai"])
        self.assertEqual(result["messages"][-1].content, "offline success")
