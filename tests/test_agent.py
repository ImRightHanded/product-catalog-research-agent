"""Exercise the real catalog agent and CLI without external model calls."""

import asyncio
import io
import json
import os
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from typing import Any
from unittest.mock import patch

import httpx
from groq import AuthenticationError, InternalServerError, NotFoundError
from langchain.tools import ToolRuntime, tool
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.types import Command
from langsmith import tracing_context
from pydantic import Field

import main
from catalog import CatalogService
from research_agent.agent import SYSTEM_PROMPT, build_agent
from research_agent.services import CatalogRetrievalService
from research_agent.state import MAX_SHORTLIST_QUANTITY
from research_agent.tools import MAX_TOOL_RESULT_CHARS, build_catalog_tools
from test_services import fixture_catalog, product


def call(name, call_id, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


class ScriptedModel(FakeMessagesListChatModel):
    requests: list[list[BaseMessage]] = Field(default_factory=list)
    bindings: list[dict[str, Any]] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.bindings.append(kwargs)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if len(self.requests) >= len(self.responses):
            raise AssertionError("The agent made an unexpected model call.")
        self.requests.append(messages)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class AgentTests(unittest.IsolatedAsyncioTestCase):
    def start(self, *responses, retrieval=None):
        model = ScriptedModel(responses=[AIMessage(content=r) if isinstance(r, str) else r for r in responses])
        return build_agent(model, retrieval=retrieval), model

    async def turn(self, agent, text, thread_id="catalog-session"):
        with tracing_context(enabled=False):
            state = await agent.ainvoke(
                {"messages": [{"role": "user", "content": text}]},
                {"configurable": {"thread_id": thread_id}},
            )
        self.assertIsInstance(state["messages"][-1], AIMessage)
        call_ids = {tc["id"] for msg in state["messages"] if isinstance(msg, AIMessage) for tc in msg.tool_calls}
        for message in state["messages"]:
            if isinstance(message, ToolMessage):
                self.assertIn(message.tool_call_id, call_ids)
                self.assertLessEqual(len(message.content), MAX_TOOL_RESULT_CHARS)
                self.assertIsInstance(json.loads(message.content), dict)
        return state

    def reply(self, state, call_id):
        return next(json.loads(m.content) for m in state["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == call_id)

    async def test_selected_sku_reaches_model_with_explicit_no_confirmation_policy(self):
        agent, model = self.start(
            call("search_products", "exact-sku", query="FST-HB-M12X50"),
            "Selected Hex Bolt M12 x 50mm (P-0001).",
        )
        state = await self.turn(agent, "Find FST-HB-M12X50")
        payload = self.reply(state, "exact-sku")
        self.assertEqual(payload["status"], "selected")
        self.assertEqual(payload["candidates"][0]["score"], 0.6684)
        self.assertEqual(state["selected_product"]["id"], "P-0001")
        self.assertIsNone(state["pending_clarification"])

        self.assertEqual(len(model.requests), 2)
        post_search_request = model.requests[-1]
        self.assertEqual(post_search_request[-1].tool_call_id, "exact-sku")
        prompt = post_search_request[0].content
        self.assertIn("If search_products returns selected, the product is already selected.", prompt)
        self.assertIn("Do not ask them to choose or confirm it.", prompt)
        self.assertIn("Only needs_clarification calls for numbered options", prompt)

    async def test_duplicate_sku_short_circuits_then_new_user_reply_reaches_model(self):
        agent, model = self.start(
            call("search_products", "search", query="SW-2G-13A"),
            "The catalog is ready for your choice.",
            call("get_product_details", "choose", product_id="P-0031"),
            "Selected Switched Socket 2 Gang 13A Metal Clad. Price MYR 19.80.",
        )
        state = await self.turn(agent, "Find SKU SW-2G-13A")
        search = self.reply(state, "search")
        self.assertEqual(search["status"], "needs_clarification")
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(model.requests[0][0].content.split("\n\n", 1)[0], SYSTEM_PROMPT)
        self.assertIs(model.bindings[0]["parallel_tool_calls"], False)
        self.assertIs(model.bindings[0]["strict"], False)
        self.assertIsNone(state["selected_product"])
        self.assertEqual(state["offered_ids"], ["P-0030", "P-0031"])
        self.assertEqual(state["pending_clarification"], search["question"])
        self.assertEqual(state["messages"][-1].content, "\n".join([
            "1. Switched Socket 2 Gang 13A (SKU SW-2G-13A, ID P-0030)",
            "2. Switched Socket 2 Gang 13A Metal Clad (SKU sw-2g-13a, ID P-0031)",
            "", search["question"],
        ]))

        state = await self.turn(agent, "I'm checking the options.")
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(state["messages"][-1].content, "The catalog is ready for your choice.")
        self.assertEqual(state["pending_clarification"], search["question"])

        state = await self.turn(agent, "2")
        self.assertEqual(len(model.requests), 4)
        self.assertEqual(self.reply(state, "choose")["id"], "P-0031")
        self.assertEqual(state["selected_product"]["id"], "P-0031")
        self.assertEqual(state["offered_ids"], ["P-0031"])
        self.assertIsNone(state["pending_clarification"])

    async def test_new_search_supersedes_pending_clarification(self):
        agent, model = self.start(
            call("search_products", "ambiguous", query="SW-2G-13A"),
            call("search_products", "replacement", query="P-0001"), "Found Hex Bolt M12 x 50mm.",
        )
        await self.turn(agent, "Find SW-2G-13A")
        state = await self.turn(agent, "New search for P-0001")
        self.assertEqual(len(model.requests), 3)
        self.assertEqual(state["selected_product"]["id"], "P-0001")
        self.assertEqual(state["offered_ids"], ["P-0001"])
        self.assertIsNone(state["pending_clarification"])
        self.assertEqual(state["messages"][-1].content, "Found Hex Bolt M12 x 50mm.")

    async def test_mistaken_search_after_numbered_reply_resolves_the_actual_choice(self):
        agent, _ = self.start(
            call("search_products", "sockets", query="SW-2G-13A"),
            call("search_products", "wrong-route", query="P-0001"), "Selected the offered socket.",
            call("add_to_shortlist", "wrong-add", product_id="P-0001", quantity=2), "The bolt was not authorized.",
        )
        await self.turn(agent, "Find SW-2G-13A.")
        state = await self.turn(agent, "2")
        self.assertEqual(self.reply(state, "wrong-route")["id"], "P-0031")
        routed = next(tc for msg in state["messages"] if isinstance(msg, AIMessage) for tc in msg.tool_calls if tc["id"] == "wrong-route")
        self.assertEqual((routed["name"], routed["args"]), ("get_product_details", {"product_id": "P-0031"}))
        self.assertEqual(state["selected_product"]["id"], "P-0031")
        self.assertIsNone(state["pending_clarification"])
        state = await self.turn(agent, "Add two.")
        self.assertEqual(self.reply(state, "wrong-add")["code"], "unauthorized_product")
        self.assertEqual(state["shortlist"], [])

    async def test_invalid_and_ungrounded_pending_replies_keep_the_original_offers(self):
        agent, model = self.start(
            call("search_products", "sockets", query="SW-2G-13A"),
            call("search_products", "ungrounded", query="P-0001"),
        )
        first = await self.turn(agent, "Find SW-2G-13A.")
        for reply in ("3", "P-0001", "0090012", "option 99", "I need a cable"):
            with self.subTest(reply=reply):
                state = await self.turn(agent, reply)
                self.assertIsNone(state["selected_product"])
                self.assertEqual(state["offered_ids"], first["offered_ids"])
                self.assertEqual(state["pending_clarification"], first["pending_clarification"])
                self.assertTrue(state["messages"][-1].text.endswith(first["pending_clarification"]))
        self.assertEqual(len(model.requests), 2)

    async def test_exact_offer_with_leading_zeroes_overrides_a_wrong_details_id(self):
        retrieval = CatalogRetrievalService(fixture_catalog(
            product("0090012", "First probe", "DUP-95"), product("0090013", "Second probe", "DUP-95"),
        ))
        agent, _ = self.start(
            call("search_products", "options", query="DUP-95"),
            call("get_product_details", "wrong-id", product_id="0090013"), "The first probe is selected.",
            retrieval=retrieval,
        )
        await self.turn(agent, "Find DUP-95.")
        state = await self.turn(agent, "0090012")
        self.assertEqual(self.reply(state, "wrong-id")["id"], "0090012")
        self.assertEqual(state["selected_product"]["id"], "0090012")
        self.assertIsNone(state["pending_clarification"])

    async def test_oversized_arguments_and_cumulative_limit_are_rejected_in_checkpointed_agent(self):
        oversized = 18446744073709551616
        malformed = call("add_to_shortlist", "huge", product_id="P-0001", quantity=oversized)
        malformed.additional_kwargs["tool_calls"] = [{"function": {"arguments": json.dumps(malformed.tool_calls[0]["args"])}}]
        agent, _ = self.start(
            call("search_products", "find", query="P-0001"), "Found.",
            malformed, "Invalid quantity.",
            call("add_to_shortlist", "over-single", product_id="P-0001", quantity=MAX_SHORTLIST_QUANTITY + 1), "Invalid quantity.",
            call("add_to_shortlist", "almost", product_id="P-0001", quantity=MAX_SHORTLIST_QUANTITY - 2), "Added.",
            call("add_to_shortlist", "boundary", product_id="P-0001", quantity=2), "Added two.",
            call("add_to_shortlist", "overflow", product_id="P-0001", quantity=1), "The maximum is reached.",
            call("get_shortlist", "show"), "The saved quantity is one million.",
        )
        await self.turn(agent, "Find P-0001.")
        for request, call_id in ((f"Add {oversized}.", "huge"), ("Add more than the maximum.", "over-single")):
            state = await self.turn(agent, request)
            self.assertEqual(self.reply(state, call_id)["code"], "invalid_quantity")
            self.assertEqual(state["shortlist"], [])
        await self.turn(agent, "Add the maximum minus two.")
        await self.turn(agent, "Add two more.")
        state = await self.turn(agent, "Add one more.")
        self.assertEqual(self.reply(state, "overflow")["code"], "quantity_limit_exceeded")
        self.assertEqual(state["shortlist"][0]["quantity"], MAX_SHORTLIST_QUANTITY)
        state = await self.turn(agent, "Show my shortlist.")
        self.assertEqual(self.reply(state, "show")["total_quantity"], MAX_SHORTLIST_QUANTITY)
        self.assertFalse(any(msg.additional_kwargs for msg in state["messages"] if isinstance(msg, AIMessage) and any(tc["id"] == "huge" for tc in msg.tool_calls)))

    async def test_selection_and_shortlist_persist_between_turns_and_merge(self):
        agent, _ = self.start(
            call("search_products", "first", query="P-0001"), "Found Hex Bolt M12 x 50mm.",
            call("add_to_shortlist", "add2", product_id="P-0001", quantity=2), "Added two units.",
            call("add_to_shortlist", "add3", product_id="P-0001", quantity=3), "Added three more units.",
            call("get_shortlist", "read"), "Five bolts. Total MYR 9.25.",
            call("search_products", "second", query="0090012"), "Found Copper Busbar 100A. Price unknown.",
            call("add_to_shortlist", "add2nd", product_id="0090012", quantity=1), "Added one copper busbar.",
            call("get_shortlist", "read2"), "Five bolts and one busbar. Known subtotal MYR 9.25.",
        )
        await self.turn(agent, "Find P-0001")
        await self.turn(agent, "Add two")
        state = await self.turn(agent, "Add three more")
        self.assertEqual(state["selected_product"]["id"], "P-0001")
        self.assertEqual(state["shortlist"][0]["quantity"], 5)
        state = await self.turn(agent, "Show my shortlist")
        shortlist = self.reply(state, "read")
        self.assertEqual(shortlist["line_count"], 1)
        self.assertEqual(shortlist["known_subtotals"], {"MYR": "9.25"})
        self.assertTrue(shortlist["total_complete"])

        await self.turn(agent, "Find 0090012")
        await self.turn(agent, "Add one")
        state = await self.turn(agent, "Show my shortlist again")
        shortlist = self.reply(state, "read2")
        self.assertEqual([(item["id"], item["quantity"]) for item in shortlist["items"]], [("P-0001", 5), ("0090012", 1)])
        self.assertEqual(shortlist["known_subtotals"], {"MYR": "9.25"})
        self.assertFalse(shortlist["total_complete"])

    async def test_invalid_missing_and_unauthorized_additions_leave_shortlist_intact(self):
        agent, _ = self.start(
            call("search_products", "search", query="P-0001"), "Found the bolt.",
            call("add_to_shortlist", "valid", product_id="P-0001", quantity=2), "Added two bolts.",
            call("add_to_shortlist", "invalid", product_id="P-0001", quantity="X" * 5_000), "Quantity must be a positive integer.",
            call("add_to_shortlist", "missing", product_id="P-9999", quantity=1), "That product ID does not exist.",
            call("add_to_shortlist", "unauthorized", product_id="P-0002", quantity=1), "Search for and select that product first.",
        )
        await self.turn(agent, "Find P-0001")
        original = (await self.turn(agent, "Add two"))["shortlist"]
        for prompt, call_id, code, text in (
            ("Add an invalid quantity", "invalid", "invalid_quantity", "Quantity must be a positive integer."),
            ("Add one P-9999", "missing", "product_not_found", "That product ID does not exist."),
            ("Add one P-0002", "unauthorized", "unauthorized_product", "Search for and select that product first."),
        ):
            state = await self.turn(agent, prompt)
            self.assertEqual(self.reply(state, call_id)["code"], code)
            self.assertEqual(state["shortlist"], original)
            self.assertEqual(state["messages"][-1].content, text)

    async def test_threads_are_isolated_and_a_fresh_graph_has_empty_memory(self):
        agent, _ = self.start(
            call("search_products", "search", query="P-0001"), "Found the bolt.",
            call("add_to_shortlist", "add", product_id="P-0001", quantity=2), "Added two.",
            call("get_shortlist", "show-other"), "Your shortlist is empty.",
            call("get_shortlist", "show-first"), "Two bolts.",
        )
        await self.turn(agent, "Find P-0001", "first")
        await self.turn(agent, "Add two", "first")
        other = await self.turn(agent, "Show my shortlist", "other")
        self.assertIsNone(other.get("selected_product"))
        self.assertEqual(self.reply(other, "show-other")["items"], [])
        first = await self.turn(agent, "Show my shortlist", "first")
        self.assertEqual(first["selected_product"]["id"], "P-0001")
        self.assertEqual(first["shortlist"][0]["quantity"], 2)

        restarted, _ = self.start(call("get_shortlist", "fresh"), "Your shortlist is empty.")
        fresh = await self.turn(restarted, "Show my shortlist", "first")
        self.assertEqual(self.reply(fresh, "fresh")["items"], [])
        self.assertIsNone(fresh.get("selected_product"))

    async def test_unknown_tool_and_unexpected_tool_failure_are_sanitized(self):
        retrieval = CatalogRetrievalService(CatalogService())
        agent, _ = self.start(
            call("unknown_" + "secret" * 800, "unknown"), "That tool is unavailable.",
            call("get_product_details", "failure", product_id="P-0001"), "The detail lookup failed.",
            retrieval=retrieval,
        )
        state = await self.turn(agent, "Try an unknown tool")
        unknown = self.reply(state, "unknown")
        self.assertEqual(unknown["code"], "unknown_tool")
        self.assertNotIn("secret", unknown["message"])
        with patch.object(retrieval, "get_product", side_effect=RuntimeError("SECRET " * 600)):
            state = await self.turn(agent, "Get details for P-0001")
        failure = self.reply(state, "failure")
        self.assertEqual(failure["code"], "tool_failed")
        self.assertNotIn("SECRET", failure["message"])

    async def test_oversized_command_is_replaced_before_its_delta_can_apply(self):
        @tool
        def add_to_shortlist(runtime: ToolRuntime) -> Command:
            """Inject a bad result for the guard test."""
            return Command(update={
                "messages": [ToolMessage(
                    name="add_to_shortlist", tool_call_id=runtime.tool_call_id,
                    content=json.dumps({"status": "added", "secret": "Z" * 3_000}),
                )],
                "shortlist": [{"id": "P-0001", "name": "Bolt", "unit_price": 1.85, "currency": "MYR", "quantity": 1}],
            })

        retrieval = CatalogRetrievalService(CatalogService())
        tools = [add_to_shortlist if t.name == "add_to_shortlist" else t for t in build_catalog_tools(retrieval)]
        with patch("research_agent.agent.build_catalog_tools", return_value=tools):
            agent, _ = self.start(call("add_to_shortlist", "oversized"), "The request did not change the shortlist.")
        state = await self.turn(agent, "Test an oversized result")
        self.assertEqual(self.reply(state, "oversized")["code"], "response_too_large")
        self.assertEqual(state["shortlist"], [])

    async def test_malformed_provider_call_and_parallel_batch_never_dispatch(self):
        malformed = AIMessage(content="", invalid_tool_calls=[{
            "name": "search_products", "id": "broken", "args": "{SECRET", "error": "invalid JSON",
        }])
        batch = AIMessage(content="", tool_calls=[
            {"name": "search_products", "id": "batch1", "args": {"query": "P-0001"}},
            {"name": "search_products", "id": "batch2", "args": {"query": "P-0002"}},
        ])
        agent, model = self.start(malformed, call("search_products", None, query="P-0001"), batch)
        state = await self.turn(agent, "Trigger an invalid request")
        self.assertIn("couldn't read", state["messages"][-1].content)
        state = await self.turn(agent, "Trigger a request without a call ID")
        self.assertIn("couldn't read", state["messages"][-1].content)
        state = await self.turn(agent, "Trigger a parallel batch")
        self.assertIn("one catalog action", state["messages"][-1].content)
        self.assertEqual(len(model.requests), 3)
        self.assertEqual(state["shortlist"], [])
        self.assertIsNone(state.get("selected_product"))
        self.assertFalse(any(isinstance(message, ToolMessage) for message in state["messages"]))

    async def test_actual_agent_search_leaves_event_loop_available(self):
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()
        threads = []
        started = asyncio.Event()
        release = threading.Event()

        class ObservedRetrieval(CatalogRetrievalService):
            def search(self, query, *, category=None):
                threads.append(threading.get_ident())
                loop.call_soon_threadsafe(started.set)
                if not release.wait(timeout=5):
                    raise AssertionError("The event loop could not release retrieval.")
                return super().search(query, category=category)

        retrieval = ObservedRetrieval(CatalogService())
        agent, _ = self.start(call("search_products", "async", query="P-0001"), "Found the bolt.", retrieval=retrieval)
        task = asyncio.create_task(self.turn(agent, "Find P-0001"))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            self.assertFalse(task.done())
        finally:
            release.set()
            state = await task
        self.assertEqual(len(threads), 1)
        self.assertNotEqual(threads[0], loop_thread)
        self.assertEqual(self.reply(state, "async")["status"], "selected")


class TerminalAndProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_cli_distinguishes_failed_turns_before_and_after_committed_additions(self):
        model = ScriptedModel(responses=[
            call("search_products", "find", query="P-0001"), AIMessage(content="Found."),
            call("add_to_shortlist", "committed", product_id="P-0001", quantity=2), AIMessage(content="simulate failure"),
            call("get_shortlist", "after-commit"), AIMessage(content="Two units."),
            AIMessage(content="simulate failure"),
            call("get_shortlist", "after-no-add"), AIMessage(content="Still two units."),
            call("add_to_shortlist", "intentional-repeat", product_id="P-0001", quantity=2), AIMessage(content="Four units."),
        ])
        agent = build_agent(model)
        error = InternalServerError("private provider text", response=httpx.Response(503, request=httpx.Request("POST", "https://offline.invalid")), body=None)
        generate = ScriptedModel._generate

        def fail_on_marker(model, messages, *args, **kwargs):
            result = generate(model, messages, *args, **kwargs)
            if result.generations[0].message.content == "simulate failure":
                raise error
            return result

        stderr = io.StringIO()
        with (
            patch.object(ScriptedModel, "_generate", fail_on_marker),
            patch("main.uuid4", side_effect=["recovery-thread", *(f"turn-{i}" for i in range(6))]),
            patch("builtins.input", side_effect=["Find it", "Add two", "Show shortlist", "Add one", "Show again", "Add two more", "quit"]),
            patch.object(asyncio.get_running_loop(), "slow_callback_duration", float("inf")),
            redirect_stdout(io.StringIO()), redirect_stderr(stderr), tracing_context(enabled=False),
        ):
            await main.run_cli(agent)

        notices = stderr.getvalue().splitlines()
        self.assertEqual(len(notices), 2, stderr.getvalue())
        committed, no_add = notices
        self.assertIn("Already added to your shortlist: 2 of P-0001", committed)
        self.assertNotIn("Try again", committed)
        self.assertIn("This turn did not add anything", no_add)
        self.assertNotIn("private provider text", stderr.getvalue())
        snapshot = await agent.aget_state({"configurable": {"thread_id": "recovery-thread"}})
        messages = snapshot.values["messages"]
        for notice in (committed, no_add):
            self.assertTrue(any(isinstance(message, AIMessage) and message.content == notice for message in messages))
        tool_messages = [message for message in messages if isinstance(message, ToolMessage)]
        calls = [call for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]
        self.assertEqual([(call["id"], call["name"]) for call in calls],
                         [(message.tool_call_id, message.name) for message in tool_messages])
        replies = {message.tool_call_id: json.loads(message.content) for message in tool_messages}
        self.assertEqual(replies["after-commit"]["total_quantity"], 2)
        self.assertEqual(replies["after-no-add"]["total_quantity"], 2)
        self.assertEqual(snapshot.values["shortlist"][0]["quantity"], 4)
        self.assertEqual(snapshot.next, ())
    async def test_cli_keeps_one_conversation_and_only_prints_assistant_output(self):
        model = ScriptedModel(responses=[
            call("search_products", "find", query="P-0001"), AIMessage(content="Found Hex Bolt M12 x 50mm."),
            call("add_to_shortlist", "add", product_id="P-0001", quantity=2), AIMessage(content="Added two bolts."),
        ])
        agent = build_agent(model)
        output = io.StringIO()
        with patch("builtins.input", side_effect=[" ", "Find P-0001", "Add two", EOFError]), redirect_stdout(output), tracing_context(enabled=False):
            await main.run_cli(agent)
        self.assertIn("Agent: Found Hex Bolt M12 x 50mm.", output.getvalue())
        self.assertIn("Agent: Added two bolts.", output.getvalue())
        self.assertNotIn("quantity_added", output.getvalue())
        reply = next(message for message in model.requests[-1] if isinstance(message, ToolMessage) and message.tool_call_id == "add")
        self.assertEqual(json.loads(reply.content)["status"], "added")

    async def test_cli_explains_provider_error_without_printing_internal_text(self):
        for error_type, status, expected in (
            (AuthenticationError, 401, "authentication failed"),
            (NotFoundError, 404, "could not access the model"),
            (InternalServerError, 503, "Try again later"),
        ):
            with self.subTest(status=status):
                mock_request = httpx.Request("POST", "https://offline.invalid")
                error = error_type("Sensitive error text", response=httpx.Response(status, request=mock_request), body=None)
                model = ScriptedModel(responses=[AIMessage(content="unused")])
                output = io.StringIO()
                with (
                    patch.object(ScriptedModel, "_generate", side_effect=error),
                    patch("builtins.input", side_effect=["Hello", "quit"]),
                    redirect_stderr(output), redirect_stdout(io.StringIO()), tracing_context(enabled=False),
                ):
                    await main.run_cli(build_agent(model))
                self.assertIn(expected, output.getvalue())
                self.assertNotIn("Sensitive", output.getvalue())

    def test_live_opt_in_and_missing_credentials(self):
        with patch("main.build_groq_model") as factory, redirect_stdout(io.StringIO()):
            self.assertEqual(main.main([]), 0)
        factory.assert_not_called()

        output = io.StringIO()
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}), redirect_stderr(output):
            self.assertEqual(main.main(["--live"]), 2)
        self.assertIn("GROQ_API_KEY", output.getvalue())

    def test_model_and_effort_are_checked_before_building_a_client(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "offline-test-key"}, clear=True), patch("main.ChatGroq") as factory:
            main.build_groq_model()
            self.assertEqual(factory.call_args.kwargs["model"], main.DEFAULT_MODEL)
            self.assertEqual(factory.call_args.kwargs["reasoning_effort"], "low")
            factory.reset_mock()
            with patch.dict(os.environ, {"GROQ_MODEL": "gpt-6.2-sol"}):
                with self.assertRaisesRegex(main.ConfigurationError, "GROQ_MODEL"):
                    main.build_groq_model()
            with patch.dict(os.environ, {"GROQ_REASONING_EFFORT": "none"}):
                with self.assertRaisesRegex(main.ConfigurationError, "GROQ_REASONING_EFFORT"):
                    main.build_groq_model()
            factory.assert_not_called()

    async def test_groq_rate_limit_displays_retry_delay_and_sends_only_one_request(self):
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(429, headers={"retry-after": "17"}, json={"error": {"message": "Sensitive provider text"}})

        output = io.StringIO()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with (
                patch("main.ChatGroq", side_effect=lambda **kwargs: ChatGroq(**kwargs, http_async_client=client)),
                patch.dict(os.environ, {"GROQ_API_KEY": "offline-test-key"}, clear=True),
                patch("builtins.input", side_effect=["Find P-0001", "quit"]),
                redirect_stderr(output), redirect_stdout(io.StringIO()), tracing_context(enabled=False),
            ):
                await main.run_cli(build_agent(main.build_groq_model()))
        self.assertEqual(len(requests), 1)
        self.assertIn("Wait at least 17 seconds", output.getvalue())
        self.assertNotIn("Sensitive", output.getvalue())

    async def test_groq_chat_completions_wire_format_and_tool_round_trips_on_mock_transport(self):
        def function_call(name, call_id, **arguments):
            return {"role": "assistant", "content": None, "tool_calls": [{
                "type": "function", "id": call_id, "function": {"name": name, "arguments": json.dumps(arguments)},
            }]}

        for model_name in (main.DEFAULT_MODEL, main.ALTERNATE_MODEL):
            with self.subTest(model=model_name):
                requests = []
                messages = iter([
                    function_call("search_products", "call_find", query="SW-2G-13A"),
                    function_call("get_product_details", "call_details", product_id="P-0031"),
                    {"role": "assistant", "content": "Selected the metal-clad socket."},
                    function_call("add_to_shortlist", "call_add", product_id="P-0031", quantity=2),
                    {"role": "assistant", "content": "Added two sockets."},
                    function_call("get_shortlist", "call_shortlist"),
                    {"role": "assistant", "content": "Two sockets. Total MYR 39.60."},
                ])

                def respond(request):
                    self.assertEqual(request.url.host, "api.groq.com")
                    self.assertEqual(request.url.path, "/openai/v1/chat/completions")
                    requests.append(json.loads(request.content))
                    message = next(messages)
                    return httpx.Response(200, json={
                        "id": f"chatcmpl_offline_{len(requests)}", "object": "chat.completion",
                        "created": 1, "model": model_name, "choices": [{
                            "index": 0, "message": message,
                            "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
                        }],
                    })

                async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                    def mock_model(**kwargs):
                        return ChatGroq(**kwargs, http_async_client=client)

                    env = {
                        "GROQ_API_KEY": "offline-test-key", "GROQ_MODEL": model_name, "GROQ_REASONING_EFFORT": "low",
                        "GROQ_API_BASE": "https://unused.invalid", "GROQ_BASE_URL": "https://unused.invalid",
                    }
                    with patch("main.ChatGroq", side_effect=mock_model), patch.dict(os.environ, env), tracing_context(enabled=False):
                        agent = build_agent(main.build_groq_model())
                        config = {"configurable": {"thread_id": "mock-provider"}}
                        first = await agent.ainvoke({"messages": [("user", "Find SW-2G-13A")]}, config)
                        self.assertEqual(len(requests), 1)
                        self.assertIsNone(first["selected_product"])
                        self.assertIn(first["pending_clarification"], first["messages"][-1].text)
                        for query in ("2", "Add two", "Show my shortlist"):
                            result = await agent.ainvoke({"messages": [("user", query)]}, config)
                self.assertEqual(result["messages"][-1].text, "Two sockets. Total MYR 39.60.")
                self.assertEqual(result["selected_product"]["id"], "P-0031")
                self.assertEqual(result["shortlist"][0]["quantity"], 2)
                self.assertEqual(len(requests), 7)
                for request in requests:
                    self.assertEqual(request["model"], model_name)
                    self.assertEqual(request["reasoning_effort"], "low")
                    self.assertIs(request["parallel_tool_calls"], False)
                    self.assertTrue({"store", "reasoning", "input", "previous_response_id"}.isdisjoint(request))
                    schemas = {entry["function"]["name"]: entry["function"]["parameters"] for entry in request["tools"]}
                    self.assertEqual(set(schemas), {
                        "search_products", "get_product_details", "add_to_shortlist", "get_shortlist", "load_category_info",
                    })
                    self.assertEqual(set(schemas["add_to_shortlist"]["properties"]), {"product_id", "quantity"})
                    self.assertNotIn("offset", schemas["get_shortlist"].get("required", []))
                    self.assertEqual(set(schemas["load_category_info"]["properties"]), {"category", "offset"})
                    self.assertEqual(schemas["load_category_info"]["required"], ["category"])
                tool_outputs = {
                    msg["tool_call_id"]: msg["content"] for msg in requests[-1]["messages"] if msg["role"] == "tool"
                }
                self.assertEqual(set(tool_outputs), {"call_find", "call_details", "call_add", "call_shortlist"})
                self.assertTrue(all(len(content) <= MAX_TOOL_RESULT_CHARS for content in tool_outputs.values()))
                self.assertEqual(json.loads(tool_outputs["call_find"])["status"], "needs_clarification")
                self.assertEqual(json.loads(tool_outputs["call_details"])["id"], "P-0031")
                self.assertEqual(json.loads(tool_outputs["call_add"])["status"], "added")
                self.assertEqual(json.loads(tool_outputs["call_shortlist"])["known_subtotals"], {"MYR": "39.60"})
