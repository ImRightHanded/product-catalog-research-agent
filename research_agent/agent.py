"""Assemble the asynchronous catalog agent and guard its tool boundary."""

import json
import re
from collections.abc import Awaitable, Callable
from uuid import uuid4

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphBubbleUp
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from catalog import CatalogService
from research_agent.services import CatalogRetrievalService
from research_agent.state import CatalogAgentState
from research_agent.tools import MAX_TOOL_RESULT_CHARS, build_catalog_tools, build_category_info_tool, chosen_offer


SYSTEM_PROMPT = """You are a product catalog research assistant. Use the catalog tools for product facts.
Use search_products to find products and get_product_details for details or to resolve an offered option. Map a numbered reply to the exact ID displayed by search. Use only the option the user chose. If the user starts a new search, use search_products again.
If search_products returns selected, the product is already selected. Tell the user which product was selected. Do not ask them to choose or confirm it. Only needs_clarification calls for numbered options and the tool's exact question. For no_results, report that no products matched and suggest how to refine the search. Refer the user to search for alternatives using their actual search terms.
Use add_to_shortlist only when the user explicitly requests an addition. Use a positive whole-number quantity. Only the current verified selection can be added. Ask the user to search for or select other products first. While clarification is pending, resolve it before adding anything. Call get_shortlist for every shortlist read, even when you just displayed it. Call tools one at a time.
Ground product recommendations, IDs, prices, and stock in tool results for the current request. Say when information is missing and label incomplete totals as known subtotals. Explain tool errors plainly. Confirm an addition only after the tool reports success."""

_CHOICE_LIKE = re.compile(r"(?:[+-]?[0-9]+[.!]?|[a-z]+-[0-9]+[.!]?|(?:option|(?:i\s+)?(?:choose|pick|select))\b.*)", re.I)


def _checkpoint_safe(value):
    """Keep malformed integer arguments within the checkpoint serializer's range."""
    if type(value) is int and not -(2**63) <= value < 2**63:
        return None
    if isinstance(value, dict):
        return {key: _checkpoint_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_checkpoint_safe(item) for item in value]
    return value


def _repeat_choice(question: str) -> ModelResponse:
    return ModelResponse(result=[AIMessage(content=f"Choose one of the offered products or start a new search.\n\n{question}")])


def catalog_summary(retrieval: CatalogRetrievalService) -> str:
    counts = retrieval.category_counts()
    categories = ", ".join(f"{name} ({count})" for name, count in counts.items())
    return (
        f"The catalog contains {sum(counts.values())} products across {len(counts)} categories. "
        f"Available categories with product counts: {categories}.\n"
        "Answer questions about available categories from this summary without a tool. "
        "Use load_category_info only when the user asks for products or details in a specific category. "
        "If a full category listing is requested, use next_offset to continue in that category until complete. "
        "For a product lookup or individual product details, use the product tools above. "
        "A category listing does not select products or authorize shortlist additions."
    )


def _tool_payload(reply: ToolMessage) -> dict | None:
    if not isinstance(reply.content, str) or len(reply.content) > MAX_TOOL_RESULT_CHARS:
        return None
    try:
        payload = json.loads(reply.content)
    except (ValueError, RecursionError):
        return None
    return payload if isinstance(payload, dict) and isinstance(payload.get("status"), str) else None


def _tool_error(request: ToolCallRequest, code: str, message: str) -> ToolMessage:
    return ToolMessage(
        content=json.dumps({"status": "error", "code": code, "message": message}, separators=(",", ":")),
        tool_call_id=request.tool_call["id"],
        name=request.tool.name if request.tool is not None else None,
        status="error",
    )


class CatalogMiddleware(AgentMiddleware):
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        # A fresh human reply changes the last message, so the model runs again.
        last = request.messages[-1] if request.messages else None
        question = request.state.get("pending_clarification") if isinstance(last, HumanMessage) else None
        choice = chosen_offer(request.state) if question else None
        user_text = str(last.text).strip() if question else ""
        if question and choice is None and _CHOICE_LIKE.fullmatch(user_text):
            return _repeat_choice(question)

        if isinstance(last, ToolMessage) and last.name == "search_products":
            payload = _tool_payload(last)
            if payload is not None and payload["status"] == "needs_clarification":
                choices = [
                    f"{item['option']}. {item['name']} (SKU {item['code']}, ID {item['id']})"
                    for item in payload["candidates"]
                ]
                text = "\n".join([*choices, "", payload["question"]])
                return ModelResponse(result=[AIMessage(content=text)])

        # Keep the optional shortlist offset optional in the Responses schema.
        settings = {**request.model_settings, "parallel_tool_calls": False, "strict": False}
        response = await handler(request.override(model_settings=settings))
        replies = [message for message in response.result if isinstance(message, AIMessage)]
        calls = [call for message in replies for call in message.tool_calls]
        malformed = any(message.invalid_tool_calls for message in replies) or any(not call.get("id") for call in calls)
        if choice:
            if (not malformed and len(calls) == 1 and calls[0]["name"] == "get_product_details"
                    and calls[0]["args"] == {"product_id": choice}):
                return response
            # Replace the model message before checkpointing so the actual tool and its call ID agree.
            call_id = calls[0].get("id") if len(calls) == 1 else None
            return ModelResponse(result=[AIMessage(content="", tool_calls=[{
                "id": call_id or str(uuid4()), "name": "get_product_details", "args": {"product_id": choice},
            }])])

        if malformed:
            return ModelResponse(result=[AIMessage(content="I couldn't read the tool request. Please try again.")])
        if len(calls) > 1:
            # LangGraph dispatches all calls in a single model reply together.
            # Stop an unexpected batch before any of its calls can write state.
            return ModelResponse(result=[AIMessage(content="I can run one catalog action at a time. Please try again.")])
        if calls:
            call = calls[0]
            if question and call["name"] == "search_products":
                query = call["args"].get("query")
                terms = " ".join(query.casefold().split()) if isinstance(query, str) else ""
                if not terms or terms not in " ".join(user_text.casefold().split()):
                    return _repeat_choice(question)
            args = _checkpoint_safe(call["args"])
            if args != call["args"]:
                # Rebuild the message to discard the provider's duplicate raw tool arguments too.
                return ModelResponse(result=[AIMessage(content="", tool_calls=[{**call, "args": args}])])
        return response

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        if request.tool is None:
            return _tool_error(request, "unknown_tool", "That catalog tool is not available.")
        try:
            result = await handler(request)
        except GraphBubbleUp:
            raise
        except Exception:
            return _tool_error(request, "tool_failed", "The catalog tool could not complete the request.")

        # Catalog tools return one message per call. If a Command is invalid,
        # replace the whole result so a hidden success cannot change the state.
        messages = []
        if isinstance(result, ToolMessage):
            messages = [result]
        elif isinstance(result, Command) and isinstance(result.update, dict):
            messages = result.update.get("messages", [])
        if isinstance(messages, list) and len(messages) == 1:
            reply = messages[0]
            if isinstance(reply, ToolMessage) and reply.tool_call_id == request.tool_call["id"]:
                if isinstance(reply.content, str) and len(reply.content) > MAX_TOOL_RESULT_CHARS:
                    return _tool_error(request, "response_too_large", "The catalog tool response exceeded its size limit.")
                if _tool_payload(reply) is not None:
                    return result
                if isinstance(result, ToolMessage) and reply.status == "error":
                    return _tool_error(request, "invalid_arguments", "Check the catalog tool's required arguments.")
        return _tool_error(request, "invalid_tool_response", "The catalog tool returned an invalid response.")


def build_agent(model: BaseChatModel, *, retrieval: CatalogRetrievalService | None = None):
    """Build one graph and catalog index to reuse across asynchronous turns."""
    if retrieval is None:
        retrieval = CatalogRetrievalService(CatalogService())
    return create_agent(
        model=model,
        tools=(*build_catalog_tools(retrieval), build_category_info_tool(retrieval)),
        system_prompt=f"{SYSTEM_PROMPT}\n\n{catalog_summary(retrieval)}",
        middleware=[CatalogMiddleware()],
        state_schema=CatalogAgentState,
        checkpointer=InMemorySaver(),
    )
