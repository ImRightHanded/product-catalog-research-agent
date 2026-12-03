"""Run an asynchronous catalog conversation in the terminal."""

import argparse
import asyncio
import json
import os
import sys
from uuid import uuid4

from groq import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.errors import GraphRecursionError
from langsmith import tracing_context

from research_agent.agent import build_agent


DEFAULT_MODEL = "openai/gpt-oss-120b"
ALTERNATE_MODEL = "openai/gpt-oss-20b"


class ConfigurationError(ValueError):
    """An actionable problem with the CLI environment."""


def build_groq_model() -> ChatGroq:
    """Read configuration without making a request or printing secrets."""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise ConfigurationError("Set GROQ_API_KEY to a key from your GroqCloud Free organization.")
    model = os.environ.get("GROQ_MODEL", DEFAULT_MODEL).strip()
    if model not in {DEFAULT_MODEL, ALTERNATE_MODEL}:
        raise ConfigurationError(f"Set GROQ_MODEL to {DEFAULT_MODEL} or {ALTERNATE_MODEL}.")
    effort = os.environ.get("GROQ_REASONING_EFFORT", "low").strip().lower()
    if effort not in {"low", "medium", "high"}:
        raise ConfigurationError("Set GROQ_REASONING_EFFORT to low, medium, or high.")

    return ChatGroq(
        model=model,
        api_key=key,
        base_url="https://api.groq.com",
        reasoning_effort=effort,
        timeout=30.0,
        max_retries=0,
    )


def _provider_error(error: APIError) -> str:
    if isinstance(error, AuthenticationError):
        return "Groq authentication failed. Check GROQ_API_KEY."
    if isinstance(error, (PermissionDeniedError, NotFoundError)):
        return "The Groq project could not access the model. Check GROQ_MODEL and project permissions."
    if isinstance(error, RateLimitError):
        retry_after = error.response.headers.get("retry-after", "")
        if retry_after.isascii() and retry_after.isdecimal() and len(retry_after) <= 9:
            return f"Groq's rate limit was reached. Wait at least {int(retry_after)} seconds before sending another request."
        return "Groq's rate limit was reached. Check your organization's limits before sending another request."
    if isinstance(error, BadRequestError):
        return "Groq rejected the request. Check model availability, reasoning effort, and tool arguments."
    if isinstance(error, APIConnectionError):
        return "Could not reach Groq. Check the network connection and try again."
    return "Groq could not complete the request. Try again later."


async def _recover_turn(agent, config, user_message: HumanMessage, error: APIError | GraphRecursionError) -> str:
    """Close the failed turn and report any additions already present in its checkpoint."""
    snapshot = await agent.aget_state(config)
    messages = snapshot.values.get("messages", [])
    start = next((index for index, message in enumerate(messages) if message.id == user_message.id), None)
    additions = []
    if start is not None:
        for message in messages[start + 1:]:
            if isinstance(message, ToolMessage) and message.name == "add_to_shortlist" and message.status == "success":
                result = json.loads(message.content)
                if result.get("status") == "added":
                    additions.append(f"{result['quantity_added']} of {result['id']}")

    error_text = _provider_error(error) if isinstance(error, APIError) else "The agent reached its tool-call limit for this turn."
    if additions:
        notice = f"Already added to your shortlist: {', '.join(additions)}. The assistant reply could not be completed."
        if isinstance(error, RateLimitError):
            notice = f"{notice} {error_text}"
    else:
        notice = f"{error_text} This turn did not add anything to your shortlist."
    if start is not None:
        # Complete the model step with a reply while retaining the recorded tool calls and results.
        await agent.aupdate_state(config, {"messages": [AIMessage(content=notice)]}, as_node="model")
    return notice


async def run_cli(agent) -> None:
    """Run sequential turns under a single in-memory conversation ID."""
    config = {"configurable": {"thread_id": str(uuid4())}}
    print("Product Catalog Research Agent. Type exit or quit to leave.")
    while True:
        try:
            text = input("You: ").strip()
        except EOFError:
            print()
            return
        if text.casefold() in {"exit", "quit"}:
            return
        if not text:
            continue

        user_message = HumanMessage(content=text, id=str(uuid4()))
        try:
            result = await agent.ainvoke({"messages": [user_message]}, config)
        except (APIError, GraphRecursionError) as error:
            print(await _recover_turn(agent, config, user_message, error), file=sys.stderr)
            continue
        last = result["messages"][-1]
        answer = last.text if isinstance(last, AIMessage) else ""
        print(f"Agent: {answer or 'The agent returned no text for this turn.'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask questions about the product catalog.")
    parser.add_argument("--live", action="store_true", help="Enable requests using a GroqCloud Free organization key.")
    if not parser.parse_args(argv).live:
        parser.print_help()
        return 0
    try:
        model = build_groq_model()
        with tracing_context(enabled=False):
            asyncio.run(run_cli(build_agent(model)))
    except ConfigurationError as error:
        print(error, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nConversation ended.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
