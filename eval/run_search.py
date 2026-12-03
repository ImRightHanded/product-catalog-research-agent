"""Measure the displayed ranking from the actual async search_products tool."""

import argparse
import asyncio
import json
import platform
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langsmith import tracing_context

from catalog import CatalogService
from research_agent.services import CatalogRetrievalService, ScoringConfig
from research_agent.state import CatalogAgentState
from research_agent.tools import MAX_TOOL_RESULT_CHARS, build_catalog_tools


QUERY_PATH = Path(__file__).with_name("queries.json")
PRODUCT_PATH = QUERY_PATH.parent.parent / "data" / "products.json"
INITIAL_SEMANTIC_WEIGHT = 0.50
INITIAL_KEYWORD_WEIGHT = 0.25


async def evaluate(config: ScoringConfig) -> dict[str, Any]:
    query_bytes = QUERY_PATH.read_bytes()
    queries = json.loads(query_bytes)
    retrieval = CatalogRetrievalService(CatalogService(PRODUCT_PATH), config=config)
    search = next(tool for tool in build_catalog_tools(retrieval) if tool.name == "search_products")
    builder = StateGraph(CatalogAgentState)
    builder.add_node("tools", ToolNode([search]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile()

    rows = []
    with tracing_context(enabled=False):
        for index, case in enumerate(queries, 1):
            query, expected_id = case["query"], case["expected_id"]
            call_id = f"eval-{index}"
            row = {
                "query": query, "expected_id": expected_id, "first_id": None,
                "first_score": None, "status": "error", "top1_correct": False,
                "auto_selection": None, "response_chars": None, "error": None,
            }
            try:
                # With no checkpointer, each invocation starts with only these messages.
                result = await graph.ainvoke({"messages": [
                    HumanMessage(content=query),
                    AIMessage(content="", tool_calls=[{
                        "name": search.name, "args": {"query": query}, "id": call_id,
                    }]),
                ]})
                message = result["messages"][-1]
                if not isinstance(message, ToolMessage) or message.tool_call_id != call_id:
                    raise ValueError("The search tool did not return a matching ToolMessage.")
                if not isinstance(message.content, str):
                    raise ValueError("The tool response was not serialized text.")
                row["response_chars"] = len(message.content)
                if row["response_chars"] > MAX_TOOL_RESULT_CHARS:
                    raise ValueError("The serialized tool response exceeded the character cap.")

                payload = json.loads(message.content)
                status = payload["status"]
                if status == "error":
                    row["error"] = {"kind": payload["code"], "message": payload["message"]}
                elif status in {"selected", "needs_clarification", "no_results"}:
                    if status != "no_results":
                        first = payload["candidates"][0]
                        row["first_id"], row["first_score"] = first["id"], first["score"]
                        row["top1_correct"] = first["id"] == expected_id
                    if status == "selected":
                        row["auto_selection"] = "correct" if row["top1_correct"] else "incorrect"
                    row["status"] = status
                else:
                    raise ValueError(f"Unexpected search response status {status!r}.")
            except Exception as exc:
                row["error"] = {"kind": type(exc).__name__, "message": str(exc)[:300]}
            rows.append(row)

    correct = sum(row["top1_correct"] for row in rows)
    automatic = sum(row["status"] == "selected" for row in rows)
    correct_automatic = sum(row["auto_selection"] == "correct" for row in rows)
    metrics = {
        "query_count": len(rows),
        "top1_correct": correct,
        "top1_incorrect": len(rows) - correct,
        "top1_accuracy": correct / len(rows),
        "automatic_selections": automatic,
        "correct_automatic_selections": correct_automatic,
        "incorrect_automatic_selections": automatic - correct_automatic,
        "automatic_selection_accuracy": correct_automatic / automatic if automatic else None,
        "needs_clarification": sum(row["status"] == "needs_clarification" for row in rows),
        "no_results": sum(row["status"] == "no_results" for row in rows),
        "errors": sum(row["status"] == "error" for row in rows),
        "max_response_chars": max((row["response_chars"] or 0 for row in rows), default=0),
    }
    return {
        "scoring_config": asdict(config),
        "fixture_sha256": {"queries": sha256(query_bytes).hexdigest(), "products": sha256(PRODUCT_PATH.read_bytes()).hexdigest()},
        "environment": {"python": platform.python_version(), **{
            package: version(package) for package in ("langchain", "langgraph", "langgraph-prebuilt", "scikit-learn")
        }},
        "metrics": metrics,
        "failing_queries": [row["query"] for row in rows if not row["top1_correct"]],
        "queries": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Path for a new JSON snapshot")
    parser.add_argument("--semantic-weight", type=float, default=INITIAL_SEMANTIC_WEIGHT)
    parser.add_argument("--keyword-weight", type=float, default=INITIAL_KEYWORD_WEIGHT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose a new path to preserve the earlier snapshot.")
    try:
        config = ScoringConfig(semantic_weight=args.semantic_weight, keyword_weight=args.keyword_weight)
    except ValueError as exc:
        parser.error(str(exc))
    result = asyncio.run(evaluate(config))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    print(json.dumps(result["metrics"], indent=2))
    print(f"Saved evaluation to {args.output}")
    return 1 if result["metrics"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
