"""Bind the four catalog tools to an initialized retrieval service.

Search exposes compact candidates, without descriptions or component scores.
Display names and SKUs can be shortened with explicit flags. Detail responses
spend any remaining space on the description. Shortlists page by complete line
items and always report totals for all lines, including those on other pages.
"""

import json
from collections.abc import Callable
from decimal import Decimal, localcontext
from typing import Annotated, Any

from langchain.tools import BaseTool, InjectedState, ToolRuntime, tool
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import Command
from pydantic import StrictInt, StrictStr, ValidationError

from catalog import ProductNotFound

from research_agent.services import CatalogRetrievalService, SearchCandidate
from research_agent.state import MAX_SHORTLIST_QUANTITY, CatalogAgentState, ProductSummary, ShortlistItem


MAX_TOOL_RESULT_CHARS = 2_000
_STATE = Annotated[CatalogAgentState, InjectedState]
_SHORTLIST = Annotated[list[ShortlistItem], InjectedState("shortlist")]
_CHOICE_PROMPT = "Which product did you mean? Reply with an option number or the exact product ID."
_INVALID_QUANTITY = f"Quantity must be a positive integer no greater than {MAX_SHORTLIST_QUANTITY:,}."
_INVALID_OFFSET = "Use a whole-number offset from zero through the shortlist's line count."
_RESPONSE_TOO_LARGE = "The result cannot fit without omitting required fields."


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _fits(payload: dict[str, Any]) -> bool:
    try:
        return len(_json(payload)) <= MAX_TOOL_RESULT_CHARS
    except (TypeError, ValueError):
        return False


def _error(code: str, message: str) -> dict[str, str]:
    return {"status": "error", "code": code, "message": message}


def _argument_error(error: ValidationError) -> str:
    """Let BaseTool turn schema failures into bounded, matched ToolMessages."""
    fields = {entry["loc"][0] for entry in error.errors(include_input=False) if entry["loc"]}
    if "quantity" in fields:
        return _json(_error("invalid_quantity", _INVALID_QUANTITY))
    if "offset" in fields:
        return _json(_error("invalid_offset", _INVALID_OFFSET))
    return _json(_error("invalid_arguments", "Use the tool's required text and numeric arguments."))


def _command(
    tool_name: str,
    runtime: ToolRuntime,
    payload: dict[str, Any],
    update: dict[str, Any] | None = None,
) -> Command:
    if runtime.tool_call_id is None:
        raise ValueError("Catalog tools must be invoked with a tool-call ID.")
    if not _fits(payload):
        payload = _error("response_too_large", _RESPONSE_TOO_LARGE)
        update = None
    message = ToolMessage(
        name=tool_name,
        tool_call_id=runtime.tool_call_id,
        content=_json(payload),
        status="error" if payload["status"] == "error" else "success",
    )
    return Command(update={**(update or {}), "messages": [message]})


def _fit_text(text: str, fits: Callable[[str], bool]) -> str:
    """Fit a prefix and ellipsis against a predicate that measures escaped JSON."""
    if fits(text):
        return text
    if not fits("..."):
        return ""
    low, high = 0, len(text) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if fits(text[:middle] + "..."):
            low = middle
        else:
            high = middle - 1
    return text[:low] + "..."


def _display_text(payload: dict[str, Any], field: str, text: str, *, limit: int) -> None:
    displayed = _fit_text(text, lambda value: len(_json(value)) <= limit)
    payload[field] = displayed
    if displayed != text:
        payload[f"{field}_truncated"] = True


def _summary(row: dict[str, Any]) -> ProductSummary:
    return {
        "id": row["id"], "name": row["name"], "code": row["code"],
        "price": row["price"], "currency": row["currency"], "stock": row["stock"],
    }


def _candidate(hit: SearchCandidate) -> dict[str, Any]:
    payload = {"id": hit.id, "score": round(hit.score, 4)}
    _display_text(payload, "name", hit.name, limit=200)
    _display_text(payload, "code", hit.code, limit=100)
    return payload


def _clear_selection() -> dict[str, Any]:
    return {"selected_product": None, "offered_ids": [], "pending_clarification": None}


def chosen_offer(state: CatalogAgentState) -> str | None:
    """Only a human message after the latest search can resolve its choices."""
    for message in reversed(state["messages"]):
        if isinstance(message, ToolMessage) and message.name == "search_products":
            return None
        if isinstance(message, HumanMessage):
            reply = message.text.strip()
            offers = state.get("offered_ids", [])
            if reply in offers:
                return reply
            return next((pid for number, pid in enumerate(offers, 1) if reply == str(number)), None)
    return None


def _totals(rows: list[ShortlistItem]) -> tuple[dict[str, str], int]:
    amounts = dict.fromkeys((row["currency"] for row in rows), Decimal("0.00"))
    priced = [
        (row["currency"], Decimal(str(row["unit_price"])), Decimal(row["quantity"]))
        for row in rows if row["unit_price"] is not None
    ]
    # Allow enough significant digits for the largest product and for summing
    # all lines, including quantities larger than Decimal's default precision.
    fraction_digits = max([2, *(-price.as_tuple().exponent for _, price, _ in priced)])
    integer_digits = max([1, *(price.adjusted() + qty.adjusted() + 2 for _, price, qty in priced)])
    with localcontext(prec=integer_digits + fraction_digits + len(str(len(priced)))):
        for currency, price, quantity in priced:
            amounts[currency] += price * quantity
    return {currency: format(amount, "f") for currency, amount in amounts.items()}, len(rows) - len(priced)


def build_catalog_tools(retrieval: CatalogRetrievalService) -> tuple[BaseTool, ...]:
    """Build model-facing tools that share the same catalog snapshot."""

    @tool
    async def search_products(query: StrictStr, runtime: ToolRuntime) -> Command:
        """Search by name, SKU, description, or exact ID. Present any returned clarification choices."""
        result = await retrieval.search_async(query)
        if result.status == "no_results":
            return _command("search_products", runtime, {
                "status": "no_results", "confidence": "none", "candidates": [], "message": result.message,
            }, _clear_selection())

        choices = [_candidate(hit) for hit in result.candidates]
        payload = {
            "status": result.status,
            "confidence": "high" if result.status == "selected" else "uncertain",
            "margin": round(result.margin, 4) if result.margin is not None else None,
            "candidates": choices,
        }
        if result.status == "selected":
            selected_id = result.candidates[0].id
            return _command("search_products", runtime, payload, {
                "selected_product": _summary(retrieval.get_product(selected_id)),
                "offered_ids": [selected_id],
                "pending_clarification": None,
            })

        question = result.message or _CHOICE_PROMPT
        if len(_json(question)) > 380:
            question = _CHOICE_PROMPT
            payload["question_shortened"] = True
        payload["question"] = question
        for number, choice in enumerate(choices, 1):
            choice["option"] = number
        while len(choices) > 1 and not _fits(payload):
            choices.pop()
            payload["options_truncated"] = True
        return _command("search_products", runtime, payload, {
            "selected_product": None,
            "offered_ids": [choice["id"] for choice in choices],
            "pending_clarification": question,
        })

    @tool
    def get_product_details(product_id: StrictStr, state: _STATE, runtime: ToolRuntime) -> Command:
        """Look up an exact product ID. During clarification, use the ID the user actually chose."""
        pending = state.get("pending_clarification")
        if pending and chosen_offer(state) != product_id:
            return _command("get_product_details", runtime, _error(
                "invalid_choice", "Use the option number or exact product ID the user chose from the latest search.",
            ))

        try:
            row = retrieval.get_product(product_id)
        except ProductNotFound:
            return _command("get_product_details", runtime, _error("product_not_found", "No product has that ID."))

        payload = {"status": "ok", **_summary(row), "uom": row["uom"]}
        _display_text(payload, "name", row["name"], limit=200)
        _display_text(payload, "code", row["code"], limit=100)
        description = row["description"]
        payload["description"] = description
        if not _fits(payload):
            payload["description_truncated"] = True
            payload["description"] = _fit_text(description, lambda text: _fits({**payload, "description": text}))

        update = None
        selected = state.get("selected_product")
        if pending:
            update = {"selected_product": _summary(row), "offered_ids": [product_id], "pending_clarification": None}
        elif selected is not None and selected["id"] != product_id:
            update = _clear_selection()
        return _command("get_product_details", runtime, payload, update)

    @tool
    def add_to_shortlist(product_id: StrictStr, quantity: StrictInt, state: _STATE, runtime: ToolRuntime) -> Command:
        """Add a positive whole-number quantity of the current verified search selection."""
        if type(quantity) is not int or not 1 <= quantity <= MAX_SHORTLIST_QUANTITY:
            return _command("add_to_shortlist", runtime, _error("invalid_quantity", _INVALID_QUANTITY))
        try:
            row = retrieval.get_product(product_id)
        except ProductNotFound:
            return _command("add_to_shortlist", runtime, _error("product_not_found", "No product has that ID."))
        if state.get("pending_clarification"):
            return _command("add_to_shortlist", runtime, _error(
                "clarification_required", "Choose a product from the search options before adding it.",
            ))
        selected = state.get("selected_product")
        if selected is None or selected["id"] != product_id or product_id not in state.get("offered_ids", []):
            return _command("add_to_shortlist", runtime, _error(
                "unauthorized_product", "Search for and select this product before adding it.",
            ))

        existing = next((item["quantity"] for item in state.get("shortlist", []) if item.get("id") == product_id), 0)
        if existing + quantity > MAX_SHORTLIST_QUANTITY:
            return _command("add_to_shortlist", runtime, _error(
                "quantity_limit_exceeded", f"The total quantity per product cannot exceed {MAX_SHORTLIST_QUANTITY:,}.",
            ))

        delta: ShortlistItem = {
            "id": row["id"], "name": row["name"], "unit_price": row["price"],
            "currency": row["currency"], "quantity": quantity,
        }
        payload = {"status": "added", "id": product_id, "quantity_added": quantity}
        _display_text(payload, "name", row["name"], limit=200)
        return _command("add_to_shortlist", runtime, payload, {"shortlist": [delta]})

    @tool
    def get_shortlist(shortlist: _SHORTLIST, runtime: ToolRuntime, offset: StrictInt = 0) -> Command:
        """Show saved products, quantities, and whole-shortlist totals. Use next_offset for more rows."""
        line_count = len(shortlist)
        if type(offset) is not int or not 0 <= offset <= line_count:
            return _command("get_shortlist", runtime, _error("invalid_offset", _INVALID_OFFSET))

        totals, unpriced = _totals(shortlist)
        items = []
        payload = {
            "status": "ok", "items": items, "offset": offset, "next_offset": None,
            "line_count": line_count, "total_quantity": sum(item["quantity"] for item in shortlist),
            "known_subtotals": totals, "unpriced_lines": unpriced, "total_complete": unpriced == 0,
        }
        for index in range(offset, line_count):
            row = shortlist[index]
            entry = dict(row)
            _display_text(entry, "name", row["name"], limit=200)
            items.append(entry)
            payload["next_offset"] = index + 1 if index + 1 < line_count else None
            if not _fits(payload):
                items.pop()
                if not items:
                    return _command("get_shortlist", runtime, _error("response_too_large", _RESPONSE_TOO_LARGE))
                payload["next_offset"] = index
                break
        return _command("get_shortlist", runtime, payload)

    tools = (search_products, get_product_details, add_to_shortlist, get_shortlist)
    for catalog_tool in tools:
        catalog_tool.handle_validation_error = _argument_error
    return tools


def build_category_info_tool(retrieval: CatalogRetrievalService) -> BaseTool:
    """Build the optional, read-only category browser."""
    categories = retrieval.category_counts()

    @tool
    def load_category_info(category: StrictStr, runtime: ToolRuntime, offset: StrictInt = 0) -> Command:
        """List products in one catalog category. Use next_offset for more products in that category."""
        category = category.strip()
        if category not in categories:
            matches = [name for name in categories if name.casefold() == category.casefold()]
            if len(matches) != 1:
                return _command("load_category_info", runtime, {
                    **_error("unknown_category", "Choose one of the available categories."),
                    "available_categories": list(categories),
                })
            category = matches[0]

        count = categories[category]
        if not 0 <= offset <= count:
            return _command("load_category_info", runtime, _error(
                "invalid_offset", "Use a whole-number offset from zero through this category's product count.",
            ))

        rows = retrieval.products_in_category(category)
        products = []
        payload = {
            "status": "ok", "category": category, "product_count": count,
            "products": products, "offset": offset, "next_offset": None,
        }
        for index in range(offset, count):
            row = rows[index]
            entry = {**_summary(row), "uom": row["uom"]}
            _display_text(entry, "name", row["name"], limit=200)
            _display_text(entry, "code", row["code"], limit=100)
            products.append(entry)
            payload["next_offset"] = index + 1 if index + 1 < count else None
            if not _fits(payload):
                products.pop()
                if not products:
                    return _command("load_category_info", runtime, _error("response_too_large", _RESPONSE_TOO_LARGE))
                payload["next_offset"] = index
                break
        return _command("load_category_info", runtime, payload)

    load_category_info.handle_validation_error = _json(_error(
        "invalid_arguments", "Provide a category name and a whole-number offset.",
    ))
    return load_category_info
