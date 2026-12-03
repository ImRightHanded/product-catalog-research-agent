"""Conversation state and the shortlist update contract."""

from collections.abc import Sequence
from math import isfinite
from typing import Annotated, Literal, NotRequired, TypedDict, cast

from langchain.agents import AgentState


MAX_SHORTLIST_QUANTITY = 1_000_000


class ProductSummary(TypedDict):
    id: str
    name: str
    code: str
    price: int | float | None
    currency: str
    stock: int | None


class ShortlistItem(TypedDict):
    id: str
    name: str
    unit_price: int | float | None
    currency: str
    quantity: int


class ShortlistReplacement(TypedDict):
    op: Literal["replace"]
    items: list[ShortlistItem]


ShortlistUpdate = list[ShortlistItem | ShortlistReplacement]


def _validated_item(row: object) -> ShortlistItem:
    if not isinstance(row, dict) or row.keys() != ShortlistItem.__required_keys__:
        raise ValueError("A shortlist item requires id, name, unit_price, currency, and quantity.")
    for field in ("id", "name", "currency"):
        value = row[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Shortlist {field} must be a nonempty string.")
    quantity = row["quantity"]
    if type(quantity) is not int or not 1 <= quantity <= MAX_SHORTLIST_QUANTITY:
        raise ValueError(f"Shortlist quantity must be an integer from 1 to {MAX_SHORTLIST_QUANTITY}.")
    price = row["unit_price"]
    if price is not None and (
        type(price) not in (int, float) or (isinstance(price, float) and not isfinite(price))
    ):
        raise ValueError("Shortlist unit_price must be a finite number or None.")
    return cast(ShortlistItem, row)


def add_shortlist_items(
    existing: list[ShortlistItem] | None,
    update: ShortlistUpdate | None,
) -> list[ShortlistItem]:
    """Merge quantity deltas by exact ID, retaining the first item's metadata.

    Use [{"op": "replace", "items": [...]}] to rebuild the list. The replace
    signal must be the only update entry. Empty replacement clears the list.
    None and [] are empty updates. Malformed items and signals raise ValueError.
    """
    if update is not None and not isinstance(update, list):
        raise ValueError("A shortlist update must be a list or None.")

    changes: Sequence[object] = update or []
    previous = existing or []
    if changes and isinstance(changes[0], dict) and "op" in changes[0]:
        signal = changes[0]
        if (
            len(changes) != 1
            or signal.keys() != {"op", "items"}
            or signal["op"] != "replace"
            or not isinstance(signal["items"], list)
        ):
            raise ValueError("A replacement must be the sole update and contain an items list.")
        previous = []
        changes = signal["items"]

    by_id: dict[str, ShortlistItem] = {}
    for row in (*previous, *changes):
        item = _validated_item(row)
        product_id = item["id"]
        if product_id in by_id:
            combined = by_id[product_id]["quantity"] + item["quantity"]
            if combined > MAX_SHORTLIST_QUANTITY:
                raise ValueError(f"Shortlist quantity per product cannot exceed {MAX_SHORTLIST_QUANTITY}.")
            by_id[product_id]["quantity"] = combined
        else:
            by_id[product_id] = item.copy()
    return list(by_id.values())


class CatalogAgentState(AgentState):
    """Messages are inherited; search context is optional until a tool writes it."""

    selected_product: NotRequired[ProductSummary | None]
    # LangGraph initializes the list channel with []. Replace tags appear in updates only.
    shortlist: Annotated[ShortlistUpdate, add_shortlist_items]
    offered_ids: NotRequired[list[str]]
    pending_clarification: NotRequired[str | None]
