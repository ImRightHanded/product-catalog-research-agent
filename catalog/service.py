"""Catalog data-access layer.

This is the backend your agent talks to. It stands in for a remote product
API: it owns loading, lookup and a basic keyword ranking. Building anything
smarter on top of it -- hybrid scoring, confidence, disambiguation -- is your
job, not this module's.

Treat it the way you would treat a third-party service you did not write.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "products.json"

_TOKEN = re.compile(r"[a-z0-9.]+")


class ProductNotFound(KeyError):
    """Raised when a product id is not in the catalog."""


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class _KeywordIndex:
    """Naive keyword ranking over name, code and description.

    Built once at load time. Deliberately basic -- it is a keyword backend,
    not a search engine.
    """

    def __init__(self, rows: list[dict[str, Any]]):
        self._rows = rows
        self._tokens = {
            r["id"]: set(_tokenize(f'{r["name"]} {r["code"]} {r["description"]}'))
            for r in rows
        }
        self._haystack = {
            r["id"]: f'{r["name"]} {r["code"]}'.lower() for r in rows
        }

    def lookup(self, query: str) -> list[dict[str, Any]]:
        q = query.strip().lower()
        if not q:
            return []
        q_tokens = set(_tokenize(q))
        if not q_tokens:
            return []

        scored = []
        for row in self._rows:
            rid = row["id"]
            overlap = len(q_tokens & self._tokens[rid])
            if not overlap:
                continue
            score = overlap / len(q_tokens)
            if q in self._haystack[rid]:
                score += 1.0
            if self._haystack[rid].startswith(q):
                score += 0.5
            scored.append((score, rid, row))

        scored.sort(key=lambda t: (-t[0], t[1]))
        return [row for _, _, row in scored]


class CatalogService:
    """Loads the catalog and answers lookups against it.

    Args:
        products_path: override the bundled data/products.json.
        page_mode: ``"strict"`` slices results by offset. ``"legacy"``
            reproduces the pagination behaviour of the older catalog host,
            which some deployments are still pinned to.
    """

    def __init__(
        self,
        products_path: str | Path | None = None,
        *,
        page_mode: str = "strict",
    ):
        path = Path(products_path) if products_path else DEFAULT_DATA_PATH
        self._rows: list[dict[str, Any]] = json.loads(
            path.read_text(encoding="utf-8")
        )
        self._by_id = {r["id"]: r for r in self._rows}
        self._index = _KeywordIndex(self._rows)
        self.page_mode = page_mode

    # -- lookups ---------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Rank catalog rows against a free-text query.

        Args:
            query: free text. Matched against name, code and description.
            category: restrict results to a single category.
            limit: maximum rows to return.
            offset: rows to skip, for paging.
        """
        rows = self._rows
        if category:
            rows = [r for r in rows if r["category"] == category]
        logger.debug(
            "catalog.search query=%r category=%r candidates=%d",
            query, category, len(rows),
        )

        hits = self._index.lookup(query)
        return self._paginate(hits, limit=limit, offset=offset)

    async def search_async(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Async form of :meth:`search`, for callers on an event loop."""
        await asyncio.sleep(0)
        return self.search(query, category=category, limit=limit, offset=offset)

    def get_product(self, product_id: str) -> dict[str, Any]:
        """Return one product row by id.

        Raises:
            ProductNotFound: if the id is not in the catalog.
        """
        try:
            return self._by_id[product_id]
        except KeyError:
            raise ProductNotFound(product_id) from None

    def list_categories(self) -> list[str]:
        """Every category string present in the catalog, sorted."""
        return sorted({r["category"] for r in self._rows})

    def all_products(self) -> list[dict[str, Any]]:
        """The full catalog, in file order."""
        return list(self._rows)

    # -- paging ----------------------------------------------------------

    def _paginate(
        self, rows: list[dict[str, Any]], *, limit: int, offset: int
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        if self.page_mode == "legacy":
            pages = max(1, math.ceil(len(rows) / limit))
            page = min(offset // limit, pages - 1)
            start = page * limit
            return rows[start:start + limit]
        return rows[offset:offset + limit]
