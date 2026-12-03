"""Local catalog retrieval with independent similarity and keyword signals."""

import asyncio
import math
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from catalog import CatalogService, ProductNotFound


_TOKEN = re.compile(r"[^\W_]+(?:\.\d+[^\W_]*)*|\.\d+[^\W_]*")
_DESCRIPTION_LENGTH = 600
_MAX_CHOICES = 5
_NO_RESULTS = "No matching products found. Try a product name, SKU, or key specification."
_CHOOSE_PRODUCT = "Which product did you mean? Reply with an option number or the exact product ID."
_DUPLICATE_SKU = "Multiple products use that SKU. Choose an option number or enter the exact product ID."


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text)


def _score_in_range(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


@dataclass(frozen=True, slots=True)
class ScoringConfig:
    """Tunable weights and thresholds for the initial, unmeasured scorer."""

    word_weight: float = 0.65
    token_coverage_weight: float = 0.60
    semantic_weight: float = 0.50
    keyword_weight: float = 0.25
    exact_match_weight: float = 0.20
    agreement_weight: float = 0.05
    agreement_min_similarity: float = 0.10
    minimum_relevance: float = 0.15
    auto_select_threshold: float = 0.55
    minimum_margin: float = 0.12

    def __post_init__(self) -> None:
        ranking_weights = (
            self.semantic_weight,
            self.keyword_weight,
            self.exact_match_weight,
            self.agreement_weight,
        )
        settings = (
            self.word_weight,
            self.token_coverage_weight,
            *ranking_weights,
            self.agreement_min_similarity,
            self.minimum_relevance,
            self.auto_select_threshold,
            self.minimum_margin,
        )
        if not all(0 <= value <= 1 for value in settings):
            raise ValueError("Scoring weights and thresholds must be between 0 and 1.")
        if not math.isclose(sum(ranking_weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("The four ranking weights must sum to 1.")


@dataclass(frozen=True, slots=True)
class SearchCandidate:
    id: str
    name: str
    code: str
    category: str
    score: float
    word_similarity: float = 0.0
    character_similarity: float = 0.0
    semantic_similarity: float = 0.0
    token_coverage: float = 0.0
    substring_match: bool = False
    keyword_score: float = 0.0
    exact_match: bool = False
    agreement: bool = False
    exact_id: bool = False


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Search outcome. Candidate scores are heuristic relevance, not probabilities."""

    status: Literal["selected", "needs_clarification", "no_results"]
    candidates: tuple[SearchCandidate, ...] = ()
    message: str | None = None
    margin: float | None = None


class CatalogRetrievalService:
    """Retrieve products from a detached, indexed snapshot of CatalogService."""

    def __init__(self, catalog: CatalogService, *, config: ScoringConfig | None = None) -> None:
        self.config = config if config is not None else ScoringConfig()
        self._rows = deepcopy(catalog.all_products())
        self._by_id = {row["id"]: row for row in self._rows}
        self._names_and_codes = [
            (_normalize(row["name"]), _normalize(row["code"])) for row in self._rows
        ]
        self._keyword_tokens = [
            set(_tokenize(f"{name} {code}")) for name, code in self._names_and_codes
        ]
        descriptions = (
            " ".join(row["description"].split())[:_DESCRIPTION_LENGTH].casefold()
            for row in self._rows
        )
        documents = [
            f"{name} {code} {description}".strip()
            for (name, code), description in zip(self._names_and_codes, descriptions, strict=True)
        ]

        self._word_vectorizer = TfidfVectorizer(
            lowercase=False, tokenizer=_tokenize, token_pattern=None, ngram_range=(1, 2), norm="l2",
        )
        self._char_vectorizer = TfidfVectorizer(
            lowercase=False, analyzer="char", ngram_range=(3, 5), norm="l2",
        )
        self._word_index = self._word_vectorizer.fit_transform(documents) if documents else None
        self._char_index = self._char_vectorizer.fit_transform(documents) if documents else None

    def get_product(self, product_id: str) -> dict[str, Any]:
        """Return a detached copy of a full row by exact canonical product ID."""
        try:
            row = self._by_id[product_id]
        except KeyError:
            raise ProductNotFound(product_id) from None
        return deepcopy(row)

    def category_counts(self) -> dict[str, int]:
        """Count products under their original category names, sorted by name."""
        return dict(sorted(Counter(row["category"] for row in self._rows).items()))

    def products_in_category(self, category: str) -> list[dict[str, Any]]:
        """Return detached records for one exact category in catalog order."""
        return [deepcopy(row) for row in self._rows if row["category"] == category]

    def rank(self, query: str, *, category: str | None = None) -> tuple[SearchCandidate, ...]:
        """Return candidates with positive relevance or a literal match, before confidence gating."""
        trimmed = query.strip()
        id_match = self._by_id.get(trimmed)
        if id_match is not None:
            if category is not None and id_match["category"] != category:
                return ()
            return (SearchCandidate(
                id=id_match["id"], name=id_match["name"], code=id_match["code"],
                category=id_match["category"], score=1.0, exact_id=True,
            ),)

        exact_query = trimmed.casefold()
        text = _normalize(trimmed)
        query_tokens = set(_tokenize(text))
        if not query_tokens:
            return ()
        positions = [i for i, row in enumerate(self._rows) if category is None or row["category"] == category]
        if not positions or self._word_index is None or self._char_index is None:
            return ()

        word_scores = cosine_similarity(self._word_vectorizer.transform([text]), self._word_index[positions])[0]
        char_scores = cosine_similarity(self._char_vectorizer.transform([text]), self._char_index[positions])[0]
        settings = self.config
        candidates = []
        for position, word, char in zip(positions, word_scores, char_scores, strict=True):
            row = self._rows[position]
            name, code = self._names_and_codes[position]
            word_similarity = _score_in_range(word)
            character_similarity = _score_in_range(char)
            semantic = settings.word_weight * word_similarity + (1 - settings.word_weight) * character_similarity
            coverage = len(query_tokens & self._keyword_tokens[position]) / len(query_tokens)
            substring = text in name or text in code
            keyword = settings.token_coverage_weight * coverage + (1 - settings.token_coverage_weight) * substring
            exact = exact_query in (row["name"].strip().casefold(), row["code"].strip().casefold())
            agreement = semantic >= settings.agreement_min_similarity and keyword > 0.0
            score = _score_in_range(
                settings.semantic_weight * semantic
                + settings.keyword_weight * keyword
                + settings.exact_match_weight * exact
                + settings.agreement_weight * agreement
            )
            if score > 0 or exact:
                candidates.append(SearchCandidate(
                    id=row["id"], name=row["name"], code=row["code"], category=row["category"], score=score,
                    word_similarity=word_similarity, character_similarity=character_similarity,
                    semantic_similarity=semantic, token_coverage=coverage, substring_match=substring,
                    keyword_score=keyword, exact_match=exact, agreement=agreement,
                ))

        return tuple(sorted(candidates, key=lambda candidate: (-candidate.score, -candidate.exact_match, candidate.id)))

    def search(self, query: str, *, category: str | None = None) -> SearchResult:
        """Apply deterministic relevance, margin, and ambiguity rules to the ranking."""
        ranked = self.rank(query, category=category)
        if not ranked:
            return SearchResult("no_results", message=_NO_RESULTS)
        first = ranked[0]
        margin = first.score - (ranked[1].score if len(ranked) > 1 else 0.0)
        if first.exact_id:
            return SearchResult("selected", (first,), margin=margin)

        exact_query = query.strip().casefold()
        sku_matches = tuple(candidate for candidate in ranked if candidate.code.strip().casefold() == exact_query)
        qualifying = tuple(candidate for candidate in ranked if candidate.score >= self.config.minimum_relevance)
        if len(sku_matches) > 1:
            other_choices = tuple(candidate for candidate in qualifying if candidate not in sku_matches)
            choices = (sku_matches + other_choices)[:_MAX_CHOICES]
            return SearchResult("needs_clarification", choices, _DUPLICATE_SKU, margin)
        if not qualifying:
            return SearchResult("no_results", message=_NO_RESULTS)
        if first.score >= self.config.auto_select_threshold and margin >= self.config.minimum_margin:
            return SearchResult("selected", (first,), margin=margin)
        return SearchResult("needs_clarification", qualifying[:_MAX_CHOICES], _CHOOSE_PRODUCT, margin)

    async def search_async(self, query: str, *, category: str | None = None) -> SearchResult:
        """Keep synchronous ranking off the calling event-loop thread."""
        return await asyncio.to_thread(self.search, query, category=category)
