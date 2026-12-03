"""Focused tests for the local catalog retrieval service."""

import asyncio
import json
import math
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from catalog import CatalogService, ProductNotFound
from research_agent.services import CatalogRetrievalService, ScoringConfig, TfidfVectorizer


def product(product_id, name, code, *, description="", category="Fixtures"):
    return {
        "id": product_id,
        "name": name,
        "code": code,
        "category": category,
        "description": description,
        "price": None,
        "currency": "MYR",
        "uom": "PCS",
        "stock": None,
    }


def fixture_catalog(*rows):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "products.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
        return CatalogService(path)


class CatalogRetrievalServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = CatalogService()
        cls.service = CatalogRetrievalService(cls.catalog)

    def test_initialization_fits_each_vectorizer_once(self):
        with patch.object(TfidfVectorizer, "fit_transform", autospec=True, side_effect=TfidfVectorizer.fit_transform) as fit:
            service = CatalogRetrievalService(self.catalog)
            service.search("valve")
            service.search("enclosure")
            self.assertEqual(fit.call_count, 2)

    def test_full_detail_and_exact_canonical_id_with_leading_zeroes(self):
        for product_id in ("P-0061", "0090012", "0090013"):
            with self.subTest(product_id=product_id):
                self.assertEqual(self.service.get_product(product_id), self.catalog.get_product(product_id))
                result = self.service.search(product_id)
                self.assertEqual(result.status, "selected")
                self.assertEqual(len(result.candidates), 1)
                candidate = result.candidates[0]
                self.assertEqual(candidate.id, product_id)
                self.assertEqual(candidate.score, 1.0)
                self.assertTrue(candidate.exact_id)
        for invalid in ("90012", "p-0061", "PLB-VLV-GAT-50"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ProductNotFound):
                    self.service.get_product(invalid)

    def test_exact_sku_and_name_use_casefold_and_preserve_sku_punctuation(self):
        service = CatalogRetrievalService(fixture_catalog(product("0001", "Atlas Valve", "AT-49")))
        for query in ("  at-49 ", " ATLAS VALVE "):
            with self.subTest(query=query):
                candidate = service.rank(query)[0]
                self.assertEqual(candidate.id, "0001")
                self.assertTrue(candidate.exact_match)
                self.assertFalse(candidate.exact_id)
                self.assertEqual(candidate.keyword_score, 1.0)
        self.assertFalse(service.rank("at 49")[0].exact_match)

    def test_semantic_similarity_and_bonus_contributions(self):
        service = CatalogRetrievalService(fixture_catalog(
            product("0001", "Atlas Valve", "qz"), product("0002", "Pincer Clamp", "wx"),
        ))
        candidate = service.rank("atlas")[0]
        # All features in these two documents are unique and have equal IDF.
        # The word query overlaps one of five features, and all six query
        # character features overlap the document's 33 character features.
        word = 1 / math.sqrt(5)
        character = math.sqrt(6 / 33)
        semantic = 0.65 * word + 0.35 * character
        self.assertAlmostEqual(candidate.word_similarity, word)
        self.assertAlmostEqual(candidate.character_similarity, character)
        self.assertAlmostEqual(candidate.semantic_similarity, semantic)
        self.assertFalse(candidate.exact_match)
        self.assertTrue(candidate.agreement)
        self.assertAlmostEqual(candidate.score, 0.50 * semantic + 0.25 + 0.05)

        exact = service.rank("atlas valve")[0]
        self.assertTrue(exact.exact_match)
        self.assertTrue(exact.agreement)
        self.assertAlmostEqual(exact.score, 0.50 * exact.semantic_similarity + 0.25 + 0.20 + 0.05)

    def test_keyword_score_counts_distinct_tokens_and_keeps_decimal_point(self):
        service = CatalogRetrievalService(fixture_catalog(product("0001", "Atlas Tube 6.0mm", "AX-10")))
        candidate = service.rank("ATLAS atlas 6.0mm missing")[0]
        self.assertAlmostEqual(candidate.token_coverage, 2 / 3)
        self.assertFalse(candidate.substring_match)
        self.assertAlmostEqual(candidate.keyword_score, 0.60 * (2 / 3))

        candidate = service.rank("  tube   6.0mm  ")[0]
        self.assertEqual(candidate.token_coverage, 1.0)
        self.assertTrue(candidate.substring_match)
        self.assertEqual(candidate.keyword_score, 1.0)

        candidate = service.rank("atlas 6mm")[0]
        self.assertEqual(candidate.token_coverage, 0.5)
        self.assertAlmostEqual(candidate.keyword_score, 0.30)

    def test_description_affects_similarity_without_keyword_bonus(self):
        description = "  magnetic\t coupling  " + " ".join(["fill"] * 120) + " zebrarune"
        service = CatalogRetrievalService(fixture_catalog(
            product("0001", "Drive Assembly", "AX-10", description=description),
        ))
        candidate = service.rank("magnetic coupling")[0]
        self.assertGreater(candidate.semantic_similarity, 0.0)
        self.assertEqual(candidate.keyword_score, 0.0)
        self.assertFalse(candidate.agreement)
        self.assertAlmostEqual(candidate.score, 0.50 * candidate.semantic_similarity)
        self.assertEqual(service.rank("zebrarune"), ())
        self.assertEqual(service.get_product("0001")["description"], description)

    def test_score_bounds_and_invalid_configuration(self):
        for query in ("switch", "enclosure", "0090012"):
            with self.subTest(query=query):
                ranked = self.service.rank(query)
                self.assertTrue(ranked)
                for candidate in ranked:
                    for score in (candidate.semantic_similarity, candidate.keyword_score, candidate.score):
                        self.assertGreaterEqual(score, 0.0)
                        self.assertLessEqual(score, 1.0)
        with self.assertRaises(ValueError):
            ScoringConfig(keyword_weight=0.50)
        with self.assertRaises(ValueError):
            ScoringConfig(minimum_margin=-0.1)

    def test_raw_score_ties_prefer_exact_match_then_canonical_id(self):
        config = ScoringConfig(semantic_weight=1.0, keyword_weight=0.0, exact_match_weight=0.0, agreement_weight=0.0)
        service = CatalogRetrievalService(fixture_catalog(
            product("0090", "Needle north", "zone"),
            product("0007", "Needle", "north zone"),
            product("0001", "Needle north", "zone"),
        ), config=config)
        ranked = service.rank("needle")
        self.assertEqual(len({hit.score for hit in ranked}), 1)
        self.assertEqual([hit.id for hit in ranked], ["0007", "0001", "0090"])
        self.assertEqual(service.rank("needle"), ranked)

    def test_clear_winner_auto_selects(self):
        service = CatalogRetrievalService(fixture_catalog(
            product("0001", "Atlas Valve", "AV-01"), product("0002", "Pincer Clamp", "PC-10"),
        ))
        result = service.search("atlas valve")
        self.assertEqual(result.status, "selected")
        self.assertEqual([hit.id for hit in result.candidates], ["0001"])
        self.assertGreaterEqual(result.candidates[0].score, 0.55)
        self.assertGreaterEqual(result.margin, 0.12)

    def test_similar_candidates_require_clarification_and_options_are_capped(self):
        service = CatalogRetrievalService(fixture_catalog(*(
            product(f"{i:04}", "Atlas Valve", "AV-01") for i in range(7, 0, -1)
        )))
        result = service.search("Atlas Valve")
        self.assertEqual(result.status, "needs_clarification")
        self.assertEqual(result.margin, 0.0)
        self.assertGreaterEqual(result.candidates[0].score, 0.55)
        self.assertEqual([hit.id for hit in result.candidates], [f"{i:04}" for i in range(1, 6)])
        self.assertTrue(all(hit.score >= 0.15 for hit in result.candidates))
        self.assertIn("option number", result.message)
        self.assertEqual(service.search("Atlas Valve"), result)

    def test_duplicate_sku_overrides_auto_selection_and_prioritizes_exact_skus(self):
        service = CatalogRetrievalService(fixture_catalog(
            product("0001", "Socket TK-42", "TK-42"),
            product("0002", "Outdoor Socket with Waterproof Cover", "tk-42"),
            product("0003", "TK-42", "Other"),
        ), config=ScoringConfig(auto_select_threshold=0.0, minimum_margin=0.0))
        result = service.search("TK-42")
        self.assertEqual(result.status, "needs_clarification")
        self.assertEqual({hit.id for hit in result.candidates[:2]}, {"0001", "0002"})
        self.assertIn("Multiple products use that SKU", result.message)

    def test_low_confidence_single_candidate_requires_clarification(self):
        service = CatalogRetrievalService(fixture_catalog(
            product("0001", "Atlas Valve", "qz"), product("0002", "Pincer Clamp", "wx"),
        ))
        result = service.search("atlas")
        self.assertEqual(result.status, "needs_clarification")
        self.assertEqual([hit.id for hit in result.candidates], ["0001"])
        self.assertGreaterEqual(result.candidates[0].score, 0.15)
        self.assertLess(result.candidates[0].score, 0.55)

    def test_no_results_for_blank_punctuation_unseen_or_below_floor(self):
        service = CatalogRetrievalService(fixture_catalog(
            product(
                "0001", "Atlas Valve", "qz",
                description="Machined threaded inlet, cast body, removable flange, gasket, seat and cover.",
            ),
        ))
        below_floor = "machined"
        self.assertGreater(service.rank(below_floor)[0].score, 0.0)
        self.assertLess(service.rank(below_floor)[0].score, 0.15)
        for query in ("", "  \t\n", "...!", "zzzzzzzz", below_floor):
            with self.subTest(query=query):
                result = service.search(query)
                self.assertEqual(result.status, "no_results")
                self.assertEqual(result.candidates, ())
                self.assertIn("Try a product name", result.message)
        self.assertEqual(CatalogRetrievalService(fixture_catalog()).search("valve").status, "no_results")

    def test_category_is_applied_before_confidence_and_option_limit(self):
        service = CatalogRetrievalService(fixture_catalog(*(
            [product(f"{i:04}", "Atlas Valve", "AV-01", category="Hardware") for i in range(1, 7)]
            + [product("0007", "Atlas Valve", "AV-01", category="Plumbing")]
        )))
        result = service.search("AV-01", category="Plumbing")
        self.assertEqual(result.status, "selected")
        self.assertEqual([hit.id for hit in result.candidates], ["0007"])
        self.assertEqual(service.search("0007", category="Hardware").status, "no_results")
        self.assertEqual(service.search("valve", category="Missing").status, "no_results")

    def test_source_and_returned_details_are_detached_on_an_isolated_instance(self):
        original = product("0001", "Atlas Valve", "AV-01", description="Original description")
        catalog = fixture_catalog(original)
        service = CatalogRetrievalService(catalog)
        service.search("atlas")
        returned = service.get_product("0001")
        returned["description"] = "Changed by caller"
        self.assertEqual(catalog.all_products(), [original])
        self.assertEqual(service.get_product("0001"), original)

        catalog.get_product("0001")["name"] = "Changed in isolated catalog"
        self.assertEqual(service.get_product("0001"), original)
        self.assertEqual(service.rank("Atlas Valve")[0].name, "Atlas Valve")


class AsyncRetrievalTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_uses_worker_thread_while_event_loop_runs(self):
        loop = asyncio.get_running_loop()
        main_thread = threading.get_ident()
        worker_started = asyncio.Event()
        release_worker = threading.Event()
        search_threads = []

        class ObservedRetrieval(CatalogRetrievalService):
            def search(self, query, *, category=None):
                search_threads.append(threading.get_ident())
                loop.call_soon_threadsafe(worker_started.set)
                if not release_worker.wait(timeout=5):
                    raise AssertionError("The event loop could not release the worker.")
                return super().search(query, category=category)

        catalog = fixture_catalog(product("0001", "Atlas Valve", "AV-01"))
        service = ObservedRetrieval(catalog)
        task = asyncio.create_task(service.search_async("atlas valve", category="Fixtures"))
        try:
            await asyncio.wait_for(worker_started.wait(), timeout=5)
            still_running = not task.done()
        finally:
            release_worker.set()
            result = await task

        self.assertTrue(still_running)
        self.assertEqual(len(search_threads), 1)
        self.assertNotEqual(search_threads[0], main_thread)
        self.assertEqual(result, CatalogRetrievalService(catalog).search("atlas valve", category="Fixtures"))
