"""Run from the kit root with python -B -m unittest discover -s tests -v."""

import asyncio
import json
import sys
import threading
import unittest
from pathlib import Path

from catalog import CatalogService, ProductNotFound


ROOT = Path(__file__).resolve().parents[1]
PRODUCTS_PATH = ROOT / "data" / "products.json"
QUERIES_PATH = ROOT / "eval" / "queries.json"


def product_ids(rows):
    return [row["id"] for row in rows]


def report(message):
    print(f"\n{message}", file=sys.stderr)


class ApiContractTests(unittest.TestCase):
    def test_initialization_loads_default_and_explicit_paths(self):
        expected = json.loads(PRODUCTS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(CatalogService().all_products(), expected)
        self.assertEqual(CatalogService(PRODUCTS_PATH).all_products(), expected)
        with self.assertRaises(FileNotFoundError):
            CatalogService(PRODUCTS_PATH.with_name("missing-catalog-fixture.json"))

    def test_search_ranks_name_code_and_description_and_honors_limit(self):
        svc = CatalogService()
        for query, expected_id in (
            ("hex bolt", "P-0001"),
            ("FST-HB-M12X50", "P-0001"),
            ("satellite", "P-0016"),
        ):
            with self.subTest(query=query):
                self.assertEqual(product_ids(svc.search(query, limit=1)), [expected_id])
        for query in ("", "   ", "!!!!", "zzstage2missingproductzz"):
            with self.subTest(query=query):
                self.assertEqual(svc.search(query), [])

    def test_get_product_returns_row_and_raises_for_invalid_string_ids(self):
        svc = CatalogService()
        row = svc.get_product("P-0001")
        self.assertEqual((row["id"], row["name"]), ("P-0001", "Hex Bolt M12 x 50mm"))
        for invalid_id in ("P-9999", "p-0001", "FST-HB-M12X50", "90012", ""):
            with self.subTest(product_id=invalid_id):
                with self.assertRaises(ProductNotFound) as error:
                    svc.get_product(invalid_id)
                self.assertIs(type(error.exception), ProductNotFound)
                self.assertIsInstance(error.exception, KeyError)
                self.assertEqual(error.exception.args, (invalid_id,))

    def test_all_products_and_list_categories_match_the_file(self):
        expected = json.loads(PRODUCTS_PATH.read_text(encoding="utf-8"))
        svc = CatalogService()
        self.assertEqual(svc.all_products(), expected)
        self.assertEqual(svc.list_categories(), sorted({row["category"] for row in expected}))


class BackendBehaviorTests(unittest.TestCase):
    @unittest.expectedFailure
    def test_known_backend_issue_search_category_filter(self):
        svc = CatalogService()
        hits = svc.search("steel", category="Hand Tools", limit=1)
        actual = [(row["id"], row["category"]) for row in hits]
        expected = [("P-0041", "Hand Tools")]
        if actual != expected:
            report(f"KNOWN BACKEND ISSUE: category filter. Expected {expected}; got {actual}.")
        self.assertEqual(actual, expected)

    def test_strict_and_legacy_pagination(self):
        cases = {
            "strict": {
                0: ["P-0017", "P-0018", "P-0019"],
                3: ["P-0020", "P-0021", "P-0010"],
                4: ["P-0021", "P-0010", "P-0011"],
                999: [],
            },
            "legacy": {
                0: ["P-0017", "P-0018", "P-0019"],
                3: ["P-0020", "P-0021", "P-0010"],
                4: ["P-0020", "P-0021", "P-0010"],
                999: ["P-0022"],
            },
        }
        for mode, pages in cases.items():
            svc = CatalogService(page_mode=mode)
            for offset, expected in pages.items():
                with self.subTest(mode=mode, offset=offset):
                    actual = product_ids(svc.search("cable", limit=3, offset=offset))
                    self.assertEqual(actual, expected)
            self.assertEqual(svc.search("cable", limit=0), [])
        self.assertEqual(CatalogService().search("cable", limit=3, offset=999), [])
        report("OBSERVED PAGINATION: strict slices by offset. Legacy rounds to a page and repeats the final page for offset=999.")

    def test_product_rows_are_shared_within_one_service_instance(self):
        svc = CatalogService()
        rows = svc.all_products()
        row = svc.get_product("P-0001")
        self.assertIs(row, rows[0])
        self.assertIs(row, svc.search("hex bolt", limit=1)[0])
        rows.pop(0)
        self.assertEqual(len(svc.all_products()), 63)

        original_price = row["price"]
        row["price"] = -1
        self.assertEqual(svc.all_products()[0]["price"], -1)
        self.assertEqual(svc.search("hex bolt", limit=1)[0]["price"], -1)
        self.assertEqual(svc.get_product("P-0001")["price"], -1)
        self.assertEqual(CatalogService().get_product("P-0001")["price"], original_price)
        report("CONFIRMED MUTABILITY RISK: editing a returned row changes later reads from the same service.")

    def test_editing_a_returned_row_leaves_keyword_index_stale(self):
        svc = CatalogService()
        row = svc.get_product("P-0016")
        new_keyword = "zzstage2newkeywordzz"
        self.assertIn("satellite", row["description"])
        self.assertEqual(product_ids(svc.search("satellite")), ["P-0016"])
        self.assertEqual(svc.search(new_keyword), [])

        row["description"] = new_keyword
        self.assertEqual(svc.get_product("P-0016")["description"], new_keyword)
        self.assertEqual(svc.search("satellite"), [row])
        self.assertEqual(svc.search(new_keyword), [])
        report("CONFIRMED STALE INDEX: 'satellite' still matches the edited row, and its new keyword returns no hits.")


class AsyncSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_returns_same_rows_as_sync(self):
        for mode in ("strict", "legacy"):
            svc = CatalogService(page_mode=mode)
            for query, options in (
                ("cable", {"limit": 3, "offset": 4}),
                ("cable", {"limit": 3, "offset": 999}),
                ("steel", {"category": "Hand Tools", "limit": 1}),
                ("zzstage2missingproductzz", {}),
            ):
                with self.subTest(mode=mode, query=query, options=options):
                    self.assertEqual(await svc.search_async(query, **options), svc.search(query, **options))

    async def test_async_search_runs_synchronous_work_on_event_loop_thread(self):
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()
        callback_ran = asyncio.Event()
        events = []
        search_threads = []

        def mark_callback():
            events.append("callback")
            callback_ran.set()

        class ObservedCatalogService(CatalogService):
            def search(self, *args, **kwargs):
                search_threads.append(threading.get_ident())
                events.append("search started")
                loop.call_soon_threadsafe(mark_callback)
                result = super().search(*args, **kwargs)
                events.append("search finished")
                return result

        loop.call_soon(events.append, "callback before search")
        hits = await ObservedCatalogService().search_async("cable", limit=1)
        await asyncio.wait_for(callback_ran.wait(), timeout=1)
        self.assertEqual(product_ids(hits), ["P-0017"])
        self.assertEqual(search_threads, [loop_thread])
        self.assertEqual(events, ["callback before search", "search started", "search finished", "callback"])
        report(f"CONFIRMED ASYNC LIMITATION: search ran on the event-loop thread. Event order: {events}.")


class DatasetTests(unittest.TestCase):
    def test_dataset_edge_cases(self):
        svc = CatalogService()
        rows = svc.all_products()
        ids = product_ids(rows)
        self.assertEqual((len(rows), len(set(ids)), len(svc.list_categories())), (63, 63, 10))
        self.assertEqual([pid for pid in ids if pid.startswith("0")], ["0090012", "0090013"])
        for pid in ("0090012", "0090013"):
            self.assertEqual(svc.get_product(pid)["id"], pid)

        by_code = {}
        for row in rows:
            by_code.setdefault(row["code"].casefold(), []).append((row["id"], row["code"]))
        duplicates = {code: group for code, group in by_code.items() if len(group) > 1}
        self.assertEqual(duplicates, {"sw-2g-13a": [("P-0030", "SW-2G-13A"), ("P-0031", "sw-2g-13a")]})
        null_prices = product_ids(row for row in rows if row["price"] is None)
        null_stock = product_ids(row for row in rows if row["stock"] is None)
        self.assertEqual(null_prices, ["P-0053", "0090012"])
        self.assertEqual(null_stock, ["P-0008"])

        electrical_counts = {name: sum(row["category"] == name for row in rows) for name in ("Electrical", "Electricals")}
        self.assertEqual(electrical_counts, {"Electrical": 5, "Electricals": 4})
        oversized = {}
        for row in rows:
            size = len(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            if size > 2_000:
                oversized[row["id"]] = size
        self.assertEqual(oversized, {"P-0061": 3791})
        report(f"DATASET: 63 unique IDs, 10 categories; duplicate codes={duplicates}; null prices={null_prices}; "
               f"null stock={null_stock}; category variants={electrical_counts}; oversized rows={oversized}.")


class KeywordBaselineTests(unittest.TestCase):
    def test_keyword_baseline_for_all_fixed_queries(self):
        svc = CatalogService()
        queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
        products = set(product_ids(svc.all_products()))
        self.assertEqual(len(queries), 20)
        lines = ["KEYWORD BASELINE: CatalogService.search(query) with defaults", "Query | Expected ID | First ID | Correct"]
        correct = 0
        for case in queries:
            query, expected = case["query"], case["expected_id"]
            self.assertIn(expected, products)
            hits = svc.search(query)
            actual = hits[0]["id"] if hits else None
            match = actual == expected
            correct += match
            lines.append(f"{query} | {expected} | {actual or '(no result)'} | {'yes' if match else 'NO'}")
        lines.append(f"Top-1 accuracy: {correct}/{len(queries)} ({correct / len(queries):.0%})")
        report("\n".join(lines))
        self.assertEqual(correct, 10, "Keyword baseline differs from the assessment's stated 10/20")
