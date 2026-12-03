# Product Catalog Research Agent — Technical Write-up

## 1. Hybrid Search Scoring and Design Decisions

My search implementation combines TF-IDF similarity and keyword matching using the following formula:

**R = 0.50S + 0.25K + 0.20E + 0.05B**

- **S:** TF-IDF cosine similarity, combining word-level (65%) and character-level (35%) similarity.
- **K:** Keyword matching, combining query-token coverage (60%) and substring matching (40%) against product names and SKUs.
- **E:** Exact-match bonus for matching a product name or SKU.
- **B:** Agreement bonus when similarity is at least 0.10 and keyword matching is positive.

Similarity receives the highest weight to accommodate variations in user queries, while keyword matching preserves important product identifiers and specifications. The exact-match and agreement bonuses reward stronger matching evidence.

Candidates scoring below 0.15 are excluded. Automatic selection requires a score of at least 0.55 and a lead of at least 0.12 over the second-ranked candidate. The score threshold requires a sufficiently strong match, while the margin guards against near ties. Qualifying candidates that do not meet these criteria trigger clarification. If no candidates qualify, the agent returns no results and suggests refining the search. Exact product IDs select directly, while duplicate SKUs require clarification.

I chose conservative thresholds because selecting the wrong product is more disruptive than asking an additional question. However, incorrect automatic selection remains possible when an unintended product shares strong textual similarities with the query.

In an offline replay, passing `armoured cable 6mm` and `I need a 6mm armoured cable` directly to retrieval reversed the ranking of the 4mm and 6mm cables. Both required clarification, demonstrating a limitation of TF-IDF without causing an incorrect automatic selection.

To satisfy the 2,000-character response limit, search results prioritize identifiers, names, SKUs and combined scores over descriptions and individual score components. Product details preserve essential fields and explicitly flag shortened descriptions. Shortlist and category results use pagination to avoid silently discarding entries.

## 2. CatalogService Verification

Before building the agent, I verified the supplied CatalogService through runtime experiments and automated tests.

The main findings were:

- **Category filtering:** Searching for `steel` within `Hand Tools` returned a product from `Cables & Wiring`, confirming a filtering defect.
- **Legacy pagination:** Offsets were rounded to page boundaries, and oversized offsets returned the final page.
- **Asynchronous behaviour:** An event-loop test showed that the asynchronous search still executed on the event-loop thread.
- **Mutable data:** Modifying returned product dictionaries affected subsequent reads, while the existing keyword index remained unchanged.

My service layer uses a detached catalog snapshot, independent category filtering and `asyncio.to_thread()` for non-blocking retrieval.

The original backend and datasets remain unmodified. The category-filtering defect is documented as an expected failure in the automated test suite.

## 3. Evaluation Before and After Tuning

I evaluated the actual search tool against all 20 supplied queries, using the first returned candidate as the prediction.

| Configuration | Correct | Accuracy |
|---|---:|---:|
| Original keyword baseline | 10/20 | 50% |
| Initial hybrid scoring | 11/20 | 55% |
| Tuned hybrid scoring | 11/20 | 55% |

For tuning, I increased the similarity weight from 0.50 to 0.60 and reduced the keyword weight from 0.25 to 0.15, testing whether reducing generic keyword influence would improve retrieval.

Both hybrid configurations failed on the same nine queries:

`TORQMAX`, `wd40`, `elcb`, `hard hat with vents`, `rust loosener can`, `disposable hand protection`, `fluorescent worker jacket`, `spike arrestor for switchboard`, and `dynabolt`.

These failures primarily involved ambiguous identifiers, abbreviations, synonyms and limited vocabulary overlap.

Since tuning produced no improvement, I retained the original weights. Both configurations achieved two correct automatic selections and zero incorrect automatic selections. However, tuning and evaluation used the same dataset, so these results do not establish performance on unseen queries.

## 4. Preventing Invented Product IDs

Product authorization is enforced at the tool level rather than relying entirely on the system prompt.

Before adding a product, `add_to_shortlist` verifies that:

- The product ID exists in the catalog.
- No clarification is pending.
- The ID matches the current verified selection.
- The ID belongs to the stored search offers.

This prevents direct additions of invented or unrelated product IDs. The custom reducer then merges quantities using exact product IDs, preserving shortlist state across turns.

However, the model could initiate an unintended but valid search and establish a selection for the wrong product. The authorization mechanism therefore guarantees catalog validity and selection consistency, but not perfect interpretation of user intent.

## 5. Improvement With Additional Time

I would implement catalog-aware query normalization for product codes, punctuation and measurement formats. For example, `wd40` and `WD-40`, or `6mm` and `6.0mm`, should be recognized as equivalent where appropriate.

I would evaluate this improvement against a separate set of unseen queries to determine whether normalization genuinely improves retrieval without introducing incorrect matches.
