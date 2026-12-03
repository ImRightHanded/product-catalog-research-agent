# Hybrid search evaluation

## Method

Each fixed query ran through the asynchronous `search_products` tool using LangGraph `ToolNode`. The runner built one index per configuration and started a fresh graph state for each query. The first candidate in the serialized `ToolMessage` determined top-1 correctness for both selected and clarification results. A no-results response counted as a miss. Automatic-selection accuracy was calculated separately, using only responses with status `selected`. No chat model participated.

## Initial run

The original `CatalogService.search()` keyword baseline was **10/20 (50%)**. The initial hybrid configuration reached **11/20 (55%)**, with 2 correct automatic selections, 0 incorrect automatic selections, 11 clarification responses, and 7 no-results responses. The additional correct query was `armoured cable 6mm`, which returned the 6.0 mm cable (`P-0022`) first. The original keyword baseline put the 4.0 mm cable (`P-0013`) first.

Initial formula: **`R = 0.50S + 0.25K + 0.20E + 0.05B`**. `S` combines word and character TF-IDF cosine at `0.65/0.35`. `K` combines name/SKU token coverage and substring matching at `0.60/0.40`. `E` marks an exact name or SKU match. `B` rewards agreement when `S ≥ 0.10` and `K > 0`. The candidate floor was `0.15`, with automatic selection at `0.55` and a minimum runner-up margin of `0.12`. Exact canonical ID lookup and duplicate-SKU clarification followed the existing rules. The original measurement was saved in [results_before.json](results_before.json) before tuning.

### Initial failure analysis

After saving the tool results, I inspected the initial scorer's ungated rankings and catalog records for the misses. These diagnostics explain the results and were excluded from metric calculation.

| Initial miss | What the initial scorer found | Failure type |
|---|---|---|
| `TORQMAX` | The brand listing `P-0042` scored `0.5887` and the expected torque wrench `P-0043` scored `0.5808`. Both had `K=1`, `E=1`, and `B=1`. Similarity favored the brand listing (`S=0.1775` versus `0.1617`). | Wrong top-1. The `0.0079` lead was too narrow for automatic selection. |
| `wd40` | The expected name is `WD-40/400ML`. The unhyphenated query shared neither word tokens nor character fragments of length 3–5 with the expected record. | No matching signal. |
| `elcb` | The expected product is named `RCCB 40A 30mA` and its description spells out residual current circuit breaker. The query had no overlap with the expected record. | No matching signal for the acronym. |
| `hard hat with vents` | Safety Goggles ranked first at `0.0628`. The expected vented helmet ranked second at `0.0484`, with `K=0`. | Wrong ungated rank and both scores below the floor. |
| `rust loosener can` | The expected penetrating lubricant ranked third at `0.0111`, with character overlap only. | Wrong ungated rank and scores below the floor. |
| `disposable hand protection` | `protection` matched a surge protector (`S=0.1635`, `K=0.20`, `B=1`, `R=0.1818`). The expected nitrile gloves ranked 25th at `0.0028`. | Incidental term overlap produced a wrong clarification option. The expected item was below the floor. |
| `fluorescent worker jacket` | The expected High Visibility Vest ranked 30th at `0.0010`. The catalog uses wording such as `reflective tape` rather than the query's terms. | Weak textual overlap and scores below the floor. |
| `spike arrestor for switchboard` | The expected Surge Protection Device ranked first at `0.0627`, with `S=0.1254` and `K=0`. | Correct ungated rank, suppressed by the relevance floor. |
| `dynabolt` | Character fragments favored several hex bolts. The expected Anchor Bolt ranked fifth at `0.0149`; the strongest result scored `0.0318`. | Wrong ungated rank and scores below the floor. |

The main weakness was missing vocabulary and weak overlap. TF-IDF compares terms and fragments and cannot infer that two acronyms or descriptions refer to the same product. The confidence gates prevented the two wrong displayed leaders from becoming automatic selections. They also withheld the correctly ranked but weak `spike arrestor for switchboard` result.

## Single tuning change recorded before the second run

Shift **0.10 of the total weight from keyword relevance to TF-IDF similarity**, keeping their combined weight at `0.75`.

**Tuned formula: `R = 0.60S + 0.15K + 0.20E + 0.05B`.** Keep the similarity and keyword subweights, exact and agreement bonuses, relevance and confidence thresholds, and ambiguity rules fixed.

The initial `disposable hand protection` result shows why raw name/SKU overlap can overstate relevance when a single shared word is generic. The similarity channel ranked the correct device first for `spike arrestor for switchboard` despite no name/SKU overlap. This change tests whether giving similarity more influence helps where the signals disagree, while retaining both exact matching and a material keyword contribution for SKUs and specifications. The missing overlap for `wd40` and `elcb` and the weak similarity for the surge device limit what reweighting alone can achieve. I will run this one alternative and compare ranking and automatic selections without another weight adjustment.

## Tuned results

The second measurement is in [results_after.json](results_after.json). Every query kept the same first displayed ID or lack of a result, and every query kept the same response status. Some scores moved considerably. Both runs had zero tool errors and a maximum serialized response of 647 characters.

| Metric | Initial | Tuned |
|---|---:|---:|
| Top-1 correct | 11/20 (55%) | 11/20 (55%) |
| Top-1 misses | 9 | 9 |
| Automatic selections | 2 | 2 |
| Correct automatic selections | 2 | 2 |
| Incorrect automatic selections | 0 | 0 |
| Accuracy among automatic selections | 2/2 (100%) | 2/2 (100%) |
| Clarification responses | 11/20 (55%) | 11/20 (55%) |
| No results | 7/20 (35%) | 7/20 (35%) |

Automatic-selection accuracy here covers only two exact-SKU queries, or 10% of the fixture. Reliability on other queries remains unmeasured.

### Per-query comparison

Scores are the rounded values read from the serialized tool response. A dash means the tool returned no candidate. The last column applies to both runs.

| Query | Expected ID | Initial first ID | Initial score | Tuned first ID | Tuned score | Status in both | Top-1 in both |
|---|---|---|---:|---|---:|---|---|
| `hex bolt m12 50` | `P-0001` | `P-0001` | 0.3419 | `P-0001` | 0.3328 | Clarify | Correct |
| `FST-HB-M12X50` | `P-0001` | `P-0001` | 0.6684 | `P-0001` | 0.6021 | Selected | Correct |
| `18 watt led panel` | `P-0032` | `P-0032` | 0.4088 | `P-0032` | 0.4355 | Clarify | Correct |
| `heavy duty galvanised hex bolt m12` | `P-0002` | `P-0002` | 0.3591 | `P-0002` | 0.3760 | Clarify | Correct |
| `CBL-PVC-25` | `P-0011` | `P-0011` | 0.6939 | `P-0011` | 0.6327 | Selected | Correct |
| `mcb 63 amp c curve` | `P-0024` | `P-0024` | 0.3974 | `P-0024` | 0.4129 | Clarify | Correct |
| `armoured cable 6mm` | `P-0022` | `P-0022` | 0.3795 | `P-0022` | 0.3854 | Clarify | Correct |
| `brass cable gland pg16` | `P-0018` | `P-0018` | 0.5092 | `P-0018` | 0.5335 | Clarify | Correct |
| `TORQMAX` | `P-0043` | `P-0042` | 0.5887 | `P-0042` | 0.5065 | Clarify | Miss |
| `wd40` | `P-0055` | — | — | — | — | No result | Miss |
| `elcb` | `P-0026` | — | — | — | — | No result | Miss |
| `hard hat with vents` | `P-0049` | — | — | — | — | No result | Miss |
| `rust loosener can` | `P-0055` | — | — | — | — | No result | Miss |
| `disposable hand protection` | `P-0050` | `P-0029` | 0.1818 | `P-0029` | 0.1781 | Clarify | Miss |
| `fluorescent worker jacket` | `P-0052` | — | — | — | — | No result | Miss |
| `spike arrestor for switchboard` | `P-0029` | — | — | — | — | No result | Miss |
| `dynabolt` | `P-0007` | — | — | — | — | No result | Miss |
| `tape measure 5m` | `P-0041` | `P-0041` | 0.3879 | `P-0041` | 0.3955 | Clarify | Correct |
| `8 way distribution board` | `P-0028` | `P-0028` | 0.4549 | `P-0028` | 0.4458 | Clarify | Correct |
| `steel toe boots size 7` | `P-0053` | `P-0053` | 0.4435 | `P-0053` | 0.4681 | Clarify | Correct |

### Failure lists and transitions

The full failing-query list is identical for both runs: `TORQMAX`, `wd40`, `elcb`, `hard hat with vents`, `rust loosener can`, `disposable hand protection`, `fluorescent worker jacket`, `spike arrestor for switchboard`, and `dynabolt`. None moved from incorrect to correct, and none moved from correct to incorrect.

### Recommended application default

Keep **`0.50S + 0.25K + 0.20E + 0.05B`** as the default. The alternative produced no measured gain in ranking, selection safety, or clarification frequency. The initial weights also put both tested exact SKUs farther above the `0.55` automatic-selection cutoff. That extra score headroom describes these examples only.

The same 20 queries informed the tuning choice and measured the tuned configuration. These results describe the fixed fixture. Estimating generalization requires separate, unseen queries. The fixture also illustrates two distinct problems: increasing a weight cannot create missing vocabulary overlap, and lowering a threshold would expose some weakly ranked candidates along with the correctly ranked weak surge-device result.

## Reproduction

From the project root in the pinned virtual environment, use fresh output paths so the original snapshots are preserved.

```powershell
.\.venv\Scripts\python.exe -B -m eval.run_search --output eval/recheck_before.json
.\.venv\Scripts\python.exe -B -m eval.run_search --output eval/recheck_after.json --semantic-weight 0.60 --keyword-weight 0.15
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

Both snapshots contain 20 queries, the same catalog and query hashes, and the same package versions. Their configuration diff consists only of `semantic_weight` and `keyword_weight`. The application default remains the initial formula. The regression suite ran 69 tests with 68 passes and the known category-filter expected failure. It reproduced the original 10/20 keyword baseline. Protected files and prior tests matched their starting SHA-256 hashes.
