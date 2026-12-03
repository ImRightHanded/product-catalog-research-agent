# Product Catalog Research Agent

A terminal agent for finding products in a supplied catalog of 63 products across 10 categories. Search combines local TF-IDF similarity with name and SKU matching, returns scored candidates, and automatically selects a sufficiently clear match. For ambiguous results, reply with the option number or exact product ID. Use product details to check price, stock, and description. Ask to add a verified selection and view the saved shortlist with running totals.

**Progressive disclosure.** The initial prompt contains category names and counts. When asked for products in a category, the agent can call `load_category_info` and follow its continuation offsets. Category listings are read-only. `Electrical` and `Electricals` are separate catalog categories.

## Project structure

| Path | Contents |
| --- | --- |
| `main.py` | Async terminal CLI and Groq configuration |
| `research_agent/agent.py` | LangChain agent factory, system prompt, model and tool middleware |
| `research_agent/services.py` | Detached catalog snapshot, hybrid scoring, and async retrieval |
| `research_agent/tools.py` | Four mandatory tools and the optional category tool |
| `research_agent/state.py` | Agent state and shortlist reducer |
| `catalog/`, `data/products.json` | Supplied backend and product data |
| `eval/` | Fixed queries, offline runner, saved results, and evaluation report |
| `tests/` | Backend contract, retrieval, tools, state, agent, CLI, and bonus tests |
| `docs/demo.md` | Three required live transcripts and the optional bonus transcript |

## Setup and offline tests

Tested on Windows x64 with **Python 3.14.6**, `langchain==1.0.4`, and `langgraph==1.0.3`. From PowerShell at the project root, use Python 3.14.6 to create a virtual environment and install the requirements.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

The tests use scripted models and mock HTTP responses. Tests and evaluations run without an API key. The suite marks the supplied backend's category-filter defect as one expected failure.

## Run the live CLI

Sign in to GroqCloud, confirm your organization is on the Free plan, and create a project API key. The CLI cannot infer the billing plan from a key. [GroqCloud API keys](https://console.groq.com/keys)

In PowerShell, enter the key at the masked prompt. The CLI reads configuration from environment variables. The `finally` block clears `GROQ_API_KEY` when the CLI exits.

```powershell
$env:GROQ_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'GroqCloud Free API key' -AsSecureString)).Password
try {
    .\.venv\Scripts\python.exe -B main.py --live
} finally {
    Remove-Item Env:GROQ_API_KEY -ErrorAction SilentlyContinue
}
```

Without `--live`, the CLI prints help. The default is `openai/gpt-oss-120b` with `low` reasoning effort through Groq Chat Completions. The optional `GROQ_MODEL` setting accepts `openai/gpt-oss-120b` or `openai/gpt-oss-20b`. The optional `GROQ_REASONING_EFFORT` setting accepts `low`, `medium`, or `high`. The CLI disables tracing and automatic retries. If Groq returns HTTP 429, follow the wait time shown or check your organization's limits. [GroqCloud rate limits](https://console.groq.com/docs/rate-limits)

Type `exit` or `quit` to leave. Selection and shortlist state persist across turns in memory and are cleared when the process exits. An addition must be a positive whole number, with a maximum of 1,000,000 units per addition and per product after merging. If a provider error interrupts the reply after an addition is saved, the CLI reports the committed quantity.

## Reproduce the evaluation

Use fresh output files to preserve both saved snapshots. The commands below write to the system temporary directory.

```powershell
$evalRun = [guid]::NewGuid().ToString()
.\.venv\Scripts\python.exe -B -m eval.run_search --output (Join-Path ([IO.Path]::GetTempPath()) "catalog-$evalRun-before.json")
.\.venv\Scripts\python.exe -B -m eval.run_search --output (Join-Path ([IO.Path]::GetTempPath()) "catalog-$evalRun-after.json") --semantic-weight 0.60 --keyword-weight 0.15
```

| Search configuration | Top-1 on the 20 fixed queries |
| --- | ---: |
| Supplied backend keyword baseline | 10/20 (50%) |
| Initial hybrid, used by the CLI | 11/20 (55%) |
| Hybrid after one weight change | 11/20 (55%) |

Each hybrid run selected two exact-SKU matches automatically, both correct. The evaluation exercised the search tool directly with no chat model. See the query-level results, score changes, and misses in the [evaluation report](eval/report.md), and the user-visible conversations and tool evidence in the [live demo transcripts](docs/demo.md).

The [technical write-up](docs/writeup.md) covers the scoring decisions, backend verification, evaluation, and shortlist authorization.

## Known limitations

- The supplied `CatalogService.search()` sometimes returns products outside the requested category. Its async method runs ranking on the event-loop thread. Returned rows share mutable references with the catalog and edits can leave its keyword index stale. Legacy pagination rounds offsets to a page and can repeat the last page for an oversized offset. The agent uses a detached snapshot, filters category listings directly, and runs hybrid ranking on a worker thread.
- TF-IDF relies on shared words and character fragments. Unseen synonyms, acronyms, and different spellings of measurements can produce weak matches or reorder near ties. The evaluation reuses the same 20 queries before and after tuning.
- The prompt instructs the model to read the shortlist fresh and base recommendations on current tool results, but the model can still skip a lookup or misstate a result. Selected IDs and shortlist authorization are enforced in code.
- Tool replies are capped at 2,000 characters. Search uses compact candidates, very long descriptions are shortened, and longer shortlist and category results are paginated. Unknown prices and stock remain unknown. A shortlist with unpriced items reports known subtotals.
