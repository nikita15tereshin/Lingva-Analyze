# Limitations & Roadmap

This document states the current maturity of Lingva-Analyze honestly: it is a working research prototype, not a production-ready platform. Each limitation is tied to a concrete implementation fact; the roadmap derives from those limitations.

Related: [README](../README.md), [architecture.md](architecture.md), [evaluation.md](evaluation.md), [ADR-0007](adr/0007-architecture-evolution-and-legacy-components.md).

## 1. Limitations

### 1.1 Architecture

| Limitation | Evidence | Impact |
|---|---|---|
| In-memory comparison cache and jobs | `src/api/cache.py`: `COMPARISON_TTL_SECONDS = 30*60`, `COMPARISON_MAX_ENTRIES = 50`, `CompareJob` registry in process memory | Results and job state are lost on restart and invisible to other workers; XLSX export requires a cached `run_id` or a repeated compare |
| Upload task statuses in memory | `src/api/main.py`: `TASK_STATUSES: dict[str, str]` | Status polling breaks after restart and with multiple workers |
| No horizontal scaling path for jobs | Background compare runs in a daemon thread launched from the request handler (`_launch_compare_job`) | One process handles both HTTP and pipeline compute; no queue/backpressure |
| Synchronous operations in some scenarios | Single-parameter matrix runs and LLM filtering are synchronous HTTP requests; document indexing runs in FastAPI `BackgroundTasks` (in-process) | Long operations tie up the request/worker; no cancellation for matrix/LLM-filter runs |
| Dual UI stacks | `frontend/` (current) + `src/ui/app.py` (legacy Streamlit accessing DB directly) | Two code paths to maintain; Streamlit bypasses the API layer |

### 1.2 Data and NLP

| Limitation | Evidence | Impact |
|---|---|---|
| spaCy `de_core_news_sm` lemmatizes some plural/compound forms incorrectly | e.g. `Spitäler`, `Erdäpfel`; documented in README and observed in the `realistic` eval (`not_in_distinctive`) | Some gold pairs are never candidates; switchable via `SPACY_MODEL` (e.g. `de_core_news_lg`), but the larger model is not the default |
| No OCR | `src/parser/reader.py` extracts text only (PyMuPDF); scanned PDFs produce empty text | Scanned documents cannot be analyzed |
| Punctuation not indexed | `PUNCT`/`SPACE` skipped in `save_nlp_data_to_db` | Punctuation-dependent queries are not supported |
| No corpus/run versioning | Reruns replace `hits` in scope; no run history table | Reproducing a historical matrix run requires rerunning it |
| Index reconstruction per comparison | `get_document_index_from_db` loads all occurrences of a document | O(occurrences) per comparison; acceptable for current corpus sizes, unmeasured for large corpora |
| JSON columns without schema validation | `query_parameters.markers`, `semantic_shifts.collocations/examples` | Invalid JSON/markers fail at runtime rather than at write time |
| Table extraction is best-effort | `page.find_tables()` wrapped in `try/except pass` | Complex PDF tables may be missing or flattened |

### 1.3 Infrastructure

| Limitation | Evidence | Impact |
|---|---|---|
| No CI/CD | no `.github` directory | Tests and frontend build are run manually |
| No container image for the application | `docker-compose.yml` defines only PostgreSQL (`db`) | Deployment steps are manual (`uvicorn`, `npm run build`, `alembic`) |
| Inconsistent DB configuration | `alembic.ini` uses a `{DB_PASSWORD}` placeholder; `docker-compose.yml` requires `POSTGRES_PASSWORD`; `src/db/session.py` reads `DATABASE_URL` | Onboarding friction; easy misconfiguration between PostgreSQL and SQLite |
| PostgreSQL path not fully validated in the live environment | README states SQLite is used in tests/eval; the project audit notes live PostgreSQL migrations had not been fully verified | Risk of dialect issues (partially mitigated by dialect-aware upserts) |
| No structured logging / monitoring | Logging is limited to `print` statements in a few places (`src/analysis/llm.py`, `compare_llm.py`) | Hard to diagnose long LLM runs in production-like use |

### 1.4 Integrations

| Limitation | Evidence | Impact |
|---|---|---|
| LLM provider integrations not covered by live tests | `tests/test_llm_retry.py`, `test_compare_llm.py`, `test_semantic_hybrid.py` mock the LLM | Real provider behavior (rate limits, JSON quality, token usage) varies |
| LLM quality depends on the chosen model | pipeline prompts rely on strict JSON; malformed JSON triggers one retry | Weaker models increase retries and reduce precision |
| Glossary parsers are fragile | selectors depend on external site markup; JS sites use headless browser | Sync failures are expected and tracked per source; manual selector maintenance |
| No scheduled dictionary sync | sync is triggered manually via API/UI | Dictionaries go stale unless synced |

### 1.5 Technical Debt

| Item | Evidence | Recommendation |
|---|---|---|
| Streamlit legacy UI | `src/ui/app.py` | Remove after SPA acceptance, or keep explicitly documented as fallback |
| Legacy embedding ranker | `src/analysis/regional_synonyms.py` (`rank_semantic_candidates`, `bge-m3`) not in the production path; only `normalize_ss`, `ALLOWED_POS`, `pos_compatible` are imported | Extract shared helpers and delete the ranker, or mark the module deprecated |
| Prototype in-memory indexer | `src/index/indexer.py` | Delete or move to examples |
| Dead helpers | `src/analysis/compare.py::print_comparison_table`; `src/analysis/matcher.py::classify_unique_words` | Remove after confirming no callers |
| Append-only `comparison_results` | `save_verified_compare_items` adds rows without dedup | Add dedup or a unique constraint before using it as a history |
| No benchmark for cost/performance | no token accounting in `complete_once` callers | Introduce call recorder + benchmark script (see [evaluation.md](evaluation.md#63-what-must-be-instrumented-proposed)) |
| Local/dev artifacts | `code_snapshot.txt`, `repomix-output.xml`, `lingva*.db` (gitignored or untracked) | Keep the repository clean; do not commit local DBs/snapshots |

## 2. Roadmap

Each item is tied to a limitation above.

### Must Have — reliability

1. **Persistent job/cache store** (PostgreSQL table or Redis) for compare jobs, matrix runs and upload statuses — replaces the in-memory registries in `src/api/cache.py` and `TASK_STATUSES` (limitation 1.1). Removes the single-worker constraint and restart loss.
2. **Unified configuration** (single env contract / `pydantic-settings`): one `DATABASE_URL`, consistent Alembic/compose/session behaviour (limitation 1.3).
3. **LLM call instrumentation** (tokens in/out, model, latency, stage) — prerequisite for cost control and unit economics (limitation 1.5, [evaluation.md](evaluation.md)).
4. **CI pipeline** (GitHub Actions): `pytest tests/ -q`, `npm --prefix frontend run build`, optional `scripts/eval_discovery.py --fake-llm` smoke on every push (limitation 1.3).
5. **PostgreSQL smoke validation** of migrations and the full compare path on real documents (limitation 1.3).

### Should Have — performance, quality, maintainability

6. **Benchmark script for the 100-page scenario** (parsing, NLP, indexing, candidate selection, LLM calls) storing JSON results under `docs/` (limitation 1.5; methodology in [evaluation.md](evaluation.md)).
7. **Model quality option:** document/validate `SPACY_MODEL=de_core_news_lg` on the `realistic` dataset to quantify the plural-lemma improvement (limitation 1.2).
8. **Expand gold datasets** beyond 29 + 15 pairs (target 30–50 pairs per language pair, including CH examples) and add cost-per-confirmed-pair reporting (evaluation).
9. **Deduplicate `comparison_results`** and consider storing confirmed verified items as run artifacts (limitation 1.5).
10. **Clean up legacy components:** remove `rank_semantic_candidates`/`bge-m3` leftovers and dead helpers; keep `normalize_ss`/`ALLOWED_POS` in a shared module (limitation 1.5).
11. **Graceful degradation and logging:** structured logging for LLM stages and glossary sync; clearer error surfaces for partial failures (limitation 1.3).

### Could Have — feature extension

12. **Dictionary sync scheduler** and selector health checks per source (limitation 1.4).
13. **Multilingual profiles** beyond German (editorial rules and prompts are German-specific today).
14. **Matrix parameter templates** (export/import parameter definitions as JSON with validation) — builds on ADR-0005.
15. **Cost/quality dashboard** for LLM runs (tokens per verified pair, rejection rates).
16. **Remove Streamlit** once the SPA is accepted (limitation 1.5).

## 3. Maturity Summary

| Aspect | Current maturity |
|---|---|
| Core research functionality (ingestion, index, matrix, compare, exports) | Working prototype, covered by tests |
| LLM pipeline | Working, deterministic settings, evaluated on small labelled sets (Reported) |
| UI | SPA functional; legacy Streamlit fallback remains |
| Reliability / operations | Prototype-level: in-memory state, no CI/CD, no container image for the app |
| Performance/cost measurement | Not instrumented; methodology defined, numbers Unknown |

