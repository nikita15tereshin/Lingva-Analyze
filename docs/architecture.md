# Architecture

This document describes the **actual** implementation of Lingva-Analyze: a research prototype for comparative analysis of German regional variants (DE / AT / CH). It separates current components from legacy ones explicitly.

Related documents: [README](../README.md) · [Data Model](data-model.md) · [Evaluation & Benchmarks](evaluation.md) · [Limitations & Roadmap](limitations-and-roadmap.md)

ADRs: [0001](adr/0001-relational-lexical-index.md) · [0002](adr/0002-llm-discovery-grounding-verification.md) · [0003](adr/0003-adaptive-candidate-selection.md) · [0004](adr/0004-deterministic-orthographic-filtering.md) · [0005](adr/0005-database-driven-query-matrix.md) · [0006](adr/0006-hybrid-semantic-shift-detection.md) · [0007](adr/0007-architecture-evolution-and-legacy-components.md)

Diagrams: [system-context.mmd](diagrams/system-context.mmd) · [architecture.mmd](diagrams/architecture.mmd) · [ingestion-flow.mmd](diagrams/ingestion-flow.mmd) · [llm-comparison-flow.mmd](diagrams/llm-comparison-flow.mmd)

## 1. System Context

```mermaid
flowchart LR
    Researcher["Researcher / Linguist"]
    SPA["Vue 3 SPA"]
    API["FastAPI Backend<br/>/api/v1 + legacy routes"]
    DB[("PostgreSQL<br/>(SQLite in dev/tests)")]
    SpaCy["spaCy de_core_news_sm"]
    LLM["OpenAI-compatible LLM provider"]
    DictSites["DE/AT/CH glossary sites"]

    Researcher -->|"upload, metadata, parameters"| SPA
    SPA -->|"REST /api/v1"| API
    API --> DB
    API --> SpaCy
    API --> LLM
    API --> DictSites
    API -->|"pairs, regionalisms, hits, CSV/XLSX"| SPA
```

- **User:** a linguist who uploads documents from DE/AT/CH, runs the parameter matrix and document comparisons, reviews results and exports them.
- **Inputs:** `.txt`, `.pdf`, `.docx` documents with optional metadata (country, type, external code); analysis parameters (matrix presets or custom); optional LLM configuration (provider, model, key).
- **Outputs:** comparison findings (lexical pairs, regionalisms, orthographic variants, shared/unique vocabulary, frequency divergence), matrix hits with contexts, CSV/XLSX exports, dashboard aggregates.
- **External systems:** an OpenAI-compatible LLM provider and 15 glossary websites (HTTP and headless browser for JS-rendered pages).
- **Boundary:** the system prepares structured evidence and exports; the final qualitative analysis (dissertation interpretation) is performed by the researcher outside the system.

## 2. Application Architecture

| Container | Technology | Responsibility | Status |
|---|---|---|---|
| **API server** | FastAPI, SQLAlchemy, uvicorn | Owns business logic; exposes `/api/v1/*` and legacy routes; hosts the SPA build | Current |
| **SPA** | Vue 3, Vite, TypeScript, Pinia, axios, Tailwind CSS v4, ECharts | Primary UI: Documents, Compare, Dashboard, Matrix, Dictionaries, Settings | Current |
| **Streamlit UI** | Streamlit | Fallback UI that accesses DB/domain modules directly | Legacy |
| **NLP/Ingestion** | PyMuPDF, python-docx, spaCy | Text extraction, normalization, tokenization, lemmatization, index persistence | Current |
| **Comparison engine** | Python, SQLAlchemy | Distinctive candidate selection, deterministic layers, LLM pipeline | Current |
| **Matrix engine** | Python, SQLAlchemy | Data-driven parameters (P1–P9, FREQ, STAT-YEARS) producing `hits` | Current |
| **LLM layer** | `openai` SDK | Discovery/Verification, P7 disambiguation, P1/P3/P9 filtering, document qualitative analysis | Current (needs a configured key) |
| **Dictionary subsystem** | httpx/requests, BeautifulSoup, Playwright/Camoufox | Parse 15 glossary sources, validate, stage and approve entries | Current (best-effort parsing) |
| **Database** | PostgreSQL (target), SQLite (tests/eval) | Relational corpus index, hits, dictionaries | Current |

The SPA calls only `/api/v1/*`; legacy root routes (`/upload`, `/export/*`, `/dictionary/*`, `POST /api/compare`) remain for backward compatibility and for the Streamlit UI. When `frontend/dist` exists, FastAPI serves static assets and falls back to `index.html` for client routes, never intercepting `/api*` or legacy prefixes.

## 3. Key Components

### 3.1 Document Ingestion and Normalization

- **Files:** `src/parser/reader.py`, `src/nlp/sanitize.py`, `src/services/document_service.py`.
- **Inputs:** uploaded file (path or in-memory stream) and filename.
- **Outputs:** list of `(page_number, normalized_text)` pairs.
- **Pipeline:**
  - PDF: PyMuPDF page text plus `find_tables()` output converted to `header: value` lines; table lines already present in page text are not duplicated; TOC leader lines and running headers/footers are stripped before NLP; German hyphenation across line breaks is resolved (`dehyphenate_german`).
  - DOCX: paragraphs plus table rows joined with `;`.
  - TXT: plain UTF-8.
  - All formats pass `sanitize_text`: control characters, soft hyphens and zero-width characters removed, whitespace normalized; case is preserved (spaCy relies on capitalization for noun detection).
- **Constraints:** OCR is not performed (scanned PDFs produce no text); table extraction is best-effort (`try/except pass`).

### 3.2 NLP Processing and Indexing

- **Files:** `src/nlp/processor.py`, `src/db/crud.py`.
- **Pipeline:** long text is split into chunks of 80,000 characters on sentence/word boundaries, processed by `nlp.pipe`, split into sentences, and each token is stored as `(word, lemma, pos)`. Nouns/proper nouns get a capitalized lemma if spaCy returns lowercase (`_restore_lemma_capitalization`).
- **Persistence:** one transaction per document; tokens are upserted in batches of 500 on `(lemma, pos)`; sentences are inserted; `lexical_index` rows are bulk-inserted in chunks of 5000 with `position` counted over non-punctuation words and the original `word_form`.
- **Constraints:** single-process spaCy; no background queue; a large PDF blocks the background task (upload response is immediate, status is polled). Lemma quality depends on the model (`de_core_news_sm` default, `SPACY_MODEL` switchable).

### 3.3 Comparison Candidate Engine

- **Files:** `src/query/compare.py`.
- **Responsibilities:**
  - unique lemmas per side and shared vocabulary (`find_unique_lemmas`, `_collect_shared_vocabulary`, `_collect_exact_matches`);
  - distinctive lemma selection by frequency asymmetry (`select_distinctive_lemmas`) with adaptive cap `clamp(290*(n/5000)^0.3, 120, 600)`, compound bonus and layout-fragment demotion;
  - overflow layer (up to 5000 per side) and anchor terms (top nouns + strongly skewed shared terms);
  - deterministic orthographic pairs `ß ↔ ss` on surface forms, gated by CH participation;
  - deterministic dictionary pairs from the approved dictionary;
  - frequency divergence layer (shared terms heavily skewed to one side).
- **Output:** compare result dictionary with `semantic_candidates` (distinctive lists, overflow, anchors, orthographic pairs, counts). **No embedder is used.**

### 3.4 LLM Comparison Pipeline

- **Files:** `src/analysis/compare_llm.py`.
- **Discovery:** candidate terms are split into deterministic batches (single `BOTH` batch up to 140 terms per side; otherwise cross chunks `A→B` and `B→A` of 140 terms with the full opposite list). Prompt rules require exact terms from the lists, a fixed relation taxonomy, and Russian-language explanations. Output is strict JSON (`pairs`, `regionalisms`); malformed JSON is retried once per batch.
- **Grounding:** every proposed term is resolved against the document index (`_resolve_grounded_lemma` with a surface-to-lemma map); non-existent terms are dropped; regionalisms require `freq_other == 0`. Deterministic filters reject domain/URL terms, geo pairs, inflection artifacts and anchor-to-anchor pairs.
- **Verification:** grounded items are sent in batches of 15 with up to two real sentence contexts (250 chars each); the LLM returns `verified` and a refined `relation_type`; rejected items are collected for the `Filtered_Pairs` sheet.
- **Cross-cutting:** `temperature=0.0`, optional cancellation check between batches, retry callback for transient LLM errors, progress callbacks for the API job reporter.
- **Constraints:** LLM calls require a configured API key; there is no token accounting; quality depends on the model.

### 3.5 Parameter Matrix Engine

- **Files:** `src/query/engine.py`, `src/query/defaults.py`, `src/analysis/llm_filter.py`.
- **Model:** parameters are database rows (`QueryParameter`), not code; the engine dispatches on `query_type` to one of 8 runners (`LEMMA_SET`, `LEMMA_AND`, `WORD_REGEX`, `TEXT_REGEX`, `LEXICAL_PAIR`, `DICTIONARY`, `FREQUENCY_RANGE`, `SEMANTIC_SHIFT`).
- **Scoping:** a run can be limited by documents or countries; previous hits in the scope are replaced. `FREQUENCY_RANGE` accepts per-run overrides (`min_freq`, `max_freq`, `min_letters`).
- **Presets:** P1–P9, `STAT-YEARS`, `FREQ-1-5`; seeding is idempotent and upgrades legacy marker sets of P1/P3/P9 in place.
- **P9 specifics:** structured marker `{pattern: "(?:in|innen)$", pos: ["NOUN","PROPN"], min_letters: 4, exclude: ["in"]}` — only nouns, longer than 3 letters, standalone `in` excluded.
- **LLM filter:** for P1 (deontic modality) and P3 (possibility/epistemic) hits are filtered by an LLM in sentence batches, but **only hits of modal verbs** (`sollen`, `müssen`, `dürfen`, `mögen`, `können`) are sent; non-modal markers (`erforderlich`, `notwendig`, `wahrscheinlich`, `vielleicht`, `wohl`) are never rejected. P9 sends unique words with one context each to separate feminine nouns from homonyms (`Berlin`, `Medizin`). Rejected hits stay in the database with `resolution = llm_rejected`, so the filter can be reset.
- **Constraints:** LLM filtering is available only for P1, P3 and P9; runs are synchronous HTTP requests.

### 3.6 P7 Semantic Shift Disambiguation

- **Files:** `src/analysis/semantic.py`.
- **Cascade:** collocation rules (from `semantic_shifts`) → spaCy token-vector similarity to reference examples (background-corrected cosine, thresholds 0.45 / margin 0.10, disable via `SEMANTIC_USE_VECTORS=0`) → one batched LLM call for the remaining `llm_pending` hits.
- **Output:** `Hit.resolution` = `rule` / `vector` / `llm` / `llm_pending`; `resolution_stats` reports the distribution.

### 3.7 Dictionary Subsystem

- **Files:** `src/dictionaries/*` (registry of 15 sources, HTML/PDF/API extractors, headless browser fallback, validator, sync, glossary).
- **Flow:** `sync` parses a source into `DictionaryEntry` (status `pending`, or `rejected_germanism` for the Austrian police glossary validator), records `last_status`/`last_error` on `dictionary_sources`; approval moves entries to `regional_dictionary`.
- **Constraints:** selectors depend on external site markup; JS-heavy sites require headless rendering; no scheduled sync.

### 3.8 API Layer

- **Files:** `src/api/v1.py` (SPA API), `src/api/main.py` (legacy routes, SPA hosting), `src/api/cache.py` (in-memory cache and compare jobs).
- **Endpoints (selection):** documents CRUD, upload + status polling, KWIC, compare (sync + async jobs + cancel + XLSX export), triple compare, matrix parameters/run/statistics/pending/disambiguate/llm-filter, exports, semantic shifts, dictionaries, LLM settings.
- **Async compare:** `POST /api/v1/compare/jobs` returns `job_id`; a daemon thread runs the pipeline and reports stage/percent/retry; the UI polls `GET /api/v1/compare/jobs/{job_id}`; cancellation is checked between batches; results are cached in memory (`run_id`, TTL 30 min, LRU 50).
- **Constraints:** cache, jobs and upload task statuses are in-process (lost on restart, not shared between workers).

### 3.9 Frontend (SPA) and Legacy UI

- **SPA:** six views (`Documents`, `Compare`, `Dashboard`, `Matrix`, `Dictionaries`, `Settings`), Pinia stores (`documents`, `reference`, `ui`, `jobs`). Background work (document upload/indexing progress, compare polling, bulk matrix run with optional LLM filtering) lives in `frontend/src/stores/jobs.ts` so it continues across tab switches; `<KeepAlive>` preserves filters, tables, expanded groups and the selected document; activated views refresh the document list without resetting state. Active background tasks are indicated by a small spinner next to the corresponding navigation item.
- **Streamlit (legacy):** `src/ui/app.py` calls database and domain modules directly; it is kept as a fallback until final manual acceptance of the SPA.

## 4. Data Flow

The primary end-to-end scenario:

1. **Upload** — `POST /api/v1/documents` stores the file and starts background processing; the SPA polls `/api/v1/status/{task_id}` and shows progress (`onUploadProgress` + indexing stage).
2. **Extraction → NLP → Indexing** — see [ingestion-flow.mmd](diagrams/ingestion-flow.mmd): tables/page noise cleanup → chunking → spaCy → batched persistence into `documents`/`sentences`/`tokens`/`lexical_index`.
3. **Candidate generation** — `compare_documents` loads indexes, computes unique/shared/EXACT_MATCH vocabulary, dictionary regionalisms, deterministic orthographic pairs, distinctive candidates (adaptive cap), overflow, anchors, frequency divergence.
4. **LLM comparison** — see [llm-comparison-flow.mmd](diagrams/llm-comparison-flow.mmd): Discovery batches → grounding against the DB index → deterministic filters → Verification batches → verified pairs and regionalisms; result cached under `run_id`.
5. **Review and export** — the SPA shows tabs (pairs / orthography / regionalisms) with highlighted contexts; confirmed items can be saved to dictionaries; XLSX is built from the cached result; matrix hits are exported as CSV or matrix workbook.

## 5. Architecture Trade-offs

- **Relational index vs. in-memory JSON:** reproducible and queryable, but adds joins and an O(occurrences) index reconstruction per comparison (see ADR-0001).
- **Cascade filtering vs. full-corpus LLM:** bounded prompts and cost, at the price of potential recall loss at the candidate-selection stage (ADR-0002, ADR-0003).
- **Deterministic vs. LLM decisions:** orthography and count checks are deterministic and free; semantic equivalence is delegated to the LLM but always grounded in DB evidence (ADR-0002, ADR-0004).
- **Data-driven matrix vs. hard-coded parameters:** parameters are editable in the UI without code changes, but marker JSON is not schema-validated and complex parameter logic still branches in code (ADR-0005).
- **Dual UI:** SPA is the primary interface; Streamlit remains as a fallback that bypasses the API and is therefore not representative of the target architecture (ADR-0007).
- **In-memory cache and jobs:** simple and dependency-free for a single-process research tool, but not suitable for multi-worker deployments or restarts — listed as a limitation rather than a designed capability.

## 6. Current vs. Historical Components

| Area | Current | Historical / legacy |
|---|---|---|
| UI | Vue 3 SPA over `/api/v1` | Streamlit (`src/ui/app.py`) |
| Semantic ranking | Deterministic candidate selection + LLM Discovery → Grounding → Verification | Embedder-based ranker `rank_semantic_candidates` with `bge-m3` (`src/analysis/regional_synonyms.py`); `sentence-transformers` is not in dependencies |
| Index storage | Relational tables + `get_document_index_from_db` | In-memory/JSON prototype `src/index/indexer.py` |
| Dictionary matching | `src/dictionaries/glossary.py` | `src/analysis/matcher.py` (`classify_unique_words`) |
| Comparison evals | `scripts/eval_discovery.py` | `scripts/e2e_eval.py` |
| API | `/api/v1/*` | Legacy root routes in `src/api/main.py` |

See [ADR-0007](adr/0007-architecture-evolution-and-legacy-components.md) for the full legacy inventory.

