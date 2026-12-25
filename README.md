# Lingva-Analyze

A research-oriented document analysis system for comparative study of German regional variants (DE / AT / CH). It combines morphological indexing, a database-driven parameter matrix, database-grounded LLM comparison and a reproducible evaluation harness.

> **Status:** working research prototype. It is not a production-ready service; current limitations are listed below and detailed in [docs/limitations-and-roadmap.md](docs/limitations-and-roadmap.md).

## Project Overview

A linguist studying regional variation in official German-language documents needs to answer questions such as:

- which words are regional variants of the same concept (`Jänner` ↔ `Januar`, `Marille` ↔ `Aprikose`, `Bundesheer` ↔ `Bundeswehr`, `Velo` ↔ `Fahrrad`)?
- which country-specific institutions or legal terms are functional equivalents (`Bundestag` ↔ `Nationalrat`, `Grundgesetz` ↔ `Bundesverfassung`)?
- which words change meaning across countries (`Gymnasium`: secondary school in DE/AT, sports hall in CH)?
- how are modality, gender forms, legal references and rare words distributed in the corpus (matrix parameters P1–P9, FREQ, STAT-YEARS)?

The system ingests `.txt`, `.pdf` and `.docx` documents, builds a relational lexical index with sentence/page coordinates, runs either a parameter matrix or a document-to-document comparison, and exports findings (CSV/XLSX) for qualitative analysis. The final dissertation-level interpretation stays with the researcher; the system finds and structures evidence.

## Engineering Challenge

- **Real documents are messy.** Multi-page PDFs contain running headers, page numbers, table-of-contents dot leaders, hyphenated line breaks and tables; all of it has to be cleaned before NLP or it pollutes the vocabulary.
- **Morphology matters.** Searching by surface form misses `gemusst`/`musste` when the researcher asks for `müssen`; at the same time exact surface forms must be preserved for suffix analysis (`-in` / `-innen`) and highlighting.
- **Context must be recoverable.** A hit is only useful if it can be traced back to the sentence and page where it occurred, in the original wording.
- **Lexical equivalence is not dictionary lookup.** Seeded dictionaries cover only what is already known; a dictionary-independent search is needed, but an LLM cannot be trusted as the only source of truth.
- **LLMs hallucinate.** An LLM asked to find pairs can propose terms that do not exist in either document or invent equivalents between unrelated words.
- **LLM costs grow with input.** Sending whole documents (tens of pages each) into prompts is unbounded and noisy; candidate selection has to be bounded and explainable.
- **Quality must be measurable.** Without a labelled dataset and a stage-by-stage funnel, "the comparison looks better" is not an engineering statement.

## Key Technical Decisions

1. **Relational lexical index** — occurrences (`token_id`, `sentence_id`, `position`, `word_form`) are stored in a normalized schema instead of JSON/in-memory maps. Queries, contexts and frequency statistics are SQL; the index is rebuilt from the database on demand. → [ADR-0001](docs/adr/0001-relational-lexical-index.md)
2. **Discovery → Grounding → Verification** — the LLM proposes pairs and regionalisms; grounding resolves every term against the real document index and drops non-existent ones; deterministic filters and a batched verification step (real contexts, `temperature=0.0`) confirm or reject. → [ADR-0002](docs/adr/0002-llm-discovery-grounding-verification.md)
3. **Adaptive candidate selection** — distinctive lemmas are chosen by frequency asymmetry (unique or ≥5× relative frequency), ranked with a compound-noun bonus, and capped adaptively (`clamp(290·(n/5000)^0.3, 120, 600)` per side) with overflow, rare-term and anchor layers. → [ADR-0003](docs/adr/0003-adaptive-candidate-selection.md)
4. **Deterministic orthographic filtering** — `ß ↔ ss` pairs are detected on surface forms without an LLM and gated by Swiss participation, so they neither consume LLM budget nor produce false positives for DE ↔ AT. → [ADR-0004](docs/adr/0004-deterministic-orthographic-filtering.md)
5. **Database-driven query matrix** — parameter definitions (markers, query type, overrides) live in the database; the engine dispatches on one of 8 query types, so new parameters are data, not code. → [ADR-0005](docs/adr/0005-database-driven-query-matrix.md)

Additional decisions: hybrid P7 semantic-shift detection (rules → spaCy vectors → batched LLM, [ADR-0006](docs/adr/0006-hybrid-semantic-shift-detection.md)) and documented architecture evolution/legacy components ([ADR-0007](docs/adr/0007-architecture-evolution-and-legacy-components.md)).

## Architecture at a Glance

```mermaid
flowchart LR
    User["Researcher"] --> SPA["Vue 3 SPA"]
    SPA -->|"/api/v1"| API["FastAPI"]
    API --> Ingest["Ingestion + spaCy NLP"]
    API --> Matrix["Matrix engine<br/>P1-P9, FREQ, STAT-YEARS"]
    API --> Compare["Compare engine<br/>candidates + deterministic layers"]
    API --> Dicts["Dictionary subsystem"]
    API --> LLM["LLM layer"]
    Ingest --> DB[("PostgreSQL / SQLite")]
    Matrix --> DB
    Compare --> DB
    Compare --> LLM
    Dicts --> DB
    LLM -->|"Discovery / Verification"| Compare
    API --> Export["CSV / XLSX export"]
```

Flow: upload → text extraction → spaCy → relational index → candidate selection → LLM Discovery → Grounding → Verification → review/export.

Full context, container and component views, data flow and trade-offs: [docs/architecture.md](docs/architecture.md). Diagrams: [system-context](docs/diagrams/system-context.mmd), [architecture](docs/diagrams/architecture.mmd), [ingestion-flow](docs/diagrams/ingestion-flow.mmd), [llm-comparison-flow](docs/diagrams/llm-comparison-flow.mmd), [data-model](docs/diagrams/data-model.mmd).

## Technology Stack

| Area | Technologies (in use) |
|---|---|
| **Backend** | Python, FastAPI, SQLAlchemy, Alembic, uvicorn |
| **Frontend** | Vue 3, Vite, TypeScript, Pinia, axios, Tailwind CSS v4, ECharts (`vue-echarts`), `vue-router`, `vue-sonner`, `lucide-vue-next`, `splitpanes`, `diff-match-patch`, `@tanstack/vue-table` |
| **NLP** | spaCy, `de_core_news_sm` (model switchable via `SPACY_MODEL`) |
| **Database** | PostgreSQL (target), SQLite (tests/evaluation) |
| **LLM** | OpenAI-compatible API (`openai` SDK); providers: TokenRouter, OpenAI, Anthropic, DeepSeek, Groq, OpenRouter, local Ollama, Custom |
| **Document processing** | PyMuPDF (PDF text + tables), python-docx, BeautifulSoup, Playwright/Camoufox (glossary sites) |
| **Testing & evaluation** | pytest, `scripts/eval_discovery.py`, labelled datasets in `data/eval/` |
| **Legacy (not in current main path)** | Streamlit UI (`src/ui/app.py`), embedder ranker (`src/analysis/regional_synonyms.py`, `bge-m3` not installed) |

## Evaluation Results

The comparison contour is evaluated by `scripts/eval_discovery.py` on two labelled DE ↔ AT datasets (29 + 10 and 15 + 10 cases) with a stage-by-stage funnel: Distinctive Recall → Discovery Recall → Grounded Recall → Verification P/R/F1, plus FN loss stages and `hard_negatives_passed`. Details: [docs/evaluation.md](docs/evaluation.md).

The numbers below are **Reported** — recorded by the project's earlier evaluation runs and stored in `docs/eval_discovery_v5*.json`. They were **not independently re-run** for this documentation:

| Dataset | Precision | Recall | F1 | Hard negatives passed |
|---|---:|---:|---:|---:|
| Synthetic (v5 contour) | 1.0000 | 0.8621 | 0.9259 | 0 |
| Realistic (v5 contour) | 0.7333 | 0.7333 | 0.7333 | 0 |
| Live DE ↔ AT pair (manual acceptance) | — | — | 0.90 (9/10 pairs) | — |

Current workspace check (Measured during this documentation pass): `pytest tests/ -q` → 263 passed; `npm --prefix frontend run build` (strict `vue-tsc`) → success. Live LLM metrics depend on the configured provider and are not reproduced here.

## Current Limitations

- **In-memory state:** comparison cache (`run_id`, TTL 30 min, LRU 50), compare jobs and upload task statuses live in process memory — lost on restart and not shared across workers. See [limitations §1.1](docs/limitations-and-roadmap.md#11-architecture).
- **No CI/CD and no application container:** tests and `npm run build` are run manually; `docker-compose.yml` provides only PostgreSQL. See [limitations §1.3](docs/limitations-and-roadmap.md#13-infrastructure).
- **PostgreSQL path not fully validated in the live environment:** tests and evaluation use SQLite; live PostgreSQL migrations were not re-verified in this documentation pass.
- **spaCy lemmatization gaps:** `de_core_news_sm` does not lemmatize some German plurals (`Spitäler`, `Erdäpfel`), which removes a few realistic gold pairs at the candidate stage; `de_core_news_lg` is supported via `SPACY_MODEL`.
- **Legacy components remain:** Streamlit fallback UI, the old embedder ranker (`regional_synonyms.py`), the prototype in-memory indexer and several legacy API routes. They are not part of the current main path (see [ADR-0007](docs/adr/0007-architecture-evolution-and-legacy-components.md)).
- **No performance/cost measurements:** there is no token accounting in LLM calls and no benchmark for a 100-page scenario; the methodology is defined, numbers are Unknown ([evaluation §6](docs/evaluation.md#6-unit-economics-methodology)).
- **No OCR:** scanned PDFs produce no text.

## Quick Start

> **New here?** Follow the verified step-by-step walkthrough: [docs/getting-started.md](docs/getting-started.md) — prerequisites, SQLite or PostgreSQL setup, migrations and seeds, SPA build, a 5-minute demo using the synthetic samples in [`examples/`](examples/) (`demo_de.txt`, `demo_at.txt`, `demo_ch.txt`), and troubleshooting. No LLM key is required to start.

```bash
# 1. Dependencies (spaCy de_core_news_sm wheel is included in requirements)
pip install -r requirements.txt

# 2. Environment (.env): DATABASE_URL, SPACY_MODEL (optional), LLM_API_KEY (optional)

# 3. Database
docker-compose up -d              # PostgreSQL
alembic upgrade head

# 4. Initial data
python src/db/seed_dictionary.py                              # regional seed words
curl -X POST http://localhost:8000/api/v1/parameters/seed     # matrix presets

# 5. Run
uvicorn src.api.main:app --reload                              # API :8000
cd frontend && npm install && npm run dev                      # SPA :5173 (proxy /api -> :8000)
# or production-style single server:
cd frontend && npm run build && cd .. && uvicorn src.api.main:app   # SPA + API on :8000

# Tests
python -m pytest tests/ -q
```

`run_all.sh` starts migrations, seed, FastAPI and the legacy Streamlit UI (`src/ui/app.py`) with SQLite fallback.

## Repository Structure

```
src/api/           FastAPI (/api/v1), legacy routes, SPA hosting, in-memory cache/jobs
src/parser/        Text extraction and normalization (TXT/PDF/DOCX)
src/nlp/           spaCy processing and sanitization
src/db/            Models, CRUD, Alembic migrations, dictionary seed
src/query/         Matrix engine, comparison candidate engine, export (CSV/XLSX)
src/analysis/      LLM pipeline (Discovery/Grounding/Verification), P7, LLM filter, LLM settings
src/dictionaries/  Glossary parsers, validation, sync
src/services/      Document processing pipeline
frontend/          Vue 3 + Vite SPA
scripts/           eval_discovery.py (current eval), e2e_eval.py (legacy), eval_gold01.py
tests/             pytest suite
docs/              Architecture, data model, evaluation, limitations/roadmap, ADRs, diagrams
data/eval/         Labelled DE/AT datasets (synthetic, realistic)
examples/          Synthetic demo documents (DE/AT/CH) for the Getting Started walkthrough
```

## Documentation Navigation

| Document | Contents |
|---|---|
| [docs/getting-started.md](docs/getting-started.md) | Verified step-by-step local run: setup, seeds, SPA, demo walkthrough, troubleshooting |
| [docs/architecture.md](docs/architecture.md) | System context, containers, components, data flow, trade-offs, current vs. legacy |
| [docs/data-model.md](docs/data-model.md) | ER model, entities, indexes, storage rules, data lifecycle |
| [docs/evaluation.md](docs/evaluation.md) | Datasets, metrics, FN funnel, reported results, unit-economics methodology |
| [docs/limitations-and-roadmap.md](docs/limitations-and-roadmap.md) | Categorized limitations, technical debt, Must/Should/Could roadmap |
| [docs/adr/](docs/adr/) | Architecture Decision Records 0001–0007 |
| [docs/diagrams/](docs/diagrams/) | Mermaid sources (context, architecture, ER, ingestion, LLM comparison) |
| [AUDIT.md](AUDIT.md) | Historical project audit (Russian; kept for history) |


