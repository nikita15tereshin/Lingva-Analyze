# ADR-0007: Architecture Evolution and Legacy Components

- **Status:** Retrospective / Informational (describes observed evolution, not a new design decision)
- **Date:** 2026-12
- **Related:** [docs/architecture.md](../architecture.md), [docs/limitations-and-roadmap.md](../limitations-and-roadmap.md)

## Context

The project started as a Streamlit research tool with an embedder-based semantic ranker (`bge-m3` via `sentence-transformers`) and an in-memory/JSON lexical index prototype. Over subsequent iterations the main comparison contour was rebuilt around LLM Discovery → Grounding → Verification without an embedder, the primary UI moved to a Vue 3 SPA, and a database-backed parameter matrix was added.

Git history and code comments confirm the direction of change (e.g. commits `548b40b`, `f166ca5`, `814cba6`, `aeb5003`, `9d4a7a2`, `b7be598`), but the repository does not contain a formal decision record for the migration. This ADR documents the observed end state so future contributors do not confuse legacy and current paths.

## Problem

Two UI stacks, an unused embedder ranker, an unused prototype indexer and several legacy API routes coexist in the repository. Without an explicit map, documentation and onboarding would mix historical and current architecture.

## Decision (observed, not newly decided)

The following components are **current**:

| Area | Current implementation |
|---|---|
| Primary UI | Vue 3 + Vite SPA (`frontend/`), REST `/api/v1/*` |
| Document ingestion | `src/parser/reader.py` (PyMuPDF, tables), `src/nlp/processor.py` (spaCy) |
| Persistent index | Relational model in `src/db/models.py` + `src/db/crud.py` |
| Comparison | `src/query/compare.py` (candidates, deterministic layers) + `src/analysis/compare_llm.py` (Discovery → Grounding → Verification) |
| Matrix parameters | `src/query/engine.py` + `src/query/defaults.py` |
| P7 semantic shifts | `src/analysis/semantic.py` (rules → spaCy vectors → LLM) |
| LLM filtering of matrix hits | `src/analysis/llm_filter.py` |
| Background tasks (frontend) | `frontend/src/stores/jobs.ts` |
| SPA hosting | FastAPI static + SPA fallback (`src/api/main.py`) |

The following components are **legacy / out of the main path**:

| Component | Status | Notes |
|---|---|---|
| Streamlit UI (`src/ui/app.py`) | Legacy fallback | Reads the database and domain modules directly; kept until final manual acceptance of the SPA (README). |
| Embedder-based ranker (`src/analysis/regional_synonyms.py`, `rank_semantic_candidates`) | Not used in the production comparison path | `bge-m3` / `sentence-transformers` are not in `requirements.txt` and are not called. Only `ALLOWED_POS`, `normalize_ss` and `pos_compatible` are still imported by current code. |
| `src/index/indexer.py` | Prototype utility | In-memory `{lemma: [(sent, pos)]}` builder; the source of truth is the relational index. |
| `src/analysis/compare.py` (`print_comparison_table`) | Utility | Used only by `find_unique_lemmas`; the print helper is dead code. |
| `src/analysis/matcher.py` (`classify_unique_words`) | Superseded | Dictionary lookup is done via `src/dictionaries/glossary.py` in current code. |
| `scripts/e2e_eval.py` | Legacy eval | Replaced by `scripts/eval_discovery.py` for the current contour. |
| Legacy root API routes (`POST /api/compare`, `/dictionary/*`, `/upload`, `/export/*`, …) | Retained for compatibility | The SPA uses `/api/v1/*`. |

## Rationale (observed)

- The repository documents the SPA as the primary UI and Streamlit as a temporary fallback, with direct DB access in Streamlit noted as a legacy pattern.
- The README explicitly states that `bge-m3` / `sentence-transformers` are not used, and the dependency list no longer contains them.
- Keeping legacy routes and UI avoids breaking existing workflows while the SPA is being validated.

## Trade-offs

- Extra code paths to maintain; a reader may accidentally study or modify the legacy ranker.
- Documentation must keep separating "current" and "legacy" to avoid misrepresenting the system.

## Consequences

- This documentation consistently marks legacy components (README, `architecture.md`, `limitations-and-roadmap.md`).
- A future cleanup (removal of Streamlit, legacy ranker, dead helpers) is tracked in the roadmap as a Should/Could item, not as a completed decision.

## Implementation References

- `README.md` — sections on SPA and legacy fallback; explicit note that `bge-m3` is not used.
- `src/ui/app.py`, `src/analysis/regional_synonyms.py`, `src/index/indexer.py`, `src/analysis/matcher.py`.
- `requirements.txt` — no `sentence-transformers`; contains `spacy`, `de_core_news_sm`, `openai`, `fastapi`.
- `src/api/main.py` — `include_router(v1_router)` and SPA fallback registration.
