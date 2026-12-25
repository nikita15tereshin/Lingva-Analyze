# ADR-0002: LLM Discovery → Grounding → Verification

- **Status:** Accepted (rationale documented in implementation comments and module docstrings)
- **Date:** 2026-12
- **Related:** [0003-adaptive-candidate-selection.md](0003-adaptive-candidate-selection.md), [docs/evaluation.md](../evaluation.md)

## Context

The core research task is to find cross-regional lexical correspondences between two documents:

- regional variants of one word (`Jänner` ↔ `Januar`, `Velo` ↔ `Fahrrad`);
- country-specific legal/institutional equivalents (`Bundesheer` ↔ `Bundeswehr`, `Nationalrat` ↔ `Bundestag`);
- one-sided regionalisms not present in the other document.

A pure dictionary approach only finds what is already in the dictionary. A pure LLM approach can propose plausible pairs, but it hallucinates terms that do not occur in either document and is expensive on large corpora.

## Problem

How can an LLM be used for discovery without letting it become the single source of truth, and how can its output be verified cheaply and deterministically?

## Alternatives

1. **Dictionary-only comparison** (seed regional words and lexical pairs).
2. **Single LLM prompt with both full documents.**
3. **Vector similarity (embeddings) as the main ranker; LLM as an optional verifier.**
4. **Multi-stage pipeline: deterministic candidate selection → LLM Discovery → Grounding against the DB index → deterministic filters → LLM Verification.**

## Decision

Adopted option 4, implemented in `src/analysis/compare_llm.py` and wired into `POST /api/v1/compare` (sync) and `/api/v1/compare/jobs` (background):

1. **Candidate selection** (deterministic, `src/query/compare.py`) provides distinctive terms per side, overflow terms, anchors, orthographic pairs and dictionary pairs. No embedder is used.
2. **Discovery** — batched LLM calls (`temperature=0.0`) return strict JSON with `pairs` (lemma_a, lemma_b, relation_type, concept, meaning, confidence, comment) and `regionalisms` (side, lemma, country, meaning, confidence, comment).
3. **Grounding** — every proposed term is resolved to a real lemma of the document index (`_resolve_grounded_lemma`, surface-to-lemma map). Proposals that do not exist in the index are dropped; regionalisms additionally require `freq_other == 0`.
4. **Deterministic filters** — domain/URL terms, geo pairs, inflection artifacts, case-only differences and anchor-to-anchor pairs are rejected before generation or after merge.
5. **Verification** — batched (15 items) LLM calls with real sentence contexts return `verified: true/false` and a refined `relation_type` from a fixed taxonomy.

The LLM is never trusted for existence or frequency: both are always checked against the database.

## Rationale

- **Hallucination control:** grounding rejects invented terms deterministically; verification then rejects real-but-unrelated pairs using contexts.
- **Cost control:** the expensive stages (Discovery, Verification) only receive a bounded set of candidates and short contexts (250 chars per context), not whole documents.
- **Reproducibility:** `temperature=0.0`, strict JSON parsing with one retry on malformed output, deterministic merge/dedup order.
- **Auditability:** rejected items are returned to the UI (`verification_rejected`, XLSX sheet `Filtered_Pairs`) with reasons.
- **Dictionary independence:** the contour does not require a pre-seeded dictionary; dictionary entries remain an optional deterministic layer.

## Trade-offs

- Quality still depends on the chosen LLM; the pipeline reduces but does not eliminate wrong pairs.
- Several LLM calls per comparison (Discovery batches + Verification batches), which is slower than one call and makes cost tracking necessary.
- Batched prompts may miss a correct pair if it never appears among the selected candidate terms; the evaluation reports such losses as `not_in_distinctive` / `missed_by_discovery`.
- Grounding uses the spaCy lemma index, so lemmatization errors propagate (`Spitäler` → not matched to `Spital` with `de_core_news_sm`).

## Consequences

- `compare_documents()` no longer depends on an embedder; `run_llm_compare()` can be executed on top of any compare result.
- `POST /api/v1/compare` returns `llm_items`; background jobs expose stage/percent/retry/cancel state and results are cached by `run_id` for XLSX export.
- The previous embedder-based ranker (`src/analysis/regional_synonyms.py`) is out of the production comparison path (see ADR-0007).
- The verification taxonomy (`RELATION_TYPES`) is shared with export sheets and the UI.

## Implementation References

- `src/analysis/compare_llm.py` — `build_discovery_payload`, `build_discovery_batches`, `discover_compare_candidates`, `ground_discovered_items`, `verify_grounded_items`, `run_llm_compare`, `RELATION_TYPES`.
- `src/query/compare.py` — candidate selection, deterministic filters, `compare_documents`.
- `src/api/v1.py` — `compare_v1`, `start_compare_job_v1`, `_run_compare_job`.
- `src/api/cache.py` — `put_comparison`, `CompareJob`.
- Tests: `tests/test_compare_llm.py`, `tests/test_compare_discovery.py`, `tests/test_compare_api.py`.
