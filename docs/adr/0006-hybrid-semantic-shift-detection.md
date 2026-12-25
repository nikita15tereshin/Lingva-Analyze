# ADR-0006: Hybrid Semantic Shift Detection (P7)

- **Status:** Accepted (Observed Decision — rationale documented in module docstring and code)
- **Date:** 2026-12
- **Related:** [0002-llm-discovery-grounding-verification.md](0002-llm-discovery-grounding-verification.md), [docs/data-model.md](../data-model.md)

## Context

Some words exist in all three countries but mean different things, e.g. `Gymnasium`:

- DE/AT — secondary school;
- CH — sports hall.

Such semantic shifts cannot be found by lemma matching or by the pair-based comparison: the same lemma appears in both documents and is not "unique" or "distinctive". The current P7 parameter (`SEMANTIC_SHIFT`) must classify occurrences of a configured homonym by meaning and country.

## Problem

How to classify each occurrence as the DE/AT meaning versus the CH meaning with minimal LLM calls and with evidence attached to every decision.

## Alternatives

1. **LLM per occurrence** — most flexible, expensive and slow for frequent words (`Gymnasium` may occur hundreds of times).
2. **Rules only (collocations)** — cheap and deterministic, but only covers contexts whose marker words are known.
3. **Hybrid cascade: collocation rules → vector similarity to reference sentences → batched LLM for the remainder.**

## Decision

Adopted option 3 (`src/analysis/semantic.py`):

1. **Rules layer** (`classify_by_rules`): rules come from `semantic_shifts` rows — for each `(word, country)` a meaning and a list of collocations. One matching rule or a unique country-matching rule resolves the occurrence (`resolution = "rule"`).
2. **Vector layer** (`classify_by_vectors`): spaCy token vectors compare the sentence against reference `examples` of each meaning, with a background-corrected cosine score (`VECTOR_HIGH = 0.45`, `VECTOR_MARGIN = 0.10`). Confident matches get `resolution = "vector"`. The layer can be disabled with `SEMANTIC_USE_VECTORS=0`.
3. **LLM layer** (`disambiguate_pending`): occurrences left as `llm_pending` are sent to the LLM in one batch with their sentences; answers like `N=12: AT` set `resolution = "llm"`, `unknown` or failure is counted in statistics.

Every hit stores the verdict in `Hit.resolution`, and `resolution_stats()` reports rule/vector/llm/llm_pending shares.

## Rationale

- Most occurrences are resolved by code; the LLM is called once per parameter with only the unresolved remainder.
- Decisions are explainable: a rule hit names the meaning, a vector hit names the reference similarity, an LLM hit keeps the sentence.
- Reference sentences and collocations are data (`semantic_shifts.examples`, `.collocations`), so they can be edited from the Dictionaries UI.
- The vector layer degrades gracefully: if the spaCy model lacks vectors or the feature flag is off, classification falls back to `llm_pending` without failing the run.

## Trade-offs

- Vector quality depends on the spaCy model; `de_core_news_sm` vectors are coarse, hence the background-correction heuristic.
- Rules can overfit to the configured collocations; ambiguous contexts remain pending.
- Country hints from the document metadata influence rule disambiguation when a word matches several meanings.
- The current default seed contains only a few semantic shift entries (`Gymnasium`, `Parlament`, `Beamter`); the list is meant to be extended by the researcher.

## Consequences

- P7 is the only parameter type whose `Hit.resolution` values are produced by a multi-layer classifier; the UI shows a P7 panel with pending items and a batch "Disambiguate via LLM" action.
- `pending_hits()` and `GET /api/v1/pending/{code}` (optionally scoped by `document_id`) expose the unresolved queue.
- `POST /api/v1/disambiguate/{code}` resolves pending hits with one batched LLM request.

## Implementation References

- `src/analysis/semantic.py` — `load_rules`, `classify_by_rules`, `classify_by_vectors`, `run_semantic_shift`, `pending_hits`, `build_disambiguation_prompt`, `parse_disambiguation_response`, `disambiguate_pending`.
- `src/db/models.py` — `SemanticShift`.
- `src/api/v1.py` — `pending_v1`, `disambiguate_v1`.
- `src/query/defaults.py` — `DEFAULT_SEMANTIC_SHIFTS`.
- Tests: `tests/test_semantic_hybrid.py`, `tests/test_v1_extended.py`.
