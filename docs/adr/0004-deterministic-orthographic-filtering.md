# ADR-0004: Deterministic Orthographic Filtering

- **Status:** Accepted (rationale documented in code comments)
- **Date:** 2026-12
- **Related:** [0002-llm-discovery-grounding-verification.md](0002-llm-discovery-grounding-verification.md)

## Context

Swiss German orthography differs from German/Austrian German in one systematic way: `ß` is replaced by `ss`. Pairs such as `maßgeblich` / `massgeblich`, `Größe` / `Grösse`, `heißt` / `heisst` are orthographic variants, not lexical regionalisms. They must not be reported as regional words, and they must not consume LLM budget.

Umlauts (`ä/ö/ü` → `ae/oe/ue`) are transliteration, a different phenomenon; conflating them with the `ß ↔ ss` rule creates false pairs.

## Problem

How to detect `ß ↔ ss` pairs reliably, without LLM calls, and without producing false positives for DE ↔ AT document pairs where pre-reform spellings are not a national variant.

## Alternatives

1. **Let the LLM classify them** together with other candidates.
2. **Always normalize every spelling variant** for all country pairs.
3. **Deterministic normalization of `ß → ss` only, applied to surface word forms, gated by country participation.**

## Decision

Adopted option 3 (`src/query/compare.py`, `_detect_orthographic_pairs`, `_DETECT` logic; `normalize_ss` in `src/analysis/regional_synonyms.py`):

- Compare unique surface word forms (from `lexical_index.word_form`), not lemmas — spaCy can normalize or truncate a lemma and lose the actual spelling difference.
- Normalization is case-insensitive `ß → ss` only; umlauts are never collapsed.
- A pair is emitted only if at least one spelling is absent in the other document (so `dass`/`daß` present in both is not a difference).
- The check runs **only when the comparison involves CH or a document without a country**; for DE ↔ AT the orthographic layer is empty (pre-reform noise gate).
- Orthographic pairs are returned as `semantic_candidates.orthographic`, excluded from the Discovery queue, and exported to the `Orthography` sheet.

## Rationale

- The rule is deterministic, explainable and free: no tokens, no latency, no model-dependent behaviour.
- Using surface forms catches cases the lemmatizer would hide.
- Gating by CH prevents reporting German pre-reform variants as "regional differences" in a DE ↔ AT comparison.

## Trade-offs

- Only `ß ↔ ss` is handled; other orthographic differences (hyphenation, spacing, capitalization) are out of scope.
- Gating means the layer is intentionally empty for DE ↔ AT even if such pairs exist in text.
- If both spellings appear in both documents, the difference is not reported.

## Consequences

- The LLM queue contains no orthographic variants.
- The compare UI has a dedicated `Orthography` tab; XLSX has a separate sheet; summary sheet counts orthographic pairs.
- The behaviour is covered by tests (`tests/test_compare_index.py`, `tests/test_compare_api.py`) and reported in the evaluation (zero false orthography on the live DE ↔ AT pair — Reported).

## Implementation References

- `src/analysis/regional_synonyms.py` — `normalize_ss()`.
- `src/query/compare.py` — `_detect_orthographic_pairs`, `_build_semantic_candidates(include_orthographic=...)`, country gate in `compare_documents`.
- `src/query/export.py` — `_comparison_ortho_rows`.
- Tests: `tests/test_compare_api.py`.
