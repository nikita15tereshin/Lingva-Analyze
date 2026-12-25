# ADR-0003: Adaptive Candidate Selection

- **Status:** Accepted (Observed Decision — thresholds and formulas are visible in code and comments)
- **Date:** 2026-12
- **Related:** [0002-llm-discovery-grounding-verification.md](0002-llm-discovery-grounding-verification.md), [docs/evaluation.md](../evaluation.md)

## Context

A pair of 100-page reports contains thousands of unique lemmas per side. Most of them are generic vocabulary, numbers or layout noise; only a small share is distinctive enough to be a regional or institutional equivalent.

Sending all unique lemmas into LLM prompts would make cost and latency grow linearly with document size, and would fill prompts with noise that reduces precision.

## Problem

Which lemmas should be sent to the LLM-based comparison, and how to keep the candidate set bounded when document sizes differ by an order of magnitude, without losing rare but important terms.

## Alternatives

1. **Fixed top-N lemmas by frequency** — simple, but frequency ranking favours common words and drops rare terminology.
2. **All unique lemmas** — maximal recall, unbounded cost.
3. **Fixed ratio of unique lemmas** (e.g. 5%) — adapts to size, but the absolute number still becomes large for huge documents.
4. **Frequency-asymmetry selection with an adaptive absolute cap, overflow layer and deterministic bridges.**

## Decision

Adopted option 4 (`src/query/compare.py`):

- **Distinctive lemma** = strictly unique (`freq_other == 0`) **or** frequency-asymmetric (`freq_target >= 2` and relative frequency ≥ 5× the other document's relative frequency).
- Ranking score: `log(1 + freq) + compound specificity bonus (1.5 for long hyphenated/long nouns) - layout-fragment demotion`, with deterministic tie-breaking.
- **Adaptive cap per side**: `clamp(290 * (max_unique / 5000) ** 0.3, 120, 600)` (`adaptive_distinctive_cap`). Explicit `limit > 0` from the API overrides it.
- **Overflow layer** (up to 5000 rows per side) keeps candidates beyond the cap; the Discovery payload takes a bounded rare layer (120 per side, longest/most frequent first) from overflow plus function words/abbreviations.
- **Anchors**: top common nouns (40) and strongly skewed shared nouns/verbs/adjectives are attached as a secondary block so a strictly unique term can pair with a frequent term of the other document; anchor↔anchor pairs are rejected after Discovery.
- **Deterministic bridges**: orthographic pairs and dictionary pairs never enter the LLM queue.

## Rationale

- Relative-frequency asymmetry captures terms that are characteristic for one document even when they are not strictly unique.
- The compound bonus favours German terminology (`Krankenhaus`, `Bundesverfassung`) over short table words.
- An absolute cap bounds prompt size; the 0.3 exponent gives a mild growth with corpus size instead of a linear one.
- Overflow + rare layer + anchors mitigate the main risk of capping — losing rare or one-sided terminology.
- All selection parameters are module-level constants with documented calibration notes (e.g. ~270–300 terms for 4–5k unique lemmas, up to 600 for ~180-page documents).

## Trade-offs

- Terms that are neither asymmetric nor unique are not sent to Discovery; losses are reported in evaluation as `not_in_distinctive`.
- Some thresholds (5× asymmetry, compound length 12, cap scale 5000/0.3) are empirically tuned heuristics, not derived analytically.
- Overflow ranking prefers long lemmas, which can favour long compound noise over shorter meaningful words.
- The adaptive cap is a heuristic budget, not a hard guarantee on LLM token usage.

## Consequences

- Prompt size is bounded for both small and large documents, which keeps the LLM cost predictable at the order-of-magnitude level.
- The evaluation reports a dedicated `distinctive_recall` metric so the cost of candidate selection is visible separately from LLM losses.
- `semantic_candidates` in the compare result exposes `distinctive_a/b`, `distinctive_overflow_a/b`, `candidate_cap_per_side`, `frequency_divergence`, `anchor_terms` — the UI and XLSX report can show what was sent.

## Implementation References

- `src/query/compare.py` — `_DISTINCTIVE_LIMIT_FLOOR/TARGET/CEILING`, `_DISTINCTIVE_SCALE_LEMMAS`, `_DISTINCTIVE_SCALE_EXP`, `_ASYMMETRY_RATIO`, `_COMPOUND_BONUS`, `adaptive_distinctive_cap`, `select_distinctive_lemmas`, `_collect_anchor_terms`, `_collect_frequency_divergence`, `_build_semantic_candidates`.
- `src/analysis/compare_llm.py` — `_RARE_TERMS_PER_SIDE = 120`, `_DISCOVERY_CORE_CHUNK = 140`, `build_discovery_payload`, `build_discovery_batches`.
- Tests: `tests/test_compare_discovery.py`, `tests/test_compare_api.py`.
