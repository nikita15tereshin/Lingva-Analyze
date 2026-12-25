# Evaluation & Benchmarks

This document describes how the quality of the comparison pipeline is evaluated, which metrics are implemented, which results are known, and how processing cost (unit economics) should be measured.

Status labels used across the documentation:

- **Verified** — confirmed by current code/tests;
- **Measured** — produced by a run during the documentation pass;
- **Reported** — stated in existing project docs or previously recorded eval output, not re-run here;
- **Proposed** — recommended improvement, not implemented;
- **Unknown** — no data yet.

Related: [architecture.md](architecture.md), [ADR-0002](adr/0002-llm-discovery-grounding-verification.md), [ADR-0003](adr/0003-adaptive-candidate-selection.md), [ADR-0004](adr/0004-deterministic-orthographic-filtering.md).

## 1. Evaluation Goal

The comparison pipeline consists of several deterministic and LLM-based stages. A single final F1 hides where a correct pair was lost. The evaluation is therefore structured as a **stage-by-stage recall funnel** plus verification precision/recall, with an explicit loss stage for every missed gold pair.

The harness (`scripts/eval_discovery.py`) runs the production chain `compare_documents → run_llm_compare` against labelled DE ↔ AT datasets in an isolated SQLite database. It does not modify the repository datasets.

## 2. Datasets

| Dataset | File | Content | Notes |
|---|---|---|---|
| **Synthetic** | `data/eval/synthetic.json` | 29 positive pairs + 10 hard negatives | `text_mode: cases`: each case is a pair of sentences; a neutral identical separator sentence prevents the ±1 context window from mixing neighbours. Examples: `Januar` ↔ `Jänner`, `Aprikose` ↔ `Marille`, `Bundeswehr` ↔ `Bundesheer`. |
| **Realistic** | `data/eval/realistic.json` | 15 positive pairs + 10 hard negatives | `text_mode: literal`: two non-parallel administrative reports with different wording, sentence order and natural inflection (`Krankenhäuser`/`Spitäler`, `Kartoffeln`/`Erdäpfel`, dative/plural forms) plus background noise. |

Gold entries have `de_lemma`, `at_lemma`, `kind`, `in_seed_dictionary`; realistic pairs also record surface forms (`de_form`, `at_form`).

**Hard negatives** are pairs of real words that look like candidates but are not regional equivalents (e.g. `Haus` ↔ `Wohnung`, `Auto` ↔ `Fahrzeug`, `Polizei` ↔ `Behörde`, `Gesetz` ↔ `Verordnung`, `Stadt` ↔ `Dorf`). They are scored so that a pipeline that "finds" them is penalised: `hard_negatives_passed` counts negatives that survive into verified pairs.

## 3. Metrics

All metrics compare an unordered lemma set, case-insensitive (`frozenset({norm(a), norm(b)})`).

| Metric | Stage measured | Meaning |
|---|---|---|
| **Distinctive Recall** | candidate selection | Both gold lemmas are present in the Discovery payload (`terms_a` / `terms_b`). Loss here = candidate selection dropped a needed term. |
| **Discovery Recall** | LLM Discovery | The gold pair was returned by Discovery (before grounding). Loss here = the LLM did not propose a pair that was in the payload. |
| **Grounded Recall** | Grounding | The pair survived grounding against the real document index. Loss here = a proposed term did not resolve to a real DB lemma or failed deterministic filters. |
| **Verification Precision / Recall / F1** | LLM Verification | Final verified pairs vs gold positives. `precision = TP / predicted`, `recall = TP / gold`, `F1 = 2PR/(P+R)`. |
| **FN Funnel** | diagnostics | For each missed gold pair, the first stage where it was lost: `not_in_distinctive` → `missed_by_discovery` → `dropped_by_grounding` → `rejected_by_verification`. |
| **Hard negatives passed** | safety | Number of hard-negative pairs that appear in Discovery / Grounding / verified pairs. Ideally 0. |

Additional diagnostics written to the JSON report: counts of discovery/grounded/verified pairs and regionalisms, verified pairs and regionalisms with contexts, rejected items with reasons (recovered by a `VerdictRecorder` wrapper around the LLM call), and elapsed time.

## 4. Harness Behaviour

- **Isolated database:** each dataset run creates a temporary SQLite database, ingests both texts through the production `process_and_store_document`, then runs `compare_documents` and `run_llm_compare`.
- **Deterministic mode:** real runs call `complete_once(..., temperature=0.0)`; `--fake-llm` uses a deterministic fake LLM that exercises Discovery, Grounding rejection (it emits one hallucinated term) and Verification.
- **Live mode:** `--live-docs A B` runs the same chain on a pair of documents from the configured database; live runs have no gold labels and report counts, verified pairs and rejected items.
- **CLI examples:**

```bash
./venv/bin/python scripts/eval_discovery.py --dataset all --fake-llm
./venv/bin/python scripts/eval_discovery.py --dataset all --live-docs 19 20 --json-out docs/eval_discovery_v5.json
./venv/bin/python scripts/eval_discovery.py --skip-datasets --live-docs 8 9 --json-out docs/eval_discovery_v5_de_at.json
```

## 5. Recorded Results

The following numbers are **Reported** — taken from the project README (Evaluation section) and the JSON artifacts under `docs/`. They were produced by the author's evaluation runs of the LLM contour; they were **not re-run during this documentation pass**.

| Metric | Baseline `0c1de1d` (old contour, limit=5) — Reported | v5 (Discovery → Grounding → Verification) — Reported |
|---|---:|---:|
| synthetic — Precision | 1.0000 | 1.0000 |
| synthetic — Recall | 0.1379 | 0.8621 |
| synthetic — F1 | 0.2424 | 0.9259 |
| synthetic — hard negatives passed | — | 0 |
| realistic — Precision | 0.6667 | 0.7333 |
| realistic — Recall | 0.1333 | 0.7333 |
| realistic — F1 | 0.2222 | 0.7333 |
| realistic — hard negatives passed | — | 0 |

Live DE ↔ AT pair (manual acceptance reported in README): 9/10 pairs, F1 0.90, 0 false orthographic pairs (the `ß ↔ ss` gate is disabled for DE ↔ AT).

Artifacts with detailed per-stage output: `docs/eval_discovery_v1.json`, `docs/eval_discovery_v2.json`, `docs/eval_discovery_v5.json`, `docs/eval_discovery_v5_de_at.json`; the legacy baseline is described in `docs/eval_baseline.md`.

### Known Evaluation Limitations

- **Small gold sets:** 29 + 15 positive pairs; metrics are sensitive to single pairs (one miss changes recall by several percentage points).
- **spaCy plural lemmatization:** `de_core_news_sm` does not lemmatize some plural forms (`Spitäler`, `Erdäpfel`, `Stiegenhäuser`), so a few realistic pairs fall into `not_in_distinctive`; switching to `de_core_news_lg` via `SPACY_MODEL` is the documented mitigation (Reported in README).
- **Single model / provider:** results depend on the configured LLM; there is no cross-model comparison yet.
- **No token/cost accounting:** the harness records elapsed time and item counts, but not input/output tokens or money.
- **Live pair has no ground truth:** live runs report counts and findings, not P/R/F1.

## 6. Unit Economics (Methodology)

No monetary cost per document is reported, because the project has no token accounting and the provider/model is configurable. Below is the measurement methodology for a baseline scenario of **100 pages / ~35,000 words** per document pair.

### 6.1 Stage Breakdown

| Stage | Resources | Cost drivers | Metrics to collect | Known values (Verified) | Unknown |
|---|---|---|---|---|---|
| 1. Document parsing | CPU, I/O | pages, tables, format | wall time, pages/s | PyMuPDF, page-by-page; 80k-char chunking downstream | time per 100-page PDF |
| 2. NLP processing | CPU, RAM | tokens, model size, chunks | tokens/s, peak RAM | `de_core_news_sm`; chunk 80,000 chars; `nlp.pipe` | throughput and RAM on real corpus |
| 3. Lexical indexing | CPU, DB I/O | occurrences, batch size | insert time, rows/s | token batch 500, index batch 5000 | DB write time on PostgreSQL |
| 4. Candidate selection | CPU | unique lemmas, overflow sort | candidate counts, time | adaptive cap `clamp(290*(n/5000)^0.3, 120, 600)`; overflow ≤ 5000/side; rare layer 120/side; anchors = top 40 nouns/side plus strongly skewed shared terms | actual payload sizes on 100-page pair |
| 5. LLM Discovery | LLM input/output tokens | batches (≤140 core terms/side), prompt length | calls, input tokens, output tokens, latency | single batch up to 140/side, else cross chunks; `temperature=0.0` | tokens per batch, calls per pair |
| 6. Grounding | CPU, DB reads | proposed items, index lookups | items before/after, drop reasons | grounding resolves terms against DB index; regionalisms require `freq_other == 0` | drop rate distribution on large docs |
| 7. LLM Verification | LLM input/output tokens | grounded items, batch size 15, contexts ≤ 2 × 250 chars | calls, tokens, latency | `_VERIFY_BATCH_SIZE = 15`; context truncated to 250 chars | tokens per batch, calls per pair |

### 6.2 Notes on the Former "5% LLM Pool" Figure

The parameter `llm_ratio: float = 0.05` exists in `src/analysis/regional_synonyms.py` (`rank_semantic_candidates`). That module is the **legacy embedder-based ranker** and is not part of the current production comparison path. In the current contour the candidate budget is an **absolute adaptive cap** (120–600 core terms per side plus bounded rare/anchor layers), not a percentage of unique lemmas. Do not cite the 5% figure as a property of the current pipeline.

### 6.3 What Must Be Instrumented (Proposed)

1. Wrap `complete_once` with a call recorder capturing prompt/completion tokens per call (provider usage field), stage label, model, and latency.
2. Add a benchmark script that runs the 100-page scenario on a fixed pair of documents and prints stage timings, peak RAM (e.g. `tracemalloc`/`resource`), LLM calls, tokens and cost at the configured provider's price.
3. Persist benchmark runs as JSON under `docs/` (analogous to `eval_discovery_v5.json`) to track regressions.

Without items 1–2 any per-document cost figure would be a guess; therefore it is intentionally marked **Unknown**.

