# ADR-0005: Database-Driven Query Matrix

- **Status:** Accepted (Observed Decision, documented in code comments and defaults module)
- **Date:** 2026-12
- **Related:** [docs/architecture.md](../architecture.md), [docs/data-model.md](../data-model.md)

## Context

The linguistic study defines a matrix of parameters (P1–P9, FREQ, STAT-YEARS) that is expected to grow and change: new modal verbs, new regional dictionary entries, new marker sets. Parameters were defined in a domain specification and are edited by the researcher during the study.

Hard-coding every parameter as a Python function would require a code change and deployment for each adjustment, and would mix research configuration with engine logic.

## Problem

How to represent analysis parameters so that the engine stays stable while the parameter set remains editable by a non-developer via the UI.

## Alternatives

1. **One Python function per parameter** — typed and explicit, but every change is a code change.
2. **Configuration file (YAML/JSON) in the repository** — editable, but not accessible from the UI and not consistent with the rest of the data.
3. **Query parameter rows in the database** with a small set of generic query types executed by the engine.

## Decision

Adopted option 3. `QueryParameter` stores `code`, `name`, `query_type`, `markers` (JSON), optional `max_frequency`, `enabled`, `comment`. The engine (`src/query/engine.py`) implements a fixed set of runners:

| `query_type` | Runner | Purpose / preset |
|---|---|---|
| `LEMMA_SET` | `run_lemma_set` | P1 (deontic modality), P3 (modality) |
| `LEMMA_AND` | `run_lemma_and` | co-occurrence in one sentence (e.g. `wohl` + `man`) |
| `WORD_REGEX` | `run_word_regex` | P9 (`-in` / `-innen` gender forms); supports dict markers with `pos`, `min_letters`, `exclude` |
| `TEXT_REGEX` | `run_text_regex` | P4 legal references (`§ 12`, `Art. 5`), STAT-YEARS |
| `LEXICAL_PAIR` | `run_lexical_pair` | P8 members of `lexical_pairs` |
| `DICTIONARY` | `run_dictionary` | P5/P6 approved regional dictionary |
| `FREQUENCY_RANGE` | `run_frequency_range` | FREQ (min/max frequency, min letters, overridable per run) |
| `SEMANTIC_SHIFT` | `run_semantic_shift` | P7 semantic shifts (rules → vectors → LLM) |

Presets live in `src/query/defaults.py` and are created by an idempotent seed; legacy markers of P1/P3/P9 are upgraded in place during seeding.

## Rationale

- Adding a parameter or tuning markers is a data operation, not a code change; the UI can create custom parameters.
- All runs produce uniform `Hit` rows, so statistics, exports, UI filters and LLM filtering work for any parameter.
- Presets carry their own comments (e.g. P9 explains the noun-only suffix rule and LLM filter), which keeps research context close to data.
- Marker formats can evolve (P9 switched from a plain regex to a structured marker with POS/length/exclusion filters) without changing the table schema.

## Trade-offs

- `markers` is a JSON text column: no schema validation at database level; invalid markers fail at run time.
- `query_type` values are strings validated in code, not a database enum.
- Complex parameter-specific logic (P9 noun filtering, FREQ overrides, P7/LLM filters) still lives in code branches; the DB controls parameters, not arbitrary logic.

## Consequences

- `POST /api/v1/run/{code}` and `GET /api/v1/statistics/{code}` are parameter-agnostic; export (`/api/v1/export/{code}.csv`, `workbook.xlsx`) works for every parameter.
- LLM filtering for matrix parameters (P1, P3, P9) is implemented separately in `src/analysis/llm_filter.py` and keyed by parameter code.
- Seeding is idempotent and repairs legacy marker sets, so existing databases upgrade without manual migration.

## Implementation References

- `src/db/models.py` — `QueryParameter`, `Hit`.
- `src/query/defaults.py` — `DEFAULT_PARAMETERS`, `LEGACY_PARAMETER_MARKERS`, `seed_defaults`.
- `src/query/engine.py` — `QUERY_TYPES`, runners, `run_parameter` (document/country scope, frequency overrides, replaces previous hits).
- `src/api/v1.py` — `create_parameter_v1`, `run_parameter_v1`, `statistics_parameter_v1`.
- Tests: `tests/test_query_engine.py`, `tests/test_matrix_freq_and_llm_filter.py`, `tests/test_v1_extended.py`.
