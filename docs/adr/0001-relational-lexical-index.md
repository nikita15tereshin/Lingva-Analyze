# ADR-0001: Relational Lexical Index

- **Status:** Accepted (Observed Decision — rationale reconstructed from implementation and tests)
- **Date:** 2026-12
- **Related:** [docs/data-model.md](../data-model.md), [docs/architecture.md](../architecture.md)

## Context

The system processes long official German documents (tens to hundreds of pages) and must support repeated analyses over the same corpus:

- morphological search by lemma (`müssen` must match `muss`, `musste`, `gemusst`);
- exact word-form search for suffixes (gender forms `-in` / `-innen`);
- regex over sentence text (legal references `§ 12`, `Art. 5`);
- frequency ranges per lemma and per document;
- retrieval of sentence context for every hit without rescanning raw files.

The input text cannot be treated as a single blob: every occurrence must keep its coordinates (document, sentence, position) so hits can be traced back to source text and page number.

## Problem

How should the processed corpus be stored so that lexical queries, context retrieval and hit statistics remain reproducible, queryable and independent of the original file?

## Alternatives

1. **JSON files per document** (lemma → list of occurrences), similar to the early `src/index/indexer.py` prototype.
2. **In-memory indexes only**, rebuilt on each run.
3. **Raw full text in a database column** with SQL LIKE / regex searches.
4. **Normalized relational model** (`documents`, `sentences`, `tokens`, `lexical_index`) with foreign keys and indexes.

## Decision

Adopted option 4. The persistent store is a normalized relational model:

- `documents` — corpus units with metadata (`country`, `doc_type`, `external_code`, `year`);
- `sentences` — sentence text, `sentence_number`, optional PDF `page`;
- `tokens` — unique `(lemma, pos)` pairs;
- `lexical_index` — one row per occurrence: `token_id`, `sentence_id`, `position`, `word_form`.

The index is never the source of truth in memory: `get_document_index_from_db()` rebuilds the `{lemma: [(sentence_number, position), ...]}` view from the database on demand.

## Rationale

- A lemma search becomes a SQL join over `lexical_index` → `tokens` → `sentences`, and can be filtered by document, POS, or position without loading the full text.
- Exact word forms are preserved in `lexical_index.word_form`, which is required for suffix searches and for highlighting the matched token in the original sentence.
- Sentence text plus `sentence_number` and `page` makes every hit traceable; the compare pipeline can fetch up to N contexts per lemma in batched queries.
- `Token(lemma, pos)` separation keeps `(lemma, pos)` unique: a verb lemma and a noun lemma with the same surface form (e.g. `bestehen` vs. `das Bestehen`) do not collide.
- Database constraints and Alembic migrations make schema evolution explicit; the same ORM model works on PostgreSQL and SQLite (the test and evaluation environments).

## Trade-offs

- More tables and joins: occurrence queries join 3–4 relations.
- Per-document index reconstruction costs a full scan of the document's occurrences (`get_document_index_from_db`) — acceptable for the current corpus sizes, but it is an O(n) step per comparison.
- Punctuation is not indexed (`PUNCT`/`SPACE` are skipped in `save_nlp_data_to_db`), so punctuation-dependent queries are not supported directly.
- `position` counts only indexed words, not all tokens.

## Consequences

- Retrieval is reproducible across restarts and across processes; the original files are only needed for re-ingestion.
- The schema became the integration point for the parameter matrix (`hits` references `documents` and `sentences`) and for P7 disambiguation.
- The early in-memory `src/index/indexer.py` remains in the repository as a prototype utility but is not used by the production pipeline.
- Any future optimisation (materialized views, partitioned `lexical_index`, precomputed frequency tables) can be added behind the same model without changing query semantics.

## Implementation References

- `src/db/models.py` — `Document`, `Sentence`, `Token`, `LexicalIndex`.
- `src/db/crud.py` — `save_nlp_data_to_db()` (batched upsert of tokens, sentence insert, bulk insert of occurrences), `get_document_index_from_db()`, `get_frequency_table()`.
- `alembic/versions/33d4c45279cd_initial_migration.py`, `a6b7c8d9e0f1_add_sentence_page.py`.
- Tests: `tests/test_query_engine.py`, `tests/test_large_docs.py`, `tests/test_crud_analysis.py`.
