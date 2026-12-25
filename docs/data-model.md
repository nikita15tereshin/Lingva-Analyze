# Data Model

Lingva-Analyze stores the processed corpus, analysis parameters, analysis results and dictionaries in a relational schema managed by SQLAlchemy models and Alembic migrations.

- **Source of truth:** `src/db/models.py`
- **Migrations:** `alembic/versions/` (7 revisions)
- **Target database:** PostgreSQL (`docker-compose.yml`, `DATABASE_URL`)
- **Test/evaluation database:** SQLite in-memory (`tests/conftest.py`, `scripts/eval_discovery.py`)

> Full diagram: [docs/diagrams/data-model.mmd](diagrams/data-model.mmd)

## ER Diagram

```mermaid
erDiagram
    DOCUMENTS ||--o{ SENTENCES : contains
    DOCUMENTS ||--o{ HITS : produces
    SENTENCES ||--o{ LEXICAL_INDEX : has
    TOKENS ||--o{ LEXICAL_INDEX : appears_in
    QUERY_PARAMETERS ||--o{ HITS : matched_by
    SENTENCES ||--o{ HITS : optional_context

    DOCUMENTS {
        int id PK
        string filename
        string external_code
        string country
        string doc_type
        string title
        int year
        string language
    }
    SENTENCES {
        int id PK
        int document_id FK
        int sentence_number
        text text
        int page
    }
    TOKENS {
        int id PK
        string lemma
        string pos
    }
    LEXICAL_INDEX {
        int id PK
        int token_id FK
        int sentence_id FK
        int position
        string word_form
    }
    QUERY_PARAMETERS {
        int id PK
        string code
        string name
        string query_type
        text markers
    }
    HITS {
        int id PK
        int parameter_id FK
        int document_id FK
        int sentence_id FK
        string matched_marker
        string word_form
        string resolution
    }
```

The complete diagram (including dictionaries and comparison tables) is in [`diagrams/data-model.mmd`](diagrams/data-model.mmd); all entities and columns are listed below.

## Entities

### Corpus and index

| Table | Purpose | Key constraints and indexes |
|---|---|---|
| `documents` | One row per uploaded source document. `display_name` is computed as `title or filename` in the API, not stored. | `PK id`; `external_code` unique (nullable); `CHECK country IN ('DE','AT','CH')` |
| `sentences` | Sentence text with ordinal number and optional PDF page. | `FK document_id → documents.id ON DELETE CASCADE`; `ix_sentences_document_id` |
| `tokens` | Dictionary of `(lemma, pos)` pairs. | `UNIQUE (lemma, pos)` (`uq_tokens_lemma_pos`) |
| `lexical_index` | One row per indexed word occurrence: which token, in which sentence, at which word position, with the original surface form. | `FK token_id`, `FK sentence_id ON DELETE CASCADE`; `ix_lexical_index_sentence_id`, `ix_lexical_index_token_id` |

`lexical_index` is the core of the model. Storing occurrences (instead of only counts) is what allows:

- reconstructing `{lemma: [(sentence_number, position), ...]}` for a document (`get_document_index_from_db`);
- finding the sentence context (and page) for any hit;
- matching by exact word form (`word_form`) for suffix queries such as `-in` / `-innen`;
- computing per-document frequencies without rescanning raw text.

### Matrix parameters and hits

| Table | Purpose | Key constraints and indexes |
|---|---|---|
| `query_parameters` | A parameter definition: `code` (`P1`, `P3`, `FREQ-1-5`, …), `name`, `query_type` (one of 8 runner types), `markers` (JSON text), optional `max_frequency`, `enabled`, `comment`. | `code` unique |
| `hits` | One row per matched occurrence (or per word per document for `FREQUENCY_RANGE`). `matched_marker` stores the matched lemma or marker label; `word_form` the surface form; `resolution` the confidence/decision channel (`rule`, `vector`, `llm`, `llm_pending`, `llm_rejected`, or `NULL`). | `FK parameter_id` (CASCADE), `FK document_id` (CASCADE), `FK sentence_id` (SET NULL, nullable); `ix_hits_parameter_document`, `ix_hits_sentence_id` |

Notes:

- `sentence_id` is nullable because `FREQUENCY_RANGE` hits are attached to a document, not to a sentence. Statistics and context queries handle this with an outer join to `sentences`.
- A rerun of a parameter for a document scope deletes previous hits for that scope and recreates them (`run_parameter`), so hits reflect the latest run.
- All matrix statistics (by country, by marker, by resolution) aggregate over `hits`.

### Comparison results and dictionaries

| Table | Purpose | Key constraints and indexes |
|---|---|---|
| `comparison_results` | Append-only log of confirmed LLM/discovery items (lemma pair, confidence, comment). | `PK id` |
| `regional_dictionary` | Confirmed regional words (AT/CH) with German standard equivalent. | `UNIQUE (lemma, region)`; `CHECK region IN ('AT','CH')` |
| `lexical_pairs` | Concept → DE/AT/CH wording triples (e.g. `Bundeswehr` / `Bundesheer` / `Schweizer Armee`). | `PK id` |
| `semantic_shifts` | Homonym meanings per country with JSON collocations and reference examples for P7. | `UNIQUE (word, country, meaning)`; `CHECK country IN ('DE','AT','CH')` |
| `dictionary_sources` | Registry of 15 external glossary sources with last sync status/error and entry count. | `key` unique |
| `dictionary_entries` | Staging table for parsed glossary entries; `status` is `pending`, `approved`, `rejected_format` or `rejected_germanism`. | `UNIQUE (term, region, source_key)`; `ix_dictionary_entries_source_status` |

The confirmed dictionary view used by `DICTIONARY` (P5/P6) and by the compare pipeline is assembled in `src/dictionaries/glossary.py` (`load_approved_dictionary`): `RegionalWord` → approved `DictionaryEntry` → non-degenerate `LexicalPair` members, keyed case-insensitively.

## Storage Rules

- **Punctuation is not indexed.** `PUNCT` and `SPACE` tokens are skipped in `save_nlp_data_to_db`; `position` is the index among real words in the sentence.
- **Sanitized text.** Control characters, soft hyphens and zero-width characters are removed before writing (`src/nlp/sanitize.py`); empty lemmas are dropped.
- **Lemma capitalization.** Nouns and proper nouns receive a capitalized first letter if spaCy returns lowercase (`_restore_lemma_capitalization`).
- **Batched writes.** Tokens are upserted in batches of 500 with `ON CONFLICT (lemma, pos) DO NOTHING` (PostgreSQL/SQLite dialects); lexical index rows are inserted in chunks of 5000.
- **Page binding.** PDF pages are processed separately; each sentence carries its 1-based page number, which is propagated to hit contexts and XLSX exports.

## Data Lifecycle

1. **Upload:** `POST /api/v1/documents` stores the file and starts background processing (`process_and_store_document`: extract → create `Document` → NLP → persist index).
2. **Analysis:** running a matrix parameter or a comparison reads `lexical_index`/`sentences`; matrix runs write `hits`, comparison runs work in memory and cache the result under `run_id` (in-memory, TTL 30 min, LRU 50 — not persisted).
3. **Confirmation:** validated comparison items can be saved to `ComparisonResult`, `LexicalPair`, `SemanticShift`, `RegionalWord` via `POST /api/v1/compare/save`, gated by `REGION_REVIEW_FLAG` and explicit confirmation for uncertain regional assignments.
4. **Dictionaries:** `sync` writes `dictionary_sources` status and `dictionary_entries` (staging); approval moves entries into `regional_dictionary`.
5. **Deletion:** deleting a document cascades to `sentences` and `lexical_index` (ORM cascade) and removes its `hits`; `hits.sentence_id` is `SET NULL` if a sentence is removed independently.

## Trade-offs and Limitations of the Model

- **No corpus/run versioning.** A rerun overwrites hits for the scope; `run_ts` exists but there is no run history table. Reproducing a historical run requires rerunning it.
- **Index reconstruction is O(occurrences).** Comparisons load the document index from the DB on every run; no materialized frequency table exists.
- **JSON columns are unvalidated.** `markers`, `collocations`, `examples` are JSON text; malformed content fails at use time.
- **`lexical_index` grows linearly with corpus size.** Indexes exist on `sentence_id` and `token_id`; partitioning or additional composite indexes have not been evaluated (no benchmark).
- **`comparison_results` is append-only** without deduplication.
- **`hits` references document/sentence but not token**, so token-level provenance for a hit is recovered through sentence + word form.

