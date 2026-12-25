# Getting Started: Run Lingva-Analyze Locally

Step-by-step instructions to download the project, run it locally and try the main features.

- **Verified path:** Linux, Python 3.14, Node.js 26, fresh SQLite database. On a fresh DB the following was executed end-to-end: migrations, dictionary seed, matrix presets seed, upload of `examples/demo_de.txt` / `demo_at.txt` / `demo_ch.txt`, matrix runs (P5-P6, P9, P1, P3, FREQ-1-5), deterministic comparison (DE↔AT, DE↔CH) and CSV/XLSX exports.
- **No LLM key is required** to start and explore: matrix runs, dictionary-based comparison, orthographic detection and exports work without it. LLM features need a provider key (see §9).
- **No Git is required** if you download the repository archive (GitHub → *Code* → *Download ZIP*).

## 1. Prerequisites

| Tool | Version | Needed for |
|---|---|---|
| Python | 3.11+ (verified on 3.14) | Backend, NLP, tests |
| Node.js + npm | Node `^20.19.0` or `>=22.12.0` (Vite 8 requirement) | SPA frontend |
| Docker (optional) | any recent | PostgreSQL instead of SQLite |
| LLM API key (optional) | — | LLM Discovery/Verification, P7 LLM step, P1/P3/P9 LLM filter |

Everything below is run from the project root (the folder containing `README.md`). Commands are shown for Linux/macOS; Windows notes are given where they differ.

## 2. Step 1 — Create a Python environment and install dependencies

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Notes:

- `requirements.txt` includes the `de_core_news_sm` spaCy model wheel (downloaded from GitHub on first install), so no separate model download is needed.
- Installation takes a few minutes (spaCy and its dependencies). Internet access is required.
- Keep the virtual environment active for all following commands.

## 3. Step 2 — Choose a database

### Option A — SQLite (simplest, no server)

```bash
export DATABASE_URL="sqlite:///./lingva.db"
# Windows PowerShell: $env:DATABASE_URL = "sqlite:///./lingva.db"
```

The database file `lingva.db` is created in the repository root and is git-ignored.

### Option B — PostgreSQL via Docker Compose

Create a `.env` file in the project root:

```env
POSTGRES_PASSWORD=lingva_pass
DATABASE_URL=postgresql://lingva_user:lingva_pass@localhost:5432/lingva_db
```

Then:

```bash
docker-compose up -d
set -a; source .env; set +a    # export variables into the current shell
```

> **Important:** the application (`src/db/session.py`) reads `.env` automatically, but **Alembic does not load `.env` by itself** — `alembic/env.py` reads `DATABASE_URL` from the process environment. Before running migrations either export `DATABASE_URL` in the shell (as shown) or prefix the command: `DATABASE_URL=sqlite:///./lingva.db alembic upgrade head`.

The same `.env` may optionally contain `SPACY_MODEL=de_core_news_sm` and LLM variables (`LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL`) — see `.env.example`.

## 4. Step 3 — Create the schema and seed initial data

```bash
alembic upgrade head
python src/db/seed_dictionary.py
python -c "from src.db.session import SessionLocal; from src.query.defaults import seed_defaults; s=SessionLocal(); print(seed_defaults(s)); s.close()"
```

Expected result:

- `alembic upgrade head` applies 7 migrations (documents, sentences, tokens, lexical index, query matrix/hits, dictionaries, semantic shifts, PDF page column).
- `seed_dictionary.py` loads `data/dictionaries/austriacisms.csv` (100 AT words) and `data/dictionaries/helvetisms.csv` (74 CH words).
- The Python one-liner creates matrix presets and reference data:
  `{'parameters': 10, 'parameters_repaired': 0, 'lexical_pairs': 5, 'lexical_pairs_repaired': 0, 'semantic_shifts': 7}`.

> `POST /api/v1/parameters/seed` does the same idempotently once the API is running.

## 5. Step 4 — Start the API

```bash
uvicorn src.api.main:app --reload
```

Check that it works:

- <http://localhost:8000/docs> — interactive OpenAPI UI;
- <http://localhost:8000/api/v1/documents> — returns `[]` on a fresh database;
- <http://localhost:8000/api/v1/parameters> — returns the seeded matrix presets.

## 6. Step 5 — Start the SPA (Vue 3 frontend)

The SPA build is not stored in Git (`frontend/dist` is ignored); build it once or run the dev server.

**Option A — dev server with hot reload:**

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173 — '/api' is proxied to http://localhost:8000
```

**Option B — build and serve from FastAPI on one port:**

```bash
cd frontend
npm install
npm run build        # produces frontend/dist
cd ..
uvicorn src.api.main:app    # http://localhost:8000 now serves the SPA and the API
```

If `frontend/dist` does not exist, the API still works, but `GET /` returns 404 — use Option A or build the SPA.

Legacy Streamlit UI (fallback, not the primary interface): `streamlit run src/ui/app.py`.

## 7. Step 6 — Try it: 5-minute walkthrough

The repository contains three synthetic demo texts in `examples/` (created for demonstration, not part of the research corpus):

- `examples/demo_de.txt` — Germany wording (`Bundeswehr`, `Krankenhaus`, `Gehweg`, `Januar`, `Aprikose`, `Quark`, `Bundestag`, `Grundgesetz`, `Straße` …);
- `examples/demo_at.txt` — Austria wording (`Bundesheer`, `Spital`, `Gehsteig`, `Jänner`, `Marille`, `Topfen`, `Nationalrat`, `Bundesverfassung`, `Straße` …);
- `examples/demo_ch.txt` — Switzerland wording (`Kantonspolizei`, `Velo`, `Trottoir`, `Rösti`, `Rahm`, `Rüebli`, `Strasse` …).

### 7.1 Upload documents

1. Open the **Documents** tab (`/`).
2. Drag-and-drop `examples/demo_de.txt` and set **Country = DE** (optional **Code** = `DEMO-DE`); press **Choose files**/upload. Repeat for `demo_at.txt` with **AT** and `demo_ch.txt` with **CH**.
3. Wait until the status becomes *индексирован* (demo texts produce 10 / 10 / 7 sentences in a couple of seconds). Uploaded files are copied to `data/raw/`.

### 7.2 Parameter matrix

Open the **Matrix P1–P9** tab, select a document in the top panel (or run over the document you uploaded):

- **`P5-P6` (regional dictionary)** → after choosing *Запустить все* or running `P5-P6` for all documents you get AT regionalisms (`Marille`, `Topfen`, `Gehsteig`, `Jänner`, …) and CH regionalisms (`Velo`, `Trottoir`, `Rüebli`, `Rahm`, …). In the verified run over the three demo documents: 21 hits — AT 10, CH 11.
- **`P9` (gender forms `-in` / `-innen`)** → 8 hits over the demo documents: `Polizistin`, `Beamtin`, `Bürgerinnen`, `Ständerätin`.
- **`P1` (deontic modality)** / **`P3` (modality)** → `P1` gives 3 hits (`muss`), `P3` gives 6 hits (`vielleicht`, `können`, …).
- **`FREQ-1-5`** → word list with frequency at the bottom; the panel above the list shows *Частота от / до / Мин. букв*. With defaults the AT demo text gives 52 hits; with `2 / 5 / 4` it narrows down to 2 words: `prüfen x 2`, `Bericht x 2`.
- Click a word in the grouped list to expand its sentences with highlights; toggle **По словам / Все предложения**.
- **Запустить все** runs every parameter sequentially with a progress bar (`4/10: P3 Модальность…`); the optional **+ LLM (P1, P3, P9)** checkbox additionally runs LLM filtering for those parameters (requires an LLM key).
- Export buttons produce `CSV параметра`, `CSV матрицы` and `XLSX матрицы` (verified: CSV and workbook download with HTTP 200).

### 7.3 Compare two documents (no LLM required)

1. Open the **Compare** tab (`/compare`).
2. Select **A = demo_de.txt**, **B = demo_at.txt**, leave *LLM-проверка* off, press **Запустить сравнение**.
3. Verified result (deterministic dictionary layer from the seeded words): pairs `Januar ↔ Jänner`, `Aprikose ↔ Marille`, `Bundeswehr ↔ Bundesheer`, `Bundestag ↔ Nationalrat`, `Grundgesetz ↔ Bundesverfassung`, `Metzger ↔ Fleischhauer`, `Quark ↔ Topfen`, `Schornsteinfeger ↔ Rauchfangkehrer`, `Treppenhaus ↔ Stiegenhaus`, `Brötchen ↔ Semmel`; the AT document contributes regional entries (`Bundesheer`, `Jänner`, `Marille`, …).
4. Change **B = demo_ch.txt** → pairs `Gehweg ↔ Trottoir`, `Sahne ↔ Rahm`, CH regionalisms (`Velo`, `Billettautomat`, `Kantonspolizei`, `Parkieren`, …) and the orthographic pair **`Straße ↔ Strasse`** (the `ß ↔ ss` layer is enabled only when Swiss German participates).
5. With a configured LLM key, enable **LLM-проверка** to run Discovery → Grounding → Verification; results can be exported to XLSX from the cache.

### 7.4 Other tabs

- **Dashboard** — KPI counters, dictionary counts, hits by country chart.
- **Dictionaries** — search/add regional words and lexical pairs, semantic shifts, dictionary sync sources.
- **Settings** — LLM provider, model and API key (the key is stored server-side; only a mask is returned to the frontend).

## 8. Step 7 — Configure LLM (optional)

Either through the UI (**Settings**: provider, model, API key) or through environment variables in `.env`:

```env
LLM_PROVIDER=TokenRouter
LLM_API_KEY=your_key_here
LLM_MODEL=moonshotai/kimi-k3-free
# LLM_BASE_URL=...  # for Custom/OpenAI-compatible endpoints
```

Without a key all deterministic features keep working; LLM actions return a clear error message ("Ключ LLM не задан …").

## 9. Running tests and evaluation

```bash
python -m pytest tests/ -q                      # 263 passed (measured in the verified environment)
python scripts/eval_discovery.py --dataset all --fake-llm --skip-live
```

- Tests use an in-memory SQLite database (`tests/conftest.py`) and mocked LLM calls; no `.env`, database server or API key is needed.
- Evaluation with `--fake-llm` runs the full Discovery → Grounding → Verification contour offline on the labelled datasets from `data/eval/` (pipeline smoke test: the deterministic fake LLM emits fake pairs, so P/R/F1 near zero is expected). Real LLM evaluation (without `--fake-llm`) needs a configured key; metrics and recorded results are described in [evaluation.md](evaluation.md).

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ValueError: DATABASE_URL environment variable is not set` | No `.env` and no exported variable | Create `.env` with `DATABASE_URL=...` (see Step 2) or export it |
| `alembic upgrade head` tries to connect to PostgreSQL with a placeholder/DB password error | Alembic does not read `.env` automatically | `export DATABASE_URL=...` in the same shell, or `set -a; source .env; set +a` |
| `Модель spaCy de_core_news_sm не найдена` | Dependencies or model not installed in the active venv | `pip install -r requirements.txt` (or `python -m spacy download de_core_news_sm`) |
| `GET http://localhost:8000/` returns `{"detail":"Not Found"}` or SPA is blank | `frontend/dist` is not built | Run `npm run build` in `frontend/`, or use the dev server on `:5173` |
| `npm` fails with a Node engine error | Node.js is older than Vite 8 requires | Install Node `^20.19.0` or `>=22.12.0` |
| Uploaded PDF reports 0 sentences / no hits | Scanned PDF without a text layer (there is no OCR) | Use a text-based PDF, DOCX or TXT |
| LLM button returns "Ключ LLM не задан…" | No API key configured | Add the key in **Settings** or via `LLM_API_KEY` in `.env`; deterministic features still work without it |
| Port already in use | Another process holds `:8000` / `:5173` | `uvicorn src.api.main:app --port 8001`; for dev SPA adjust the proxy in `frontend/vite.config.ts` or set `VITE_API_BASE` |
| `docker-compose up` complains about `POSTGRES_PASSWORD` | Variable is not set | Put `POSTGRES_PASSWORD=...` into `.env` in the project root |
| `test_spa_fallback_and_api_isolation` fails right after `npm run build` | A build was rewriting `frontend/dist` while the test ran | Re-run the tests after the build finishes |

## 11. Stopping, resetting, where data lives

- Stop the servers with `Ctrl+C` (`uvicorn` and the Vite dev server).
- **Reset the demo database (SQLite):** stop the API, delete `lingva.db`, then repeat Step 3 (migrations + seeds) and restart the API.
- **Reset PostgreSQL:** `docker-compose down -v`, then repeat Steps 2–3.
- **Where data lives:**
  - uploaded source files: `data/raw/`;
  - SQLite database: `lingva.db` in the project root (or the path in `DATABASE_URL`);
  - LLM settings: `data/llm_settings.json` (written with `chmod 600`, key never returned to the browser);
  - comparison cache and background job state: in process memory (lost on restart; TTL 30 minutes).

## 12. Where to Go Next

- [README](../README.md) — project overview, decisions, limitations.
- [architecture.md](architecture.md) — how components interact and why.
- [data-model.md](data-model.md) — database schema and entity relations.
- [evaluation.md](evaluation.md) — metrics, datasets, unit-economics methodology.
- [limitations-and-roadmap.md](limitations-and-roadmap.md) — current limitations and roadmap.


