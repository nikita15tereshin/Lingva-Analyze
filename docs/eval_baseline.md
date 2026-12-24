# E2E Eval — baseline (зафиксировано до внедрения `scripts/e2e_eval.py`)

## Окружение и точка отсчёта

| Параметр | Значение |
|---|---|
| Коммит | `0c1de1d` (2026-12-24 01:14:54 +0300) `feat(eval): add DE/AT benchmark and tune semantic LLM candidate budget` |
| Дата снятия baseline | 2026-12-24 |
| Интерпретатор | `./venv/bin/python` (Python 3.14) |
| spaCy-модель | `de_core_news_sm` 3.8.0 (из `requirements.txt`) |
| Эмбеддер | `BAAI/bge-m3` через `sentence_transformers` — доступен (`embedder_available=True`) |
| Тесты | `./venv/bin/python -m pytest -q` → **80 passed**, 98 warnings, 10.22s |
| Словарь (seed) | `data/dictionaries/austriacisms.csv` (Marillen, Topfen) + `helvetisms.csv` (Grüezi, Velo) → 4 строки `RegionalWord` |

## Baseline-метрики текущего `scripts/eval_compare.py`

Запуск: `./venv/bin/python scripts/eval_compare.py` (execution time 9.17s, embedder загружен).

| Метрика | Значение |
|---|---|
| Seeded RegionalWord | 4 rows total (AT in seed: 1/20, out-of-seed: 19/20) |
| `semantic_candidates` | total_unique=75, llm_budget=30, ortho=0, llm_pool=30, deferred=23 |
| `build_candidate_payload()` | list, len=30 |
| Stage 1 (exact spaCy lemma в обоих документах) | 15/20 |
| Stage 2 (обе леммы в unique diff) | 15/20 |
| Stage 3a (совпадение с real `RegionalWord` AT) | 1/20 (из 1 присутствующей в seed) |
| Stage 3b (обе леммы в LLM payload) | 14/20 |
| Hard negatives в LLM payload (любая лемма) | 8/10 |
| Hard negatives парой в semantic pool | 6/10 |

Диагностика mangling (`de_core_news_sm`), baseline:

- `Aprikose` → `('Aprikosen', 'Aprikos')`
- `Erdapfel` → не найдено по префиксу (`Erdäpfel` даёт лемму `Erdäpfel`)
- `Obers` → `('Obers', 'Ober')`
- `Spital` → не найдено (`Spitäler` даёт лемму `Spitäler`)
- `Stiegenhaus` → `('Stiegenhäuser', 'Stiegenhäuser')`

## Известные ограничения baseline-скрипта (что меняет новый E2E eval)

1. TP/FP не считаются как таковые: скрипт печатает «funnel» и сам извлекает слова из payload эвристикой `extract_words()` по 8 ключам — схема payload дублируется вне production.
2. Префиксное сопоставление (`de_l[:5] in wf.lower()`) используется в диагностике mangling; в `scripts/e2e_eval.py` оно остаётся **только** диагностикой и в P/R/F1 не входит.
3. `--with-llm` печатает сырой вывод `verify_compare_candidates` без Precision/Recall/F1; при отключённом LLM ничего не печатается (нет явного `N/A`).
4. Один смешанный набор (20 positive + 10 hard negative) в одном файле, без стратификации `in_seed_dictionary` в отчёте, без отдельного realistic-датасета.
5. `os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")`: при уже заданном `DATABASE_URL` боевая БД не перебивается; `seed_dictionary` monkey-patch'ится без восстановления.
6. `ComparisonResult` пишется append-only (`save_verified_compare_items` добавляет строку на каждый item без дедупликации, `tests/test_compare_llm.py:176-183`) — в baseline это не измеряется.
7. Кандидат-генерация измеряется одной цифрой «Stage 3b», без разделения на `llm_pool` / `deferred_pool` / `payload`.

## Что дальше

Новый E2E eval: `scripts/e2e_eval.py` + `data/eval/synthetic.json` + `data/eval/realistic.json`.
Запуск: `./venv/bin/python scripts/e2e_eval.py --dataset all` (LLM off по умолчанию) или с `--with-llm --limit N`.
Отчёт печатается в stdout и (опционально) в JSON через `--json-out`.
