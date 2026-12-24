#!/usr/bin/env python3
"""Замер НОВОГО словарь-независимого контура Discovery -> Grounding -> Verification.

Измеряется production-цепочка:
    compare_documents -> run_llm_compare (Discovery -> Grounding -> Verification)
из src/analysis/compare_llm.py на:
  * synthetic и realistic датасетах (gold из data/eval/*, только чтение);
  * живой паре документов (по умолчанию docs 19 <-> 20 из PostgreSQL DATABASE_URL).

Метрики по шагам (строгое совпадение неупорядоченной пары лемм, case-insensitive):
  - Distinctive Recall  — обе леммы gold-пары есть в distinctive_a/distinctive_b (payload);
  - Discovery Recall    — gold-пара вернулась из LLM до grounding;
  - Grounded Recall     — gold-пара уцелела после grounding по реальному индексу;
  - Verification P/R/F1 — gold-пара подтверждена верификатором;
  - FN-воронка          — стадия потери каждой пропущенной gold-пары:
                          not_in_distinctive / missed_by_discovery /
                          dropped_by_grounding / rejected_by_verification;
  - hard_negatives_passed — негативы, просочившиеся в verified pairs;
  - dump отклонённых верификатором pairs и regionalisms с comment/reason.

Отклонённые верификатором элементы production-функция verify_grounded_items
не возвращает (comment теряется внутри), поэтому eval оборачивает LLM-вызов в
VerdictRecorder и восстанавливает вердикты по промпту/ответу батчей.

Скрипт НЕ трогает data/eval/* и scripts/e2e_eval.py; БД датасетов изолирована
во временном SQLite, живой режим только читает PostgreSQL.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATASET_FILES = {
    "synthetic": PROJECT_ROOT / "data" / "eval" / "synthetic.json",
    "realistic": PROJECT_ROOT / "data" / "eval" / "realistic.json",
}

# Маркеры промптов production-функций (см. src/analysis/compare_llm.py).
DISCOVERY_MARKER = "terms_a:"
VERIFICATION_MARKER = "Ты проверяешь кандидатов"

# Обрезка длинного контекста в дампе (символов), чтобы JSON оставался читаемым.
_CONTEXT_DUMP_LIMIT = 240


# --------------------------------------------------------------------------
# Нормализация и загрузка датасетов
# --------------------------------------------------------------------------

def _norm(value: str | None) -> str:
    return (value or "").strip().lower()


def _pair_key(a: str | None, b: str | None) -> frozenset[str]:
    return frozenset(k for k in (_norm(a), _norm(b)) if k)


def _pair_label(a: str | None, b: str | None) -> str:
    return f"{a} / {b}"


def _trunc(text: str | None, limit: int = _CONTEXT_DUMP_LIMIT) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _build_texts(dataset: dict) -> tuple[str, str]:
    """Текст пары документов: literal-тексты или cases + нейтральный разделитель."""
    docs = dataset["documents"]
    mode = dataset.get("text_mode", "literal")
    if mode == "literal":
        return docs["a"]["text"], docs["b"]["text"]
    if mode == "cases":
        separator = dataset["separator"]
        parts_a: list[str] = []
        parts_b: list[str] = []
        for case in dataset["cases"]:
            parts_a.append(case["de_sentence"])
            parts_a.append(separator)
            parts_b.append(case["at_sentence"])
            parts_b.append(separator)
        return " ".join(parts_a), " ".join(parts_b)
    raise SystemExit(f"Unknown text_mode in dataset: {mode!r}")


def _load_dataset(path: Path, name: str) -> dict:
    if not path.is_file():
        raise SystemExit(f"Dataset file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("dataset") != name:
        raise SystemExit(f"{path}: dataset name {data.get('dataset')!r} != {name!r}")
    gold = data.get("gold") or {}
    if not gold.get("positive_pairs"):
        raise SystemExit(f"{path}: gold.positive_pairs is empty")
    return data


# --------------------------------------------------------------------------
# LLM-обёртка: перехват вердиктов верификатора (для дампа отклонённых)
# --------------------------------------------------------------------------

def _parse_json_line(prompt: str, prefix: str):
    for line in prompt.splitlines():
        if line.startswith(prefix):
            try:
                return json.loads(line[len(prefix):])
            except json.JSONDecodeError:
                return []
    return []


def _parse_verification_batch(prompt: str) -> list[dict]:
    """Достать список batch-элементов из последней строки 'items: [...]' промпта."""
    for line in prompt.splitlines():
        if line.startswith("items: "):
            try:
                data = json.loads(line[len("items: "):])
            except json.JSONDecodeError:
                return []
            return data if isinstance(data, list) else []
    return []


def _parse_verdicts(raw: str) -> dict[int, dict]:
    """Разобрать ответ верификатора в {id: verdict}."""
    from src.analysis.llm import _parse_json_response

    parsed = _parse_json_response(raw)
    items = parsed.get("items") if isinstance(parsed, dict) else None
    verdicts: dict[int, dict] = {}
    if isinstance(items, list):
        for verdict in items:
            if not isinstance(verdict, dict):
                continue
            try:
                vid = int(verdict.get("id"))
            except (TypeError, ValueError):
                continue
            verdicts[vid] = verdict
    return verdicts


class VerdictRecorder:
    """Обёртка над LLM-вызовом, пишущая сырые вердикты верификации.

    run_llm_compare передаёт один llm_call и в Discovery, и в Verification.
    Различаем вызовы по маркеру промпта: Discovery -> 'terms_a:',
    Verification -> 'Ты проверяешь кандидатов'. Для верификации сохраняем
    (batch-элементы из промпта, вердикты из ответа), чтобы потом восстановить
    отклонённые элементы с их comment/reason.
    """

    def __init__(self, base_call):
        self._base = base_call
        self.discovery_raw: str | None = None
        self.verify_batches: list[dict] = []

    def __call__(self, prompt: str) -> str:
        raw = self._base(prompt)
        if VERIFICATION_MARKER in prompt:
            self.verify_batches.append({
                "batch": _parse_verification_batch(prompt),
                "verdicts": _parse_verdicts(raw),
            })
        else:
            self.discovery_raw = raw
        return raw


def _collect_rejected(batches: list[dict]) -> list[dict]:
    """Отклонённые верификатором элементы (verified=false или нет вердикта)."""
    rejected: list[dict] = []
    for chunk in batches:
        verdicts = chunk["verdicts"]
        for item in chunk["batch"]:
            if not isinstance(item, dict):
                continue
            try:
                vid = int(item.get("id"))
            except (TypeError, ValueError):
                continue
            verdict = verdicts.get(vid)
            if verdict and bool(verdict.get("verified")):
                continue
            confidence = None
            reason = ""
            if isinstance(verdict, dict):
                reason = str(verdict.get("comment") or "").strip()
                if verdict.get("confidence") is not None:
                    try:
                        confidence = float(verdict.get("confidence"))
                    except (TypeError, ValueError):
                        confidence = None
            if not reason:
                reason = "нет вердикта" if not verdict else "verified=false (без comment)"
            rejected.append({
                "type": item.get("type") or "pair",
                "lemma_a": item.get("lemma_a") or "",
                "lemma_b": item.get("lemma_b") or "",
                "lemma": item.get("lemma") or "",
                "relation_type": item.get("relation_type") or "",
                "country": item.get("country") or "",
                "meaning": item.get("meaning") or "",
                "context_a": _trunc(item.get("context_a")),
                "context_b": _trunc(item.get("context_b")),
                "context": _trunc(item.get("context")),
                "confidence": confidence,
                "reason": reason,
            })
    return rejected


# --------------------------------------------------------------------------
# Детерминированный fake-LLM (для smoke-теста без сети)
# --------------------------------------------------------------------------

def _fake_llm_call(prompt: str) -> str:
    """Фейковый LLM: строит пары/регионализмы из terms и отклоняет часть.

    Один вызов Discovery (по маркеру 'terms_a:') + N батчей Verification.
    Гарантирует, что smoke прогоняет весь контур, grounding-отсев и dump
    отклонённых и pairs, и regionalisms.
    """
    if DISCOVERY_MARKER in prompt:
        terms_a = _parse_json_line(prompt, "terms_a: ")
        terms_b = _parse_json_line(prompt, "terms_b: ")
        pairs: list[dict] = []
        if terms_a and terms_b:
            pairs.append({
                "lemma_a": terms_a[0], "lemma_b": terms_b[0],
                "relation_type": "lexical_equivalent", "concept": "fake",
                "meaning": "fake", "confidence": 0.9, "comment": "fake pair",
            })
        if len(terms_a) > 1 and len(terms_b) > 1:
            pairs.append({
                "lemma_a": terms_a[1], "lemma_b": terms_b[1],
                "relation_type": "functional_equivalent", "concept": "fake2",
                "meaning": "fake2", "confidence": 0.7, "comment": "fake pair 2",
            })
        # Галлюцинация — должна быть отброшена на grounding.
        pairs.append({
            "lemma_a": "HalluziniertFake", "lemma_b": terms_b[0] if terms_b else "FakeB",
            "relation_type": "lexical_equivalent", "concept": "fake-halluc",
            "meaning": "fake", "confidence": 0.1, "comment": "hallucination",
        })
        regionalisms: list[dict] = []
        if terms_b:
            regionalisms.append({
                "side": "B", "lemma": terms_b[0], "country": "AT",
                "meaning": "fake", "confidence": 0.8, "comment": "fake regionalism",
            })
        return json.dumps({"pairs": pairs, "regionalisms": regionalisms}, ensure_ascii=False)

    batch = _parse_verification_batch(prompt)
    items: list[dict] = []
    for entry in batch:
        if not isinstance(entry, dict):
            continue
        try:
            vid = int(entry.get("id"))
        except (TypeError, ValueError):
            continue
        keep = (len(items) == 0)  # первый элемент подтверждаем, остальные отклоняем
        items.append({
            "id": vid,
            "verified": keep,
            "confidence": 0.75 if keep else 0.2,
            "comment": "fake ok" if keep else "fake rejected: не эквивалент",
        })
    return json.dumps({"items": items}, ensure_ascii=False)


# --------------------------------------------------------------------------
# Дамп элементов (verified / rejected)
# --------------------------------------------------------------------------

def _pair_dump(item: dict) -> dict:
    return {
        "lemma_a": item.get("lemma_a") or "",
        "lemma_b": item.get("lemma_b") or "",
        "relation_type": item.get("relation_type") or "",
        "concept": item.get("concept") or "",
        "meaning": item.get("meaning") or "",
        "confidence": item.get("confidence"),
        "comment": item.get("comment") or "",
        "context_a": _trunc(item.get("context_a")),
        "context_b": _trunc(item.get("context_b")),
    }


def _regional_dump(item: dict) -> dict:
    lemma = item.get("lemma") or item.get("lemma_a") or item.get("lemma_b") or ""
    return {
        "side": item.get("side") or "",
        "lemma": lemma,
        "country": item.get("country") or "",
        "meaning": item.get("meaning") or "",
        "confidence": item.get("confidence"),
        "comment": item.get("comment") or "",
        "context": _trunc(item.get("context")),
    }


# --------------------------------------------------------------------------
# Метрики по шагам и отчёт по датасету
# --------------------------------------------------------------------------

def _recall_block(matched: int, total: int) -> dict:
    return {
        "matched": matched,
        "total": total,
        "recall": round(matched / total, 4) if total else None,
    }


def _keys_from_pairs(items) -> set[frozenset[str]]:
    keys: set[frozenset[str]] = set()
    for item in items or []:
        if not isinstance(item, dict):
            continue
        key = _pair_key(item.get("lemma_a"), item.get("lemma_b"))
        if len(key) == 2:
            keys.add(key)
    return keys


def _distinctive_sets(payload: dict) -> tuple[set[str], set[str]]:
    terms_a = {_norm(t) for t in (payload.get("terms_a") or []) if _norm(t)}
    terms_b = {_norm(t) for t in (payload.get("terms_b") or []) if _norm(t)}
    return terms_a, terms_b


def _verification_block(items, gold_keys: set[frozenset[str]]) -> dict:
    items = items or []
    predicted = 0
    matched: set[frozenset[str]] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        key = _pair_key(item.get("lemma_a"), item.get("lemma_b"))
        predicted += 1
        if len(key) == 2 and key in gold_keys and key not in matched:
            matched.add(key)
    tp = len(matched)
    fp = predicted - tp
    precision = (tp / predicted) if predicted else None
    recall = (tp / len(gold_keys)) if gold_keys else None
    if precision is None or recall is None:
        f1 = None
    elif (precision + recall) == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "predicted_positives": predicted,
        "tp": tp,
        "fp": fp,
        "fn": len(gold_keys) - tp,
        "precision": None if precision is None else round(precision, 4),
        "recall": None if recall is None else round(recall, 4),
        "f1": None if f1 is None else round(f1, 4),
        "matched_gold_pairs": sorted(" & ".join(sorted(k)) for k in matched),
    }


def _dataset_report(name: str, dataset: dict, res: dict, outcome: dict,
                    recorder: VerdictRecorder) -> dict:
    gold = dataset["gold"]
    positive = gold["positive_pairs"]
    hard_neg = gold.get("hard_negatives") or []
    gold_keys = {_pair_key(g["de_lemma"], g["at_lemma"]) for g in positive}
    hn_key_to_gold = {_pair_key(g["de_lemma"], g["at_lemma"]): g for g in hard_neg}

    payload = outcome.get("payload") or {}
    terms_a, terms_b = _distinctive_sets(payload)
    distinctive_ok = {
        _pair_key(g["de_lemma"], g["at_lemma"]): (
            _norm(g["de_lemma"]) in terms_a and _norm(g["at_lemma"]) in terms_b
        )
        for g in positive
    }

    discovery_keys = _keys_from_pairs((outcome.get("discovery") or {}).get("pairs"))
    grounded_keys = _keys_from_pairs((outcome.get("grounded") or {}).get("pairs"))
    verified_keys = _keys_from_pairs(outcome.get("pairs"))

    n_gold = len(gold_keys)
    distinctive_matched = sum(
        1 for g in positive
        if distinctive_ok[_pair_key(g["de_lemma"], g["at_lemma"])]
    )

    # Воронка потерь по каждой неподтверждённой gold-паре (первая стадия потери).
    fn_stages: dict[str, list[str]] = {
        "not_in_distinctive": [],
        "missed_by_discovery": [],
        "dropped_by_grounding": [],
        "rejected_by_verification": [],
    }
    for g in positive:
        key = _pair_key(g["de_lemma"], g["at_lemma"])
        if key in verified_keys:
            continue
        label = _pair_label(g["de_lemma"], g["at_lemma"])
        if not distinctive_ok.get(key, False):
            fn_stages["not_in_distinctive"].append(label)
        elif key not in discovery_keys:
            fn_stages["missed_by_discovery"].append(label)
        elif key not in grounded_keys:
            fn_stages["dropped_by_grounding"].append(label)
        else:
            fn_stages["rejected_by_verification"].append(label)

    def _hn_in(keys: set[frozenset[str]]) -> list[str]:
        return [
            _pair_label(g["de_lemma"], g["at_lemma"])
            for g in hard_neg
            if _pair_key(g["de_lemma"], g["at_lemma"]) in keys
        ]

    verified_hn: list[dict] = []
    for item in outcome.get("pairs") or []:
        key = _pair_key(item.get("lemma_a"), item.get("lemma_b"))
        if key in hn_key_to_gold:
            g = hn_key_to_gold[key]
            verified_hn.append({
                "pair": _pair_label(g["de_lemma"], g["at_lemma"]),
                "lemma_a": item.get("lemma_a") or "",
                "lemma_b": item.get("lemma_b") or "",
                "relation_type": item.get("relation_type") or "",
                "confidence": item.get("confidence"),
                "comment": item.get("comment") or "",
            })

    hn_discovery = _hn_in(discovery_keys)
    hn_grounded = _hn_in(grounded_keys)

    return {
        "dataset": name,
        "documents": {"a": res.get("doc_a") or {}, "b": res.get("doc_b") or {}},
        "gold": {"positives": len(positive), "hard_negatives": len(hard_neg)},
        "payload": {
            "terms_a": len(payload.get("terms_a") or []),
            "terms_b": len(payload.get("terms_b") or []),
        },
        "distinctive_recall": _recall_block(distinctive_matched, n_gold),
        "discovery_recall": _recall_block(len(gold_keys & discovery_keys), n_gold),
        "grounded_recall": _recall_block(len(gold_keys & grounded_keys), n_gold),
        "verification": _verification_block(outcome.get("pairs"), gold_keys),
        "fn_stages": fn_stages,
        "fn_stage_counts": {stage: len(v) for stage, v in fn_stages.items()},
        "hard_negatives_passed": {
            "total": len(hard_neg),
            "in_discovery": len(hn_discovery),
            "in_grounded": len(hn_grounded),
            "in_verified": len(verified_hn),
            "in_discovery_pairs": hn_discovery,
            "in_grounded_pairs": hn_grounded,
            "verified_pairs": verified_hn,
        },
        "counts": {
            "discovery_pairs": len((outcome.get("discovery") or {}).get("pairs") or []),
            "grounded_pairs": len((outcome.get("grounded") or {}).get("pairs") or []),
            "verified_pairs": len(outcome.get("pairs") or []),
            "discovery_regionalisms": len((outcome.get("discovery") or {}).get("regionalisms") or []),
            "grounded_regionalisms": len((outcome.get("grounded") or {}).get("regionalisms") or []),
            "verified_regionalisms": len(outcome.get("regionalisms") or []),
        },
        "verified_pairs": [_pair_dump(it) for it in (outcome.get("pairs") or [])],
        "verified_regionalisms": [_regional_dump(it) for it in (outcome.get("regionalisms") or [])],
        "rejected": _collect_rejected(recorder.verify_batches),
    }


# --------------------------------------------------------------------------
# Прогон: датасеты (изолированный SQLite) и живая пара (PostgreSQL)
# --------------------------------------------------------------------------

def run_dataset(name: str, dataset: dict, args, base_call) -> dict:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.db.models import Base
    from src.services.document_service import process_and_store_document

    started = time.time()
    tmpdir = Path(tempfile.mkdtemp(prefix=f"lingva_eval_discovery_{name}_"))
    db_path = tmpdir / f"eval_discovery_{name}.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=engine)
    SessionFactory = sessionmaker(bind=engine)
    db = SessionFactory()

    text_a, text_b = _build_texts(dataset)
    docs_meta = dataset["documents"]
    try:
        doc_a = process_and_store_document(
            db, io.BytesIO(text_a.encode("utf-8")),
            filename=docs_meta["a"]["filename"], country=docs_meta["a"].get("country"),
        )
        doc_b = process_and_store_document(
            db, io.BytesIO(text_b.encode("utf-8")),
            filename=docs_meta["b"]["filename"], country=docs_meta["b"].get("country"),
        )
        from src.query.compare import compare_documents
        from src.analysis.compare_llm import run_llm_compare

        res = compare_documents(db, doc_a.id, doc_b.id)
        recorder = VerdictRecorder(base_call)
        outcome = run_llm_compare(
            res, db=db, llm_call=recorder,
            batch_size=args.batch_size,
            max_terms_per_side=args.max_terms_per_side,
        )
    finally:
        db.close()
        engine.dispose()

    report = _dataset_report(name, dataset, res, outcome, recorder)
    report["db_path"] = str(db_path)
    report["elapsed_sec"] = round(time.time() - started, 2)
    return report


def _database_url() -> str | None:
    import os

    url = os.getenv("DATABASE_URL")
    if url:
        return url
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return None
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip() == "DATABASE_URL":
            return value.strip().strip('"').strip("'")
    return None


def run_live(doc_a_id: int, doc_b_id: int, args, base_call) -> dict:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.db.models import Document

    started = time.time()
    url = _database_url()
    if not url:
        return {"status": "error", "error": "DATABASE_URL не задан (.env отсутствует)"}
    engine = None
    db = None
    try:
        engine = create_engine(url)
        with engine.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
        SessionFactory = sessionmaker(bind=engine)
        db = SessionFactory()
        doc_a = db.get(Document, doc_a_id)
        doc_b = db.get(Document, doc_b_id)
        if doc_a is None or doc_b is None:
            return {
                "status": "skipped",
                "error": f"Документы id={doc_a_id}, id={doc_b_id} не найдены в БД",
                "found": {"a": doc_a is not None, "b": doc_b is not None},
            }
        from src.query.compare import compare_documents
        from src.analysis.compare_llm import run_llm_compare

        res = compare_documents(db, doc_a_id, doc_b_id)
        recorder = VerdictRecorder(base_call)
        outcome = run_llm_compare(
            res, db=db, llm_call=recorder,
            batch_size=args.batch_size,
            max_terms_per_side=args.max_terms_per_side,
        )
    except Exception as exc:  # noqa: BLE001 - живой режим не должен ронять eval датасетов
        return {"status": "error", "error": f"live run failed: {exc}"}
    finally:
        if db is not None:
            db.close()
        if engine is not None:
            engine.dispose()

    payload = outcome.get("payload") or {}
    return {
        "status": "ok",
        "documents": {"a": res.get("doc_a") or {}, "b": res.get("doc_b") or {}},
        "payload": {
            "terms_a": len(payload.get("terms_a") or []),
            "terms_b": len(payload.get("terms_b") or []),
        },
        "counts": {
            "discovery_pairs": len((outcome.get("discovery") or {}).get("pairs") or []),
            "grounded_pairs": len((outcome.get("grounded") or {}).get("pairs") or []),
            "verified_pairs": len(outcome.get("pairs") or []),
            "discovery_regionalisms": len((outcome.get("discovery") or {}).get("regionalisms") or []),
            "grounded_regionalisms": len((outcome.get("grounded") or {}).get("regionalisms") or []),
            "verified_regionalisms": len(outcome.get("regionalisms") or []),
        },
        "gold": "N/A (живая пара без разметки)",
        "orthographic": [
            {
                "word_a": it.get("word_a") or "",
                "word_b": it.get("word_b") or "",
                "confidence": it.get("confidence"),
            }
            for it in ((res.get("semantic_candidates") or {}).get("orthographic") or [])
            if isinstance(it, dict)
        ],
        "verified_pairs": [_pair_dump(it) for it in (outcome.get("pairs") or [])],
        "verified_regionalisms": [_regional_dump(it) for it in (outcome.get("regionalisms") or [])],
        "rejected": _collect_rejected(recorder.verify_batches),
        "elapsed_sec": round(time.time() - started, 2),
    }


# --------------------------------------------------------------------------
# Печать отчётов
# --------------------------------------------------------------------------

def _print_rejected(it: dict) -> None:
    kind = it.get("type") or "pair"
    if kind == "regionalism":
        word = it.get("lemma") or it.get("lemma_a") or it.get("lemma_b") or ""
        print(
            f"  [{kind}] lemma={word} country={it.get('country') or '-'} "
            f"meaning={it.get('meaning') or '-'} reason={it.get('reason')}"
        )
    else:
        print(
            f"  [{kind}] {it.get('lemma_a') or '-'} ~ {it.get('lemma_b') or '-'} "
            f"rel={it.get('relation_type') or '-'} reason={it.get('reason')}"
        )
    if it.get("context_a") or it.get("context_b"):
        print(f"      ctx_a: {it.get('context_a') or '-'}")
        print(f"      ctx_b: {it.get('context_b') or '-'}")
    elif it.get("context"):
        print(f"      ctx: {it.get('context')}")


def _print_dataset_report(report: dict) -> None:
    line = "=" * 72
    print()
    print(line)
    print(f"EVAL DISCOVERY (new contour) :: {report['dataset']}")
    print(line)
    docs = report["documents"]
    print(
        f"documents  : {docs['a'].get('filename')} ({docs['a'].get('country')}) "
        f"vs {docs['b'].get('filename')} ({docs['b'].get('country')})"
    )
    gold = report["gold"]
    print(f"gold       : positives={gold['positives']} hard_negatives={gold['hard_negatives']}")
    pl = report["payload"]
    print(f"payload    : terms_a={pl['terms_a']} terms_b={pl['terms_b']}")
    print(f"elapsed    : {report.get('elapsed_sec')}s")
    print()
    print("--- recall funnel (strict lemma-set, gold positives) ---")
    for label, block in (
        ("distinctive", report["distinctive_recall"]),
        ("discovery", report["discovery_recall"]),
        ("grounded", report["grounded_recall"]),
    ):
        val = "N/A" if block["recall"] is None else f"{block['recall']:.4f}"
        print(f"{label:<12}: {block['matched']}/{block['total']} = {val}")
    v = report["verification"]
    p = "N/A" if v["precision"] is None else f"{v['precision']:.4f}"
    r = "N/A" if v["recall"] is None else f"{v['recall']:.4f}"
    f = "N/A" if v["f1"] is None else f"{v['f1']:.4f}"
    print()
    print("--- verification ---")
    print(
        f"P/R/F1: {p} / {r} / {f}  "
        f"(TP={v['tp']}, FP={v['fp']}, FN={v['fn']}, predicted={v['predicted_positives']})"
    )
    print(f"matched_gold_pairs: {v['matched_gold_pairs']}")
    print()
    print("--- FN loss funnel (gold pairs missed, first losing stage) ---")
    for stage, items in report["fn_stages"].items():
        print(f"{stage:<26}: {len(items)} {items}")
    print()
    hn = report["hard_negatives_passed"]
    print("--- hard negatives passed ---")
    print(
        f"total={hn['total']} | in_discovery={hn['in_discovery']} "
        f"in_grounded={hn['in_grounded']} in_verified={hn['in_verified']}"
    )
    for it in hn["verified_pairs"]:
        print(
            f"  VERIFIED HARD-NEG: {it['pair']} rel={it['relation_type']} "
            f"comment={it['comment']}"
        )
    print()
    print(f"--- rejected by verifier ({len(report['rejected'])}) ---")
    for it in report["rejected"]:
        _print_rejected(it)


def _print_live_report(report: dict) -> None:
    line = "=" * 72
    print()
    print(line)
    print("EVAL DISCOVERY (new contour) :: live pair")
    print(line)
    if report.get("status") != "ok":
        print(f"status={report.get('status')} error={report.get('error')}")
        return
    docs = report["documents"]
    print(
        f"documents  : {docs['a'].get('id')}:{docs['a'].get('filename')} "
        f"({docs['a'].get('country')}) vs "
        f"{docs['b'].get('id')}:{docs['b'].get('filename')} "
        f"({docs['b'].get('country')})"
    )
    pl = report["payload"]
    c = report["counts"]
    print(f"payload    : terms_a={pl['terms_a']} terms_b={pl['terms_b']}")
    print(
        f"counts     : discovery_pairs={c['discovery_pairs']} -> "
        f"grounded_pairs={c['grounded_pairs']} -> verified_pairs={c['verified_pairs']} | "
        f"regionalisms {c['discovery_regionalisms']} -> {c['grounded_regionalisms']} -> "
        f"{c['verified_regionalisms']}"
    )
    print(f"elapsed    : {report.get('elapsed_sec')}s")
    print()
    print(f"--- verified pairs ({len(report['verified_pairs'])}) ---")
    for it in report["verified_pairs"]:
        print(
            f"  {it['lemma_a']} ~ {it['lemma_b']}  rel={it['relation_type']} "
            f"conf={it['confidence']} concept={it['concept']} comment={it['comment']}"
        )
        print(f"      ctx_a: {it['context_a'] or '-'}")
        print(f"      ctx_b: {it['context_b'] or '-'}")
    ortho = report.get("orthographic") or []
    print()
    print(f"--- orthographic pairs ({len(ortho)}) ---")
    for it in ortho:
        print(f"  {it['word_a']} ~ {it['word_b']}")
    print()
    print(f"--- verified regionalisms ({len(report['verified_regionalisms'])}) ---")
    for it in report["verified_regionalisms"]:
        print(
            f"  side={it['side']} lemma={it['lemma']} country={it['country']} "
            f"meaning={it['meaning']} conf={it['confidence']} comment={it['comment']}"
        )
        print(f"      ctx: {it['context'] or '-'}")
    print()
    print(f"--- rejected by verifier ({len(report['rejected'])}) ---")
    for it in report["rejected"]:
        _print_rejected(it)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Eval нового контура Discovery -> Grounding -> Verification.",
    )
    parser.add_argument(
        "--dataset", choices=["synthetic", "realistic", "all"], default="all",
        help="Какой датасет прогонять (по умолчанию all).",
    )
    parser.add_argument(
        "--live-docs", nargs=2, type=int, default=[19, 20],
        metavar=("A_ID", "B_ID"),
        help="ID пары документов для живого прогона из PostgreSQL (по умолчанию 19 20).",
    )
    parser.add_argument(
        "--skip-live", action="store_true",
        help="Не запускать живой прогон по PostgreSQL.",
    )
    parser.add_argument(
        "--skip-datasets", action="store_true",
        help="Не запускать прогон по датасетам (только живая пара).",
    )
    parser.add_argument(
        "--fake-llm", action="store_true",
        help="Детерминированный fake-LLM (smoke-тест без сети).",
    )
    parser.add_argument(
        "--max-terms-per-side", type=int, default=None,
        help="Лимит терминов на сторону в Discovery payload (по умолчанию без лимита, до 280).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=15,
        help="Размер батча Verification (по умолчанию 15).",
    )
    parser.add_argument(
        "--json-out", default=None,
        help="Путь для сохранения отчёта в JSON (опционально).",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.fake_llm:
        base_call = _fake_llm_call
    else:
        from src.analysis.compare_llm import _LLM_TEMPERATURE
        from src.analysis.llm import complete_once

        def base_call(prompt: str) -> str:
            # Детерминированный вызов: тот же temperature=0.0, что и в _call_llm.
            return complete_once(prompt, temperature=_LLM_TEMPERATURE)

    names = ["synthetic", "realistic"] if args.dataset == "all" else [args.dataset]
    if args.skip_datasets:
        names = []
    reports: dict[str, dict] = {}
    for name in names:
        dataset = _load_dataset(DATASET_FILES[name], name)
        report = run_dataset(name, dataset, args, base_call)
        reports[name] = report
        _print_dataset_report(report)

    live_report: dict | None = None
    exit_code = 0
    if not args.skip_live:
        live_report = run_live(args.live_docs[0], args.live_docs[1], args, base_call)
        _print_live_report(live_report)
        if live_report.get("status") == "error":
            exit_code = 2

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "llm_mode": "fake" if args.fake_llm else "real",
        "max_terms_per_side": args.max_terms_per_side,
        "batch_size": args.batch_size,
        "datasets": reports,
        "live": live_report,
    }
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        print(f"[eval_discovery] json written: {out_path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())







