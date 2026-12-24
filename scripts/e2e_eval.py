#!/usr/bin/env python3
"""E2E evaluation for Lingva-Analyze (DE vs AT): strict metrics + DB isolation.

Пайплайн в этом скрипте не переписывается: вызываются только production-функции
process_and_store_document -> compare_documents -> build_candidate_payload ->
(LLM on) verify_compare_candidates -> save_verified_compare_items.
Здесь считаются только метрики по их выходам.

Правила:
- TP/FP строгие: точное совпадение неупорядоченного множества лемм
  (case-insensitive) с gold. prefix / half_match / mangling — только
  диагностика и в P/R/F1 не входят.
- LLM off (по умолчанию): LLM_API_KEY="" и пустой временный
  LINGVA_LLM_SETTINGS_FILE; verify_compare_candidates не вызывается,
  verification P/R/F1 печатается как N/A.
- Каждый датасет получает отдельный временный SQLite-файл; DATABASE_URL
  перезаписывается безусловно до импорта src.db.* и проверяется assert'ом.
- ComparisonResult в production append-only: persistence-проба дважды вызывает
  save_verified_compare_items на 2 фиксированных items в отдельной БД.
"""

from __future__ import annotations

import argparse
import io
import inspect
import json
import os
import re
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

# 2 фиксированных items для persistence-пробы (append-only ComparisonResult).
PERSISTENCE_ITEMS = [
    {
        "lemma_a": "Aprikose",
        "lemma_b": "Marille",
        "kind": "lexical_pair",
        "concept": "абрикос",
        "country": None,
        "de_word": "Aprikose",
        "at_word": "Marille",
        "ch_word": None,
        "meaning": "плод абрикоса",
        "confidence": 0.95,
        "comment": "Фиксированный тестовый элемент: пара DE/AT.",
    },
    {
        "lemma_a": "",
        "lemma_b": "Jänner",
        "kind": "regional_word",
        "concept": "январь",
        "country": "AT",
        "meaning": "Januar",
        "confidence": 0.9,
        "comment": "Фиксированный тестовый элемент: австрицизм.",
    },
]

_LETTERS_RE = re.compile(r"[^A-Za-zÄÖÜäöüß]")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="E2E evaluation (DE vs AT) on real production pipeline functions.",
    )
    parser.add_argument(
        "--dataset", choices=["synthetic", "realistic", "all"], default="all",
        help="Какой датасет прогонять (по умолчанию all).",
    )
    parser.add_argument(
        "--with-llm", action="store_true",
        help="Разрешить вызов verify_compare_candidates (по умолчанию LLM изолирован и выключен).",
    )
    parser.add_argument(
        "--limit", type=int, default=5,
        help="limit для verify_compare_candidates (по умолчанию 5).",
    )
    parser.add_argument(
        "--json-out", default=None,
        help="Путь для сохранения отчёта в JSON (опционально).",
    )
    return parser.parse_args()


def _prepare_isolation(with_llm: bool) -> dict:
    """Изоляция БД и LLM до импорта src.db.* / src.analysis.*."""
    tmpdir = Path(tempfile.mkdtemp(prefix="lingva_e2e_eval_"))
    bootstrap_db = tmpdir / "bootstrap.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{bootstrap_db}"
    assert os.environ["DATABASE_URL"].startswith(f"sqlite:///{tmpdir}"), (
        "DB isolation failed: DATABASE_URL is not inside the eval tmpdir"
    )
    info = {
        "tmpdir": str(tmpdir),
        "bootstrap_db_url": os.environ["DATABASE_URL"],
        "llm_mode": "on" if with_llm else "off",
        "llm_settings_file": None,
    }
    if not with_llm:
        os.environ["LLM_API_KEY"] = ""
        empty_settings = tmpdir / "llm_settings_empty.json"
        empty_settings.write_text("{}", encoding="utf-8")
        os.environ["LINGVA_LLM_SETTINGS_FILE"] = str(empty_settings)
        info["llm_settings_file"] = str(empty_settings)
    return info


def _assert_llm_isolated() -> None:
    """Проверяет, что LLM реально выключен на уровне настроек production."""
    from src.analysis.settings import load_raw

    key = (load_raw().get("api_key") or "").strip()
    if key:
        raise SystemExit(
            "LLM isolation failed: settings.load_raw() still exposes an API key; "
            "refusing to run in LLM-off mode."
        )


def _read_git_commit(repo_root: Path) -> str:
    """Короткий хеш HEAD без запуска подпроцессов."""
    head = repo_root / ".git" / "HEAD"
    if not head.is_file():
        return "unknown"
    raw = head.read_text(encoding="utf-8").strip()
    if not raw.startswith("ref:"):
        return raw[:7] or "unknown"
    ref = raw.split(":", 1)[1].strip()
    ref_file = repo_root / ".git" / ref
    if ref_file.is_file():
        return (ref_file.read_text(encoding="utf-8").strip() or "unknown")[:7]
    packed = repo_root / ".git" / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + ref):
                return line.split()[0][:7]
    return "unknown"


# --------------------------------------------------------------------------
# Данные и gold
# --------------------------------------------------------------------------

def _norm(value: str | None) -> str:
    return (value or "").strip().lower()


def _pair_key(a: str | None, b: str | None) -> frozenset[str]:
    return frozenset(k for k in (_norm(a), _norm(b)) if k)


def _p5(value: str | None) -> str:
    return _LETTERS_RE.sub("", _norm(value))[:5]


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
    for section in ("positive_pairs", "hard_negatives"):
        entries = gold.get(section) or []
        if not entries:
            raise SystemExit(f"{path}: gold.{section} is empty")
        for entry in entries:
            for field in ("de_lemma", "at_lemma", "in_seed_dictionary"):
                if field not in entry:
                    raise SystemExit(f"{path}: gold.{section} entry misses {field!r}: {entry}")
            if not isinstance(entry["in_seed_dictionary"], bool):
                raise SystemExit(f"{path}: gold.{section}.in_seed_dictionary must be bool: {entry}")
    keys = [_pair_key(g["de_lemma"], g["at_lemma"]) for g in gold["positive_pairs"]]
    if len(keys) != len(set(keys)):
        raise SystemExit(f"{path}: duplicate gold positive pairs")
    return data


# --------------------------------------------------------------------------
# Вызовы production
# --------------------------------------------------------------------------

def _seed_dictionary(engine, session_factory) -> dict:
    """Сидирует production-словарь в изолированную БД и восстанавливает модуль."""
    import src.db.seed_dictionary as seed_mod
    from src.db.models import RegionalWord

    original_engine, original_session = seed_mod.engine, seed_mod.SessionLocal
    seed_mod.engine = engine
    seed_mod.SessionLocal = session_factory
    try:
        seed_mod.seed_data()
    finally:
        seed_mod.engine, seed_mod.SessionLocal = original_engine, original_session

    db = session_factory()
    try:
        rows = db.query(RegionalWord).all()
        at_lemmas = sorted({_norm(r.lemma) for r in rows if r.region == "AT"})
        ch_lemmas = sorted({_norm(r.lemma) for r in rows if r.region == "CH"})
    finally:
        db.close()
    return {"rows_total": len(rows), "at_lemmas": at_lemmas, "ch_lemmas": ch_lemmas}


# --------------------------------------------------------------------------
# Метрики
# --------------------------------------------------------------------------

def _pairs_from_pool(items: list[dict] | None) -> tuple[set[frozenset[str]], int]:
    """Пары из semantic-пулов production (vector_pair / rare_probe)."""
    pairs: set[frozenset[str]] = set()
    ignored = 0
    for item in items or []:
        kind = (item.get("kind") or "").strip()
        if kind == "vector_pair":
            a, b = item.get("word_a"), item.get("word_b")
        elif kind == "rare_probe":
            a, b = item.get("nearest_in_a"), item.get("word")
        else:
            ignored += 1
            continue
        key = _pair_key(a, b)
        if len(key) == 2:
            pairs.add(key)
        else:
            ignored += 1
    return pairs, ignored


def _pairs_from_payload(payload: list[dict]) -> tuple[set[frozenset[str]], int]:
    """Пары из production-payload: термы уже очищены build_candidate_payload."""
    pairs: set[frozenset[str]] = set()
    one_sided = 0
    for item in payload:
        key = _pair_key(item.get("lemma_a"), item.get("lemma_b"))
        if len(key) == 2:
            pairs.add(key)
        else:
            one_sided += 1
    return pairs, one_sided


def _recall_block(predicted: set[frozenset[str]], gold_keys: set[frozenset[str]],
                  in_seed: set[frozenset[str]]) -> dict:
    matched = predicted & gold_keys

    def _frac(subset: set[frozenset[str]]) -> dict:
        hit = subset & matched
        return {
            "matched": len(hit),
            "total": len(subset),
            "recall": round(len(hit) / len(subset), 4) if subset else None,
        }

    return {
        "overall": _frac(gold_keys),
        "in_seed": _frac(in_seed),
        "out_of_seed": _frac(gold_keys - in_seed),
    }


def _verify_block(items: list[dict], gold_keys: set[frozenset[str]]) -> dict:
    """Строгие verification-метрики.

    Правило: предсказанный позитив = item с kind != 'other'; kind == 'other'
    считается отклонённым и в FP не попадает. TP = число уникальных сматченных
    gold-пар; FP = любой предсказанный позитив, не давший нового TP
    (включая дубли и односторонние).
    """
    predicted: list[tuple[str, str]] = []
    skipped_other = 0
    malformed = 0
    for item in items:
        kind = (item.get("kind") or "").strip().lower()
        if kind == "other":
            skipped_other += 1
            continue
        a, b = _norm(item.get("lemma_a")), _norm(item.get("lemma_b"))
        if not a or not b or not kind:
            malformed += 1
        predicted.append((a, b))

    tp = 0
    fp = 0
    matched: set[frozenset[str]] = set()
    for a, b in predicted:
        key = _pair_key(a, b)
        if a and b and a != b and key in gold_keys and key not in matched:
            matched.add(key)
            tp += 1
        else:
            fp += 1

    n_pred = len(predicted)
    precision = (tp / n_pred) if n_pred else None
    recall = (tp / len(gold_keys)) if gold_keys else None
    if precision is None or recall is None:
        f1 = None
    elif (precision + recall) == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    predicted_keys = {
        _pair_key(a, b) for a, b in predicted if a and b and a != b
    }
    return {
        "items_total": len(items),
        "predicted_positives": n_pred,
        "skipped_kind_other": skipped_other,
        "malformed_items": malformed,
        "tp": tp,
        "fp": fp,
        "precision": None if precision is None else round(precision, 4),
        "recall": None if recall is None else round(recall, 4),
        "f1": None if f1 is None else round(f1, 4),
        "matched_gold_pairs": sorted(" & ".join(sorted(k)) for k in matched),
        "predicted_keys": predicted_keys,
    }


def _diagnostics(predicted_keys: set[frozenset[str]],
                 gold_pairs: list[dict],
                 gold_keys: set[frozenset[str]],
                 payload: list[dict],
                 payload_pairs: set[frozenset[str]],
                 pool_pairs: set[frozenset[str]],
                 hard_negatives: list[dict]) -> dict:
    """Диагностика: в P/R/F1 не входит."""
    gold_lemma_set = {_norm(g["de_lemma"]) for g in gold_pairs} | {
        _norm(g["at_lemma"]) for g in gold_pairs
    }
    gold_p5 = {frozenset((_p5(g["de_lemma"]), _p5(g["at_lemma"]))) for g in gold_pairs}

    prefix_only: list[str] = []
    half_match: list[str] = []
    for key in sorted(predicted_keys - gold_keys, key=lambda s: sorted(s)):
        lem = sorted(key)
        label = " & ".join(lem)
        if len(lem) == 2 and frozenset((_p5(lem[0]), _p5(lem[1]))) in gold_p5:
            prefix_only.append(label)
        elif any(l in gold_lemma_set for l in lem):
            half_match.append(label)

    payload_lemmas = {
        _norm(item.get(field))
        for item in payload
        for field in ("lemma_a", "lemma_b")
        if _norm(item.get(field))
    }
    hn_any = [
        f"{g['de_lemma']} / {g['at_lemma']}"
        for g in hard_negatives
        if _norm(g["de_lemma"]) in payload_lemmas or _norm(g["at_lemma"]) in payload_lemmas
    ]
    hn_pair_payload = [
        f"{g['de_lemma']} / {g['at_lemma']}"
        for g in hard_negatives
        if _pair_key(g["de_lemma"], g["at_lemma"]) in payload_pairs
    ]
    hn_pair_pool = [
        f"{g['de_lemma']} / {g['at_lemma']}"
        for g in hard_negatives
        if _pair_key(g["de_lemma"], g["at_lemma"]) in pool_pairs
    ]
    return {
        "prefix_only": prefix_only,
        "half_match": half_match,
        "hard_negatives_any_lemma_in_payload": hn_any,
        "hard_negatives_as_pair_in_payload": hn_pair_payload,
        "hard_negatives_as_pair_in_pool": hn_pair_pool,
    }


def _mangling_diagnostics(db, doc_a_id: int, doc_b_id: int,
                          gold_pairs: list[dict], idx_a: set[str], idx_b: set[str]) -> list[str]:
    """Gold-леммы, отсутствующие в восстановленном индексе документа."""
    from src.db.models import LexicalIndex, Sentence, Token

    def _tokens_like(doc_id: int, prefix: str) -> list[tuple[str, str]]:
        rows = (
            db.query(LexicalIndex.word_form, Token.lemma)
            .join(Token, LexicalIndex.token_id == Token.id)
            .join(Sentence, LexicalIndex.sentence_id == Sentence.id)
            .filter(Sentence.document_id == doc_id)
            .all()
        )
        return sorted({
            (wf, lemma) for wf, lemma in rows
            if wf and prefix and prefix in wf.lower()
        })[:3]

    notes: list[str] = []
    for gold in gold_pairs:
        de_lemma, at_lemma = gold["de_lemma"], gold["at_lemma"]
        if _norm(de_lemma) not in idx_a:
            notes.append(
                f"DE '{de_lemma}' absent; spaCy tokens near prefix: "
                f"{_tokens_like(doc_a_id, _p5(de_lemma))}"
            )
        if _norm(at_lemma) not in idx_b:
            notes.append(
                f"AT '{at_lemma}' absent; spaCy tokens near prefix: "
                f"{_tokens_like(doc_b_id, _p5(at_lemma))}"
            )
    return notes


def _persistence_probe(tmpdir: Path, dataset_name: str) -> dict:
    """Двойное сохранение 2 фиксированных items в отдельной временной БД."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from src.analysis.compare_llm import save_verified_compare_items
    from src.db.models import (
        Base, ComparisonResult, LexicalPair, RegionalWord, SemanticShift,
    )

    db_path = tmpdir / f"persistence_{dataset_name}.db"
    db_url = f"sqlite:///{db_path}"
    os.environ["DATABASE_URL"] = db_url
    assert os.environ["DATABASE_URL"] == db_url

    engine = create_engine(db_url)
    Base.metadata.create_all(bind=engine)
    SessionFactory = sessionmaker(bind=engine)
    db = SessionFactory()
    try:
        first = save_verified_compare_items(db, PERSISTENCE_ITEMS)
        second = save_verified_compare_items(db, PERSISTENCE_ITEMS)
        rows = {
            "comparison_results": db.query(ComparisonResult).count(),
            "lexical_pairs": db.query(LexicalPair).count(),
            "semantic_shifts": db.query(SemanticShift).count(),
            "regional_dictionary": db.query(RegionalWord).count(),
        }
    finally:
        db.close()
        engine.dispose()

    n_items = len(PERSISTENCE_ITEMS)
    return {
        "db_path": str(db_path),
        "items": n_items,
        "first_save": first,
        "second_save": second,
        "rows": rows,
        "append_only_comparison_results": rows["comparison_results"] == 2 * n_items,
        "append_only_expected_rows": 2 * n_items,
        "dictionaries_unchanged_on_repeat": (
            second["lexical_pairs"] == 0
            and second["semantic_shifts"] == 0
            and second["regional_dictionary"] == 0
        ),
    }


# --------------------------------------------------------------------------
# Прогон одного датасета
# --------------------------------------------------------------------------

def run_dataset(name: str, dataset: dict, args, git_commit: str, isolation: dict) -> dict:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from src.analysis.compare_llm import (
        build_candidate_payload, save_verified_compare_items,
    )
    from src.db.crud import get_document_index_from_db
    from src.db.models import (
        Base, ComparisonResult, LexicalPair, RegionalWord, SemanticShift,
    )
    from src.nlp.processor import MODEL_NAME
    from src.query.compare import compare_documents
    from src.services.document_service import process_and_store_document

    started = time.time()
    tmpdir = Path(isolation["tmpdir"])
    db_path = tmpdir / f"eval_{name}.db"
    db_url = f"sqlite:///{db_path}"
    os.environ["DATABASE_URL"] = db_url
    assert os.environ["DATABASE_URL"] == db_url

    engine = create_engine(db_url)
    Base.metadata.create_all(bind=engine)
    SessionFactory = sessionmaker(bind=engine)

    text_a, text_b = _build_texts(dataset)
    docs_meta = dataset["documents"]
    gold_pairs = dataset["gold"]["positive_pairs"]
    hard_negatives = dataset["gold"]["hard_negatives"]
    gold_keys = {_pair_key(g["de_lemma"], g["at_lemma"]) for g in gold_pairs}
    in_seed_keys = {
        _pair_key(g["de_lemma"], g["at_lemma"])
        for g in gold_pairs if g["in_seed_dictionary"]
    }

    seeded = _seed_dictionary(engine, SessionFactory)
    verification: dict = {"status": "N/A", "called": False, "limit": args.limit}
    db = SessionFactory()
    try:
        # --- production pipeline (без собственной логики пайплайна) ---
        doc_a = process_and_store_document(
            db, io.BytesIO(text_a.encode("utf-8")),
            filename=docs_meta["a"]["filename"], country=docs_meta["a"]["country"],
        )
        doc_b = process_and_store_document(
            db, io.BytesIO(text_b.encode("utf-8")),
            filename=docs_meta["b"]["filename"], country=docs_meta["b"]["country"],
        )
        res = compare_documents(db, doc_a.id, doc_b.id)
        payload = build_candidate_payload(res)
        max_per_side = inspect.signature(
            build_candidate_payload
        ).parameters["max_per_side"].default

        sem = res.get("semantic_candidates") or {}
        llm_pool_pairs, _ = _pairs_from_pool(sem.get("llm_pool"))
        deferred_pairs, _ = _pairs_from_pool(sem.get("deferred_pool"))
        payload_pairs, payload_one_sided = _pairs_from_payload(payload)

        predicted_for_diag = payload_pairs
        if args.with_llm:
            from src.analysis.compare_llm import verify_compare_candidates

            try:
                items = verify_compare_candidates(payload, limit=args.limit)
            except Exception as exc:  # noqa: BLE001 - статус должен попасть в отчёт
                verification = {
                    "status": "error", "called": True, "limit": args.limit,
                    "error": str(exc),
                }
            else:
                block = _verify_block(items, gold_keys)
                predicted_for_diag = block.pop("predicted_keys")
                saved = save_verified_compare_items(db, items)
                verification = {
                    "status": "ok", "called": True, "limit": args.limit,
                    "saved": saved, **block,
                    "db_rows_after_save": {
                        "comparison_results": db.query(ComparisonResult).count(),
                        "lexical_pairs": db.query(LexicalPair).count(),
                        "semantic_shifts": db.query(SemanticShift).count(),
                        "regional_dictionary": db.query(RegionalWord).count(),
                    },
                }
        else:
            verification["reason"] = (
                'LLM disabled: LLM_API_KEY="" and empty LINGVA_LLM_SETTINGS_FILE'
            )
        idx_a = {k.lower() for k in get_document_index_from_db(db, doc_a.id)}
        idx_b = {k.lower() for k in get_document_index_from_db(db, doc_b.id)}

        diagnostics = _diagnostics(
            predicted_for_diag, gold_pairs, gold_keys, payload, payload_pairs,
            llm_pool_pairs | deferred_pairs, hard_negatives,
        )
        diagnostics["mangling"] = _mangling_diagnostics(
            db, doc_a.id, doc_b.id, gold_pairs, idx_a, idx_b,
        )

        seeded_at = set(seeded["at_lemmas"])
        seed_check = [
            f"{g['de_lemma']} / {g['at_lemma']}: "
            f"declared={g['in_seed_dictionary']} "
            f"actual={_norm(g['at_lemma']) in seeded_at}"
            for g in gold_pairs
            if bool(g["in_seed_dictionary"]) != (_norm(g["at_lemma"]) in seeded_at)
        ]

        report = {
            "dataset": name,
            "dataset_version": dataset.get("version"),
            "db_path": str(db_path),
            "git_commit": git_commit,
            "spacy_model": MODEL_NAME,
            "seeded_dictionary": seeded,
            "seed_dictionary_check": {"mismatches": seed_check},
            "documents": {
                "a": {
                    "id": doc_a.id,
                    "filename": doc_a.filename,
                    "country": doc_a.country,
                    "unique_lemmas": res["unique_a_total"],
                },
                "b": {
                    "id": doc_b.id,
                    "filename": doc_b.filename,
                    "country": doc_b.country,
                    "unique_lemmas": res["unique_b_total"],
                },
            },
            "gold": {
                "positives": len(gold_pairs),
                "in_seed": len(in_seed_keys),
                "out_of_seed": len(gold_keys) - len(in_seed_keys),
                "hard_negatives": len(hard_negatives),
            },
            "meta": {
                "embedder_available": bool(sem.get("embedder_available")),
                "max_per_side": max_per_side,
                "llm_limit": args.limit,
                "llm_mode": isolation["llm_mode"],
                "llm_settings_file": isolation["llm_settings_file"],
            },
            "pool_sizes": {
                "total_unique": sem.get("total_unique"),
                "llm_budget": sem.get("llm_budget"),
                "llm_pool": len(sem.get("llm_pool") or []),
                "orthographic": len(sem.get("orthographic") or []),
                "deferred_pool": len(sem.get("deferred_pool") or []),
                "payload": len(payload),
                "payload_pairs": len(payload_pairs),
                "payload_one_sided": payload_one_sided,
            },
            "candidate_recall": {
                "llm_pool": _recall_block(llm_pool_pairs, gold_keys, in_seed_keys),
                "deferred_pool": _recall_block(deferred_pairs, gold_keys, in_seed_keys),
                "payload": _recall_block(payload_pairs, gold_keys, in_seed_keys),
            },
            "verification": verification,
            "diagnostics": diagnostics,
        }
    finally:
        db.close()
        engine.dispose()

    report["persistence"] = _persistence_probe(tmpdir, name)
    os.environ["DATABASE_URL"] = db_url
    report["elapsed_sec"] = round(time.time() - started, 2)
    return report


# --------------------------------------------------------------------------
# Отчёт
# --------------------------------------------------------------------------

def _fmt_recall(block: dict) -> str:
    overall, in_seed, out_seed = block["overall"], block["in_seed"], block["out_of_seed"]

    def _val(entry: dict) -> str:
        return "N/A" if entry["recall"] is None else f"{entry['recall']:.3f}"

    return (
        f"{overall['matched']}/{overall['total']} = {_val(overall)} | "
        f"in_seed {in_seed['matched']}/{in_seed['total']} = {_val(in_seed)} | "
        f"out_of_seed {out_seed['matched']}/{out_seed['total']} = {_val(out_seed)}"
    )


def print_report(report: dict) -> None:
    meta, gold, pools = report["meta"], report["gold"], report["pool_sizes"]
    verification, diagnostics = report["verification"], report["diagnostics"]
    persistence = report["persistence"]
    line = "=" * 72

    print()
    print(line)
    print(f"E2E EVAL :: {report['dataset']} (v{report['dataset_version']})")
    print(line)
    print(f"db_path            : {report['db_path']}")
    print(f"git_commit         : {report['git_commit']}")
    print(f"spacy_model        : {report['spacy_model']}")
    docs = report["documents"]
    print(
        f"documents          : {docs['a']['filename']} (unique={docs['a']['unique_lemmas']}) "
        f"vs {docs['b']['filename']} (unique={docs['b']['unique_lemmas']})"
    )
    seeded = report["seeded_dictionary"]
    print(
        f"seeded_dictionary  : {seeded['rows_total']} rows | "
        f"AT={seeded['at_lemmas']} | CH={seeded['ch_lemmas']}"
    )
    print(
        f"gold               : positives={gold['positives']} "
        f"(in_seed={gold['in_seed']}, out_of_seed={gold['out_of_seed']}) | "
        f"hard_negatives={gold['hard_negatives']}"
    )
    mismatches = report["seed_dictionary_check"]["mismatches"]
    print(f"gold seed check    : mismatches={len(mismatches)} {mismatches}")
    print(
        f"embedder_available : {meta['embedder_available']} | "
        f"max_per_side={meta['max_per_side']} | llm_limit={meta['llm_limit']}"
    )
    if meta["llm_mode"] == "off":
        print(
            "llm_mode           : OFF (isolated: LLM_API_KEY=\"\", "
            f"LINGVA_LLM_SETTINGS_FILE={meta['llm_settings_file']})"
        )
    else:
        print("llm_mode           : ON (ambient settings из env / data/llm_settings.json)")
    print(f"elapsed            : {report['elapsed_sec']}s")
    print(
        f"pools              : total_unique={pools['total_unique']}, "
        f"llm_budget={pools['llm_budget']}, llm_pool={pools['llm_pool']}, "
        f"orthographic={pools['orthographic']}, deferred_pool={pools['deferred_pool']}, "
        f"payload={pools['payload']} (pairs={pools['payload_pairs']}, "
        f"one_sided={pools['payload_one_sided']})"
    )
    print()
    print("--- candidate generation recall (exact lemma-set match, gold positives) ---")
    for level in ("llm_pool", "deferred_pool", "payload"):
        print(f"{level:<14}: {_fmt_recall(report['candidate_recall'][level])}")
    print()
    print("--- verification ---")
    if verification["status"] == "ok":
        precision = "N/A" if verification["precision"] is None else f"{verification['precision']:.3f}"
        recall = "N/A" if verification["recall"] is None else f"{verification['recall']:.3f}"
        f1 = "N/A" if verification["f1"] is None else f"{verification['f1']:.3f}"
        print(
            f"verification P/R/F1: {precision} / {recall} / {f1}  "
            f"(TP={verification['tp']}, FP={verification['fp']}, "
            f"predicted_positives={verification['predicted_positives']}, "
            f"gold_positives={gold['positives']})"
        )
        print(
            f"  items_total={verification['items_total']}, "
            f"skipped_kind_other={verification['skipped_kind_other']}, "
            f"malformed={verification['malformed_items']}, limit={verification['limit']}"
        )
        print(f"  matched_gold_pairs={verification['matched_gold_pairs']}")
        print(
            f"  saved (production)={verification['saved']} | "
            f"db_rows_after_save={verification['db_rows_after_save']}"
        )
    elif verification["status"] == "error":
        print(f"verification P/R/F1: N/A (LLM call failed: {verification['error']})")
    else:
        print(f"verification P/R/F1: N/A ({verification['reason']})")
    print()
    print("--- diagnostics (NOT part of P/R/F1) ---")
    print(
        f"prefix_only (5-char prefix only): {len(diagnostics['prefix_only'])} "
        f"{diagnostics['prefix_only']}"
    )
    print(
        f"half_match (one-sided exact)    : {len(diagnostics['half_match'])} "
        f"{diagnostics['half_match']}"
    )
    print(
        f"hard negatives, any lemma in payload: "
        f"{len(diagnostics['hard_negatives_any_lemma_in_payload'])}/{gold['hard_negatives']} "
        f"{diagnostics['hard_negatives_any_lemma_in_payload']}"
    )
    print(
        f"hard negatives as pair in payload   : "
        f"{len(diagnostics['hard_negatives_as_pair_in_payload'])}/{gold['hard_negatives']} "
        f"{diagnostics['hard_negatives_as_pair_in_payload']}"
    )
    print(
        f"hard negatives as pair in pool      : "
        f"{len(diagnostics['hard_negatives_as_pair_in_pool'])}/{gold['hard_negatives']} "
        f"{diagnostics['hard_negatives_as_pair_in_pool']}"
    )
    print(f"mangling (gold lemma absent from index): {len(diagnostics['mangling'])}")
    for note in diagnostics["mangling"]:
        print(f"  ! {note}")
    print()
    print(f"--- persistence probe (2 fixed items, separate DB: {persistence['db_path']}) ---")
    print(f"save #1                 : {persistence['first_save']}")
    print(f"save #2 (repeat)        : {persistence['second_save']}")
    print(f"rows                    : {persistence['rows']}")
    print(
        f"append_only ComparisonResult: {persistence['append_only_comparison_results']} "
        f"(expected {persistence['append_only_expected_rows']} rows = "
        f"2 x {persistence['items']} items)"
    )
    print(f"dictionaries unchanged : {persistence['dictionaries_unchanged_on_repeat']}")


def main() -> int:
    args = _parse_args()
    isolation = _prepare_isolation(args.with_llm)
    if not args.with_llm:
        _assert_llm_isolated()
    git_commit = _read_git_commit(PROJECT_ROOT)
    names = ["synthetic", "realistic"] if args.dataset == "all" else [args.dataset]

    reports: dict[str, dict] = {}
    exit_code = 0
    for name in names:
        dataset = _load_dataset(DATASET_FILES[name], name)
        report = run_dataset(name, dataset, args, git_commit, isolation)
        reports[name] = report
        print_report(report)
        if report["verification"]["status"] == "error":
            exit_code = 2

    os.environ["DATABASE_URL"] = isolation["bootstrap_db_url"]
    print()
    print(f"[e2e_eval] temp dir kept for inspection: {isolation['tmpdir']}")

    if args.json_out:
        out_path = Path(args.json_out)
        if not out_path.parent.exists():
            out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": git_commit,
            "llm_mode": isolation["llm_mode"],
            "llm_settings_file": isolation["llm_settings_file"],
            "verify_compare_candidates_called": any(
                bool(r["verification"].get("called")) for r in reports.values()
            ),
            "limit": args.limit,
            "datasets": reports,
        }
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        print(f"[e2e_eval] json written: {out_path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
