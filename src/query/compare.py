# Сравнительный анализ двух документов (Этап 3).

import re
from sqlalchemy.orm import Session

from src.analysis.compare import find_unique_lemmas
from src.analysis.regional_synonyms import ALLOWED_POS, rank_semantic_candidates
from src.db.crud import get_document_index_from_db
from src.db.models import (
    DictionaryEntry,
    Document,
    LexicalIndex,
    RegionalWord,
    Sentence,
    Token,
)

_EMBEDDER_CACHE = None
_EMBEDDER_LOADED = False

# Размер чанка лемм для батчевых IN-запросов (лимит bind-параметров SQLite).
_LEMMA_BATCH_SIZE = 500
# Заглушка POS для документов без разметки (Token.pos default в models.py).
_POS_FALLBACK = "_"
# Семантический пул: полнозначные части речи + fallback без разметки.
_SEMANTIC_POOL_POS = ALLOWED_POS | {_POS_FALLBACK}


def _get_optional_embedder():
    global _EMBEDDER_CACHE, _EMBEDDER_LOADED
    if _EMBEDDER_LOADED:
        return _EMBEDDER_CACHE
    _EMBEDDER_LOADED = True
    try:
        from sentence_transformers import SentenceTransformer
        _EMBEDDER_CACHE = SentenceTransformer("BAAI/bge-m3")
    except Exception:
        _EMBEDDER_CACHE = None
    return _EMBEDDER_CACHE


def _batch_contexts_for_lemmas(
    db: Session,
    doc_id: int,
    lemmas: list[str],
    max_contexts: int = 2,
) -> dict[str, dict]:
    """
    Батчевый сбор контекстов и POS для списка лемм без N+1.

    На каждый чанк лемм выполняется 2 SQL-запроса:
    1) вхождения лемм документа (Token + LexicalIndex + Sentence);
    2) тексты нужных предложений (Sentence).

    Возвращает {lemma: {"contexts": [sentence_text, ...], "pos": [POS, ...]}},
    где contexts — до max_contexts предложений в порядке появления леммы
    в документе, pos — части речи всех вхождений леммы в документе.
    """
    result: dict[str, dict] = {}
    unique_lemmas = [lemma for lemma in dict.fromkeys(lemmas or []) if lemma]
    if not unique_lemmas:
        return result

    for start in range(0, len(unique_lemmas), _LEMMA_BATCH_SIZE):
        chunk = unique_lemmas[start:start + _LEMMA_BATCH_SIZE]
        occurrences = (
            db.query(Token.lemma, Token.pos, Sentence.sentence_number)
            .join(LexicalIndex, LexicalIndex.token_id == Token.id)
            .join(Sentence, LexicalIndex.sentence_id == Sentence.id)
            .filter(
                Sentence.document_id == doc_id,
                Token.lemma.in_(chunk),
            )
            .order_by(Token.lemma, Sentence.sentence_number, LexicalIndex.position)
            .all()
        )

        occurrences_by_lemma: dict[str, list[tuple[int, str]]] = {}
        for lemma, pos, sent_num in occurrences:
            occurrences_by_lemma.setdefault(lemma, []).append((sent_num, pos))

        needed_numbers: set[int] = set()
        for occ_list in occurrences_by_lemma.values():
            needed_numbers.update(
                sent_num for sent_num, _ in occ_list[:max_contexts]
            )

        texts_by_number: dict[int, str] = {}
        if needed_numbers:
            texts_by_number = {
                sent_num: text
                for sent_num, text in (
                    db.query(Sentence.sentence_number, Sentence.text)
                    .filter(
                        Sentence.document_id == doc_id,
                        Sentence.sentence_number.in_(sorted(needed_numbers)),
                    )
                    .all()
                )
            }

        for lemma in chunk:
            occ_list = occurrences_by_lemma.get(lemma) or []
            result[lemma] = {
                "contexts": [
                    texts_by_number[sent_num]
                    for sent_num, _ in occ_list[:max_contexts]
                    if sent_num in texts_by_number
                ],
                "pos": [pos for _, pos in occ_list if pos],
            }

    return result


def _pick_semantic_pos(pos_tags: list[str]) -> str | None:
    """POS для записи семантического пула; None — лемма в пул не попадает."""
    counts: dict[str, int] = {}
    for tag in pos_tags:
        if tag in _SEMANTIC_POOL_POS:
            counts[tag] = counts.get(tag, 0) + 1
    if not counts:
        return None
    allowed = [tag for tag in counts if tag in ALLOWED_POS]
    if allowed:
        # при омонимии (NOUN/PROPN и т.п.) берём самый частый POS, затем по алфавиту
        return min(allowed, key=lambda tag: (-counts[tag], tag))
    return _POS_FALLBACK


def _build_lemma_records_from_db(
    db: Session,
    doc_id: int,
    unique_lemmas: list[str],
    index_map: dict,
    max_contexts: int = 2,
) -> dict[str, dict]:
    contexts_map = _batch_contexts_for_lemmas(
        db, doc_id, unique_lemmas, max_contexts=max_contexts,
    )
    records: dict[str, dict] = {}
    for lemma in unique_lemmas:
        entry = contexts_map.get(lemma) or {}
        pos = _pick_semantic_pos(entry.get("pos") or [])
        if pos is None:
            continue  # POS вне семантического пула (служебные части речи и т.п.)
        positions = index_map.get(lemma) or []
        freq = max(1, len(positions))
        sentences = [
            text.strip()
            for text in (entry.get("contexts") or [])[:max_contexts]
            if text and text.strip()
        ]
        records[lemma] = {
            "lemma": lemma,
            "pos": pos,
            "freq": freq,
            "context": " ".join(sentences) if sentences else lemma,
        }
    return records


def _build_semantic_candidates(
    db: Session,
    doc_a_id: int,
    doc_b_id: int,
    index_a: dict,
    index_b: dict,
    diff: dict,
) -> dict:
    empty = {
        "total_unique": len(diff["unique_A"]) + len(diff["unique_B"]),
        "llm_budget": 0,
        "orthographic": [],
        "llm_pool": [],
        "deferred_pool": [],
        "embedder_available": False,
    }
    embedder = _get_optional_embedder()
    if embedder is None:
        return empty

    records_a = _build_lemma_records_from_db(db, doc_a_id, diff["unique_A"], index_a)
    records_b = _build_lemma_records_from_db(db, doc_b_id, diff["unique_B"], index_b)
    ranked = rank_semantic_candidates(embedder, records_a, records_b, min_llm_items=30, llm_ratio=0.15)
    return {**ranked, "embedder_available": True}


def _load_approved_dictionary(db: Session) -> dict[str, dict]:
    lookup: dict[str, dict] = {}
    for row in db.query(RegionalWord).all():
        key = row.lemma.strip().lower()
        if key:
            lookup[key] = {
                "region": row.region,
                "meaning": row.standard_de or "",
            }
    for row in db.query(DictionaryEntry).filter(DictionaryEntry.status == "approved").all():
        key = row.term.strip().lower()
        if key and key not in lookup:
            lookup[key] = {
                "region": row.region,
                "meaning": row.definition or "",
            }
    return lookup


def _enrich_unique_lemmas(
    db: Session,
    doc_id: int,
    unique_lemmas: list[str],
    dict_lookup: dict[str, dict],
    max_contexts: int = 5,
) -> list[dict]:
    matched = [lemma for lemma in unique_lemmas if dict_lookup.get(lemma.lower())]
    contexts_map = _batch_contexts_for_lemmas(
        db, doc_id, matched, max_contexts=max_contexts,
    )
    items: list[dict] = []
    for lemma in matched:
        info = dict_lookup[lemma.lower()]
        entry = contexts_map.get(lemma) or {}
        items.append({
            "lemma": lemma,
            "region": info["region"],
            "meaning": info["meaning"],
            "contexts": list(entry.get("contexts") or []),
        })
    return items


def _sample_with_ctx(
    db: Session,
    lemmas: list[str],
    doc_id: int,
    index_map: dict,
    limit: int = 12,
) -> list[dict]:
    zwsp = "\u200b"
    ranked = sorted(
        lemmas,
        key=lambda lem: (-len(index_map.get(lem) or []), lem.lower()),
    )
    selected: list[tuple[str, str]] = []
    for lem in ranked:
        w = re.sub(
            r"^[^A-Za-zÄÖÜäöüß-]+|[^A-Za-zÄÖÜäöüß-]+$",
            "",
            (lem or "").replace(zwsp, ""),
        ).strip("-")
        if w.isupper():
            continue
        if re.match(r"^[A-Za-zÄÖÜäöüß]{4,}(?:-[A-Za-zÄÖÜäöüß]{2,})?$", w):
            selected.append((lem, w))
            if len(selected) >= limit:
                break

    contexts_map = _batch_contexts_for_lemmas(
        db, doc_id, [lem for lem, _ in selected], max_contexts=2,
    )
    out: list[dict] = []
    for lem, w in selected:
        entry = contexts_map.get(lem) or {}
        sentences = [text for text in (entry.get("contexts") or [])[:2] if text]
        out.append({
            "lemma": w,
            "freq": len(index_map.get(lem) or []),
            "contexts": sentences,
        })
    return out


def compare_documents(db: Session, doc_a_id: int, doc_b_id: int) -> dict:
    doc_a = db.get(Document, doc_a_id)
    if doc_a is None:
        raise ValueError(f"Документ A (id={doc_a_id}) не найден")
    doc_b = db.get(Document, doc_b_id)
    if doc_b is None:
        raise ValueError(f"Документ B (id={doc_b_id}) не найден")

    index_a = get_document_index_from_db(db, doc_a_id)
    index_b = get_document_index_from_db(db, doc_b_id)
    diff = find_unique_lemmas(index_a, index_b)

    dict_lookup = _load_approved_dictionary(db)

    return {
        "doc_a": {
            "id": doc_a.id,
            "filename": doc_a.filename,
            "country": doc_a.country,
            "external_code": doc_a.external_code,
        },
        "doc_b": {
            "id": doc_b.id,
            "filename": doc_b.filename,
            "country": doc_b.country,
            "external_code": doc_b.external_code,
        },
        "unique_a_total": len(diff["unique_A"]),
        "unique_b_total": len(diff["unique_B"]),
        "unique_a_regional": _enrich_unique_lemmas(db, doc_a_id, diff["unique_A"], dict_lookup),
        "unique_b_regional": _enrich_unique_lemmas(db, doc_b_id, diff["unique_B"], dict_lookup),
        "semantic_candidates": _build_semantic_candidates(db, doc_a_id, doc_b_id, index_a, index_b, diff),
        "unique_a_sample": _sample_with_ctx(db, diff["unique_A"], doc_a_id, index_a),
        "unique_b_sample": _sample_with_ctx(db, diff["unique_B"], doc_b_id, index_b),
    }