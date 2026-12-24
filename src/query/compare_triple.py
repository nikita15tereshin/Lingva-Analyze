"""Тройное сравнение DE/CH/AT: матрица соответствий на понятие (T9).

Парный движок compare_documents остаётся без изменений (обратная совместимость).
Здесь строится матрица {понятие: DE / CH / AT + тип связи}:

- exact_match-строки: одинаковые леммы, встречающиеся в >=2 вариантах
  (тип связи "exact_match"; отсутствующие варианты помечаются present_*=False);
- concept-строки из справочника lexical_pairs (de/at/ch слова) с проверкой
  присутствия в каждом корпусе; тип связи — "functional_equivalent" для
  правовых/институциональных реалий, иначе "lexical_equivalent".

В «Сводке» фиксируются коды вариантов (DE/CH/AT), объём чистого корпуса по
каждому (леммы/токены/предложения/страницы) и пороги отбора.
"""

from sqlalchemy import func
from sqlalchemy.orm import Session

from src.analysis.layers import LAYER_LEGAL, classify_regional_layer
from src.db.crud import get_document_index_from_db
from src.db.models import Document, LexicalIndex, LexicalPair, Sentence
from src.query.compare import (
    _ASYMMETRY_MIN_FREQ,
    _ASYMMETRY_RATIO,
    _DISTINCTIVE_LIMIT_PER_SIDE,
    _EXACT_MATCH_LIMIT,
    _FUNCTION_WORD_LIMIT,
    _is_noise_lemma,
    _load_doc_pos_map,
    _pick_semantic_pos,
)

VARIANTS = ("DE", "CH", "AT")

TRIPLE_MATRIX_COLUMNS = [
    "relation_type", "concept", "de_word", "ch_word", "at_word",
    "present_de", "present_ch", "present_at",
    "freq_de", "freq_ch", "freq_at",
    "layer", "source", "absent_variants",
]

# Лимит списка лемм на каждую корзину общей/уникальной лексики (T10).
TRIPLE_VOCAB_LIMIT = 500


def _freq(index: dict, lemma: str | None) -> int:
    return len(index.get(lemma) or []) if lemma else 0


def _variant_info(db: Session, doc: Document, index: dict) -> dict:
    """Метаданные варианта и объём чистого корпуса (T9)."""
    sentence_count = (
        db.query(func.count(Sentence.id))
        .filter(Sentence.document_id == doc.id)
        .scalar() or 0
    )
    token_count = (
        db.query(func.count(LexicalIndex.id))
        .join(Sentence, LexicalIndex.sentence_id == Sentence.id)
        .filter(Sentence.document_id == doc.id)
        .scalar() or 0
    )
    pages = (
        db.query(func.count(func.distinct(Sentence.page)))
        .filter(Sentence.document_id == doc.id, Sentence.page.isnot(None))
        .scalar() or 0
    )
    return {
        "id": doc.id,
        "filename": doc.filename,
        "display_name": doc.title or doc.filename,
        "country": doc.country,
        "external_code": doc.external_code,
        "lemmas": len(index),
        "tokens": token_count,
        "sentences": sentence_count,
        "pages": pages,
    }


def _build_exact_matrix_rows(indexes, key_maps, keys, pos_maps,
                             limit: int = _EXACT_MATCH_LIMIT) -> list[dict]:
    """Строки exact_match: одинаковые леммы в >=2 вариантах (семантические POS)."""
    all_keys = set().union(*keys.values()) if keys else set()

    def _semantic_ok(low: str) -> bool:
        for variant in VARIANTS:
            if low in keys[variant]:
                lemma = key_maps[variant][low]
                if _pick_semantic_pos(pos_maps[variant].get(lemma) or [], lemma):
                    return True
        return False

    candidates: list[tuple[int, str, str]] = []
    for low in all_keys:
        if sum(1 for v in VARIANTS if low in keys[v]) < 2:
            continue
        word = next(key_maps[v][low] for v in VARIANTS if low in keys[v])
        if _is_noise_lemma(word) or not _semantic_ok(low):
            continue
        total_freq = sum(_freq(indexes[v], key_maps[v].get(low)) for v in VARIANTS)
        candidates.append((-total_freq, low, word))
    candidates.sort()
    if limit and limit > 0:
        candidates = candidates[:limit]

    rows: list[dict] = []
    for _neg, low, word in candidates:
        present = {v: low in keys[v] for v in VARIANTS}
        rows.append({
            "concept": word,
            "relation_type": "exact_match",
            "layer": classify_regional_layer(word),
            "de_word": word if present["DE"] else "",
            "ch_word": word if present["CH"] else "",
            "at_word": word if present["AT"] else "",
            "present_de": present["DE"],
            "present_ch": present["CH"],
            "present_at": present["AT"],
            "freq_de": _freq(indexes["DE"], key_maps["DE"].get(low)),
            "freq_ch": _freq(indexes["CH"], key_maps["CH"].get(low)),
            "freq_at": _freq(indexes["AT"], key_maps["AT"].get(low)),
            "source": "exact",
            "absent_variants": ", ".join(v for v in VARIANTS if not present[v]),
        })
    return rows


def _build_lexical_pair_rows(db: Session, indexes, key_maps, keys) -> list[dict]:
    """Строки понятий из справочника lexical_pairs (DE/AT/CH слова)."""
    rows: list[dict] = []
    for pair in db.query(LexicalPair).order_by(LexicalPair.concept).all():
        words = {
            "DE": (pair.de_word or "").strip(),
            "CH": (pair.ch_word or "").strip(),
            "AT": (pair.at_word or "").strip(),
        }
        present = {
            v: bool(words[v]) and words[v].lower() in keys[v] for v in VARIANTS
        }
        if not any(present.values()):
            continue  # понятие не встречается ни в одном корпусе
        layer = classify_regional_layer(words["AT"] or words["CH"] or words["DE"])
        relation_type = (
            "functional_equivalent" if layer == LAYER_LEGAL else "lexical_equivalent"
        )
        rows.append({
            "concept": pair.concept,
            "relation_type": relation_type,
            "layer": layer,
            "de_word": words["DE"],
            "ch_word": words["CH"],
            "at_word": words["AT"],
            "present_de": present["DE"],
            "present_ch": present["CH"],
            "present_at": present["AT"],
            "freq_de": _freq(indexes["DE"], key_maps["DE"].get(words["DE"].lower())),
            "freq_ch": _freq(indexes["CH"], key_maps["CH"].get(words["CH"].lower())),
            "freq_at": _freq(indexes["AT"], key_maps["AT"].get(words["AT"].lower())),
            "source": "lexical_pair",
            "absent_variants": ", ".join(v for v in VARIANTS if not present[v]),
        })
    return rows


def _cross_variant_vocab(indexes, key_maps, keys, pos_maps,
                         limit: int = TRIPLE_VOCAB_LIMIT):
    """Общая/уникальная лексика по трём корпусам (T10).

    shared_all_3 = DE∩CH∩AT; shared_DE_CH = (DE∩CH)−AT; shared_DE_AT = (DE∩AT)−CH;
    shared_CH_AT = (CH∩AT)−DE; unique_DE/CH/AT — только в одном корпусе.
    Учитываются семантические POS и отсев шума. Возвращает (vocabulary, counts):
    vocabulary[name] — до limit лемм (ранжирование по сумме частот), counts[name] —
    полное число лемм в корзине.
    """
    de, ch, at = keys["DE"], keys["CH"], keys["AT"]
    groups = {
        "shared_all_3": de & ch & at,
        "shared_DE_CH": (de & ch) - at,
        "shared_DE_AT": (de & at) - ch,
        "shared_CH_AT": (ch & at) - de,
        "unique_DE": de - (ch | at),
        "unique_CH": ch - (de | at),
        "unique_AT": at - (de | ch),
    }

    def _word_for(low: str) -> str:
        return next(key_maps[v][low] for v in VARIANTS if low in keys[v])

    def _semantic_ok(low: str) -> bool:
        for variant in VARIANTS:
            if low in keys[variant]:
                lemma = key_maps[variant][low]
                if _pick_semantic_pos(pos_maps[variant].get(lemma) or [], lemma):
                    return True
        return False

    vocabulary: dict[str, list[str]] = {}
    counts: dict[str, int] = {}
    for name, lows in groups.items():
        eligible: list[tuple[int, str, str]] = []
        for low in lows:
            word = _word_for(low)
            if _is_noise_lemma(word) or not _semantic_ok(low):
                continue
            total_freq = sum(_freq(indexes[v], key_maps[v].get(low)) for v in VARIANTS)
            eligible.append((-total_freq, low, word))
        counts[name] = len(eligible)
        eligible.sort()
        if limit and limit > 0:
            eligible = eligible[:limit]
        vocabulary[name] = [word for _neg, _low, word in eligible]
    return vocabulary, counts


def compare_documents_triple(
    db: Session,
    de_doc_id: int | None = None,
    ch_doc_id: int | None = None,
    at_doc_id: int | None = None,
) -> dict:
    """Тройное сравнение DE/CH/AT: матрица соответствий + метаданные (T9).

    Любой из doc_id можно не указывать (None) — вариант тогда пустой. Если
    указанный doc_id не найден в БД — ValueError.
    """
    doc_ids = {"DE": de_doc_id, "CH": ch_doc_id, "AT": at_doc_id}
    docs: dict[str, Document | None] = {}
    indexes: dict[str, dict] = {}
    for variant in VARIANTS:
        doc_id = doc_ids.get(variant)
        if doc_id:
            doc = db.get(Document, doc_id)
            if doc is None:
                raise ValueError(f"Документ {variant} (id={doc_id}) не найден")
        else:
            doc = None
        docs[variant] = doc
        indexes[variant] = get_document_index_from_db(db, doc_id) if doc else {}

    variants_info = {
        v: (_variant_info(db, docs[v], indexes[v]) if docs[v] else None)
        for v in VARIANTS
    }
    thresholds = {
        "asymmetry_ratio": _ASYMMETRY_RATIO,
        "asymmetry_min_freq": _ASYMMETRY_MIN_FREQ,
        "distinctive_limit_per_side": _DISTINCTIVE_LIMIT_PER_SIDE,
        "exact_match_limit": _EXACT_MATCH_LIMIT,
        "function_word_limit": _FUNCTION_WORD_LIMIT,
    }

    key_maps = {v: {lm.lower(): lm for lm in indexes[v] if lm} for v in VARIANTS}
    keys = {v: set(key_maps[v].keys()) for v in VARIANTS}
    pos_maps = {
        v: (_load_doc_pos_map(db, docs[v].id) if docs[v] else {})
        for v in VARIANTS
    }

    matrix = _build_exact_matrix_rows(indexes, key_maps, keys, pos_maps)
    matrix.extend(_build_lexical_pair_rows(db, indexes, key_maps, keys))
    vocabulary, vocabulary_counts = _cross_variant_vocab(
        indexes, key_maps, keys, pos_maps,
    )

    by_type: dict[str, int] = {}
    for row in matrix:
        rel = row["relation_type"]
        by_type[rel] = by_type.get(rel, 0) + 1

    return {
        "variants": variants_info,
        "thresholds": thresholds,
        "matrix": matrix,
        "matrix_total": len(matrix),
        "matrix_by_relation_type": by_type,
        "vocabulary": vocabulary,
        "vocabulary_counts": vocabulary_counts,
    }
