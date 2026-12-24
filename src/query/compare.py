# Сравнительный анализ двух документов (Этап 3).

import os
import re
from typing import Callable
from sqlalchemy.orm import Session

from src.analysis.compare import find_unique_lemmas
from src.analysis.regional_synonyms import ALLOWED_POS, rank_semantic_candidates
from src.db.crud import get_document_index_from_db
from src.db.models import Document, LexicalIndex, Sentence, Token
from src.dictionaries.glossary import load_approved_dictionary

_EMBEDDER_CACHE = None
_EMBEDDER_LOADED = False

# Размер чанка лемм для батчевых IN-запросов (лимит bind-параметров SQLite).
_LEMMA_BATCH_SIZE = 500
# Сколько уникальных исходных словоформ леммы собирать (в порядке появления).
_WORD_FORMS_LIMIT = 5
# Лимит топа общей лексики в shared_vocabulary.
_SHARED_VOCABULARY_LIMIT = 100
# Заглушка POS для документов без разметки (Token.pos default в models.py).
_POS_FALLBACK = "_"
# Семантический пул: полнозначные части речи + fallback без разметки.
_SEMANTIC_POOL_POS = ALLOWED_POS | {_POS_FALLBACK}
# Разделители вариантов словарного значения (meaning/definition).
_DICT_MEANING_SPLIT_RE = re.compile(r"[,;/]")
# Чистка краевой пунктуации у варианта значения.
_DICT_MEANING_EDGE_RE = re.compile(r"^[^0-9A-Za-zÄÖÜäöüß-]+|[^0-9A-Za-zÄÖÜäöüß-]+$")
_ZWSP = "\u200b"

# Быстрый режим сравнения: "0"/"false"/"no"/"off" в COMPARE_USE_EMBEDDER
# отключает векторный скоринг (bge-m3 не загружается, CPU не греется).
_EMBEDDER_ENV = "COMPARE_USE_EMBEDDER"
_FALSY_ENV = {"0", "false", "no", "off"}
# Мягкий потолок кандидатов на сторону для векторного скоринга (по убыванию freq).
_MAX_UNIQUE_PER_SIDE = 400
# Обрезка контекста промпта (символов) перед эмбеддингом: длинные контексты
# кодируются в разы дольше, а на ранжирование почти не влияют.
_CONTEXT_MAX_CHARS = 250

ProgressCallback = Callable[[str, int, int], None]


def _notify(progress: ProgressCallback | None, stage: str, done: int, total: int) -> None:
    """Сообщить о прогрессе этапа (stage, done, total); без колбэка — no-op."""
    if progress is None:
        return
    try:
        progress(stage, done, total)
    except Exception:
        pass  # индикация прогресса не должна ронять сравнение


def _embedder_enabled() -> bool:
    """Включён ли векторный скоринг (env COMPARE_USE_EMBEDDER, по умолчанию да)."""
    raw = (os.getenv(_EMBEDDER_ENV) or "1").strip().lower()
    return raw not in _FALSY_ENV


def _get_optional_embedder():
    global _EMBEDDER_CACHE, _EMBEDDER_LOADED
    if not _embedder_enabled():
        # Быстрый режим: модель не грузим (и не используем уже загруженную).
        return None
    if _EMBEDDER_LOADED:
        return _EMBEDDER_CACHE
    _EMBEDDER_LOADED = True
    try:
        from sentence_transformers import SentenceTransformer
        _EMBEDDER_CACHE = SentenceTransformer("BAAI/bge-m3")
    except Exception:
        _EMBEDDER_CACHE = None
    return _EMBEDDER_CACHE


def _truncate_context(text: str, limit: int | None) -> str:
    """Обрезка контекста промпта по границе слова (с многоточием)."""
    if not limit or len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:-") + " …"


def _top_lemmas_by_freq(lemmas: list[str], index_map: dict, limit: int) -> list[str]:
    """Первые limit лемм по убыванию частоты (детерминированно: freq, затем алфавит)."""
    unique = [lemma for lemma in dict.fromkeys(lemmas or []) if lemma]
    if limit <= 0 or len(unique) <= limit:
        return unique
    ranked = sorted(
        unique,
        key=lambda lem: (-len(index_map.get(lem) or []), lem.lower()),
    )
    return ranked[:limit]


def _batch_contexts_for_lemmas(
    db: Session,
    doc_id: int,
    lemmas: list[str],
    max_contexts: int = 2,
    include_contexts: bool = True,
) -> dict[str, dict]:
    """
    Батчевый сбор контекстов, POS и исходных словоформ для списка лемм без N+1.

    На каждый чанк лемм выполняется 2 SQL-запроса:
    1) вхождения лемм документа (Token + LexicalIndex + Sentence);
    2) тексты нужных предложений (Sentence) — только при include_contexts.

    Возвращает {lemma: {"contexts": [...], "pos": [...], "word_forms": [...]}},
    где contexts — до max_contexts предложений в порядке появления леммы
    в документе, pos — части речи всех вхождений леммы в документе,
    word_forms — до _WORD_FORMS_LIMIT уникальных исходных словоформ
    (LexicalIndex.word_form) в порядке появления в документе.
    """
    result: dict[str, dict] = {}
    unique_lemmas = [lemma for lemma in dict.fromkeys(lemmas or []) if lemma]
    if not unique_lemmas:
        return result

    for start in range(0, len(unique_lemmas), _LEMMA_BATCH_SIZE):
        chunk = unique_lemmas[start:start + _LEMMA_BATCH_SIZE]
        occurrences = (
            db.query(
                Token.lemma,
                Token.pos,
                Sentence.sentence_number,
                LexicalIndex.word_form,
            )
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
        word_forms_by_lemma: dict[str, list[str]] = {}
        for lemma, pos, sent_num, word_form in occurrences:
            occurrences_by_lemma.setdefault(lemma, []).append((sent_num, pos))
            forms = word_forms_by_lemma.setdefault(lemma, [])
            if (
                word_form
                and word_form not in forms
                and len(forms) < _WORD_FORMS_LIMIT
            ):
                forms.append(word_form)

        needed_numbers: set[int] = set()
        if include_contexts:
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
            contexts: list[str] = []
            if include_contexts:
                contexts = [
                    texts_by_number[sent_num]
                    for sent_num, _ in occ_list[:max_contexts]
                    if sent_num in texts_by_number
                ]
            result[lemma] = {
                "contexts": contexts,
                "pos": [pos for _, pos in occ_list if pos],
                "word_forms": list(word_forms_by_lemma.get(lemma) or []),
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
    context_max_chars: int | None = None,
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
        context = " ".join(sentences) if sentences else lemma
        records[lemma] = {
            "lemma": lemma,
            "pos": pos,
            "freq": freq,
            "context": _truncate_context(context, context_max_chars),
        }
    return records


def _split_dictionary_meaning(meaning: str | None) -> list[str]:
    """Словарное значение -> очищенные варианты (lowercase) для сверки с леммами."""
    variants: list[str] = []
    for part in _DICT_MEANING_SPLIT_RE.split(meaning or ""):
        cleaned = _DICT_MEANING_EDGE_RE.sub("", part.replace(_ZWSP, "")).strip(" -")
        if cleaned:
            variants.append(cleaned.lower())
    return variants


def _dictionary_pair_key(word_a: str | None, word_b: str | None) -> frozenset[str]:
    """Неупорядоченный lowercase-ключ пары слов."""
    return frozenset(
        word.strip().lower() for word in (word_a, word_b) if word and word.strip()
    )


def _deterministic_dictionary_pairs(
    uniq_a: list[str],
    uniq_b: list[str],
    dict_lookup: dict[str, dict],
    records_a: dict[str, dict] | None = None,
    records_b: dict[str, dict] | None = None,
) -> list[dict]:
    """Детерминированные пары «словарное слово ↔ его значение» из unique diff.

    Уникальная лемма одного документа ищется в dict_lookup (approved словарь),
    её meaning разбивается по , ; / и очищается. Если вариант совпадает по
    lowercase с уникальной леммой другого документа, пара попадает в llm_pool
    без векторного скоринга (source="dictionary", cos=1.0).
    """
    word_a_by_lower = {lemma.lower(): lemma for lemma in uniq_a or [] if lemma}
    word_b_by_lower = {lemma.lower(): lemma for lemma in uniq_b or [] if lemma}
    pairs: dict[frozenset[str], dict] = {}

    def _add(word_a: str, word_b: str) -> None:
        if not word_a or not word_b or word_a.lower() == word_b.lower():
            return
        key = _dictionary_pair_key(word_a, word_b)
        if len(key) != 2 or key in pairs:
            return
        pairs[key] = {
            "kind": "vector_pair",
            "word_a": word_a,
            "word_b": word_b,
            "cos": 1.0,
            "margin": 1.0,
            "mutual": True,
            "confidence": "HIGH",
            "source": "dictionary",
            "context_a": (records_a or {}).get(word_a, {}).get("context", ""),
            "context_b": (records_b or {}).get(word_b, {}).get("context", ""),
        }

    for lemma_a in uniq_a or []:
        info = dict_lookup.get((lemma_a or "").lower())
        if not info:
            continue
        for variant in _split_dictionary_meaning(info.get("meaning")):
            word_b = word_b_by_lower.get(variant)
            if word_b:
                _add(lemma_a, word_b)

    for lemma_b in uniq_b or []:
        info = dict_lookup.get((lemma_b or "").lower())
        if not info:
            continue
        for variant in _split_dictionary_meaning(info.get("meaning")):
            word_a = word_a_by_lower.get(variant)
            if word_a:
                _add(word_a, lemma_b)

    return [pairs[key] for key in sorted(pairs, key=lambda key: tuple(sorted(key)))]


def _drop_dictionary_pair_duplicates(
    items: list[dict],
    covered_pairs: set[frozenset[str]],
) -> list[dict]:
    """Убирает из векторного пула пары, уже покрытые детерминированным словарём."""
    if not covered_pairs:
        return list(items or [])
    kept: list[dict] = []
    for item in items or []:
        kind = (item.get("kind") or "").strip()
        if kind == "rare_probe":
            key = _dictionary_pair_key(item.get("word"), item.get("nearest_in_a"))
        elif kind == "vector_pair":
            key = _dictionary_pair_key(item.get("word_a"), item.get("word_b"))
        else:
            key = frozenset()
        if len(key) == 2 and key in covered_pairs:
            continue
        kept.append(item)
    return kept


def _build_semantic_candidates(
    db: Session,
    doc_a_id: int,
    doc_b_id: int,
    index_a: dict,
    index_b: dict,
    diff: dict,
    dict_lookup: dict[str, dict] | None = None,
    progress: ProgressCallback | None = None,
    max_unique_per_side: int = _MAX_UNIQUE_PER_SIDE,
    context_max_chars: int | None = _CONTEXT_MAX_CHARS,
) -> dict:
    """Семантические кандидаты: словарные пары + векторный скоринг bge-m3.

    Векторный скоринг ограничен мягким потолком max_unique_per_side лемм на
    сторону (по убыванию частоты) и обрезкой контекста промпта до
    context_max_chars символов — иначе на CPU он занимает десятки минут.
    Словарный поиск (unique_a_regional / unique_b_regional) не затрагивается:
    он идёт по полным спискам уникальных лемм.
    """
    total_unique = len(diff["unique_A"]) + len(diff["unique_B"])
    empty = {
        "total_unique": total_unique,
        "llm_budget": 0,
        "orthographic": [],
        "llm_pool": [],
        "deferred_pool": [],
        "embedder_available": False,
    }
    lookup = dict_lookup or {}
    embedder = _get_optional_embedder()
    if embedder is None:
        deterministic = _deterministic_dictionary_pairs(
            diff["unique_A"], diff["unique_B"], lookup,
        )
        return {**empty, "llm_pool": deterministic}

    _notify(progress, "semantic_prepare", 0, 1)
    lemmas_a = _top_lemmas_by_freq(diff["unique_A"], index_a, max_unique_per_side)
    lemmas_b = _top_lemmas_by_freq(diff["unique_B"], index_b, max_unique_per_side)
    records_a = _build_lemma_records_from_db(
        db, doc_a_id, lemmas_a, index_a, context_max_chars=context_max_chars,
    )
    records_b = _build_lemma_records_from_db(
        db, doc_b_id, lemmas_b, index_b, context_max_chars=context_max_chars,
    )
    deterministic = _deterministic_dictionary_pairs(
        diff["unique_A"], diff["unique_B"], lookup, records_a, records_b,
    )
    _notify(progress, "semantic_prepare", 1, 1)
    ranked = rank_semantic_candidates(
        embedder, records_a, records_b,
        min_llm_items=30, llm_ratio=0.15, progress=progress,
    )
    if deterministic:
        covered_pairs = {
            _dictionary_pair_key(item.get("word_a"), item.get("word_b"))
            for item in deterministic
        }
        ranked = {
            **ranked,
            "llm_pool": deterministic
            + _drop_dictionary_pair_duplicates(ranked.get("llm_pool") or [], covered_pairs),
            "deferred_pool": _drop_dictionary_pair_duplicates(
                ranked.get("deferred_pool") or [], covered_pairs,
            ),
        }
    return {
        **ranked,
        # total_unique остаётся из ranked (число лемм, реально ушедших в скоринг):
        # так метрика сравнима с зафиксированным e2e-baseline.
        "candidates_unique": len(records_a) + len(records_b),
        "candidate_cap_per_side": max_unique_per_side,
        "embedder_available": True,
    }


def _load_approved_dictionary(db: Session) -> dict[str, dict]:
    """Подтверждённый словарь (RegionalWord + approved DictionaryEntry + LexicalPair)."""
    return load_approved_dictionary(db)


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
            "word_forms": list(entry.get("word_forms") or []),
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
            "word_forms": list(entry.get("word_forms") or []),
            "freq": len(index_map.get(lem) or []),
            "contexts": sentences,
        })
    return out


def _collect_shared_vocabulary(
    db: Session,
    doc_a_id: int,
    doc_b_id: int,
    index_a: dict,
    index_b: dict,
    limit: int = _SHARED_VOCABULARY_LIMIT,
) -> list[dict]:
    """Топ общих полнозначных лемм двух документов по сумме частот.

    Кандидаты — set(index_a) & set(index_b), фильтр по _SEMANTIC_POOL_POS,
    сортировка по убыванию freq_a + freq_b (при равенстве — по алфавиту),
    лимит limit. Словоформы и POS берутся батчево без контекстов.
    """
    shared_lemmas = sorted(
        (lemma for lemma in (set(index_a) & set(index_b)) if lemma),
        key=lambda lem: (
            -(len(index_a.get(lem) or []) + len(index_b.get(lem) or [])),
            lem.lower(),
        ),
    )
    if not shared_lemmas:
        return []

    info_a = _batch_contexts_for_lemmas(
        db, doc_a_id, shared_lemmas, include_contexts=False,
    )
    info_b = _batch_contexts_for_lemmas(
        db, doc_b_id, shared_lemmas, include_contexts=False,
    )

    rows: list[dict] = []
    for lemma in shared_lemmas:
        entry_a = info_a.get(lemma) or {}
        entry_b = info_b.get(lemma) or {}
        pos = (
            _pick_semantic_pos(entry_a.get("pos") or [])
            or _pick_semantic_pos(entry_b.get("pos") or [])
        )
        if pos is None:
            continue  # POS вне семантического пула (служебные части речи и т.п.)
        rows.append({
            "lemma": lemma,
            "pos": pos,
            "freq_a": len(index_a.get(lemma) or []),
            "freq_b": len(index_b.get(lemma) or []),
            "word_forms_a": list(entry_a.get("word_forms") or []),
            "word_forms_b": list(entry_b.get("word_forms") or []),
        })
        if len(rows) >= limit:
            break
    return rows


def compare_documents(
    db: Session,
    doc_a_id: int,
    doc_b_id: int,
    progress: ProgressCallback | None = None,
) -> dict:
    """Сравнение двух документов.

    progress(stage, done, total) — необязательный колбэк для UI: сообщает
    о текущем этапе (index, dictionary, shared_vocabulary, regional, semantic,
    embed_contexts_a, embed_contexts_b, samples) и его выполнении.
    """
    doc_a = db.get(Document, doc_a_id)
    if doc_a is None:
        raise ValueError(f"Документ A (id={doc_a_id}) не найден")
    doc_b = db.get(Document, doc_b_id)
    if doc_b is None:
        raise ValueError(f"Документ B (id={doc_b_id}) не найден")

    _notify(progress, "index", 0, 1)
    index_a = get_document_index_from_db(db, doc_a_id)
    index_b = get_document_index_from_db(db, doc_b_id)
    diff = find_unique_lemmas(index_a, index_b)
    shared_lemmas = set(index_a) & set(index_b)
    _notify(progress, "index", 1, 1)

    _notify(progress, "dictionary", 0, 1)
    dict_lookup = _load_approved_dictionary(db)
    _notify(progress, "dictionary", 1, 1)

    _notify(progress, "shared_vocabulary", 0, 1)
    shared_vocabulary = _collect_shared_vocabulary(
        db, doc_a_id, doc_b_id, index_a, index_b,
    )
    _notify(progress, "shared_vocabulary", 1, 1)

    _notify(progress, "regional", 0, 2)
    unique_a_regional = _enrich_unique_lemmas(db, doc_a_id, diff["unique_A"], dict_lookup)
    _notify(progress, "regional", 1, 2)
    unique_b_regional = _enrich_unique_lemmas(db, doc_b_id, diff["unique_B"], dict_lookup)
    _notify(progress, "regional", 2, 2)

    _notify(progress, "semantic", 0, 1)
    semantic_candidates = _build_semantic_candidates(
        db, doc_a_id, doc_b_id, index_a, index_b, diff, dict_lookup,
        progress=progress,
    )
    _notify(progress, "semantic", 1, 1)

    _notify(progress, "samples", 0, 2)
    unique_a_sample = _sample_with_ctx(db, diff["unique_A"], doc_a_id, index_a)
    _notify(progress, "samples", 1, 2)
    unique_b_sample = _sample_with_ctx(db, diff["unique_B"], doc_b_id, index_b)
    _notify(progress, "samples", 2, 2)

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
        "shared_total": len(shared_lemmas),
        "shared_vocabulary": shared_vocabulary,
        "unique_a_regional": unique_a_regional,
        "unique_b_regional": unique_b_regional,
        "semantic_candidates": semantic_candidates,
        "unique_a_sample": unique_a_sample,
        "unique_b_sample": unique_b_sample,
    }