# Сравнительный анализ двух документов (Этап 3).

import math
import re
from typing import Callable
from sqlalchemy.orm import Session

from src.analysis.compare import find_unique_lemmas
from src.analysis.regional_synonyms import ALLOWED_POS, normalize_ss
from src.analysis.layers import is_abbreviation, is_function_word_candidate
from src.db.crud import get_document_index_from_db
from src.db.models import Document, LexicalIndex, Sentence, Token
from src.dictionaries.glossary import load_approved_dictionary

# Размер чанка лемм для батчевых IN-запросов (лимит bind-параметров SQLite).
_LEMMA_BATCH_SIZE = 500
# Сколько уникальных исходных словоформ леммы собирать (в порядке появления).
_WORD_FORMS_LIMIT = 5
# Лимит топа общей лексики в shared_vocabulary.
_SHARED_VOCABULARY_LIMIT = 100
# Лимит топа общих терминов (EXACT_MATCH) в отчёте.
_EXACT_MATCH_LIMIT = 500
# Лимит слоя служебных слов/аббревиатур (T4).
_FUNCTION_WORD_LIMIT = 300
# Заглушка POS для документов без разметки (Token.pos default в models.py).
_POS_FALLBACK = "_"
# Семантический пул: полнозначные части речи + fallback без разметки.
_SEMANTIC_POOL_POS = ALLOWED_POS | {_POS_FALLBACK}
# Разделители вариантов словарного значения (meaning/definition).
_DICT_MEANING_SPLIT_RE = re.compile(r"[,;/]")
# Чистка краевой пунктуации у варианта значения.
_DICT_MEANING_EDGE_RE = re.compile(r"^[^0-9A-Za-zÄÖÜäöüß-]+|[^0-9A-Za-zÄÖÜäöüß-]+$")
_ZWSP = "\u200b"

# Обрезка контекста промпта (символов): длинные контексты замедляют обработку,
# а на ранжирование почти не влияют.
_CONTEXT_MAX_CHARS = 250
# Адаптивный бюджет дистинктивных терминов на сторону (limit=0/None = авто).
# Растёт с объёмом корпуса, но зажат между полом и потолком, чтобы на больших
# документах не раздувать окно LLM по стоимости/шуму. Калибровка: ~270-300 на
# 4-5k уникальных лемм (80 стр., IMK<->1116) и ~320-400 на 180-страничниках.
_DISTINCTIVE_LIMIT_FLOOR = 120
_DISTINCTIVE_LIMIT_TARGET = 290
_DISTINCTIVE_LIMIT_CEILING = 600
# Ориентир корпуса (уникальных лемм на сторону) и показатель степени формулы.
_DISTINCTIVE_SCALE_LEMMAS = 5000
_DISTINCTIVE_SCALE_EXP = 0.3
# Кандидаты сверх окна (overflow): редкие уникальные термины не теряются,
# а попадают в отдельную выдачу (см. distinctive_overflow_a/b).
_DISTINCTIVE_OVERFLOW_LIMIT = 5000
# Частотная асимметрия: относительная частота в документе >= 5x выше, чем в
# другом, при абсолютной частоте >= 2 (плюс строго уникальные freq_other == 0).
_ASYMMETRY_RATIO = 5.0
_ASYMMETRY_MIN_FREQ = 2
# Минимальная абсолютная частота для слоя «частотное расхождение» (перекос
# общих слов между документами): отсекает единичный шум.
_DIVERGENCE_MIN_FREQ = 5
# Якорные термины для Discovery (мост recall «уникальный термин <-> частый/перекошенный
# общий термин»): топ частотных NOUN-якорей на сторону; ADJ — только при сильном перекосе.
_ANCHOR_TOP_NOUNS = 40
_ANCHOR_ADJ_MIN_FREQ = 15
_ANCHOR_ADJ_MIN_RATIO = 10.0
# Универсальный бонус к скору за немецкое сложное существительное (Kompositum).
_COMPOUND_BONUS = 1.5


def adaptive_distinctive_cap(unique_a: int, unique_b: int) -> int:
    """Адаптивный потолок дистинктивных терминов на сторону от объёма корпуса.

    limit=0/None в API означает «авто»: потолок растёт с числом уникальных
    лемм (квадратично-мягко) и зажат между _DISTINCTIVE_LIMIT_FLOOR и
    _DISTINCTIVE_LIMIT_CEILING. Явный limit>0 остаётся ручным override.
    """
    n = max(int(unique_a or 0), int(unique_b or 0))
    scale = max(1, _DISTINCTIVE_SCALE_LEMMAS)
    cap = int(round(_DISTINCTIVE_LIMIT_TARGET * (n / scale) ** _DISTINCTIVE_SCALE_EXP))
    return max(_DISTINCTIVE_LIMIT_FLOOR, min(_DISTINCTIVE_LIMIT_CEILING, cap))

ProgressCallback = Callable[[str, int, int], None]


def _notify(progress: ProgressCallback | None, stage: str, done: int, total: int) -> None:
    """Сообщить о прогрессе этапа (stage, done, total); без колбэка — no-op."""
    if progress is None:
        return
    try:
        progress(stage, done, total)
    except Exception:
        pass  # индикация прогресса не должна ронять сравнение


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

    Возвращает {lemma: {"contexts": [...], "context_pages": [...], "pos": [...],
    "word_forms": [...]}}, где contexts — до max_contexts предложений в порядке
    появления леммы в документе, context_pages — номера страниц этих предложений
    (None если неизвестно, T6), pos — части речи всех вхождений леммы в документе,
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
        pages_by_number: dict[int, int | None] = {}
        if needed_numbers:
            for sent_num, text, page in (
                db.query(Sentence.sentence_number, Sentence.text, Sentence.page)
                .filter(
                    Sentence.document_id == doc_id,
                    Sentence.sentence_number.in_(sorted(needed_numbers)),
                )
                .all()
            ):
                texts_by_number[sent_num] = text
                pages_by_number[sent_num] = page

        for lemma in chunk:
            occ_list = occurrences_by_lemma.get(lemma) or []
            contexts: list[str] = []
            context_pages: list[int | None] = []
            if include_contexts:
                contexts = [
                    texts_by_number[sent_num]
                    for sent_num, _ in occ_list[:max_contexts]
                    if sent_num in texts_by_number
                ]
                context_pages = [
                    pages_by_number.get(sent_num)
                    for sent_num, _ in occ_list[:max_contexts]
                    if sent_num in texts_by_number
                ]
            result[lemma] = {
                "contexts": contexts,
                "context_pages": context_pages,
                "pos": [pos for _, pos in occ_list if pos],
                "word_forms": list(word_forms_by_lemma.get(lemma) or []),
            }

    return result


def _clean_lemma_token(lemma: str | None) -> str:
    """Очистка леммы от ZWSP и краевой пунктуации (для проверки на шум)."""
    return _DICT_MEANING_EDGE_RE.sub(
        "", (lemma or "").replace(_ZWSP, "")
    ).strip("-").strip()


def _is_noise_lemma(lemma: str | None) -> bool:
    """Шумовая лемма: пусто, без букв, одиночный символ/пунктуация/цифры.

    Отбрасывает '%', '3', 'x', '.', '---' и т.п., но НЕ трогает реальные
    аббревиатуры ('AIG', 'BKA', 'BFS', 'PKS', 'BetmG') — у них есть буквы
    и длина >= 2.
    """
    cleaned = _clean_lemma_token(lemma)
    if not cleaned:
        return True
    if not any(ch.isalpha() for ch in cleaned):
        return True  # чистые цифры/символы: '3', '%', '.', '5,0'
    if len(cleaned) == 1:
        return True  # одиночные символы/буквы: 'x', 'X'
    return False


def _pick_semantic_pos(pos_tags: list[str], lemma: str | None = None) -> str | None:
    """POS для записи семантического пула; None — лемма в пул не попадает.

    Шумовые токены (без букв/одиночные символы) не получают NOUN/PROPN даже
    если spaCy ошибочно разметил их как существительное/имя собственное.
    """
    if lemma is not None and _is_noise_lemma(lemma):
        return None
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


def _load_doc_pos_map(db: Session, doc_id: int) -> dict[str, list[str]]:
    """Части речи всех вхождений лемм документа: {lemma: [pos, ...]}."""
    rows = (
        db.query(Token.lemma, Token.pos)
        .join(LexicalIndex, LexicalIndex.token_id == Token.id)
        .join(Sentence, LexicalIndex.sentence_id == Sentence.id)
        .filter(Sentence.document_id == doc_id)
        .distinct()
        .all()
    )
    pos_map: dict[str, list[str]] = {}
    for lemma, pos in rows:
        if lemma:
            pos_map.setdefault(lemma, []).append(pos or _POS_FALLBACK)
    return pos_map


def _load_doc_word_forms(db: Session, doc_id: int) -> set[str]:
    """Уникальные исходные словоформы документа (для детекта ß<->ss по surface)."""
    rows = (
        db.query(LexicalIndex.word_form)
        .join(Sentence, LexicalIndex.sentence_id == Sentence.id)
        .filter(Sentence.document_id == doc_id)
        .all()
    )
    return {word_form for (word_form,) in rows if word_form}


def _compound_specificity(lemma: str, pos: str | None) -> float:
    """Универсальный бонус за немецкое сложное существительное (Kompositum).

    Не зависит от предметной области: длинные существительные (>= 12 символов)
    и дефисные композиты — носители терминологии в любом домене (медицина,
    право, финансы, техника). Не-существительные бонуса не получают.
    """
    if pos not in ("NOUN", "PROPN"):
        return 0.0
    text = (lemma or "").strip()
    if len(text) >= 12 or ("-" in text and len(text) >= 8):
        return _COMPOUND_BONUS
    return 0.0


def _prefix_fragment_set(index: dict) -> set[str]:
    """Леммы-обрубки вёрстки: строгий префикс значительно более частой леммы.

    Универсально (без списков слов): если короткий токен — строгий префикс более
    длинной леммы того же документа и встречается существенно реже её
    (>= 3x и минимум +2 вхождения), это вероятный обрубок из переноса/узкой
    колонки PDF. Строит карту «префикс -> макс. частота длинной леммы» за
    O(n * длина), без O(n^2).
    """
    freq: dict[str, int] = {}
    for lm, occ in (index or {}).items():
        if lm:
            freq[lm] = len(occ or [])
    prefix_max: dict[str, int] = {}
    for lm, f in freq.items():
        low = lm.lower()
        for k in range(4, len(low)):
            p = low[:k]
            if f > prefix_max.get(p, 0):
                prefix_max[p] = f
    fragments: set[str] = set()
    for lm, f in freq.items():
        low = lm.lower()
        if len(low) < 4:
            continue
        if prefix_max.get(low, 0) >= max(f * 3, f + 2):
            fragments.add(lm)
    return fragments


def _collect_anchor_terms(
    index_a: dict,
    index_b: dict,
    pos_map_a: dict[str, list[str]],
    pos_map_b: dict[str, list[str]],
    top_nouns: int = _ANCHOR_TOP_NOUNS,
    adj_min_freq: int = _ANCHOR_ADJ_MIN_FREQ,
    adj_min_ratio: float = _ANCHOR_ADJ_MIN_RATIO,
    ratio: float = _ASYMMETRY_RATIO,
    min_freq: int = _DIVERGENCE_MIN_FREQ,
) -> dict:
    """Компактные якорные термины сторон для Discovery (мост recall).

    Якорь — термин, который может оказаться эквивалентом уникального термина
    противоположной стороны: (1) перекошенный общий NOUN/VERB (сильная
    асимметрия); (2) общий ADJ только при очень сильном перекосе
    (freq_own >= adj_min_freq и ratio >= adj_min_ratio); (3) топ частотных
    NOUN-якорей стороны. Доменно-независимо.
    """
    total_a = max(1, sum(len(v or []) for v in (index_a or {}).values()))
    total_b = max(1, sum(len(v or []) for v in (index_b or {}).values()))
    shared = set(index_a or {}) & set(index_b or {})
    anchors_a: list[str] = []
    anchors_b: list[str] = []

    def _pos(pos_map: dict, lemma: str) -> str | None:
        return _pick_semantic_pos(pos_map.get(lemma) or [], lemma)

    for lemma in shared:
        if not lemma or _is_noise_lemma(lemma):
            continue
        fa = len((index_a or {}).get(lemma) or [])
        fb = len((index_b or {}).get(lemma) or [])
        if fa <= 0 or fb <= 0:
            continue
        ra, rb = fa / total_a, fb / total_b
        pa, pb = _pos(pos_map_a, lemma), _pos(pos_map_b, lemma)
        if ra >= ratio * rb and fa >= min_freq and ra > rb:
            if pa in ("NOUN", "VERB"):
                anchors_a.append(lemma)
            elif pa == "ADJ" and fa >= adj_min_freq and ra >= adj_min_ratio * rb:
                anchors_a.append(lemma)
        elif rb >= ratio * ra and fb >= min_freq and rb > ra:
            if pb in ("NOUN", "VERB"):
                anchors_b.append(lemma)
            elif pb == "ADJ" and fb >= adj_min_freq and rb >= adj_min_ratio * ra:
                anchors_b.append(lemma)

    def _top_nouns(index: dict, pos_map: dict) -> list[str]:
        ranked = [
            (len(occ or []), lm)
            for lm, occ in (index or {}).items()
            if lm and not _is_noise_lemma(lm) and _pos(pos_map, lm) == "NOUN"
        ]
        ranked.sort(key=lambda r: (-r[0], r[1].lower()))
        return [lm for _f, lm in ranked[:top_nouns]]

    anchors_a.extend(_top_nouns(index_a, pos_map_a))
    anchors_b.extend(_top_nouns(index_b, pos_map_b))

    def _dedupe(seq: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for t in seq:
            k = t.lower()
            if k in seen:
                continue
            seen.add(k)
            out.append(t)
        return out

    return {"a": _dedupe(anchors_a), "b": _dedupe(anchors_b)}


def select_distinctive_lemmas(
    index_target: dict,
    index_other: dict,
    pos_by_lemma: dict[str, list[str]] | None = None,
    limit: int = 0,
    ratio: float = _ASYMMETRY_RATIO,
    min_freq: int = _ASYMMETRY_MIN_FREQ,
) -> list[dict]:
    """Топ-N дистинктивных знаменательных лемм одной стороны.

    Отбор без жёсткого N:0: включаются строго уникальные (freq_other == 0),
    а также частотно-асимметричные леммы (относительная частота в документе
    >= ratio раз выше, чем в другом, при freq >= min_freq).

    Ранжирование — по универсальному скору: log(1+freq) + бонус за немецкое
    сложное существительное (Kompositum) - демоушн обрубков вёрстки (строгих
    префиксов более частой леммы). Это не даёт коротким служебным/табличным
    словам вытеснять длинные термины-композиты из ядра в overflow.
    """
    total_target = max(1, sum(len(v or []) for v in (index_target or {}).values()))
    total_other = max(1, sum(len(v or []) for v in (index_other or {}).values()))
    fragments = _prefix_fragment_set(index_target)
    rows: list[dict] = []
    for lemma, occurrences in (index_target or {}).items():
        if not lemma or _is_noise_lemma(lemma):
            continue
        pos = None
        if pos_by_lemma is not None:
            pos = _pick_semantic_pos(pos_by_lemma.get(lemma) or [], lemma)
            if pos is None:
                continue
        freq_t = len(occurrences or [])
        freq_o = len((index_other or {}).get(lemma) or [])
        rel_t = freq_t / total_target
        rel_o = freq_o / total_other
        if freq_o == 0:
            distinctive = True
        else:
            distinctive = bool(freq_t >= min_freq and rel_t >= ratio * rel_o)
        if not distinctive:
            continue
        score = math.log1p(freq_t) + _compound_specificity(lemma, pos)
        if lemma in fragments:
            score -= 5.0
        rows.append({
            "lemma": lemma,
            "freq": freq_t,
            "freq_other": freq_o,
            "rel_freq": rel_t,
            "rel_freq_other": rel_o,
            "score": score,
        })
    rows.sort(key=lambda row: (
        -row["score"], -row["rel_freq"], row["lemma"].lower(),
    ))
    if limit and limit > 0:
        return rows[:limit]
    return rows



def _collect_frequency_divergence(
    index_a: dict,
    index_b: dict,
    pos_map_a: dict[str, list[str]],
    pos_map_b: dict[str, list[str]],
    ratio: float = _ASYMMETRY_RATIO,
    min_freq: int = _DIVERGENCE_MIN_FREQ,
) -> dict:
    """Односторонние «перепредставленные» общие слова (частотное расхождение).

    Слово есть в ОБОИХ документах, но на одной стороне доминирует по частоте
    (относительная частота >= ratio раз выше при абсолютной >= min_freq). Это НЕ
    пара A<->B: возвращаются односторонние кандидаты, которые раньше уходили в
    EXACT_MATCH и терялись (Anzeige 233/4). Только NOUN/VERB, чтобы прилагательные
    и табличные легенды (klein/groß/gleich) не попадали в слой.
    """
    total_a = max(1, sum(len(v or []) for v in (index_a or {}).values()))
    total_b = max(1, sum(len(v or []) for v in (index_b or {}).values()))
    shared = set(index_a or {}) & set(index_b or {})
    divergence_a: list[dict] = []
    divergence_b: list[dict] = []

    for lemma in shared:
        if not lemma or _is_noise_lemma(lemma):
            continue
        freq_a = len((index_a or {}).get(lemma) or [])
        freq_b = len((index_b or {}).get(lemma) or [])
        rel_a = freq_a / total_a
        rel_b = freq_b / total_b
        if rel_a >= ratio * rel_b and freq_a >= min_freq and rel_a > rel_b:
            pos = _pick_semantic_pos(pos_map_a.get(lemma) or [], lemma)
            if pos in ("NOUN", "VERB"):
                divergence_a.append({
                    "lemma": lemma,
                    "pos": pos,
                    "freq_own": freq_a,
                    "freq_other": freq_b,
                    "ratio": round(rel_a / max(rel_b, 1e-9), 1),
                })
        elif rel_b >= ratio * rel_a and freq_b >= min_freq and rel_b > rel_a:
            pos = _pick_semantic_pos(pos_map_b.get(lemma) or [], lemma)
            if pos in ("NOUN", "VERB"):
                divergence_b.append({
                    "lemma": lemma,
                    "pos": pos,
                    "freq_own": freq_b,
                    "freq_other": freq_a,
                    "ratio": round(rel_b / max(rel_a, 1e-9), 1),
                })

    divergence_a.sort(key=lambda r: (-r["freq_own"], r["lemma"].lower()))
    divergence_b.sort(key=lambda r: (-r["freq_own"], r["lemma"].lower()))
    return {"a": divergence_a, "b": divergence_b}


def _build_distinctive_records(
    db: Session,
    doc_id: int,
    selected: list[dict],
    pos_map: dict[str, list[str]],
    context_max_chars: int | None = None,
) -> list[dict]:
    """Обогатить отобранные дистинктивные леммы POS и 2 реальными контекстами."""
    lemmas = [row["lemma"] for row in selected if row.get("lemma")]
    contexts_map = (
        _batch_contexts_for_lemmas(db, doc_id, lemmas, max_contexts=2)
        if lemmas else {}
    )
    records: list[dict] = []
    for row in selected:
        lemma = row.get("lemma")
        if not lemma or _is_noise_lemma(lemma):
            continue
        pos = _pick_semantic_pos(pos_map.get(lemma) or [], lemma)
        if pos is None:
            continue
        entry = contexts_map.get(lemma) or {}
        sentences = [
            text.strip()
            for text in (entry.get("contexts") or [])[:2]
            if text and text.strip()
        ]
        context = " ".join(sentences) if sentences else lemma
        records.append({
            "lemma": lemma,
            "pos": pos,
            "freq": int(row.get("freq", 0)),
            "freq_other": int(row.get("freq_other", 0)),
            "rel_freq": round(float(row.get("rel_freq", 0.0)), 6),
            "rel_freq_other": round(float(row.get("rel_freq_other", 0.0)), 6),
            "contexts": sentences,
            "context": _truncate_context(context, context_max_chars),
            "word_forms": list(entry.get("word_forms") or []),
        })
    return records


def _detect_orthographic_pairs(lemmas_a, lemmas_b) -> list[dict]:
    """Детерминированные орфографические пары ß <-> ss (normalize_ss, без умлаутов).

    Считаются в Python без LLM/эмбеддера и НЕ попадают в очередь LLM.
    Умлауты (ä/ö/ü) здесь НЕ участвуют: normalize_ss схлопывает только ß -> ss,
    чтобы не смешивать национальный орфографический вариант (CH без ß) с
    транслитерацией умлаутов.
    Стороны строгие: word_a берётся только из индекса документа A, word_b —
    только из индекса документа B. Пара считается различительной, только если
    хотя бы одно из написаний отсутствует во втором документе (иначе, например
    'dass'/'daß', когда обе формы есть в обоих документах, пара не создаётся).
    """
    lemmas_a_set = {w for w in (lemmas_a or []) if w and not _is_noise_lemma(w)}
    lemmas_b_set = {w for w in (lemmas_b or []) if w and not _is_noise_lemma(w)}
    lower_a = {w.lower() for w in lemmas_a_set}
    lower_b = {w.lower() for w in lemmas_b_set}
    norm_b: dict[str, list[str]] = {}
    for word in sorted(lemmas_b_set):
        norm_b.setdefault(normalize_ss(word), []).append(word)
    pairs: list[dict] = []
    seen: set[frozenset[str]] = set()
    for word_a in sorted(lemmas_a_set):
        candidates = norm_b.get(normalize_ss(word_a)) or []
        for word_b in candidates:
            if word_b.lower() == word_a.lower():
                continue
            # Оба написания уже присутствуют в обоих документах — не различие.
            if word_b.lower() in lower_a and word_a.lower() in lower_b:
                continue
            key = frozenset({word_a.lower(), word_b.lower()})
            if key in seen:
                continue
            seen.add(key)
            pairs.append({
                "kind": "orthographic",
                "word_a": word_a,
                "word_b": word_b,
                "confidence": "ORTHOGRAPHIC",
                "cos": 1.0,
                "margin": 0.0,
                "mutual": True,
                "source": "orthographic",
            })
            break
    pairs.sort(key=lambda item: (item["word_a"].lower(), item["word_b"].lower()))
    return pairs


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
        if _is_noise_lemma(lemma):
            continue
        entry = contexts_map.get(lemma) or {}
        pos = _pick_semantic_pos(entry.get("pos") or [], lemma)
        if pos is None:
            continue  # POS вне семантического пула / шум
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
    max_unique_per_side: int | None = None,
    context_max_chars: int | None = _CONTEXT_MAX_CHARS,
    include_orthographic: bool = True,
) -> dict:
    """Кандидаты для LLM-контура БЕЗ зависимости от bge-m3.

    1) детерминированные орфографические пары ß<->ss (в LLM не идут) — только
       если include_orthographic (есть CH либо страна хотя бы одного документа
       не указана; для DE<->AT пары пусты, чтобы не ловить дореформенный шум);
    2) дистинктивные термины A и B (топ-N по частотной асимметрии) — вход
       шага Discovery (см. src/analysis/compare_llm.py);
    3) опциональный словарный слой БД (слово -> значение) в llm_pool,
       не блокирующий LLM-поиск.
    """
    lookup = dict_lookup or {}
    _notify(progress, "semantic_prepare", 0, 1)

    if include_orthographic:
        # Детект ß<->ss по исходным словоформам, а не по леммам: spaCy может
        # нормализовать/обрезать лемму и потерять реальное различие написания
        # (maßgeblich/massgeblich, Größe/Grösse, heißt/heisst).
        word_forms_a = _load_doc_word_forms(db, doc_a_id)
        word_forms_b = _load_doc_word_forms(db, doc_b_id)
        orthographic = _detect_orthographic_pairs(word_forms_a, word_forms_b)
    else:
        orthographic = []
    ortho_lemmas_a = {item["word_a"].lower() for item in orthographic}
    ortho_lemmas_b = {item["word_b"].lower() for item in orthographic}

    pos_map_a = _load_doc_pos_map(db, doc_a_id)
    pos_map_b = _load_doc_pos_map(db, doc_b_id)

    # Полный пул дистинктивных (без cap): из него берём окно для LLM и overflow,
    # чтобы редкие уникальные термины (freq_other == 0, freq 1-3) не терялись.
    all_a = select_distinctive_lemmas(
        index_a, index_b, pos_by_lemma=pos_map_a, limit=0,
    )
    all_b = select_distinctive_lemmas(
        index_b, index_a, pos_by_lemma=pos_map_b, limit=0,
    )
    cap = (
        int(max_unique_per_side)
        if max_unique_per_side and int(max_unique_per_side) > 0
        else adaptive_distinctive_cap(len(index_a), len(index_b))
    )
    selected_a = all_a[:cap]
    selected_b = all_b[:cap]
    # Орфографические пары исключаем из очереди LLM.
    selected_a = [
        row for row in selected_a if row["lemma"].lower() not in ortho_lemmas_a
    ]
    selected_b = [
        row for row in selected_b if row["lemma"].lower() not in ortho_lemmas_b
    ]
    # Кандидаты сверх окна (overflow): остальные уникальные/асимметричные леммы
    # не отбрасываются, а попадают в отдельную выдачу (без дорогих контекстов).
    selected_lemmas_a = {row["lemma"].lower() for row in selected_a}
    selected_lemmas_b = {row["lemma"].lower() for row in selected_b}
    def _overflow_key(row: dict):
        # Ранжирование редких кандидатов: длинные композиты и частые термины вперёд,
        # чтобы Discovery получал самые информативные существительные/композиты.
        return (-len(row.get("lemma") or ""), -row.get("freq", 0),
                (row.get("lemma") or "").lower())

    overflow_a = sorted(
        (
            row for row in all_a
            if row["lemma"].lower() not in selected_lemmas_a
            and row["lemma"].lower() not in ortho_lemmas_a
        ),
        key=_overflow_key,
    )[:_DISTINCTIVE_OVERFLOW_LIMIT]
    overflow_b = sorted(
        (
            row for row in all_b
            if row["lemma"].lower() not in selected_lemmas_b
            and row["lemma"].lower() not in ortho_lemmas_b
        ),
        key=_overflow_key,
    )[:_DISTINCTIVE_OVERFLOW_LIMIT]

    distinctive_a = _build_distinctive_records(
        db, doc_a_id, selected_a, pos_map_a, context_max_chars,
    )
    distinctive_b = _build_distinctive_records(
        db, doc_b_id, selected_b, pos_map_b, context_max_chars,
    )
    _notify(progress, "semantic_prepare", 1, 1)

    records_a = {item["lemma"]: item for item in distinctive_a}
    records_b = {item["lemma"]: item for item in distinctive_b}
    deterministic = _deterministic_dictionary_pairs(
        diff["unique_A"], diff["unique_B"], lookup, records_a, records_b,
    )
    frequency_divergence = _collect_frequency_divergence(
        index_a, index_b, pos_map_a, pos_map_b,
    )
    anchor_terms = _collect_anchor_terms(
        index_a, index_b, pos_map_a, pos_map_b,
    )
    return {
        "total_unique": len(diff["unique_A"]) + len(diff["unique_B"]),
        "llm_budget": 0,
        "orthographic": orthographic,
        "llm_pool": deterministic,
        "deferred_pool": [],
        "embedder_available": False,
        "frequency_divergence": frequency_divergence,
        "anchor_terms": anchor_terms,
        "distinctive_a": distinctive_a,
        "distinctive_b": distinctive_b,
        "distinctive_overflow_a": overflow_a,
        "distinctive_overflow_b": overflow_b,
        "distinctive_overflow_total": len(overflow_a) + len(overflow_b),
        "candidate_cap_per_side": cap,
        "candidates_unique": len(distinctive_a) + len(distinctive_b),
        "total_unique_raw": len(diff["unique_A"]) + len(diff["unique_B"]),
    }


def _load_approved_dictionary(db: Session) -> dict[str, dict]:
    """Подтверждённый словарь (RegionalWord + approved DictionaryEntry + LexicalPair)."""
    return load_approved_dictionary(db)


def _enrich_unique_lemmas(
    db: Session,
    doc_id: int,
    unique_lemmas: list[str],
    dict_lookup: dict[str, dict],
    country: str | None = None,
    max_contexts: int = 5,
) -> list[dict]:
    country_code = (country or "").strip().upper() or None
    matched = []
    for lemma in unique_lemmas:
        if _is_noise_lemma(lemma):
            continue
        info = dict_lookup.get(lemma.lower())
        if not info:
            continue
        # Гейт страны: словарный регионализм показываем только если его
        # регион совпадает со страной документа, иначе чужая запись
        # (tatverdächtige/Verstöße с меткой AT на DE-стороне) утекает в
        # чистый лист «Регионализмы».
        if country_code and info["region"] != country_code:
            continue
        matched.append(lemma)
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
        if _is_noise_lemma(lem):
            continue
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
        (
            lemma for lemma in (set(index_a) & set(index_b))
            if lemma and not _is_noise_lemma(lemma)
        ),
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
            _pick_semantic_pos(entry_a.get("pos") or [], lemma)
            or _pick_semantic_pos(entry_b.get("pos") or [], lemma)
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


def _collect_exact_matches(
    db: Session,
    doc_a_id: int,
    doc_b_id: int,
    index_a: dict,
    index_b: dict,
    limit: int = _EXACT_MATCH_LIMIT,
    max_contexts: int = 2,
    exclude_lemmas: set[str] | None = None,
) -> list[dict]:
    """Одинаковые леммы (пересечение индексов) как EXACT_MATCH-соответствия.

    Раньше движок показывал только различия (unique_A / unique_B), поэтому
    совпадающие термины (Betrug, Sachbeschädigung, Ladendiebstahl и т.п.) в
    отчёт не попадали. Здесь возвращаются общие полнозначные леммы (POS из
    семантического пула) с частотой по обеим сторонам, словоформами и реальными
    контекстами (до max_contexts). Ранжирование — по сумме частот
    (freq_a + freq_b), затем по алфавиту; лимит limit.
    """
    exclude = exclude_lemmas or set()
    shared_lemmas = sorted(
        (
            lemma for lemma in (set(index_a) & set(index_b))
            if lemma and not _is_noise_lemma(lemma)
            and lemma.lower() not in exclude
        ),
        key=lambda lem: (
            -(len(index_a.get(lem) or []) + len(index_b.get(lem) or [])),
            lem.lower(),
        ),
    )
    if not shared_lemmas:
        return []
    # Берём с запасом по лимиту: часть лемм может отсеять POS-фильтр.
    candidates = (
        shared_lemmas[: limit * 2] if limit and limit > 0 else shared_lemmas
    )

    info_a = _batch_contexts_for_lemmas(
        db, doc_a_id, candidates, max_contexts=max_contexts,
    )
    info_b = _batch_contexts_for_lemmas(
        db, doc_b_id, candidates, max_contexts=max_contexts,
    )

    rows: list[dict] = []
    for lemma in candidates:
        entry_a = info_a.get(lemma) or {}
        entry_b = info_b.get(lemma) or {}
        pos = (
            _pick_semantic_pos(entry_a.get("pos") or [], lemma)
            or _pick_semantic_pos(entry_b.get("pos") or [], lemma)
        )
        if pos is None:
            continue  # POS вне семантического пула (служебные части речи и т.п.)
        rows.append({
            "lemma": lemma,
            "pos": pos,
            "relation_type": "EXACT_MATCH",
            "freq_a": len(index_a.get(lemma) or []),
            "freq_b": len(index_b.get(lemma) or []),
            "word_forms_a": list(entry_a.get("word_forms") or []),
            "word_forms_b": list(entry_b.get("word_forms") or []),
            "contexts_a": list(entry_a.get("contexts") or [])[:max_contexts],
            "contexts_b": list(entry_b.get("contexts") or [])[:max_contexts],
            "context_pages_a": list(entry_a.get("context_pages") or [])[:max_contexts],
            "context_pages_b": list(entry_b.get("context_pages") or [])[:max_contexts],
        })
        if limit and limit > 0 and len(rows) >= limit:
            break
    return rows


def _collect_function_words(
    db: Session,
    doc_a_id: int,
    doc_b_id: int,
    index_a: dict,
    index_b: dict,
    limit: int = _FUNCTION_WORD_LIMIT,
    max_contexts: int = 2,
) -> list[dict]:
    """Отдельный слой служебных слов и аббревиатур (T4).

    Не смешивается с регионализмами: собирает леммы-аббревиатуры (AIG, PVB,
    inkl., einschl., ...) и служебные слова (insgesamt, total, ...) из обоих
    документов, с частотой, словоформами и контекстами. Ранжирование — по сумме
    частот (freq_a + freq_b), затем по алфавиту; лимит limit.
    """
    candidates = sorted(
        {
            lemma
            for lemma in (set(index_a) | set(index_b))
            if lemma and not _is_noise_lemma(lemma)
            and is_function_word_candidate(lemma)
        },
        key=lambda lem: (
            -(len(index_a.get(lem) or []) + len(index_b.get(lem) or [])),
            lem.lower(),
        ),
    )
    if not candidates:
        return []
    candidates = candidates[: limit * 2] if limit and limit > 0 else candidates

    info_a = _batch_contexts_for_lemmas(
        db, doc_a_id, candidates, max_contexts=max_contexts,
    )
    info_b = _batch_contexts_for_lemmas(
        db, doc_b_id, candidates, max_contexts=max_contexts,
    )

    rows: list[dict] = []
    for lemma in candidates:
        entry_a = info_a.get(lemma) or {}
        entry_b = info_b.get(lemma) or {}
        rows.append({
            "lemma": lemma,
            "kind": "abbreviation" if is_abbreviation(lemma) else "function_word",
            "freq_a": len(index_a.get(lemma) or []),
            "freq_b": len(index_b.get(lemma) or []),
            "word_forms_a": list(entry_a.get("word_forms") or []),
            "word_forms_b": list(entry_b.get("word_forms") or []),
            "contexts_a": list(entry_a.get("contexts") or [])[:max_contexts],
            "contexts_b": list(entry_b.get("contexts") or [])[:max_contexts],
        })
        if limit and limit > 0 and len(rows) >= limit:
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
    function_words = _collect_function_words(
        db, doc_a_id, doc_b_id, index_a, index_b,
    )
    _notify(progress, "shared_vocabulary", 1, 1)

    _notify(progress, "regional", 0, 2)
    unique_a_regional = _enrich_unique_lemmas(
        db, doc_a_id, diff["unique_A"], dict_lookup, country=doc_a.country,
    )
    _notify(progress, "regional", 1, 2)
    unique_b_regional = _enrich_unique_lemmas(
        db, doc_b_id, diff["unique_B"], dict_lookup, country=doc_b.country,
    )
    _notify(progress, "regional", 2, 2)

    _notify(progress, "semantic", 0, 1)
    # Орфографические пары ß<->ss ищем только при участии CH либо если хотя бы
    # одна страна не указана: DE<->AT обе используют ß, иначе это ловит
    # дореформенные формы вроде Beschluß/Einfluß.
    country_a = (doc_a.country or "").strip().upper() or None
    country_b = (doc_b.country or "").strip().upper() or None
    include_orthographic = (
        "CH" in {country_a, country_b} or country_a is None or country_b is None
    )
    semantic_candidates = _build_semantic_candidates(
        db, doc_a_id, doc_b_id, index_a, index_b, diff, dict_lookup,
        progress=progress, include_orthographic=include_orthographic,
    )
    _notify(progress, "semantic", 1, 1)

    # EXACT_MATCH после semantic_candidates: сильно перекошенные общие слова
    # (Anzeige 233/4) исключаются из «совпадений» и уходят в слой расхождения.
    freq_div = semantic_candidates.get("frequency_divergence") or {}
    divergent_lemmas = {
        r["lemma"].lower() for r in (freq_div.get("a") or []) if r.get("lemma")
    } | {
        r["lemma"].lower() for r in (freq_div.get("b") or []) if r.get("lemma")
    }
    exact_matches = _collect_exact_matches(
        db, doc_a_id, doc_b_id, index_a, index_b, exclude_lemmas=divergent_lemmas,
    )

    _notify(progress, "samples", 0, 2)
    unique_a_sample = _sample_with_ctx(db, diff["unique_A"], doc_a_id, index_a)
    _notify(progress, "samples", 1, 2)
    unique_b_sample = _sample_with_ctx(db, diff["unique_B"], doc_b_id, index_b)
    _notify(progress, "samples", 2, 2)

    return {
        "doc_a": {
            "id": doc_a.id,
            "filename": doc_a.filename,
            "title": doc_a.title,
            "display_name": doc_a.title or doc_a.filename,
            "country": doc_a.country,
            "external_code": doc_a.external_code,
        },
        "doc_b": {
            "id": doc_b.id,
            "filename": doc_b.filename,
            "title": doc_b.title,
            "display_name": doc_b.title or doc_b.filename,
            "country": doc_b.country,
            "external_code": doc_b.external_code,
        },
        "unique_a_total": len(diff["unique_A"]),
        "unique_b_total": len(diff["unique_B"]),
        "shared_total": len(shared_lemmas),
        "shared_vocabulary": shared_vocabulary,
        "exact_matches": exact_matches,
        "function_words": function_words,
        "frequency_divergence_a": freq_div.get("a") or [],
        "frequency_divergence_b": freq_div.get("b") or [],
        "unique_a_regional": unique_a_regional,
        "unique_b_regional": unique_b_regional,
        "semantic_candidates": semantic_candidates,
        "unique_a_sample": unique_a_sample,
        "unique_b_sample": unique_b_sample,
    }