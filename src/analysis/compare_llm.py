from __future__ import annotations

import json
import re
from sqlalchemy.orm import Session

from src.analysis.llm import _parse_json_response, complete_once
from src.db.models import ComparisonResult, LexicalPair, RegionalWord, SemanticShift

_ZWSP = "\u200b"
_EDGE_RE = re.compile(r"^[^A-Za-zÄÖÜäöüß-]+|[^A-Za-zÄÖÜäöüß-]+$")
_WORD_RE = re.compile(r"^[A-Za-zÄÖÜäöüß]{3,}(?:-[A-Za-zÄÖÜäöüß]{2,})?$")

# Метка для элементов LLM-блока, региональная привязка которых сомнительна:
# такие элементы нельзя писать в словарь регионализмов без подтверждения.
REGION_REVIEW_FLAG = "требует проверки региона"

_REGIONAL_SIDES = ("AT", "CH")


def _clean_term(val: str) -> str:
    return _EDGE_RE.sub("", (val or "").replace(_ZWSP, "")).strip("-")


def _is_clean_term(val: str) -> bool:
    return bool(_WORD_RE.match(_clean_term(val)))


def region_review_reason(
    item: dict,
    country_a: str | None = None,
    country_b: str | None = None,
) -> str | None:
    """Причина пометки «требует проверки региона» для элемента LLM-блока.

    Возвращает текст с меткой REGION_REVIEW_FLAG для kind == "regional_word",
    если пуст lemma_a (односторонняя привязка без пары) либо заявленный регион
    не совпадает со страной документа, откуда взята лемма. Иначе None.
    """
    if not isinstance(item, dict):
        return None
    if (item.get("kind") or "").strip() != "regional_word":
        return None
    country = (item.get("country") or "").strip().upper()
    side = str(item.get("side") or "").strip().upper()
    if side in ("A", "B"):
        # Новый Discovery-контур: регионализм односторонний (side A/B),
        # проверяем страну стороны и наличие самой леммы.
        lemma = _clean_term(
            item.get("lemma") or item.get("lemma_a") or item.get("lemma_b") or ""
        )
        reasons: list[str] = []
        if not lemma:
            reasons.append("lemma пуст")
        if country in _REGIONAL_SIDES:
            doc_country = (country_a if side == "A" else country_b) or ""
            doc_country = doc_country.strip().upper()
            if lemma and doc_country and country != doc_country:
                reasons.append(
                    f"регион {country} ≠ страна документа {side} ({doc_country})"
                )
        if not reasons:
            return None
        return f"{REGION_REVIEW_FLAG}: " + "; ".join(reasons)
    lemma_a = _clean_term(item.get("lemma_a") or "")
    lemma_b = _clean_term(item.get("lemma_b") or "")
    reasons: list[str] = []
    if not lemma_a:
        reasons.append("lemma_a пуст")
    if country in _REGIONAL_SIDES:
        doc_country_a = (country_a or "").strip().upper()
        doc_country_b = (country_b or "").strip().upper()
        if lemma_a and doc_country_a and country != doc_country_a:
            reasons.append(f"регион {country} ≠ страна документа A ({doc_country_a})")
        if lemma_b and doc_country_b and country != doc_country_b:
            reasons.append(f"регион {country} ≠ страна документа B ({doc_country_b})")
    if not reasons:
        return None
    return f"{REGION_REVIEW_FLAG}: " + "; ".join(reasons)


def mark_region_review(
    items: list[dict],
    country_a: str | None = None,
    country_b: str | None = None,
) -> list[dict]:
    """Копии items с полем region_review (текст причины или пустая строка)."""
    marked: list[dict] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        marked.append({
            **item,
            "region_review": region_review_reason(item, country_a, country_b) or "",
        })
    return marked



def build_candidate_payload(res: dict, max_per_side: int = 10) -> list[dict]:
    payload: list[dict] = []
    sem = res.get("semantic_candidates") or {}

    if not sem.get("embedder_available"):
        for it in (res.get("unique_a_regional") or [])[:max_per_side]:
            lem = _clean_term(it.get("lemma", ""))
            if _is_clean_term(lem):
                payload.append({
                    "lemma_a": lem,
                    "lemma_b": "",
                    "region_hint": it.get("region", ""),
                    "context_a": " | ".join(it.get("contexts") or []),
                })
        for it in (res.get("unique_b_regional") or [])[:max_per_side]:
            lem = _clean_term(it.get("lemma", ""))
            if _is_clean_term(lem):
                payload.append({
                    "lemma_a": "",
                    "lemma_b": lem,
                    "region_hint": it.get("region", ""),
                    "context_b": " | ".join(it.get("contexts") or []),
                })
        if not payload:
            list_a = [
                {
                    "lemma_a": _clean_term(it.get("lemma", "")),
                    "lemma_b": "",
                    "flag": "FALLBACK_UNIQUE_A",
                    "context_a": " | ".join(it.get("contexts") or []),
                }
                for it in (res.get("unique_a_sample") or [])[:max_per_side]
                if _is_clean_term(it.get("lemma", ""))
            ]
            list_b = [
                {
                    "lemma_a": "",
                    "lemma_b": _clean_term(it.get("lemma", "")),
                    "flag": "FALLBACK_UNIQUE_B",
                    "context_b": " | ".join(it.get("contexts") or []),
                }
                for it in (res.get("unique_b_sample") or [])[:max_per_side]
                if _is_clean_term(it.get("lemma", ""))
            ]
            for i in range(max(len(list_a), len(list_b))):
                if i < len(list_a):
                    payload.append(list_a[i])
                if i < len(list_b):
                    payload.append(list_b[i])
        return payload

    # Орфографические пары ß<->ss считаются детерминированно в compare.py
    # и НЕ отправляются в очередь LLM (это не регионализмы и не семантика).

    for item in sem.get("llm_pool") or []:
        if item.get("kind") == "vector_pair":
            payload.append({
                "lemma_a": _clean_term(item.get("word_a", "")),
                "lemma_b": _clean_term(item.get("word_b", "")),
                "flag": item.get("confidence", ""),
                "cos": item.get("cos"),
                "context_a": item.get("context_a", ""),
                "context_b": item.get("context_b", ""),
            })
        else:
            payload.append({
                "lemma_a": _clean_term(item.get("word", "")),
                "lemma_b": _clean_term(item.get("nearest_in_a", "")),
                "flag": item.get("confidence", "RARE_PROBE"),
                "cos": item.get("cos"),
                "context": item.get("context", ""),
            })
    return payload


def verify_compare_candidates(candidates: list[dict], limit: int = 25) -> list[dict]:
    if not candidates:
        return []  # пустой набор кандидатов — LLM не вызываем
    selected = candidates[:limit]
    schema_lines = [
        "Ты эксперт по региональным вариантам немецкого языка (DE, AT, CH).",
        "Проанализируй кандидатов и верни ТОЛЬКО валидный JSON-объект с ключом items.",
        "Если среди кандидатов из документа A (lemma_a) и документа B (lemma_b) есть региональные эквиваленты одного понятия (например, Aprikose и Marille, Bundeswehr и Bundesheer), ОБЪЕДИНИ их в один объект с kind='lexical_pair', заполнив оба поля lemma_a и lemma_b.",
        "Поля concept, meaning и comment пиши строго на русском языке; немецкие слова в lemma_a, lemma_b, de_word, at_word, ch_word оставляй в оригинале.",
        "Каждый объект в items:",
        "- lemma_a: str",
        "- lemma_b: str",
        "- kind: lexical_pair | semantic_shift | regional_word | other",
        "- concept: str",
        "- country: DE | AT | CH | null",
        "- de_word: str | null",
        "- at_word: str | null",
        "- ch_word: str | null",
        "- meaning: str",
        "- confidence: float (0.0..1.0)",
        "- comment: str",
        "",
        "Кандидаты:",
        json.dumps(selected, ensure_ascii=False),
    ]
    prompt = "\n".join(schema_lines)
    raw = complete_once(prompt)
    parsed = _parse_json_response(raw)
    items = parsed.get("items") if isinstance(parsed, dict) else None
    if isinstance(items, list):
        return [x for x in items if isinstance(x, dict)]
    return [{"comment": json.dumps(parsed, ensure_ascii=False)}]


def save_verified_compare_items(
    db: Session,
    items: list[dict],
    country_a: str | None = None,
    country_b: str | None = None,
) -> dict[str, int]:
    """Сохранить подтверждённые LLM-элементы в справочники.

    country_a / country_b — страны документов A и B: по ним проверяется
    соответствие региона для kind == "regional_word". Элементы с пометкой
    REGION_REVIEW_FLAG не пишутся в regional_dictionary, пока не подтверждены
    явно (item["region_confirmed"] is True).
    """
    saved = {
        "comparison_results": 0,
        "lexical_pairs": 0,
        "semantic_shifts": 0,
        "regional_dictionary": 0,
    }
    for it in items:
        la = _clean_term(it.get("lemma_a") or "")
        lb = _clean_term(it.get("lemma_b") or "")
        if not la and not lb:
            continue
        try:
            conf = float(it.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        comment = (it.get("comment") or it.get("meaning") or "").strip()
        concept = (it.get("concept") or f"{la} / {lb}").strip()
        meaning = (it.get("meaning") or comment or concept).strip()
        kind = (it.get("kind") or "").strip()
        country = (it.get("country") or "").strip().upper()

        db.add(
            ComparisonResult(
                lemma_a=la or "-",
                lemma_b=lb or "-",
                confidence=conf,
                llm_comment=comment,
            )
        )
        saved["comparison_results"] += 1

        if kind == "lexical_pair":
            has_explicit = any(
                it.get(key) for key in ("de_word", "at_word", "ch_word")
            )
            if has_explicit:
                de_w = it.get("de_word") or la or None
                at_w = it.get("at_word") or lb or None
                ch_w = it.get("ch_word") or None
            else:
                # Новый контур: пара A <-> B, регион каждого члена берём из
                # стран документов (country_a / country_b).
                ca = (country_a or "").strip().upper()
                cb = (country_b or "").strip().upper()
                de_w = at_w = ch_w = None
                for doc_country, word in ((ca, la), (cb, lb)):
                    if not word:
                        continue
                    if doc_country == "DE":
                        de_w = word
                    elif doc_country == "AT":
                        at_w = word
                    elif doc_country == "CH":
                        ch_w = word
                if not any((de_w, at_w, ch_w)):
                    de_w, at_w = la or None, lb or None
            dup = db.query(LexicalPair).filter(
                LexicalPair.concept == concept,
                LexicalPair.de_word == de_w,
                LexicalPair.at_word == at_w,
                LexicalPair.ch_word == ch_w,
            ).first()
            if not dup:
                db.add(
                    LexicalPair(
                        concept=concept,
                        de_word=de_w,
                        at_word=at_w,
                        ch_word=ch_w,
                        note=comment or None,
                    )
                )
                saved["lexical_pairs"] += 1

        elif kind == "semantic_shift" and country in ("DE", "AT", "CH"):
            w = la or lb
            if w:
                dup = db.query(SemanticShift).filter(
                    SemanticShift.word == w,
                    SemanticShift.country == country,
                    SemanticShift.meaning == meaning,
                ).first()
                if not dup:
                    db.add(
                        SemanticShift(
                            word=w,
                            concept=concept,
                            country=country,
                            meaning=meaning,
                            note=comment or None,
                        )
                    )
                    saved["semantic_shifts"] += 1

        elif kind == "regional_word" and country in ("AT", "CH"):
            w = _clean_term(it.get("lemma") or la or lb)
            # Сомнительная региональная привязка (пустая лемма или регион не
            # совпадает со страной документа стороны) не попадает в словарь без
            # явного подтверждения: item["region_confirmed"] is True.
            review = region_review_reason(it, country_a, country_b)
            if review and not bool(it.get("region_confirmed")):
                continue
            if w:
                dup = db.query(RegionalWord).filter(
                    RegionalWord.lemma == w,
                    RegionalWord.region == country,
                ).first()
                if not dup:
                    db.add(
                        RegionalWord(
                            lemma=w,
                            region=country,
                            standard_de=meaning or None,
                        )
                    )
                    saved["regional_dictionary"] += 1

    db.commit()
    return saved


# --- Двухшаговый LLM-контур: Discovery (шаг A) + Grounding/Verification (шаг B) ---

# relation_type для пар Discovery: лексический эквивалент, функциональный
# аналог или концептуальное пересечение (без полной эквивалентности).
_DISCOVERY_RELATION_TYPES = (
    "lexical_equivalent",
    "functional_equivalent",
    "conceptual_overlap",
)
# Полная таксономия типов соответствий (T5). Значения в нижнем регистре и
# совместимы с существующими relation_type (lexical/functional_equivalent).
RELATION_TYPES = (
    "exact_match",
    "orthographic_variant",
    "lexical_equivalent",
    "functional_equivalent",
    "conceptual_overlap",
    "institutional_difference",
    "insufficient_evidence",
)
# Батч верификации: 15-20 элементов на один LLM-вызов.
_VERIFY_BATCH_SIZE = 15
# Детерминированная температура для нового контура Discovery/Verification.
_LLM_TEMPERATURE = 0.0
# Второй батч Discovery: редкие уникальные + служебные термины (T3/T4).
# Меньше, чтобы не терять середину списка во внимании модели.
_RARE_TERMS_PER_SIDE = 120
# Ядро Discovery бьётся на чанки не больше этого размера на сторону.
_DISCOVERY_CORE_CHUNK = 140


class CompareCancelled(Exception):
    """Сравнение отменено пользователем (проверка is_cancelled между батчами)."""


def _check_cancelled(is_cancelled) -> None:
    """Прервать LLM-контур, если пользователь запросил отмену задачи."""
    if is_cancelled is not None and is_cancelled():
        raise CompareCancelled("Сравнение отменено пользователем")


def _notify(progress, stage: str, done: int, total: int) -> None:
    """Сообщить о прогрессе (stage, done, total); без колбэка — no-op."""
    if progress is None:
        return
    try:
        progress(stage, done, total)
    except Exception:
        pass  # индикация прогресса не должна ронять сравнение


def _call_llm(llm_call, prompt: str, on_retry=None) -> str:
    """Вызов LLM для Discovery/Verification с фиксированной temperature=0.

    Если передан llm_call (тесты/инъекция), вызываем его как есть без kwargs.
    on_retry прокидывается в complete_once только когда задан, чтобы не ломать
    простые моки/инъекции с сигнатурой (prompt, temperature).
    """
    if llm_call is not None:
        return llm_call(prompt)
    if on_retry is not None:
        return complete_once(
            prompt, temperature=_LLM_TEMPERATURE, on_retry=on_retry,
        )
    return complete_once(prompt, temperature=_LLM_TEMPERATURE)


def _is_invalid_json(parsed: object) -> bool:
    """Пустой/невалидный JSON-объект: только {"raw_response": ...} или пусто."""
    return (
        not isinstance(parsed, dict)
        or not parsed
        or set(parsed.keys()) <= {"raw_response"}
    )


def _call_llm_json(llm_call, prompt: str, on_retry=None, context: str = "") -> dict:
    """LLM-вызов + разбор JSON с одним повтором при битом ответе.

    Если ответ непустой, а _parse_json_response не смог собрать JSON-объект,
    делаем ровно один повторный вызов того же батча (с warning в лог) и не
    роняем остальные батчи.
    """
    raw = _call_llm(llm_call, prompt, on_retry=on_retry)
    parsed = _parse_json_response(raw)
    if raw.strip() and _is_invalid_json(parsed):
        suffix = f" [{context}]" if context else ""
        print(
            f"[LLM] WARNING: невалидный JSON в ответе{suffix} "
            f"(len={len(raw)}), повторный вызов того же батча"
        )
        raw = _call_llm(llm_call, prompt, on_retry=on_retry)
        parsed = _parse_json_response(raw)
    if isinstance(parsed, dict):
        return parsed
    return {"raw_response": raw}


def _is_discovery_term(value: str | None) -> bool:
    """Годный термин для Discovery: есть буквы, длина >= 2 (не шум)."""
    cleaned = _clean_term(value or "")
    return bool(cleaned) and any(ch.isalpha() for ch in cleaned) and len(cleaned) >= 2


def build_discovery_payload(
    res: dict,
    max_terms_per_side: int | None = None,
    rare_terms_per_side: int | None = _RARE_TERMS_PER_SIDE,
) -> dict:
    """Payload шага Discovery: окно дистинктивных + редкие/служебные термины.

    Основное окно берётся из distinctive_a/b (лимит max_terms_per_side). Вторым
    батчем добавляются редкие уникальные термины (distinctive_overflow_a/b) и
    служебные слова/аббревиатуры (function_words), чтобы LLM-контур не терял
    редкие правовые/ведомственные термины (T3/T4). Никакого эмбеддера не нужно.

    Дополнительно к прежним полям возвращает:
    - core_terms_a/b — ядро (distinctive_a/b) без редкого слоя;
    - rare_terms_a/b — редкий/служебный слой (overflow + function_words);
    - surface_to_lemma_a/b — обратную карту «поверхностная форма -> лемма»:
      LLM отвечает формой из payload, а в индексе БД лежит лемма (в т.ч.
      усечённая spaCy: Kraftwag <- Kraftwagen), поэтому Grounding резолвит
      термин сначала по лемме, затем по этой карте.
    """
    sem = res.get("semantic_candidates") or {}

    def _term(item: dict) -> str:
        """Термин payload: лемма, если она есть среди словоформ, иначе форма.

        Лемма сохраняется, когда реально встречается среди word_forms
        (case-insensitive): подмена на поверхностную форму теряла пары в
        Grounding. Подмена на частотную/первую словоформу нужна только для
        усечённых spaCy-лемм (Kraftwag -> Kraftwagen).
        """
        lemma = _clean_term(item.get("lemma") or "")
        forms = [
            _clean_term(form) for form in (item.get("word_forms") or [])
        ]
        forms = [form for form in forms if form]
        if not lemma:
            return forms[0] if forms else ""
        lemma_low = lemma.lower()
        for form in forms:
            if form.lower() == lemma_low:
                return lemma  # лемма встречается в тексте — не подменяем
        return forms[0] if forms else lemma

    def _record_surface(
        mapping: dict[str, str], term: str, item: dict,
    ) -> None:
        lemma = _clean_term(item.get("lemma") or "")
        if not lemma:
            return
        if term.lower() != lemma.lower():
            mapping.setdefault(term.lower(), lemma)
        for form in item.get("word_forms") or []:
            surface = _clean_term(form)
            if surface and surface.lower() != lemma.lower():
                mapping.setdefault(surface.lower(), lemma)

    def _collect(
        key: str, sample_key: str, mapping: dict[str, str],
    ) -> list[str]:
        terms: list[str] = []
        for source in (sem.get(key) or [], res.get(sample_key) or []):
            for item in source:
                if isinstance(item, dict):
                    term = _term(item)
                    if _is_discovery_term(term) and term not in terms:
                        terms.append(term)
                        _record_surface(mapping, term, item)
            if terms:
                break
        if max_terms_per_side and max_terms_per_side > 0:
            terms = terms[:max_terms_per_side]
        return terms

    def _collect_rare(overflow_key: str, mapping: dict[str, str]) -> list[str]:
        terms: list[str] = []
        for item in sem.get(overflow_key) or []:
            if isinstance(item, dict):
                term = _term(item)
                if _is_discovery_term(term) and term not in terms:
                    terms.append(term)
                    _record_surface(mapping, term, item)
        for item in res.get("function_words") or []:
            if isinstance(item, dict):
                term = _term(item)
                if _is_discovery_term(term) and term not in terms:
                    terms.append(term)
                    _record_surface(mapping, term, item)
        if rare_terms_per_side and rare_terms_per_side > 0:
            terms = terms[:rare_terms_per_side]
        return terms

    surface_a: dict[str, str] = {}
    surface_b: dict[str, str] = {}
    core_a = _collect("distinctive_a", "unique_a_sample", surface_a)
    core_b = _collect("distinctive_b", "unique_b_sample", surface_b)
    rare_a = _collect_rare("distinctive_overflow_a", surface_a)
    rare_b = _collect_rare("distinctive_overflow_b", surface_b)
    core_low_a = {term.lower() for term in core_a}
    core_low_b = {term.lower() for term in core_b}
    rare_a = [term for term in rare_a if term.lower() not in core_low_a]
    rare_b = [term for term in rare_b if term.lower() not in core_low_b]

    # Якоря (мост recall): перекошенные/частотные общие термины сторон. Уже
    # присутствующие в terms исключаем, чтобы не дублировать список.
    anchor_src = sem.get("anchor_terms") or {}
    exclude_a = {term.lower() for term in (core_a + rare_a)}
    exclude_b = {term.lower() for term in (core_b + rare_b)}

    def _collect_anchors(key: str, exclude_low: set[str]) -> list[str]:
        terms: list[str] = []
        for raw in anchor_src.get(key) or []:
            term = _clean_term(str(raw))
            if (
                _is_discovery_term(term)
                and term.lower() not in exclude_low
                and term not in terms
            ):
                terms.append(term)
        return terms

    anchors_a = _collect_anchors("a", exclude_a)
    anchors_b = _collect_anchors("b", exclude_b)

    doc_a = res.get("doc_a") or {}
    doc_b = res.get("doc_b") or {}
    return {
        "country_a": (doc_a.get("country") or "").strip().upper(),
        "country_b": (doc_b.get("country") or "").strip().upper(),
        "terms_a": core_a + rare_a,
        "terms_b": core_b + rare_b,
        "core_terms_a": core_a,
        "core_terms_b": core_b,
        "rare_terms_a": rare_a,
        "rare_terms_b": rare_b,
        "anchors_a": anchors_a,
        "anchors_b": anchors_b,
        "surface_to_lemma_a": surface_a,
        "surface_to_lemma_b": surface_b,
    }


def _dedupe_terms(terms: list[str]) -> list[str]:
    """Дедупликация терминов (case-insensitive) с сохранением порядка."""
    seen: set[str] = set()
    result: list[str] = []
    for term in terms or []:
        if not isinstance(term, str):
            continue
        key = term.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(term)
    return result


def _chunk_terms(
    terms: list[str], size: int = _DISCOVERY_CORE_CHUNK,
) -> list[list[str]]:
    return [terms[i:i + size] for i in range(0, len(terms), size)]


def build_discovery_batches(payload: dict) -> list[dict]:
    """Разбить payload Discovery на детерминированные батчи LLM-вызовов.

    Полные дедуплицированные списки сторон: all_a = core_terms_a +
    rare_terms_a, all_b = core_terms_b + rare_terms_b (для legacy-payload без
    слоёв — terms_a / terms_b).

    - Малые документы (<= _DISCOVERY_CORE_CHUNK терминов на сторону): ровно
      один батч focus_side="BOTH" со всеми терминами обеих сторон.
    - Большие: перекрёстные симметричные проходы без слепых зон:
      A->B — чанки all_a (<=140), в каждом батче terms_b = ВЕСЬ all_b,
      focus_side="A"; B->A — чанки all_b (<=140), в каждом terms_a = ВЕСЬ
      all_a, focus_side="B". Редкий термин одной стороны всегда попадает в
      один промпт со всеми терминами другой стороны.
    """
    payload = payload or {}
    country_a = payload.get("country_a") or ""
    country_b = payload.get("country_b") or ""
    if "core_terms_a" in payload or "core_terms_b" in payload:
        rare_a = list(payload.get("rare_terms_a") or [])[:_RARE_TERMS_PER_SIDE]
        rare_b = list(payload.get("rare_terms_b") or [])[:_RARE_TERMS_PER_SIDE]
        all_a = _dedupe_terms(list(payload.get("core_terms_a") or []) + rare_a)
        all_b = _dedupe_terms(list(payload.get("core_terms_b") or []) + rare_b)
    else:
        all_a = _dedupe_terms(list(payload.get("terms_a") or []))
        all_b = _dedupe_terms(list(payload.get("terms_b") or []))
    if not (all_a or all_b):
        return []
    # Якоря передаём ПОЛНЫМ компактным блоком в каждый батч (перекрёстная
    # видимость: любой термин одной стороны видит все якоря другой).
    anchors_a = _dedupe_terms(list(payload.get("anchors_a") or []))
    anchors_b = _dedupe_terms(list(payload.get("anchors_b") or []))

    def _batch(terms_a: list[str], terms_b: list[str], focus_side: str) -> dict:
        return {
            "country_a": country_a,
            "country_b": country_b,
            "terms_a": terms_a,
            "terms_b": terms_b,
            "anchors_a": anchors_a,
            "anchors_b": anchors_b,
            "focus_side": focus_side,
        }

    if (
        len(all_a) <= _DISCOVERY_CORE_CHUNK
        and len(all_b) <= _DISCOVERY_CORE_CHUNK
    ):
        return [_batch(all_a, all_b, "BOTH")]

    batches: list[dict] = []
    for chunk in _chunk_terms(all_a):
        batches.append(_batch(chunk, all_b, "A"))
    for chunk in _chunk_terms(all_b):
        batches.append(_batch(all_a, chunk, "B"))
    return batches


def _merge_discovery_results(parts: list[dict]) -> dict:
    """Слить ответы батчей Discovery с дедупликацией до Grounding.

    Пары дедуплицируются по (lemma_a.lower(), lemma_b.lower()), регионализмы —
    по (side, lemma.lower()). При дубле остаётся элемент с большей confidence
    (при равенстве — первый встретившийся), порядок детерминированный.
    """
    pairs: dict[tuple[str, str], dict] = {}
    regionalisms: dict[tuple[str, str], dict] = {}

    def _conf(item: dict) -> float:
        try:
            return float(item.get("confidence") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    for part in parts:
        for item in (part or {}).get("pairs") or []:
            if not isinstance(item, dict):
                continue
            key = (
                str(item.get("lemma_a") or "").lower(),
                str(item.get("lemma_b") or "").lower(),
            )
            prev = pairs.get(key)
            if prev is None or _conf(item) > _conf(prev):
                pairs[key] = item
        for item in (part or {}).get("regionalisms") or []:
            if not isinstance(item, dict):
                continue
            key = (
                str(item.get("side") or "").upper(),
                str(item.get("lemma") or "").lower(),
            )
            prev = regionalisms.get(key)
            if prev is None or _conf(item) > _conf(prev):
                regionalisms[key] = item
    return {"pairs": list(pairs.values()), "regionalisms": list(regionalisms.values())}


def _norm_relation_type(value: object) -> str:
    rel = str(value or "").strip().lower()
    if rel in RELATION_TYPES:
        return rel
    if "institutional" in rel or "институц" in rel:
        return "institutional_difference"
    if "overlap" in rel or "пересеч" in rel or "conceptual" in rel or "концепт" in rel:
        return "conceptual_overlap"
    if "orthograph" in rel or "орфограф" in rel:
        return "orthographic_variant"
    if "insufficient" in rel or "недостаточ" in rel:
        return "insufficient_evidence"
    if "exact" in rel or "точн" in rel:
        return "exact_match"
    if "functional" in rel or "функц" in rel:
        return "functional_equivalent"
    if "lexical" in rel or "лексич" in rel or "equival" in rel:
        return "lexical_equivalent"
    return "lexical_equivalent"


def _normalize_discovery_result(parsed: dict) -> dict:
    """Строгая нормализация ответа Discovery: pairs и regionalisms раздельно."""
    pairs: list[dict] = []
    regionalisms: list[dict] = []
    if not isinstance(parsed, dict):
        return {"pairs": [], "regionalisms": []}
    for item in parsed.get("pairs") or []:
        if not isinstance(item, dict):
            continue
        la = _clean_term(item.get("lemma_a") or "")
        lb = _clean_term(item.get("lemma_b") or "")
        if not la or not lb:
            continue
        if la.lower() == lb.lower():
            continue  # различие только по регистру — не пара A<->B
        try:
            conf = float(item.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        pairs.append({
            "lemma_a": la,
            "lemma_b": lb,
            "relation_type": _norm_relation_type(item.get("relation_type")),
            "concept": (item.get("concept") or f"{la} / {lb}").strip(),
            "meaning": (item.get("meaning") or "").strip(),
            "confidence": conf,
            "comment": (item.get("comment") or "").strip(),
            "kind": "lexical_pair",
            "source": "llm_discovery",
        })
    for item in parsed.get("regionalisms") or []:
        if not isinstance(item, dict):
            continue
        side = str(item.get("side") or "").strip().upper()
        if side not in ("A", "B"):
            continue
        lemma = _clean_term(item.get("lemma") or "")
        if not lemma:
            continue
        try:
            conf = float(item.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        regionalisms.append({
            "side": side,
            "lemma": lemma,
            "country": str(item.get("country") or "").strip().upper(),
            "meaning": (item.get("meaning") or "").strip(),
            "confidence": conf,
            "comment": (item.get("comment") or "").strip(),
            "kind": "regional_word",
            "source": "llm_discovery",
            "lemma_a": lemma if side == "A" else "",
            "lemma_b": lemma if side == "B" else "",
        })
    return {"pairs": pairs, "regionalisms": regionalisms}


def _discovery_prompt(payload: dict) -> str:
    focus_side = str(payload.get("focus_side") or "BOTH").strip().upper()
    if focus_side == "A":
        focus_lines = [
            "ФОКУС БАТЧА: terms_a. Проверь КАЖДЫЙ термин из terms_a на эквивалент "
            "среди ВСЕХ терминов terms_b (список B приведён полностью).",
            "Односторонние regionalisms в этом батче выводи ТОЛЬКО для стороны 'A' "
            "(side='A', lemma строго из terms_a); сторона B обрабатывается в другом батче.",
        ]
        regional_side_line = "- side: только 'A' (фокус батча); lemma строго из terms_a;"
    elif focus_side == "B":
        focus_lines = [
            "ФОКУС БАТЧА: terms_b. Проверь КАЖДЫЙ термин из terms_b на эквивалент "
            "среди ВСЕХ терминов terms_a (список A приведён полностью).",
            "Односторонние regionalisms в этом батче выводи ТОЛЬКО для стороны 'B' "
            "(side='B', lemma строго из terms_b); сторона A обрабатывается в другом батче.",
        ]
        regional_side_line = "- side: только 'B' (фокус батча); lemma строго из terms_b;"
    else:
        focus_lines = []
        regional_side_line = "- side: 'A' или 'B'; lemma строго из списка соответствующей стороны;"
    anchors_a = payload.get("anchors_a") or []
    anchors_b = payload.get("anchors_b") or []
    anchor_lines: list[str] = []
    if anchors_a or anchors_b:
        anchor_lines = [
            "ЯКОРЯ (вспомогательный блок): частотные/перекошенные общие термины сторон, "
            "которые тоже можно использовать как сторону пары.",
            "- lemma_a допускается из terms_a ИЛИ anchors_a; lemma_b — из terms_b ИЛИ "
            "anchors_b.",
            "- РАЗРЕШАЕТСЯ пара: строго уникальный/дистинктивный термин одной стороны "
            "<-> сильно перекошенный или частотный якорный общий термин другой стороны, "
            "если в своих документах они выполняют роль региональных/терминологических "
            "эквивалентов одного понятия.",
            "- НЕ связывай два термина, если ОБА взяты из вспомогательных блоков "
            "anchors (anchor<->anchor запрещено; минимум одна сторона — из terms).",
            "anchors_a: " + json.dumps(anchors_a, ensure_ascii=False),
            "anchors_b: " + json.dumps(anchors_b, ensure_ascii=False),
        ]
    lines = [
        "Ты эксперт по немецкоязычным официально-деловым документам (DE, AT, CH).",
        f"Документ A — страна {payload.get('country_a') or 'не указана'}, "
        f"документ B — страна {payload.get('country_b') or 'не указана'}.",
        "Ниже два очищенных списка дистинктивных терминов: terms_a (только A) и terms_b (только B).",
        "",
        *([*focus_lines, ""] if focus_lines else []),
        "Задача A (pairs): найди эквиваленты между A и B. ВАЖНО: нужна ПОЛНОТА (recall) — "
        "не ограничивайся 4-5 примерами, вытащи ВСЕ правдоподобные региональные (DE/AT/CH) "
        "и страновые правовые/институциональные эквиваленты между списком A и списком B. "
        "Правила:",
        "- lemma_a строго из terms_a (или anchors_a, если блок якорей ниже), "
        "lemma_b строго из terms_b (или anchors_b) — точное написание из списка;",
        "- разрешены и приветствуются аббревиатуры и разные части речи (NOUN <-> ADJ/PART), "
        "если термин обозначает одну процессуальную/юридическую роль;",
        f"- relation_type строго из {list(_DISCOVERY_RELATION_TYPES)}: "
        "lexical_equivalent — региональные варианты одного слова "
        "(например, Velo <-> Fahrrad, Nachtessen <-> Abendessen); "
        "functional_equivalent — страновые законы/ведомства одной сферы; "
        "conceptual_overlap — понятия лишь частично пересекаются по смыслу "
        "и не являются полными эквивалентами;",
        "- ОТКЛОНЯЙ общенемецкие стилистические синонимы, одинаково употребимые во всех "
        "странах DACH (например, Sofa <-> Couch): нужны строго региональные варианты "
        "DE/AT/CH и страновые правовые/институциональные аналоги одной сферы;",
        "- не дублируй одну и ту же пару в разных словоформах/регистре: выбирай одну "
        "базовую пару (lemma_a, lemma_b);",
        "- поля: lemma_a, lemma_b, relation_type, concept, meaning, confidence (0..1), comment.",
        "- Язык: concept, meaning и comment пиши СТРОГО на русском; немецкие "
        "термины — только в lemma_a/lemma_b.",
        "- Описания (meaning): если в переданном контексте (contexts) явно присутствует "
        "расшифровка аббревиатуры или определение термина — используй именно её; не "
        "придумывай альтернативную расшифровку по памяти.",
        "",
        "ВАЖНО про страновые законы и институты: прежде чем отправлять их в regionalisms, "
        "проверь, нет ли аналогичного закона/института того же профиля на второй стороне. "
        "Если аналог есть — свяжи их как пару с relation_type 'functional_equivalent' в "
        "pairs, а НЕ дублируй в regionalisms. Не привязывай объект/вещество к закону "
        "(Abfall != Umweltgesetz).",
        "",
        "Задача B (regionalisms): найди ВСЕ характерные региональные/страновые слова и "
        "аббревиатуры документа A и B, у которых НЕТ аналога во втором документе "
        "(например, локальные ведомственные/правовые термины одной страны).",
        regional_side_line,
        "- country: DE | AT | CH; meaning — немецкий эквивалент; confidence (0..1); comment.",
        "",
        *anchor_lines,
        *([""] if anchor_lines else []),
        "Верни ТОЛЬКО валидный JSON-объект без пояснений вида:",
        '{"pairs": [...], "regionalisms": [...]}.',
        "terms_a: " + json.dumps(payload.get("terms_a") or [], ensure_ascii=False),
        "terms_b: " + json.dumps(payload.get("terms_b") or [], ensure_ascii=False),
    ]
    return "\n".join(lines)


def _core_term_index(payload: dict) -> tuple[set[str], set[str]]:
    """Множества core-терминов (lower) сторон для отсева anchor<->anchor."""
    core_a = payload.get("core_terms_a")
    core_b = payload.get("core_terms_b")
    if core_a is None:
        core_a = payload.get("terms_a") or []
    if core_b is None:
        core_b = payload.get("terms_b") or []
    return (
        {str(t).strip().lower() for t in core_a if str(t).strip()},
        {str(t).strip().lower() for t in core_b if str(t).strip()},
    )


def _drop_non_core_pairs(pairs: list[dict], payload: dict) -> list[dict]:
    """Отбросить пары, где ОБЕ стороны не входят в core (anchor<->anchor).

    Мост unique<->anchor разрешён, но склеивать два общих слова из вспомогательных
    блоков anchors нельзя: минимум одна сторона пары должна быть из core_terms.
    """
    core_a, core_b = _core_term_index(payload)
    kept: list[dict] = []
    for item in pairs or []:
        if not isinstance(item, dict):
            continue
        la = str(item.get("lemma_a") or "").strip().lower()
        lb = str(item.get("lemma_b") or "").strip().lower()
        if la in core_a or lb in core_b:
            kept.append(item)
    return kept


def discover_compare_candidates(
    payload: dict,
    llm_call=None,
    progress=None,
    on_retry=None,
    is_cancelled=None,
) -> dict:
    """Шаг A (Discovery): батчевые LLM-вызовы, строгий JSON pairs + regionalisms.

    Кандидаты делятся на детерминированные слои/чанки (build_discovery_batches),
    результаты сливаются с дедупликацией по (lemma_a.lower(), lemma_b.lower()) и
    (side, lemma.lower()) до Grounding. Малый payload — ровно один LLM-вызов.
    Перед каждым батчем проверяется is_cancelled(); on_retry прокидывается в
    complete_once; битый JSON повторяется один раз.
    """
    payload = payload or {}
    batches = [
        batch for batch in build_discovery_batches(payload)
        if batch.get("terms_a") or batch.get("terms_b")
    ]
    if not batches:
        return {"pairs": [], "regionalisms": []}
    total = len(batches)
    parts: list[dict] = []
    for index, batch in enumerate(batches, start=1):
        _check_cancelled(is_cancelled)
        _notify(progress, "discovery", index - 1, total)
        parsed = _call_llm_json(
            llm_call, _discovery_prompt(batch), on_retry=on_retry,
            context=f"discovery {index}/{total}",
        )
        parts.append(_normalize_discovery_result(parsed))
        _notify(progress, "discovery", index, total)
    merged = _merge_discovery_results(parts)
    merged["pairs"] = _drop_non_core_pairs(merged.get("pairs") or [], payload)
    return merged


def _index_lemma_map(index: dict | None) -> dict[str, str]:
    return {(lemma or "").lower(): lemma for lemma in (index or {}) if lemma}


def _index_freq(index: dict | None) -> dict[str, int]:
    """{lemma_lower: частота} для индекса документа {lemma: [occurrences]}."""
    return {
        (lemma or "").lower(): len(occurrences or [])
        for lemma, occurrences in (index or {}).items()
        if lemma
    }


def _ctx_for(contexts: dict | None, lemma: str) -> list[str]:
    if not contexts:
        return []
    texts = contexts.get(lemma.lower()) or contexts.get(lemma) or []
    return [text for text in texts if text][:2]


def _resolve_grounded_lemma(
    term: str | None,
    lemma_map: dict[str, str],
    surface_map: dict[str, str] | None = None,
) -> str | None:
    """Реальная лемма БД для термина LLM: по лемме, при промахе — по словоформе.

    LLM отвечает поверхностной формой из payload (или усечённой spaCy-леммой),
    поэтому при промахе по map лемм смотрим surface_to_lemma -> лемма -> map,
    чтобы вернуть именно реальную лемму БД.
    """
    key = _clean_term(term or "").lower()
    if not key:
        return None
    real = lemma_map.get(key)
    if real:
        return real
    mapped = (surface_map or {}).get(key)
    if mapped:
        return lemma_map.get(mapped.lower())
    return None


# Немецкие флективные суффиксы: отличают словоформы одной лексемы от пары
# разных слов (Fahrrad -> Fahrrädern, Kraftwage -> Kraftwagen, Verstoß -> Verstöße,
# Tatverdächtige -> Tatverdächtiger).
_INFLECTION_SUFFIXES = frozenset({"e", "n", "en", "er", "ern", "es", "s", "em", "r"})

# Сбалансированно-общие леммы: слово есть в обоих документах и не является
# резко асимметричным по относительной частоте (тот же порог 5x, что в отборе
# дистинктивных терминов).
_BALANCED_SHARED_MIN_LEN = 4
_BALANCED_SHARED_MAX_RATIO = 5.0


def _normalize_inflection_form(value: str) -> str:
    """Lower + ß->ss + umlaut-folding (ä->a, ö->o, ü->u) для сравнения лексем."""
    text = (value or "").strip().lower()
    text = text.replace("ß", "ss")
    text = text.replace("ä", "a").replace("ö", "o").replace("ü", "u")
    return text


def _is_inflectional_same_lexeme(lemma_a: str, lemma_b: str) -> bool:
    """Пара — словоформы одной лексемы, а не разные термины.

    True, если нормализованные строки равны (Verstoß/Verstoss — орфография, не
    семантическая пара) либо одна является префиксом другой при длине префикса
    >= 4, а остаток — немецкая флексия из _INFLECTION_SUFFIXES (Fahrrad <->
    Fahrrädern, Kraftwage <-> Kraftwagen, Tatverdächtige <-> Tatverdächtiger,
    Dunkelfeldstudi <-> Dunkelfeldstudie).
    Реальные пары (Kasse/Kassa, Drohung/Bedrohung, Januar/Jänner) не отсекаются.
    """
    a = _normalize_inflection_form(lemma_a)
    b = _normalize_inflection_form(lemma_b)
    if not a or not b:
        return False
    if a == b:
        return True
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if len(shorter) < 4 or not longer.startswith(shorter):
        return False
    return longer[len(shorter):] in _INFLECTION_SUFFIXES


def _item_confidence(item: dict) -> float:
    try:
        return float(item.get("confidence") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _balanced_shared_lemmas(index_a: dict, index_b: dict) -> set[str]:
    """Общие леммы обоих документов без резкой частотной асимметрии.

    Лемма (длина >= 4) присутствует в обоих документах и отношение её
    относительных частот max/min < 5.0 — слово общеупотребимо на обеих
    сторонах, а не страновой термин.
    """
    map_a = _index_lemma_map(index_a)
    map_b = _index_lemma_map(index_b)
    freq_a = _index_freq(index_a)
    freq_b = _index_freq(index_b)
    total_a = sum(freq_a.values()) or 1
    total_b = sum(freq_b.values()) or 1
    shared: set[str] = set()
    for key in set(map_a) & set(map_b):
        if len(key) < _BALANCED_SHARED_MIN_LEN:
            continue
        count_a = freq_a.get(key, 0)
        count_b = freq_b.get(key, 0)
        if count_a <= 0 or count_b <= 0:
            continue
        rel_a = count_a / total_a
        rel_b = count_b / total_b
        low, high = min(rel_a, rel_b), max(rel_a, rel_b)
        if low <= 0:
            continue
        if high / low < _BALANCED_SHARED_MAX_RATIO:
            shared.add(key)
    return shared


def _is_inflectional_variant_of_shared(
    lemma: str, balanced_shared: set[str],
) -> bool:
    """Лемма — не входящий в balanced_shared инфлексионный двойник общего слова.

    Ловит spaCy-артефакты лемматизации вроде «Häufigkeitszahle» при общем
    «Häufigkeitszahl»; само общее слово и легитимные пары не затрагиваются.
    """
    key = (lemma or "").strip().lower()
    if not key or key in balanced_shared:
        return False
    return any(
        _is_inflectional_same_lexeme(key, common) for common in balanced_shared
    )


def _grounded_pair_rank(
    item: dict, freq_a: dict[str, int], freq_b: dict[str, int],
) -> tuple[float, int, int]:
    """Ранг пары при дедупликации: confidence, контексты, суммарная частота."""
    a = str(item.get("lemma_a") or "").lower()
    b = str(item.get("lemma_b") or "").lower()
    contexts = int(bool(item.get("context_a"))) + int(bool(item.get("context_b")))
    freq_sum = int(freq_a.get(a, 0)) + int(freq_b.get(b, 0))
    return (_item_confidence(item), contexts, freq_sum)


def _dedupe_grounded_pairs(
    pairs: list[dict], freq_a: dict[str, int], freq_b: dict[str, int],
) -> list[dict]:
    """Схлопнуть точные и инфлексионные почти-дубликаты пар после Grounding.

    Две пары считаются одной, если обе стороны совпадают (case-insensitive)
    либо являются флексиями одной лексемы (_is_inflectional_same_lexeme).
    Остаётся запись с большим confidence; при равенстве — с заполненными
    контекстами и большей суммарной частотой сторон в индексах.
    """
    result: list[dict] = []
    for item in pairs:
        a = str(item.get("lemma_a") or "")
        b = str(item.get("lemma_b") or "")
        match_index: int | None = None
        for index, existing in enumerate(result):
            existing_a = str(existing.get("lemma_a") or "")
            existing_b = str(existing.get("lemma_b") or "")
            same_a = (
                existing_a.lower() == a.lower()
                or _is_inflectional_same_lexeme(existing_a, a)
            )
            same_b = (
                existing_b.lower() == b.lower()
                or _is_inflectional_same_lexeme(existing_b, b)
            )
            if same_a and same_b:
                match_index = index
                break
        if match_index is None:
            result.append(item)
            continue
        if _grounded_pair_rank(item, freq_a, freq_b) > _grounded_pair_rank(
            result[match_index], freq_a, freq_b,
        ):
            result[match_index] = item
    return result


def _dedupe_grounded_regional(regional: list[dict]) -> list[dict]:
    """Схлопнуть регионализмы, резолвнутые в одну лемму БД, по (side, lemma)."""
    best: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    for item in regional:
        key = (
            str(item.get("side") or "").strip().upper(),
            str(item.get("lemma") or "").lower(),
        )
        previous = best.get(key)
        if previous is None:
            best[key] = item
            order.append(key)
        elif _item_confidence(item) > _item_confidence(previous):
            best[key] = item
    return [best[key] for key in order]


def _load_surface_to_lemma(db: Session, doc_id: int) -> dict[str, str]:
    """Обратная карта «словоформа -> лемма» документа из БД (для Grounding)."""
    from src.db.models import LexicalIndex, Sentence, Token

    mapping: dict[str, str] = {}
    rows = (
        db.query(Token.lemma, LexicalIndex.word_form)
        .join(LexicalIndex, LexicalIndex.token_id == Token.id)
        .join(Sentence, LexicalIndex.sentence_id == Sentence.id)
        .filter(
            Sentence.document_id == doc_id,
            LexicalIndex.word_form.isnot(None),
        )
        .distinct()
        .all()
    )
    for lemma, word_form in rows:
        lemma_clean = _clean_term(lemma or "")
        surface = _clean_term(word_form or "").lower()
        if lemma_clean and surface and surface != lemma_clean.lower():
            mapping.setdefault(surface, lemma_clean)
    return mapping


def ground_discovered_items(
    discovered: dict,
    index_a: dict,
    index_b: dict,
    contexts_a: dict | None = None,
    contexts_b: dict | None = None,
    surface_to_lemma_a: dict[str, str] | None = None,
    surface_to_lemma_b: dict[str, str] | None = None,
) -> dict:
    """Grounding: жёстко отсечь галлюцинации по реальным индексам БД.

    Оставляются только lemma_a/lemma_b/lemma, реально присутствующие в индексе
    соответствующего документа (case-insensitive матч к реальной лемме БД),
    с подстановкой до 2 реальных предложений-контекстов.

    Для regionalisms дополнительно действует строгое правило: слово стороны A
    допускается как регионализм, только если его частота в документе B равна 0
    (и симметрично B -> freq_a == 0).

    Перед Verification:
    - отбрасываются пары с инфлексионным артефактом лемматизации общего слова
      (balanced_shared: слово есть в обоих документах без резкой асимметрии);
    - пары дедуплицируются по точному совпадению и инфлексионным почти-дублям
      (остаётся большая confidence, затем контексты и суммарная частота);
    - регионализмы дедуплицируются по (side, реальная лемма БД).
    """
    map_a = _index_lemma_map(index_a)
    map_b = _index_lemma_map(index_b)
    freq_a = _index_freq(index_a)
    freq_b = _index_freq(index_b)
    balanced_shared = _balanced_shared_lemmas(index_a, index_b)
    grounded_pairs: list[dict] = []
    grounded_regional: list[dict] = []
    for item in (discovered or {}).get("pairs") or []:
        if not isinstance(item, dict):
            continue
        real_a = _resolve_grounded_lemma(
            item.get("lemma_a"), map_a, surface_to_lemma_a,
        )
        real_b = _resolve_grounded_lemma(
            item.get("lemma_b"), map_b, surface_to_lemma_b,
        )
        if not real_a or not real_b:
            continue
        if real_a.lower() == real_b.lower():
            continue  # различие только по регистру (например, POLIZEILICHE)
        if _is_inflectional_same_lexeme(real_a, real_b):
            continue  # словоформы одной лексемы (артефакт лемматизации), не пара
        if (
            _is_inflectional_variant_of_shared(real_a, balanced_shared)
            or _is_inflectional_variant_of_shared(real_b, balanced_shared)
        ):
            continue  # артефакт общего слова (Häufigkeitszahle при Häufigkeitszahl)
        ctx_a = _ctx_for(contexts_a, real_a)
        ctx_b = _ctx_for(contexts_b, real_b)
        grounded_pairs.append({
            **item,
            "lemma_a": real_a,
            "lemma_b": real_b,
            "relation_type": _norm_relation_type(item.get("relation_type")),
            "kind": "lexical_pair",
            "context_a": " | ".join(ctx_a),
            "context_b": " | ".join(ctx_b),
        })
    for item in (discovered or {}).get("regionalisms") or []:
        if not isinstance(item, dict):
            continue
        side = str(item.get("side") or "").strip().upper()
        if side not in ("A", "B"):
            continue
        real = _resolve_grounded_lemma(
            item.get("lemma"),
            map_a if side == "A" else map_b,
            surface_to_lemma_a if side == "A" else surface_to_lemma_b,
        )
        if not real:
            continue
        # Строгое кодовое правило для регионализмов: термин стороны A может быть
        # регионализмом, только если он НЕ встречается в документе B (freq_b == 0);
        # симметрично для стороны B (freq_a == 0). Частотная асимметрия >=5x
        # допустима только для пар (отбор distinctive), но не для регионализмов.
        freq_other = (freq_b if side == "A" else freq_a).get(real.lower(), 0)
        if freq_other > 0:
            continue
        ctx = _ctx_for(contexts_a if side == "A" else contexts_b, real)
        grounded_regional.append({
            **item,
            "side": side,
            "lemma": real,
            "lemma_a": real if side == "A" else "",
            "lemma_b": real if side == "B" else "",
            "kind": "regional_word",
            "context": " | ".join(ctx),
        })
    grounded_pairs = _dedupe_grounded_pairs(grounded_pairs, freq_a, freq_b)
    grounded_regional = _dedupe_grounded_regional(grounded_regional)
    return {"pairs": grounded_pairs, "regionalisms": grounded_regional}


# Пул кандидатных предложений на лемму перед детерминированным скорингом.
_CONTEXT_POOL_SIZE = 15
# Границы «связной прозы» и признаки табличной строки для выбора контекстов.
_CONTEXT_MIN_PROSE_LEN = 40
_CONTEXT_MAX_PROSE_LEN = 280
_CONTEXT_DOTS_RE = re.compile(r"(?:\.{4,}|…{2,})")
_CONTEXT_STRUCT_RE = re.compile(r"[;|•\t]")
_CONTEXT_SENTENCE_END_RE = re.compile(r"[.!?]")


def _context_score(text: str) -> float:
    """Детерминированный скор контекста: связная проза лучше таблицы/заголовка.

    Предпочитаем предложения 40–280 символов с высокой долей букв, без отточий,
    с нормальной пунктуацией; штрафуем короткие обрывки заголовков и табличные
    строки вида «A; B; 12 345» (доля цифр и `;|•` >= 30% либо >= 2 разделителя).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return -100.0
    compact = re.sub(r"\s+", "", cleaned)
    n_chars = max(1, len(compact))
    letters = sum(1 for ch in compact if ch.isalpha())
    digits = sum(1 for ch in compact if ch.isdigit())
    structural = len(_CONTEXT_STRUCT_RE.findall(cleaned))
    letter_ratio = letters / n_chars
    noise_ratio = (digits + structural) / n_chars

    score = 0.0
    if _CONTEXT_MIN_PROSE_LEN <= len(cleaned) <= _CONTEXT_MAX_PROSE_LEN:
        score += 2.0
    elif len(cleaned) < _CONTEXT_MIN_PROSE_LEN:
        score -= 1.5
    else:
        score -= 0.5
    if letter_ratio >= 0.6:
        score += 0.6
    elif letter_ratio < 0.5:
        score -= 1.0
    if noise_ratio < 0.3:
        score += 1.0
    else:
        score -= 2.0
    if structural >= 2:
        score -= 1.5  # табличная строка «A; B; 12 345»
    if _CONTEXT_DOTS_RE.search(cleaned):
        score -= 2.0  # отточия оглавления
    if _CONTEXT_SENTENCE_END_RE.search(cleaned):
        score += 0.4
    if cleaned[-1] in ".!?":
        score += 0.2
    return round(score, 4)


def fetch_contexts_for_lemmas(
    db: Session, doc_id: int, lemmas: list[str], max_contexts: int = 2,
    pool_size: int = _CONTEXT_POOL_SIZE,
) -> dict[str, list[str]]:
    """Лучшие реальные предложения-контексты из БД по леммам документа.

    По каждой лемме набирается пул до pool_size кандидатов (в порядке
    предложений документа), затем детерминированный скоринг _context_score:
    связная проза предпочитается заголовкам и табличным строкам; при равном
    скоре сохраняется порядок (sentence_number, position).
    """
    from src.db.models import LexicalIndex, Sentence, Token

    result: dict[str, list[str]] = {}
    unique = [lemma for lemma in dict.fromkeys(lemmas or []) if lemma]
    batch = 500
    for start in range(0, len(unique), batch):
        chunk = unique[start:start + batch]
        rows = (
            db.query(
                Token.lemma,
                Sentence.sentence_number,
                LexicalIndex.position,
                Sentence.text,
            )
            .join(LexicalIndex, LexicalIndex.token_id == Token.id)
            .join(Sentence, LexicalIndex.sentence_id == Sentence.id)
            .filter(Sentence.document_id == doc_id, Token.lemma.in_(chunk))
            .order_by(Token.lemma, Sentence.sentence_number, LexicalIndex.position)
            .all()
        )
        pools: dict[str, list[tuple[int, int, str]]] = {}
        seen: dict[str, set[str]] = {}
        for lemma, sent_num, pos, text in rows:
            key = (lemma or "").lower()
            cleaned = (text or "").strip()
            if not cleaned:
                continue
            bucket = pools.setdefault(key, [])
            bucket_seen = seen.setdefault(key, set())
            if cleaned in bucket_seen or len(bucket) >= pool_size:
                continue
            bucket_seen.add(cleaned)
            bucket.append((int(sent_num or 0), int(pos or 0), cleaned))
        limit = max(1, int(max_contexts or 1))
        for key, candidates in pools.items():
            ranked = sorted(
                range(len(candidates)),
                key=lambda i: (
                    -_context_score(candidates[i][2]),
                    candidates[i][0],
                    candidates[i][1],
                    i,
                ),
            )
            chosen = sorted(ranked[:limit])
            result[key] = [candidates[i][2] for i in chosen]
    return result


def ground_discovered_items_from_db(
    db: Session,
    discovered: dict,
    index_a: dict,
    index_b: dict,
    doc_a_id: int,
    doc_b_id: int,
    max_contexts: int = 2,
    surface_to_lemma_a: dict[str, str] | None = None,
    surface_to_lemma_b: dict[str, str] | None = None,
) -> dict:
    """Grounding с подгрузкой реальных контекстов из БД (по 2 лучших предложения).

    Обратные карты surface -> lemma собираются из payload и дополняются
    словоформами LexicalIndex документа, чтобы термин LLM (поверхностная форма
    или усечённая лемма) резолвился в реальную лемму БД.
    """
    map_a = _index_lemma_map(index_a)
    map_b = _index_lemma_map(index_b)
    surf_a = dict(surface_to_lemma_a or {})
    surf_b = dict(surface_to_lemma_b or {})
    for key, value in _load_surface_to_lemma(db, doc_a_id).items():
        surf_a.setdefault(key, value)
    for key, value in _load_surface_to_lemma(db, doc_b_id).items():
        surf_b.setdefault(key, value)
    needed_a: list[str] = []
    needed_b: list[str] = []

    def _add(bucket: list[str], lemma: str | None) -> None:
        if lemma and lemma not in bucket:
            bucket.append(lemma)

    for item in (discovered or {}).get("pairs") or []:
        if not isinstance(item, dict):
            continue
        _add(needed_a, _resolve_grounded_lemma(item.get("lemma_a"), map_a, surf_a))
        _add(needed_b, _resolve_grounded_lemma(item.get("lemma_b"), map_b, surf_b))
    for item in (discovered or {}).get("regionalisms") or []:
        if not isinstance(item, dict):
            continue
        side = str(item.get("side") or "").strip().upper()
        if side == "A":
            _add(needed_a, _resolve_grounded_lemma(item.get("lemma"), map_a, surf_a))
        elif side == "B":
            _add(needed_b, _resolve_grounded_lemma(item.get("lemma"), map_b, surf_b))
    contexts_a = fetch_contexts_for_lemmas(db, doc_a_id, needed_a, max_contexts)
    contexts_b = fetch_contexts_for_lemmas(db, doc_b_id, needed_b, max_contexts)
    return ground_discovered_items(
        discovered, index_a, index_b, contexts_a, contexts_b, surf_a, surf_b,
    )



# --- Детерминированный фильтр доменов/гео (организации НЕ трогаем) ----------

_DOMAIN_RE = re.compile(
    r"(?:www\.|[a-z0-9-]+\.(?:at|ch|de|com|org|net|eu|info)\b|https?://)",
    re.IGNORECASE,
)

# Страны/столицы/земли/кантоны DACH: пары вида «страна <-> страна»
# (Deutschland <-> Österreich) отсекаются детерминированно. Организации и ведомства
# (BKA, DSN, BfV, ...) сюда НЕ входят: их эквивалентность проверяет только LLM,
# иначе фильтр снесёт валидные пары BKA <-> BK, BfV <-> DSN.
_GEO_NAMES = frozenset({
    "bayern",
    "deutschland",
    "österreich",
    "osterreich",
    "schweiz",
    "germany",
    "austria",
    "switzerland",
    "liechtenstein",
    "deutsch",
    "österreicher",
    "schweizer",
    "berlin",
    "wien",
    "bern",
    "vaduz",
    "münchen",
    "munchen",
    "hamburg",
    "zürich",
    "zurich",
    "genf",
    "salzburg",
    "graz",
    "linz",
    "innsbruck",
    "basel",
    "luzern",
    "stuttgart",
    "köln",
    "koln",
    "frankfurt",
    "dresden",
    "leipzig",
    "hannover",
    "bremen",
    "düsseldorf",
    "dusseldorf",
    "nürnberg",
    "baden",
    "hessen",
    "niedersachsen",
    "baden-württemberg",
    "baden-wurttemberg",
    "nordrhein-westfalen",
    "sachsen",
    "thüringen",
    "thuringen",
    "brandenburg",
    "mecklenburg-vorpommern",
    "saarland",
    "schleswig-holstein",
    "rheinland-pfalz",
    "sachsen-anhalt",
    "niederösterreich",
    "oberösterreich",
    "steiermark",
    "kärnten",
    "karnten",
    "tirol",
    "vorarlberg",
    "burgenland",
    "uri",
    "schwyz",
    "obwalden",
    "nidwalden",
    "glarus",
    "zug",
    "freiburg",
    "solothurn",
    "basel-stadt",
    "basel-landschaft",
    "schaffhausen",
    "appenzell",
    "st. gallen",
    "graubünden",
    "graubunden",
    "aargau",
    "thurgau",
    "tessin",
    "waadt",
    "wallis",
    "neuenburg",
    "jura",
})


def _term_is_domain(term: str) -> bool:
    """Похоже ли значение на домен/URL (www.*, *.at, https://...)."""
    return bool(_DOMAIN_RE.search(term or ""))


def _apply_deterministic_filters(grounded: dict) -> tuple[dict, list[dict]]:
    """Детерминированный отсев очевидного шума до Verification.

    Только общие, детерминированные случаи:
    - домен/URL на любой стороне;
    - пара «страна/город/земля <-> страна/город/земля».

    Организации/ведомства здесь НЕ отсекаются. Возвращает
    (отфильтрованный grounded, список отсечённых с reason).
    """
    kept_pairs: list[dict] = []
    kept_regional: list[dict] = []
    rejected: list[dict] = []

    def _reject(kind: str, item: dict, reason: str) -> None:
        rejected.append({
            "type": kind,
            "lemma_a": _clean_term(item.get("lemma_a") or ""),
            "lemma_b": _clean_term(item.get("lemma_b") or ""),
            "lemma": _clean_term(item.get("lemma") or ""),
            "relation_type": item.get("relation_type") or "",
            "country": item.get("country") or "",
            "meaning": (item.get("meaning") or "").strip(),
            "comment": reason,
        })

    for item in (grounded or {}).get("pairs") or []:
        a = _clean_term(item.get("lemma_a") or "").lower()
        b = _clean_term(item.get("lemma_b") or "").lower()
        if _term_is_domain(item.get("lemma_a") or "") or _term_is_domain(item.get("lemma_b") or ""):
            _reject("pair", item, "детерминированный фильтр: домен/URL")
            continue
        if a in _GEO_NAMES and b in _GEO_NAMES:
            _reject("pair", item, "детерминированный фильтр: гео-пара (страна/город/земля)")
            continue
        kept_pairs.append(item)

    for item in (grounded or {}).get("regionalisms") or []:
        lem = _clean_term(item.get("lemma") or "").lower()
        if _term_is_domain(item.get("lemma") or ""):
            _reject("regionalism", item, "детерминированный фильтр: домен/URL")
            continue
        if lem in _GEO_NAMES:
            _reject("regionalism", item, "детерминированный фильтр: гео-имя")
            continue
        kept_regional.append(item)

    return {"pairs": kept_pairs, "regionalisms": kept_regional}, rejected


def _verification_prompt(batch: list[dict]) -> str:
    lines = [
        "Ты проверяешь кандидатов на лексическую эквивалентность и регионализмы "
        "по немецкоязычным документам (DE, AT, CH).",
        "Для каждого элемента даны реальные контексты из документов (до 2 предложений на сторону).",
        "Нужна ТОЧНОСТЬ (precision): подтверждай только реальную эквивалентность "
        "или корректную региональную принадлежность, сомнительные и ложные помечай verified=false.",
        "Для relation_type=functional_equivalent ведомства/институты должны совпадать "
        "по основному профилю и мандату, а не только по роли «издатель данного отчёта» "
        "(например, Schulministerium ≠ Wetterdienst — ведомства разного профиля).",
        "Для regionalisms проверяй, что country соответствует документу стороны и что "
        "термин действительно характерен для этой страны/региона. Не подтверждай как "
        "regionalism имена собственные, политические партии, названия СМИ/журналов, "
        "географические названия земель/кантонов/городов и названия локальных "
        "исследований/проектов; подтверждай только реальную региональную лексику и "
        "страновые правовые/государственные термины или ведомства.",
        "Региональные варианты одного и того же понятия (DE/AT/CH: Velo <-> Fahrrad, "
        "Nachtessen <-> Abendessen) — это ВАЛИДНЫЕ lexical_equivalent; НЕ отклоняй их "
        "формулировкой «regional variants, not lexical_equivalent».",
        "НЕ отклоняй пару только из-за нижнего регистра леммы (например, regenschirm vs "
        "Regenschirm), если контекст подтверждает существительное и эквивалентность.",
        "ЗАПРЕЩЕНО подтверждать пары «гипероним <-> гипоним» / «частное <-> широкая "
        "категория» (например, Apfel <-> Obst) как functional_equivalent или "
        "lexical_equivalent — всегда verified=false.",
        "ЗАПРЕЩЕНО подтверждать пары «объект/вещество <-> закон/ведомство» (например, "
        "Abfall <-> Umweltgesetz) как functional_equivalent или lexical_equivalent — "
        "всегда verified=false.",
        "ЗАПРЕЩЕНО подтверждать пары «дериваты / разные части речи одного и того же "
        "общенемецкого слова» (например, существительное и однокоренной глагол: "
        "Prüfung <-> prüfen, Meldung <-> melden) — всегда verified=false; разная часть "
        "речи допустима только для РАЗНЫХ региональных/юридических терминов одной роли.",
        "ЗАПРЕЩЕНО подтверждать пары «аббревиатура <-> полная расшифровка того же "
        "самого термина» (например, Abk. <-> Abkürzung, LKW <-> Lastkraftwagen), если "
        "это не два разных национальных термина — всегда verified=false.",
        "ЗАПРЕЩЕНО подтверждать пары законов/кодексов из РАЗНЫХ правовых сфер "
        "(например, Bundesmeldegesetz (регистрация населения) <-> FPG "
        "(Fremdenpolizeigesetz, миграция), Arzneimittelgesetz <-> Suchtmittelgesetz) "
        "— всегда verified=false; функциональный аналог допустим только в одной "
        "правовой сфере.",
        "ОТКЛОНЯЙ общенемецкие стилистические синонимы, одинаково употребимые во всех "
        "странах DACH (например, Sofa <-> Couch): нужны строго региональные варианты "
        "DE/AT/CH и страновые правовые/институциональные аналоги одной сферы.",
        "Для законов/ведомств одной правовой сферы в разных странах допускай "
        "functional_equivalent: если Discovery пометил пару как lexical_equivalent, "
        "подтверди её (verified=true) и уточни тип связи полем relation_type "
        "(functional_equivalent или conceptual_overlap) — не сноси валидную пару "
        "в verified=false только из-за неверного типа связи. Разная часть речи "
        "(NOUN <-> ADJ/PART) допустима, если по контекстам это одна и та же "
        "процессуальная/юридическая роль.",
        "Пара «строго уникальный/дистинктивный термин одной стороны <-> сильно "
        "перекошенный или частотный общий (якорный) термин другой стороны» — ВАЛИДНА, "
        "если по контекстам это региональный/терминологический эквивалент одного "
        "понятия; все запреты выше остаются в силе.",
        "Необязательное поле relation_type в вердикте уточняет тип связи пары: "
        "lexical_equivalent | functional_equivalent | conceptual_overlap; "
        "оно применяется к подтверждённому элементу автоматически.",
        "Язык полей meaning, concept и comment — СТРОГО русский (для пар); немецкие "
        "термины допустимы только в кавычках при ссылке на оригинал. Если уточняешь "
        "meaning/concept пары — пиши их на русском, не переписывай на немецкий.",
        "Описания (meaning/concept): если в переданном контексте (contexts) явно "
        "присутствует расшифровка аббревиатуры или определение термина — используй "
        "именно её; не придумывай альтернативную расшифровку по памяти.",
        "Верни ТОЛЬКО JSON-объект без пояснений:",
        '{"items": [{"id": int, "verified": bool, "confidence": float, '
        '"relation_type": str | null, "meaning": str | null, "concept": str | null, '
        '"comment": str}]}',
        "items: " + json.dumps(batch, ensure_ascii=False),
    ]
    return "\n".join(lines)


def verify_grounded_items(
    grounded: dict,
    llm_call=None,
    batch_size: int = _VERIFY_BATCH_SIZE,
    progress=None,
    on_retry=None,
    is_cancelled=None,
) -> dict:
    """Шаг B (Verification): короткие LLM-вызовы батчами по 15-20 элементов.

    Подтверждает эквивалентность/регион по реальным контекстам и отсеивает
    ложные срабатывания (verified=false или отсутствие вердикта). Верификатор
    может уточнить relation_type пары (поле вердикта) — оно применяется к
    подтверждённому элементу, а не сносит валидную пару. Entries сортируются
    детерминированно до нарезки на батчи; битый JSON повторяется один раз.
    """
    pairs = list((grounded or {}).get("pairs") or [])
    regionalisms = list((grounded or {}).get("regionalisms") or [])
    entries: list[dict] = []
    for item in pairs:
        entries.append({"id": len(entries), "type": "pair", "item": item})
    for item in regionalisms:
        entries.append({"id": len(entries), "type": "regionalism", "item": item})
    if not entries:
        return {"pairs": [], "regionalisms": []}
    entries.sort(key=lambda entry: (
        0 if entry["type"] == "pair" else 1,
        str(entry["item"].get("lemma_a") or "").lower(),
        str(entry["item"].get("lemma_b") or "").lower(),
        str(entry["item"].get("lemma") or "").lower(),
        entry["id"],
    ))
    batch_size = max(1, int(batch_size or _VERIFY_BATCH_SIZE))
    total_batches = (len(entries) + batch_size - 1) // batch_size
    verdicts: dict[int, dict] = {}
    for batch_index, start in enumerate(
        range(0, len(entries), batch_size), start=1,
    ):
        _check_cancelled(is_cancelled)
        _notify(progress, "verification", batch_index - 1, total_batches)
        chunk = entries[start:start + batch_size]
        batch = []
        for entry in chunk:
            item = entry["item"]
            batch.append({
                "id": entry["id"],
                "type": entry["type"],
                "lemma_a": item.get("lemma_a") or "",
                "lemma_b": item.get("lemma_b") or "",
                "lemma": item.get("lemma") or "",
                "relation_type": item.get("relation_type") or "",
                "country": item.get("country") or "",
                "meaning": item.get("meaning") or "",
                "context_a": item.get("context_a") or "",
                "context_b": item.get("context_b") or "",
                "context": item.get("context") or "",
            })
        parsed = _call_llm_json(
            llm_call, _verification_prompt(batch), on_retry=on_retry,
            context=f"verification {batch_index}/{total_batches}",
        )
        items = parsed.get("items") if isinstance(parsed, dict) else None
        if isinstance(items, list):
            for verdict in items:
                if not isinstance(verdict, dict):
                    continue
                try:
                    vid = int(verdict.get("id"))
                except (TypeError, ValueError):
                    continue
                verdicts[vid] = verdict
        _notify(progress, "verification", batch_index, total_batches)
    verified_pairs: list[dict] = []
    verified_regional: list[dict] = []
    rejected: list[dict] = []
    for entry in entries:
        verdict = verdicts.get(entry["id"])
        if not verdict or not bool(verdict.get("verified")):
            item = entry["item"]
            reason = ""
            if isinstance(verdict, dict):
                reason = str(verdict.get("comment") or "").strip()
            if not reason:
                reason = "нет вердикта" if not verdict else "verified=false"
            rejected.append({
                "type": entry["type"],
                "lemma_a": item.get("lemma_a") or "",
                "lemma_b": item.get("lemma_b") or "",
                "lemma": item.get("lemma") or "",
                "relation_type": item.get("relation_type") or "",
                "country": item.get("country") or "",
                "meaning": (item.get("meaning") or "").strip(),
                "comment": reason,
            })
            continue
        item = dict(entry["item"])
        if verdict.get("confidence") is not None:
            try:
                item["confidence"] = float(verdict.get("confidence"))
            except (TypeError, ValueError):
                pass
        if entry["type"] == "pair":
            # Верификатор уточняет тип связи — применяем, не снося пару.
            if verdict.get("relation_type"):
                item["relation_type"] = _norm_relation_type(verdict.get("relation_type"))
            # meaning/concept пары верификатор может уточнить (строго по-русски);
            # для regionalisms meaning = немецкий эквивалент, его НЕ трогаем.
            if verdict.get("meaning"):
                item["meaning"] = str(verdict.get("meaning")).strip()
            if verdict.get("concept"):
                item["concept"] = str(verdict.get("concept")).strip()
        if verdict.get("comment"):
            item["comment"] = str(verdict.get("comment")).strip()
        item["verified"] = True
        if entry["type"] == "pair":
            verified_pairs.append(item)
        else:
            verified_regional.append(item)
    return {"pairs": verified_pairs, "regionalisms": verified_regional, "rejected": rejected}


def _dedupe_regionalisms_against_pairs(
    pairs: list[dict], regionalisms: list[dict],
) -> list[dict]:
    """Убрать из regionalisms леммы, уже вошедшие в подтверждённые pairs.

    Case-insensitive по соответствующей стороне: lemma_a пары исключает
    regionalism стороны A с той же леммой; lemma_b — стороны B. Так один и тот
    же термин (например, AIG/BetmG) не дублируется в двух вкладках сразу.
    """
    pair_lemmas_a: set[str] = set()
    pair_lemmas_b: set[str] = set()
    for item in pairs or []:
        if not isinstance(item, dict):
            continue
        la = _clean_term(item.get("lemma_a") or "").lower()
        lb = _clean_term(item.get("lemma_b") or "").lower()
        if la:
            pair_lemmas_a.add(la)
        if lb:
            pair_lemmas_b.add(lb)
    deduped: list[dict] = []
    for item in regionalisms or []:
        if not isinstance(item, dict):
            continue
        side = str(item.get("side") or "").strip().upper()
        lemma = _clean_term(
            item.get("lemma") or item.get("lemma_a") or item.get("lemma_b") or ""
        ).lower()
        if side == "A" and lemma in pair_lemmas_a:
            continue
        if side == "B" and lemma in pair_lemmas_b:
            continue
        deduped.append(item)
    return deduped


def run_llm_compare(
    res: dict,
    db: Session | None = None,
    llm_call=None,
    batch_size: int = _VERIFY_BATCH_SIZE,
    max_terms_per_side: int | None = None,
    progress=None,
    on_retry=None,
    is_cancelled=None,
) -> dict:
    """Полный двухшаговый контур: Discovery -> Grounding -> Verification.

    Не зависит от bge-m3/эмбеддера. Словарные находки БД (unique_*_regional)
    остаются отдельным опциональным слоем и не блокируют LLM-поиск.

    progress(stage, done, total) — этапы discovery/grounding/verification;
    on_retry прокидывается в complete_once; is_cancelled() проверяется перед
    каждым LLM-батчем и этапом (отмена -> CompareCancelled).
    """
    from src.db.crud import get_document_index_from_db

    _check_cancelled(is_cancelled)
    payload = build_discovery_payload(res, max_terms_per_side=max_terms_per_side)
    surface_a = payload.get("surface_to_lemma_a")
    surface_b = payload.get("surface_to_lemma_b")
    discovered = discover_compare_candidates(
        payload, llm_call=llm_call, progress=progress,
        on_retry=on_retry, is_cancelled=is_cancelled,
    )
    _check_cancelled(is_cancelled)
    _notify(progress, "grounding", 0, 1)
    doc_a = res.get("doc_a") or {}
    doc_b = res.get("doc_b") or {}
    doc_a_id = doc_a.get("id")
    doc_b_id = doc_b.get("id")
    index_a = (
        get_document_index_from_db(db, doc_a_id)
        if (db is not None and doc_a_id) else {}
    )
    index_b = (
        get_document_index_from_db(db, doc_b_id)
        if (db is not None and doc_b_id) else {}
    )
    if db is not None and doc_a_id and doc_b_id:
        grounded = ground_discovered_items_from_db(
            db, discovered, index_a, index_b, doc_a_id, doc_b_id,
            surface_to_lemma_a=surface_a,
            surface_to_lemma_b=surface_b,
        )
    else:
        grounded = ground_discovered_items(
            discovered, index_a, index_b,
            surface_to_lemma_a=surface_a,
            surface_to_lemma_b=surface_b,
        )
    _notify(progress, "grounding", 1, 1)
    # Детерминированный отсев очевидного шума (домены/URL, гео-пары) ДО
    # Verification: экономит LLM-вызовы и не даёт парам вида Deutschland <->
    # Österreich дойти до верификатора. Организации здесь НЕ трогаем.
    grounded, filter_rejects = _apply_deterministic_filters(grounded)
    _check_cancelled(is_cancelled)
    verified = verify_grounded_items(
        grounded, llm_call=llm_call, batch_size=batch_size,
        progress=progress, on_retry=on_retry, is_cancelled=is_cancelled,
    )
    # Дедупликация: лемма, уже вошедшая в подтверждённую пару, не дублируется
    # в regionalisms (case-insensitive по соответствующей стороне A/B).
    regionalisms = _dedupe_regionalisms_against_pairs(
        verified["pairs"], verified["regionalisms"],
    )
    rejected = list(filter_rejects) + list(verified.get("rejected") or [])
    return {
        "pairs": verified["pairs"],
        "regionalisms": regionalisms,
        "rejected": rejected,
        "grounded": grounded,
        "discovery": discovered,
        "payload": payload,
    }
