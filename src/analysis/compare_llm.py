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

# relation_type для пар: лексический эквивалент или функциональный аналог.
_DISCOVERY_RELATION_TYPES = ("lexical_equivalent", "functional_equivalent")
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


def _call_llm(llm_call, prompt: str) -> str:
    """Вызов LLM для Discovery/Verification с фиксированной temperature=0.

    Если передан llm_call (тесты/инъекция), вызываем его как есть без kwargs.
    """
    if llm_call is not None:
        return llm_call(prompt)
    return complete_once(prompt, temperature=_LLM_TEMPERATURE)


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
    """
    sem = res.get("semantic_candidates") or {}

    def _term(item: dict) -> str:
        lemma = _clean_term(item.get("lemma") or "")
        for form in item.get("word_forms") or []:
            surface = _clean_term(form)
            if surface and surface.lower() != lemma.lower():
                return surface  # частотная исходная форма вместо обрубленной леммы
        return lemma

    def _collect(key: str, sample_key: str) -> list[str]:
        terms: list[str] = []
        for item in sem.get(key) or []:
            if isinstance(item, dict):
                term = _term(item)
                if _is_discovery_term(term) and term not in terms:
                    terms.append(term)
        if not terms:
            for item in res.get(sample_key) or []:
                if isinstance(item, dict):
                    term = _term(item)
                    if _is_discovery_term(term) and term not in terms:
                        terms.append(term)
        if max_terms_per_side and max_terms_per_side > 0:
            terms = terms[:max_terms_per_side]
        return terms

    def _collect_rare(overflow_key: str) -> list[str]:
        terms: list[str] = []
        for item in sem.get(overflow_key) or []:
            if isinstance(item, dict):
                term = _term(item)
                if _is_discovery_term(term) and term not in terms:
                    terms.append(term)
        for item in res.get("function_words") or []:
            if isinstance(item, dict):
                term = _term(item)
                if _is_discovery_term(term) and term not in terms:
                    terms.append(term)
        if rare_terms_per_side and rare_terms_per_side > 0:
            terms = terms[:rare_terms_per_side]
        return terms

    terms_a = _collect("distinctive_a", "unique_a_sample")
    terms_b = _collect("distinctive_b", "unique_b_sample")
    for term in _collect_rare("distinctive_overflow_a"):
        if term not in terms_a:
            terms_a.append(term)
    for term in _collect_rare("distinctive_overflow_b"):
        if term not in terms_b:
            terms_b.append(term)

    doc_a = res.get("doc_a") or {}
    doc_b = res.get("doc_b") or {}
    return {
        "country_a": (doc_a.get("country") or "").strip().upper(),
        "country_b": (doc_b.get("country") or "").strip().upper(),
        "terms_a": terms_a,
        "terms_b": terms_b,
    }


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
    lines = [
        "Ты эксперт по немецкоязычным официально-деловым документам (DE, AT, CH).",
        f"Документ A — страна {payload.get('country_a') or 'не указана'}, "
        f"документ B — страна {payload.get('country_b') or 'не указана'}.",
        "Ниже два очищенных списка дистинктивных терминов: terms_a (только A) и terms_b (только B).",
        "",
        "Задача A (pairs): найди эквиваленты между A и B. ВАЖНО: нужна ПОЛНОТА (recall) — "
        "не ограничивайся 4-5 примерами, вытащи ВСЕ правдоподобные региональные (DE/AT/CH) "
        "и страновые правовые/институциональные эквиваленты между списком A и списком B. "
        "Правила:",
        "- lemma_a строго из terms_a, lemma_b строго из terms_b (точное написание из списка);",
        "- разрешены и приветствуются аббревиатуры и разные части речи (NOUN <-> ADJ/PART), "
        "если термин обозначает одну процессуальную/юридическую роль;",
        f"- relation_type строго из {list(_DISCOVERY_RELATION_TYPES)}: "
        "lexical_equivalent — региональные варианты одного слова "
        "(например, Velo <-> Fahrrad, Nachtessen <-> Abendessen); "
        "functional_equivalent — страновые законы/ведомства одной сферы;",
        "- ОТКЛОНЯЙ общенемецкие стилистические синонимы, одинаково употребимые во всех "
        "странах DACH (например, Sofa <-> Couch): нужны строго региональные варианты "
        "DE/AT/CH и страновые правовые/институциональные аналоги одной сферы;",
        "- не дублируй одну и ту же пару в разных словоформах/регистре: выбирай одну "
        "базовую пару (lemma_a, lemma_b);",
        "- поля: lemma_a, lemma_b, relation_type, concept, meaning, confidence (0..1), comment.",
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
        "- side: 'A' или 'B'; lemma строго из списка соответствующей стороны;",
        "- country: DE | AT | CH; meaning — немецкий эквивалент; confidence (0..1); comment.",
        "",
        "Верни ТОЛЬКО валидный JSON-объект без пояснений вида:",
        '{"pairs": [...], "regionalisms": [...]}.',
        "terms_a: " + json.dumps(payload.get("terms_a") or [], ensure_ascii=False),
        "terms_b: " + json.dumps(payload.get("terms_b") or [], ensure_ascii=False),
    ]
    return "\n".join(lines)


def discover_compare_candidates(payload: dict, llm_call=None) -> dict:
    """Шаг A (Discovery): один LLM-вызов, строгий JSON pairs + regionalisms."""
    payload = payload or {}
    if not (payload.get("terms_a") or payload.get("terms_b")):
        return {"pairs": [], "regionalisms": []}
    raw = _call_llm(llm_call, _discovery_prompt(payload))
    parsed = _parse_json_response(raw)
    return _normalize_discovery_result(parsed)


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


def ground_discovered_items(
    discovered: dict,
    index_a: dict,
    index_b: dict,
    contexts_a: dict | None = None,
    contexts_b: dict | None = None,
) -> dict:
    """Grounding: жёстко отсечь галлюцинации по реальным индексам БД.

    Оставляются только lemma_a/lemma_b/lemma, реально присутствующие в индексе
    соответствующего документа (case-insensitive матч к реальной лемме БД),
    с подстановкой до 2 реальных предложений-контекстов.

    Для regionalisms дополнительно действует строгое правило: слово стороны A
    допускается как регионализм, только если его частота в документе B равна 0
    (и симметрично B -> freq_a == 0).
    """
    map_a = _index_lemma_map(index_a)
    map_b = _index_lemma_map(index_b)
    freq_a = _index_freq(index_a)
    freq_b = _index_freq(index_b)
    grounded_pairs: list[dict] = []
    grounded_regional: list[dict] = []
    for item in (discovered or {}).get("pairs") or []:
        if not isinstance(item, dict):
            continue
        real_a = map_a.get(_clean_term(item.get("lemma_a") or "").lower())
        real_b = map_b.get(_clean_term(item.get("lemma_b") or "").lower())
        if not real_a or not real_b:
            continue
        if real_a.lower() == real_b.lower():
            continue  # различие только по регистру (например, POLIZEILICHE)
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
        real = (map_a if side == "A" else map_b).get(
            _clean_term(item.get("lemma") or "").lower()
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
    return {"pairs": grounded_pairs, "regionalisms": grounded_regional}


def fetch_contexts_for_lemmas(
    db: Session, doc_id: int, lemmas: list[str], max_contexts: int = 2,
) -> dict[str, list[str]]:
    """Реальные предложения-контексты из БД по леммам документа (батчами)."""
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
        for lemma, _sent_num, _pos, text in rows:
            key = (lemma or "").lower()
            bucket = result.setdefault(key, [])
            cleaned = (text or "").strip()
            if cleaned and cleaned not in bucket and len(bucket) < max_contexts:
                bucket.append(cleaned)
    return result


def ground_discovered_items_from_db(
    db: Session,
    discovered: dict,
    index_a: dict,
    index_b: dict,
    doc_a_id: int,
    doc_b_id: int,
    max_contexts: int = 2,
) -> dict:
    """Grounding с подгрузкой реальных контекстов из БД (по 2 предложения)."""
    map_a = _index_lemma_map(index_a)
    map_b = _index_lemma_map(index_b)
    needed_a: list[str] = []
    needed_b: list[str] = []

    def _add(bucket: list[str], lemma: str | None) -> None:
        if lemma and lemma not in bucket:
            bucket.append(lemma)

    for item in (discovered or {}).get("pairs") or []:
        if not isinstance(item, dict):
            continue
        _add(needed_a, map_a.get(_clean_term(item.get("lemma_a") or "").lower()))
        _add(needed_b, map_b.get(_clean_term(item.get("lemma_b") or "").lower()))
    for item in (discovered or {}).get("regionalisms") or []:
        if not isinstance(item, dict):
            continue
        side = str(item.get("side") or "").strip().upper()
        lemma = _clean_term(item.get("lemma") or "").lower()
        if side == "A":
            _add(needed_a, map_a.get(lemma))
        elif side == "B":
            _add(needed_b, map_b.get(lemma))
    contexts_a = fetch_contexts_for_lemmas(db, doc_a_id, needed_a, max_contexts)
    contexts_b = fetch_contexts_for_lemmas(db, doc_b_id, needed_b, max_contexts)
    return ground_discovered_items(
        discovered, index_a, index_b, contexts_a, contexts_b,
    )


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
        "ОТКЛОНЯЙ общенемецкие стилистические синонимы, одинаково употребимые во всех "
        "странах DACH (например, Sofa <-> Couch): нужны строго региональные варианты "
        "DE/AT/CH и страновые правовые/институциональные аналоги одной сферы.",
        "Для законов/ведомств одной правовой сферы в разных странах допускай "
        "functional_equivalent: если Discovery пометил пару как lexical_equivalent, "
        "подтверди её и в comment укажи, что relation_type следует скорректировать на "
        "functional_equivalent (не сноси пару целиком). Разная часть речи "
        "(NOUN <-> ADJ/PART) допустима, если по контекстам это одна и та же "
        "процессуальная/юридическая роль.",
        "Верни ТОЛЬКО JSON-объект без пояснений:",
        '{"items": [{"id": int, "verified": bool, "confidence": float, "comment": str}]}',
        "items: " + json.dumps(batch, ensure_ascii=False),
    ]
    return "\n".join(lines)


def verify_grounded_items(
    grounded: dict,
    llm_call=None,
    batch_size: int = _VERIFY_BATCH_SIZE,
) -> dict:
    """Шаг B (Verification): короткие LLM-вызовы батчами по 15-20 элементов.

    Подтверждает эквивалентность/регион по реальным контекстам и отсеивает
    ложные срабатывания (verified=false или отсутствие вердикта).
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
    batch_size = max(1, int(batch_size or _VERIFY_BATCH_SIZE))
    verdicts: dict[int, dict] = {}
    for start in range(0, len(entries), batch_size):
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
        raw = _call_llm(llm_call, _verification_prompt(batch))
        parsed = _parse_json_response(raw)
        items = parsed.get("items") if isinstance(parsed, dict) else None
        if not isinstance(items, list):
            continue
        for verdict in items:
            if not isinstance(verdict, dict):
                continue
            try:
                vid = int(verdict.get("id"))
            except (TypeError, ValueError):
                continue
            verdicts[vid] = verdict
    verified_pairs: list[dict] = []
    verified_regional: list[dict] = []
    for entry in entries:
        verdict = verdicts.get(entry["id"])
        if not verdict or not bool(verdict.get("verified")):
            continue
        item = dict(entry["item"])
        if verdict.get("confidence") is not None:
            try:
                item["confidence"] = float(verdict.get("confidence"))
            except (TypeError, ValueError):
                pass
        if verdict.get("comment"):
            item["comment"] = str(verdict.get("comment")).strip()
        item["verified"] = True
        if entry["type"] == "pair":
            verified_pairs.append(item)
        else:
            verified_regional.append(item)
    return {"pairs": verified_pairs, "regionalisms": verified_regional}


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
) -> dict:
    """Полный двухшаговый контур: Discovery -> Grounding -> Verification.

    Не зависит от bge-m3/эмбеддера. Словарные находки БД (unique_*_regional)
    остаются отдельным опциональным слоем и не блокируют LLM-поиск.
    """
    from src.db.crud import get_document_index_from_db

    payload = build_discovery_payload(res, max_terms_per_side=max_terms_per_side)
    discovered = discover_compare_candidates(payload, llm_call=llm_call)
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
        )
    else:
        grounded = ground_discovered_items(discovered, index_a, index_b)
    verified = verify_grounded_items(
        grounded, llm_call=llm_call, batch_size=batch_size,
    )
    # Дедупликация: лемма, уже вошедшая в подтверждённую пару, не дублируется
    # в regionalisms (case-insensitive по соответствующей стороне A/B).
    regionalisms = _dedupe_regionalisms_against_pairs(
        verified["pairs"], verified["regionalisms"],
    )
    return {
        "pairs": verified["pairs"],
        "regionalisms": regionalisms,
        "grounded": grounded,
        "discovery": discovered,
        "payload": payload,
    }
