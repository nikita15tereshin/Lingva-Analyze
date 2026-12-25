"""Экспорт результатов матрицы для дальнейшего анализа (пункты 4.1, 4.2, 4.3 ТЗ).

CSV — плоский выгрузочный файл по одному параметру.
XLSX — сводная книга по всем прогнанным параметрам сразу: лист со
статистикой по странам, лист с разбивкой по маркерам, листы контекстов.
Файл передается в LLM для качественной части (4.3).
"""

import io
import re

import pandas as pd
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.analysis.layers import (
    LAYER_DEPARTMENTAL,
    LAYER_LEGAL,
    LAYER_LEXICAL,
    classify_regional_layer,
)
from src.db.models import Hit, QueryParameter, Sentence
from src.query import engine


def parameters_with_hits(db: Session) -> list[str]:
    """Коды параметров, по которым есть хотя бы один hit."""
    rows = (
        db.query(QueryParameter.code)
        .join(Hit, Hit.parameter_id == QueryParameter.id)
        .group_by(QueryParameter.code)
        .order_by(QueryParameter.code)
        .all()
    )
    return [row[0] for row in rows]


def export_parameter_csv(db: Session, parameter_code: str) -> bytes:
    """CSV: строки контекста (документ, код, страна, предложение, маркер, форма)."""
    rows = engine.hits_with_context(db, parameter_code, limit=100000)
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(columns=["document", "code", "country",
                                      "sentence", "marker", "word_form"])
    return frame.to_csv(index=False).encode("utf-8-sig")


def export_workbook_csv(db: Session) -> bytes:
    """Один CSV по всем параметрам с колонкой parameter.

    Включает и документные hit'ы без предложения (частотный срез), иначе
    такие параметры не попали бы ни в одну выгрузку.
    """
    from src.db.models import Document as _Doc

    frames = []
    for code in parameters_with_hits(db):
        rows = (
            db.query(Hit, Sentence.text, _Doc.filename, _Doc.external_code, _Doc.country)
            .join(_Doc, Hit.document_id == _Doc.id)
            .outerjoin(Sentence, Hit.sentence_id == Sentence.id)
            .join(QueryParameter, Hit.parameter_id == QueryParameter.id)
            .filter(QueryParameter.code == code)
            .order_by(Hit.id)
            .limit(100000)
            .all()
        )
        part = pd.DataFrame([
            {
                "parameter": code,
                "document": filename,
                "code": external_code,
                "country": country,
                "sentence": text or "",
                "marker": hit.matched_marker,
                "word_form": hit.word_form,
            }
            for hit, text, filename, external_code, country in rows
        ])
        if not part.empty:
            frames.append(part)
    if not frames:
        return b""
    columns = ["parameter", "document", "code", "country",
               "sentence", "marker", "word_form"]
    merged = pd.concat(frames, ignore_index=True)[columns]
    return merged.to_csv(index=False).encode("utf-8-sig")


def _summary_rows(db: Session) -> list[dict]:
    rows = (
        db.query(QueryParameter.code, QueryParameter.name,
                 QueryParameter.query_type, func.count(Hit.id))
        .outerjoin(Hit, Hit.parameter_id == QueryParameter.id)
        .group_by(QueryParameter.code, QueryParameter.name, QueryParameter.query_type)
        .order_by(QueryParameter.code)
        .all()
    )
    return [{"Параметр": code, "Название": name, "Тип": qtype, "Попаданий": count}
            for code, name, qtype, count in rows]


def export_workbook_xlsx(db: Session) -> bytes:
    """Сводная книга XLSX: Сводка + по каждому параметру статистика и контексты."""
    buffer = io.BytesIO()
    codes = parameters_with_hits(db)

    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        pd.DataFrame(_summary_rows(db)).to_excel(
            writer, sheet_name="Сводка", index=False)

        if not codes:
            pd.DataFrame(columns=["Параметр", "Попаданий"]).to_excel(
                writer, sheet_name="Нет данных", index=False)
        for code in codes:
            by_country = pd.DataFrame(engine.statistics_by_country(db, code))
            by_marker = pd.DataFrame(engine.statistics_by_marker(db, code))
            contexts = pd.DataFrame(
                engine.hits_with_context(db, code, limit=5000))
            safe = code.replace("/", "_")[:28]
            if not by_country.empty:
                by_country.to_excel(writer, sheet_name=f"{safe}_страны",
                                    index=False)
            if not by_marker.empty:
                by_marker.to_excel(writer, sheet_name=f"{safe}_маркеры",
                                   index=False)
            if not contexts.empty:
                contexts.to_excel(writer, sheet_name=f"{safe}_контексты",
                                  index=False)

    return buffer.getvalue()


# --- Экспорт отчёта сравнения двух документов (compare_documents) в XLSX ---

# --- Чистка текста отчёта: мягкие переносы, переносы строк и символьный шум ---

_SOFT_HYPHEN = "\u00ad"
_WS_RE = re.compile(r"\s+")


def _clean_text(value: object) -> str:
    """Текст для ячейки XLSX: без мягкого переноса, пробелы/переносы -> один пробел."""
    if value is None:
        return ""
    text = str(value).replace(_SOFT_HYPHEN, "")
    return _WS_RE.sub(" ", text).strip()


def _has_word_char(value: object) -> bool:
    """Есть ли в строке буква или цифра (отсекает §, •, --- и прочие символы)."""
    return any(ch.isalnum() for ch in str(value or ""))


def _clean_contexts(contexts: object) -> list[str]:
    """Контексты без мягких переносов и с нормализованными пробелами."""
    cleaned: list[str] = []
    for context in contexts or []:
        text = _clean_text(context)
        if text:
            cleaned.append(text)
    return cleaned


def _clean_forms(forms: object) -> list[str]:
    """Исходные словоформы без мягких переносов; шумовые формы отброшены."""
    cleaned: list[str] = []
    for form in forms or []:
        text = _clean_text(form)
        if text and not _is_noise_report_lemma(text) and text not in cleaned:
            cleaned.append(text)
    return cleaned


def _format_pages(pages: object) -> str:
    """Номера страниц контекста (T6) -> строка «3, 7»; None отбрасываются."""
    nums = [str(page) for page in (pages or []) if page is not None]
    return ", ".join(nums)


# Лист «Найденные пары»: только пары A <-> B (без пустых сторон).
_COMPARE_LLM_PAIR_COLUMNS = [
    "lemma_a", "lemma_b", "relation_type", "concept", "meaning",
    "confidence", "comment", "context_a", "context_b",
]
# Лист «Орфография»: детерминированные пары ß <-> ss.
_COMPARE_ORTHO_COLUMNS = ["word_a", "word_b", "confidence"]
# Лист «Регионализмы»: одиночные термины (side A/B) + слой (lexical/legal/departmental).
_COMPARE_REGIONAL_COLUMNS = [
    "side", "country", "lemma", "meaning", "confidence", "contexts", "layer",
]
_COMPARE_VOCABULARY_COLUMNS = [
    "type", "lemma", "word_forms", "freq_a", "freq_b",
]
# Лист «Общие термины (EXACT_MATCH)»: одинаковые леммы обоих документов.
_COMPARE_EXACT_COLUMNS = [
    "relation_type", "lemma", "pos", "freq_a", "freq_b",
    "word_forms_a", "word_forms_b", "contexts_a", "contexts_b",
    "pages_a", "pages_b",
]
# Лист «Служебные слова и аббревиатуры» (отдельный слой, T4).
_COMPARE_FUNCTION_COLUMNS = [
    "lemma", "kind", "freq_a", "freq_b",
    "word_forms_a", "word_forms_b", "contexts_a", "contexts_b",
]
# Лист «QA_Rejects»: отбракованные/спорные элементы с причиной (T7).
_COMPARE_QA_COLUMNS = ["source", "lemma", "reason", "detail"]
# Лист «Filtered_Pairs»: отклонённые детерминированным фильтром/верификатором
# элементы (отдельно от grounding-аудита QA_Rejects).
_COMPARE_FILTERED_COLUMNS = [
    "type", "lemma_a", "lemma_b", "lemma", "relation_type", "country",
    "meaning", "comment",
]
# Лист «Частотное расхождение»: односторонние перепредставленные общие слова.
_COMPARE_DIVERGENCE_COLUMNS = [
    "side", "lemma", "pos", "freq_own", "freq_other", "ratio",
]

_LEMMA_EDGE_RE = re.compile(r"^[^0-9A-Za-zÄÖÜäöüß]+|[^0-9A-Za-zÄÖÜäöüß]+$")
# Битый токен: ZWSP или управляющие символы (мягкий перенос U+00AD сюда НЕ входит).
_BROKEN_TOKEN_RE = re.compile(r"[\u200b\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _is_noise_report_lemma(value: object) -> bool:
    """Шум для отчёта: без букв/одиночный символ или битый токен (ZWSP/управляющие)."""
    raw = "" if value is None else str(value)
    if _BROKEN_TOKEN_RE.search(raw):
        return True  # битый токен уходит в QA_Rejects, не в чистые листы
    text = _clean_text(raw).replace("\u200b", "")
    cleaned = _LEMMA_EDGE_RE.sub("", text).strip("-").strip()
    if not cleaned:
        return True
    if not any(ch.isalpha() for ch in cleaned):
        return True
    return len(cleaned) == 1


def _split_llm_items(llm_items) -> tuple[list[dict], list[dict]]:
    """Разделить элементы LLM на пары A<->B и одиночные регионализмы."""
    if isinstance(llm_items, dict):
        pairs = [x for x in (llm_items.get("pairs") or []) if isinstance(x, dict)]
        regional = [
            x for x in (llm_items.get("regionalisms") or []) if isinstance(x, dict)
        ]
        return pairs, regional
    pairs: list[dict] = []
    regional: list[dict] = []
    for item in llm_items or []:
        if not isinstance(item, dict):
            continue
        kind = (item.get("kind") or "").strip()
        if kind == "regional_word":
            regional.append(item)
        elif kind == "lexical_pair":
            pairs.append(item)
        elif kind != "other":
            if _clean_text(item.get("lemma_a")) and _clean_text(item.get("lemma_b")):
                pairs.append(item)
    return pairs, regional


def _comparison_exact_rows(compare_res: dict) -> list[dict]:
    """Строки листа «Общие термины (EXACT_MATCH)»: одинаковые леммы документов.

    Источник — exact_matches из compare_documents (пересечение индексов с
    частотой по обеим сторонам, словоформами и контекстами). Шум отбрасывается.
    """
    rows: list[dict] = []
    for item in compare_res.get("exact_matches") or []:
        if not isinstance(item, dict):
            continue
        lemma = _clean_text(item.get("lemma"))
        if _is_noise_report_lemma(lemma):
            continue
        rows.append({
            "relation_type": item.get("relation_type") or "EXACT_MATCH",
            "lemma": lemma,
            "pos": item.get("pos") or "",
            "freq_a": item.get("freq_a", 0),
            "freq_b": item.get("freq_b", 0),
            "word_forms_a": ", ".join(_clean_forms(item.get("word_forms_a"))),
            "word_forms_b": ", ".join(_clean_forms(item.get("word_forms_b"))),
            "contexts_a": " | ".join(_clean_contexts(item.get("contexts_a"))),
            "contexts_b": " | ".join(_clean_contexts(item.get("contexts_b"))),
            "pages_a": _format_pages(item.get("context_pages_a")),
            "pages_b": _format_pages(item.get("context_pages_b")),
        })
    return rows


def _comparison_function_rows(compare_res: dict) -> list[dict]:
    """Строки листа «Служебные слова и аббревиатуры» (T4, отдельный слой)."""
    rows: list[dict] = []
    for item in compare_res.get("function_words") or []:
        if not isinstance(item, dict):
            continue
        lemma = _clean_text(item.get("lemma"))
        if _is_noise_report_lemma(lemma):
            continue
        rows.append({
            "lemma": lemma,
            "kind": item.get("kind") or "",
            "freq_a": item.get("freq_a", 0),
            "freq_b": item.get("freq_b", 0),
            "word_forms_a": ", ".join(_clean_forms(item.get("word_forms_a"))),
            "word_forms_b": ", ".join(_clean_forms(item.get("word_forms_b"))),
            "contexts_a": " | ".join(_clean_contexts(item.get("contexts_a"))),
            "contexts_b": " | ".join(_clean_contexts(item.get("contexts_b"))),
        })
    return rows


def _comparison_summary_rows(compare_res: dict, llm_items) -> list[dict]:
    """Строки листа «Сводка»: метаданные документов и актуальные счётчики."""
    doc_a = compare_res.get("doc_a") or {}
    doc_b = compare_res.get("doc_b") or {}
    pairs_rows = _comparison_pairs_rows(compare_res, llm_items)
    exact_rows = _comparison_exact_rows(compare_res)
    function_rows = _comparison_function_rows(compare_res)
    ortho_rows = _comparison_ortho_rows(compare_res)
    regional_rows = _comparison_regional_rows(compare_res, llm_items)
    # Счётчик регионализмов не включает ведомственный слой (departmental_term),
    # иначе ведомственные метрики завышают число регионализмов.
    regional_a = sum(
        1 for row in regional_rows
        if row.get("side") == "A" and row.get("layer") != LAYER_DEPARTMENTAL
    )
    regional_b = sum(
        1 for row in regional_rows
        if row.get("side") == "B" and row.get("layer") != LAYER_DEPARTMENTAL
    )
    regional_total = sum(
        1 for row in regional_rows if row.get("layer") != LAYER_DEPARTMENTAL
    )
    lexical_total = sum(
        1 for row in regional_rows if row.get("layer") == LAYER_LEXICAL
    )
    legal_total = sum(
        1 for row in regional_rows if row.get("layer") == LAYER_LEGAL
    )
    departmental_total = sum(
        1 for row in regional_rows if row.get("layer") == LAYER_DEPARTMENTAL
    )
    sem_candidates = compare_res.get("semantic_candidates") or {}
    overflow_total = len(sem_candidates.get("distinctive_overflow_a") or []) + len(
        sem_candidates.get("distinctive_overflow_b") or []
    )
    rows = [
        ("Файл A", doc_a.get("filename") or ""),
        ("Страна A", doc_a.get("country") or ""),
        ("Код A", doc_a.get("external_code") or ""),
        ("Файл B", doc_b.get("filename") or ""),
        ("Страна B", doc_b.get("country") or ""),
        ("Код B", doc_b.get("external_code") or ""),
        ("Общих лемм", int(compare_res.get("shared_total") or 0)),
        ("Уникальных лемм A", int(compare_res.get("unique_a_total") or 0)),
        ("Уникальных лемм B", int(compare_res.get("unique_b_total") or 0)),
        ("Кандидатов сверх окна (overflow)", overflow_total),
        ("Пар A ↔ B", len(pairs_rows)),
        ("Общих терминов (EXACT_MATCH)", len(exact_rows)),
        ("Служебных слов/аббревиатур", len(function_rows)),
        ("Орфографических пар (ß ↔ ss)", len(ortho_rows)),
        ("Регионализмов A", regional_a),
        ("Регионализмов B", regional_b),
        ("Регионализмов всего", regional_total),
        ("Лексических регионализмов", lexical_total),
        ("Правовых/институциональных реалий", legal_total),
        ("Ведомственных терминов (слой)", departmental_total),
    ]
    return [{"Показатель": name, "Значение": value} for name, value in rows]


def _comparison_pairs_rows(compare_res: dict, llm_items) -> list[dict]:
    """Строки листа «Найденные пары»: только пары A <-> B с обеими сторонами.

    Если llm_items переданы — подтверждённые LLM-пары (kind == lexical_pair и
    обе леммы непустые). Иначе — детерминированные словарные пары из
    semantic_candidates.llm_pool (опциональный слой БД).
    """
    rows: list[dict] = []
    if llm_items is not None:
        pairs, _ = _split_llm_items(llm_items)
        for item in pairs:
            lemma_a = _clean_text(item.get("lemma_a"))
            lemma_b = _clean_text(item.get("lemma_b"))
            if not lemma_a or not lemma_b:
                continue  # в паре обязательны обе стороны
            rows.append({
                "lemma_a": lemma_a,
                "lemma_b": lemma_b,
                "relation_type": item.get("relation_type") or "",
                "concept": _clean_text(item.get("concept")),
                "meaning": _clean_text(item.get("meaning")),
                "confidence": item.get("confidence", ""),
                "comment": _clean_text(item.get("comment")),
                "context_a": _clean_text(item.get("context_a")),
                "context_b": _clean_text(item.get("context_b")),
            })
        return rows

    sem = compare_res.get("semantic_candidates") or {}
    for item in sem.get("llm_pool") or []:
        if not isinstance(item, dict):
            continue
        kind = (item.get("kind") or "").strip()
        if kind == "rare_probe":
            word_a = item.get("word") or ""
            word_b = item.get("nearest_in_a") or ""
        else:
            word_a = item.get("word_a") or ""
            word_b = item.get("word_b") or ""
        lemma_a = _clean_text(word_a)
        lemma_b = _clean_text(word_b)
        if not lemma_a or not lemma_b:
            continue
        rows.append({
            "lemma_a": lemma_a,
            "lemma_b": lemma_b,
            "relation_type": "dictionary_equivalent",
            "concept": _clean_text(item.get("concept")),
            "meaning": _clean_text(item.get("meaning")),
            "confidence": item.get("confidence", ""),
            "comment": _clean_text(item.get("comment")),
            "context_a": _clean_text(item.get("context_a") or item.get("context")),
            "context_b": _clean_text(item.get("context_b")),
        })
    return rows


def _comparison_ortho_rows(compare_res: dict) -> list[dict]:
    """Строки листа «Орфография»: детерминированные пары ß <-> ss."""
    sem = compare_res.get("semantic_candidates") or {}
    rows: list[dict] = []
    for item in sem.get("orthographic") or []:
        if not isinstance(item, dict):
            continue
        word_a = _clean_text(item.get("word_a"))
        word_b = _clean_text(item.get("word_b"))
        if not word_a or not word_b:
            continue
        rows.append({
            "word_a": word_a,
            "word_b": word_b,
            "confidence": item.get("confidence") or "ORTHOGRAPHIC",
        })
    return rows


def _comparison_regional_rows(compare_res: dict, llm_items) -> list[dict]:
    """Объединённый без дублей список регионализмов (LLM + словарный слой БД)."""
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def _add(side: str, country: str, lemma: str, meaning: str,
             confidence, contexts: list[str]) -> None:
        if side not in ("A", "B") or not lemma or _is_noise_report_lemma(lemma):
            return
        key = (side, lemma.lower())
        if key in seen:
            return
        seen.add(key)
        rows.append({
            "side": side,
            "country": country or "",
            "lemma": lemma,
            "meaning": meaning,
            "confidence": confidence,
            "contexts": " | ".join(_clean_contexts(contexts)),
            "layer": classify_regional_layer(lemma, meaning),
        })

    # 1) LLM-регионализмы (приоритет)
    if llm_items is not None:
        _, regional_items = _split_llm_items(llm_items)
        for item in regional_items:
            side = str(item.get("side") or "").strip().upper()
            if side not in ("A", "B"):
                side = "A" if _clean_text(item.get("lemma_a")) else "B"
            lemma = _clean_text(
                item.get("lemma") or item.get("lemma_a") or item.get("lemma_b")
            )
            contexts: list[str] = []
            if item.get("context"):
                contexts.append(item.get("context"))
            if side == "A" and item.get("context_a"):
                contexts.append(item.get("context_a"))
            if side == "B" and item.get("context_b"):
                contexts.append(item.get("context_b"))
            _add(
                side,
                str(item.get("country") or "").strip().upper(),
                lemma,
                _clean_text(item.get("meaning")),
                item.get("confidence", ""),
                contexts,
            )

    # 2) Опциональный словарный слой БД (unique_*_regional)
    for side, key in (("A", "unique_a_regional"), ("B", "unique_b_regional")):
        for item in compare_res.get(key) or []:
            if not isinstance(item, dict):
                continue
            _add(
                side,
                item.get("region") or "",
                _clean_text(item.get("lemma")),
                _clean_text(item.get("meaning")),
                "dictionary",
                list(item.get("contexts") or []),
            )
    return rows



def _comparison_filtered_rows(compare_res: dict) -> list[dict]:
    """Отклонённые детерминированным фильтром / верификатором элементы.

    Отдельно от QA_Rejects (аудит grounding/привязки к источнику): сюда попадают
    пары/регионализмы, которые модель предложила, но которые отсеяны либо
    детерминированным фильтром (домен/гео), либо верификатором (verified=false).
    """
    rows: list[dict] = []
    for item in compare_res.get("verification_rejected") or []:
        if not isinstance(item, dict):
            continue
        rows.append({
            "type": item.get("type") or "pair",
            "lemma_a": _clean_text(item.get("lemma_a")),
            "lemma_b": _clean_text(item.get("lemma_b")),
            "lemma": _clean_text(item.get("lemma")),
            "relation_type": _clean_text(item.get("relation_type")),
            "country": _clean_text(item.get("country")),
            "meaning": _clean_text(item.get("meaning")),
            "comment": _clean_text(item.get("comment")),
        })
    return rows


def _comparison_divergence_rows(compare_res: dict) -> list[dict]:
    """Односторонние «перепредставленные» общие слова (частотное расхождение)."""
    rows: list[dict] = []
    for side, key in (
        ("A", "frequency_divergence_a"),
        ("B", "frequency_divergence_b"),
    ):
        for item in compare_res.get(key) or []:
            if not isinstance(item, dict):
                continue
            lemma = _clean_text(item.get("lemma"))
            if _is_noise_report_lemma(lemma):
                continue
            rows.append({
                "side": side,
                "lemma": lemma,
                "pos": _clean_text(item.get("pos")),
                "freq_own": item.get("freq_own", 0),
                "freq_other": item.get("freq_other", 0),
                "ratio": item.get("ratio", ""),
            })
    return rows


def _comparison_qa_reject_rows(compare_res: dict, llm_items) -> list[dict]:
    """Лист «QA_Rejects»: отбракованные/спорные элементы с причиной (T7).

    Обычный шум-пунктуация сюда не пишется (он уже отсеян из чистых листов);
    фиксируются: спорные матчи LLM (region_review), отклонённые kind=other,
    неполные пары и битые токены (управляющие символы/ZWSP).
    """
    rows: list[dict] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(source: str, lemma: str, reason: str, detail: str = "") -> None:
        key = (source, (lemma or "").lower(), reason)
        if key in seen:
            return
        seen.add(key)
        rows.append({
            "source": source,
            "lemma": _clean_text(lemma),
            "reason": reason,
            "detail": _clean_text(detail),
        })

    raw_items: list = []
    if isinstance(llm_items, dict):
        raw_items = list(llm_items.get("pairs") or []) + list(
            llm_items.get("regionalisms") or []
        )
    elif llm_items:
        raw_items = list(llm_items)
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        lemma = (
            item.get("lemma") or item.get("lemma_a") or item.get("lemma_b") or ""
        )
        review = _clean_text(item.get("region_review"))
        if review:
            _add("llm", str(lemma), "спорный матч: требует проверки региона", review)
        kind = (item.get("kind") or "").strip()
        if kind == "other":
            _add("llm", str(lemma), "LLM отклонил (kind=other)")
        elif kind == "lexical_pair" and (
            not _clean_text(item.get("lemma_a"))
            or not _clean_text(item.get("lemma_b"))
        ):
            _add("llm", str(lemma), "неполная пара (одна сторона пуста)")

    for key in ("shared_vocabulary", "exact_matches",
                "unique_a_sample", "unique_b_sample"):
        for item in compare_res.get(key) or []:
            if not isinstance(item, dict):
                continue
            lemma = item.get("lemma")
            if lemma and _BROKEN_TOKEN_RE.search(str(lemma)):
                _add(key, str(lemma), "битый токен: управляющий символ/ZWSP")
    return rows


def _comparison_vocabulary_rows(compare_res: dict) -> list[dict]:
    """Строки листа «Общая и уникальная лексика»: shared_vocabulary + сэмплы.

    Чисто пунктуационные/символьные токены (§, •, --- и т.п. без букв и цифр)
    отбрасываются: в отчёте они только шумят.
    """
    rows: list[dict] = []
    for item in compare_res.get("shared_vocabulary") or []:
        if not isinstance(item, dict):
            continue
        lemma = _clean_text(item.get("lemma"))
        if _is_noise_report_lemma(lemma):
            continue
        forms = _clean_forms(
            list(item.get("word_forms_a") or []) + list(item.get("word_forms_b") or [])
        )
        rows.append({
            "type": "shared",
            "lemma": lemma,
            "word_forms": ", ".join(forms),
            "freq_a": item.get("freq_a", 0),
            "freq_b": item.get("freq_b", 0),
        })
    for vocab_type, key in (("unique_A", "unique_a_sample"), ("unique_B", "unique_b_sample")):
        for item in compare_res.get(key) or []:
            if not isinstance(item, dict):
                continue
            lemma = _clean_text(item.get("lemma"))
            if _is_noise_report_lemma(lemma):
                continue
            freq = item.get("freq", 0)
            rows.append({
                "type": vocab_type,
                "lemma": lemma,
                "word_forms": ", ".join(_clean_forms(item.get("word_forms"))),
                "freq_a": freq if vocab_type == "unique_A" else 0,
                "freq_b": freq if vocab_type == "unique_B" else 0,
            })
    return rows


_SELFCHECK_LABEL = "Самопроверка"


def _selfcheck_status(mismatches: list[str]) -> str:
    """Итог самопроверки: 'OK' либо перечисление расхождений (T11)."""
    return "OK" if not mismatches else "ОШИБКИ: " + "; ".join(mismatches)


def _selfcheck_mismatches(summary_rows: list[dict], expected: dict) -> list[str]:
    """Расхождения «Сводка vs фактические строки листов» (T11)."""
    summary_map = {row.get("Показатель"): row.get("Значение") for row in summary_rows}
    return [
        f"{name}: сводка={summary_map.get(name)!r} != лист={count!r}"
        for name, count in expected.items()
        if summary_map.get(name) != count
    ]


def _missing_source_rows(pairs_rows: list[dict], regional_rows: list[dict]) -> list[dict]:
    """Пары/регионализмы без привязки к источнику (нет цитаты) -> QA (T11)."""
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def _add(kind: str, lemma: str) -> None:
        key = (kind, (lemma or "").lower())
        if key in seen or not lemma:
            return
        seen.add(key)
        rows.append({
            "source": kind,
            "lemma": _clean_text(lemma),
            "reason": "нет привязки к источнику (контекст/цитата)",
            "detail": "",
        })

    for row in pairs_rows or []:
        if row.get("context_a") or row.get("context_b"):
            continue
        lemma = f"{row.get('lemma_a') or ''}/{row.get('lemma_b') or ''}".strip("/")
        _add("pair", lemma)
    for row in regional_rows or []:
        if row.get("contexts"):
            continue
        _add("regional", row.get("lemma") or "")
    return rows


def export_comparison_xlsx(compare_res: dict, llm_items=None) -> bytes:
    """Книга XLSX по результату compare_documents() (отчёт сравнения документов).

    Листы (соответствуют UI):
    1) «Сводка» — метаданные A/B и счётчики: пары A<->B, орфография, регионализмы;
    2) «Найденные пары» — только пары A<->B (обе стороны заполнены) + контексты;
    3) «Орфография» — детерминированные пары ß<->ss (вне LLM);
    4) «Регионализмы» — без дублей: LLM + опциональный словарный слой БД;
    5) «Общая и уникальная лексика» — без безбуквенного шума;
    6) «Общие термины (EXACT_MATCH)» — одинаковые леммы обоих документов;
    7) «Служебные слова и аббревиатуры» — отдельный слой (T4);
    8) «QA_Rejects» — отбракованные/спорные элементы с причиной (T7).

    llm_items может быть списком элементов (kind lexical_pair/regional_word)
    либо словарём {"pairs": [...], "regionalisms": [...]}.
    Пустые списки не роняют экспорт: лист создаётся с одними заголовками.
    """
    compare_res = compare_res or {}
    pairs_rows = _comparison_pairs_rows(compare_res, llm_items)
    exact_rows = _comparison_exact_rows(compare_res)
    ortho_rows = _comparison_ortho_rows(compare_res)
    regional_rows = _comparison_regional_rows(compare_res, llm_items)
    vocab_rows = _comparison_vocabulary_rows(compare_res)
    function_rows = _comparison_function_rows(compare_res)
    qa_rows = _comparison_qa_reject_rows(compare_res, llm_items)
    filtered_rows = _comparison_filtered_rows(compare_res)
    divergence_rows = _comparison_divergence_rows(compare_res)

    # T11: пары/регионализмы без цитаты-контекста уходят в QA_Rejects.
    unbound_rows = _missing_source_rows(pairs_rows, regional_rows)
    if unbound_rows:
        qa_rows = list(qa_rows) + unbound_rows

    # T11: самопроверка счётчиков «Сводки» против фактических строк листов.
    summary_rows = list(_comparison_summary_rows(compare_res, llm_items))
    summary_rows.append(
        {"Показатель": "Без привязки к источнику (QA)",
         "Значение": len(unbound_rows)}
    )
    regional_nondept = sum(
        1 for row in regional_rows if row.get("layer") != LAYER_DEPARTMENTAL
    )
    mismatches = _selfcheck_mismatches(summary_rows, {
        "Пар A ↔ B": len(pairs_rows),
        "Общих терминов (EXACT_MATCH)": len(exact_rows),
        "Орфографических пар (ß ↔ ss)": len(ortho_rows),
        "Служебных слов/аббревиатур": len(function_rows),
        "Регионализмов всего": regional_nondept,
        "Без привязки к источнику (QA)": len(unbound_rows),
    })
    summary_rows.append(
        {"Показатель": _SELFCHECK_LABEL, "Значение": _selfcheck_status(mismatches)}
    )

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        pd.DataFrame(
            summary_rows, columns=["Показатель", "Значение"],
        ).to_excel(writer, sheet_name="Сводка", index=False)
        pd.DataFrame(
            pairs_rows, columns=_COMPARE_LLM_PAIR_COLUMNS,
        ).to_excel(writer, sheet_name="Найденные пары", index=False)
        pd.DataFrame(
            ortho_rows, columns=_COMPARE_ORTHO_COLUMNS,
        ).to_excel(writer, sheet_name="Орфография", index=False)
        pd.DataFrame(
            regional_rows, columns=_COMPARE_REGIONAL_COLUMNS,
        ).to_excel(writer, sheet_name="Регионализмы", index=False)
        pd.DataFrame(
            vocab_rows, columns=_COMPARE_VOCABULARY_COLUMNS,
        ).to_excel(writer, sheet_name="Общая и уникальная лексика", index=False)
        pd.DataFrame(
            exact_rows, columns=_COMPARE_EXACT_COLUMNS,
        ).to_excel(writer, sheet_name="Общие термины (EXACT_MATCH)", index=False)
        pd.DataFrame(
            function_rows, columns=_COMPARE_FUNCTION_COLUMNS,
        ).to_excel(writer, sheet_name="Служебные слова и аббревиатуры", index=False)
        pd.DataFrame(
            qa_rows, columns=_COMPARE_QA_COLUMNS,
        ).to_excel(writer, sheet_name="QA_Rejects", index=False)
        pd.DataFrame(
            filtered_rows, columns=_COMPARE_FILTERED_COLUMNS,
        ).to_excel(writer, sheet_name="Filtered_Pairs", index=False)
        pd.DataFrame(
            divergence_rows, columns=_COMPARE_DIVERGENCE_COLUMNS,
        ).to_excel(writer, sheet_name="Частотное расхождение", index=False)

    return buffer.getvalue()


# --- Экспорт тройного сравнения DE/CH/AT (T9) -------------------------------

def _triple_summary_rows(triple_res: dict) -> list[dict]:
    """Строки листа «Сводка» тройного сравнения: варианты, объём, пороги."""
    rows: list[tuple[str, object]] = []
    variants = triple_res.get("variants") or {}
    for code in ("DE", "CH", "AT"):
        info = variants.get(code)
        if not info:
            rows.append((f"{code}: документ", "не задан"))
            continue
        rows.append((f"{code}: файл", info.get("filename") or ""))
        rows.append((f"{code}: код", info.get("external_code") or ""))
        rows.append((f"{code}: лемм", info.get("lemmas", 0)))
        rows.append((f"{code}: токенов", info.get("tokens", 0)))
        rows.append((f"{code}: предложений", info.get("sentences", 0)))
        rows.append((f"{code}: страниц", info.get("pages", 0)))
    for name, value in (triple_res.get("thresholds") or {}).items():
        rows.append((f"Порог: {name}", value))
    matrix = triple_res.get("matrix") or []
    rows.append(("Строк матрицы", int(triple_res.get("matrix_total") or len(matrix))))
    for rel, count in (triple_res.get("matrix_by_relation_type") or {}).items():
        rows.append((f"Тип связи: {rel}", count))
    for name, count in (triple_res.get("vocabulary_counts") or {}).items():
        rows.append((f"Лексика: {name}", count))
    return [{"Показатель": name, "Значение": value} for name, value in rows]


def _triple_matrix_rows(triple_res: dict) -> list[dict]:
    """Строки листа «Матрица соответствий»: DE/CH/AT + тип связи + слой."""
    from src.query.compare_triple import TRIPLE_MATRIX_COLUMNS

    rows: list[dict] = []
    for item in triple_res.get("matrix") or []:
        if not isinstance(item, dict):
            continue
        row = {col: item.get(col, "") for col in TRIPLE_MATRIX_COLUMNS}
        for text_col in ("concept", "de_word", "ch_word", "at_word"):
            row[text_col] = _clean_text(row.get(text_col))
        rows.append(row)
    return rows


def _triple_vocab_rows(triple_res: dict) -> list[dict]:
    """Строки листа «Общая и уникальная лексика» (3 корпуса, T10)."""
    rows: list[dict] = []
    for group, lemmas in (triple_res.get("vocabulary") or {}).items():
        for lemma in lemmas or []:
            rows.append({"group": group, "lemma": _clean_text(lemma)})
    return rows


def export_triple_xlsx(triple_res: dict) -> bytes:
    """Книга XLSX по результату compare_documents_triple (T9/T10).

    Листы: «Сводка» (варианты DE/CH/AT, объём корпуса, пороги, счётчики),
    «Матрица соответствий» (DE/CH/AT, тип связи, слой) и
    «Общая и уникальная лексика» (корзины shared_*/unique_* по 3 корпусам).
    """
    from src.query.compare_triple import TRIPLE_MATRIX_COLUMNS

    triple_res = triple_res or {}
    matrix_rows = _triple_matrix_rows(triple_res)
    vocab_rows = _triple_vocab_rows(triple_res)
    summary_rows = list(_triple_summary_rows(triple_res))

    # T11: строки без привязки (ни один вариант не присутствует) + самопроверка.
    unbound = sum(
        1 for row in matrix_rows
        if not (row.get("present_de") or row.get("present_ch") or row.get("present_at"))
    )
    summary_rows.append(
        {"Показатель": "Строк без привязки (нет варианта)", "Значение": unbound}
    )
    mismatches = _selfcheck_mismatches(summary_rows, {
        "Строк матрицы": len(matrix_rows),
        "Строк без привязки (нет варианта)": unbound,
    })
    summary_rows.append(
        {"Показатель": _SELFCHECK_LABEL, "Значение": _selfcheck_status(mismatches)}
    )

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        pd.DataFrame(
            summary_rows, columns=["Показатель", "Значение"],
        ).to_excel(writer, sheet_name="Сводка", index=False)
        pd.DataFrame(
            matrix_rows, columns=TRIPLE_MATRIX_COLUMNS,
        ).to_excel(writer, sheet_name="Матрица соответствий", index=False)
        pd.DataFrame(
            vocab_rows, columns=["group", "lemma"],
        ).to_excel(writer, sheet_name="Общая и уникальная лексика", index=False)
    return buffer.getvalue()
