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
    """Исходные словоформы без мягких переносов; чисто символьные формы отброшены."""
    cleaned: list[str] = []
    for form in forms or []:
        text = _clean_text(form)
        if text and _has_word_char(text) and text not in cleaned:
            cleaned.append(text)
    return cleaned


# Колонки листа «Найденные пары»: подтверждённые LLM-пары либо пул кандидатов.
_COMPARE_LLM_PAIR_COLUMNS = [
    "lemma_a", "lemma_b", "kind", "concept", "country", "meaning",
    "confidence", "comment",
]
_COMPARE_POOL_PAIR_COLUMNS = [
    "word_a", "word_b", "confidence", "cos", "source", "context_a", "context_b",
]
_COMPARE_REGIONAL_COLUMNS = [
    "side", "lemma", "word_forms", "region", "meaning", "contexts",
]
_COMPARE_VOCABULARY_COLUMNS = [
    "type", "lemma", "word_forms", "freq_a", "freq_b",
]


def _comparison_summary_rows(
    compare_res: dict, llm_items: list[dict] | None,
) -> list[dict]:
    """Строки листа «Сводка»: метаданные документов и счётчики отчёта."""
    doc_a = compare_res.get("doc_a") or {}
    doc_b = compare_res.get("doc_b") or {}
    regional_a = len(compare_res.get("unique_a_regional") or [])
    regional_b = len(compare_res.get("unique_b_regional") or [])
    confirmed_pairs = sum(
        1
        for item in (llm_items or [])
        if isinstance(item, dict)
        and (item.get("kind") or "").strip() != "other"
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
        ("Регионализмов A", regional_a),
        ("Регионализмов B", regional_b),
        ("Регионализмов всего", regional_a + regional_b),
        ("Подтверждённых LLM-пар", confirmed_pairs),
    ]
    return [{"Показатель": name, "Значение": value} for name, value in rows]


def _comparison_pairs_rows(
    compare_res: dict, llm_items: list[dict] | None,
) -> list[dict]:
    """Строки листа «Найденные пары».

    Если llm_items переданы — подтверждённые LLM пары (kind != "other").
    Иначе — кандидаты из semantic_candidates.llm_pool (vector_pair/rare_probe).
    """
    if llm_items is not None:
        return [
            {
                "lemma_a": item.get("lemma_a") or "",
                "lemma_b": item.get("lemma_b") or "",
                "kind": item.get("kind") or "",
                "concept": item.get("concept") or "",
                "country": item.get("country") or "",
                "meaning": item.get("meaning") or "",
                "confidence": item.get("confidence", ""),
                "comment": item.get("comment") or "",
            }
            for item in llm_items
            if isinstance(item, dict)
            and (item.get("kind") or "").strip() != "other"
        ]

    sem = compare_res.get("semantic_candidates") or {}
    rows: list[dict] = []
    for item in sem.get("llm_pool") or []:
        if not isinstance(item, dict):
            continue
        kind = (item.get("kind") or "").strip()
        if kind == "rare_probe":
            # Как в build_candidate_payload: word -> word_a, nearest_in_a -> word_b
            word_a = item.get("word") or ""
            word_b = item.get("nearest_in_a") or ""
        else:
            word_a = item.get("word_a") or ""
            word_b = item.get("word_b") or ""
        rows.append({
            "word_a": word_a,
            "word_b": word_b,
            "confidence": item.get("confidence", ""),
            "cos": item.get("cos", ""),
            "source": item.get("source") or kind,
            "context_a": _clean_text(item.get("context_a") or item.get("context") or ""),
            "context_b": _clean_text(item.get("context_b") or ""),
        })
    return rows


def _comparison_regional_rows(compare_res: dict) -> list[dict]:
    """Строки листа «Регионализмы»: unique_a_regional + unique_b_regional."""
    rows: list[dict] = []
    for side, key in (("A", "unique_a_regional"), ("B", "unique_b_regional")):
        for item in compare_res.get(key) or []:
            if not isinstance(item, dict):
                continue
            rows.append({
                "side": side,
                "lemma": _clean_text(item.get("lemma")),
                "word_forms": ", ".join(_clean_forms(item.get("word_forms"))),
                "region": item.get("region") or "",
                "meaning": _clean_text(item.get("meaning")),
                "contexts": " | ".join(_clean_contexts(item.get("contexts"))),
            })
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
        if not _has_word_char(lemma):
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
            if not _has_word_char(lemma):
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


def export_comparison_xlsx(compare_res: dict, llm_items: list[dict] | None = None) -> bytes:
    """Книга XLSX по результату compare_documents() (отчёт сравнения документов).

    Листы:
    1) «Сводка» — метаданные документов A/B, число общих/уникальных лемм,
       найденных регионализмов и подтверждённых LLM-пар;
    2) «Найденные пары» — подтверждённые LLM-пары (если llm_items переданы,
       kind != "other") либо кандидаты semantic_candidates.llm_pool;
    3) «Регионализмы» — unique_a_regional + unique_b_regional (side = A/B);
    4) «Общая и уникальная лексика» — shared_vocabulary + сэмплы уникальной.

    Пустые списки не роняют экспорт: лист создаётся с одними заголовками.
    """
    compare_res = compare_res or {}
    buffer = io.BytesIO()

    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        pd.DataFrame(
            _comparison_summary_rows(compare_res, llm_items),
            columns=["Показатель", "Значение"],
        ).to_excel(writer, sheet_name="Сводка", index=False)

        pair_columns = (
            _COMPARE_LLM_PAIR_COLUMNS if llm_items is not None
            else _COMPARE_POOL_PAIR_COLUMNS
        )
        pd.DataFrame(
            _comparison_pairs_rows(compare_res, llm_items),
            columns=pair_columns,
        ).to_excel(writer, sheet_name="Найденные пары", index=False)

        pd.DataFrame(
            _comparison_regional_rows(compare_res),
            columns=_COMPARE_REGIONAL_COLUMNS,
        ).to_excel(writer, sheet_name="Регионализмы", index=False)

        pd.DataFrame(
            _comparison_vocabulary_rows(compare_res),
            columns=_COMPARE_VOCABULARY_COLUMNS,
        ).to_excel(writer, sheet_name="Общая и уникальная лексика", index=False)

    return buffer.getvalue()
