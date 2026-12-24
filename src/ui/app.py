"""Streamlit-интерфейс Lingva-Analyze (Спринт 4).

Один понятный интерфейс из 4 вкладок поверх готового бэкенда:
1) «Сравнение» — сравнение двух документов, LLM-верификация пар, XLSX-отчёт;
2) «Документы» — загрузка, удаление, KWIC-поиск и качественный LLM-анализ;
3) «Матрица (P1–P9)» — прогон параметров, статистика, контексты, выгрузки;
4) «Словари и LLM» — настройки провайдера и ручное ведение словарей.

Все обращения к БД идут строго через `with SessionLocal() as db:`.
"""

import html
import io
import json
import os
import re
import sys
import time

import pandas as pd
import streamlit as st
from sqlalchemy import func, or_
from sqlalchemy.exc import IntegrityError

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.analysis import settings as llm_settings
from src.analysis.compare_llm import (
    REGION_REVIEW_FLAG,
    build_discovery_payload,
    region_review_reason,
    run_llm_compare,
    save_verified_compare_items,
)
from src.analysis.context import get_contexts_for_lemma
from src.analysis.llm import analyze_document_qualitative
from src.analysis.semantic import disambiguate_pending, pending_hits
from src.db.crud import update_document_metadata
from src.db.models import (
    Base,
    Document,
    Hit,
    LexicalPair,
    QueryParameter,
    RegionalWord,
    SemanticShift,
    Sentence,
)
from src.db.seed_dictionary import seed_data
from src.db.session import SessionLocal, engine
from src.query import engine as query_engine
from src.query.compare import compare_documents
from src.query.defaults import seed_defaults
from src.query.export import (
    export_comparison_xlsx,
    export_parameter_csv,
    export_workbook_xlsx,
)
from src.services.document_service import process_and_store_document

FILE_TYPES = ["txt", "pdf", "docx"]
COUNTRIES = ["DE", "AT", "CH"]
# Варианты страны в редакторе метаданных: пустое значение = «страна не указана».
COUNTRY_EDIT_OPTIONS = ["", *COUNTRIES]
CUSTOM_QUERY_TYPES = ["LEMMA_SET", "LEMMA_AND", "WORD_REGEX", "TEXT_REGEX"]
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
LLM_PAIR_COLUMNS = [
    "lemma_a", "lemma_b", "relation_type", "concept", "meaning", "confidence", "comment",
]
ORTHO_COLUMNS = ["word_a", "word_b", "confidence"]
REGIONAL_COLUMNS = ["side", "country", "lemma", "meaning", "confidence", "comment"]
HITS_HTML_LIMIT = 200

_FLASH_LEVELS = {
    "success": st.success,
    "error": st.error,
    "warning": st.warning,
    "info": st.info,
}

st.set_page_config(page_title="Lingva-Analyze", layout="wide")

# --- Инфраструктура: БД, флеш-сообщения, выбор документов ---


@st.cache_resource
def init_database() -> dict:
    """Схема БД + базовые справочники (выполняется один раз на процесс).

    Создаёт таблицы по metadata, сидирует пресеты матрицы (P1–P9, пары,
    омонимы) и при пустой таблице RegionalWord загружает словарь из CSV.
    """
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        counts = dict(seed_defaults(db))
        regional_words = db.query(RegionalWord).count()
    if regional_words == 0:
        seed_data()
        with SessionLocal() as db:
            regional_words = db.query(RegionalWord).count()
    counts["regional_words"] = regional_words
    return counts


def _flash(scope: str, message: str, level: str = "success") -> None:
    """Копит сообщение, которое переживёт st.rerun() и покажется в своей вкладке."""
    st.session_state.setdefault("_flash_messages", []).append(
        {"scope": scope, "level": level, "message": message}
    )


def _show_flash(scope: str) -> None:
    pending = st.session_state.get("_flash_messages") or []
    rest = []
    for item in pending:
        if item.get("scope") != scope:
            rest.append(item)
            continue
        _FLASH_LEVELS.get(item.get("level"), st.info)(item["message"])
    st.session_state["_flash_messages"] = rest


def _load_documents() -> list[dict]:
    """Документы корпуса с числом предложений (свежие сверху)."""
    with SessionLocal() as db:
        rows = (
            db.query(Document, func.count(Sentence.id))
            .outerjoin(Sentence, Sentence.document_id == Document.id)
            .group_by(Document.id)
            .order_by(Document.id.desc())
            .all()
        )
    return [
        {
            "id": doc.id,
            "filename": doc.filename,
            "country": doc.country,
            "external_code": doc.external_code,
            "doc_type": doc.doc_type,
            "created_at": (
                doc.created_at.strftime("%Y-%m-%d %H:%M") if doc.created_at else ""
            ),
            "sentences": int(sentences_count or 0),
        }
        for doc, sentences_count in rows
    ]


def _doc_label(doc: dict) -> str:
    parts = [f"{doc['id']}: {doc['filename']}"]
    if doc.get("country"):
        parts.append(f"[{doc['country']}]")
    if doc.get("external_code"):
        parts.append(f"[{doc['external_code']}]")
    return " ".join(parts)


def _document_select(
    container, label: str, docs: list[dict], key: str, default_index: int = 0
) -> int:
    """Selectbox по id документов; переживает удаление выбранного документа."""
    options = [doc["id"] for doc in docs]
    labels = {doc["id"]: _doc_label(doc) for doc in docs}
    if st.session_state.get(key) not in options:
        st.session_state.pop(key, None)
        st.session_state[key] = options[min(default_index, len(options) - 1)]
    return container.selectbox(
        label, options, format_func=lambda doc_id: labels[doc_id], key=key
    )


def _process_upload(
    uploaded,
    country: str | None = None,
    external_code: str | None = None,
    doc_type: str | None = None,
) -> dict | None:
    """Обрабатывает загруженный файл через DocumentService (парсинг → NLP → БД)."""
    try:
        with SessionLocal() as db:
            doc = process_and_store_document(
                db,
                io.BytesIO(uploaded.getvalue()),
                uploaded.name,
                country=country or None,
                external_code=external_code or None,
                doc_type=doc_type or None,
            )
            return {"id": doc.id, "filename": doc.filename}
    except Exception as exc:  # noqa: BLE001 - ошибку показываем пользователю
        st.error(f"Ошибка обработки файла «{uploaded.name}»: {exc}")
        return None


def _delete_document(doc_id: int) -> bool:
    """Удаляет документ вместе с hits, предложениями и лексическим индексом."""
    with SessionLocal() as db:
        doc = db.get(Document, doc_id)
        if doc is None:
            return False
        db.query(Hit).filter(Hit.document_id == doc_id).delete(synchronize_session=False)
        db.delete(doc)  # sentences и lexical_index удаляются каскадом ORM
        db.commit()
    return True


def _update_document_metadata(
    doc_id: int,
    country: str | None,
    external_code: str | None,
) -> dict | None:
    """Сохраняет метаданные документа (страна, код) через CRUD-слой.

    Возвращает {'id', 'filename', 'country', 'external_code'} обновлённой
    записи или None, если документ уже удалён. Ошибки (ValueError по стране,
    IntegrityError по занятому коду) пробрасываются в UI-форму.
    """
    with SessionLocal() as db:
        doc = update_document_metadata(
            db, doc_id, country=country, external_code=external_code
        )
        if doc is None:
            return None
        return {
            "id": doc.id,
            "filename": doc.filename,
            "country": doc.country,
            "external_code": doc.external_code,
        }


def _invalidate_documents_cache() -> None:
    """Сбрасывает UI-кэш, зависящий от метаданных документов.

    Сам список документов (_load_documents) читается из БД на каждом rerun и
    не кэшируется st.cache_data, а вот результат сравнения в session_state
    помнит страну/код на момент запуска: после правки метаданных его нужно
    выкинуть, иначе в «Сравнении» останется старый AT.
    """
    for key in ("compare_res", "compare_llm_items", "compare_llm_used"):
        st.session_state.pop(key, None)


def _highlight_html(text: str, tokens) -> str:
    """Экранирует текст и оборачивает найденные словоформы/маркеры в <mark>."""
    safe = html.escape(text or "")
    needles = sorted(
        {str(t).strip() for t in (tokens or []) if str(t or "").strip()},
        key=len,
        reverse=True,
    )
    if not needles:
        return safe
    pattern = "|".join(re.escape(html.escape(needle)) for needle in needles)
    try:
        return re.sub(
            pattern,
            lambda match: f"<mark>{match.group(0)}</mark>",
            safe,
            flags=re.IGNORECASE,
        )
    except re.error:
        return safe


def _hits_html_table(rows: list[dict]) -> str:
    """HTML-таблица попаданий с подсветкой словоформы и маркера в предложении."""
    style = (
        "<style>"
        ".lingva-hits{border-collapse:collapse;width:100%;font-size:0.9rem;}"
        ".lingva-hits th,.lingva-hits td{border:1px solid rgba(128,128,128,0.35);"
        "padding:4px 6px;vertical-align:top;}"
        ".lingva-hits mark{background:#ffd54f;color:#000;padding:0 1px;}"
        "</style>"
    )
    head = (
        "<tr><th>Документ</th><th>Код</th><th>Страна</th>"
        "<th>Маркер</th><th>Форма</th><th>Предложение</th></tr>"
    )
    body = []
    for row in rows:
        word_form = row.get("word_form") or ""
        marker = row.get("marker") or ""
        sentence = _highlight_html(row.get("sentence") or "", [word_form, marker])
        body.append(
            "<tr>"
            f"<td>{html.escape(row.get('document') or '')}</td>"
            f"<td>{html.escape(row.get('code') or '')}</td>"
            f"<td>{html.escape(row.get('country') or '')}</td>"
            f"<td>{html.escape(marker)}</td>"
            f"<td>{html.escape(word_form)}</td>"
            f"<td>{sentence}</td>"
            "</tr>"
        )
    return (
        f"{style}<table class='lingva-hits'>"
        f"<thead>{head}</thead><tbody>{''.join(body)}</tbody></table>"
    )


# --- Вкладка 1: «Сравнение» ---

# Подписи этапов сравнения для индикатора прогресса (stage -> текст).
_COMPARE_STAGE_LABELS = {
    "index": "загрузка индекса лексики",
    "dictionary": "подготовка словаря регионализмов",
    "shared_vocabulary": "сбор общей лексики",
    "regional": "поиск регионализмов в уникальной лексике",
    "semantic": "подготовка семантических кандидатов",
    "semantic_prepare": "контексты кандидатов",
    "embed_words_a": "векторный скоринг лемм документа A",
    "embed_words_b": "векторный скоринг лемм документа B",
    "embed_contexts_a": "векторный скоринг контекстов документа A",
    "embed_contexts_b": "векторный скоринг контекстов документа B",
    "samples": "примеры уникальной лексики",
}


class _CompareProgress:
    """Прогресс сравнения: стадия, секундомер и грубая оценка остатка (ETA).

    Вызывается из compare_documents как progress(stage, done, total).
    """

    def __init__(self, bar, status) -> None:
        self._bar = bar
        self._status = status
        self._started = time.monotonic()
        self._stage = ""
        self._stage_started = self._started
        self._done = 0
        self._total = 0

    def __call__(self, stage: str, done: int, total: int) -> None:
        now = time.monotonic()
        if stage != self._stage:
            self._stage = stage
            self._stage_started = now
        self._done, self._total = int(done), int(total)
        elapsed = now - self._started
        eta = elapsed + self._stage_remaining(now)
        fraction = self._done / self._total if self._total > 0 else 0.0
        self._bar.progress(min(max(fraction, 0.0), 1.0))
        label = _COMPARE_STAGE_LABELS.get(stage, stage)
        self._status.markdown(
            f"⏳ **{label}** — {self._done}/{self._total} · "
            f"прошло {elapsed:.0f}s / ~{eta:.0f}s"
        )

    def _stage_remaining(self, now: float) -> float:
        """Остаток текущей стадии по её фактической скорости (0.0 без данных)."""
        stage_elapsed = now - self._stage_started
        if self._done <= 0 or self._total <= 0 or stage_elapsed <= 0:
            return 0.0
        rate = self._done / stage_elapsed
        if rate <= 0:
            return 0.0
        return max(0.0, (self._total - self._done) / rate)


# bge-m3 больше не используется в сравнении: пары ищутся словарь-независимым
# контуром Discovery (LLM) + детерминированные ß/ss-пары. Чекбокс быстрого
# режима удалён как мёртвый контрол.



def _render_quick_upload() -> None:
    """Сворачиваемая форма быстрой загрузки двух файлов прямо на вкладке сравнения."""
    with st.expander("Быстро загрузить 2 файла", expanded=False):
        with st.form("compare_quick_upload"):
            col_a, col_b = st.columns(2)
            file_a = col_a.file_uploader(
                "Файл A (txt / pdf / docx)", type=FILE_TYPES, key="compare_quick_file_a"
            )
            country_a = col_a.selectbox(
                "Страна A", COUNTRIES, key="compare_quick_country_a"
            )
            file_b = col_b.file_uploader(
                "Файл B (txt / pdf / docx)", type=FILE_TYPES, key="compare_quick_file_b"
            )
            country_b = col_b.selectbox(
                "Страна B", COUNTRIES, index=min(1, len(COUNTRIES) - 1),
                key="compare_quick_country_b",
            )
            submitted = st.form_submit_button("Загрузить и проиндексировать")

        if not submitted:
            return
        if file_a is None and file_b is None:
            st.warning("Выберите хотя бы один файл.")
            return

        saved: list[str] = []
        with st.spinner("Обработка документов (парсинг, NLP, БД)..."):
            for uploaded, country in ((file_a, country_a), (file_b, country_b)):
                if uploaded is None:
                    continue
                doc = _process_upload(uploaded, country=country)
                if doc:
                    saved.append(f"{doc['id']}: {doc['filename']}")
        if not saved:
            return
        _flash("compare", "Загружено документов: " + "; ".join(saved))
        st.rerun()


def _render_llm_controls(prev_res: dict | None) -> tuple[bool, int]:
    """Чекбокс LLM и лимит кандидатов. Безопасен при нуле кандидатов."""
    has_key = llm_settings.public_view()["has_key"]
    if "compare_use_llm" not in st.session_state:
        st.session_state["compare_use_llm"] = bool(has_key)

    col_llm, col_lim = st.columns([1, 1])
    use_llm = col_llm.checkbox(
        "Проверить кандидатов через LLM",
        key="compare_use_llm",
        help=(
            "LLM подтверждает пары и отбрасывает ложные совпадения. "
            "Нужен API-ключ на вкладке «Словари и LLM»."
        ),
    )
    if not use_llm:
        col_lim.caption(
            "LLM-проверка выключена: покажем кандидатов из semantic_candidates."
        )
        return False, 0

    if prev_res is None:
        # Сравнения ещё не было: лимит терминов на сторону задаётся заранее.
        max_limit, default_limit = 280, 120
    else:
        discovery = build_discovery_payload(prev_res)
        n_terms = max(len(discovery["terms_a"]), len(discovery["terms_b"]))
        max_limit = max(1, min(280, n_terms))
        default_limit = min(120, max_limit)
        if n_terms == 0:
            col_lim.info("Кандидатов для LLM-проверки нет — сравнение только по словарю.")
            return True, 0

    saved_limit = st.session_state.get("compare_llm_limit")
    if saved_limit is not None and not (1 <= int(saved_limit) <= max_limit):
        st.session_state.pop("compare_llm_limit", None)
    limit = int(
        col_lim.number_input(
            "Лимит терминов на сторону",
            min_value=1,
            max_value=max_limit,
            value=default_limit,
            key="compare_llm_limit",
        )
    )
    return True, limit


def _run_comparison(
    doc_a_id: int,
    doc_b_id: int,
    use_llm: bool,
    limit: int,
) -> None:
    """compare_documents + (опционально) LLM-верификация; результат в session_state."""
    bar = st.progress(0.0)
    status = st.empty()
    status.markdown("⏳ Сравнение запущено: загрузка индекса лексики…")
    progress = _CompareProgress(bar, status)
    try:
        with SessionLocal() as db:
            result = compare_documents(db, doc_a_id, doc_b_id, progress=progress)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Ошибка сравнения: {exc}")
        return
    finally:
        bar.empty()
        status.empty()

    llm_items = None
    llm_used = False
    if use_llm:
        discovery = build_discovery_payload(result, max_terms_per_side=limit or None)
        if not discovery["terms_a"] and not discovery["terms_b"]:
            st.info("Кандидатов для LLM-проверки не найдено — результат только по словарю.")
        elif limit > 0:
            with st.spinner("LLM ищет и проверяет пары (Discovery + Verification)..."):
                try:
                    with SessionLocal() as db:
                        outcome = run_llm_compare(
                            result, db=db, max_terms_per_side=int(limit),
                        )
                    llm_items = list(outcome.get("pairs") or []) + list(
                        outcome.get("regionalisms") or []
                    )
                    llm_used = True
                except Exception as exc:  # noqa: BLE001
                    st.error(f"LLM-проверка не выполнена: {exc}")

    st.session_state["compare_res"] = result
    st.session_state["compare_llm_items"] = llm_items
    st.session_state["compare_llm_used"] = llm_used


def _split_llm_for_ui(llm_items) -> tuple[list[dict], list[dict]]:
    """Разделить элементы LLM на пары A<->B (обе стороны) и регионализмы."""
    pairs: list[dict] = []
    regional: list[dict] = []
    for item in llm_items or []:
        if not isinstance(item, dict):
            continue
        kind = (item.get("kind") or "").strip()
        la = (item.get("lemma_a") or "").strip()
        lb = (item.get("lemma_b") or "").strip()
        if kind == "regional_word":
            regional.append(item)
        elif kind == "lexical_pair" and la and lb:
            pairs.append(item)
        elif kind not in ("other", "") and la and lb:
            pairs.append(item)
    return pairs, regional


def _pair_rows_from_llm(pairs: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for it in pairs:
        la = (it.get("lemma_a") or "").strip()
        lb = (it.get("lemma_b") or "").strip()
        if not la or not lb:
            continue  # в «Пары A ↔ B» только пары с обеими сторонами
        rows.append({
            "lemma_a": la,
            "lemma_b": lb,
            "relation_type": it.get("relation_type") or "",
            "concept": it.get("concept") or "",
            "meaning": it.get("meaning") or "",
            "confidence": it.get("confidence", ""),
            "comment": it.get("comment") or "",
        })
    return rows


def _pair_rows_from_dictionary(res: dict) -> list[dict]:
    """Опциональный словарный слой БД (когда LLM не запускался)."""
    sem = res.get("semantic_candidates") or {}
    rows: list[dict] = []
    for it in sem.get("llm_pool") or []:
        if not isinstance(it, dict):
            continue
        if (it.get("kind") or "").strip() == "rare_probe":
            word_a = it.get("word") or ""
            word_b = it.get("nearest_in_a") or ""
        else:
            word_a = it.get("word_a") or ""
            word_b = it.get("word_b") or ""
        if not word_a or not word_b:
            continue
        rows.append({
            "lemma_a": word_a,
            "lemma_b": word_b,
            "relation_type": "dictionary_equivalent",
            "concept": it.get("concept") or "",
            "meaning": it.get("meaning") or "",
            "confidence": it.get("confidence", ""),
            "comment": it.get("comment") or "словарь БД",
        })
    return rows


def _ortho_rows(res: dict) -> list[dict]:
    sem = res.get("semantic_candidates") or {}
    rows: list[dict] = []
    for it in sem.get("orthographic") or []:
        if not isinstance(it, dict):
            continue
        word_a = it.get("word_a") or ""
        word_b = it.get("word_b") or ""
        if not word_a or not word_b:
            continue
        rows.append({
            "word_a": word_a,
            "word_b": word_b,
            "confidence": it.get("confidence") or "ORTHOGRAPHIC",
        })
    return rows


def _regional_rows_for_ui(res: dict, llm_regional: list[dict]) -> list[dict]:
    """Регионализмы: LLM + словарный слой БД, без дублей, с side/country."""
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def _add(side: str, country: str, lemma: str, meaning: str,
             confidence, comment: str) -> None:
        lemma = (lemma or "").strip()
        if side not in ("A", "B") or not lemma:
            return
        key = (side, lemma.lower())
        if key in seen:
            return
        seen.add(key)
        rows.append({
            "side": side,
            "country": (country or "").strip().upper(),
            "lemma": lemma,
            "meaning": meaning or "",
            "confidence": confidence,
            "comment": comment or "",
        })

    for it in llm_regional or []:
        if not isinstance(it, dict):
            continue
        side = str(it.get("side") or "").strip().upper()
        if side not in ("A", "B"):
            side = "A" if (it.get("lemma_a") or "").strip() else "B"
        lemma = it.get("lemma") or it.get("lemma_a") or it.get("lemma_b") or ""
        _add(side, it.get("country") or "", lemma, it.get("meaning") or "",
             it.get("confidence", ""), it.get("comment") or "")
    for side, key in (("A", "unique_a_regional"), ("B", "unique_b_regional")):
        for it in res.get(key) or []:
            if not isinstance(it, dict):
                continue
            _add(side, it.get("region") or "", it.get("lemma") or "",
                 it.get("meaning") or "", "dictionary", "словарь БД")
    return rows


def _render_save_block(
    llm_items: list[dict] | None,
    country_a: str | None,
    country_b: str | None,
) -> None:
    """Сохранение в словари БД: пары -> lexical_pairs, регионализмы -> regional_dictionary."""
    st.subheader("Сохранение в словари БД")
    if not llm_items:
        st.caption("LLM-результатов нет — сохранять нечего.")
        return
    flagged = [
        it for it in llm_items
        if isinstance(it, dict) and region_review_reason(it, country_a, country_b)
    ]
    confirm_flagged = False
    if flagged:
        st.warning(
            f"Элементов с пометкой «{REGION_REVIEW_FLAG}»: {len(flagged)}. "
            "Ложный регионализм не должен попадать в словарь без проверки."
        )
        confirm_flagged = st.checkbox(
            f"Подтверждаю региональную привязку помеченных элементов ({len(flagged)})",
            value=False,
            key="compare_confirm_region_review",
        )
    st.caption(
        "Пары A ↔ B сохраняются в lexical_pairs (регион члена — по стране документа); "
        "регионализмы — в regional_dictionary (AT/CH; DE-термины идут только в comparison_results)."
    )
    if st.button("Сохранить найденное в словарь БД", key="compare_save_items"):
        items_to_save: list[dict] = []
        for item in llm_items:
            if not isinstance(item, dict):
                continue
            if confirm_flagged and region_review_reason(item, country_a, country_b):
                items_to_save.append({**item, "region_confirmed": True})
            else:
                items_to_save.append(item)
        try:
            with SessionLocal() as db:
                try:
                    saved = save_verified_compare_items(
                        db, items_to_save, country_a=country_a, country_b=country_b,
                    )
                except Exception:
                    db.rollback()
                    raise
        except Exception as exc:  # noqa: BLE001
            st.error(f"Ошибка сохранения: {exc}")
            return
        st.success(
            "Сохранено: "
            f"comparison_results={saved.get('comparison_results', 0)}, "
            f"lexical_pairs={saved.get('lexical_pairs', 0)}, "
            f"semantic_shifts={saved.get('semantic_shifts', 0)}, "
            f"regional_dictionary={saved.get('regional_dictionary', 0)}"
        )
        if flagged and not confirm_flagged:
            st.info(
                f"Элементы с пометкой «{REGION_REVIEW_FLAG}» ({len(flagged)}) в словарь "
                "регионализмов не записаны — подтвердите региональную привязку."
            )


def _render_compare_result(res: dict, llm_items, llm_used: bool) -> None:
    """Метрики, XLSX-отчёт и три блока: Пары A↔B, Орфография, Регионализмы."""
    doc_a = res.get("doc_a") or {}
    doc_b = res.get("doc_b") or {}
    country_a = doc_a.get("country")
    country_b = doc_b.get("country")
    st.caption(f"A: {doc_a.get('filename') or '—'}  ↔  B: {doc_b.get('filename') or '—'}")

    llm_pairs: list[dict] = []
    llm_regional: list[dict] = []
    if llm_used and llm_items is not None:
        llm_pairs, llm_regional = _split_llm_for_ui(llm_items)

    if llm_used and llm_items is not None:
        pair_rows = _pair_rows_from_llm(llm_pairs)
    else:
        pair_rows = _pair_rows_from_dictionary(res)
    ortho_rows = _ortho_rows(res)
    regional_rows = _regional_rows_for_ui(res, llm_regional)
    reg_a = sum(1 for row in regional_rows if row["side"] == "A")
    reg_b = sum(1 for row in regional_rows if row["side"] == "B")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Общих лемм", int(res.get("shared_total") or 0))
    m2.metric("Уникальных A", int(res.get("unique_a_total") or 0))
    m3.metric("Уникальных B", int(res.get("unique_b_total") or 0))
    m4.metric(
        "Пары A↔B / Орфография / Регионализмы",
        f"{len(pair_rows)} / {len(ortho_rows)} / {len(regional_rows)} "
        f"(A {reg_a} · B {reg_b})",
    )

    try:
        report = export_comparison_xlsx(res, llm_items if llm_used else None)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Не удалось собрать XLSX-отчёт: {exc}")
        report = b""
    if report:
        st.download_button(
            "Скачать отчёт (.xlsx)",
            data=report,
            file_name="comparison_report.xlsx",
            mime=XLSX_MIME,
            key="compare_download_xlsx",
        )

    tab_pairs, tab_ortho, tab_regions = st.tabs(
        ["Пары A ↔ B", "Орфография (ß ↔ ss)", "Регионализмы"]
    )
    with tab_pairs:
        if pair_rows:
            st.dataframe(
                pd.DataFrame(pair_rows, columns=LLM_PAIR_COLUMNS),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("Подтверждённых пар A ↔ B не найдено.")

    with tab_ortho:
        st.caption(
            "Детерминированные пары ß ↔ ss: считаются в Python и в LLM не отправляются."
        )
        if ortho_rows:
            st.dataframe(
                pd.DataFrame(ortho_rows, columns=ORTHO_COLUMNS),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("Орфографических пар не найдено.")

    with tab_regions:
        for side, doc_info in (("A", doc_a), ("B", doc_b)):
            side_rows = [row for row in regional_rows if row["side"] == side]
            st.markdown(f"**Документ {side}** — {doc_info.get('filename') or '—'}")
            if side_rows:
                st.dataframe(
                    pd.DataFrame(side_rows, columns=REGIONAL_COLUMNS),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("Регионализмов не найдено.")

    _render_save_block(llm_items if llm_used else None, country_a, country_b)


def _render_compare_vocabulary(res: dict) -> None:
    """Сворачиваемый блок общей и уникальной лексики двух документов."""
    with st.expander("Общая и уникальная лексика", expanded=False):
        shared = res.get("shared_vocabulary") or []
        st.markdown("**Общая лексика (топ по суммарной частоте)**")
        if shared:
            shared_rows = [
                {
                    "lemma": item.get("lemma") or "",
                    "pos": item.get("pos") or "",
                    "freq_a": item.get("freq_a", 0),
                    "freq_b": item.get("freq_b", 0),
                    "word_forms_a": ", ".join(item.get("word_forms_a") or []),
                    "word_forms_b": ", ".join(item.get("word_forms_b") or []),
                }
                for item in shared
                if isinstance(item, dict)
            ]
            st.dataframe(pd.DataFrame(shared_rows), width="stretch", hide_index=True)
        else:
            st.info("Общих полнозначных лемм не найдено.")

        for side, key in (("A", "unique_a_sample"), ("B", "unique_b_sample")):
            sample = res.get(key) or []
            st.markdown(f"**Уникальные леммы документа {side} (сэмпл)**")
            if not sample:
                st.info("Уникальных лемм не найдено.")
                continue
            sample_rows = [
                {
                    "lemma": item.get("lemma") or "",
                    "word_forms": ", ".join(item.get("word_forms") or []),
                    "freq": item.get("freq", 0),
                    "contexts": " | ".join(item.get("contexts") or []),
                }
                for item in sample
                if isinstance(item, dict)
            ]
            st.dataframe(pd.DataFrame(sample_rows), width="stretch", hide_index=True)


def render_compare_tab(docs: list[dict]) -> None:
    """Вкладка 1: выбор двух документов, запуск сравнения и вывод результата."""
    _show_flash("compare")
    st.caption(
        "Сравнение двух документов: уникальная лексика, регионализмы из словаря "
        "и подтверждённые LLM пары."
    )
    _render_quick_upload()

    if len(docs) < 2:
        st.info(
            "Для сравнения нужны минимум два загруженных документа. "
            "Загрузите их в блоке «Быстро загрузить 2 файла» выше "
            "или на вкладке «Документы»."
        )
        return

    col_a, col_b = st.columns(2)
    doc_a_id = _document_select(col_a, "Документ A", docs, "compare_doc_a", 0)
    doc_b_id = _document_select(col_b, "Документ B", docs, "compare_doc_b", 1)

    prev_res = st.session_state.get("compare_res")
    use_llm, limit = _render_llm_controls(prev_res)

    if st.button("Сравнить", type="primary", key="compare_run"):
        if doc_a_id == doc_b_id:
            st.warning("Выберите два разных документа.")
        else:
            # прежний результат неактуален: сбрасываем до старта индикатора прогресса
            st.session_state.pop("compare_res", None)
            st.session_state.pop("compare_llm_items", None)
            st.session_state.pop("compare_llm_used", None)
            _run_comparison(doc_a_id, doc_b_id, use_llm, limit)

    res = st.session_state.get("compare_res")
    if not res:
        return
    llm_items = st.session_state.get("compare_llm_items")
    llm_used = bool(st.session_state.get("compare_llm_used"))
    _render_compare_result(res, llm_items, llm_used)
    _render_compare_vocabulary(res)


# --- Вкладка 2: «Документы» ---


def _render_upload_form() -> None:
    """Форма загрузки одного документа: файл, страна, код, тип."""
    with st.form("documents_upload_form"):
        uploaded = st.file_uploader(
            "Файл (txt, pdf, docx)", type=FILE_TYPES, key="docs_upload_file"
        )
        col_c, col_code, col_type = st.columns(3)
        country = col_c.selectbox("Страна", COUNTRIES, index=0, key="docs_upload_country")
        external_code = col_code.text_input(
            "Код (например, DE-01)", value="", max_chars=16, key="docs_upload_code"
        )
        doc_type = col_type.text_input(
            "Тип документа (отчёт, речь…)", value="", key="docs_upload_type"
        )
        submitted = st.form_submit_button("Обработать и сохранить")

    if not submitted:
        return
    if uploaded is None:
        st.warning("Файл не выбран.")
        return
    with st.spinner("Обработка документа (парсинг, NLP, БД)..."):
        doc = _process_upload(
            uploaded,
            country=country,
            external_code=external_code.strip() or None,
            doc_type=doc_type.strip() or None,
        )
    if doc:
        _flash("documents", f"Сохранено в БД: document_id = {doc['id']} ({doc['filename']})")
        st.rerun()


def _render_kwic_block(doc_id: int) -> None:
    """Быстрый поиск контекстов по лемме (KWIC) в выбранном документе."""
    st.markdown("#### Поиск контекстов по лемме (KWIC)")
    lemma = st.text_input(
        "Лемма (как в индексе, например Bundeswehr)", value="", key="docs_kwic_lemma"
    )
    if not st.button("Найти контексты", key="docs_kwic_run"):
        return
    lemma_clean = lemma.strip()
    if not lemma_clean:
        st.warning("Введите лемму.")
        return
    with SessionLocal() as db:
        contexts = get_contexts_for_lemma(db, lemma_clean, doc_id)
    if not contexts:
        st.info(f"Лемма «{lemma_clean}» в выбранном документе не найдена.")
        return
    rows = [
        {
            "word_form": ctx.get("word_form") or "",
            "position": ctx.get("position"),
            "target_sentence": ctx.get("target_sentence") or "",
            "full_context": ctx.get("full_context") or "",
        }
        for ctx in contexts[:50]
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(f"Найдено вхождений: {len(contexts)} (показано до 50).")


def _render_llm_document_block(doc_id: int) -> None:
    """Качественный LLM-анализ выбранного документа (ТЗ п. 6)."""
    st.markdown("#### Качественный LLM-анализ документа")
    st.caption("Структура, тональность, главные угрозы, отношение к РФ/КНР, стилистика.")
    if st.button("Сделать LLM-анализ документа", key="docs_llm_run"):
        with st.spinner("LLM анализирует документ..."):
            try:
                with SessionLocal() as db:
                    result = analyze_document_qualitative(db, doc_id)
                st.session_state[f"docs_llm_{doc_id}"] = result
            except Exception as exc:  # noqa: BLE001
                st.error(f"Ошибка LLM-анализа: {exc}")

    cached = st.session_state.get(f"docs_llm_{doc_id}")
    if not cached:
        return
    analysis = cached.get("analysis") or {}
    if "raw_response" in analysis:
        st.markdown(analysis["raw_response"])
    else:
        st.json(analysis)
    st.download_button(
        "Скачать JSON-анализ",
        data=json.dumps(cached, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name=f"llm_analysis_doc_{doc_id}.json",
        mime="application/json",
        key=f"docs_llm_download_{doc_id}",
    )


def _render_metadata_block(doc: dict) -> None:
    """Редактирование метаданных выбранного документа (страна, код)."""
    st.markdown("#### Метаданные документа")
    st.caption(
        "Страна (DE / AT / CH) используется в «Сравнении» и матрице, "
        "код (например, DE-01) — сквозной идентификатор документа. "
        "Пустое значение допустимо: страна будет считаться неуказанной."
    )
    doc_id = doc["id"]
    current_country = doc.get("country") or ""
    current_code = doc.get("external_code") or ""

    with st.form(f"docs_metadata_form_{doc_id}"):
        col_c, col_code = st.columns(2)
        country = col_c.selectbox(
            "Страна",
            COUNTRY_EDIT_OPTIONS,
            index=(
                COUNTRY_EDIT_OPTIONS.index(current_country)
                if current_country in COUNTRY_EDIT_OPTIONS
                else 0
            ),
            format_func=lambda value: value or "— не указана",
            key=f"docs_meta_country_{doc_id}",
        )
        external_code = col_code.text_input(
            "Код (например, DE-01)",
            value=current_code,
            max_chars=16,
            key=f"docs_meta_code_{doc_id}",
        )
        submitted = st.form_submit_button("Сохранить метаданные")

    if not submitted:
        return

    country_value = country.strip().upper() or None
    code_value = external_code.strip() or None
    if country_value == (current_country or None) and code_value == (current_code or None):
        st.info("Метаданные не изменились.")
        return

    try:
        updated = _update_document_metadata(doc_id, country_value, code_value)
    except ValueError as exc:
        st.error(f"Некорректные метаданные: {exc}")
        return
    except IntegrityError as exc:
        st.error(
            "Не удалось сохранить метаданные: код уже используется другим документом "
            f"или значение нарушает ограничение схемы ({exc.orig})."
        )
        return
    except Exception as exc:  # noqa: BLE001 - ошибку показываем пользователю
        st.error(f"Не удалось сохранить метаданные: {exc}")
        return

    if updated is None:
        st.warning(f"Документ id={doc_id} уже отсутствует в БД.")
        return

    _invalidate_documents_cache()
    _flash(
        "documents",
        f"Метаданные сохранены: id={updated['id']} ({updated['filename']}) — "
        f"страна = {updated['country'] or '—'}, код = {updated['external_code'] or '—'}.",
    )
    st.rerun()


def _render_delete_block(doc_id: int) -> None:
    """Удаление выбранного документа вместе с индексом и hits."""
    st.markdown("#### Удаление документа")
    st.caption(
        "Вместе с документом удаляются его предложения, лексический индекс и hits. "
        "Действие необратимо."
    )
    with st.form("docs_delete_form"):
        confirmed = st.checkbox(
            "Подтверждаю удаление документа и его индекса",
            value=False,
            key="docs_delete_confirm",
        )
        submitted = st.form_submit_button("Удалить документ")
    if not submitted:
        return
    if not confirmed:
        st.warning("Отметьте подтверждение удаления.")
        return
    try:
        removed = _delete_document(doc_id)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Не удалось удалить документ: {exc}")
        return
    if not removed:
        st.warning(f"Документ id={doc_id} уже отсутствует в БД.")
        return
    _flash("documents", f"Документ id={doc_id} удалён.")
    st.rerun()


def render_documents_tab(docs: list[dict]) -> None:
    """Вкладка 2: загрузка документа, список загруженных и действия над ними."""
    _show_flash("documents")
    st.subheader("Загрузить документ")
    _render_upload_form()

    st.divider()
    st.subheader("Загруженные документы")
    if not docs:
        st.info("Документы ещё не загружены. Загрузите первый файл формой выше.")
        return

    table_rows = [
        {
            "id": doc["id"],
            "external_code": doc["external_code"] or "—",
            "filename": doc["filename"],
            "country": doc["country"] or "—",
            "sentences": doc["sentences"],
            "created_at": doc["created_at"] or "—",
        }
        for doc in docs
    ]
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    doc_id = _document_select(st, "Документ для действий", docs, "docs_action_doc", 0)
    selected_doc = next((doc for doc in docs if doc["id"] == doc_id), None)
    st.divider()
    if selected_doc is not None:
        _render_metadata_block(selected_doc)
        st.divider()
    _render_kwic_block(doc_id)
    st.divider()
    _render_llm_document_block(doc_id)
    st.divider()
    _render_delete_block(doc_id)


# --- Вкладка 3: «Матрица (P1–P9)» ---


def _load_parameters() -> list[dict]:
    """Параметры матрицы (код, название, тип запроса)."""
    with SessionLocal() as db:
        rows = db.query(QueryParameter).order_by(QueryParameter.code).all()
        return [
            {"code": param.code, "name": param.name, "query_type": param.query_type}
            for param in rows
        ]


def _render_add_parameter_form() -> None:
    """Сворачиваемая форма добавления собственного параметра матрицы."""
    with st.expander("Добавить свой параметр", expanded=False):
        with st.form("matrix_add_param_form"):
            col_code, col_name = st.columns([1, 2])
            code = col_code.text_input(
                "Код (например, CUSTOM-01)", value="", max_chars=32,
                key="matrix_new_code",
            )
            name = col_name.text_input("Название", value="", key="matrix_new_name")
            query_type = st.selectbox(
                "Тип запроса", CUSTOM_QUERY_TYPES, index=0, key="matrix_new_type"
            )
            markers_raw = st.text_input(
                "Маркеры через запятую (леммы или регулярные выражения)",
                value="",
                key="matrix_new_markers",
            )
            submitted = st.form_submit_button("Сохранить параметр")

        if not submitted:
            return
        code_clean = code.strip()
        name_clean = name.strip()
        markers = [item.strip() for item in markers_raw.split(",") if item.strip()]
        if not code_clean or not name_clean:
            st.warning("Заполните код и название параметра.")
            return
        if not markers:
            st.warning("Укажите хотя бы один маркер через запятую.")
            return

        added = False
        try:
            with SessionLocal() as db:
                exists = (
                    db.query(QueryParameter)
                    .filter(QueryParameter.code == code_clean)
                    .first()
                )
                if exists is None:
                    db.add(
                        QueryParameter(
                            code=code_clean,
                            name=name_clean,
                            query_type=query_type,
                            markers=json.dumps(markers, ensure_ascii=False),
                            enabled=1,
                        )
                    )
                    db.commit()
                    added = True
        except Exception as exc:  # noqa: BLE001
            st.error(f"Не удалось сохранить параметр: {exc}")
            return
        if not added:
            st.warning(f"Параметр с кодом {code_clean} уже существует.")
            return
        _flash("matrix", f"Параметр {code_clean} добавлен.")
        st.rerun()


def _run_single_parameter(code: str) -> None:
    """Прогон одного параметра по всему корпусу."""
    with st.spinner(f"Прогон {code} по корпусу..."):
        try:
            with SessionLocal() as db:
                param = (
                    db.query(QueryParameter)
                    .filter(QueryParameter.code == code)
                    .first()
                )
                if param is None:
                    st.warning(f"Параметр {code} не найден в БД.")
                    return
                stats = query_engine.run_parameter(db, param, None, None)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Ошибка прогона {code}: {exc}")
            return
    st.success(
        f"{code}: документов {stats['documents']}, попаданий {stats['hits']}"
    )


def _run_all_parameters() -> None:
    """Прогон всей матрицы: каждый параметр по всему корпусу."""
    summary: list[dict] = []
    errors: list[str] = []
    with st.spinner("Прогон всей матрицы по корпусу..."):
        with SessionLocal() as db:
            parameters = db.query(QueryParameter).order_by(QueryParameter.code).all()
            for param in parameters:
                code = param.code
                try:
                    stats = query_engine.run_parameter(db, param, None, None)
                except Exception as exc:  # noqa: BLE001
                    db.rollback()
                    errors.append(f"{code}: {exc}")
                    continue
                summary.append({
                    "Параметр": code,
                    "Документов": stats["documents"],
                    "Попаданий": stats["hits"],
                })
    if summary:
        st.dataframe(pd.DataFrame(summary), width="stretch", hide_index=True)
    else:
        st.info("Параметров для прогона нет.")
    if errors:
        st.warning("Не удалось прогнать: " + "; ".join(errors))


def _render_matrix_results(code: str, query_type: str) -> None:
    """Статистика по странам, контексты с подсветкой, P7-спорные и выгрузки."""
    st.markdown(f"#### Результаты по параметру {code}")
    with SessionLocal() as db:
        by_country = query_engine.statistics_by_country(db, code)
        hits = query_engine.hits_with_context(db, code, limit=HITS_HTML_LIMIT)

    st.markdown("**Статистика по странам**")
    if by_country:
        country_rows = [
            {"Страна": row["country"], "Попаданий": row["hits"]} for row in by_country
        ]
        st.dataframe(pd.DataFrame(country_rows), width="stretch", hide_index=True)
    else:
        st.info("Попаданий по странам нет: параметр ещё не прогонялся по корпусу.")

    st.markdown("**Попадания с контекстом (подсвечены словоформа и маркер)**")
    if hits:
        st.html(_hits_html_table(hits))
        st.caption(f"Показано попаданий: {len(hits)}.")
    else:
        st.info("Контекстов нет. Запустите параметр по корпусу кнопкой выше.")

    if query_type == "SEMANTIC_SHIFT":
        _render_semantic_pending(code)

    st.divider()
    try:
        with SessionLocal() as db:
            parameter_csv = export_parameter_csv(db, code)
            workbook = export_workbook_xlsx(db)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Не удалось подготовить выгрузки: {exc}")
        return
    col_csv, col_xlsx = st.columns(2)
    col_csv.download_button(
        "Скачать параметр (CSV)",
        data=parameter_csv,
        file_name=f"{code.replace('/', '_')}.csv",
        mime="text/csv",
        key="matrix_download_csv",
    )
    col_xlsx.download_button(
        "Скачать всю матрицу (workbook.xlsx)",
        data=workbook,
        file_name="matrix_workbook.xlsx",
        mime=XLSX_MIME,
        key="matrix_download_xlsx",
    )


def _render_semantic_pending(code: str) -> None:
    """P7: спорные вхождения (llm_pending) и кнопка пакетного LLM-разбора."""
    st.markdown("**Спорные вхождения (llm_pending)**")
    with SessionLocal() as db:
        pending = pending_hits(db, code)
    if not pending:
        st.info("Спорных вхождений нет: либо правила закрыли все случаи, либо прогона ещё не было.")
        return
    rows = [
        {
            "hit_id": item["hit_id"],
            "Страна": item["document_country"],
            "Словоформа": item["word_form"] or "",
            "Маркер": item["marker"] or "",
            "Предложение": item["sentence"] or "",
        }
        for item in pending
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if not st.button("Разобрать спорные через LLM", key="matrix_disambiguate"):
        return
    with st.spinner("LLM разбирает спорные вхождения..."):
        try:
            with SessionLocal() as db:
                stats = disambiguate_pending(db, code)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Ошибка LLM-разбора: {exc}")
            return
    st.success(
        f"Всего: {stats['total']}, определено: {stats['resolved']}, "
        f"unknown: {stats['unknown']}, без ответа: {stats['failed']}"
    )


def render_matrix_tab() -> None:
    """Вкладка 3: выбор параметра, прогон по корпусу, результаты и выгрузки."""
    _show_flash("matrix")
    st.caption(
        "Матрица сравнительного анализа P1–P9: прогон параметров по корпусу, "
        "статистика по странам и контексты."
    )

    params = _load_parameters()
    if not params:
        st.info(
            "Параметры матрицы не найдены. Пресеты P1–P9 создаются при старте "
            "приложения; можно добавить свой параметр ниже."
        )
        _render_add_parameter_form()
        return

    labels = {
        param["code"]: f"{param['code']} — {param['name']} ({param['query_type']})"
        for param in params
    }
    codes = [param["code"] for param in params]
    if st.session_state.get("matrix_param_code") not in codes:
        st.session_state.pop("matrix_param_code", None)
        st.session_state["matrix_param_code"] = codes[0]
    selected_code = st.selectbox(
        "Параметр", codes, format_func=lambda c: labels[c], key="matrix_param_code"
    )
    selected_type = next(
        (param["query_type"] for param in params if param["code"] == selected_code), ""
    )

    col_run, col_all = st.columns(2)
    run_clicked = col_run.button("Запустить параметр", type="primary", key="matrix_run_one")
    all_clicked = col_all.button("Запустить всю матрицу", key="matrix_run_all")
    if run_clicked:
        _run_single_parameter(selected_code)
    if all_clicked:
        _run_all_parameters()

    _render_add_parameter_form()

    st.divider()
    _render_matrix_results(selected_code, selected_type)


# --- Вкладка 4: «Словари и LLM» ---


def _render_llm_settings_form() -> None:
    """Форма настроек провайдера LLM; ключ показывается только маской."""
    view = llm_settings.public_view()
    providers = list(llm_settings.PROVIDERS.keys())
    default_index = providers.index(view["provider"]) if view["provider"] in providers else 0

    selected_provider = st.selectbox(
        "Провайдер", providers, index=default_index, key="llm_provider_select"
    )
    provider_defaults = llm_settings.PROVIDERS[selected_provider]
    use_saved = view["provider"] == selected_provider
    base_url = st.text_input(
        "Base URL",
        value=view["base_url"] if use_saved else provider_defaults["base_url"],
        key=f"llm_base_url_{selected_provider}",
    )
    model = st.text_input(
        "Модель",
        value=view["model"] if use_saved else provider_defaults["model"],
        key=f"llm_model_{selected_provider}",
    )

    key_mask = view.get("key_mask") or ""
    if view.get("has_key"):
        st.caption(
            f"API-ключ сохранён: `{key_mask}`. Оставьте поле пустым, чтобы не менять его."
        )
    else:
        st.info("API-ключ ещё не задан.")
    api_key = st.text_input(
        "API-ключ",
        type="password",
        value="",
        placeholder=key_mask or "Вставьте ключ провайдера",
        key="llm_api_key_input",
    )

    if not st.button("Сохранить настройки", key="llm_save_settings"):
        return
    try:
        llm_settings.save(
            provider=selected_provider,
            api_key=api_key or None,
            model=model or None,
            base_url=base_url or None,
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Не удалось сохранить настройки: {exc}")
        return
    after = llm_settings.public_view()
    st.success(
        f"Сохранено: {after['provider']} | {after['model']} | "
        f"ключ: {after['key_mask'] or 'не задан'}"
    )


def _render_dictionary_counters() -> None:
    """Счётчики записей справочников."""
    with SessionLocal() as db:
        counts = {
            "RegionalWord": db.query(RegionalWord).count(),
            "LexicalPair": db.query(LexicalPair).count(),
            "SemanticShift": db.query(SemanticShift).count(),
        }
    col_rw, col_lp, col_ss = st.columns(3)
    col_rw.metric("RegionalWord", counts["RegionalWord"])
    col_lp.metric("LexicalPair", counts["LexicalPair"])
    col_ss.metric("SemanticShift", counts["SemanticShift"])


def _render_regional_words() -> None:
    """Просмотр таблицы RegionalWord с поиском по слову и значению."""
    search = st.text_input(
        "Поиск по слову или значению", value="", key="dict_search"
    )
    needle = search.strip().lower()
    with SessionLocal() as db:
        query = db.query(RegionalWord)
        if needle:
            like = f"%{needle}%"
            query = query.filter(
                or_(
                    func.lower(RegionalWord.lemma).like(like),
                    func.lower(RegionalWord.standard_de).like(like),
                )
            )
        rows = (
            query.order_by(RegionalWord.lemma, RegionalWord.region).limit(500).all()
        )
        items = [
            {
                "lemma": row.lemma,
                "region": row.region,
                "standard_de": row.standard_de or "",
            }
            for row in rows
        ]
    if not items:
        st.info("Ничего не найдено." if needle else "Словарь регионализмов пуст.")
        return
    st.dataframe(pd.DataFrame(items), width="stretch", hide_index=True)
    st.caption(f"Показано записей: {len(items)} (не более 500).")


def _render_add_regional_word_form() -> None:
    """Ручное добавление регионализма (lemma + region AT/CH + standard_de)."""
    st.markdown("##### Регионализм")
    with st.form("dict_add_regional_word"):
        lemma = st.text_input("Слово (lemma)", value="", key="dict_new_lemma")
        region = st.selectbox("Регион", ["AT", "CH"], index=0, key="dict_new_region")
        standard_de = st.text_input(
            "Стандартный немецкий (standard_de)", value="", key="dict_new_standard"
        )
        submitted = st.form_submit_button("Добавить слово")

    if not submitted:
        return
    lemma_clean = lemma.strip()
    if not lemma_clean:
        st.warning("Укажите слово (lemma).")
        return
    try:
        with SessionLocal() as db:
            existing = (
                db.query(RegionalWord)
                .filter(RegionalWord.lemma == lemma_clean, RegionalWord.region == region)
                .first()
            )
            if existing is None:
                db.add(
                    RegionalWord(
                        lemma=lemma_clean,
                        region=region,
                        standard_de=standard_de.strip() or None,
                    )
                )
            else:
                existing.standard_de = standard_de.strip() or existing.standard_de
            db.commit()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Не удалось сохранить слово: {exc}")
        return
    _flash("dict", f"Регионализм «{lemma_clean}» ({region}) сохранён.")
    st.rerun()


def _render_add_lexical_pair_form() -> None:
    """Ручное добавление пары лексических замен (concept + DE/AT/CH)."""
    st.markdown("##### Лексическая пара")
    with st.form("dict_add_lexical_pair"):
        concept = st.text_input("Понятие (concept)", value="", key="dict_new_concept")
        de_word = st.text_input("DE", value="", key="dict_new_de")
        at_word = st.text_input("AT", value="", key="dict_new_at")
        ch_word = st.text_input("CH", value="", key="dict_new_ch")
        submitted = st.form_submit_button("Добавить пару")

    if not submitted:
        return
    concept_clean = concept.strip()
    if not concept_clean or not (de_word.strip() or at_word.strip() or ch_word.strip()):
        st.warning("Укажите понятие и хотя бы одно слово.")
        return
    try:
        with SessionLocal() as db:
            existing = (
                db.query(LexicalPair)
                .filter(LexicalPair.concept == concept_clean)
                .first()
            )
            if existing is None:
                db.add(
                    LexicalPair(
                        concept=concept_clean,
                        de_word=de_word.strip() or None,
                        at_word=at_word.strip() or None,
                        ch_word=ch_word.strip() or None,
                    )
                )
            else:
                existing.de_word = de_word.strip() or existing.de_word
                existing.at_word = at_word.strip() or existing.at_word
                existing.ch_word = ch_word.strip() or existing.ch_word
            db.commit()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Не удалось сохранить пару: {exc}")
        return
    _flash("dict", f"Лексическая пара «{concept_clean}» сохранена.")
    st.rerun()


def render_dictionaries_tab() -> None:
    """Вкладка 4: настройки LLM-провайдера и ведение словарей."""
    _show_flash("dict")

    st.subheader("Настройки LLM")
    _render_llm_settings_form()

    st.divider()
    st.subheader("Словари")
    _render_dictionary_counters()

    st.markdown("#### RegionalWord — регионализмы (австрицизмы / гельветизмы)")
    _render_regional_words()

    st.markdown("#### Ручное добавление")
    col_word, col_pair = st.columns(2)
    with col_word:
        _render_add_regional_word_form()
    with col_pair:
        _render_add_lexical_pair_form()


def main() -> None:
    """Точка входа Streamlit: инициализация БД и 4 вкладки."""
    init_database()
    docs = _load_documents()

    st.title("Lingva-Analyze")
    st.caption(
        "Сравнение немецкоязычных документов DE / AT / CH: лексические различия, "
        "регионализмы и семантические эквиваленты."
    )

    tab_compare, tab_documents, tab_matrix, tab_dictionaries = st.tabs(
        ["Сравнение", "Документы", "Матрица (P1–P9)", "Словари и LLM"]
    )
    with tab_compare:
        render_compare_tab(docs)
    with tab_documents:
        render_documents_tab(docs)
    with tab_matrix:
        render_matrix_tab()
    with tab_dictionaries:
        render_dictionaries_tab()


main()
