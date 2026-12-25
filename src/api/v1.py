"""REST API v1 для SPA-интерфейса (Этап 0 roadmap v1.1).

Новые эндпоинты живут под префиксом /api/v1 и не ломают legacy-руты из
src/api/main.py (корневые /upload, /status, /export, ...). Legacy-контур
остаётся рабочим до Этапа 4.
"""

import json
import os
import threading
import time
import uuid

from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError

from src.api import cache as comparison_cache
from src.db.models import Document, Hit, Sentence
from src.db.session import SessionLocal

router = APIRouter(prefix="/api/v1", tags=["v1"])


def _document_dto(doc: Document, sentences_count: int = 0) -> dict:
    """DTO документа: display_name = title or filename (без миграции БД)."""
    return {
        "id": doc.id,
        "filename": doc.filename,
        "title": doc.title,
        "display_name": doc.title or doc.filename,
        "country": doc.country,
        "doc_type": doc.doc_type,
        "external_code": doc.external_code,
        "year": doc.year,
        "language": doc.language,
        "created_at": doc.created_at.isoformat() if doc.created_at else None,
        "sentences_count": int(sentences_count or 0),
    }


# ------------------------------------------------------------------ документы

@router.get("/documents")
async def list_documents_v1():
    """Реестр документов корпуса с display_name = title or filename."""
    db = SessionLocal()
    try:
        docs = db.query(Document).order_by(Document.id).all()
        counts = dict(
            db.query(Sentence.document_id, func.count(Sentence.id))
            .group_by(Sentence.document_id)
            .all()
        )
        return [_document_dto(doc, counts.get(doc.id, 0)) for doc in docs]
    finally:
        db.close()


@router.post("/documents")
async def upload_document_v1(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    country: str = Form(default=""),
    doc_type: str = Form(default=""),
    external_code: str = Form(default=""),
):
    """Загрузка документа: делегирует в legacy-пайплайн /upload (фоновая обработка)."""
    from src.api.main import upload_document

    return await upload_document(
        background_tasks,
        file=file,
        country=country,
        doc_type=doc_type,
        external_code=external_code,
    )


@router.get("/status/{task_id}")
async def get_status_v1(task_id: str):
    """Статус фоновой обработки загруженного документа."""
    from src.api.main import TASK_STATUSES

    if task_id not in TASK_STATUSES:
        return {"task_id": task_id, "status": "Задача не найдена"}
    return {"task_id": task_id, "status": TASK_STATUSES[task_id]}


@router.get("/documents/{doc_id}")
async def get_document_v1(doc_id: int):
    db = SessionLocal()
    try:
        doc = db.get(Document, doc_id)
        if doc is None:
            raise HTTPException(404, f"Документ с ID {doc_id} не найден")
        count = db.query(func.count(Sentence.id)).filter(
            Sentence.document_id == doc_id
        ).scalar() or 0
        return _document_dto(doc, count)
    finally:
        db.close()


class DocumentMetadataPayload(BaseModel):
    country: str | None = None
    external_code: str | None = None
    doc_type: str | None = None


@router.patch("/documents/{doc_id}")
async def update_document_v1(doc_id: int, payload: DocumentMetadataPayload):
    """Частичное обновление метаданных документа (страна, код, тип)."""
    from src.db.crud import update_document_metadata

    fields = payload.model_dump(exclude_unset=True)
    db = SessionLocal()
    try:
        try:
            doc = update_document_metadata(db, doc_id, **fields)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except IntegrityError:
            raise HTTPException(409, "external_code уже занят другим документом")
        if doc is None:
            raise HTTPException(404, f"Документ с ID {doc_id} не найден")
        count = db.query(func.count(Sentence.id)).filter(
            Sentence.document_id == doc_id
        ).scalar() or 0
        return _document_dto(doc, count)
    finally:
        db.close()


@router.delete("/documents/{doc_id}")
async def delete_document_v1(doc_id: int):
    """Удаляет документ вместе с hits, предложениями и лексическим индексом."""
    db = SessionLocal()
    try:
        doc = db.get(Document, doc_id)
        if doc is None:
            raise HTTPException(404, f"Документ с ID {doc_id} не найден")
        db.query(Hit).filter(Hit.document_id == doc_id).delete(synchronize_session=False)
        db.delete(doc)  # sentences и lexical_index удаляются каскадом ORM
        db.commit()
        return {"deleted": doc_id}
    finally:
        db.close()


@router.get("/documents/{doc_id}/kwic")
async def document_kwic_v1(doc_id: int, lemma: str = Query(default="")):
    """KWIC-контексты леммы: предложение + соседи, словоформа и позиция."""
    from src.analysis.context import get_contexts_for_lemma

    lemma_clean = (lemma or "").strip()
    if not lemma_clean:
        raise HTTPException(400, "Параметр lemma обязателен")
    db = SessionLocal()
    try:
        doc = db.get(Document, doc_id)
        if doc is None:
            raise HTTPException(404, f"Документ с ID {doc_id} не найден")
        contexts = get_contexts_for_lemma(db, lemma_clean, doc_id)
        return {
            "document_id": doc_id,
            "lemma": lemma_clean,
            "total": len(contexts),
            "items": contexts[:200],
        }
    finally:
        db.close()


# ------------------------------------------------------------------ сравнение

class ComparePayloadV1(BaseModel):
    doc_a_id: int
    doc_b_id: int
    use_llm: bool = False
    limit: int = 0


def _comparison_extra(res: dict | None) -> dict:
    """Доп. поля ответа compare, идентичные листам Excel (расхождение/отсеяно)."""
    from src.query.export import (
        _comparison_divergence_rows,
        _comparison_filtered_rows,
    )
    data = res or {}
    return {
        "frequency_divergence": _comparison_divergence_rows(data),
        "filtered_pairs": _comparison_filtered_rows(data),
    }


@router.post("/compare")
async def compare_v1(payload: ComparePayloadV1):
    """compare_documents + опционально LLM-контур; результат кладётся в кэш."""
    from src.analysis.compare_llm import build_discovery_payload, run_llm_compare
    from src.query.compare import compare_documents

    db = SessionLocal()
    try:
        try:
            res = compare_documents(db, payload.doc_a_id, payload.doc_b_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc))

        llm_items = None
        if payload.use_llm:
            limit = payload.limit or None
            try:
                discovery = build_discovery_payload(res, max_terms_per_side=limit)
                if discovery["terms_a"] or discovery["terms_b"]:
                    outcome = run_llm_compare(res, db=db, max_terms_per_side=limit)
                    llm_items = list(outcome.get("pairs") or []) + list(
                        outcome.get("regionalisms") or []
                    )
                    res["verification_rejected"] = list(outcome.get("rejected") or [])
                else:
                    llm_items = []
            except RuntimeError as exc:
                raise HTTPException(400, str(exc))
    finally:
        db.close()

    p_hash = comparison_cache.compute_params_hash(
        payload.doc_a_id, payload.doc_b_id, payload.use_llm, payload.limit
    )
    run_id = uuid.uuid4().hex
    comparison_cache.put_comparison(run_id, res, llm_items, p_hash)
    extra = _comparison_extra(res)
    return {
        "run_id": run_id,
        "params_hash": p_hash,
        "compare": res,
        "llm_items": llm_items,
        "frequency_divergence": extra["frequency_divergence"],
        "filtered_pairs": extra["filtered_pairs"],
    }


# --- Асинхронные задачи сравнения (polling, отмена, ретраи) -----------------
#
# Синхронный POST /compare остаётся для обратной совместимости; длинные
# LLM-прогоны (50-100 стр. PDF) идут через /compare/jobs: запуск возвращает
# job_id, UI опрашивает GET /compare/jobs/{job_id} раз в ~800 мс.

COMPARE_JOB_TIMEOUT_ENV = "COMPARE_JOB_TIMEOUT"
_LLM_JOB_TIMEOUT_DEFAULT = 900.0
_PLAIN_JOB_TIMEOUT_DEFAULT = 300.0

# Подэтапы compare_documents в порядке выполнения (для процентов 0->35/100%).
_COMPARE_SUBSTAGES = (
    "index", "dictionary", "shared_vocabulary", "regional", "semantic", "samples",
)

_STAGE_LABELS = {
    "init": "В очереди",
    "compare": "Детерминированное сравнение",
    "discovery": "Discovery: поиск соответствий",
    "grounding": "Grounding: привязка к тексту",
    "verification": "Верификация кандидатов",
    "done": "Готово",
    "error": "Ошибка",
    "cancelled": "Отменено",
}


def _compare_job_timeout_sec(use_llm: bool) -> float:
    """Таймаут фоновой задачи: env COMPARE_JOB_TIMEOUT либо 900с (LLM) / 300с."""
    raw = (os.getenv(COMPARE_JOB_TIMEOUT_ENV) or "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return _LLM_JOB_TIMEOUT_DEFAULT if use_llm else _PLAIN_JOB_TIMEOUT_DEFAULT


def _stage_percent_bounds(use_llm: bool) -> dict[str, tuple[int, int]]:
    """Диапазоны процентов по стадиям: LLM 0-35-60-65-98-100, без LLM 0-100."""
    if not use_llm:
        return {"compare": (0, 100)}
    return {
        "compare": (0, 35),
        "discovery": (35, 60),
        "grounding": (60, 65),
        "verification": (65, 98),
    }


def _compare_stage_percent(use_llm: bool, sub_stage: str, done: int, total: int) -> int:
    """Процент внутри стадии compare (по подэтапам compare_documents)."""
    lo, hi = _stage_percent_bounds(use_llm)["compare"]
    if sub_stage in _COMPARE_SUBSTAGES:
        idx = _COMPARE_SUBSTAGES.index(sub_stage)
        fraction = (idx + (min(done, total) / total if total else 0.0)) / len(
            _COMPARE_SUBSTAGES
        )
    else:
        fraction = (min(done, total) / total) if total else 0.0
    fraction = max(0.0, min(1.0, fraction))
    return int(round(lo + (hi - lo) * fraction))


def _llm_stage_percent(stage: str, done: int, total: int) -> int:
    lo, hi = _stage_percent_bounds(True).get(stage, (0, 100))
    fraction = (min(done, total) / total) if total else 0.0
    fraction = max(0.0, min(1.0, fraction))
    return int(round(lo + (hi - lo) * fraction))


def _run_compare_job(
    job_id: str,
    doc_a_id: int,
    doc_b_id: int,
    use_llm: bool,
    limit: int,
) -> None:
    """Выполнить сравнение в фоне, обновляя CompareJob (этапы/проценты/ретраи)."""
    from src.analysis.compare_llm import (
        CompareCancelled,
        build_discovery_payload,
        run_llm_compare,
    )
    from src.query.compare import compare_documents

    job = comparison_cache.get_compare_job(job_id)
    if job is None:
        return

    def _cancelled() -> bool:
        return comparison_cache.is_compare_job_cancelled(job_id)

    def _check_cancel() -> None:
        if _cancelled():
            raise CompareCancelled("Сравнение отменено пользователем")

    def _check_timeout() -> None:
        timeout = float(job.timeout_sec or 0.0)
        if timeout > 0 and (time.time() - job.started_at) > timeout:
            raise TimeoutError(f"превышен лимит времени задачи ({timeout:.0f} с)")

    def _set_percent(percent: int) -> None:
        current = int(job.percent or 0)
        comparison_cache.update_compare_job(
            job_id, percent=max(current, min(100, int(percent))),
        )

    def _compare_progress(sub_stage: str, done: int, total: int) -> None:
        _check_cancel()
        _check_timeout()
        _set_percent(_compare_stage_percent(use_llm, sub_stage, done, total))

    def _llm_progress(stage_name: str, done: int, total: int) -> None:
        comparison_cache.update_compare_job(
            job_id,
            stage=stage_name,
            stage_label=_STAGE_LABELS.get(stage_name, stage_name),
            done=int(done),
            total=int(total),
        )
        _set_percent(_llm_stage_percent(stage_name, done, total))

    def _on_retry(
        attempt: int, max_attempts: int, wait_sec: float, reason: str,
    ) -> None:
        comparison_cache.update_compare_job(
            job_id,
            retry_attempt=int(attempt),
            retry_max=int(max_attempts),
            retry_wait_sec=float(wait_sec),
            retry_reason=str(reason or ""),
        )

    db = SessionLocal()
    try:
        comparison_cache.update_compare_job(
            job_id,
            status="running",
            stage="compare",
            stage_label=_STAGE_LABELS["compare"],
            percent=0,
            retry_attempt=0,
            retry_max=0,
            retry_wait_sec=0.0,
            retry_reason="",
        )
        _check_cancel()
        _check_timeout()
        res = compare_documents(db, doc_a_id, doc_b_id, progress=_compare_progress)
        _check_cancel()
        _check_timeout()

        llm_items = None
        if use_llm:
            limit_val = int(limit or 0) or None
            discovery = build_discovery_payload(res, max_terms_per_side=limit_val)
            if discovery["terms_a"] or discovery["terms_b"]:
                outcome = run_llm_compare(
                    res, db=db, max_terms_per_side=limit_val,
                    progress=_llm_progress, on_retry=_on_retry,
                    is_cancelled=_cancelled,
                )
                llm_items = list(outcome.get("pairs") or []) + list(
                    outcome.get("regionalisms") or []
                )
                res["verification_rejected"] = list(outcome.get("rejected") or [])
            else:
                llm_items = []
        _check_cancel()
        _check_timeout()

        p_hash = comparison_cache.compute_params_hash(
            doc_a_id, doc_b_id, bool(use_llm), int(limit or 0),
        )
        run_id = uuid.uuid4().hex
        comparison_cache.put_comparison(run_id, res, llm_items, p_hash)
        extra = _comparison_extra(res)
        comparison_cache.update_compare_job(
            job_id,
            status="done",
            stage="done",
            stage_label=_STAGE_LABELS["done"],
            percent=100,
            error=None,
            result={
                "run_id": run_id,
                "params_hash": p_hash,
                "compare": res,
                "llm_items": llm_items,
                "frequency_divergence": extra["frequency_divergence"],
                "filtered_pairs": extra["filtered_pairs"],
            },
        )
    except CompareCancelled:
        comparison_cache.update_compare_job(
            job_id,
            status="cancelled",
            stage="cancelled",
            stage_label=_STAGE_LABELS["cancelled"],
            error=None,
        )
    except TimeoutError as exc:
        label = _STAGE_LABELS.get(job.stage, job.stage)
        comparison_cache.update_compare_job(
            job_id,
            status="error",
            stage="error",
            stage_label=f"Ошибка на этапе «{label}»",
            error=f"Таймаут: {exc}",
        )
    except Exception as exc:  # noqa: BLE001 — статус задачи не должен терять ошибку
        label = _STAGE_LABELS.get(job.stage, job.stage)
        comparison_cache.update_compare_job(
            job_id,
            status="error",
            stage="error",
            stage_label=f"Ошибка на этапе «{label}»",
            error=str(exc),
        )
    finally:
        try:
            db.rollback()
        except Exception:
            pass
        db.close()


def _launch_compare_job(
    job_id: str, doc_a_id: int, doc_b_id: int, use_llm: bool, limit: int,
) -> None:
    """Запустить прогон в отдельном daemon-потоке (не блокирует event loop).

    Вызывается как синхронная BackgroundTask: сам ответ /compare/jobs уходит
    сразу, а UI опрашивает статус задачи раз в ~800 мс.
    """
    thread = threading.Thread(
        target=_run_compare_job,
        args=(job_id, doc_a_id, doc_b_id, use_llm, limit),
        name=f"compare-job-{job_id[:8]}",
        daemon=True,
    )
    thread.start()


@router.post("/compare/jobs")
def start_compare_job_v1(payload: ComparePayloadV1, background_tasks: BackgroundTasks):
    """Асинхронный запуск сравнения: сразу {job_id, status, timeout_sec}.

    Результат (CompareResponse) кладётся в тот же кэш comparison_cache, что и
    у синхронного POST /compare, поэтому export.xlsx и /compare/save работают
    без изменений.
    """
    db = SessionLocal()
    try:
        if db.get(Document, payload.doc_a_id) is None:
            raise HTTPException(404, f"Документ A (id={payload.doc_a_id}) не найден")
        if db.get(Document, payload.doc_b_id) is None:
            raise HTTPException(404, f"Документ B (id={payload.doc_b_id}) не найден")
    finally:
        db.close()
    if payload.use_llm:
        from src.analysis.llm import _not_configured_message
        from src.analysis.settings import load_raw

        if not load_raw().get("api_key"):
            raise HTTPException(400, _not_configured_message())
    job = comparison_cache.create_compare_job(
        timeout_sec=_compare_job_timeout_sec(payload.use_llm),
    )
    background_tasks.add_task(
        _launch_compare_job,
        job.job_id,
        payload.doc_a_id,
        payload.doc_b_id,
        bool(payload.use_llm),
        int(payload.limit or 0),
    )
    return {
        "job_id": job.job_id,
        "status": "queued",
        "timeout_sec": job.timeout_sec,
    }


@router.get("/compare/jobs/{job_id}")
def get_compare_job_v1(job_id: str):
    """Статус фоновой задачи сравнения + вычисляемый elapsed_sec."""
    job = comparison_cache.get_compare_job(job_id)
    if job is None:
        raise HTTPException(404, "Задача сравнения не найдена или истекла (кэш)")
    return comparison_cache.serialize_compare_job(job)


@router.post("/compare/jobs/{job_id}/cancel")
def cancel_compare_job_v1(job_id: str):
    """Запросить отмену задачи: раннер остановится перед следующим батчем."""
    job = comparison_cache.request_cancel_compare_job(job_id)
    if job is None:
        raise HTTPException(404, "Задача сравнения не найдена или истекла (кэш)")
    return {"job_id": job.job_id, "status": job.status}


@router.get("/compare/{run_id}/export.xlsx")
async def export_compare_v1(run_id: str):
    """XLSX-отчёт сравнения из кэша — без повторного пересчёта и LLM."""
    from src.query.export import export_comparison_xlsx

    entry = comparison_cache.get_comparison(run_id)
    if entry is None:
        raise HTTPException(404, "Результат сравнения не найден или истёк (кэш)")
    data = export_comparison_xlsx(entry.res, llm_items=entry.llm_items)
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition":
                f'attachment; filename="comparison_{run_id[:8]}.xlsx"'
        },
    )


# --- Тройное сравнение DE/CH/AT (T9) ---------------------------------------

class TripleComparePayload(BaseModel):
    de_doc_id: int | None = None
    ch_doc_id: int | None = None
    at_doc_id: int | None = None


@router.post("/compare/triple")
async def compare_triple_v1(payload: TripleComparePayload):
    """Тройное сравнение DE/CH/AT: матрица соответствий + метаданные (T9)."""
    from src.query.compare_triple import compare_documents_triple

    if not any((payload.de_doc_id, payload.ch_doc_id, payload.at_doc_id)):
        raise HTTPException(400, "Укажите хотя бы один документ (de/ch/at)")
    db = SessionLocal()
    try:
        try:
            res = compare_documents_triple(
                db, payload.de_doc_id, payload.ch_doc_id, payload.at_doc_id,
            )
        except ValueError as exc:
            raise HTTPException(404, str(exc))
    finally:
        db.close()
    p_hash = f"triple:{payload.de_doc_id}:{payload.ch_doc_id}:{payload.at_doc_id}"
    run_id = uuid.uuid4().hex
    comparison_cache.put_comparison(run_id, res, None, p_hash)
    return {"run_id": run_id, "params_hash": p_hash, "triple": res}


@router.get("/compare/triple/{run_id}/export.xlsx")
async def export_compare_triple_v1(run_id: str):
    """XLSX-отчёт тройного сравнения из кэша (T9)."""
    from src.query.export import export_triple_xlsx

    entry = comparison_cache.get_comparison(run_id)
    if entry is None:
        raise HTTPException(404, "Результат тройного сравнения не найден или истёк (кэш)")
    data = export_triple_xlsx(entry.res)
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition":
                f'attachment; filename="triple_{run_id[:8]}.xlsx"'
        },
    )


class CompareSavePayload(BaseModel):
    run_id: str
    items: list[dict] | None = None
    region_confirmed: bool = False


@router.post("/compare/save")
async def save_compare_v1(payload: CompareSavePayload):
    """Сохранение подтверждённых находок в справочники БД (с гейтом региона)."""
    from src.analysis.compare_llm import save_verified_compare_items

    entry = comparison_cache.get_comparison(payload.run_id)
    if entry is None:
        raise HTTPException(404, "Результат сравнения не найден или истёк (кэш)")
    items = payload.items if payload.items is not None else (entry.llm_items or [])
    items = [it for it in items if isinstance(it, dict)]
    if not items:
        raise HTTPException(400, "Нет элементов для сохранения")
    if payload.region_confirmed:
        # Явное подтверждение региона (аналог чекбокса в Streamlit): снимает
        # гейт REGION_REVIEW_FLAG для помеченных элементов.
        items = [{**it, "region_confirmed": True} for it in items]

    doc_a = entry.res.get("doc_a") or {}
    doc_b = entry.res.get("doc_b") or {}
    db = SessionLocal()
    try:
        return save_verified_compare_items(
            db,
            items,
            country_a=doc_a.get("country"),
            country_b=doc_b.get("country"),
        )
    finally:
        db.close()


# ------------------------------------------------------------------ матрица параметров

class ParameterPayload(BaseModel):
    code: str
    name: str
    query_type: str
    markers: list[str] | dict[str, int] | None = None
    max_frequency: int | None = None
    comment: str | None = None


class RunPayload(BaseModel):
    countries: list[str] | None = None
    document_ids: list[int] | None = None
    # Переопределения FREQUENCY_RANGE из UI: «Частота от/до», «Мин. букв».
    min_freq: int | None = None
    max_freq: int | None = None
    min_letters: int | None = None


def _parameter_dto(param) -> dict:
    return {
        "id": param.id,
        "code": param.code,
        "name": param.name,
        "query_type": param.query_type,
        "markers": json.loads(param.markers) if param.markers else [],
        "max_frequency": param.max_frequency,
        "enabled": param.enabled,
        "comment": param.comment,
    }


@router.get("/parameters")
async def list_parameters_v1():
    """Параметры матрицы P1-P9 и пользовательские."""
    from src.db.models import QueryParameter

    db = SessionLocal()
    try:
        rows = db.query(QueryParameter).order_by(QueryParameter.code).all()
        return [_parameter_dto(param) for param in rows]
    finally:
        db.close()


@router.post("/parameters")
async def create_parameter_v1(payload: ParameterPayload):
    """Создание своего параметра матрицы (по образцу Streamlit-формы)."""
    from src.db.models import QueryParameter
    from src.query.engine import QUERY_TYPES

    code = payload.code.strip()
    name = payload.name.strip()
    if not code or not name:
        raise HTTPException(400, "Заполните код и название параметра")
    if payload.query_type not in QUERY_TYPES:
        raise HTTPException(400, f"Неизвестный тип запроса: {payload.query_type}")
    markers = payload.markers if payload.markers is not None else []
    if payload.query_type in (
        "LEMMA_SET", "LEMMA_AND", "WORD_REGEX", "TEXT_REGEX"
    ) and not markers:
        raise HTTPException(400, "Укажите хотя бы один маркер")
    db = SessionLocal()
    try:
        if db.query(QueryParameter).filter(QueryParameter.code == code).first():
            raise HTTPException(409, f"Параметр с кодом {code} уже существует")
        param = QueryParameter(
            code=code,
            name=name,
            query_type=payload.query_type,
            markers=json.dumps(markers, ensure_ascii=False),
            max_frequency=payload.max_frequency,
            comment=payload.comment,
            enabled=1,
        )
        db.add(param)
        db.commit()
        db.refresh(param)
        return _parameter_dto(param)
    finally:
        db.close()


@router.post("/parameters/seed")
async def seed_parameters_v1():
    """Создать отсутствующие пресеты P1-P9, пары и омонимы (идемпотентно)."""
    from src.query.defaults import seed_defaults

    db = SessionLocal()
    try:
        return seed_defaults(db)
    finally:
        db.close()


@router.post("/run/{code}")
async def run_parameter_v1(code: str, payload: RunPayload | None = None):
    """Прогон параметра матрицы по корпусу (или его части).

    Для FREQUENCY_RANGE payload может переопределить min_freq / max_freq /
    min_letters (поля «Частота от/до», «Мин. букв» в UI).
    """
    from src.db.models import QueryParameter
    from src.query import engine as query_engine

    countries = None
    document_ids = None
    min_freq = None
    max_freq = None
    min_letters = None
    if payload is not None:
        if payload.countries:
            countries = [
                c.strip().upper() for c in payload.countries if c and c.strip()
            ]
        if payload.document_ids:
            document_ids = list(payload.document_ids)
        min_freq = payload.min_freq
        max_freq = payload.max_freq
        min_letters = payload.min_letters
    db = SessionLocal()
    try:
        param = db.query(QueryParameter).filter(QueryParameter.code == code).first()
        if param is None:
            raise HTTPException(
                404,
                f"Параметр {code} не найден. Выполните POST /api/v1/parameters/seed.",
            )
        try:
            return query_engine.run_parameter(
                db, param, document_ids, countries,
                min_freq=min_freq, max_freq=max_freq, min_letters=min_letters,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc))
    finally:
        db.close()


@router.get("/statistics")
async def statistics_all_v1():
    """Сводка 4.1 по всему корпусу: попадания параметров по странам."""
    from src.query import engine as query_engine

    db = SessionLocal()
    try:
        return {"by_parameter_country": query_engine.corpus_statistics(db)}
    finally:
        db.close()


@router.get("/statistics/{code}")
async def statistics_parameter_v1(
    code: str,
    hits_limit: int = 200,
    document_id: int | None = None,
):
    """Статистика параметра + контексты попаданий для подсветки.

    document_id сужает расчёт до выбранного документа вкладки «Матрица»;
    llm_filter — состояние LLM-фильтрации (поддерживается для P1, P3, P9).
    """
    from src.analysis.llm_filter import filter_state
    from src.query import engine as query_engine

    db = SessionLocal()
    try:
        return {
            "by_country": query_engine.statistics_by_country(
                db, code, document_id=document_id),
            "by_marker": query_engine.statistics_by_marker(
                db, code, document_id=document_id),
            "resolution": query_engine.resolution_stats(
                db, code, document_id=document_id),
            "hits": query_engine.hits_with_context(
                db, code, limit=hits_limit, document_id=document_id),
            "llm_filter": filter_state(db, code, document_id=document_id),
        }
    finally:
        db.close()


# ------------------------------------------------------------------ LLM-фильтр попаданий (P1/P3/P9)

class LLMFilterPayload(BaseModel):
    document_id: int | None = None
    batch_size: int | None = None


@router.post("/llm-filter/{code}")
async def llm_filter_v1(code: str, payload: LLMFilterPayload | None = None):
    """LLM-фильтрация попаданий параметра: P1 (долженствование), P3 (модальность), P9 (феминитивы)."""
    from src.analysis.llm_filter import run_llm_filter

    document_id = payload.document_id if payload else None
    batch_size = payload.batch_size if payload else None
    db = SessionLocal()
    try:
        try:
            return run_llm_filter(
                db, code, document_id=document_id, batch_size=batch_size,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc))
    finally:
        db.close()


@router.delete("/llm-filter/{code}")
async def llm_filter_reset_v1(code: str, document_id: int | None = None):
    """Сброс LLM-фильтра параметра: отсеянные попадания возвращаются в выдачу."""
    from src.analysis.llm_filter import reset_llm_filter

    db = SessionLocal()
    try:
        try:
            return reset_llm_filter(db, code, document_id=document_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
    finally:
        db.close()


@router.get("/pending/{code}")
async def pending_v1(code: str, document_id: int | None = None):
    """P7: спорные вхождения (llm_pending), требующие LLM-разбора."""
    from src.analysis.semantic import pending_hits

    db = SessionLocal()
    try:
        rows = pending_hits(db, code, document_id=document_id)
        return {"total": len(rows), "items": rows[:200]}
    finally:
        db.close()


@router.post("/disambiguate/{code}")
async def disambiguate_v1(code: str):
    """P7: один пакетный LLM-запрос по спорным вхождениям параметра."""
    from src.analysis.semantic import disambiguate_pending

    db = SessionLocal()
    try:
        try:
            return disambiguate_pending(db, code)
        except RuntimeError as exc:
            raise HTTPException(400, str(exc))
    finally:
        db.close()


# ------------------------------------------------------------------ экспорт матрицы

@router.get("/export/all.csv")
async def export_all_csv_v1():
    """Один CSV по всем прогнанным параметрам (колонка parameter)."""
    from src.query.export import export_workbook_csv

    db = SessionLocal()
    try:
        data = export_workbook_csv(db)
    finally:
        db.close()
    if not data:
        return JSONResponse(
            status_code=404,
            content={"detail": "Нет попаданий ни по одному параметру"},
        )
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="matrix_all.csv"'},
    )


@router.get("/export/workbook.xlsx")
async def export_workbook_v1():
    """Сводная книга XLSX по всем прогнанным параметрам (пункт 4.3 ТЗ)."""
    from src.query.export import export_workbook_xlsx

    db = SessionLocal()
    try:
        data = export_workbook_xlsx(db)
    finally:
        db.close()
    return Response(
        content=data,
        media_type=(
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        ),
        headers={"Content-Disposition": 'attachment; filename="matrix_workbook.xlsx"'},
    )


@router.get("/export/{code}.csv")
async def export_parameter_csv_v1(code: str):
    """CSV по одному параметру: документ, код, страна, маркер, форма, предложение."""
    from src.query.export import export_parameter_csv

    db = SessionLocal()
    try:
        data = export_parameter_csv(db, code)
    finally:
        db.close()
    safe = code.replace("/", "_")
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe}.csv"'},
    )


# ------------------------------------------------------------------ semantic shifts (P7)

class SemanticShiftPayloadV1(BaseModel):
    word: str
    country: str
    meaning: str
    collocations: list[str] = []
    examples: list[str] = []
    concept: str | None = None
    note: str | None = None


@router.get("/semantic-shifts")
async def list_semantic_shifts_v1():
    """Справочник омонимов P7 (word + country -> значение и маркеры)."""
    from src.db.models import SemanticShift

    db = SessionLocal()
    try:
        rows = db.query(SemanticShift).order_by(
            SemanticShift.word, SemanticShift.country
        ).all()
        return [
            {
                "id": r.id,
                "word": r.word,
                "country": r.country,
                "meaning": r.meaning,
                "collocations": json.loads(r.collocations) if r.collocations else [],
                "examples": json.loads(r.examples) if r.examples else [],
                "concept": r.concept,
                "note": r.note,
            }
            for r in rows
        ]
    finally:
        db.close()


@router.post("/semantic-shifts")
async def add_semantic_shift_v1(payload: SemanticShiftPayloadV1):
    """Добавить/обновить значение омонима (идемпотентно по word+country+meaning)."""
    from src.db.models import SemanticShift

    country = payload.country.strip().upper()
    if country not in ("DE", "AT", "CH"):
        raise HTTPException(400, "Страна должна быть DE, AT или CH")
    word = payload.word.strip()
    meaning = payload.meaning.strip()
    if not word or not meaning:
        raise HTTPException(400, "Заполните word и meaning")
    db = SessionLocal()
    try:
        row = db.query(SemanticShift).filter(
            SemanticShift.word == word,
            SemanticShift.country == country,
            SemanticShift.meaning == meaning,
        ).first()
        if row is None:
            row = SemanticShift(word=word, country=country, meaning=meaning)
            db.add(row)
        row.collocations = json.dumps(payload.collocations, ensure_ascii=False)
        row.examples = json.dumps(payload.examples, ensure_ascii=False)
        row.concept = payload.concept
        row.note = payload.note
        db.commit()
        db.refresh(row)
        return {
            "id": row.id,
            "word": row.word,
            "country": row.country,
            "meaning": row.meaning,
            "updated": True,
        }
    finally:
        db.close()


@router.delete("/semantic-shifts/{shift_id}")
async def delete_semantic_shift_v1(shift_id: int):
    from src.db.models import SemanticShift

    db = SessionLocal()
    try:
        row = db.get(SemanticShift, shift_id)
        if row is None:
            raise HTTPException(404, "Запись не найдена")
        db.delete(row)
        db.commit()
        return {"deleted": shift_id}
    finally:
        db.close()


# ------------------------------------------------------------------ словари (ручное ведение)

@router.get("/dictionaries/counts")
async def dictionary_counts_v1():
    """Счётчики справочников: регионализмы, лексические пары, омонимы."""
    from src.db.models import LexicalPair, RegionalWord, SemanticShift

    db = SessionLocal()
    try:
        return {
            "RegionalWord": db.query(RegionalWord).count(),
            "LexicalPair": db.query(LexicalPair).count(),
            "SemanticShift": db.query(SemanticShift).count(),
        }
    finally:
        db.close()


@router.get("/dictionaries/regional-words")
async def list_regional_words_v1(search: str = Query(default=""), limit: int = 500):
    """Список регионализмов с поиском по слову/значению (до 500 записей)."""
    from sqlalchemy import func, or_

    from src.db.models import RegionalWord

    needle = (search or "").strip().lower()
    db = SessionLocal()
    try:
        query = db.query(RegionalWord)
        if needle:
            like = f"%{needle}%"
            query = query.filter(or_(
                func.lower(RegionalWord.lemma).like(like),
                func.lower(RegionalWord.standard_de).like(like),
            ))
        rows = (
            query.order_by(RegionalWord.lemma, RegionalWord.region)
            .limit(limit)
            .all()
        )
        return [
            {
                "id": row.id,
                "lemma": row.lemma,
                "region": row.region,
                "standard_de": row.standard_de or "",
            }
            for row in rows
        ]
    finally:
        db.close()


class RegionalWordPayload(BaseModel):
    lemma: str
    region: str
    standard_de: str | None = None


@router.post("/dictionaries/regional-words")
async def upsert_regional_word_v1(payload: RegionalWordPayload):
    """Ручное добавление/обновление регионализма (lemma + region AT/CH + standard_de)."""
    from src.db.models import RegionalWord

    lemma = payload.lemma.strip()
    region = payload.region.strip().upper()
    if not lemma:
        raise HTTPException(400, "Укажите слово (lemma)")
    if region not in ("AT", "CH"):
        raise HTTPException(400, "Регион должен быть AT или CH")
    standard_de = (payload.standard_de or "").strip() or None
    db = SessionLocal()
    try:
        row = db.query(RegionalWord).filter(
            RegionalWord.lemma == lemma, RegionalWord.region == region
        ).first()
        if row is None:
            row = RegionalWord(lemma=lemma, region=region, standard_de=standard_de)
            db.add(row)
        elif standard_de:
            row.standard_de = standard_de
        db.commit()
        db.refresh(row)
        return {
            "id": row.id,
            "lemma": row.lemma,
            "region": row.region,
            "standard_de": row.standard_de or "",
        }
    finally:
        db.close()


class LexicalPairPayload(BaseModel):
    concept: str
    de_word: str | None = None
    at_word: str | None = None
    ch_word: str | None = None
    note: str | None = None


@router.get("/dictionaries/lexical-pairs")
async def list_lexical_pairs_v1(search: str = Query(default=""), limit: int = 500):
    """Список лексических пар (понятие + DE/AT/CH) с поиском."""
    from sqlalchemy import func, or_

    from src.db.models import LexicalPair

    needle = (search or "").strip().lower()
    db = SessionLocal()
    try:
        query = db.query(LexicalPair)
        if needle:
            like = f"%{needle}%"
            query = query.filter(or_(
                func.lower(LexicalPair.concept).like(like),
                func.lower(LexicalPair.de_word).like(like),
                func.lower(LexicalPair.at_word).like(like),
                func.lower(LexicalPair.ch_word).like(like),
            ))
        rows = query.order_by(LexicalPair.concept).limit(limit).all()
        return [
            {
                "id": row.id,
                "concept": row.concept,
                "de_word": row.de_word or "",
                "at_word": row.at_word or "",
                "ch_word": row.ch_word or "",
                "note": row.note or "",
            }
            for row in rows
        ]
    finally:
        db.close()


@router.post("/dictionaries/lexical-pairs")
async def upsert_lexical_pair_v1(payload: LexicalPairPayload):
    """Ручное добавление/обновление лексической пары (понятие + DE/AT/CH)."""
    from src.db.models import LexicalPair

    concept = payload.concept.strip()
    de_w = (payload.de_word or "").strip() or None
    at_w = (payload.at_word or "").strip() or None
    ch_w = (payload.ch_word or "").strip() or None
    if not concept or not (de_w or at_w or ch_w):
        raise HTTPException(400, "Укажите понятие и хотя бы одно слово")
    db = SessionLocal()
    try:
        row = db.query(LexicalPair).filter(LexicalPair.concept == concept).first()
        if row is None:
            row = LexicalPair(
                concept=concept, de_word=de_w, at_word=at_w, ch_word=ch_w,
                note=payload.note,
            )
            db.add(row)
        else:
            if de_w:
                row.de_word = de_w
            if at_w:
                row.at_word = at_w
            if ch_w:
                row.ch_word = ch_w
            if payload.note:
                row.note = payload.note
        db.commit()
        db.refresh(row)
        return {
            "id": row.id,
            "concept": row.concept,
            "de_word": row.de_word or "",
            "at_word": row.at_word or "",
            "ch_word": row.ch_word or "",
            "note": row.note or "",
        }
    finally:
        db.close()


# ------------------------------------------------------------------ настройки LLM

class LLMSettingsPayloadV1(BaseModel):
    provider: str | None = None
    api_key: str | None = None
    model: str | None = None
    base_url: str | None = None


@router.get("/llm/settings")
async def llm_settings_get_v1():
    """Текущие настройки LLM: провайдер, модель, маска ключа (без ключа)."""
    from src.analysis.settings import public_view

    return public_view()


@router.post("/llm/settings")
async def llm_settings_save_v1(payload: LLMSettingsPayloadV1):
    """Сохранение провайдера/ключа/модели. Пустой или замаскированный ключ не перетирает."""
    from src.analysis.settings import PROVIDERS, public_view, save

    if payload.provider and payload.provider not in PROVIDERS:
        raise HTTPException(400, "Неизвестный провайдер")
    save(
        provider=payload.provider,
        api_key=payload.api_key,
        model=payload.model,
        base_url=payload.base_url,
    )
    return public_view()
