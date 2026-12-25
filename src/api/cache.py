"""In-memory кэш результатов сравнения документов (Этап 0 roadmap v1.1).

Хранит последний результат compare_documents + llm_items по run_id, чтобы
экспорт .xlsx не пересчитывал LLM дважды (15-30 секунд и деньги за вызов).
TTL 30 минут, LRU-лимит 50 записей. Память процесса; при переходе на
несколько воркеров/рестарт результат восстанавливается повторным compare.
"""

import hashlib
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

COMPARISON_TTL_SECONDS = 30 * 60
COMPARISON_MAX_ENTRIES = 50

_LOCK = threading.Lock()
_STORE: "OrderedDict[str, CachedComparison]" = OrderedDict()


@dataclass
class CachedComparison:
    """Сохранённый результат сравнения: compare_documents + llm_items."""

    res: dict
    llm_items: Optional[list[dict]]
    params_hash: str
    created_at: float = field(default_factory=time.time)


def compute_params_hash(doc_a_id: int, doc_b_id: int, use_llm: bool, limit: int) -> str:
    """Детерминированный хэш параметров запуска сравнения."""
    raw = f"{doc_a_id}|{doc_b_id}|{use_llm}|{limit}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _purge_expired_locked(now: float, ttl: float) -> None:
    expired = [key for key, entry in _STORE.items() if now - entry.created_at > ttl]
    for key in expired:
        _STORE.pop(key, None)


def put_comparison(
    run_id: str,
    res: dict,
    llm_items: Optional[list[dict]],
    params_hash: str,
    *,
    ttl: float | None = None,
    max_entries: int | None = None,
    now: float | None = None,
) -> CachedComparison:
    """Сохранить результат сравнения под run_id (LRU: свежие в конце)."""
    ttl = COMPARISON_TTL_SECONDS if ttl is None else ttl
    max_entries = COMPARISON_MAX_ENTRIES if max_entries is None else max_entries
    now = time.time() if now is None else now
    entry = CachedComparison(
        res=res, llm_items=llm_items, params_hash=params_hash, created_at=now,
    )
    with _LOCK:
        _STORE[run_id] = entry
        _STORE.move_to_end(run_id)
        _purge_expired_locked(now, ttl)
        while len(_STORE) > max_entries:
            _STORE.popitem(last=False)
    return entry


def get_comparison(
    run_id: str,
    *,
    ttl: float | None = None,
    now: float | None = None,
) -> Optional[CachedComparison]:
    """Получить результат по run_id; None если нет или истёк TTL."""
    ttl = COMPARISON_TTL_SECONDS if ttl is None else ttl
    now = time.time() if now is None else now
    with _LOCK:
        entry = _STORE.get(run_id)
        if entry is None:
            return None
        if now - entry.created_at > ttl:
            _STORE.pop(run_id, None)
            return None
        _STORE.move_to_end(run_id)  # LRU: доступ делает запись самой свежей
        return entry


def clear_comparisons() -> None:
    """Очистить кэш (для тестов и ручного сброса)."""
    with _LOCK:
        _STORE.clear()


def cache_size() -> int:
    with _LOCK:
        return len(_STORE)


# --- Асинхронные задачи сравнения (polling-прогресс) -------------------------
#
# Тот же in-memory контур и TTL/LRU, что и у результатов сравнения: длинный
# LLM-прогон (50-100 стр. PDF) не должен упираться в таймаут HTTP-запроса,
# поэтому статус, стадия, процент, ретраи и отмена живут в CompareJob, а UI
# опрашивает его раз в ~800 мс.

COMPARE_JOB_TTL_SECONDS = COMPARISON_TTL_SECONDS
COMPARE_JOB_MAX_ENTRIES = COMPARISON_MAX_ENTRIES
_JOBS: "OrderedDict[str, CompareJob]" = OrderedDict()


@dataclass
class CompareJob:
    """Состояние фоновой задачи сравнения (polling раз в ~800 мс)."""

    job_id: str
    status: str = "queued"        # queued | running | done | error | cancelled
    stage: str = "init"           # init|compare|discovery|grounding|verification|done|error|cancelled
    stage_label: str = "В очереди"
    done: int = 0
    total: int = 0
    percent: int = 0
    retry_attempt: int = 0
    retry_max: int = 0
    retry_wait_sec: float = 0.0
    retry_reason: str = ""
    started_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    timeout_sec: float = 900.0
    cancel_requested: bool = False
    result: Optional[dict] = None
    error: Optional[str] = None


def _purge_expired_jobs_locked(now: float, ttl: float) -> None:
    expired = [key for key, job in _JOBS.items() if now - job.started_at > ttl]
    for key in expired:
        _JOBS.pop(key, None)


def create_compare_job(
    job_id: Optional[str] = None,
    *,
    timeout_sec: float = 900.0,
    ttl: float | None = None,
    max_entries: int | None = None,
    now: float | None = None,
) -> CompareJob:
    """Создать задачу сравнения (LRU по job_id, TTL 30 минут)."""
    ttl = COMPARE_JOB_TTL_SECONDS if ttl is None else ttl
    max_entries = COMPARE_JOB_MAX_ENTRIES if max_entries is None else max_entries
    now = time.time() if now is None else now
    job = CompareJob(
        job_id=job_id or uuid.uuid4().hex,
        started_at=now,
        updated_at=now,
        timeout_sec=float(timeout_sec),
    )
    with _LOCK:
        _JOBS[job.job_id] = job
        _JOBS.move_to_end(job.job_id)
        _purge_expired_jobs_locked(now, ttl)
        while len(_JOBS) > max_entries:
            _JOBS.popitem(last=False)
    return job


def update_compare_job(
    job_id: str, *, now: float | None = None, **fields,
) -> Optional[CompareJob]:
    """Обновить поля задачи (status, stage, stage_label, done, total, percent,
    retry_attempt, retry_max, retry_wait_sec, retry_reason, cancel_requested,
    result, error). Неизвестные поля игнорируются."""
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return None
        for name, value in fields.items():
            if not hasattr(job, name):
                continue
            if name == "percent":
                try:
                    value = max(0, min(100, int(value)))
                except (TypeError, ValueError):
                    continue
            setattr(job, name, value)
        job.updated_at = time.time() if now is None else now
        return job


def get_compare_job(
    job_id: str, *, ttl: float | None = None, now: float | None = None,
) -> Optional[CompareJob]:
    """Получить задачу по job_id; None если нет или истёк TTL."""
    ttl = COMPARE_JOB_TTL_SECONDS if ttl is None else ttl
    now = time.time() if now is None else now
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return None
        if now - job.started_at > ttl:
            _JOBS.pop(job_id, None)
            return None
        _JOBS.move_to_end(job_id)  # LRU: доступ делает задачу самой свежей
        return job


def request_cancel_compare_job(
    job_id: str, *, now: float | None = None,
) -> Optional[CompareJob]:
    """Запросить отмену задачи (раннер увидит флаг перед следующим батчем)."""
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return None
        job.cancel_requested = True
        job.updated_at = time.time() if now is None else now
        return job


def is_compare_job_cancelled(job_id: str) -> bool:
    """Запрошена ли отмена задачи (False для неизвестной/истёкшей)."""
    with _LOCK:
        job = _JOBS.get(job_id)
        return bool(job and job.cancel_requested)


def serialize_compare_job(job: CompareJob, *, now: float | None = None) -> dict:
    """DTO статуса задачи для GET /compare/jobs/{job_id} (с elapsed_sec)."""
    now = time.time() if now is None else now
    if job.status in ("done", "error", "cancelled"):
        end_at = job.updated_at or now  # для терминальных статусов время фиксируется
    else:
        end_at = now
    elapsed = max(0.0, round(end_at - (job.started_at or now), 2))
    return {
        "job_id": job.job_id,
        "status": job.status,
        "stage": job.stage,
        "stage_label": job.stage_label,
        "done": int(job.done),
        "total": int(job.total),
        "percent": int(max(0, min(100, int(job.percent)))),
        "retry_attempt": int(job.retry_attempt),
        "retry_max": int(job.retry_max),
        "retry_wait_sec": float(job.retry_wait_sec or 0.0),
        "retry_reason": job.retry_reason or "",
        "started_at": job.started_at,
        "updated_at": job.updated_at,
        "elapsed_sec": elapsed,
        "timeout_sec": float(job.timeout_sec or 0.0),
        "cancel_requested": bool(job.cancel_requested),
        "error": job.error,
        "result": job.result,
    }


def clear_compare_jobs() -> None:
    """Очистить реестр задач (для тестов и ручного сброса)."""
    with _LOCK:
        _JOBS.clear()
