"""In-memory кэш результатов сравнения документов (Этап 0 roadmap v1.1).

Хранит последний результат compare_documents + llm_items по run_id, чтобы
экспорт .xlsx не пересчитывал LLM дважды (15-30 секунд и деньги за вызов).
TTL 30 минут, LRU-лимит 50 записей. Память процесса; при переходе на
несколько воркеров/рестарт результат восстанавливается повторным compare.
"""

import hashlib
import threading
import time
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
