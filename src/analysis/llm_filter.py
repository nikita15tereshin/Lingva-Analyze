"""LLM-фильтрация попаданий матрицы параметров (P1, P3, P9).

P1 (долженствование) и P3 (возможность/вероятность) — батчами по
предложениям: LLM оставляет только те, где модальный глагол употреблён в
целевом значении. P9 (феминитивы -in/-innen) — уникальные найденные слова
с одним примером контекста: LLM отделяет реальные обозначения лиц женского
рода (Lehrerin, Polizistin, Beamtinnen) от слов с омонимичным окончанием
(Berlin, Medizin, Termin, Disziplin, Beginn, Gewinn).

Вердикт пишется в Hit.resolution: llm — прошло фильтр, llm_rejected —
отсеяно (такие попадания исключаются из статистики и контекстов, но остаются
в БД, чтобы фильтр можно было сбросить и показать счётчик «осталось X из Y»).

Страховка P1/P3: в LLM уходят только хиты модальных глаголов (MODAL_VERBS);
не-модальные маркеры (erforderlich, notwendig, wahrscheinlich, vielleicht,
wohl) не проверяются и не отсеиваются.
"""

from sqlalchemy import func
from sqlalchemy.orm import Session

from src.db.models import Hit, QueryParameter, Sentence
from src.query.engine import REJECTED_RESOLUTION

LLM_ACCEPTED = "llm"
DEFAULT_BATCH_SIZE = 20
# Параметр -> режим LLM-фильтрации (что именно проверяет LLM).
LLM_FILTER_MODES = {
    "P1": "deontic",
    "P3": "possibility",
    "P9": "feminine",
}

# Критерий для батчей предложений (P1/P3). Формулировка соответствует ТЗ.
SENTENCE_CRITERIA = {
    "deontic": (
        "Ты эксперт по немецкой модальности. Ниже предложения из официальных "
        "документов DE/AT/CH, в которых найден модальный глагол (sollen, "
        "müssen, dürfen, mögen, können) или слово долженствования "
        "(erforderlich, notwendig).\n"
        "Оставь ТОЛЬКО те предложения, где модальный глагол (или слово "
        "долженствования) употреблён именно в значении долженствования / "
        "предписания / обязательства (deontische Modalität: Verpflichtung, "
        "Gebot, Vorschrift). Отсеивай эпистемическое употребление "
        "(предположение, вероятность), разрешение и способность.\n\n"
    ),
    "possibility": (
        "Ты эксперт по немецкой модальности. Ниже предложения из официальных "
        "документов DE/AT/CH, в которых найден модальный глагол (müssen, "
        "dürfen, können, mögen) или маркер вероятности (wahrscheinlich, "
        "vielleicht, wohl).\n"
        "Оставь ТОЛЬКО те предложения, где модальный глагол употреблён в "
        "значении возможности, вероятности, предположения или эпистемической / "
        "потенциальной модальности, а также предложения с маркером вероятности "
        "(wahrscheinlich, vielleicht, wohl), выражающим предположение. "
        "Отсеивай долженствование, предписание и разрешение как строгую норму.\n\n"
    ),
}

FEMININE_CRITERIA = (
    "Ты эксперт по немецкой морфологии и гендерной лексике. Ниже слова из "
    "немецкоязычных официальных документов (DE/AT/CH), оканчивающиеся на "
    "-in или -innen.\n"
    "Определи, какие из них — реальные феминитивы, то есть обозначения лиц "
    "женского пола (Lehrerin, Polizistin, Beamtinnen, Bürgerin), а какие — "
    "слова с омонимичным окончанием (Berlin, Medizin, Termin, Disziplin, "
    "Beginn, Gewinn) или иные не-феминитивы (предметы, понятия).\n\n"
)

_TRUE_VALUES = {"yes", "y", "ja", "да", "1", "true", "keep", "оставить"}
_FALSE_VALUES = {"no", "n", "nein", "нет", "0", "false", "drop", "reject", "отсеять"}
_CONTEXT_LIMIT = 300

# Страховка P1/P3: в LLM на проверку модального значения уходят только хиты
# модальных глаголов. Не-модальные маркеры (erforderlich/notwendig в P1,
# wahrscheinlich/vielleicht/wohl в P3) остаются без отсева — иначе модель
# выкидывает их из-за отсутствия модального глагола в предложении.
MODAL_VERBS = frozenset({"sollen", "müssen", "dürfen", "mögen", "können"})


def is_modal_hit(hit: Hit) -> bool:
    """True, если хит пришёл от модального глагола (lemma в marker/word_form)."""
    marker = (hit.matched_marker or "").strip().lower()
    if marker in MODAL_VERBS:
        return True
    return False


def _resolve_llm_call(llm_call):
    """Внешний llm_call (для тестов) либо настроенный провайдер из настроек."""
    if llm_call is not None:
        return llm_call
    from src.analysis.llm import _not_configured_message, complete_once
    from src.analysis.settings import load_raw

    if not load_raw().get("api_key"):
        raise RuntimeError(_not_configured_message())
    return complete_once


def _hits_in_scope(db: Session, parameter_code: str,
                   document_id: int | None = None,
                   only_modal: bool = False) -> list[tuple[Hit, str]]:
    """Попадания параметра с текстом предложения (отсеянные LLM не берём).

    only_modal=True (P1/P3) — оставляет только хиты модальных глаголов:
    не-модальные маркеры в LLM не отправляются и не отсеиваются.
    """
    q = (
        db.query(Hit, Sentence.text)
        .join(Sentence, Hit.sentence_id == Sentence.id)
        .join(QueryParameter, Hit.parameter_id == QueryParameter.id)
        .filter(
            QueryParameter.code == parameter_code,
            func.coalesce(Hit.resolution, "") != REJECTED_RESOLUTION,
        )
        .order_by(Hit.id)
    )
    if document_id is not None:
        q = q.filter(Hit.document_id == document_id)
    rows = [(hit, text or "") for hit, text in q.all()]
    if only_modal:
        rows = [(hit, text) for hit, text in rows if is_modal_hit(hit)]
    return rows


def parse_verdicts(raw: str) -> dict[int, bool]:
    """Разбор ответов LLM вида 'N=12: yes' / 'N=12: no' в {номер: True/False}."""
    verdicts: dict[int, bool] = {}
    for line in (raw or "").splitlines():
        cleaned = line.strip().lower().replace("n=", "")
        cleaned = cleaned.lstrip("-•* ").strip()
        if ":" not in cleaned:
            continue
        num, _, value = cleaned.partition(":")
        try:
            idx = int(num.strip())
        except ValueError:
            continue
        verdict = value.strip().strip(".!?").strip()
        if verdict in _TRUE_VALUES:
            verdicts[idx] = True
        elif verdict in _FALSE_VALUES:
            verdicts[idx] = False
    return verdicts


def build_sentence_filter_prompt(items: list[dict], mode: str) -> str:
    """Промпт батча предложений для P1/P3 (items: hit_id, word_form, marker, sentence)."""
    criteria = SENTENCE_CRITERIA.get(mode)
    if criteria is None:
        raise ValueError(f"Неизвестный режим LLM-фильтрации: {mode}")
    lines = [
        f"N={item['hit_id']} | словоформа: {item.get('word_form') or '—'} | "
        f"маркер: {item.get('marker') or '—'} | "
        f"предложение: {item.get('sentence') or ''}"
        for item in items
    ]
    return (
        criteria
        + "\n".join(lines)
        + "\n\nДля каждого предложения ответь строго одной строкой формата "
          "'N=<номер>: yes' (оставить) или 'N=<номер>: no' (отсеять). Без пояснений."
    )


def build_feminine_prompt(items: list[dict]) -> str:
    """Промпт уникальных слов P9 с одним примером контекста на слово."""
    lines = [
        f"N={item['index']} | слово: {item['word']} | "
        f"контекст: {item.get('context') or '—'}"
        for item in items
    ]
    return (
        FEMININE_CRITERIA
        + "\n".join(lines)
        + "\n\nДля каждого слова ответь строго одной строкой формата "
          "'N=<номер>: yes' (феминитив) или 'N=<номер>: no' (не феминитив). "
          "Без пояснений."
    )


def _apply_verdict(hit: Hit, keep: bool, stats: dict) -> None:
    if keep:
        hit.resolution = LLM_ACCEPTED
        stats["kept"] += 1
    else:
        hit.resolution = REJECTED_RESOLUTION
        stats["rejected"] += 1


def filter_sentences_by_llm(db: Session, parameter_code: str, mode: str,
                            document_id: int | None = None, llm_call=None,
                            batch_size: int | None = None) -> dict:
    """P1/P3: батчами по предложениям оставляет только целевое употребление модальности.

    В LLM уходят только хиты модальных глаголов (MODAL_VERBS); не-модальные
    маркеры (erforderlich, notwendig / wahrscheinlich, vielleicht, wohl)
    не проверяются и не отсеиваются.
    """
    rows = _hits_in_scope(db, parameter_code, document_id, only_modal=True)
    stats = {
        "mode": mode,
        "total": len(rows),
        "checked": len(rows),
        "kept": 0,
        "rejected": 0,
        "batches": 0,
        "failed_batches": 0,
        "skipped": 0,
    }
    if not rows:
        return stats

    caller = _resolve_llm_call(llm_call)
    size = max(1, int(batch_size or DEFAULT_BATCH_SIZE))

    for start in range(0, len(rows), size):
        batch = rows[start:start + size]
        items = [
            {
                "hit_id": hit.id,
                "word_form": hit.word_form,
                "marker": hit.matched_marker,
                "sentence": text,
            }
            for hit, text in batch
        ]
        prompt = build_sentence_filter_prompt(items, mode)
        stats["batches"] += 1
        try:
            answer = caller(prompt)
        except Exception:  # noqa: BLE001 — сбой батча не должен терять остальные
            stats["failed_batches"] += 1
            continue
        verdicts = parse_verdicts(answer)
        for hit, _text in batch:
            if hit.id not in verdicts:
                stats["skipped"] += 1
                continue
            _apply_verdict(hit, verdicts[hit.id], stats)

    db.commit()
    return stats


def _unique_feminine_words(rows: list[tuple[Hit, str]]) -> list[dict]:
    """Уникальные слова P9 (case-insensitive) + первый пример контекста."""
    seen: dict[str, dict] = {}
    for hit, text in rows:
        word = (hit.word_form or "").strip()
        if not word:
            continue
        key = word.lower()
        if key in seen:
            continue
        context = (text or "").strip()
        if len(context) > _CONTEXT_LIMIT:
            context = context[:_CONTEXT_LIMIT].rstrip() + "…"
        seen[key] = {"word": word, "context": context}
    return [seen[key] for key in sorted(seen)]


def filter_feminine_hits(db: Session, parameter_code: str,
                         document_id: int | None = None, llm_call=None,
                         batch_size: int | None = None) -> dict:
    """P9: LLM подтверждает реальные феминитивы, омонимы (Berlin, Medizin) отсеиваются."""
    rows = _hits_in_scope(db, parameter_code, document_id)
    stats = {
        "mode": "feminine",
        "total": len(rows),
        "kept": 0,
        "rejected": 0,
        "words": 0,
        "batches": 0,
        "failed_batches": 0,
        "skipped": 0,
    }
    if not rows:
        return stats

    caller = _resolve_llm_call(llm_call)
    words = _unique_feminine_words(rows)
    stats["words"] = len(words)
    size = max(1, int(batch_size or DEFAULT_BATCH_SIZE))

    verdict_by_word: dict[str, bool] = {}
    for start in range(0, len(words), size):
        chunk = words[start:start + size]
        items = [
            {"index": start + offset + 1, "word": item["word"], "context": item["context"]}
            for offset, item in enumerate(chunk)
        ]
        prompt = build_feminine_prompt(items)
        stats["batches"] += 1
        try:
            answer = caller(prompt)
        except Exception:  # noqa: BLE001 — сбой батча не должен терять остальные
            stats["failed_batches"] += 1
            continue
        verdicts = parse_verdicts(answer)
        for item in items:
            if item["index"] in verdicts:
                verdict_by_word[item["word"].lower()] = verdicts[item["index"]]

    for hit, _text in rows:
        key = (hit.word_form or "").strip().lower()
        if key not in verdict_by_word:
            stats["skipped"] += 1
            continue
        _apply_verdict(hit, verdict_by_word[key], stats)

    db.commit()
    return stats


def run_llm_filter(db: Session, parameter_code: str,
                   document_id: int | None = None, llm_call=None,
                   batch_size: int | None = None) -> dict:
    """Запуск LLM-фильтрации по коду параметра (P1, P3, P9)."""
    mode = LLM_FILTER_MODES.get(parameter_code)
    if mode is None:
        supported = ", ".join(sorted(LLM_FILTER_MODES))
        raise ValueError(
            f"LLM-фильтрация не поддерживается для параметра {parameter_code} "
            f"(доступно: {supported})"
        )
    if mode == "feminine":
        stats = filter_feminine_hits(
            db, parameter_code, document_id=document_id,
            llm_call=llm_call, batch_size=batch_size,
        )
    else:
        stats = filter_sentences_by_llm(
            db, parameter_code, mode, document_id=document_id,
            llm_call=llm_call, batch_size=batch_size,
        )
    stats["parameter"] = parameter_code
    stats.update(filter_state(db, parameter_code, document_id=document_id))
    return stats


def filter_state(db: Session, parameter_code: str,
                 document_id: int | None = None) -> dict:
    """Состояние LLM-фильтра параметра: всего, осталось, отсеяно, активен ли."""
    mode = LLM_FILTER_MODES.get(parameter_code)
    state = {
        "supported": mode is not None,
        "mode": mode,
        "total": 0,
        "kept": 0,
        "rejected": 0,
        "remaining": 0,
        "active": False,
    }
    if mode is None:
        return state
    q = (
        db.query(Hit.resolution, func.count(Hit.id))
        .join(QueryParameter, Hit.parameter_id == QueryParameter.id)
        .filter(QueryParameter.code == parameter_code)
    )
    if document_id is not None:
        q = q.filter(Hit.document_id == document_id)
    counts = {resolution: count for resolution, count in q.group_by(Hit.resolution).all()}
    total = sum(counts.values())
    rejected = counts.get(REJECTED_RESOLUTION, 0)
    state.update({
        "total": total,
        "kept": counts.get(LLM_ACCEPTED, 0),
        "rejected": rejected,
        "remaining": total - rejected,
        "active": rejected > 0,
    })
    return state


def reset_llm_filter(db: Session, parameter_code: str,
                     document_id: int | None = None) -> dict:
    """Сброс LLM-фильтра: возвращает resolution отобранных/отсеянных попаданий в NULL."""
    if parameter_code not in LLM_FILTER_MODES:
        supported = ", ".join(sorted(LLM_FILTER_MODES))
        raise ValueError(
            f"LLM-фильтрация не поддерживается для параметра {parameter_code} "
            f"(доступно: {supported})"
        )
    q = (
        db.query(Hit.id)
        .join(QueryParameter, Hit.parameter_id == QueryParameter.id)
        .filter(
            QueryParameter.code == parameter_code,
            Hit.resolution.in_([LLM_ACCEPTED, REJECTED_RESOLUTION]),
        )
    )
    if document_id is not None:
        q = q.filter(Hit.document_id == document_id)
    ids = [row[0] for row in q.all()]
    restored = 0
    if ids:
        restored = (
            db.query(Hit)
            .filter(Hit.id.in_(ids))
            .update({Hit.resolution: None}, synchronize_session=False)
        )
    db.commit()
    result = {"parameter": parameter_code, "restored": restored}
    result.update(filter_state(db, parameter_code, document_id=document_id))
    return result
