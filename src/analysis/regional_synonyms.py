from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

from src.analysis.compare import find_unique_lemmas

ALLOWED_POS = {"NOUN", "PROPN", "VERB", "ADJ"}

# Группы POS-совместимости: NOUN/PROPN образуют одну группу NOM,
# VERB и ADJ — отдельные группы.
POS_COMPAT_GROUPS = {"NOUN": "NOM", "PROPN": "NOM", "VERB": "VERB", "ADJ": "ADJ"}
# Заглушки POS (нет разметки / термин) совместимы с любой группой.
POS_WILDCARD = {"_", "TERM", ""}

# Размер батча для embedder.encode: позволяет отдавать прогресс (stage, done, total).
_ENCODE_CHUNK_SIZE = 64


def _notify_progress(progress: Any, stage: str, done: int, total: int) -> None:
    """Прогресс-колбэк (stage, done, total); без колбэка — no-op."""
    if progress is None:
        return
    try:
        progress(stage, done, total)
    except Exception:
        pass  # индикация прогресса не должна ронять скоринг


def _encode_batched(embedder: Any, texts: list[str], stage: str, progress: Any) -> np.ndarray:
    """Эмбеддинги батчами; с колбэком сообщает (stage, done, total) после батча.

    Без колбэка — один вызов encode: результат идентичен (батчи не влияют на
    нормированные эмбеддинги), только без промежуточной индикации.
    """
    if not texts:
        return np.zeros((0, 0), dtype="float32")
    if progress is None:
        return np.asarray(
            embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        )
    total = len(texts)
    chunks: list[np.ndarray] = []
    done = 0
    for start in range(0, total, _ENCODE_CHUNK_SIZE):
        part = texts[start:start + _ENCODE_CHUNK_SIZE]
        chunks.append(np.asarray(
            embedder.encode(part, normalize_embeddings=True, show_progress_bar=False)
        ))
        done += len(part)
        _notify_progress(progress, stage, done, total)
    return np.vstack(chunks)


def _pos_group(pos: Any) -> str | None:
    """Группа POS-совместимости; None — заглушка, совместимая с любой группой."""
    if pos is None:
        return None
    tag = str(pos).strip()
    if not tag or tag in POS_WILDCARD:
        return None
    tag = tag.upper()
    if not tag or tag in POS_WILDCARD:
        return None
    return POS_COMPAT_GROUPS.get(tag, tag)


def pos_compatible(pos_a: Any, pos_b: Any) -> bool:
    """Совместимы ли POS пары кандидатов (заглушки совместимы со всеми)."""
    group_a = _pos_group(pos_a)
    group_b = _pos_group(pos_b)
    if group_a is None or group_b is None:
        return True
    return group_a == group_b


def normalize_ss(word: str) -> str:
    """Орфографическая нормализация ß <-> ss БЕЗ умлаутов.

    Швейцарский вариант немецкого в норме не использует ß (DE и AT используют).
    Умлауты (ä/ö/ü) здесь НЕ схлопываются: это отдельное явление транслитерации,
    а не национальный орфографический вариант, поэтому их смешивать нельзя.
    """
    return word.lower().replace("ß", "ss")


def normalize_umlaut(word: str) -> str:
    """Транслитерация умлаутов (ä->ae, ö->oe, ü->ue), отдельно от ß <-> ss."""
    return (
        word.lower()
        .replace("ä", "ae")
        .replace("ö", "oe")
        .replace("ü", "ue")
    )


def normalize_ortho(word: str) -> str:
    """Полная нормализация (ß->ss + умлауты). Оставлено для обратной совместимости."""
    return normalize_umlaut(normalize_ss(word))


def detect_ortho_pairs(words_a: list[str], words_b: list[str]) -> list[dict[str, Any]]:
    norm_b = {normalize_ss(w): w for w in words_b}
    pairs: list[dict[str, Any]] = []
    for wa in words_a:
        na = normalize_ss(wa)
        wb = norm_b.get(na)
        if wb and wa.lower() != wb.lower():
            pairs.append({
                "kind": "orthographic",
                "word_a": wa,
                "word_b": wb,
                "confidence": "ORTHOGRAPHIC",
                "cos": 1.0,
                "margin": 0.0,
                "mutual": True,
            })
    return pairs


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def build_lemma_records_from_text(nlp: Any, text: str) -> dict[str, dict[str, Any]]:
    sentences = split_sentences(text)
    counts: Counter[str] = Counter()
    contexts: dict[str, str] = {}
    pos_map: dict[str, str] = {}

    for idx, sent in enumerate(sentences):
        doc = nlp(sent)
        window = " ".join(sentences[max(0, idx - 1) : min(len(sentences), idx + 2)])
        for tok in doc:
            if tok.is_alpha and tok.pos_ in ALLOWED_POS and len(tok.lemma_) > 1:
                lemma = tok.lemma_.lower()
                counts[lemma] += 1
                contexts.setdefault(lemma, window)
                pos_map.setdefault(lemma, tok.pos_)

    return {
        lemma: {
            "lemma": lemma,
            "pos": pos_map[lemma],
            "freq": counts[lemma],
            "context": contexts[lemma],
        }
        for lemma in counts
    }


def _format_context_prompt(lemma: str, meta: dict[str, Any]) -> str:
    pos = meta.get("pos") or "TERM"
    ctx = meta.get("context") or lemma
    return f"{lemma} ({pos}): {ctx}"


def pool_item_words(item: dict[str, Any]) -> tuple[str | None, str | None]:
    """Слова пары элемента пула: vector_pair (word_a/word_b) или rare_probe."""
    kind = (item.get("kind") or "").strip()
    if kind == "vector_pair":
        return item.get("word_a"), item.get("word_b")
    if kind == "rare_probe":
        return item.get("word"), item.get("nearest_in_a")
    return None, None


def item_pair_key(item: dict[str, Any]) -> frozenset[str] | None:
    """Точный ключ пары элемента пула: frozenset({a.lower(), b.lower()}).

    None — если у элемента не две заполненные стороны (дублировать нечего).
    """
    word_a, word_b = pool_item_words(item)
    pair = frozenset(w.lower() for w in (word_a, word_b) if w)
    return pair if len(pair) == 2 else None


def _pool_pair_keys(items: list[dict[str, Any]]) -> set[frozenset[str]]:
    """Пары (lowercase) элементов llm_pool — только точное совпадение пары."""
    pairs: set[frozenset[str]] = set()
    for item in items:
        key = item_pair_key(item)
        if key is not None:
            pairs.add(key)
    return pairs


def rank_semantic_candidates(
    embedder: Any,
    records_a: dict[str, dict[str, Any]],
    records_b: dict[str, dict[str, Any]],
    *,
    llm_ratio: float = 0.05,
    min_llm_items: int = 3,
    rare_share: float = 0.25,
    # 0.0 = чистый контекстный скоринг (bge-m3 по контексту работает лучше;
    # вес 0.70 на отдельную лемму даёт регрессию на DE/AT бенчмарке).
    word_weight: float = 0.0,
    progress: Any = None,
) -> dict[str, Any]:
    diff = find_unique_lemmas(records_a, records_b)
    uniq_a = diff["unique_A"]
    uniq_b = diff["unique_B"]
    total_uniq = len(uniq_a) + len(uniq_b)

    ortho_pairs = detect_ortho_pairs(uniq_a, uniq_b)
    ortho_a = {p["word_a"] for p in ortho_pairs}
    ortho_b = {p["word_b"] for p in ortho_pairs}

    cand_a = [w for w in uniq_a if w not in ortho_a]
    cand_b = [w for w in uniq_b if w not in ortho_b]

    if not cand_a or not cand_b or total_uniq == 0:
        return {
            "total_unique": total_uniq,
            "orthographic": ortho_pairs,
            "llm_pool": [],
            "deferred_pool": [],
        }

    prompts_a = [_format_context_prompt(w, records_a[w]) for w in cand_a]
    prompts_b = [_format_context_prompt(w, records_b[w]) for w in cand_b]

    # Слово и контекст кодируются раздельно: чистая лексическая близость
    # (лемма vs лемма) не размывается предложением, а контекст входит
    # отдельным слагаемым с весом (1 - word_weight).
    # Кодируем только тот канал, который реально участвует в скоринге:
    # при weight == 0.0 чистые леммы (cand_a/cand_b) не эмбеддим,
    # при weight == 1.0 не эмбеддим контекстные промпты.
    weight = min(max(float(word_weight), 0.0), 1.0)
    sim = None
    if weight > 0.0:
        emb_word_a = _encode_batched(embedder, cand_a, "embed_words_a", progress)
        emb_word_b = _encode_batched(embedder, cand_b, "embed_words_b", progress)
        sim = weight * (emb_word_a @ emb_word_b.T)
    if weight < 1.0:
        emb_ctx_a = _encode_batched(embedder, prompts_a, "embed_contexts_a", progress)
        emb_ctx_b = _encode_batched(embedder, prompts_b, "embed_contexts_b", progress)
        ctx_sim = (1.0 - weight) * (emb_ctx_a @ emb_ctx_b.T)
        sim = ctx_sim if sim is None else sim + ctx_sim

    # Матрица POS-совместимости: несовместимые пары (например, NOUN ~ VERB)
    # маскируются, чтобы не перехватывать чужих партнёров.
    compat = np.array(
        [
            [
                pos_compatible(records_a[wa].get("pos"), records_b[wb].get("pos"))
                for wb in cand_b
            ]
            for wa in cand_a
        ],
        dtype=bool,
    )
    masked_sim = np.where(compat, sim, -1.0)
    best_a_for_b = np.argmax(masked_sim, axis=0)

    vector_pairs: list[dict[str, Any]] = []
    matched_b: set[int] = set()

    for i, wa in enumerate(cand_a):
        if not bool(compat[i].any()):
            continue  # нет ни одного POS-совместимого кандидата на другой стороне
        order = np.argsort(masked_sim[i])[::-1]
        j1 = int(order[0])
        if not bool(compat[i, j1]):
            continue
        s1 = float(masked_sim[i, j1])
        if s1 < 0.0:
            continue  # лучший POS-совместимый скор отрицателен — пара не создаётся
        s2 = 0.0
        for j in order[1:]:
            if bool(compat[i, int(j)]):
                s2 = float(masked_sim[i, int(j)])
                break
        margin = round(s1 - s2, 4)
        mutual = bool(int(best_a_for_b[j1]) == i)

        if s1 >= 0.62 or (mutual and s1 >= 0.56 and margin >= 0.03):
            conf = "HIGH"
        elif s1 >= 0.50:
            conf = "MEDIUM"
        else:
            conf = "LOW"

        matched_b.add(j1)
        vector_pairs.append({
            "kind": "vector_pair",
            "word_a": wa,
            "word_b": cand_b[j1],
            "cos": round(s1, 4),
            "margin": margin,
            "mutual": mutual,
            "confidence": conf,
            "context_a": records_a[wa].get("context", ""),
            "context_b": records_b[cand_b[j1]].get("context", ""),
        })

    rare_probes: list[dict[str, Any]] = []
    for j, wb in enumerate(cand_b):
        freq_b = int(records_b[wb].get("freq", 1))
        if j not in matched_b or freq_b == 1:
            column = masked_sim[:, j]
            top_i = int(np.argmax(column))
            if not bool(compat[top_i, j]):
                continue  # нет POS-совместимого кандидата на стороне A
            if float(column[top_i]) < 0.0:
                continue  # лучший POS-совместимый скор отрицателен
            rare_probes.append({
                "kind": "rare_probe",
                "word": wb,
                "nearest_in_a": cand_a[top_i],
                "cos": round(float(column[top_i]), 4),
                "freq": freq_b,
                "confidence": "RARE_PROBE",
                "context": records_b[wb].get("context", ""),
            })

    conf_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    vector_pairs.sort(
        key=lambda x: (
            0 if x.get("mutual") else 1,
            conf_rank[x["confidence"]],
            -x["cos"],
            -x["margin"],
        )
    )

    budget = max(min_llm_items, math.ceil(total_uniq * llm_ratio))
    rare_quota = int(round(budget * rare_share)) if (rare_probes and budget >= 4) else 0
    vector_quota = max(1, budget - rare_quota)

    selected_vector = vector_pairs[:vector_quota]
    used_words = {
        w
        for item in selected_vector
        for w in (item.get("word_a"), item.get("word_b"))
        if w
    }
    filtered_rare = [item for item in rare_probes if item.get("word") not in used_words]
    filtered_rare.sort(key=lambda x: (x["freq"], -x["cos"]))

    selected_rare = filtered_rare[:rare_quota]
    remaining_rare = filtered_rare[rare_quota:]

    llm_pool = selected_vector + selected_rare
    # Одна и та же ПАРА не должна попадать одновременно в llm_pool и
    # deferred_pool. Исключаем только точное совпадение пары слов (lowercase),
    # отдельные слова не исключаем — иначе теряются запасные пары.
    covered_pairs = _pool_pair_keys(llm_pool)
    deferred_pool = [
        {**item, "confidence": "DEFERRED"}
        for item in (vector_pairs[vector_quota:] + remaining_rare)
        if item_pair_key(item) not in covered_pairs
    ]

    return {
        "total_unique": total_uniq,
        "llm_budget": budget,
        "orthographic": ortho_pairs,
        "llm_pool": llm_pool,
        "deferred_pool": deferred_pool,
    }
