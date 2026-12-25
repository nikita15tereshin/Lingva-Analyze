import os
from pathlib import Path

import spacy
from dotenv import load_dotenv

from src.nlp.sanitize import sanitize_text

# .env должен быть загружен ДО чтения SPACY_MODEL: порядок импортов в
# src/api/main.py может привести к чтению переменной раньше src.db.session.
_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def _load_env_file() -> None:
    """Подгрузить .env проекта (не перезаписывая уже заданные env-переменные)."""
    if _ENV_PATH.is_file():
        load_dotenv(_ENV_PATH, override=False)


def _resolve_model_name() -> str:
    """Имя модели spaCy: SPACY_MODEL из окружения/.env, иначе de_core_news_sm."""
    _load_env_file()
    return os.getenv("SPACY_MODEL", "de_core_news_sm")


MODEL_NAME = _resolve_model_name()
DEFAULT_CHUNK_SIZE = 80_000

# Части речи, для которых восстанавливается заглавная буква немецкой леммы.
_NOUN_POS = frozenset({"NOUN", "PROPN"})

# Загружаем немецкую модель. de_core_news_sm быстрая, но грубее лемматизирует
# составные и плюральные формы (например, Kraftwagen -> Kraftwag); для точности
# переключите SPACY_MODEL=de_core_news_lg в .env (переменная читается здесь).
try:
    nlp = spacy.load(MODEL_NAME)
except OSError:
    print(
        f"Модель spaCy {MODEL_NAME} не найдена! Выполните: "
        f"python -m spacy download {MODEL_NAME}. "
        "Для точной лемматизации составных слов используйте "
        "SPACY_MODEL=de_core_news_lg."
    )
    nlp = None


def _split_text_chunks(text: str, max_chars: int = DEFAULT_CHUNK_SIZE) -> list[str]:
    """Режет длинный текст на куски <= max_chars по границам предложений/пробелов."""
    if not text or not text.strip():
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    n = len(text)
    start = 0
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            split_at = -1
            for sep in (chr(10), ". ", "! ", "? "):
                pos = text.rfind(sep, start, end)
                if pos > start + max_chars // 2:
                    split_at = max(split_at, pos + len(sep))
            if split_at == -1:
                space_pos = text.rfind(" ", start, end)
                if space_pos > start:
                    split_at = space_pos + 1
            if split_at != -1:
                end = split_at

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks


def _restore_lemma_capitalization(lemma: str, pos: str) -> str:
    """Восстановить заглавную букву леммы существительного/имени собственного.

    spaCy de_core_news_sm иногда возвращает лемму NOUN/PROPN в нижнем регистре
    (например, «vollstreckungsbeamter»). В немецком все существительные и имена
    собственные пишутся с заглавной, поэтому регистр первой буквы восстанавливается
    детерминированно. Прочие части речи (ADJ/VERB/DET/...) не трогаются.
    """
    if pos in _NOUN_POS and lemma and lemma[0].islower():
        return lemma[0].upper() + lemma[1:]
    return lemma


def process_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE,
                 page: int | None = None) -> dict:
    """
    Принимает строку текста и возвращает структуру:
    {"sentences": [{"sent_id": 0, "page": int|None,
                    "tokens": [{"word": str, "lemma": str, "pos": str}]}]}
    page — номер страницы PDF (None, если неизвестно), проставляется в каждое
    предложение (T6: привязка соответствий к источнику).
    """
    if not nlp:
        raise RuntimeError(
            f"Модель spaCy {MODEL_NAME} не загружена. Установите её или задайте "
            "SPACY_MODEL=de_core_news_lg (python -m spacy download de_core_news_lg) "
            "для корректной лемматизации составных слов."
        )

    chunks = _split_text_chunks(text, max_chars=chunk_size)
    result = {"sentences": []}
    sent_id = 0

    for doc in nlp.pipe(chunks):
        for sentence in doc.sents:
            tokens_list = []
            for token in sentence:
                if token.is_space:
                    continue
                # Управляющие символы и мягкий перенос из PDF вырезаем до того,
                # как словоформа/лемма попадет в tokens (uq_tokens_lemma_pos).
                word = sanitize_text(token.text)
                pos = sanitize_text(token.pos_) or "_"
                lemma = sanitize_text(token.lemma_)
                if not lemma:
                    lemma = word
                if not lemma:
                    continue  # пустая после очистки строка в tokens не идет
                lemma = _restore_lemma_capitalization(lemma, pos)
                tokens_list.append({
                    "word": word or lemma,
                    "lemma": lemma,
                    "pos": pos,
                })
            if tokens_list:
                result["sentences"].append({
                    "sent_id": sent_id,
                    "page": page,
                    "tokens": tokens_list,
                })
                sent_id += 1

    return result


def process_pages(pages: list[tuple[int | None, str]],
                  chunk_size: int = DEFAULT_CHUNK_SIZE) -> dict:
    """Обработать страницы по отдельности и склеить предложения (T6).

    pages — список (page_no, text) (см. extract_pages_and_normalize). Нумерация
    sent_id сквозная, каждому предложению проставляется номер его страницы.
    """
    result = {"sentences": []}
    offset = 0
    for page_no, text in pages or []:
        part = process_text(text, chunk_size=chunk_size, page=page_no)
        for sentence in part["sentences"]:
            sentence["sent_id"] = offset + sentence["sent_id"]
            result["sentences"].append(sentence)
        offset += len(part["sentences"])
    return result
