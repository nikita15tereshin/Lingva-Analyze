"""Очистка текста от управляющих символов перед NLP и записью в БД.

Извлечение текста из PDF (PyMuPDF) отдает мягкие переносы (\\u00ad) и
управляющие символы (\\x07 и т.п.). Они попадают в леммы, ломают уникальный
ключ uq_tokens_lemma_pos и создают «мусорные» токены, поэтому чистятся до
индексации. Модуль намеренно без тяжелых зависимостей (spaCy/fitz), чтобы
его могли импортировать и парсер, и индексатор, и слой БД.
"""

import re

# Управляющие символы C0 (кроме \t, \n, \r), DEL и мягкий перенос (\u00ad).
BAD_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad]")
_WHITESPACE_RE = re.compile(r"\s+")


def sanitize_text(value: str | None) -> str:
    """Вырезает управляющие символы/мягкий перенос, нормализует пробелы и strip."""
    if not value:
        return ""
    cleaned = BAD_CHARS_RE.sub("", value)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def clean_lemma_pos(lemma: str | None, pos: str | None) -> tuple[str, str] | None:
    """Ключ (lemma, pos) для таблицы tokens.

    Возвращает None, если после очистки лемма пустая — такие строки в tokens
    не отправляются. Пустой pos трактуется как «_» (безразлично).
    """
    clean_lemma = sanitize_text(lemma)
    if not clean_lemma:
        return None
    clean_pos = sanitize_text(pos) or "_"
    return clean_lemma, clean_pos
