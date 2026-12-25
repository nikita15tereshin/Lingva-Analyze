"""Очистка текста от управляющих символов перед NLP и записью в БД.

Извлечение текста из PDF (PyMuPDF) отдает мягкие переносы (\\u00ad),
управляющие символы (\\x07, C1 и т.п.) и zero-width символы. Они попадают в
леммы, ломают уникальный ключ uq_tokens_lemma_pos и создают «мусорные» токены,
поэтому чистятся до индексации. Модуль намеренно без тяжелых зависимостей
(spaCy/fitz), чтобы его могли импортировать и парсер, и индексатор, и слой БД.
"""

import re

# Управляющие символы C0 (кроме \t, \n, \r), DEL + C1 (\x7f-\x9f),
# мягкий перенос (\u00ad) и zero-width символы (\u200b, \u200c, \u200d, \ufeff).
BAD_CHARS_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u00ad\u200b\u200c\u200d\ufeff]"
)
# Мягкий перенос на границе строки: «Bundes\xad\namt» -> «Bundesamt».
# Обязательно ДО схлопывания \s+, иначе перевод строки станет пробелом и слово
# разорвется на «Bundes amt».
_SOFT_HYPHEN_BREAK_RE = re.compile(r"\u00ad\s*\n\s*")
_WHITESPACE_RE = re.compile(r"\s+")

# Дефисы, которыми PDF разрывает слово на границе строк: ASCII hyphen,
# U+2010 HYPHEN, U+2011 NON-BREAKING HYPHEN.
_HYPHEN_CLASS = "-\u2010\u2011"
# Перенос после буквы: «aus-\nländerrechtliche». Перед дефисом обязана стоять
# буква, поэтому тире, окруженное пробелами (« – », « - »), не затрагивается.
_DEHYPHEN_RE = re.compile(
    rf"(?<=[A-Za-zÄÖÜäöüß])(?P<hyphen>[{_HYPHEN_CLASS}])[ \t]*\r?\n[ \t]*"
)
# Ergänzungsbindestrich (висячий дефис): «Ein-\nund Ausreise» -> «Ein- und Ausreise».
# Союз/связка должны идти целым словом: «Wort-\nuntergang» склеивается как перенос.
_CONJUNCTION_RE = re.compile(r"^(?:und|oder|bzw\.|sowie|bis)(?!\w)", re.IGNORECASE)
# Продолжение со строчной немецкой буквы -> склейка без дефиса.
_LOWER_START_RE = re.compile(r"^[a-zäöüß]")
# Продолжение с заглавной буквы -> дефис сохраняется: «IT-\nAbteilung» -> «IT-Abteilung».
_UPPER_START_RE = re.compile(r"^[A-ZÄÖÜ]")


def sanitize_text(value: str | None) -> str:
    """Вырезает управляющие/zero-width символы и мягкий перенос, нормализует пробелы и strip."""
    if not value:
        return ""
    # \xa0 (NBSP) — это пробел, а не мусор: приводим к обычному пробелу.
    cleaned = value.replace("\xa0", " ")
    # Мягкий перенос на границе строки убираем вместе с переводом строки,
    # пока \s+ еще не превратил его в пробел.
    cleaned = _SOFT_HYPHEN_BREAK_RE.sub("", cleaned)
    cleaned = BAD_CHARS_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def dehyphenate_german(text: str) -> str:
    """Склеивает немецкие переносы слов на границе строк (PDF dehyphenation).

    Вызывается на постраничном тексте до normalize_text/sanitize_text, пока
    переводы строк живы (после схлопывания пробелов перенос уже не отличить
    от обычного пробела).
    Правила:
    - дефис перед союзом/связкой (und, oder, bzw., sowie, bis) — это
      Ergänzungsbindestrich, а не перенос: «Ein-\nund Ausreise» -> «Ein- und Ausreise»;
    - продолжение со строчной буквы — слово склеивается без дефиса:
      «aus-\nländerrechtliche» -> «ausländerrechtliche»;
    - продолжение с заглавной буквы — дефис сохраняется без пробела:
      «IT-\nAbteilung» -> «IT-Abteilung».
    """
    if not text or "\n" not in text:
        return text or ""

    def _replace(match: re.Match) -> str:
        hyphen = match.group("hyphen")
        rest = match.string[match.end():]
        if _CONJUNCTION_RE.match(rest):
            return f"{hyphen} "
        if _LOWER_START_RE.match(rest):
            return ""
        if _UPPER_START_RE.match(rest):
            return hyphen
        # Неопределенный случай (цифра, кавычка и т.п.): дефис без пробела.
        return hyphen

    return _DEHYPHEN_RE.sub(_replace, text)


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
