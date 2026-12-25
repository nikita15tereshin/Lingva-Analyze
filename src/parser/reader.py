import os
import io
import math
import re
from collections import Counter

import docx
import fitz  # PyMuPDF — заметно лучше PyPDF2 справляется с реальными госотчетами

from src.nlp.sanitize import dehyphenate_german, sanitize_text


def normalize_text(text: str) -> str:
    """
    Удаление лишних пробелов, управляющих символов (\x07 и т.п.) и мягкого
    переноса (\u00ad): они попадают из PDF в леммы и ломают uq_tokens_lemma_pos.
    ВАЖНО: для немецкого НЕ приводим к нижнему регистру — spaCy опирается
    на заглавные буквы при распознавании существительных.
    """
    return sanitize_text(text)


def read_txt(file_obj) -> str:
    """Извлечение текста из TXT (поддерживает путь или объект в памяти)."""
    if isinstance(file_obj, str):
        with open(file_obj, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        return file_obj.read().decode('utf-8')


def _table_to_lines(table) -> list[str]:
    """Таблицу PDF превращаем в строки 'заголовок: значение' — иначе нумерация
    колонок теряет смысл после склейки текста страницы."""
    # PyMuPDF отдает Table, содержимое которого доступно через .extract();
    # на вход может прийти и готовая матрица строк (список списков).
    rows = table.extract() if hasattr(table, "extract") else table
    rows = [
        [("" if cell is None else str(cell).strip()) for cell in row]
        for row in rows
    ]
    lines = []
    header = rows[0] if len(rows) > 1 else []
    for row in rows[1:] if len(rows) > 1 else rows:
        cells = row
        if not any(cells):
            continue
        if header and len(header) == len(cells):
            pairs = [f"{h} {v}".strip() for h, v in zip(header, cells) if v]
            lines.append("; ".join(pairs))
        else:
            lines.append(" ".join(c for c in cells if c))
    return lines


# Номер страницы: только цифры/римские (опц. тире по краям), напр. "12", "- 12 -", "iv".
_PAGE_NUMBER_RE = re.compile(
    r"^(?:[-–—]\s*)?(?:\d{1,4}|[ivxlcdm]{1,6})(?:\s*[-–—])?$", re.IGNORECASE
)
# Явный маркер страницы: "Seite 12 von 30", "Page 3 of 10".
_PAGE_OF_RE = re.compile(
    r"^(?:seite|page|p\.|s\.)\s*\d+\s*(?:von|of|/)\s*\d+$", re.IGNORECASE
)


def _is_page_number_line(line: str) -> bool:
    """Строка — номер страницы (в т.ч. 'Seite N von M', '— N —', римские)."""
    text = (line or "").strip()
    if not text or len(text) > 24:
        return False
    return bool(_PAGE_OF_RE.match(text) or _PAGE_NUMBER_RE.match(text))


# Строка оглавления с отточиями и номером страницы: "Kapitel 3 ........ 12", "Kapitel …… 12".
# Требуем и отточия (>=5 точек или >=2 «…»), и номер страницы в конце строки,
# чтобы не выкидывать обычные содержательные строки с многоточием.
_TOC_LEADER_RE = re.compile(r"(?:\.{5,}|…{2,})\s*\d{1,4}\s*$")


def _is_toc_leader_line(line: str) -> bool:
    """Строка оглавления с отточиями и номером страницы (в индекс NLP не идет)."""
    text = (line or "").strip()
    if not text:
        return False
    return bool(_TOC_LEADER_RE.search(text))


def _strip_page_furniture(pages_lines: list[list[str]]) -> list[list[str]]:
    """Pre-NLP чистка колонтитулов и номеров страниц (T7).

    pages_lines — список страниц, каждая страница = список непустых строк.
    Правила (консервативно, чтобы не потерять контент):
    - номер страницы в самой верхней/нижней строке страницы отбрасывается;
    - строка, повторяющаяся как верхняя/нижняя на >= 30% страниц (минимум 2),
      считается бегущим колонтитулом и отбрасывается;
    - служебные строки уходят в отдельный слой (не в индекс NLP).
    """
    n = len(pages_lines)
    if n == 0:
        return pages_lines
    threshold = max(2, math.ceil(n * 0.3)) if n >= 2 else n + 1
    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    for lines in pages_lines:
        if lines:
            top_counts[lines[0]] += 1
            bottom_counts[lines[-1]] += 1
    running = {
        text for text, count in top_counts.items() if count >= threshold
    } | {
        text for text, count in bottom_counts.items() if count >= threshold
    }
    cleaned: list[list[str]] = []
    for lines in pages_lines:
        if not lines:
            cleaned.append(lines)
            continue
        result = list(lines)
        if result and (_is_page_number_line(result[-1]) or result[-1] in running):
            result = result[:-1]
        if result and (_is_page_number_line(result[0]) or result[0] in running):
            result = result[1:]
        cleaned.append(result)
    return cleaned


def _compose_page_text(lines: list[str], tables: list[str]) -> str:
    """Текст страницы: строки + таблицы без дублей, затем dehyphenation (немецкие переносы).

    Табличные строки, уже присутствующие в тексте страницы, не дублируются.
    """
    body = dehyphenate_german("\n".join(lines))
    seen = set(lines)
    extra: list[str] = []
    for raw_line in tables:
        tbl = raw_line.strip()
        if not tbl or tbl in seen:
            continue
        # Короткие строки сверяем точно, длинные — еще и как подстроку текста страницы.
        if len(tbl) >= 4 and tbl in body:
            continue
        seen.add(tbl)
        extra.append(tbl)
    if extra:
        body = "\n".join(([body] if body else []) + extra)
    return body


def _extract_pdf_pages(file_obj, extract_tables: bool = True) -> list[str]:
    """Текст PDF постранично (чистка колонтитулов/номеров страниц, T7).

    Возвращает список страниц; каждая страница — текст её строк плюс таблицы.
    Строки оглавлений с отточиями отбрасываются, немецкие переносы слов
    склеиваются (dehyphenate_german) до normalize_text.
    """
    if isinstance(file_obj, str):
        with open(file_obj, "rb") as f:
            file_obj = io.BytesIO(f.read())

    doc = fitz.open(stream=file_obj.read(), filetype="pdf")
    pages_lines: list[list[str]] = []
    page_tables: list[list[str]] = []
    for page in doc:
        raw = page.get_text("text") or ""
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        pages_lines.append([ln for ln in lines if not _is_toc_leader_line(ln)])
        tables: list[str] = []
        if extract_tables:
            try:
                for tbl in page.find_tables().tables:
                    tables.extend(_table_to_lines(tbl))
            except Exception:
                pass  # если разбор таблиц не удался, ограничиваемся обычным текстом
        page_tables.append(tables)
    doc.close()

    cleaned = _strip_page_furniture(pages_lines)
    pages: list[str] = []
    for lines, tables in zip(cleaned, page_tables):
        pages.append(_compose_page_text(lines, tables))
    return pages


def read_pdf(file_obj, extract_tables: bool = True) -> str:
    """Извлечение текста из PDF через PyMuPDF, таблицы — отдельно построчно.

    T7: перед склейкой отбрасываются номера страниц и бегущие колонтитулы
    (в «служебный» слой, не в индекс NLP), чтобы они не засоряли лексику.
    """
    return "\n".join(_extract_pdf_pages(file_obj, extract_tables=extract_tables))


def read_docx(file_obj) -> str:
    """Извлечение текста из DOCX: абзацы плюс таблицы (строки через ';')."""
    if isinstance(file_obj, str):
        with open(file_obj, "rb") as f:
            file_obj = io.BytesIO(f.read())

    doc = docx.Document(file_obj)
    text = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                text.append("; ".join(cells))
    return " ".join(text)


def extract_and_normalize(file_obj, filename: str, normalize: bool = True, extract_tables: bool = True) -> str:
    """
    Главная функция: определяет формат файла по имени,
    читает его из памяти или с диска и нормализует.
    """
    ext = os.path.splitext(filename)[1].lower()

    if ext == '.txt':
        raw_text = read_txt(file_obj)
    elif ext == '.pdf':
        raw_text = read_pdf(file_obj, extract_tables=extract_tables)
    elif ext == '.docx':
        raw_text = read_docx(file_obj)
    else:
        raise ValueError(f"Формат файла {ext} не поддерживается. Используйте TXT, PDF или DOCX.")

    if normalize:
        return normalize_text(raw_text)

    return raw_text


def extract_pages_and_normalize(file_obj, filename: str, normalize: bool = True,
                                extract_tables: bool = True) -> list[tuple[int | None, str]]:
    """Текст постранично [(page_no, text), ...] для привязки к источнику (T6).

    Для PDF — по страницам (1-based); для TXT/DOCX — одна запись (page=None).
    """
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        pages = _extract_pdf_pages(file_obj, extract_tables=extract_tables)
        result: list[tuple[int | None, str]] = [
            (i + 1, text) for i, text in enumerate(pages)
        ]
    elif ext == ".txt":
        result = [(None, read_txt(file_obj))]
    elif ext == ".docx":
        result = [(None, read_docx(file_obj))]
    else:
        raise ValueError(f"Формат файла {ext} не поддерживается. Используйте TXT, PDF или DOCX.")
    if normalize:
        result = [(page_no, normalize_text(text)) for page_no, text in result]
    return result


if __name__ == "__main__":
    print("Модуль парсера готов к работе! Поддерживает: TXT, PDF (PyMuPDF + таблицы), DOCX.")
