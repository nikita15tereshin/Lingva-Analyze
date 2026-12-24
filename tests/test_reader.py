import io
import fitz
import pytest

from src.parser.reader import extract_and_normalize, normalize_text, read_pdf


def test_extract_txt_from_path(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("Die   Bundeswehr   übt.\nNeuer Absatz.", encoding="utf-8")
    text = extract_and_normalize(str(f), "doc.txt")
    assert text == "Die Bundeswehr übt. Neuer Absatz."


def test_extract_txt_from_stream():
    stream = io.BytesIO("Das ist ein Test.".encode("utf-8"))
    text = extract_and_normalize(stream, "doc.txt")
    assert text == "Das ist ein Test."


def test_extract_docx():
    import docx as python_docx

    d = python_docx.Document()
    d.add_paragraph("Erster Absatz.")
    d.add_paragraph("Zweiter Absatz mit Wort Bundesheer.")
    buf = io.BytesIO()
    d.save(buf)
    buf.seek(0)

    text = extract_and_normalize(buf, "doc.docx")
    assert "Bundesheer" in text


def test_extract_pdf_valid(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Test PDF Bundesland Österreich.")
    pdf_bytes = doc.write()
    doc.close()

    text = extract_and_normalize(io.BytesIO(pdf_bytes), "doc.pdf")
    assert "Österreich" in text


def test_extract_pdf_empty():
    doc = fitz.open()
    doc.new_page()
    pdf_bytes = doc.write()
    doc.close()

    text = extract_and_normalize(io.BytesIO(pdf_bytes), "doc.pdf")
    assert text == ""


def test_extract_pdf_multipage():
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((50, 50), "Erste Seite.")
    page2 = doc.new_page()
    page2.insert_text((50, 50), "Zweite Seite.")
    pdf_bytes = doc.write()
    doc.close()

    text = extract_and_normalize(io.BytesIO(pdf_bytes), "doc.pdf")
    assert "Erste Seite." in text
    assert "Zweite Seite." in text


def test_extract_pdf_corrupted():
    with pytest.raises(Exception):
        extract_and_normalize(io.BytesIO(b"not a valid pdf content"), "doc.pdf")


def test_unsupported_format():
    try:
        extract_and_normalize(io.BytesIO(b""), "file.odt")
        assert False, "ожидалось ValueError"
    except ValueError:
        pass


def test_normalize_keeps_capitalization():
    assert normalize_text("Das  Gymnasium") == "Das Gymnasium"


def test_read_pdf_strips_page_numbers_and_running_headers():
    """T7: номер страницы и бегущий колонтитул отбрасываются, контент остаётся."""
    doc = fitz.open()
    for i in range(1, 5):
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 30), "POLIZEILICHE KRIMINALSTATISTIK")
        page.insert_text((50, 120), f"Inhalt Satz Nummer {i}.")
        page.insert_text((50, 800), str(i))
    pdf_bytes = doc.write()
    doc.close()

    text = read_pdf(io.BytesIO(pdf_bytes))
    assert "Inhalt Satz Nummer 1." in text
    assert "Inhalt Satz Nummer 4." in text
    assert "POLIZEILICHE KRIMINALSTATISTIK" not in text  # бегущий колонтитул
    lines = [ln.strip() for ln in text.splitlines()]
    assert "1" not in lines and "4" not in lines          # номера страниц убраны


def test_extract_pages_and_normalize_splits_pdf_pages():
    """T6: PDF разбивается на страницы (1-based) для привязки к источнику."""
    from src.parser.reader import extract_pages_and_normalize

    doc = fitz.open()
    for i in range(1, 3):
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 100), f"Seiteninhalt Nummer {i}.")
    pdf_bytes = doc.write()
    doc.close()

    pages = extract_pages_and_normalize(io.BytesIO(pdf_bytes), "doc.pdf")
    assert [p for p, _ in pages] == [1, 2]
    assert "Seiteninhalt Nummer 1." in pages[0][1]
    assert "Seiteninhalt Nummer 2." in pages[1][1]


