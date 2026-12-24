from sqlalchemy.orm import Session
from src.parser.reader import extract_pages_and_normalize
from src.nlp.processor import process_pages
from src.db.crud import create_document, save_nlp_data_to_db
from src.db.models import Document


def process_and_store_document(
    db: Session,
    file_obj,
    filename: str,
    country: str | None = None,
    doc_type: str | None = None,
    external_code: str | None = None,
    language: str = "de",
) -> Document:
    """
    Единый пайплайн обработки документа:
    1. Извлечение и нормализация текста (поддерживает путь str или BytesIO/file-like).
    2. Создание записи Document в БД.
    3. NLP-обработка текста (spaCy).
    4. Сохранение предложений, токенов и лексического индекса в БД.
    Возвращает созданный объект Document.
    """
    pages = extract_pages_and_normalize(file_obj, filename)

    doc = create_document(
        db,
        filename=filename,
        language=language,
        country=country,
        doc_type=doc_type,
        external_code=external_code,
    )

    nlp_data = process_pages(pages)
    save_nlp_data_to_db(db, doc.id, nlp_data)

    return doc
