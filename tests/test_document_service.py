import io
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.models import Base, Document, Sentence, Token, LexicalIndex
from src.services.document_service import process_and_store_document


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def test_process_and_store_document_txt(db_session):
    file_content = b"Das ist ein Testsatz fuer das Dokumenten-Service. Noch ein Satz."
    file_obj = io.BytesIO(file_content)

    doc = process_and_store_document(
        db=db_session,
        file_obj=file_obj,
        filename="test_doc.txt",
        country="DE",
        doc_type="report",
        external_code="DE-TEST",
    )

    assert doc.id is not None
    assert doc.filename == "test_doc.txt"
    assert doc.country == "DE"
    assert doc.doc_type == "report"
    assert doc.external_code == "DE-TEST"

    # Проверяем что предложения и индексы сохранились в БД
    sentences = db_session.query(Sentence).filter_by(document_id=doc.id).all()
    assert len(sentences) > 0

    index_rows = db_session.query(LexicalIndex).join(Sentence).filter(Sentence.document_id == doc.id).all()
    assert len(index_rows) > 0
