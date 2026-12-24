"""Тесты редактирования метаданных документа (страна / код) из UI."""

import pytest
from sqlalchemy import create_engine, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from src.db.crud import (
    create_document,
    normalize_document_country,
    save_nlp_data_to_db,
    update_document_metadata,
)
from src.db.models import Base, Document, Sentence


@pytest.fixture
def engine():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=eng)
    return eng


@pytest.fixture
def db(engine):
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


NLP_DATA = {"sentences": [{
    "sent_id": 0,
    "tokens": [
        {"word": "Die", "lemma": "der", "pos": "DET"},
        {"word": "Bundeswehr", "lemma": "Bundeswehr", "pos": "NOUN"},
    ],
}]}


def _documents_list(engine) -> list[dict]:
    """Повторяет запрос списка документов вкладки «Документы» (UI app._load_documents)."""
    with sessionmaker(bind=engine)() as session:
        rows = (
            session.query(Document, func.count(Sentence.id))
            .outerjoin(Sentence, Sentence.document_id == Document.id)
            .group_by(Document.id)
            .order_by(Document.id.desc())
            .all()
        )
    return [
        {"id": doc.id, "filename": doc.filename, "country": doc.country,
         "external_code": doc.external_code, "sentences": int(count)}
        for doc, count in rows
    ]


def test_normalize_document_country():
    assert normalize_document_country(" de ") == "DE"
    assert normalize_document_country("at") == "AT"
    assert normalize_document_country("") is None
    assert normalize_document_country(None) is None
    with pytest.raises(ValueError):
        normalize_document_country("DE-12")  # код вместо страны


def test_update_country_persists_and_survives_documents_reload(engine, db):
    doc = create_document(db, filename="IMK-Bericht.pdf", country="AT", external_code="AT-01")
    save_nlp_data_to_db(db, doc.id, NLP_DATA)

    updated = update_document_metadata(db, doc.id, country=" de ")
    assert updated.country == "DE"
    assert updated.external_code == "AT-01"  # не переданное поле не меняется

    # «Повторная загрузка списка документов»: свежая сессия видит новую страну.
    docs = _documents_list(engine)
    assert docs[0]["id"] == doc.id
    assert docs[0]["country"] == "DE"
    assert docs[0]["sentences"] == 1

    # И повторное сравнение читает страну из БД (compare_documents -> doc_a.country).
    with sessionmaker(bind=engine)() as fresh:
        assert fresh.get(Document, doc.id).country == "DE"


def test_update_country_can_be_cleared(engine, db):
    doc = create_document(db, filename="IMK-Bericht.pdf", country="AT")
    updated = update_document_metadata(db, doc.id, country="   ")
    assert updated.country is None
    assert _documents_list(engine)[0]["country"] is None


def test_update_external_code_and_reject_duplicates(engine, db):
    doc_a = create_document(db, filename="a.pdf", country="DE", external_code="DE-01")
    doc_b = create_document(db, filename="b.pdf", country="AT")

    updated = update_document_metadata(db, doc_b.id, external_code=" DE-12 ")
    assert updated.external_code == "DE-12"

    with pytest.raises(IntegrityError):
        update_document_metadata(db, doc_b.id, country="CH", external_code="DE-01")

    # Транзакция откатилась: ни код, ни страна не изменились.
    db.expire_all()
    assert db.get(Document, doc_b.id).external_code == "DE-12"
    assert db.get(Document, doc_b.id).country == "AT"
    assert db.get(Document, doc_a.id).external_code == "DE-01"


def test_update_invalid_country_raises_and_keeps_value(db):
    doc = create_document(db, filename="imk.pdf", country="AT")
    with pytest.raises(ValueError):
        update_document_metadata(db, doc.id, country="DE-12")
    db.expire_all()
    assert db.get(Document, doc.id).country == "AT"


def test_update_missing_document_returns_none(db):
    assert update_document_metadata(db, 999999, country="DE") is None
