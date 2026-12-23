import pytest

from src.db.models import Base, Document, Sentence, Token, LexicalIndex, RegionalWord
from src.db.crud import (
    create_document,
    save_nlp_data_to_db,
    get_document_index_from_db,
    get_frequency_table,
)
from src.analysis.context import get_contexts_for_lemma
from src.analysis.matcher import classify_unique_words


@pytest.fixture
def db():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.db.session import engine

    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()
    Base.metadata.drop_all(bind=engine)


NLP_DATA = {
    "sentences": [
        {
            "sent_id": 0,
            "tokens": [
                {"word": "Die", "lemma": "die", "pos": "DET"},
                {"word": "Marille", "lemma": "Marille", "pos": "NOUN"},
                {"word": ".", "lemma": ".", "pos": "PUNCT"},
            ],
        },
        {
            "sent_id": 1,
            "tokens": [
                {"word": "Die", "lemma": "die", "pos": "DET"},
                {"word": "Marille", "lemma": "Marille", "pos": "NOUN"},
                {"word": "schmeckt", "lemma": "schmecken", "pos": "VERB"},
                {"word": ".", "lemma": ".", "pos": "PUNCT"},
            ],
        },
    ]
}


def test_create_and_save_document(db):
    doc = create_document(db, filename="AT-01.pdf")
    assert doc.id is not None

    save_nlp_data_to_db(db, doc.id, NLP_DATA)

    index = get_document_index_from_db(db, doc.id)
    assert set(index.keys()) == {"die", "Marille", "schmecken"}
    assert sorted(index["Marille"]) == [(0, 1), (1, 1)]


def test_document_relationships_and_frequency(db):
    doc = create_document(db, filename="AT-02.pdf", country="AT", year=2024, title="Test Doc")
    save_nlp_data_to_db(db, doc.id, NLP_DATA)

    # Проверка отношений и персистентности записей
    sentences = db.query(Sentence).filter_by(document_id=doc.id).all()
    assert len(sentences) == 2
    assert sentences[0].document_id == doc.id

    freq_table = get_frequency_table(db, doc.id)
    assert len(freq_table) == 3
    # Проверяем структуру частотной таблицы
    lemma_counts = {row["lemma"]: row["count"] for row in freq_table}
    assert lemma_counts["Marille"] == 2
    assert lemma_counts["die"] == 2
    assert lemma_counts["schmecken"] == 1


def test_get_contexts_for_lemma(db):
    doc = create_document(db, filename="AT-02.pdf")
    save_nlp_data_to_db(db, doc.id, NLP_DATA)

    contexts = get_contexts_for_lemma(db, "Marille", doc.id)
    assert len(contexts) == 2
    assert "Marille" in contexts[0]["target_sentence"]
    # Окно контекста включает соседнее предложение
    assert "schmeckt" in contexts[0]["full_context"]


def test_classify_unique_words(db):
    doc = create_document(db, filename="AT-03.pdf")
    save_nlp_data_to_db(db, doc.id, NLP_DATA)

    db.add(RegionalWord(lemma="Marille", region="AT", standard_de="Aprikose"))
    db.add(RegionalWord(lemma="Billett", region="CH", standard_de="Fahrkarte"))
    db.commit()

    result = classify_unique_words(db, ["Marille", "Billett", "Schweizerische"])
    assert result["AT_matches"][0]["standard_de"] == "Aprikose"
    assert result["CH_matches"][0]["lemma"] == "Billett"
    assert result["unknown"] == ["Schweizerische"]


