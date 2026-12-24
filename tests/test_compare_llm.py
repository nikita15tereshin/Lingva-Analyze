import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.analysis import compare_llm
from src.db.crud import create_document, save_nlp_data_to_db
from src.db.models import Base, ComparisonResult, LexicalPair, RegionalWord, SemanticShift
from src.query.compare import compare_documents


@pytest.fixture()
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


def test_build_candidate_payload_interleaves_a_and_b():
    res = {
        "semantic_candidates": {"embedder_available": False},
        "unique_a_regional": [],
        "unique_b_regional": [],
        "unique_a_sample": [
            {"lemma": "Bundeswehr", "contexts": ["Die Bundeswehr übt."]},
            {"lemma": "Aprikose", "contexts": ["Eine Aprikose."]},
        ],
        "unique_b_sample": [
            {"lemma": "Bundesheer", "contexts": ["Das Bundesheer übt."]},
            {"lemma": "Marille", "contexts": ["Eine Marille."]},
        ],
    }

    payload = compare_llm.build_candidate_payload(res, max_per_side=10)
    assert [(p["lemma_a"], p["lemma_b"]) for p in payload] == [
        ("Bundeswehr", ""),
        ("", "Bundesheer"),
        ("Aprikose", ""),
        ("", "Marille"),
    ]


def test_compare_documents_sorts_by_freq_and_filters_noise(db):
    doc_a = create_document(db, filename="de.txt", country="DE", external_code="DE-T1")
    doc_b = create_document(db, filename="at.txt", country="AT", external_code="AT-T1")

    save_nlp_data_to_db(db, doc_a.id, {
        "sentences": [
            {
                "sent_id": 0,
                "tokens": [
                    {"word": "APT", "lemma": "APT", "pos": "PROPN"},
                    {"word": "Als", "lemma": "Als", "pos": "SCONJ"},
                    {"word": "Zebra", "lemma": "Zebra", "pos": "NOUN"},
                    {"word": "Bundeswehr", "lemma": "Bundeswehr", "pos": "NOUN"},
                ],
            },
            {
                "sent_id": 1,
                "tokens": [
                    {"word": "Bundeswehr", "lemma": "Bundeswehr", "pos": "NOUN"},
                ],
            },
        ]
    })
    save_nlp_data_to_db(db, doc_b.id, {
        "sentences": [
            {
                "sent_id": 0,
                "tokens": [
                    {"word": "Bundesheer", "lemma": "Bundesheer", "pos": "NOUN"},
                ],
            }
        ]
    })

    res = compare_documents(db, doc_a.id, doc_b.id)
    sample_a = [item["lemma"] for item in res["unique_a_sample"]]
    assert "APT" not in sample_a
    assert "Als" not in sample_a
    assert sample_a[0] == "Bundeswehr"
    assert "Zebra" in sample_a


def test_verify_compare_candidates_parses_llm_json(monkeypatch):
    fake_payload = {
        "items": [
            {
                "lemma_a": "Aprikose",
                "lemma_b": "Marille",
                "kind": "lexical_pair",
                "concept": "абрикос",
                "country": None,
                "de_word": "Aprikose",
                "at_word": "Marille",
                "ch_word": None,
                "meaning": "плод абрикоса",
                "confidence": 0.98,
                "comment": "Региональный эквивалент DE/AT.",
            }
        ]
    }
    monkeypatch.setattr(
        compare_llm,
        "complete_once",
        lambda prompt: json.dumps(fake_payload, ensure_ascii=False),
    )

    items = compare_llm.verify_compare_candidates(
        [{"lemma_a": "Aprikose", "lemma_b": ""}, {"lemma_a": "", "lemma_b": "Marille"}],
        limit=5,
    )
    assert len(items) == 1
    assert items[0]["kind"] == "lexical_pair"
    assert items[0]["lemma_a"] == "Aprikose"
    assert items[0]["lemma_b"] == "Marille"


def test_save_verified_compare_items_and_dedup(db):
    items = [
        {
            "lemma_a": "Aprikose",
            "lemma_b": "Marille",
            "kind": "lexical_pair",
            "concept": "абрикос",
            "de_word": "Aprikose",
            "at_word": "Marille",
            "meaning": "абрикос",
            "confidence": 0.98,
            "comment": "DE/AT пара",
        },
        {
            "lemma_a": "Gymnasium",
            "lemma_b": "",
            "kind": "semantic_shift",
            "concept": "спортзал",
            "country": "CH",
            "meaning": "спортивный зал",
            "confidence": 0.9,
            "comment": "Семантический сдвиг",
        },
        {
            "lemma_a": "",
            "lemma_b": "Jänner",
            "kind": "regional_word",
            "concept": "январь",
            "country": "AT",
            "meaning": "Januar",
            "confidence": 0.95,
            "comment": "Австрицизм",
        },
        {
            "lemma_a": "BMVg",
            "lemma_b": "",
            "kind": "regional_word",
            "concept": "Минобороны ФРГ",
            "country": "DE",
            "meaning": "Министерство обороны Германии",
            "confidence": 0.95,
            "comment": "Только DE — не пишется в regional_dictionary",
        },
    ]

    first = compare_llm.save_verified_compare_items(db, items)
    assert first == {
        "comparison_results": 4,
        "lexical_pairs": 1,
        "semantic_shifts": 1,
        "regional_dictionary": 1,
    }

    # Повторное сохранение не должно плодить дубли в справочниках
    second = compare_llm.save_verified_compare_items(db, items)
    assert second["lexical_pairs"] == 0
    assert second["semantic_shifts"] == 0
    assert second["regional_dictionary"] == 0
    assert db.query(LexicalPair).count() == 1
    assert db.query(SemanticShift).count() == 1
    assert db.query(RegionalWord).count() == 1
    assert db.query(ComparisonResult).count() == 8