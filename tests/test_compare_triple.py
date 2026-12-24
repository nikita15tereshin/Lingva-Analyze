"""Тесты тройного сравнения DE/CH/AT (T9): матрица, метаданные, экспорт, API."""

import io

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api import main as api_main
from src.api import v1 as api_v1
from src.api import cache as comparison_cache
from src.db.crud import create_document, save_nlp_data_to_db
from src.db.models import Base, LexicalPair
from src.query.compare_triple import compare_documents_triple
from src.query.export import export_triple_xlsx


@pytest.fixture()
def db_session():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session, Session
    session.close()


def _seed_triple(db):
    de = create_document(db, filename="DE.pdf", country="DE", external_code="DE-01")
    ch = create_document(db, filename="CH.pdf", country="CH", external_code="CH-01")
    at = create_document(db, filename="AT.pdf", country="AT", external_code="AT-01")
    save_nlp_data_to_db(db, de.id, {"sentences": [{"sent_id": 0, "page": 1, "tokens": [
        {"word": "Betrug", "lemma": "Betrug", "pos": "NOUN"},
        {"word": "Bundeswehr", "lemma": "Bundeswehr", "pos": "NOUN"},
        {"word": "Vertrag", "lemma": "Vertrag", "pos": "NOUN"},
        {"word": "NurDE", "lemma": "NurDE", "pos": "NOUN"},
    ]}]})
    save_nlp_data_to_db(db, ch.id, {"sentences": [{"sent_id": 0, "page": 1, "tokens": [
        {"word": "Betrug", "lemma": "Betrug", "pos": "NOUN"},
        {"word": "Vertrag", "lemma": "Vertrag", "pos": "NOUN"},
        {"word": "NurCH", "lemma": "NurCH", "pos": "NOUN"},
    ]}]})
    save_nlp_data_to_db(db, at.id, {"sentences": [{"sent_id": 0, "page": 1, "tokens": [
        {"word": "Betrug", "lemma": "Betrug", "pos": "NOUN"},
        {"word": "Bundesheer", "lemma": "Bundesheer", "pos": "NOUN"},
    ]}]})
    db.add(LexicalPair(concept="Вооруженные силы", de_word="Bundeswehr",
                       at_word="Bundesheer", ch_word="Schweizer Armee"))
    db.commit()
    return de, ch, at


def test_compare_documents_triple_matrix_and_metadata(db_session):
    db, _ = db_session
    de, ch, at = _seed_triple(db)
    res = compare_documents_triple(db, de.id, ch.id, at.id)

    # Метаданные вариантов и объём чистого корпуса
    assert set(res["variants"].keys()) == {"DE", "CH", "AT"}
    assert res["variants"]["DE"]["filename"] == "DE.pdf"
    assert res["variants"]["DE"]["lemmas"] == 4
    assert res["variants"]["CH"]["lemmas"] == 3
    assert res["variants"]["AT"]["lemmas"] == 2
    assert "exact_match_limit" in res["thresholds"]

    matrix = res["matrix"]
    exact_betrug = next(r for r in matrix if r["concept"] == "Betrug")
    assert exact_betrug["relation_type"] == "exact_match"
    assert (exact_betrug["present_de"] and exact_betrug["present_ch"]
            and exact_betrug["present_at"])
    assert exact_betrug["freq_de"] == 1

    # Concept-строка из справочника lexical_pairs
    concept = next(r for r in matrix if r["concept"] == "Вооруженные силы")
    assert concept["present_de"] is True        # Bundeswehr в DE
    assert concept["present_at"] is True        # Bundesheer в AT
    assert concept["present_ch"] is False       # "Schweizer Armee" нет в CH
    assert concept["relation_type"] in (
        "lexical_equivalent", "functional_equivalent")
    assert "CH" in concept["absent_variants"]


def test_compare_documents_triple_shared_unique_vocab(db_session):
    """T10: корзины shared_all_3 / shared_* / unique_* по трём корпусам."""
    db, _ = db_session
    de, ch, at = _seed_triple(db)
    res = compare_documents_triple(db, de.id, ch.id, at.id)

    vocab = res["vocabulary"]
    counts = res["vocabulary_counts"]
    assert "Betrug" in vocab["shared_all_3"]          # в DE+CH+AT
    assert counts["shared_all_3"] == 1
    assert "Vertrag" in vocab["shared_DE_CH"]         # только DE+CH
    assert "NurDE" in vocab["unique_DE"]
    assert "Bundeswehr" in vocab["unique_DE"]
    assert "NurCH" in vocab["unique_CH"]
    assert "Bundesheer" in vocab["unique_AT"]
    # Все семь корзин присутствуют
    assert set(vocab) == {
        "shared_all_3", "shared_DE_CH", "shared_DE_AT", "shared_CH_AT",
        "unique_DE", "unique_CH", "unique_AT",
    }


def test_compare_documents_triple_missing_doc_raises(db_session):
    db, _ = db_session
    de, _, _ = _seed_triple(db)
    with pytest.raises(ValueError):
        compare_documents_triple(db, de.id, 9999, None)


def test_export_triple_xlsx_structure(db_session):
    from openpyxl import load_workbook
    db, _ = db_session
    de, ch, at = _seed_triple(db)
    res = compare_documents_triple(db, de.id, ch.id, at.id)
    data = export_triple_xlsx(res)
    wb = load_workbook(io.BytesIO(data))
    assert wb.sheetnames == [
        "Сводка", "Матрица соответствий", "Общая и уникальная лексика",
    ]
    summary = list(wb["Сводка"].iter_rows(values_only=True))
    smap = {r[0]: r[1] for r in summary[1:]}
    assert smap["Строк матрицы"] == res["matrix_total"]
    assert smap["DE: файл"] == "DE.pdf"
    assert smap["Лексика: shared_all_3"] == res["vocabulary_counts"]["shared_all_3"]
    assert smap["Самопроверка"] == "OK"
    mx = list(wb["Матрица соответствий"].iter_rows(values_only=True))
    headers = list(mx[0])
    for col in ("relation_type", "concept", "de_word", "ch_word", "at_word"):
        assert col in headers
    # Лист лексики: group/lemma и корзина shared_all_3 содержит Betrug
    vx = list(wb["Общая и уникальная лексика"].iter_rows(values_only=True))
    vheaders = list(vx[0])
    assert vheaders == ["group", "lemma"]
    pairs = {(r[0], r[1]) for r in vx[1:]}
    assert ("shared_all_3", "Betrug") in pairs


def test_v1_compare_triple_api(db_session, monkeypatch):
    db, Session = db_session
    de, ch, at = _seed_triple(db)
    monkeypatch.setattr(api_v1, "SessionLocal", Session)
    comparison_cache.clear_comparisons()
    client = TestClient(api_main.app)

    resp = client.post("/api/v1/compare/triple", json={
        "de_doc_id": de.id, "ch_doc_id": ch.id, "at_doc_id": at.id,
    })
    assert resp.status_code == 200
    body = resp.json()
    run_id = body["run_id"]
    assert body["triple"]["variants"]["DE"]["filename"] == "DE.pdf"

    xresp = client.get(f"/api/v1/compare/triple/{run_id}/export.xlsx")
    assert xresp.status_code == 200
    assert xresp.content[:2] == b"PK"
    assert client.get(
        "/api/v1/compare/triple/unknown/export.xlsx").status_code == 404
    comparison_cache.clear_comparisons()