"""Тесты расширенного /api/v1: матрица, экспорт, семантика, словари, LLM."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api import main as api_main
from src.api import v1 as api_v1
from src.db.crud import create_document, save_nlp_data_to_db
from src.db.models import Base


@pytest.fixture()
def v1_db(monkeypatch):
    """SQLite in-memory + подмена SessionLocal для /api/v1 эндпоинтов."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    monkeypatch.setattr(api_v1, "SessionLocal", Session)
    session = Session()
    yield session, Session
    session.close()


@pytest.fixture()
def client():
    return TestClient(api_main.app)


def _seed_corpus(db):
    doc = create_document(db, filename="de.txt", country="DE", external_code="DE-01")
    save_nlp_data_to_db(db, doc.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Die", "lemma": "der", "pos": "DET"},
        {"word": "Bundeswehr", "lemma": "Bundeswehr", "pos": "NOUN"},
        {"word": "übt", "lemma": "üben", "pos": "VERB"},
    ]}]})
    return doc


def test_v1_parameters_seed_create_run_statistics(v1_db, client):
    db, _ = v1_db
    _seed_corpus(db)

    seed_resp = client.post("/api/v1/parameters/seed")
    assert seed_resp.status_code == 200
    assert seed_resp.json()["parameters"] >= 1
    # Идемпотентность: повторный seed ничего не добавляет.
    assert client.post("/api/v1/parameters/seed").json()["parameters"] == 0

    params = client.get("/api/v1/parameters").json()
    codes = {param["code"] for param in params}
    assert "P1" in codes
    p1 = next(param for param in params if param["code"] == "P1")
    assert p1["markers"]

    created = client.post("/api/v1/parameters", json={
        "code": "CUSTOM-01",
        "name": "Свой параметр",
        "query_type": "LEMMA_SET",
        "markers": ["Bundeswehr"],
        "comment": "тест",
    })
    assert created.status_code == 200
    assert created.json()["code"] == "CUSTOM-01"
    assert created.json()["markers"] == ["Bundeswehr"]

    assert client.post("/api/v1/parameters", json={
        "code": "CUSTOM-01", "name": "dup",
        "query_type": "LEMMA_SET", "markers": ["x"],
    }).status_code == 409
    assert client.post("/api/v1/parameters", json={
        "code": "BAD", "name": "bad",
        "query_type": "NOPE", "markers": ["x"],
    }).status_code == 400
    assert client.post("/api/v1/parameters", json={
        "code": "NOMARK", "name": "no markers", "query_type": "LEMMA_SET",
    }).status_code == 400

    run = client.post("/api/v1/run/CUSTOM-01")
    assert run.status_code == 200
    assert run.json()["hits"] == 1
    assert run.json()["documents"] == 1

    stats = client.get("/api/v1/statistics/CUSTOM-01")
    assert stats.status_code == 200
    body = stats.json()
    assert body["by_country"] == [{"country": "DE", "hits": 1}]
    assert body["hits"][0]["word_form"] == "Bundeswehr"
    assert "Bundeswehr" in body["hits"][0]["sentence"]
    assert "resolution" in body

    corpus = client.get("/api/v1/statistics")
    assert corpus.status_code == 200
    assert any(
        row["parameter"] == "CUSTOM-01"
        for row in corpus.json()["by_parameter_country"]
    )
    assert client.post("/api/v1/run/NOPE").status_code == 404


def test_v1_exports(v1_db, client):
    db, _ = v1_db
    _seed_corpus(db)
    assert client.post("/api/v1/parameters", json={
        "code": "CUSTOM-EXP", "name": "Экспорт",
        "query_type": "LEMMA_SET", "markers": ["Bundeswehr"],
    }).status_code == 200
    assert client.post("/api/v1/run/CUSTOM-EXP").status_code == 200

    csv_resp = client.get("/api/v1/export/CUSTOM-EXP.csv")
    assert csv_resp.status_code == 200
    assert "Bundeswehr" in csv_resp.content.decode("utf-8-sig")

    all_resp = client.get("/api/v1/export/all.csv")
    assert all_resp.status_code == 200
    assert "CUSTOM-EXP" in all_resp.content.decode("utf-8-sig")

    xlsx_resp = client.get("/api/v1/export/workbook.xlsx")
    assert xlsx_resp.status_code == 200
    assert xlsx_resp.content[:2] == b"PK"


def test_v1_export_all_csv_404_when_empty(v1_db, client):
    assert client.get("/api/v1/export/all.csv").status_code == 404


def test_v1_semantic_shifts_crud(v1_db, client):
    resp = client.post("/api/v1/semantic-shifts", json={
        "word": "Gymnasium",
        "country": "CH",
        "meaning": "спортзал",
        "collocations": ["sport", "geräte"],
        "examples": ["Im Gymnasium trainieren."],
    })
    assert resp.status_code == 200
    shift_id = resp.json()["id"]

    listed = client.get("/api/v1/semantic-shifts")
    assert listed.status_code == 200
    row = next(item for item in listed.json() if item["id"] == shift_id)
    assert row["country"] == "CH"
    assert row["collocations"] == ["sport", "geräte"]

    assert client.post("/api/v1/semantic-shifts", json={
        "word": "X", "country": "FR", "meaning": "y",
    }).status_code == 400

    assert client.delete(f"/api/v1/semantic-shifts/{shift_id}").status_code == 200
    assert client.delete(f"/api/v1/semantic-shifts/{shift_id}").status_code == 404


def test_v1_dictionaries_counts_words_and_pairs(v1_db, client):
    word = client.post("/api/v1/dictionaries/regional-words", json={
        "lemma": "Marille", "region": "AT", "standard_de": "Aprikose",
    })
    assert word.status_code == 200
    assert word.json()["region"] == "AT"

    # Повторное сохранение обновляет standard_de.
    updated = client.post("/api/v1/dictionaries/regional-words", json={
        "lemma": "Marille", "region": "AT", "standard_de": "Aprikose (AT)",
    })
    assert updated.status_code == 200
    assert updated.json()["standard_de"] == "Aprikose (AT)"

    assert client.post("/api/v1/dictionaries/regional-words", json={
        "lemma": "Test", "region": "DE",
    }).status_code == 400

    found = client.get("/api/v1/dictionaries/regional-words", params={"search": "marille"})
    assert found.status_code == 200
    assert any(item["lemma"] == "Marille" for item in found.json())

    pair = client.post("/api/v1/dictionaries/lexical-pairs", json={
        "concept": "Вооруженные силы",
        "de_word": "Bundeswehr",
        "at_word": "Bundesheer",
        "ch_word": "Schweizer Armee",
    })
    assert pair.status_code == 200
    assert pair.json()["at_word"] == "Bundesheer"

    assert client.post("/api/v1/dictionaries/lexical-pairs", json={
        "concept": "Пусто",
    }).status_code == 400

    pairs = client.get("/api/v1/dictionaries/lexical-pairs", params={"search": "Bundesheer"})
    assert pairs.status_code == 200
    assert any(item["concept"] == "Вооруженные силы" for item in pairs.json())

    counts = client.get("/api/v1/dictionaries/counts")
    assert counts.status_code == 200
    assert counts.json() == {
        "RegionalWord": 1,
        "LexicalPair": 1,
        "SemanticShift": 0,
    }


def test_v1_pending_and_disambiguate_empty(v1_db, client):
    resp = client.get("/api/v1/pending/P7")
    assert resp.status_code == 200
    assert resp.json() == {"total": 0, "items": []}

    dis = client.post("/api/v1/disambiguate/P7")
    assert dis.status_code == 200
    assert dis.json() == {"total": 0, "resolved": 0, "unknown": 0, "failed": 0}


def test_v1_pending_and_disambiguate_with_patch(v1_db, client, monkeypatch):
    db, _ = v1_db
    doc = _seed_corpus(db)

    from src.db.models import Hit, QueryParameter, Sentence

    param = QueryParameter(
        code="P7", name="Семантические сдвиги",
        query_type="SEMANTIC_SHIFT", markers="[]",
    )
    db.add(param)
    db.commit()
    db.refresh(param)
    sentence = db.query(Sentence).filter(Sentence.document_id == doc.id).first()
    hit = Hit(
        parameter_id=param.id,
        document_id=doc.id,
        sentence_id=sentence.id,
        matched_marker="Gymnasium",
        word_form="Gymnasium",
        resolution="llm_pending",
    )
    db.add(hit)
    db.commit()
    db.refresh(hit)

    pending = client.get("/api/v1/pending/P7")
    assert pending.status_code == 200
    assert pending.json()["total"] == 1
    assert pending.json()["items"][0]["hit_id"] == hit.id

    import src.analysis.llm as llm_module
    monkeypatch.setattr(llm_module, "complete_once", lambda prompt: f"N={hit.id}: CH")

    result = client.post("/api/v1/disambiguate/P7")
    assert result.status_code == 200
    assert result.json()["total"] == 1
    assert result.json()["resolved"] == 1

    assert client.get("/api/v1/pending/P7").json()["total"] == 0


def test_v1_llm_settings(v1_db, client, tmp_path, monkeypatch):
    path = tmp_path / "llm_settings.json"
    monkeypatch.setenv("LINGVA_LLM_SETTINGS_FILE", str(path))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    got = client.get("/api/v1/llm/settings")
    assert got.status_code == 200
    body = got.json()
    assert "providers" in body
    assert "OpenAI" in body["providers"]
    assert "api_key" not in body

    saved = client.post("/api/v1/llm/settings", json={
        "provider": "OpenAI", "api_key": "sk-abcdef123456",
    })
    assert saved.status_code == 200
    saved_body = saved.json()
    assert saved_body["provider"] == "OpenAI"
    assert saved_body["has_key"] is True
    assert saved_body["key_mask"].startswith("sk-")
    assert "sk-abcdef123456" not in str(saved_body)

    assert client.post("/api/v1/llm/settings", json={
        "provider": "NoSuchProvider",
    }).status_code == 400
