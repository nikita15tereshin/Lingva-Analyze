import io

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api import main as api_main
from src.api import v1 as api_v1
from src.db.models import Base


class FakeDoc:
    id = 42


def _patch_pipeline(monkeypatch):
    from src.services import document_service
    monkeypatch.setattr(
        document_service, "extract_pages_and_normalize",
        lambda *a, **k: [(1, "Die Bundeswehr übt.")],
    )
    monkeypatch.setattr(
        document_service, "create_document",
        lambda db, filename=None, **kw: FakeDoc(),
    )
    monkeypatch.setattr(
        document_service, "process_pages",
        lambda pages: {"sentences": [{"sent_id": 0, "tokens": [
            {"word": "Die", "lemma": "die", "pos": "DET"},
            {"word": "Bundeswehr", "lemma": "Bundeswehr", "pos": "NOUN"},
        ]}]},
    )
    monkeypatch.setattr(document_service, "save_nlp_data_to_db", lambda db, doc_id, nlp_data: None)
    monkeypatch.setattr(
        api_main, "get_document_index_from_db",
        lambda db, doc_id: {"die": [(0, 0)], "Bundeswehr": [(0, 1)]},
    )


def test_upload_status_and_index(monkeypatch):
    _patch_pipeline(monkeypatch)
    client = TestClient(api_main.app)

    resp = client.post(
        "/upload",
        files={"file": ("test.txt", io.BytesIO("Die Bundeswehr übt.".encode()), "text/plain")},
        data={"country": "DE", "doc_type": "01"},
    )
    assert resp.status_code == 200
    task_id = resp.json()["task_id"]

    status_resp = client.get(f"/status/{task_id}")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"].startswith("готово")

    index_resp = client.get("/index/42")
    assert index_resp.status_code == 200
    body = index_resp.json()
    assert body["unique_words_count"] == 2
    assert "Bundeswehr" in body["index_data"]


def test_upload_docx_format(monkeypatch):
    _patch_pipeline(monkeypatch)
    client = TestClient(api_main.app)

    resp = client.post(
        "/upload",
        files={"file": ("test.docx", io.BytesIO(b"fake docx bytes"), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"country": "AT"},
    )
    assert resp.status_code == 200
    assert "task_id" in resp.json()


def test_upload_unsupported_format(monkeypatch):
    _patch_pipeline(monkeypatch)
    client = TestClient(api_main.app)

    resp = client.post(
        "/upload",
        files={"file": ("test.odt", io.BytesIO(b"data"), "application/vnd.oasis.opendocument.text")},
        data={"country": "DE"},
    )
    assert resp.status_code == 200  # файл сохраняется, но при фоновом извлечении будет ошибка (либо валидация страны)


def test_upload_invalid_country(monkeypatch):
    _patch_pipeline(monkeypatch)
    client = TestClient(api_main.app)

    resp = client.post(
        "/upload",
        files={"file": ("test.txt", io.BytesIO(b"text"), "text/plain")},
        data={"country": "INVALID_COUNTRY"},
    )
    assert resp.status_code == 400
    assert "Страна должна быть одной из" in resp.json()["detail"]


def test_index_not_found(monkeypatch):
    _patch_pipeline(monkeypatch)
    monkeypatch.setattr(api_main, "get_document_index_from_db", lambda db, doc_id: {})
    client = TestClient(api_main.app)

    resp = client.get("/index/999")
    assert resp.status_code == 404


def test_status_unknown_task():
    client = TestClient(api_main.app)
    resp = client.get("/status/nonexistent-task")
    assert resp.json()["status"] == "Задача не найдена"


# ------------------------------------------------------------------ /api/v1 (Этап 0)

@pytest.fixture()
def api_db(monkeypatch):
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


def test_v1_documents_registry_display_name(api_db):
    from src.db.crud import create_document

    db, _ = api_db
    create_document(db, filename="plain.pdf", country="DE")
    create_document(db, filename="titled.pdf", country="AT", title="Jahresbericht")
    client = TestClient(api_main.app)

    resp = client.get("/api/v1/documents")
    assert resp.status_code == 200
    by_name = {d["filename"]: d for d in resp.json()}
    assert by_name["plain.pdf"]["display_name"] == "plain.pdf"
    assert by_name["plain.pdf"]["sentences_count"] == 0
    assert by_name["titled.pdf"]["display_name"] == "Jahresbericht"
    assert by_name["titled.pdf"]["title"] == "Jahresbericht"


def test_v1_document_get_patch_delete(api_db):
    from src.db.crud import create_document

    db, _ = api_db
    doc = create_document(db, filename="a.pdf", country="DE", external_code="DE-01")
    create_document(db, filename="b.pdf", country="AT", external_code="AT-01")
    client = TestClient(api_main.app)

    assert client.get(f"/api/v1/documents/{doc.id}").status_code == 200

    updated = client.patch(f"/api/v1/documents/{doc.id}", json={"country": "ch"})
    assert updated.status_code == 200
    assert updated.json()["country"] == "CH"

    assert client.patch(
        f"/api/v1/documents/{doc.id}", json={"country": "FR"}
    ).status_code == 400

    dup = client.patch(
        f"/api/v1/documents/{doc.id}", json={"external_code": "AT-01"}
    )
    assert dup.status_code == 409

    assert client.delete(f"/api/v1/documents/{doc.id}").status_code == 200
    assert client.get(f"/api/v1/documents/{doc.id}").status_code == 404
    assert client.delete(f"/api/v1/documents/{doc.id}").status_code == 404


def test_v1_document_kwic(api_db):
    from src.db.crud import create_document, save_nlp_data_to_db

    db, _ = api_db
    doc = create_document(db, filename="at.pdf", country="AT")
    save_nlp_data_to_db(db, doc.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Die", "lemma": "der", "pos": "DET"},
        {"word": "Marille", "lemma": "Marille", "pos": "NOUN"},
        {"word": "ist", "lemma": "sein", "pos": "AUX"},
    ]}]})
    client = TestClient(api_main.app)

    resp = client.get(f"/api/v1/documents/{doc.id}/kwic", params={"lemma": "Marille"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert body["items"][0]["word_form"] == "Marille"
    assert "Marille" in body["items"][0]["target_sentence"]

    detail = client.get(f"/api/v1/documents/{doc.id}")
    assert detail.status_code == 200
    assert detail.json()["sentences_count"] == 1

    assert client.get(
        f"/api/v1/documents/{doc.id}/kwic", params={"lemma": ""}
    ).status_code == 400
    assert client.get(
        "/api/v1/documents/999/kwic", params={"lemma": "Marille"}
    ).status_code == 404


def test_v1_document_upload_and_status(monkeypatch):
    async def _fake_upload(background_tasks, file, country="", doc_type="", external_code=""):
        task_id = "v1-task-1"
        api_main.set_task_status(task_id, "готово (document_id=7)")
        return {"task_id": task_id, "message": "ok"}

    monkeypatch.setattr(api_main, "upload_document", _fake_upload)
    client = TestClient(api_main.app)

    resp = client.post(
        "/api/v1/documents",
        files={"file": ("a.txt", io.BytesIO(b"text"), "text/plain")},
        data={"country": "DE"},
    )
    assert resp.status_code == 200
    task_id = resp.json()["task_id"]

    status_resp = client.get(f"/api/v1/status/{task_id}")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"].startswith("готово")


def test_cors_allows_vite_origin():
    client = TestClient(api_main.app)
    resp = client.options(
        "/api/v1/documents",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_spa_fallback_and_api_isolation():
    import os

    client = TestClient(api_main.app)

    # API- и служебные пути не должны отдаваться как SPA-страница.
    assert client.get("/api/v1/does-not-exist").status_code == 404
    assert client.get("/api/does-not-exist").status_code == 404
    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    assert "application/json" in openapi.headers["content-type"]

    if not os.path.isdir(api_main.FRONTEND_DIST_DIR):
        pytest.skip("frontend/dist отсутствует — SPA-раздача не подключена")

    # Клиентский маршрут SPA отдаёт index.html.
    dashboard = client.get("/dashboard")
    assert dashboard.status_code == 200
    assert "text/html" in dashboard.headers["content-type"]
    assert dashboard.headers.get("cache-control") == "no-cache"

