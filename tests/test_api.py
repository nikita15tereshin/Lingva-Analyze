import io

from fastapi.testclient import TestClient

from src.api import main as api_main


class FakeDoc:
    id = 42


def _patch_pipeline(monkeypatch):
    from src.services import document_service
    monkeypatch.setattr(document_service, "extract_and_normalize", lambda *a, **k: "Die Bundeswehr übt.")
    monkeypatch.setattr(
        document_service, "create_document",
        lambda db, filename=None, **kw: FakeDoc(),
    )
    monkeypatch.setattr(
        document_service, "process_text",
        lambda text: {"sentences": [{"sent_id": 0, "tokens": [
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

