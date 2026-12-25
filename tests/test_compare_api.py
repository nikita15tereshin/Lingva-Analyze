# Тесты Вехи 3: сравнение двух документов и эндпоинт POST /api/compare.

import io
import json
import re
import threading
import time
import zipfile

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api import main as api_main
from src.api import v1 as api_v1
from src.api import cache as comparison_cache
from src.db.crud import create_document, save_nlp_data_to_db
from src.db.models import Base, DictionaryEntry, RegionalWord
from src.query.compare import compare_documents
from src.query.export import export_comparison_xlsx

_COMPARISON_SHEETS = {
    "Сводка", "Найденные пары", "Орфография", "Регионализмы",
    "Общая и уникальная лексика",
}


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


def _seed_two_docs(db):
    doc_a = create_document(db, filename="AT-01.pdf", country="AT", external_code="AT-01")
    doc_b = create_document(db, filename="CH-01.pdf", country="CH", external_code="CH-01")

    save_nlp_data_to_db(db, doc_a.id, {
        "sentences": [{
            "sent_id": 0,
            "tokens": [
                {"word": "Die", "lemma": "der", "pos": "DET"},
                {"word": "Marille", "lemma": "Marille", "pos": "NOUN"},
                {"word": "ist", "lemma": "sein", "pos": "AUX"},
                {"word": "gut", "lemma": "gut", "pos": "ADJ"},
            ],
        }]
    })
    save_nlp_data_to_db(db, doc_b.id, {
        "sentences": [{
            "sent_id": 0,
            "tokens": [
                {"word": "Das", "lemma": "der", "pos": "DET"},
                {"word": "Billett", "lemma": "Billett", "pos": "NOUN"},
                {"word": "und", "lemma": "und", "pos": "CCONJ"},
                {"word": "Velo", "lemma": "Velo", "pos": "NOUN"},
            ],
        }]
    })

    # Marille в regional_dictionary, Billett в dictionary_entries (approved), Velo — pending (должен игнорироваться)
    db.add(RegionalWord(lemma="Marille", region="AT", standard_de="Aprikose"))
    db.add(DictionaryEntry(term="Billett", definition="Fahrkarte", region="CH", source_key="ch_test", status="approved"))
    db.add(DictionaryEntry(term="Velo", definition="Fahrrad", region="CH", source_key="ch_test", status="pending"))
    db.commit()
    return doc_a, doc_b


def test_compare_documents_filters_approved_and_returns_contexts(db_session):
    db, _ = db_session
    doc_a, doc_b = _seed_two_docs(db)

    res = compare_documents(db, doc_a.id, doc_b.id)
    assert res["doc_a"]["id"] == doc_a.id
    assert res["doc_b"]["id"] == doc_b.id
    assert len(res["unique_a_regional"]) == 1
    assert res["unique_a_regional"][0]["lemma"] == "Marille"
    assert res["unique_a_regional"][0]["meaning"] == "Aprikose"
    assert "Marille" in res["unique_a_regional"][0]["contexts"][0]

    assert len(res["unique_b_regional"]) == 1
    assert res["unique_b_regional"][0]["lemma"] == "Billett"
    assert res["unique_b_regional"][0]["meaning"] == "Fahrkarte"


def _xlsx_sheet_names(data: bytes) -> set[str]:
    """Имена листов книги XLSX (читаем xl/workbook.xml из zip без openpyxl)."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        workbook = zf.read("xl/workbook.xml").decode("utf-8")
    return set(re.findall(r'<sheet[^>]*name="([^"]+)"', workbook))


def _xlsx_shared_strings(data: bytes) -> str:
    """Таблица строк книги XLSX (все текстовые значения ячеек)."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return zf.read("xl/sharedStrings.xml").decode("utf-8")


def test_compare_documents_shared_vocabulary_and_word_forms(db_session):
    db, _ = db_session
    doc_a = create_document(db, filename="AT-02.pdf", country="AT", external_code="AT-02")
    doc_b = create_document(db, filename="CH-02.pdf", country="CH", external_code="CH-02")

    save_nlp_data_to_db(db, doc_a.id, {
        "sentences": [
            {
                "sent_id": 0,
                "tokens": [
                    {"word": "Der", "lemma": "der", "pos": "DET"},
                    {"word": "Vertrag", "lemma": "Vertrag", "pos": "NOUN"},
                    {"word": "Marille", "lemma": "Marille", "pos": "NOUN"},
                ],
            },
            {
                "sent_id": 1,
                "tokens": [
                    {"word": "Verträge", "lemma": "Vertrag", "pos": "NOUN"},
                    {"word": "Test", "lemma": "Test", "pos": "NOUN"},
                    {"word": "Tests", "lemma": "Test", "pos": "NOUN"},
                    {"word": "Teste", "lemma": "Test", "pos": "NOUN"},
                    {"word": "Testen", "lemma": "Test", "pos": "NOUN"},
                    {"word": "Testens", "lemma": "Test", "pos": "NOUN"},
                    {"word": "Testes", "lemma": "Test", "pos": "NOUN"},
                ],
            },
        ]
    })
    save_nlp_data_to_db(db, doc_b.id, {
        "sentences": [
            {
                "sent_id": 0,
                "tokens": [
                    {"word": "Der", "lemma": "der", "pos": "DET"},
                    {"word": "Vertrag", "lemma": "Vertrag", "pos": "NOUN"},
                    {"word": "Billett", "lemma": "Billett", "pos": "NOUN"},
                ],
            }
        ]
    })
    db.add(RegionalWord(lemma="Marille", region="AT", standard_de="Aprikose"))
    db.add(RegionalWord(lemma="Billett", region="CH", standard_de="Fahrkarte"))
    db.commit()

    res = compare_documents(db, doc_a.id, doc_b.id)

    # Общие леммы: der (DET) + Vertrag (NOUN); в shared_vocabulary только полнозначные
    assert res["shared_total"] == 2
    assert [it["lemma"] for it in res["shared_vocabulary"]] == ["Vertrag"]
    shared = res["shared_vocabulary"][0]
    assert shared["pos"] == "NOUN"
    assert shared["freq_a"] == 2
    assert shared["freq_b"] == 1
    assert shared["word_forms_a"] == ["Vertrag", "Verträge"]
    assert shared["word_forms_b"] == ["Vertrag"]

    # word_forms в сэмплах уникальной лексики: уникальные формы, не больше 5
    sample_a = {it["lemma"]: it for it in res["unique_a_sample"]}
    assert sample_a["Test"]["word_forms"] == [
        "Test", "Tests", "Teste", "Testen", "Testens",
    ]
    assert sample_a["Marille"]["word_forms"] == ["Marille"]
    sample_b = {it["lemma"]: it for it in res["unique_b_sample"]}
    assert sample_b["Billett"]["word_forms"] == ["Billett"]

    # word_forms в регионализмах обеих сторон
    assert res["unique_a_regional"][0]["lemma"] == "Marille"
    assert res["unique_a_regional"][0]["word_forms"] == ["Marille"]
    assert res["unique_b_regional"][0]["lemma"] == "Billett"
    assert res["unique_b_regional"][0]["word_forms"] == ["Billett"]


def test_export_comparison_xlsx_with_and_without_llm_items(db_session):
    db, _ = db_session
    doc_a, doc_b = _seed_two_docs(db)
    res = compare_documents(db, doc_a.id, doc_b.id)

    llm_items = [
        {
            "lemma_a": "Marille",
            "lemma_b": "Billett",
            "kind": "lexical_pair",
            "concept": "плод",
            "country": "AT",
            "meaning": "плод абрикоса",
            "confidence": 0.9,
            "comment": "LLM-пара-маркер",
        },
        {
            "lemma_a": "Velo",
            "lemma_b": "",
            "kind": "other",
            "concept": "",
            "country": "CH",
            "meaning": "",
            "confidence": 0.1,
            "comment": "шум-должен-быть-отфильтрован",
        },
    ]

    # С llm_items: фильтр kind != "other", колонки LLM-пар
    data_llm = export_comparison_xlsx(res, llm_items=llm_items)
    assert data_llm[:2] == b"PK"
    assert _COMPARISON_SHEETS <= _xlsx_sheet_names(data_llm)
    strings_llm = _xlsx_shared_strings(data_llm)
    assert "lemma_a" in strings_llm
    assert "LLM-пара-маркер" in strings_llm
    assert "шум-должен-быть-отфильтрован" not in strings_llm

    # Без llm_items: пары из semantic_candidates.llm_pool
    data_pool = export_comparison_xlsx(res)
    assert data_pool[:2] == b"PK"
    assert _COMPARISON_SHEETS <= _xlsx_sheet_names(data_pool)
    strings_pool = _xlsx_shared_strings(data_pool)
    assert "word_a" in strings_pool
    assert "Marille" in strings_pool

    # Пустые списки: книга валидна и содержит все 4 листа с заголовками
    data_empty = export_comparison_xlsx({})
    assert data_empty[:2] == b"PK"
    assert _COMPARISON_SHEETS <= _xlsx_sheet_names(data_empty)
    assert "word_a" in _xlsx_shared_strings(data_empty)

    # Пустые llm_items: лист «Найденные пары» с заголовками LLM-ветки
    data_empty_llm = export_comparison_xlsx({}, llm_items=[])
    assert data_empty_llm[:2] == b"PK"
    assert _COMPARISON_SHEETS <= _xlsx_sheet_names(data_empty_llm)
    assert "lemma_a" in _xlsx_shared_strings(data_empty_llm)


def test_export_comparison_xlsx_cleans_soft_hyphens_and_symbol_noise():
    """Мягкие переносы/переносы строк чистятся, чисто символьные токены отброшены."""
    res = {
        "shared_vocabulary": [
            {
                "lemma": "Ver\u00adfassungsschutz",
                "freq_a": 2,
                "freq_b": 1,
                "word_forms_a": ["Ver\u00adfassungsschutz", "§"],
                "word_forms_b": ["Verfassungsschutz"],
            },
            {"lemma": "§", "freq_a": 3, "freq_b": 3,
             "word_forms_a": ["§"], "word_forms_b": ["§"]},
            {"lemma": "•", "freq_a": 1, "freq_b": 1,
             "word_forms_a": ["•"], "word_forms_b": []},
        ],
        "unique_a_sample": [
            {
                "lemma": "Jänner",
                "freq": 1,
                "word_forms": ["Jä\u00adnner"],
                "contexts": ["Zeile 1\nZeile 2"],
            },
            {"lemma": "•", "freq": 1, "word_forms": ["•"], "contexts": ["•"]},
        ],
        "unique_b_regional": [
            {
                "lemma": "Marille",
                "region": "AT",
                "meaning": "Aprikose",
                "word_forms": ["Mar\u00adille"],
                "contexts": ["Ein Satz mit\u00ad\nWechsel.", "Zweiter\n  Kontext."],
            },
        ],
    }

    data = export_comparison_xlsx(res)
    assert data[:2] == b"PK"
    strings = _xlsx_shared_strings(data)
    assert "\u00ad" not in strings
    assert "Verfassungsschutz" in strings
    assert "Jänner" in strings
    assert "Ein Satz mit Wechsel. | Zweiter Kontext." in strings
    assert "§" not in strings
    assert "•" not in strings


def test_export_comparison_xlsx_structure_matches_ui():
    """Новая структура книги: 5 листов, пары без пустых сторон, орфография, шум."""
    from openpyxl import load_workbook

    res = {
        "doc_a": {"filename": "A.pdf", "country": "DE", "external_code": "DE-01"},
        "doc_b": {"filename": "B.pdf", "country": "CH", "external_code": "CH-01"},
        "shared_total": 5,
        "unique_a_total": 3,
        "unique_b_total": 4,
        "shared_vocabulary": [
            {"lemma": "Straftat", "freq_a": 2, "freq_b": 3,
             "word_forms_a": ["Straftat"], "word_forms_b": ["Straftat"]},
            {"lemma": "3", "freq_a": 1, "freq_b": 2},
            {"lemma": "x", "freq_a": 1, "freq_b": 1},
            {"lemma": "%", "freq_a": 1, "freq_b": 1},
            {"lemma": ".", "freq_a": 1, "freq_b": 1},
        ],
        "unique_a_regional": [
            {"lemma": "Marille", "region": "AT", "meaning": "Aprikose",
             "contexts": ["Ein Satz mit Marille."]},
        ],
        "unique_b_regional": [
            {"lemma": "Billett", "region": "CH", "meaning": "Fahrkarte",
             "contexts": []},
        ],
        "semantic_candidates": {
            "orthographic": [
                {"word_a": "Straße", "word_b": "Strasse",
                 "confidence": "ORTHOGRAPHIC"},
            ],
            "llm_pool": [],
        },
    }
    llm_items = [
        {
            "lemma_a": "Verstoß", "lemma_b": "Widerhandlung", "kind": "lexical_pair",
            "relation_type": "functional_equivalent", "concept": "нарушение",
            "meaning": "нарушение нормы", "confidence": 0.95, "comment": "пара",
            "context_a": "A context", "context_b": "B context",
        },
        {
            "lemma_a": "", "lemma_b": "NurB", "kind": "lexical_pair",
            "relation_type": "lexical_equivalent",
        },
        {
            "side": "B", "lemma": "BetmG", "lemma_a": "", "lemma_b": "BetmG",
            "country": "CH", "kind": "regional_word",
            "meaning": "Betäubungsmittelgesetz", "confidence": 1.0, "comment": "CH",
        },
    ]
    data = export_comparison_xlsx(res, llm_items=llm_items)
    wb = load_workbook(io.BytesIO(data))
    assert wb.sheetnames == [
        "Сводка", "Найденные пары", "Орфография", "Регионализмы",
        "Общая и уникальная лексика", "Общие термины (EXACT_MATCH)",
        "Служебные слова и аббревиатуры", "QA_Rejects",
        "Filtered_Pairs", "Частотное расхождение",
    ]

    def _rows(sheet: str):
        values = list(wb[sheet].iter_rows(values_only=True))
        headers = list(values[0])
        return headers, [dict(zip(headers, row)) for row in values[1:]]

    pair_headers, pairs = _rows("Найденные пары")
    assert pair_headers == [
        "lemma_a", "lemma_b", "relation_type", "concept", "meaning",
        "confidence", "comment", "context_a", "context_b",
    ]
    assert len(pairs) == 1
    assert pairs[0]["lemma_a"] == "Verstoß"
    assert pairs[0]["lemma_b"] == "Widerhandlung"
    assert pairs[0]["relation_type"] == "functional_equivalent"
    assert all(row["lemma_a"] not in (None, "") and row["lemma_b"] not in (None, "")
               for row in pairs)

    ortho_headers, ortho = _rows("Орфография")
    assert ortho_headers == ["word_a", "word_b", "confidence"]
    assert {"word_a": "Straße", "word_b": "Strasse",
            "confidence": "ORTHOGRAPHIC"} in ortho

    reg_headers, regional = _rows("Регионализмы")
    assert reg_headers == ["side", "country", "lemma", "meaning",
                           "confidence", "contexts", "layer"]
    keys = [(row["side"], row["lemma"]) for row in regional]
    assert len(keys) == len(set(keys))  # без дублей
    assert ("A", "Marille") in keys
    assert ("B", "Billett") in keys
    assert ("B", "BetmG") in keys
    assert all(row["lemma"] for row in regional)
    layers = {(row["side"], row["lemma"]): row["layer"] for row in regional}
    assert layers[("A", "Marille")] == "lexical_regionalism"
    assert layers[("B", "Billett")] == "lexical_regionalism"
    assert layers[("B", "BetmG")] == "legal_institution"

    vocab_headers, vocab = _rows("Общая и уникальная лексика")
    lemmas = {row["lemma"] for row in vocab}
    assert "Straftat" in lemmas
    assert not ({"3", "x", "%", "."} & lemmas)

    _, summary = _rows("Сводка")
    summary_map = {row["Показатель"]: row["Значение"] for row in summary}
    assert summary_map["Пар A ↔ B"] == 1
    assert summary_map["Орфографических пар (ß ↔ ss)"] == 1
    assert summary_map["Регионализмов A"] == 1
    assert summary_map["Регионализмов B"] == 2
    assert summary_map["Регионализмов всего"] == 3
    assert summary_map["Лексических регионализмов"] == 2
    assert summary_map["Правовых/институциональных реалий"] == 1
    assert summary_map["Ведомственных терминов (слой)"] == 0


def test_api_compare_endpoint(db_session, monkeypatch):
    db, Session = db_session
    doc_a, doc_b = _seed_two_docs(db)
    monkeypatch.setattr(api_main, "SessionLocal", Session)

    client = TestClient(api_main.app)
    resp = client.post("/api/compare", json={"doc_a_id": doc_a.id, "doc_b_id": doc_b.id})
    assert resp.status_code == 200
    body = resp.json()
    assert body["unique_a_regional"][0]["lemma"] == "Marille"
    assert body["unique_b_regional"][0]["lemma"] == "Billett"

    resp_404 = client.post("/api/compare", json={"doc_a_id": 999, "doc_b_id": doc_b.id})
    assert resp_404.status_code == 404


# ------------------------------------------------------------------ /api/v1 (Этап 0)

def test_v1_compare_caches_result_and_exports_xlsx(db_session, monkeypatch):
    db, Session = db_session
    doc_a, doc_b = _seed_two_docs(db)
    monkeypatch.setattr(api_v1, "SessionLocal", Session)
    comparison_cache.clear_comparisons()
    client = TestClient(api_main.app)

    resp = client.post("/api/v1/compare", json={
        "doc_a_id": doc_a.id, "doc_b_id": doc_b.id,
    })
    assert resp.status_code == 200
    body = resp.json()
    run_id = body["run_id"]
    assert body["compare"]["doc_a"]["display_name"] == "AT-01.pdf"
    assert body["compare"]["doc_b"]["display_name"] == "CH-01.pdf"
    assert body["llm_items"] is None

    entry = comparison_cache.get_comparison(run_id)
    assert entry is not None
    assert entry.params_hash == body["params_hash"]

    # Экспорт .xlsx строится из кэша без повторного compare/LLM.
    xresp = client.get(f"/api/v1/compare/{run_id}/export.xlsx")
    assert xresp.status_code == 200
    assert xresp.content[:2] == b"PK"
    assert "spreadsheetml" in xresp.headers["content-type"]

    assert client.get("/api/v1/compare/unknown/export.xlsx").status_code == 404
    assert client.post("/api/v1/compare", json={
        "doc_a_id": 999, "doc_b_id": doc_b.id,
    }).status_code == 404
    comparison_cache.clear_comparisons()


def test_comparison_cache_ttl_and_lru():
    comparison_cache.clear_comparisons()
    comparison_cache.put_comparison("a", {"n": 1}, None, "h", now=1000.0)
    assert comparison_cache.get_comparison("a", now=1010.0) is not None
    expired_at = 1000.0 + comparison_cache.COMPARISON_TTL_SECONDS + 1
    assert comparison_cache.get_comparison("a", now=expired_at) is None

    comparison_cache.clear_comparisons()
    comparison_cache.put_comparison("x", {}, None, "h", max_entries=2, now=1.0)
    comparison_cache.put_comparison("y", {}, None, "h", max_entries=2, now=1.0)
    comparison_cache.get_comparison("x", now=1.0)  # x становится свежей (MRU)
    comparison_cache.put_comparison("z", {}, None, "h", max_entries=2, now=1.0)
    assert comparison_cache.get_comparison("x", now=1.0) is not None
    assert comparison_cache.get_comparison("z", now=1.0) is not None
    assert comparison_cache.get_comparison("y", now=1.0) is None
    comparison_cache.clear_comparisons()


def test_compare_params_hash_is_deterministic():
    h1 = comparison_cache.compute_params_hash(1, 2, True, 120)
    h2 = comparison_cache.compute_params_hash(1, 2, True, 120)
    h3 = comparison_cache.compute_params_hash(1, 2, False, 120)
    assert h1 == h2
    assert h1 != h3


def test_v1_compare_save_respects_region_gate(db_session, monkeypatch):
    db, Session = db_session
    doc_a, doc_b = _seed_two_docs(db)  # страны AT и CH
    monkeypatch.setattr(api_v1, "SessionLocal", Session)
    comparison_cache.clear_comparisons()
    client = TestClient(api_main.app)

    run_id = client.post("/api/v1/compare", json={
        "doc_a_id": doc_a.id, "doc_b_id": doc_b.id,
    }).json()["run_id"]

    # Обычная пара A<->B сохраняется без гейта региона.
    pair_resp = client.post("/api/v1/compare/save", json={
        "run_id": run_id,
        "items": [{
            "lemma_a": "Marille", "lemma_b": "Billett", "kind": "lexical_pair",
            "concept": "плод", "meaning": "плод", "confidence": 0.9,
        }],
    })
    assert pair_resp.status_code == 200
    assert pair_resp.json()["comparison_results"] == 1
    assert pair_resp.json()["lexical_pairs"] == 1

    # Регионализм с регионом, не совпадающим со страной документа стороны,
    # не пишется в словарь без явного подтверждения.
    flagged = {
        "side": "B", "lemma": "Jänner", "lemma_a": "", "lemma_b": "Jänner",
        "country": "AT", "kind": "regional_word", "meaning": "январь",
        "confidence": 0.8,
    }
    blocked = client.post("/api/v1/compare/save", json={
        "run_id": run_id, "items": [flagged],
    })
    assert blocked.status_code == 200
    assert blocked.json()["regional_dictionary"] == 0

    confirmed = client.post("/api/v1/compare/save", json={
        "run_id": run_id, "items": [flagged], "region_confirmed": True,
    })
    assert confirmed.status_code == 200
    assert confirmed.json()["regional_dictionary"] == 1

    assert client.post("/api/v1/compare/save", json={
        "run_id": "unknown", "items": [flagged],
    }).status_code == 404
    comparison_cache.clear_comparisons()


# ------------------------------------------------------------------ T1: EXACT_MATCH

def test_compare_documents_exact_matches_layer(db_session):
    """T1: одинаковые термины выводятся слоем EXACT_MATCH (freq + контексты)."""
    db, _ = db_session
    doc_a = create_document(db, filename="DE-x.pdf", country="DE")
    doc_b = create_document(db, filename="CH-x.pdf", country="CH")
    save_nlp_data_to_db(db, doc_a.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Betrug", "lemma": "Betrug", "pos": "NOUN"},
        {"word": "und", "lemma": "und", "pos": "CCONJ"},
        {"word": "Sachbeschädigung", "lemma": "Sachbeschädigung", "pos": "NOUN"},
    ]}]})
    save_nlp_data_to_db(db, doc_b.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Betrug", "lemma": "Betrug", "pos": "NOUN"},
        {"word": "und", "lemma": "und", "pos": "CCONJ"},
    ]}]})

    res = compare_documents(db, doc_a.id, doc_b.id)
    exact = {it["lemma"]: it for it in res["exact_matches"]}
    assert "Betrug" in exact
    assert exact["Betrug"]["relation_type"] == "EXACT_MATCH"
    assert exact["Betrug"]["freq_a"] == 1
    assert exact["Betrug"]["freq_b"] == 1
    assert exact["Betrug"]["contexts_a"]  # реальный контекст-предложение
    # Служебный CCONJ 'und' в слой EXACT_MATCH не попадает
    assert "und" not in exact
    # Уникальный термин не является EXACT_MATCH
    assert "Sachbeschädigung" not in exact


def test_export_comparison_xlsx_exact_matches_sheet_and_summary():
    """T1: лист «Общие термины (EXACT_MATCH)» и счётчик в «Сводке»."""
    from openpyxl import load_workbook

    res = {
        "exact_matches": [
            {"lemma": "Betrug", "pos": "NOUN", "relation_type": "EXACT_MATCH",
             "freq_a": 14, "freq_b": 16, "word_forms_a": ["Betrug"],
             "word_forms_b": ["Betrug"], "contexts_a": ["A kontext"],
             "contexts_b": ["B kontext"]},
        ],
    }
    data = export_comparison_xlsx(res)
    wb = load_workbook(io.BytesIO(data))
    assert "Общие термины (EXACT_MATCH)" in wb.sheetnames
    values = list(wb["Общие термины (EXACT_MATCH)"].iter_rows(values_only=True))
    headers = list(values[0])
    assert headers == [
        "relation_type", "lemma", "pos", "freq_a", "freq_b",
        "word_forms_a", "word_forms_b", "contexts_a", "contexts_b",
        "pages_a", "pages_b",
    ]
    row = dict(zip(headers, values[1]))
    assert row["lemma"] == "Betrug"
    assert row["relation_type"] == "EXACT_MATCH"

    summary = list(wb["Сводка"].iter_rows(values_only=True))
    smap = {r[0]: r[1] for r in summary[1:]}
    assert smap["Общих терминов (EXACT_MATCH)"] == 1


def test_export_summary_includes_overflow_counter():
    """T3: счётчик overflow-кандидатов в «Сводке»."""
    from openpyxl import load_workbook

    res = {"semantic_candidates": {
        "distinctive_overflow_a": [{"lemma": "Tatortprinzip"}],
        "distinctive_overflow_b": [{"lemma": "Wohnungseinbruchdiebstahl"}],
    }}
    data = export_comparison_xlsx(res)
    wb = load_workbook(io.BytesIO(data))
    summary = list(wb["Сводка"].iter_rows(values_only=True))
    smap = {r[0]: r[1] for r in summary[1:]}
    assert smap["Кандидатов сверх окна (overflow)"] == 2


def test_regionalism_counter_excludes_departmental_layer():
    """T5: ведомственный слой не завышает счётчик регионализмов."""
    from openpyxl import load_workbook

    res = {"unique_a_regional": [
        {"lemma": "Häufigkeitszahl", "region": "DE",
         "meaning": "Häufigkeitszahl", "contexts": ["ctx"]},
        {"lemma": "Marille", "region": "AT", "meaning": "Aprikose",
         "contexts": []},
    ]}
    data = export_comparison_xlsx(res)
    wb = load_workbook(io.BytesIO(data))
    summary = list(wb["Сводка"].iter_rows(values_only=True))
    smap = {r[0]: r[1] for r in summary[1:]}
    assert smap["Регионализмов A"] == 1                 # только Marille
    assert smap["Лексических регионализмов"] == 1
    assert smap["Ведомственных терминов (слой)"] == 1
    reg = list(wb["Регионализмы"].iter_rows(values_only=True))
    headers = list(reg[0])
    assert "layer" in headers
    layers = {
        row[headers.index("lemma")]: row[headers.index("layer")]
        for row in reg[1:]
    }
    assert layers["Häufigkeitszahl"] == "departmental_term"
    assert layers["Marille"] == "lexical_regionalism"


def test_export_qa_rejects_sheet():
    """T7: лист QA_Rejects ловит спорные матчи, kind=other и битые токены."""
    from openpyxl import load_workbook

    res = {"shared_vocabulary": [
        {"lemma": "Ver\u200bfassung", "freq_a": 1, "freq_b": 1},
    ]}
    llm_items = [
        {"side": "B", "lemma": "BetmG", "kind": "regional_word",
         "meaning": "Betäubungsmittelgesetz",
         "region_review": "требует проверки региона: регион CH"},
        {"lemma_a": "Velo", "lemma_b": "", "kind": "other"},
    ]
    data = export_comparison_xlsx(res, llm_items=llm_items)
    wb = load_workbook(io.BytesIO(data))
    assert "QA_Rejects" in wb.sheetnames
    rows = list(wb["QA_Rejects"].iter_rows(values_only=True))
    headers = list(rows[0])
    assert headers == ["source", "lemma", "reason", "detail"]
    reasons = " | ".join(str(r[headers.index("reason")]) for r in rows[1:])
    assert "проверки региона" in reasons
    assert "kind=other" in reasons
    assert "битый токен" in reasons
    # Битый токен НЕ попал в чистый лист «Общая и уникальная лексика»
    vocab = list(wb["Общая и уникальная лексика"].iter_rows(values_only=True))
    vheaders = list(vocab[0])
    lemmas = {r[vheaders.index("lemma")] for r in vocab[1:]}
    assert "Ver\u200bfassung" not in lemmas


def test_compare_documents_exact_matches_carry_page_evidence(db_session):
    """T6: evidence — страницы контекста попадают в exact_matches."""
    db, _ = db_session
    doc_a = create_document(db, filename="DE-p.pdf", country="DE")
    doc_b = create_document(db, filename="CH-p.pdf", country="CH")
    save_nlp_data_to_db(db, doc_a.id, {"sentences": [{"sent_id": 0, "page": 3,
        "tokens": [{"word": "Betrug", "lemma": "Betrug", "pos": "NOUN"}]}]})
    save_nlp_data_to_db(db, doc_b.id, {"sentences": [{"sent_id": 0, "page": 7,
        "tokens": [{"word": "Betrug", "lemma": "Betrug", "pos": "NOUN"}]}]})

    res = compare_documents(db, doc_a.id, doc_b.id)
    exact = {it["lemma"]: it for it in res["exact_matches"]}
    assert exact["Betrug"]["context_pages_a"] == [3]
    assert exact["Betrug"]["context_pages_b"] == [7]


def test_function_word_and_abbreviation_detection():
    """T4: детектор служебных слов/аббревиатур."""
    from src.analysis.layers import is_abbreviation, is_function_word_candidate
    assert is_abbreviation("AIG") is True
    assert is_abbreviation("inkl.") is True
    assert is_abbreviation("einschl.") is True
    assert is_abbreviation("Marille") is False
    assert is_abbreviation("insgesamt") is False
    assert is_function_word_candidate("insgesamt") is True
    assert is_function_word_candidate("inkl.") is True
    assert is_function_word_candidate("einschl.") is True
    assert is_function_word_candidate("total") is True
    assert is_function_word_candidate("Marille") is False


def test_compare_documents_collects_function_words_layer(db_session):
    """T4: служебные слова/аббревиатуры — отдельный слой, не регионализм."""
    db, _ = db_session
    doc_a = create_document(db, filename="DE-f.pdf", country="DE")
    doc_b = create_document(db, filename="CH-f.pdf", country="CH")
    save_nlp_data_to_db(db, doc_a.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "insgesamt", "lemma": "insgesamt", "pos": "ADV"},
        {"word": "Marille", "lemma": "Marille", "pos": "NOUN"},
    ]}]})
    save_nlp_data_to_db(db, doc_b.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "insgesamt", "lemma": "insgesamt", "pos": "ADV"},
        {"word": "inkl.", "lemma": "inkl.", "pos": "ADP"},
    ]}]})
    res = compare_documents(db, doc_a.id, doc_b.id)
    fw = {it["lemma"]: it for it in res["function_words"]}
    assert fw["insgesamt"]["kind"] == "function_word"
    assert fw["insgesamt"]["freq_a"] == 1 and fw["insgesamt"]["freq_b"] == 1
    assert fw["inkl."]["kind"] == "abbreviation"
    assert "Marille" not in fw  # не служебное слово/аббревиатура


def test_export_function_words_sheet_and_counter():
    """T4: лист «Служебные слова и аббревиатуры» и счётчик в «Сводке»."""
    from openpyxl import load_workbook

    res = {"function_words": [
        {"lemma": "insgesamt", "kind": "function_word", "freq_a": 3, "freq_b": 2,
         "word_forms_a": ["insgesamt"], "word_forms_b": ["insgesamt"],
         "contexts_a": ["ctx"], "contexts_b": []},
        {"lemma": "inkl.", "kind": "abbreviation", "freq_a": 0, "freq_b": 5,
         "word_forms_a": [], "word_forms_b": ["inkl."],
         "contexts_a": [], "contexts_b": ["ctx"]},
    ]}
    data = export_comparison_xlsx(res)
    wb = load_workbook(io.BytesIO(data))
    assert "Служебные слова и аббревиатуры" in wb.sheetnames
    rows = list(wb["Служебные слова и аббревиатуры"].iter_rows(values_only=True))
    headers = list(rows[0])
    assert headers == [
        "lemma", "kind", "freq_a", "freq_b",
        "word_forms_a", "word_forms_b", "contexts_a", "contexts_b",
    ]
    summary = list(wb["Сводка"].iter_rows(values_only=True))
    smap = {r[0]: r[1] for r in summary[1:]}
    assert smap["Служебных слов/аббревиатур"] == 2


def test_export_selfcheck_and_source_binding():
    """T11: самопроверка счётчиков и QA для строк без привязки к источнику."""
    from openpyxl import load_workbook

    res = {
        "doc_a": {"filename": "A.pdf", "country": "DE"},
        "doc_b": {"filename": "B.pdf", "country": "CH"},
        "unique_b_regional": [
            {"lemma": "Billett", "region": "CH", "meaning": "Fahrkarte",
             "contexts": []},
        ],
    }
    llm_items = [
        {"lemma_a": "Verstoß", "lemma_b": "Widerhandlung",
         "kind": "lexical_pair", "relation_type": "functional_equivalent",
         "context_a": "", "context_b": ""},
    ]
    data = export_comparison_xlsx(res, llm_items=llm_items)
    wb = load_workbook(io.BytesIO(data))
    summary = list(wb["Сводка"].iter_rows(values_only=True))
    smap = {r[0]: r[1] for r in summary[1:]}
    assert smap["Самопроверка"] == "OK"
    assert smap["Без привязки к источнику (QA)"] >= 1

    qa = list(wb["QA_Rejects"].iter_rows(values_only=True))
    headers = list(qa[0])
    reasons = [r[headers.index("reason")] for r in qa[1:]]
    assert any("нет привязки к источнику" in str(x) for x in reasons)

    # Счётчик пар совпадает с фактическим числом строк листа
    pairs_sheet = list(wb["Найденные пары"].iter_rows(values_only=True))
    assert smap["Пар A ↔ B"] == len(pairs_sheet) - 1


# ------------------------------------------------------------------ фоновые задачи сравнения

def _wait_compare_job(client, job_id: str, timeout: float = 5.0) -> dict:
    """Опрашивать GET /compare/jobs/{job_id} до терминального статуса."""
    deadline = time.time() + timeout
    body: dict = {}
    while time.time() < deadline:
        resp = client.get(f"/api/v1/compare/jobs/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("done", "error", "cancelled"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"Задача не завершилась за {timeout} c: {body}")


def test_v1_compare_job_polls_done_and_exports_xlsx(db_session, monkeypatch):
    db, Session = db_session
    doc_a, doc_b = _seed_two_docs(db)
    monkeypatch.setattr(api_v1, "SessionLocal", Session)
    comparison_cache.clear_comparisons()
    comparison_cache.clear_compare_jobs()
    client = TestClient(api_main.app)

    start = client.post("/api/v1/compare/jobs", json={
        "doc_a_id": doc_a.id, "doc_b_id": doc_b.id,
    })
    assert start.status_code == 200
    body = start.json()
    assert body["status"] == "queued"
    assert body["timeout_sec"] > 0
    job_id = body["job_id"]

    status = _wait_compare_job(client, job_id)
    assert status["job_id"] == job_id
    assert status["status"] == "done"
    assert status["stage"] == "done"
    assert status["percent"] == 100
    assert status["elapsed_sec"] >= 0
    assert status["cancel_requested"] is False
    result = status["result"]
    assert result["compare"]["doc_a"]["display_name"] == "AT-01.pdf"
    assert result["llm_items"] is None

    # Результат лежит в том же кэше, что и у синхронного /compare
    xresp = client.get(f"/api/v1/compare/{result['run_id']}/export.xlsx")
    assert xresp.status_code == 200
    assert xresp.content[:2] == b"PK"

    assert client.post("/api/v1/compare/jobs", json={
        "doc_a_id": 999, "doc_b_id": doc_b.id,
    }).status_code == 404
    assert client.get("/api/v1/compare/jobs/unknown").status_code == 404
    assert client.post("/api/v1/compare/jobs/unknown/cancel").status_code == 404
    comparison_cache.clear_comparisons()
    comparison_cache.clear_compare_jobs()


def test_v1_compare_job_reports_retry_fields_via_on_retry(db_session, monkeypatch):
    from src.analysis import compare_llm as compare_llm_module

    db, Session = db_session
    doc_a, doc_b = _seed_two_docs(db)
    monkeypatch.setattr(api_v1, "SessionLocal", Session)
    comparison_cache.clear_comparisons()
    comparison_cache.clear_compare_jobs()
    client = TestClient(api_main.app)

    def fake_complete_once(prompt, temperature=0.1, on_retry=None):
        if on_retry is not None:
            on_retry(1, 3, 1.0, "429 rate limit")
        if "terms_a:" in prompt:
            return json.dumps({"pairs": [], "regionalisms": []})
        return json.dumps({"items": []})

    monkeypatch.setattr(compare_llm_module, "complete_once", fake_complete_once)

    start = client.post("/api/v1/compare/jobs", json={
        "doc_a_id": doc_a.id, "doc_b_id": doc_b.id, "use_llm": True,
    })
    assert start.status_code == 200, start.text
    status = _wait_compare_job(client, start.json()["job_id"])
    assert status["status"] == "done"
    assert status["retry_attempt"] == 1
    assert status["retry_max"] == 3
    assert status["retry_wait_sec"] == 1.0
    assert status["retry_reason"] == "429 rate limit"
    assert status["result"]["llm_items"] == []
    comparison_cache.clear_comparisons()
    comparison_cache.clear_compare_jobs()


def test_v1_compare_job_cancel_stops_between_llm_batches(db_session, monkeypatch):
    from src.analysis import compare_llm as compare_llm_module

    db, Session = db_session
    doc_a, doc_b = _seed_two_docs(db)
    monkeypatch.setattr(api_v1, "SessionLocal", Session)
    comparison_cache.clear_comparisons()
    comparison_cache.clear_compare_jobs()
    client = TestClient(api_main.app)

    started = threading.Event()
    release = threading.Event()

    def fake_complete_once(prompt, temperature=0.1, on_retry=None):
        started.set()
        assert release.wait(timeout=5)
        if "terms_a:" in prompt:
            return json.dumps({"pairs": [], "regionalisms": []})
        return json.dumps({"items": []})

    monkeypatch.setattr(compare_llm_module, "complete_once", fake_complete_once)

    start = client.post("/api/v1/compare/jobs", json={
        "doc_a_id": doc_a.id, "doc_b_id": doc_b.id, "use_llm": True,
    })
    assert start.status_code == 200, start.text
    job_id = start.json()["job_id"]

    try:
        assert started.wait(timeout=5), "LLM-вызов не стартовал"
        running = client.get(f"/api/v1/compare/jobs/{job_id}").json()
        assert running["status"] == "running"
        assert running["stage"] == "discovery"

        cancel = client.post(f"/api/v1/compare/jobs/{job_id}/cancel")
        assert cancel.status_code == 200
        assert cancel.json()["job_id"] == job_id
        assert client.get(f"/api/v1/compare/jobs/{job_id}").json()[
            "cancel_requested"
        ] is True
    finally:
        release.set()

    status = _wait_compare_job(client, job_id)
    assert status["status"] == "cancelled"
    assert status["stage"] == "cancelled"
    assert status["result"] is None
    comparison_cache.clear_comparisons()
    comparison_cache.clear_compare_jobs()


def test_export_xlsx_filtered_pairs_and_divergence_keep_qa_and_selfcheck_ok():
    """Filtered_Pairs и частотное расхождение пишутся; QA_Rejects=0, Самопроверка=OK."""
    from openpyxl import load_workbook

    res = {
        "doc_a": {"filename": "A.pdf", "country": "DE", "external_code": "DE-01"},
        "doc_b": {"filename": "B.pdf", "country": "AT", "external_code": "AT-01"},
        "shared_total": 1,
        "unique_a_total": 1,
        "unique_b_total": 1,
        "shared_vocabulary": [
            {"lemma": "Polizei", "freq_a": 2, "freq_b": 2,
             "word_forms_a": ["Polizei"], "word_forms_b": ["Polizei"]},
        ],
        "exact_matches": [
            {"lemma": "Polizei", "pos": "NOUN", "freq_a": 2, "freq_b": 2,
             "word_forms_a": ["Polizei"], "word_forms_b": ["Polizei"],
             "contexts_a": ["Die Polizei."], "contexts_b": ["Die Polizei."]},
        ],
        "function_words": [],
        "unique_a_regional": [],
        "unique_b_regional": [],
        "frequency_divergence_a": [
            {"lemma": "Anzeige", "pos": "NOUN", "freq_own": 233,
             "freq_other": 4, "ratio": 58.2},
        ],
        "frequency_divergence_b": [],
        "verification_rejected": [
            {"type": "pair", "lemma_a": "Deutschland", "lemma_b": "Österreich",
             "relation_type": "lexical_equivalent", "country": "",
             "meaning": "", "comment": "детерминированный фильтр: гео-пара"},
        ],
        "semantic_candidates": {"orthographic": [], "llm_pool": []},
    }
    data = export_comparison_xlsx(res)
    wb = load_workbook(io.BytesIO(data))

    def _rows(sheet):
        values = list(wb[sheet].iter_rows(values_only=True))
        headers = list(values[0])
        return headers, [dict(zip(headers, row)) for row in values[1:]]

    fp_headers, fp_rows = _rows("Filtered_Pairs")
    assert fp_headers == ["type", "lemma_a", "lemma_b", "lemma", "relation_type",
                          "country", "meaning", "comment"]
    assert len(fp_rows) == 1
    assert fp_rows[0]["lemma_a"] == "Deutschland"
    assert "гео-пара" in fp_rows[0]["comment"]

    div_headers, div_rows = _rows("Частотное расхождение")
    assert div_headers == ["side", "lemma", "pos", "freq_own", "freq_other", "ratio"]
    assert div_rows == [{"side": "A", "lemma": "Anzeige", "pos": "NOUN",
                         "freq_own": 233, "freq_other": 4, "ratio": 58.2}]

    _, qa_rows = _rows("QA_Rejects")
    assert qa_rows == []  # отклонённые верификатором НЕ попадают в QA_Rejects

    _, summary = _rows("Сводка")
    summary_map = {row["Показатель"]: row["Значение"] for row in summary}
    assert summary_map["Самопроверка"] == "OK"


def test_v1_compare_response_has_divergence_and_filtered_fields(db_session, monkeypatch):
    """JSON-ответ /api/v1/compare содержит frequency_divergence и filtered_pairs."""
    db, Session = db_session
    doc_a, doc_b = _seed_two_docs(db)
    monkeypatch.setattr(api_v1, "SessionLocal", Session)
    comparison_cache.clear_comparisons()
    client = TestClient(api_main.app)

    resp = client.post("/api/v1/compare", json={
        "doc_a_id": doc_a.id, "doc_b_id": doc_b.id,
    })
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body.get("frequency_divergence"), list)
    assert isinstance(body.get("filtered_pairs"), list)
    comparison_cache.clear_comparisons()


def test_comparison_extra_reuses_excel_helpers():
    """_comparison_extra отдаёт те же структуры, что листы Excel."""
    from src.api.v1 import _comparison_extra

    res = {
        "frequency_divergence_a": [
            {"lemma": "Behandlung", "pos": "NOUN", "freq_own": 30,
             "freq_other": 2, "ratio": 7.5},
        ],
        "frequency_divergence_b": [],
        "verification_rejected": [
            {"type": "pair", "lemma_a": "Berlin", "lemma_b": "Wien",
             "relation_type": "lexical_equivalent", "country": "",
             "meaning": "", "comment": "детерминированный фильтр: гео-пара"},
        ],
    }
    extra = _comparison_extra(res)
    assert extra["frequency_divergence"] == [
        {"side": "A", "lemma": "Behandlung", "pos": "NOUN",
         "freq_own": 30, "freq_other": 2, "ratio": 7.5},
    ]
    assert len(extra["filtered_pairs"]) == 1
    assert extra["filtered_pairs"][0]["lemma_a"] == "Berlin"
    assert "гео-пара" in extra["filtered_pairs"][0]["comment"]


def test_v1_compare_filtered_pairs_matches_excel(db_session, monkeypatch):
    """Отклонённая на Verification пара приходит в filtered_pairs и совпадает с Excel."""
    from openpyxl import load_workbook
    from src.analysis import compare_llm as compare_llm_module

    db, Session = db_session
    doc_a = create_document(db, filename="de.pdf", country="DE")
    doc_b = create_document(db, filename="at.pdf", country="AT")
    save_nlp_data_to_db(db, doc_a.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Klinik", "lemma": "Klinik", "pos": "NOUN"},
        {"word": "Behandlung", "lemma": "Behandlung", "pos": "NOUN"},
    ]}]})
    save_nlp_data_to_db(db, doc_b.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Ordination", "lemma": "Ordination", "pos": "NOUN"},
        {"word": "Therapie", "lemma": "Therapie", "pos": "NOUN"},
    ]}]})

    def fake_complete_once(prompt, temperature=0.1, on_retry=None):
        if "terms_a:" in prompt:
            return json.dumps({
                "pairs": [{
                    "lemma_a": "Behandlung", "lemma_b": "Ordination",
                    "relation_type": "lexical_equivalent",
                    "concept": "лечение", "meaning": "лечение",
                    "confidence": 0.9, "comment": "тест",
                }],
                "regionalisms": [],
            }, ensure_ascii=False)
        return json.dumps({"items": [{
            "id": 0, "verified": False, "confidence": 0.1,
            "comment": "не эквивалент (тест)",
        }]}, ensure_ascii=False)

    monkeypatch.setattr(compare_llm_module, "complete_once", fake_complete_once)
    monkeypatch.setattr(api_v1, "SessionLocal", Session)
    comparison_cache.clear_comparisons()
    comparison_cache.clear_compare_jobs()
    client = TestClient(api_main.app)

    resp = client.post("/api/v1/compare", json={
        "doc_a_id": doc_a.id, "doc_b_id": doc_b.id, "use_llm": True,
    })
    assert resp.status_code == 200, resp.text
    body = resp.json()
    fp = body["filtered_pairs"]
    assert len(fp) == 1
    assert fp[0]["lemma_a"] == "Behandlung"
    assert fp[0]["lemma_b"] == "Ordination"
    assert "не эквивалент" in fp[0]["comment"]

    # Excel-лист Filtered_Pairs совпадает с API filtered_pairs
    xresp = client.get(f"/api/v1/compare/{body['run_id']}/export.xlsx")
    assert xresp.status_code == 200
    wb = load_workbook(io.BytesIO(xresp.content))
    vals = list(wb["Filtered_Pairs"].iter_rows(values_only=True))
    headers = list(vals[0])
    rows = [dict(zip(headers, r)) for r in vals[1:]]
    assert len(rows) == 1
    assert rows[0]["lemma_a"] == "Behandlung"
    assert rows[0]["lemma_b"] == "Ordination"
    assert rows[0]["comment"] == fp[0]["comment"]

    # Асинхронная задача /compare/jobs тоже отдаёт filtered_pairs
    start = client.post("/api/v1/compare/jobs", json={
        "doc_a_id": doc_a.id, "doc_b_id": doc_b.id, "use_llm": True,
    })
    assert start.status_code == 200, start.text
    status = _wait_compare_job(client, start.json()["job_id"])
    assert status["status"] == "done"
    assert len(status["result"]["filtered_pairs"]) == 1
    assert status["result"]["filtered_pairs"][0]["lemma_a"] == "Behandlung"
    comparison_cache.clear_comparisons()
    comparison_cache.clear_compare_jobs()
