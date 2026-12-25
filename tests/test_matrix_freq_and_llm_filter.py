"""Тесты доработок вкладки «Матрица»: FREQ > 3 букв, P1/P3/P9 и LLM-фильтрация (mock LLM)."""

import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.analysis import llm_filter as lf
from src.db.crud import create_document, get_frequency_table, save_nlp_data_to_db
from src.db.models import Base, QueryParameter
from src.query import engine as qe
from src.query.defaults import seed_defaults


@pytest.fixture()
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def _fake_nlp(sentences):
    return {"sentences": [
        {"sent_id": i, "tokens": [
            {"word": w, "lemma": lem, "pos": pos} for w, lem, pos in s
        ]}
        for i, s in enumerate(sentences)
    ]}


def _param(db, code):
    return db.query(QueryParameter).filter(QueryParameter.code == code).first()


def _llm_answer_from_prompt(prompt: str, is_keep) -> str:
    """Mock LLM: строит ответы 'N=<num>: yes/no' по строкам промпта."""
    lines = []
    for line in prompt.splitlines():
        if not line.startswith("N="):
            continue
        num = line.split("|")[0].strip()[2:]
        lines.append(f"N={num}: {'yes' if is_keep(line) else 'no'}")
    return "\n".join(lines)


# --- 1. FREQ 1-5: только слова длиной строго больше 3 букв --------------------

def test_freq_filters_short_words_but_keeps_document_metrics(db):
    doc = create_document(db, "de.txt", country="DE", external_code="DE-F1")
    save_nlp_data_to_db(db, doc.id, _fake_nlp([
        [("Die", "der", "DET"), ("hat", "haben", "AUX"), ("ein", "ein", "DET"),
         ("Haus", "Haus", "NOUN"), ("in", "in", "ADP"), ("Wien", "Wien", "PROPN")],
        [("Der", "der", "DET"), ("Mann", "Mann", "NOUN"), ("geht", "gehen", "VERB"),
         ("zum", "zu", "ADP"), ("Bahnhof", "Bahnhof", "NOUN")],
    ]))
    seed_defaults(db)
    param = _param(db, "FREQ-1-5")
    res = qe.run_parameter(db, param)
    markers = {
        row["marker"].split(" x ")[0]
        for row in qe.statistics_by_marker(db, "FREQ-1-5")
    }
    # Короткие леммы (<= 3 букв) в выдачу FREQ не попадают.
    assert "der" not in markers   # 3 буквы
    assert "ein" not in markers   # 3 буквы
    assert "zu" not in markers    # 2 буквы (словоформа zum)
    assert "in" not in markers    # 2 буквы
    # Длинные леммы остаются (словоформы hat/geht дают леммы haben/gehen).
    assert {"Haus", "Wien", "Mann", "gehen", "Bahnhof", "haben"} <= markers
    assert res["hits"] == len(markers)

    # Общие метрики документа не сломаны: частотный словарь по-прежнему
    # содержит короткие слова.
    freq_lemmas = {row["lemma"] for row in get_frequency_table(db, doc.id)}
    assert {"der", "ein", "in", "zu"} <= freq_lemmas


def test_has_enough_letters_boundary():
    assert not qe._has_enough_letters("der")      # 3 буквы — мало
    assert not qe._has_enough_letters("in")       # 2 буквы — мало
    assert not qe._has_enough_letters("2024")     # цифры не буквы
    assert qe._has_enough_letters("Haus")         # 4 буквы — ок
    assert qe._has_enough_letters("müssen")       # умлаут считается буквой


# --- 2. P1: модальные глаголы и все словоформы --------------------------------

def test_p1_markers_cover_modal_verbs_and_all_forms(db):
    seed_defaults(db)
    p1 = _param(db, "P1")
    markers = json.loads(p1.markers)
    for verb in ("sollen", "müssen", "dürfen", "mögen", "können"):
        assert verb in markers

    doc = create_document(db, "de.txt", country="DE", external_code="DE-P1")
    save_nlp_data_to_db(db, doc.id, _fake_nlp([
        [("Sie", "sie", "PRON"), ("muss", "müssen", "VERB"), ("arbeiten", "arbeiten", "VERB")],
        [("Er", "er", "PRON"), ("soll", "sollen", "VERB"), ("kommen", "kommen", "VERB")],
        [("Man", "man", "PRON"), ("darf", "dürfen", "VERB"), ("das", "der", "PRON")],
        [("Sie", "sie", "PRON"), ("mag", "mögen", "VERB"), ("Kaffee", "Kaffee", "NOUN")],
        [("Er", "er", "PRON"), ("kann", "können", "VERB"), ("lesen", "lesen", "VERB")],
    ]))
    res = qe.run_parameter(db, p1)
    assert res["hits"] == 5
    forms = {item["word_form"] for item in qe.hits_with_context(db, "P1")}
    assert forms == {"muss", "soll", "darf", "mag", "kann"}


# --- 3. P3: модальные глаголы без man ----------------------------------------

def test_p3_markers_have_modals_and_no_man(db):
    seed_defaults(db)
    p3 = _param(db, "P3")
    markers = json.loads(p3.markers)
    for verb in ("müssen", "dürfen", "können", "mögen"):
        assert verb in markers
    assert "man" not in markers

    doc = create_document(db, "de.txt", country="DE", external_code="DE-P3")
    save_nlp_data_to_db(db, doc.id, _fake_nlp([
        [("Man", "man", "PRON"), ("kann", "können", "VERB"),
         ("das", "der", "PRON"), ("wohl", "wohl", "ADV")],
        [("Das", "der", "PRON"), ("dürfte", "dürfen", "VERB"), ("stimmen", "stimmen", "VERB")],
    ]))
    res = qe.run_parameter(db, p3)
    # kann + wohl + dürfte; отдельное man попаданий не даёт
    assert res["hits"] == 3
    marker_stats = {row["marker"] for row in qe.statistics_by_marker(db, "P3")}
    assert "man" not in marker_stats
    assert {"können", "dürfen", "wohl"} <= marker_stats


# --- 4. P9: суффикс -innen, только существительные, без слова in ---------------

def test_p9_matches_feminines_only_nouns_with_in_innen(db):
    seed_defaults(db)
    p9 = _param(db, "P9")
    specs = qe.word_regex_specs(p9)
    assert specs and specs[0]["pattern"] == r"(?:in|innen)$"
    assert "NOUN" in specs[0]["pos"] and "PROPN" in specs[0]["pos"]
    assert specs[0]["min_letters"] == 4
    assert "in" in specs[0]["exclude"]

    spec = specs[0]
    assert qe.matches_word_regex("Polizistin", "NOUN", spec)
    assert qe.matches_word_regex("Beamtinnen", "NOUN", spec)
    assert not qe.matches_word_regex("in", "ADP", spec)
    assert not qe.matches_word_regex("in", "NOUN", spec)   # жёсткое исключение слова in
    assert not qe.matches_word_regex("darin", "ADV", spec)
    assert not qe.matches_word_regex("worin", "ADV", spec)
    assert not qe.matches_word_regex("beginnen", "VERB", spec)
    assert not qe.matches_word_regex("gewinnen", "VERB", spec)

    doc = create_document(db, "de.txt", country="DE", external_code="DE-P9")
    save_nlp_data_to_db(db, doc.id, _fake_nlp([
        [("Die", "der", "DET"), ("Polizistin", "Polizistin", "NOUN"), ("kommt", "kommen", "VERB")],
        [("Die", "der", "DET"), ("Beamtinnen", "Beamtin", "NOUN"), ("arbeiten", "arbeiten", "VERB")],
        [("Sie", "sie", "PRON"), ("wohnt", "wohnen", "VERB"),
         ("in", "in", "ADP"), ("Berlin", "Berlin", "PROPN")],
        [("Die", "der", "DET"), ("Medizin", "Medizin", "NOUN"), ("hilft", "helfen", "VERB")],
        [("Sie", "sie", "PRON"), ("wollen", "wollen", "VERB"), ("gewinnen", "gewinnen", "VERB")],
        [("Darin", "darin", "ADV"), ("liegt", "liegen", "VERB"), ("der", "der", "DET")],
    ]))
    res = qe.run_parameter(db, p9)
    forms = {item["word_form"] for item in qe.hits_with_context(db, "P9")}
    assert {"Polizistin", "Beamtinnen"} <= forms
    assert "in" not in forms
    assert "darin" not in forms
    assert "gewinnen" not in forms
    # Berlin/Medizin — существительные с омонимичным окончанием: их отсеивает LLM.
    assert {"Berlin", "Medizin"} <= forms
    assert res["hits"] == len(forms)


def test_seed_repairs_legacy_parameter_markers(db):
    db.add(QueryParameter(code="P9", name="Гендерные формы (-in)",
                          query_type="WORD_REGEX", markers=json.dumps([r"in\b"])))
    db.add(QueryParameter(code="P3", name="Модальность", query_type="LEMMA_SET",
                          markers=json.dumps(["wahrscheinlich", "vielleicht", "wohl", "man"])))
    db.commit()
    counts = seed_defaults(db)
    assert counts["parameters_repaired"] == 2
    specs = qe.word_regex_specs(_param(db, "P9"))
    assert specs[0]["pattern"] == r"(?:in|innen)$"
    p3_markers = json.loads(_param(db, "P3").markers)
    assert "man" not in p3_markers
    assert "können" in p3_markers
    assert seed_defaults(db)["parameters_repaired"] == 0


# --- 5. LLM-фильтрация P1 (долженствование), mock LLM -----------------------

def test_p1_llm_filter_keeps_deontic_only(db):
    seed_defaults(db)
    doc = create_document(db, "de.txt", country="DE", external_code="DE-L1")
    save_nlp_data_to_db(db, doc.id, _fake_nlp([
        [("Sie", "sie", "PRON"), ("muss", "müssen", "VERB"),
         ("den", "der", "DET"), ("Bericht", "Bericht", "NOUN"), ("prüfen", "prüfen", "VERB")],
        [("Das", "der", "PRON"), ("kann", "können", "VERB"),
         ("wohl", "wohl", "ADV"), ("stimmen", "stimmen", "VERB")],
        [("Er", "er", "PRON"), ("darf", "dürfen", "VERB"),
         ("das", "der", "PRON"), ("nicht", "nicht", "ADV")],
    ]))
    p1 = _param(db, "P1")
    qe.run_parameter(db, p1)
    assert len(qe.hits_with_context(db, "P1")) == 3

    def fake_llm(prompt: str) -> str:
        # Долженствование: muss / darf; эпистемическое kann — отсеиваем.
        return _llm_answer_from_prompt(
            prompt, lambda line: ("muss" in line) or ("darf" in line))

    stats = lf.run_llm_filter(db, "P1", llm_call=fake_llm, batch_size=2)
    assert stats["total"] == 3
    assert stats["kept"] == 2
    assert stats["rejected"] == 1
    assert stats["remaining"] == 2
    assert stats["active"] is True
    assert stats["batches"] == 2  # батчами по 2 предложения
    assert stats["failed_batches"] == 0

    contexts = qe.hits_with_context(db, "P1")
    assert len(contexts) == 2
    assert {c["word_form"] for c in contexts} == {"muss", "darf"}

    state = lf.filter_state(db, "P1")
    assert (state["remaining"], state["total"]) == (2, 3)

    reset = lf.reset_llm_filter(db, "P1")
    assert reset["restored"] == 3
    assert len(qe.hits_with_context(db, "P1")) == 3
    assert lf.filter_state(db, "P1")["active"] is False


# --- 6. LLM-фильтрация P3 (возможность/вероятность), mock LLM ---------------

def test_p3_llm_filter_keeps_epistemic_only(db):
    seed_defaults(db)
    doc = create_document(db, "de.txt", country="DE", external_code="DE-L3")
    save_nlp_data_to_db(db, doc.id, _fake_nlp([
        [("Das", "der", "PRON"), ("kann", "können", "VERB"),
         ("wohl", "wohl", "ADV"), ("sein", "sein", "AUX")],
        [("Sie", "sie", "PRON"), ("muss", "müssen", "VERB"),
         ("den", "der", "DET"), ("Antrag", "Antrag", "NOUN"), ("stellen", "stellen", "VERB")],
    ]))
    p3 = _param(db, "P3")
    qe.run_parameter(db, p3)

    def fake_llm(prompt: str) -> str:
        # Эпистемическое kann/wohl — оставляем, деонтическое muss — отсеиваем.
        return _llm_answer_from_prompt(prompt, lambda line: "kann" in line)

    stats = lf.run_llm_filter(db, "P3", llm_call=fake_llm)
    assert stats["total"] == 3        # kann + wohl + muss
    assert stats["checked"] == 2      # в LLM ушли только модальные: kann, muss
    assert stats["kept"] == 1         # остался только эпистемический kann
    assert stats["rejected"] == 1     # деонтический muss отсеян
    assert stats["remaining"] == 2
    forms = [c["word_form"] for c in qe.hits_with_context(db, "P3")]
    assert "muss" not in forms
    assert "kann" in forms
    assert "wohl" in forms            # не-модальный маркер не отсеивается
    assert lf.LLM_FILTER_MODES["P3"] == "possibility"


# --- 7. LLM-фильтрация P9: Lehrerin проходит, Berlin/Medizin отсекаются ------

def test_p9_llm_filter_separates_feminines_from_homonyms(db):
    seed_defaults(db)
    doc = create_document(db, "de.txt", country="DE", external_code="DE-L9")
    save_nlp_data_to_db(db, doc.id, _fake_nlp([
        [("Die", "der", "DET"), ("Lehrerin", "Lehrerin", "NOUN"),
         ("unterrichtet", "unterrichten", "VERB")],
        [("Die", "der", "DET"), ("Polizistin", "Polizistin", "NOUN"),
         ("kommt", "kommen", "VERB")],
        [("Die", "der", "DET"), ("Beamtinnen", "Beamtin", "NOUN"),
         ("arbeiten", "arbeiten", "VERB")],
        [("Berlin", "Berlin", "PROPN"), ("und", "und", "CCONJ"),
         ("Medizin", "Medizin", "NOUN")],
    ]))
    p9 = _param(db, "P9")
    qe.run_parameter(db, p9)
    before = {c["word_form"] for c in qe.hits_with_context(db, "P9")}
    assert {"Lehrerin", "Polizistin", "Beamtinnen", "Berlin", "Medizin"} <= before

    seen: dict[str, str] = {}

    def fake_llm(prompt: str) -> str:
        seen["prompt"] = prompt

        def is_feminine(line: str) -> bool:
            for part in line.split("|"):
                text = part.strip()
                if text.startswith("слово:"):
                    return text.split(":", 1)[1].strip() in {
                        "Lehrerin", "Polizistin", "Beamtinnen"}
            return False

        return _llm_answer_from_prompt(prompt, is_feminine)

    stats = lf.run_llm_filter(db, "P9", llm_call=fake_llm)
    assert stats["total"] == 5
    assert stats["words"] == 5          # уникальные слова
    assert stats["kept"] == 3
    assert stats["rejected"] == 2
    assert stats["remaining"] == 3
    after = {c["word_form"] for c in qe.hits_with_context(db, "P9")}
    assert after == {"Lehrerin", "Polizistin", "Beamtinnen"}
    # В промпт уходит слово ровно с одним примером контекста.
    assert seen["prompt"].count("слово: Lehrerin") == 1
    assert "Berlin" in seen["prompt"] and "Medizin" in seen["prompt"]
    assert lf.filter_state(db, "P9")["rejected"] == 2


def test_llm_filter_unsupported_parameter(db):
    seed_defaults(db)
    with pytest.raises(ValueError):
        lf.run_llm_filter(db, "P5-P6", llm_call=lambda _prompt: "")


# --- 7b. Страховка P1/P3: не-модальные маркеры не уходят в LLM и не отсеиваются

def test_p1_non_modal_markers_not_sent_to_llm_and_not_rejected(db):
    seed_defaults(db)
    doc = create_document(db, "de.txt", country="DE", external_code="DE-N1")
    save_nlp_data_to_db(db, doc.id, _fake_nlp([
        [("Die", "die", "DET"), ("Prüfung", "Prüfung", "NOUN"),
         ("ist", "sein", "AUX"), ("erforderlich", "erforderlich", "ADJ")],
        [("Sie", "sie", "PRON"), ("muss", "müssen", "VERB"),
         ("kommen", "kommen", "VERB")],
    ]))
    p1 = _param(db, "P1")
    qe.run_parameter(db, p1)
    before = {c["word_form"] for c in qe.hits_with_context(db, "P1")}
    assert before == {"erforderlich", "muss"}

    prompts: list[str] = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        # Модель отсеивает всё, что ей прислали.
        return _llm_answer_from_prompt(prompt, lambda _line: False)

    stats = lf.run_llm_filter(db, "P1", llm_call=fake_llm)
    assert stats["checked"] == 1            # в LLM ушёл только модальный muss
    assert stats["rejected"] == 1
    assert len(prompts) == 1
    prompt_items = [line for line in prompts[0].splitlines() if line.startswith("N=")]
    assert len(prompt_items) == 1
    assert "erforderlich" not in "\n".join(prompt_items)
    after = {c["word_form"] for c in qe.hits_with_context(db, "P1")}
    assert after == {"erforderlich"}        # не-модальный маркер остался
    assert lf.filter_state(db, "P1")["total"] == 2
    assert lf.filter_state(db, "P1")["remaining"] == 1


def test_p3_non_modal_markers_not_sent_to_llm_and_not_rejected(db):
    seed_defaults(db)
    doc = create_document(db, "de.txt", country="DE", external_code="DE-N3")
    save_nlp_data_to_db(db, doc.id, _fake_nlp([
        [("Das", "der", "PRON"), ("ist", "sein", "AUX"),
         ("wahrscheinlich", "wahrscheinlich", "ADV")],
        [("Er", "er", "PRON"), ("kann", "können", "VERB"), ("lesen", "lesen", "VERB")],
    ]))
    p3 = _param(db, "P3")
    qe.run_parameter(db, p3)

    prompts: list[str] = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        return _llm_answer_from_prompt(prompt, lambda _line: False)

    stats = lf.run_llm_filter(db, "P3", llm_call=fake_llm)
    assert stats["checked"] == 1            # в LLM ушёл только модальный kann
    assert stats["rejected"] == 1
    prompt_items = [line for line in prompts[0].splitlines() if line.startswith("N=")]
    assert len(prompt_items) == 1
    assert "wahrscheinlich" not in "\n".join(prompt_items)
    after = {c["word_form"] for c in qe.hits_with_context(db, "P3")}
    assert after == {"wahrscheinlich"}      # не-модальный маркер остался

    # Сброс возвращает отсеянный модальный хит.
    assert lf.reset_llm_filter(db, "P3")["restored"] == 1
    assert {c["word_form"] for c in qe.hits_with_context(db, "P3")} == {
        "wahrscheinlich", "kann"}


# --- 8. Ключ группировки «По словам» ----------------------------------------

def test_hit_group_key():
    assert qe.hit_group_key("AT:Jänner", "Jänner") == "Jänner"
    assert qe.hit_group_key("Gymnasium:DE=школа", "Gymnasium") == "Gymnasium"
    assert qe.hit_group_key("müssen", "muss") == "müssen"
    assert qe.hit_group_key(r"(?:in|innen)$", "Polizistin") == "Polizistin"
    assert qe.hit_group_key("", "Lehrerin") == "Lehrerin"


# --- 9. API: /statistics/{code}?document_id и состояние LLM-фильтра ----------

def test_v1_statistics_document_filter_and_llm_state(monkeypatch):
    from fastapi.testclient import TestClient
    from sqlalchemy.pool import StaticPool

    from src.api import main as api_main
    from src.api import v1 as api_v1

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    monkeypatch.setattr(api_v1, "SessionLocal", Session)
    db = Session()
    doc_de = create_document(db, "de.txt", country="DE", external_code="DE-A1")
    save_nlp_data_to_db(db, doc_de.id, _fake_nlp([
        [("Sie", "sie", "PRON"), ("muss", "müssen", "VERB")],
    ]))
    doc_at = create_document(db, "at.txt", country="AT", external_code="AT-A1")
    save_nlp_data_to_db(db, doc_at.id, _fake_nlp([
        [("Er", "er", "PRON"), ("soll", "sollen", "VERB")],
    ]))

    client = TestClient(api_main.app)
    assert client.post("/api/v1/parameters/seed").status_code == 200
    run = client.post("/api/v1/run/P1", json={"document_ids": [doc_de.id]})
    assert run.status_code == 200 and run.json()["hits"] == 1

    stats = client.get("/api/v1/statistics/P1", params={"document_id": doc_de.id}).json()
    assert len(stats["hits"]) == 1
    assert stats["hits"][0]["word_form"] == "muss"
    assert stats["hits"][0]["word"] == "müssen"   # ключ группировки «По словам»
    assert stats["llm_filter"]["supported"] is True
    assert stats["llm_filter"]["total"] == 1

    other = client.get("/api/v1/statistics/P1", params={"document_id": doc_at.id}).json()
    assert other["hits"] == []
    assert client.post("/api/v1/llm-filter/P5-P6").status_code == 400
    db.close()


# --- 10. FREQ: кастомные min_freq / max_freq / min_letters через API ---------

def test_v1_run_freq_custom_range(monkeypatch):
    from fastapi.testclient import TestClient
    from sqlalchemy.pool import StaticPool

    from src.api import main as api_main
    from src.api import v1 as api_v1

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    monkeypatch.setattr(api_v1, "SessionLocal", Session)
    db = Session()
    doc = create_document(db, "de.txt", country="DE", external_code="DE-FQ")
    save_nlp_data_to_db(db, doc.id, _fake_nlp([
        # Haus — 3 раза, Bahnhof — 2 раза, Hof — 2 раза (3 буквы), Wien — 1 раз.
        [("Haus", "Haus", "NOUN"), ("Haus", "Haus", "NOUN"), ("Haus", "Haus", "NOUN")],
        [("Bahnhof", "Bahnhof", "NOUN"), ("Bahnhof", "Bahnhof", "NOUN")],
        [("Hof", "Hof", "NOUN"), ("Hof", "Hof", "NOUN")],
        [("Wien", "Wien", "PROPN")],
    ]))

    client = TestClient(api_main.app)
    assert client.post("/api/v1/parameters/seed").status_code == 200

    # Диапазон 2..3, минимум 5 букв: остаётся только Bahnhof (7 букв).
    resp = client.post("/api/v1/run/FREQ-1-5", json={
        "document_ids": [doc.id],
        "min_freq": 2,
        "max_freq": 3,
        "min_letters": 5,
    })
    assert resp.status_code == 200
    assert resp.json()["hits"] == 1
    stats = client.get(
        "/api/v1/statistics/FREQ-1-5", params={"document_id": doc.id},
    ).json()
    markers = [row["marker"] for row in stats["by_marker"]]
    assert markers == ["Bahnhof x 2"]
    # LEFT OUTER JOIN: попадания FREQ видны в hits, частота разобрана в frequency.
    assert len(stats["hits"]) == 1
    freq_hit = stats["hits"][0]
    assert freq_hit["word"] == "Bahnhof"
    assert freq_hit["frequency"] == 2
    assert freq_hit["sentence"] == ""

    # Тот же диапазон, минимум 4 буквы: Bahnhof + Haus; Hof (3 буквы) отсеян.
    resp = client.post("/api/v1/run/FREQ-1-5", json={
        "document_ids": [doc.id],
        "min_freq": 2,
        "max_freq": 3,
        "min_letters": 4,
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["hits"] == 2
    markers = {
        row["marker"]
        for row in client.get(
            "/api/v1/statistics/FREQ-1-5", params={"document_id": doc.id},
        ).json()["by_marker"]
    }
    assert markers == {"Bahnhof x 2", "Haus x 3"}

    # Дефолты параметра (1..5, > 3 букв) без переопределений: Bahnhof, Haus, Wien.
    resp = client.post("/api/v1/run/FREQ-1-5", json={"document_ids": [doc.id]})
    assert resp.json()["hits"] == 3

    # Некорректный диапазон -> 400.
    assert client.post("/api/v1/run/FREQ-1-5", json={
        "document_ids": [doc.id], "min_freq": 5, "max_freq": 2,
    }).status_code == 400
    db.close()
