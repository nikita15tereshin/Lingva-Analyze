"""Тесты словарь-независимого контура: шум, асимметрия, Discovery/Grounding."""

import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.analysis import compare_llm
from src.db.crud import create_document, save_nlp_data_to_db
from src.db.models import Base, LexicalPair, RegionalWord
from src.dictionaries.glossary import load_approved_dictionary
from src.query.compare import (
    _detect_orthographic_pairs,
    _is_noise_lemma,
    _pick_semantic_pos,
    compare_documents,
    select_distinctive_lemmas,
)
from src.query.defaults import seed_defaults


@pytest.fixture()
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


# --- 1. Фильтр шума -------------------------------------------------------

@pytest.mark.parametrize("noise", ["%", "3", "x", "X", ".", "---", "5,0", "§", ""])
def test_is_noise_lemma_filters_tokens_without_letters(noise):
    assert _is_noise_lemma(noise) is True


@pytest.mark.parametrize("real", ["AIG", "BKA", "BFS", "PKS", "BetmG", "Straße", "Opfer"])
def test_is_noise_lemma_keeps_real_abbreviations_and_words(real):
    assert _is_noise_lemma(real) is False


def test_pick_semantic_pos_rejects_noise_even_with_propn():
    assert _pick_semantic_pos(["PROPN"], "3") is None
    assert _pick_semantic_pos(["NOUN"], "%") is None
    # Реальная аббревиатура/слово не отсекается
    assert _pick_semantic_pos(["PROPN"], "AIG") == "PROPN"


def test_compare_documents_drops_noise_from_shared_vocabulary(db):
    doc_a = create_document(db, filename="a.pdf", country="DE")
    doc_b = create_document(db, filename="b.pdf", country="CH")
    save_nlp_data_to_db(db, doc_a.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Strafat", "lemma": "Straftat", "pos": "NOUN"},
        {"word": "3", "lemma": "3", "pos": "PROPN"},
        {"word": "BetmG", "lemma": "BetmG", "pos": "NOUN"},
    ]}]})
    save_nlp_data_to_db(db, doc_b.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Strafat", "lemma": "Straftat", "pos": "NOUN"},
        {"word": "3", "lemma": "3", "pos": "PROPN"},
        {"word": "BetmG", "lemma": "BetmG", "pos": "NOUN"},
    ]}]})
    res = compare_documents(db, doc_a.id, doc_b.id)
    shared = {item["lemma"] for item in res["shared_vocabulary"]}
    assert "Straftat" in shared
    assert "BetmG" in shared
    assert "3" not in shared  # шум не проходит даже как PROPN


# --- 2. Частотная асимметрия ----------------------------------------------

def test_select_distinctive_lemmas_unique_and_asymmetric():
    index_a = {
        "Opfer": [(0, i) for i in range(10)],   # rel=10/12, other rel=1/6 -> 5x
        "Allein": [(1, 0)],                     # строго уникальная
        "Tat": [(1, 1)],                        # freq_other=5 -> не дистинктивна
    }
    index_b = {
        "Opfer": [(0, 0)],
        "Tat": [(0, i) for i in range(5)],
    }
    selected = select_distinctive_lemmas(index_a, index_b, pos_by_lemma=None)
    lemmas = {row["lemma"] for row in selected}
    assert lemmas == {"Opfer", "Allein"}
    assert "Tat" not in lemmas

    # Лимит оставляет самый частотный/относительный термин
    top1 = select_distinctive_lemmas(index_a, index_b, pos_by_lemma=None, limit=1)
    assert [row["lemma"] for row in top1] == ["Opfer"]


def test_select_distinctive_lemmas_applies_pos_pool_filter():
    index_a = {"Opfer": [(0, 0), (0, 1)], "Lauf": [(0, 2)]}
    index_b = {}
    selected = select_distinctive_lemmas(
        index_a, index_b,
        pos_by_lemma={"Opfer": ["ADV"], "Lauf": ["NOUN"]},
    )
    assert {row["lemma"] for row in selected} == {"Lauf"}


# --- 3. Орфографические пары ß <-> ss (детерминированно, не в LLM) ---------

def test_detect_orthographic_pairs_beta_ss():
    pairs = _detect_orthographic_pairs(
        {"Straße", "groß", "Straftat"},
        {"Strasse", "gross", "Straftat"},
    )
    mapped = {(p["word_a"], p["word_b"]) for p in pairs}
    assert mapped == {("Straße", "Strasse"), ("groß", "gross")}
    assert all(p["kind"] == "orthographic" for p in pairs)


def test_orthographic_pairs_not_sent_to_llm_queue(db):
    doc_a = create_document(db, filename="a.pdf", country="DE")
    doc_b = create_document(db, filename="b.pdf", country="CH")
    save_nlp_data_to_db(db, doc_a.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Straße", "lemma": "Straße", "pos": "NOUN"},
        {"word": "Bedrohung", "lemma": "Bedrohung", "pos": "NOUN"},
    ]}]})
    save_nlp_data_to_db(db, doc_b.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Strasse", "lemma": "Strasse", "pos": "NOUN"},
        {"word": "Drohung", "lemma": "Drohung", "pos": "NOUN"},
    ]}]})
    res = compare_documents(db, doc_a.id, doc_b.id)
    sem = res["semantic_candidates"]
    ortho = {(p["word_a"], p["word_b"]) for p in sem["orthographic"]}
    assert ("Straße", "Strasse") in ortho

    # Слова орфографической пары не попадают в дистинктивные списки для LLM
    terms_a = {it["lemma"] for it in sem["distinctive_a"]}
    terms_b = {it["lemma"] for it in sem["distinctive_b"]}
    assert "Straße" not in terms_a
    assert "Strasse" not in terms_b
    # Семантические термины остаются
    assert "Bedrohung" in terms_a
    assert "Drohung" in terms_b

    # legacy build_candidate_payload не кладёт orthographic в очередь LLM
    legacy_res = {
        "semantic_candidates": {
            "embedder_available": True,
            "orthographic": sem["orthographic"],
            "llm_pool": [],
        }
    }
    assert compare_llm.build_candidate_payload(legacy_res) == []


# --- 4. Discovery: разделение pairs vs regionalisms -----------------------

def test_discover_compare_candidates_splits_pairs_and_regionalisms(monkeypatch):
    payload = {
        "country_a": "DE",
        "country_b": "CH",
        "terms_a": ["Bedrohung", "Opfer"],
        "terms_b": ["Drohung", "BetmG"],
    }
    fake = {
        "pairs": [{
            "lemma_a": "Bedrohung",
            "lemma_b": "Drohung",
            "relation_type": "lexical",
            "concept": "угроза",
            "meaning": "угроза",
            "confidence": 0.9,
            "comment": "эквивалент",
        }],
        "regionalisms": [{
            "side": "B",
            "lemma": "BetmG",
            "country": "CH",
            "meaning": "Betäubungsmittelgesetz",
            "confidence": 0.8,
            "comment": "швейцарская аббревиатура закона",
        }],
    }
    monkeypatch.setattr(
        compare_llm, "complete_once",
        lambda prompt, temperature=0.1: json.dumps(fake, ensure_ascii=False),
    )
    result = compare_llm.discover_compare_candidates(payload)
    assert len(result["pairs"]) == 1
    assert len(result["regionalisms"]) == 1
    assert result["pairs"][0]["relation_type"] == "lexical_equivalent"
    assert result["pairs"][0]["kind"] == "lexical_pair"
    regional = result["regionalisms"][0]
    assert regional["kind"] == "regional_word"
    assert regional["side"] == "B"
    assert regional["lemma_b"] == "BetmG"
    assert regional["lemma_a"] == ""


def test_build_discovery_payload_uses_distinctive_terms():
    res = {
        "doc_a": {"country": "DE"},
        "doc_b": {"country": "CH"},
        "semantic_candidates": {
            "distinctive_a": [{"lemma": "Bedrohung"}, {"lemma": "Opfer"}],
            "distinctive_b": [{"lemma": "Drohung"}, {"lemma": "BetmG"}],
        },
    }
    payload = compare_llm.build_discovery_payload(res, max_terms_per_side=1)
    assert payload["country_a"] == "DE"
    assert payload["country_b"] == "CH"
    assert payload["terms_a"] == ["Bedrohung"]
    assert payload["terms_b"] == ["Drohung"]


# --- 5. Grounding: отсев выдуманных LLM-лемм ------------------------------

def test_ground_discovered_items_drops_hallucinations_and_maps_case():
    discovered = {
        "pairs": [
            {"lemma_a": "HalluziniertA", "lemma_b": "Bedrohung",
             "relation_type": "lexical_equivalent", "confidence": 0.9},
            {"lemma_a": "drohung", "lemma_b": "bedrohung",
             "relation_type": "functional_equivalent", "confidence": 0.8},
        ],
        "regionalisms": [
            {"side": "B", "lemma": "betmg", "country": "CH",
             "meaning": "Betäubungsmittelgesetz", "confidence": 0.8},
            {"side": "A", "lemma": "Erfunden", "country": "DE", "meaning": "x"},
            {"side": "C", "lemma": "Drohung", "country": "CH", "meaning": "x"},
        ],
    }
    index_a = {"Drohung": [(0, 0)]}
    index_b = {"Bedrohung": [(0, 0)], "BetmG": [(0, 1)]}
    contexts_a = {"drohung": ["Satz A1", "Satz A2", "Satz A3"]}
    contexts_b = {"bedrohung": ["Satz B1"], "betmg": ["Satz B2"]}

    grounded = compare_llm.ground_discovered_items(
        discovered, index_a, index_b, contexts_a, contexts_b,
    )
    # Галлюцинация HalluziniertA отброшена, реальная пара сохранена
    assert [p["lemma_a"] for p in grounded["pairs"]] == ["Drohung"]
    assert grounded["pairs"][0]["lemma_b"] == "Bedrohung"
    assert grounded["pairs"][0]["relation_type"] == "functional_equivalent"
    # Контексты: не больше 2 и только реальные
    assert grounded["pairs"][0]["context_a"] == "Satz A1 | Satz A2"
    assert grounded["pairs"][0]["context_b"] == "Satz B1"

    # Регионализм с выдуманной леммой и неверной стороной отброшен
    assert len(grounded["regionalisms"]) == 1
    assert grounded["regionalisms"][0]["lemma"] == "BetmG"
    assert grounded["regionalisms"][0]["lemma_b"] == "BetmG"
    assert grounded["regionalisms"][0]["context"] == "Satz B2"


def test_grounding_drops_case_only_identical_pair():
    discovered = {
        "pairs": [{
            "lemma_a": "Polizeiliche", "lemma_b": "POLIZEILICHE",
            "relation_type": "lexical_equivalent", "confidence": 0.9,
        }],
        "regionalisms": [],
    }
    grounded = compare_llm.ground_discovered_items(
        discovered,
        {"Polizeiliche": [(0, 0)]},
        {"POLIZEILICHE": [(0, 0)]},
    )
    assert grounded["pairs"] == []


# --- 6. Верификация: батчи и отсев на verified=false ----------------------

def test_verify_grounded_items_batches_and_filters_false():
    grounded = {
        "pairs": [
            {"lemma_a": f"A{i}", "lemma_b": f"B{i}", "relation_type": "lexical_equivalent",
             "confidence": 0.5, "context_a": "ctx", "context_b": "ctx"}
            for i in range(15)
        ],
        "regionalisms": [
            {"lemma": "BetmG", "side": "B", "country": "CH", "confidence": 0.5},
        ],
    }
    calls = []

    def fake_llm(prompt):
        calls.append(prompt)
        # Второй батч (id 15) — отклоняем регионализм, все пары подтверждаем
        return json.dumps({"items": [
            {"id": i, "verified": i != 15, "confidence": 0.9, "comment": "ok"}
            for i in range(16)
        ]}, ensure_ascii=False)

    result = compare_llm.verify_grounded_items(
        grounded, llm_call=fake_llm, batch_size=15,
    )
    assert len(calls) == 2  # 16 элементов -> 2 батча по 15
    assert len(result["pairs"]) == 15
    assert result["regionalisms"] == []
    assert result["pairs"][0]["confidence"] == 0.9
    assert result["pairs"][0]["verified"] is True


# --- 7. Ремонт ложной привязки fedpol -------------------------------------

def test_seed_defaults_repairs_fedpol_mapping_and_glossary(db):
    db.add(LexicalPair(
        concept="Ведомство безопасности",
        de_word="Verfassungsschutz",
        at_word="Staatsschutz",
        ch_word="fedpol",
    ))
    db.commit()

    counts = seed_defaults(db)
    assert counts["lexical_pairs_repaired"] >= 1

    pair = db.query(LexicalPair).filter_by(concept="Ведомство безопасности").one()
    assert pair.ch_word == "Nachrichtendienst des Bundes"

    lookup = load_approved_dictionary(db)
    assert "fedpol" not in lookup
    assert lookup["nachrichtendienst des bundes"]["region"] == "CH"
    assert lookup["nachrichtendienst des bundes"]["meaning"] == "Verfassungsschutz"


# --- 8. Орфография: строгие стороны и исключение общих дублетов -----------

def test_orthographic_pairs_strict_sides_and_exclude_shared_doublets():
    lemmas_a = {"groß", "dass", "daß", "Straße"}
    lemmas_b = {"gross", "dass", "daß", "Strasse", "extra_b"}
    pairs = _detect_orthographic_pairs(lemmas_a, lemmas_b)
    mapped = {(p["word_a"], p["word_b"]) for p in pairs}
    assert ("groß", "gross") in mapped
    assert ("Straße", "Strasse") in mapped
    # dass/daß есть в обоих документах -> пары нет
    assert not any({a.lower(), b.lower()} == {"dass", "daß"} for a, b in mapped)
    # Строгая принадлежность сторон документам
    assert all(a in lemmas_a for a, _ in mapped)
    assert all(b in lemmas_b for _, b in mapped)
    assert all(a != b for a, b in mapped)


# --- 9. Окно дистинктивных терминов и промпты recall/precision -------------

def test_distinctive_window_is_260_300():
    from src.query.compare import _DISTINCTIVE_LIMIT_PER_SIDE
    assert 260 <= _DISTINCTIVE_LIMIT_PER_SIDE <= 300


def test_discovery_prompt_recall_and_verification_precision():
    discovery = compare_llm._discovery_prompt({
        "country_a": "DE",
        "country_b": "CH",
        "terms_a": ["Bedrohung"],
        "terms_b": ["Drohung"],
    })
    assert "ПОЛНОТА" in discovery
    assert "recall" in discovery.lower()
    assert "ВСЕ" in discovery
    assert "аббревиатуры" in discovery

    verification = compare_llm._verification_prompt([
        {"id": 0, "type": "pair", "relation_type": "functional_equivalent"},
    ])
    assert "ТОЧНОСТЬ" in verification
    assert "precision" in verification.lower()
    assert "BKA" in verification and "BFS" in verification


# --- 10. R&D-2: строгий фильтр регионализмов и детерминизм LLM --------------

def test_ground_regionalism_requires_zero_freq_other():
    """Регионализм стороны A допускается только при freq_b == 0 (и наоборот)."""
    discovered = {
        "pairs": [],
        "regionalisms": [
            {"side": "A", "lemma": "PKS", "country": "DE"},     # есть и в B -> отсев
            {"side": "A", "lemma": "BKA", "country": "DE"},     # только в A -> ок
            {"side": "B", "lemma": "BetmG", "country": "CH"},   # только в B -> ок
            {"side": "B", "lemma": "PKS", "country": "CH"},     # есть и в A -> отсев
        ],
    }
    index_a = {"PKS": [(0, 0), (0, 1)], "BKA": [(0, 2)]}
    index_b = {"PKS": [(0, 0)], "BetmG": [(0, 1)]}

    grounded = compare_llm.ground_discovered_items(discovered, index_a, index_b)
    lemmas = {r["lemma"] for r in grounded["regionalisms"]}

    assert "BKA" in lemmas        # сторона A, freq_b == 0
    assert "BetmG" in lemmas      # сторона B, freq_a == 0
    assert "PKS" not in lemmas    # встречается в обоих документах -> не регионализм


def test_discovery_and_verification_use_deterministic_temperature(monkeypatch):
    """Discovery и Verification зовут LLM с temperature=0.0 (детерминизм)."""
    temps: list[float] = []

    def fake_complete_once(prompt, temperature=0.1):
        temps.append(temperature)
        if "terms_a:" in prompt:
            return json.dumps({"pairs": [], "regionalisms": []}, ensure_ascii=False)
        return json.dumps(
            {"items": [{"id": 0, "verified": True, "confidence": 0.9, "comment": "ok"}]},
            ensure_ascii=False,
        )

    monkeypatch.setattr(compare_llm, "complete_once", fake_complete_once)

    compare_llm.discover_compare_candidates({
        "country_a": "DE", "country_b": "CH",
        "terms_a": ["Bedrohung"], "terms_b": ["Drohung"],
    })
    compare_llm.verify_grounded_items({
        "pairs": [{"lemma_a": "Bedrohung", "lemma_b": "Drohung"}],
        "regionalisms": [],
    })

    assert temps == [0.0, 0.0]


def test_prompts_encode_regional_and_hierarchy_rules():
    """Промпты: regional = lexical_equivalent, запрет гиперонимов, аналоги законов."""
    discovery = compare_llm._discovery_prompt({
        "country_a": "DE", "country_b": "CH",
        "terms_a": ["AufenthG"], "terms_b": ["AIG"],
    })
    assert "AufenthG" in discovery and "AIG" in discovery
    assert "functional_equivalent" in discovery

    verification = compare_llm._verification_prompt([
        {"id": 0, "type": "pair", "relation_type": "lexical_equivalent"},
    ])
    lowered = verification.lower()
    assert "januar" in lowered and "jänner" in lowered
    assert "гипероним" in lowered
    assert "auto" in lowered and "fahrzeug" in lowered
    assert "eiskasten" in lowered
    assert "skid" in lowered


