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


def test_build_discovery_payload_includes_overflow_and_function_words():
    """P1: редкие (overflow) и служебные термины попадают в payload Discovery."""
    res = {
        "doc_a": {"country": "DE"},
        "doc_b": {"country": "CH"},
        "semantic_candidates": {
            "distinctive_a": [{"lemma": "Bedrohung"}],
            "distinctive_b": [{"lemma": "Drohung"}],
            "distinctive_overflow_a": [{"lemma": "Dunkelziffer"}],
            "distinctive_overflow_b": [{"lemma": "Wohnungseinbruchdiebstahl"}],
        },
        "function_words": [{"lemma": "insgesamt"}, {"lemma": "inkl."}],
    }
    payload = compare_llm.build_discovery_payload(res, max_terms_per_side=1)
    assert payload["terms_a"] == ["Bedrohung", "Dunkelziffer", "insgesamt", "inkl"]
    assert payload["terms_b"] == [
        "Drohung", "Wohnungseinbruchdiebstahl", "insgesamt", "inkl",
    ]


def test_build_discovery_payload_prefers_surface_form():
    """Обрубленная лемма заменяется частотной исходной формой в payload."""
    res = {
        "doc_a": {"country": "DE"},
        "doc_b": {"country": "CH"},
        "semantic_candidates": {
            "distinctive_a": [
                {"lemma": "Kraftwag", "word_forms": ["Kraftwagen", "Kraftwagens"]},
            ],
            "distinctive_b": [{"lemma": "Fahrzeugdiebstahl"}],
        },
    }
    payload = compare_llm.build_discovery_payload(res, max_terms_per_side=10)
    assert "Kraftwagen" in payload["terms_a"]
    assert "Kraftwag" not in payload["terms_a"]


def test_orthographic_detection_uses_surface_forms(db):
    """ß<->ss детектится по исходным словоформам, даже если леммы совпали."""
    doc_a = create_document(db, filename="de.pdf", country="DE")
    doc_b = create_document(db, filename="ch.pdf", country="CH")
    save_nlp_data_to_db(db, doc_a.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "maßgeblich", "lemma": "maßgeblich", "pos": "ADJ"},
    ]}]})
    save_nlp_data_to_db(db, doc_b.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "massgeblich", "lemma": "maßgeblich", "pos": "ADJ"},
    ]}]})
    res = compare_documents(db, doc_a.id, doc_b.id)
    ortho = {(p["word_a"], p["word_b"])
             for p in res["semantic_candidates"]["orthographic"]}
    assert ("maßgeblich", "massgeblich") in ortho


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

def test_adaptive_distinctive_cap_floor_ceiling_and_calibration():
    from src.query.compare import (
        _DISTINCTIVE_LIMIT_CEILING,
        _DISTINCTIVE_LIMIT_FLOOR,
        adaptive_distinctive_cap,
    )
    # короткие тексты -> пол
    assert adaptive_distinctive_cap(0, 0) == _DISTINCTIVE_LIMIT_FLOOR
    assert adaptive_distinctive_cap(200, 200) == _DISTINCTIVE_LIMIT_FLOOR
    # IMK<->1116 (~4-5k уникальных лемм) -> 270-300
    imk = adaptive_distinctive_cap(4500, 5000)
    assert 270 <= imk <= 300
    # 180-страничники -> 320-400
    big = adaptive_distinctive_cap(11000, 12000)
    assert 320 <= big <= 400
    # гигантский корпус -> потолок
    assert adaptive_distinctive_cap(10**9, 10**9) == _DISTINCTIVE_LIMIT_CEILING
    # монотонный рост
    assert (
        adaptive_distinctive_cap(2000, 2000)
        <= adaptive_distinctive_cap(20000, 20000)
    )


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
    assert "Schulministerium" in verification and "Wetterdienst" in verification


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
        "terms_a": ["TermA"], "terms_b": ["TermB"],
    })
    assert "functional_equivalent" in discovery
    assert "не дублируй" in discovery.lower()

    verification = compare_llm._verification_prompt([
        {"id": 0, "type": "pair", "relation_type": "lexical_equivalent"},
    ])
    lowered = verification.lower()
    assert "velo" in lowered and "fahrrad" in lowered
    assert "nachtessen" in lowered and "abendessen" in lowered
    assert "гипероним" in lowered
    assert "apfel" in lowered and "obst" in lowered
    assert "regenschirm" in lowered
    assert "abfall" in lowered and "umweltgesetz" in lowered
    assert "имена собственные" in lowered
    assert "политические партии" in lowered
    assert "sofa" in lowered and "couch" in lowered


# --- 11. R&D-2.5: дедупликация pairs vs regionalisms, большие списки -------

def test_run_llm_compare_dedupes_regionalisms_confirmed_as_pairs(db):
    """Лемма из подтверждённой пары не дублируется в regionalisms (по стороне A/B)."""
    doc_a = create_document(db, filename="de.pdf", country="DE")
    doc_b = create_document(db, filename="ch.pdf", country="CH")
    save_nlp_data_to_db(db, doc_a.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "AufenthG", "lemma": "AufenthG", "pos": "NOUN"},
        {"word": "BKA", "lemma": "BKA", "pos": "NOUN"},
    ]}]})
    save_nlp_data_to_db(db, doc_b.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "AIG", "lemma": "AIG", "pos": "NOUN"},
    ]}]})

    def _batch_ids(prompt):
        for line in prompt.splitlines():
            if line.startswith("items: "):
                return [int(e["id"]) for e in json.loads(line[len("items: "):])]
        return []

    def fake_llm(prompt):
        if "terms_a:" in prompt:
            return json.dumps({
                "pairs": [{
                    "lemma_a": "AufenthG", "lemma_b": "AIG",
                    "relation_type": "functional_equivalent",
                    "confidence": 0.9, "comment": "ok",
                }],
                "regionalisms": [
                    {"side": "B", "lemma": "AIG", "country": "CH", "confidence": 0.9},
                    {"side": "A", "lemma": "BKA", "country": "DE", "confidence": 0.9},
                ],
            }, ensure_ascii=False)
        return json.dumps({
            "items": [
                {"id": i, "verified": True, "confidence": 0.9, "comment": "ok"}
                for i in _batch_ids(prompt)
            ],
        }, ensure_ascii=False)

    res = compare_documents(db, doc_a.id, doc_b.id)
    outcome = compare_llm.run_llm_compare(res, db=db, llm_call=fake_llm)

    pair_labels = {(p["lemma_a"], p["lemma_b"]) for p in outcome["pairs"]}
    assert ("AufenthG", "AIG") in pair_labels

    regional_lemmas = {
        (r["side"], (r.get("lemma") or "").lower()) for r in outcome["regionalisms"]
    }
    # AIG вошёл в подтверждённую пару (сторона B) -> не дублируется
    assert ("B", "aig") not in regional_lemmas
    # BKA не в паре -> остаётся регионализмом
    assert ("A", "bka") in regional_lemmas


def test_prompts_drop_general_synonyms_and_flag_common_german_synonyms():
    """v5: убраны нерегиональные примеры; добавлен запрет общенемецких синонимов."""
    big = compare_llm._discovery_prompt({
        "country_a": "DE", "country_b": "CH",
        "terms_a": [f"TermA{i}" for i in range(150)],
        "terms_b": [f"TermB{i}" for i in range(150)],
    })
    assert ">100" not in big
    assert "Miete/Pacht" not in big
    assert "Bewerber/qualifiziert" not in big
    assert "Sofa <-> Couch" in big
    assert "Abfall != Umweltgesetz" in big

    verification = compare_llm._verification_prompt([{"id": 0, "type": "pair"}])
    assert "Sofa <-> Couch" in verification


def test_verification_prompt_allows_pos_and_forbids_substance_law_pair():
    prompt = compare_llm._verification_prompt([{"id": 0, "type": "pair"}])
    lowered = prompt.lower()
    assert "разная часть речи" in lowered
    assert "functional_equivalent" in lowered
    assert "lexical_equivalent" in lowered
    assert "объект/вещество" in lowered
    assert "abfall" in lowered and "umweltgesetz" in lowered


def test_prompts_have_no_eval_leak():
    """В промптах Discovery/Verification нет gold/hard-negative лемм из data/eval/*."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    forbidden: set[str] = set()
    for fn in ("synthetic.json", "realistic.json"):
        data = json.loads((root / "data" / "eval" / fn).read_text(encoding="utf-8"))
        gold = data["gold"]
        for section in ("positive_pairs", "hard_negatives"):
            for g in gold[section]:
                for key in ("de_lemma", "at_lemma", "de_form", "at_form"):
                    val = (g.get(key) or "").strip().lower()
                    if val:
                        forbidden.add(val)

    discovery = compare_llm._discovery_prompt({
        "country_a": "DE", "country_b": "CH",
        "terms_a": [f"ZztermA{i}" for i in range(150)],
        "terms_b": [f"ZztermB{i}" for i in range(150)],
    })
    verification = compare_llm._verification_prompt([
        {"id": 0, "type": "pair", "lemma_a": "", "lemma_b": ""},
        {"id": 1, "type": "regionalism", "lemma": ""},
    ])
    text = (discovery + "\n" + verification).lower()
    leaked = sorted(
        term for term in forbidden
        if re.search(rf"(?<![a-zäöüß]){re.escape(term)}(?![a-zäöüß])", text)
    )
    assert leaked == []


def test_orthographic_pairs_empty_for_de_at(db):
    """DE<->AT: ß<->ss пары пусты; с CH или None — ищутся."""
    def _mk(country, tokens):
        doc = create_document(
            db, filename=f"d_{country}_{tokens[0]['word']}.pdf", country=country,
        )
        save_nlp_data_to_db(db, doc.id, {"sentences": [{"sent_id": 0, "tokens": tokens}]})
        return doc

    de = _mk("DE", [
        {"word": "Straße", "lemma": "Straße", "pos": "NOUN"},
        {"word": "Einfluss", "lemma": "Einfluss", "pos": "NOUN"},
    ])
    at = _mk("AT", [
        {"word": "Strasse", "lemma": "Strasse", "pos": "NOUN"},
        {"word": "Einfluß", "lemma": "Einfluß", "pos": "NOUN"},
    ])
    assert compare_documents(db, de.id, at.id)["semantic_candidates"]["orthographic"] == []

    ch = _mk("CH", [{"word": "Strasse", "lemma": "Strasse", "pos": "NOUN"}])
    assert compare_documents(db, de.id, ch.id)["semantic_candidates"]["orthographic"]

    none_doc = _mk(None, [{"word": "Strasse", "lemma": "Strasse", "pos": "NOUN"}])
    assert compare_documents(db, de.id, none_doc.id)["semantic_candidates"]["orthographic"]


# --- 12. T8: разделение ß<->ss и умлаутов (не смешивать) -------------------

def test_normalize_ss_does_not_collapse_umlauts():
    """normalize_ss схлопывает только ß->ss; умлауты — отдельный normalizer."""
    from src.analysis.regional_synonyms import normalize_ss, normalize_umlaut

    assert normalize_ss("Straße") == "strasse"
    assert normalize_ss("Straße") == normalize_ss("Strasse")
    # умлауты normalize_ss не трогает
    assert normalize_ss("schön") == "schön"
    assert normalize_umlaut("schön") == "schoen"

    # Умлаут-различие (ö vs oe) — НЕ национальный орфовариант, пары нет
    assert _detect_orthographic_pairs({"schön"}, {"schoen"}) == []
    # А ß<->ss по-прежнему детектируется
    pairs_ss = _detect_orthographic_pairs({"Straße"}, {"Strasse"})
    assert {(p["word_a"], p["word_b"]) for p in pairs_ss} == {("Straße", "Strasse")}


# --- 13. T3: overflow-кандидаты (редкие уникальные термины не теряются) -----

def test_semantic_candidates_overflow_keeps_rare_unique(db):
    """Уникальные термины сверх окна уходят в distinctive_overflow, не теряются."""
    from src.analysis.compare import find_unique_lemmas
    from src.db.crud import get_document_index_from_db
    from src.query.compare import _build_semantic_candidates

    doc_a = create_document(db, filename="ch.pdf", country="CH")
    doc_b = create_document(db, filename="de.pdf", country="DE")
    save_nlp_data_to_db(db, doc_a.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Dunkelziffer", "lemma": "Dunkelziffer", "pos": "NOUN"},
        {"word": "Tatortprinzip", "lemma": "Tatortprinzip", "pos": "NOUN"},
    ]}]})
    save_nlp_data_to_db(db, doc_b.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Kraftwag", "lemma": "Kraftwag", "pos": "NOUN"},
        {"word": "Wohnungseinbruchdiebstahl",
         "lemma": "Wohnungseinbruchdiebstahl", "pos": "NOUN"},
    ]}]})

    index_a = get_document_index_from_db(db, doc_a.id)
    index_b = get_document_index_from_db(db, doc_b.id)
    diff = find_unique_lemmas(index_a, index_b)

    sem = _build_semantic_candidates(
        db, doc_a.id, doc_b.id, index_a, index_b, diff,
        max_unique_per_side=1,
    )
    # Окно = 1 на сторону; второй уникальный термин ушёл в overflow (не потерян).
    # Длинный композит Wohnungseinbruchdiebstahl получает бонус за длину и попадает
    # в ядро, короткий Kraftwag уходит в overflow — оба термина сохранены.
    assert len(sem["distinctive_a"]) == 1
    assert len(sem["distinctive_overflow_a"]) == 1
    overflow_a = {it["lemma"] for it in sem["distinctive_overflow_a"]}
    overflow_b = {it["lemma"] for it in sem["distinctive_overflow_b"]}
    distinctive_b = {it["lemma"] for it in sem["distinctive_b"]}
    assert "Tatortprinzip" in overflow_a          # freq 1, но не потерян
    assert "Wohnungseinbruchdiebstahl" in distinctive_b   # композит приоритетнее
    assert "Kraftwag" in overflow_b               # не потерян в overflow
    assert sem["distinctive_overflow_total"] == (
        len(sem["distinctive_overflow_a"]) + len(sem["distinctive_overflow_b"])
    )


# --- 14. T5: 3 слоя регионализмов и таксономия relation_type ---------------

def test_classify_regional_layer_separates_layers():
    from src.analysis.layers import (
        LAYER_DEPARTMENTAL, LAYER_LEGAL, LAYER_LEXICAL, classify_regional_layer,
    )
    assert classify_regional_layer("Marille", "Aprikose", "AT") == LAYER_LEXICAL
    assert classify_regional_layer("Velo", "Fahrrad", "CH") == LAYER_LEXICAL
    assert classify_regional_layer(
        "BetmG", "Betäubungsmittelgesetz", "CH") == LAYER_LEGAL
    assert classify_regional_layer("AIG", "", "CH") == LAYER_LEGAL
    assert classify_regional_layer(
        "Bundesheer", "Bundeswehr", "AT") == LAYER_LEGAL
    assert classify_regional_layer(
        "Häufigkeitszahl", "Häufigkeitszahl", "DE") == LAYER_DEPARTMENTAL
    assert classify_regional_layer(
        "Aufklärungsquote", "Aufklärungsquote", "DE") == LAYER_DEPARTMENTAL


def test_norm_relation_type_full_taxonomy():
    from src.analysis.compare_llm import RELATION_TYPES, _norm_relation_type
    assert set(RELATION_TYPES) >= {
        "exact_match", "orthographic_variant", "lexical_equivalent",
        "functional_equivalent", "conceptual_overlap",
        "institutional_difference", "insufficient_evidence",
    }
    assert _norm_relation_type("lexical") == "lexical_equivalent"
    assert _norm_relation_type("functional") == "functional_equivalent"
    assert _norm_relation_type("conceptual_overlap") == "conceptual_overlap"
    assert _norm_relation_type("institutional") == "institutional_difference"
    assert _norm_relation_type("orthographic_variant") == "orthographic_variant"
    assert _norm_relation_type("exact") == "exact_match"
    assert _norm_relation_type("недостаточно") == "insufficient_evidence"


# --- 14. НОВЫЕ СЛОИ: детерминированный фильтр, гейт страны, частотное
#        расхождение, авто/override адаптивного бюджета ---------------------

def test_apply_deterministic_filters_drops_domain_and_geo_but_keeps_org():
    """Фильтр режет домены/URL и гео-пары, но сохраняет ведомства/ORG."""
    grounded = {
        "pairs": [
            {"lemma_a": "Deutschland", "lemma_b": "Österreich",
             "relation_type": "lexical_equivalent"},
            {"lemma_a": "BKA", "lemma_b": "Bundeskriminalamt.at",
             "relation_type": "functional_equivalent"},
            {"lemma_a": "Polizei", "lemma_b": "www.polizei.de",
             "relation_type": "functional_equivalent"},
            {"lemma_a": "BKA", "lemma_b": "BK",
             "relation_type": "functional_equivalent"},
            {"lemma_a": "BfV", "lemma_b": "DSN",
             "relation_type": "functional_equivalent"},
        ],
        "regionalisms": [
            {"side": "A", "lemma": "www.bka.de", "country": "DE"},
            {"side": "B", "lemma": "Bayern", "country": "AT"},
            {"side": "B", "lemma": "Marille", "country": "AT"},
        ],
    }
    filtered, rejected = compare_llm._apply_deterministic_filters(grounded)
    kept = {(p["lemma_a"], p["lemma_b"]) for p in filtered["pairs"]}
    # домены/URL и гео-пары отсеяны
    assert ("Deutschland", "Österreich") not in kept
    assert ("BKA", "Bundeskriminalamt.at") not in kept
    assert ("Polizei", "www.polizei.de") not in kept
    # ведомства/ORG сохранены
    assert ("BKA", "BK") in kept
    assert ("BfV", "DSN") in kept
    # регионализмы: домен и гео-имя отсеяны, реальный регионализм сохранён
    reg_lemmas = {r["lemma"] for r in filtered["regionalisms"]}
    assert reg_lemmas == {"Marille"}
    # отклонённые возвращаются с причиной
    assert len(rejected) == 5
    assert all(r["comment"] for r in rejected)
    reasons = " ".join(r["comment"] for r in rejected)
    assert "домен" in reasons and "гео" in reasons


def test_dictionary_country_gate_excludes_foreign_region(db):
    """Словарная запись AT не попадает в регионализмы документа DE."""
    from src.query.compare import _enrich_unique_lemmas
    lookup = {"marille": {
        "lemma": "Marille", "region": "AT",
        "meaning": "Aprikose", "source": "regional_word",
    }}
    # DE-документ: AT-запись с чужой стороны отсекается гейтом страны
    assert _enrich_unique_lemmas(db, 1, ["Marille"], lookup, country="DE") == []
    # AT-документ: та же запись проходит
    items = _enrich_unique_lemmas(db, 1, ["Marille"], lookup, country="AT")
    assert [it["lemma"] for it in items] == ["Marille"]
    assert items[0]["region"] == "AT"


def test_collect_frequency_divergence_only_skewed_nouns_verbs():
    """Перекошенные NOUN/VERB -> слой расхождения; ADJ/ADV отсеиваются."""
    from src.query.compare import _collect_frequency_divergence
    index_a = {
        "Anzeige": [("", 0)] * 20,
        "Fall": [("", 0)] * 10,
        "Polizei": [("", 0)] * 10,
        "groß": [("", 0)] * 16,   # ADJ: перекошен, но не NOUN/VERB
    }
    index_b = {
        "Anzeige": [("", 0)] * 1,
        "Fall": [("", 0)] * 10,
        "Polizei": [("", 0)] * 10,
        "groß": [("", 0)] * 1,
    }
    pos = {"Anzeige": ["NOUN"], "Fall": ["NOUN"], "Polizei": ["NOUN"],
           "groß": ["ADJ"]}
    div = _collect_frequency_divergence(index_a, index_b, pos, pos)
    assert [r["lemma"] for r in div["a"]] == ["Anzeige"]
    assert div["a"][0]["pos"] == "NOUN"
    assert div["a"][0]["freq_own"] == 20 and div["a"][0]["freq_other"] == 1
    assert "groß" not in [r["lemma"] for r in div["a"]]
    assert div["b"] == []


def test_build_semantic_candidates_limit_auto_vs_override(db):
    """limit=0/None -> адаптивный cap; max_unique_per_side -> ручной override."""
    from src.analysis.compare import find_unique_lemmas
    from src.db.crud import get_document_index_from_db
    from src.query.compare import (
        _build_semantic_candidates,
        adaptive_distinctive_cap,
    )

    words_a = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon",
               "Zeta", "Eta", "Theta", "Iota", "Kappa"]
    words_b = ["Lambda", "My", "Ny", "Xi", "Omikron",
               "Pi", "Rho", "Sigma", "Tau", "Ypsilon"]

    def _mk(country, words, name):
        doc = create_document(db, filename=name, country=country)
        save_nlp_data_to_db(db, doc.id, {"sentences": [
            {"sent_id": i, "tokens": [{"word": w, "lemma": w, "pos": "NOUN"}]}
            for i, w in enumerate(words)
        ]})
        return doc

    a = _mk("DE", words_a, "a.pdf")
    b = _mk("AT", words_b, "b.pdf")
    index_a = get_document_index_from_db(db, a.id)
    index_b = get_document_index_from_db(db, b.id)
    diff = find_unique_lemmas(index_a, index_b)

    auto = _build_semantic_candidates(db, a.id, b.id, index_a, index_b, diff)
    assert auto["candidate_cap_per_side"] == adaptive_distinctive_cap(
        len(index_a), len(index_b),
    )
    assert len(auto["distinctive_a"]) == len(words_a)

    override = _build_semantic_candidates(
        db, a.id, b.id, index_a, index_b, diff, max_unique_per_side=3,
    )
    assert override["candidate_cap_per_side"] == 3
    assert len(override["distinctive_a"]) <= 3


# --- 15. Recall-улучшения: кросс-видимость батчей, композиты, якоря --------

def test_discovery_batches_cross_visibility_core():
    """Ядро A видит ВСЁ ядро B (и наоборот) в перекрёстных батчах больших доков."""
    payload = {
        "country_a": "DE", "country_b": "AT",
        "core_terms_a": [f"Medikament{i}" for i in range(150)],
        "core_terms_b": [f"Wirkstoff{i}" for i in range(150)],
        "rare_terms_a": [], "rare_terms_b": [],
    }
    batches = compare_llm.build_discovery_batches(payload)
    core_b = set(payload["core_terms_b"])
    seen_a = set()
    for batch in batches:
        if batch.get("focus_side") == "A":
            # каждый A-фокус батч видит ВСЁ ядро B
            assert core_b <= set(batch["terms_b"])
            seen_a |= set(batch["terms_a"])
    assert seen_a == set(payload["core_terms_a"])


def test_distinctive_compound_priority_and_fragment_demotion():
    """Композит обгоняет редкое короткое слово, но не частотную лексику; обрубок демотирован."""
    from src.query.compare import select_distinctive_lemmas
    index_target = {
        "Stelle": [(0, i) for i in range(60)],         # частотная короткая лексика
        "Haus": [(1, i) for i in range(5)],            # короткое слово, freq 5
        "Krankenversicherung": [(2, 0)],               # редкий композит, freq 1
        "Krankenhaus": [(3, i) for i in range(9)],     # более частый NOUN (для префикса)
        "Kranken": [(4, 0)],                           # обрубок-префикс (freq 1)
    }
    pos = {
        "Stelle": ["NOUN"], "Haus": ["NOUN"],
        "Krankenversicherung": ["NOUN"], "Krankenhaus": ["NOUN"], "Kranken": ["NOUN"],
    }
    selected = select_distinctive_lemmas(index_target, {}, pos_by_lemma=pos)
    order = [row["lemma"] for row in selected]
    # редкий композит обгоняет короткое слово freq 5 ...
    assert order.index("Krankenversicherung") < order.index("Haus")
    # ... но частотная лексика (freq 60) остаётся выше композита
    assert order.index("Stelle") < order.index("Krankenversicherung")
    # обрубок-префикс демотирован в самый конец
    assert order[-1] == "Kranken"


def test_anchor_terms_bridge_unique_to_skewed_shared():
    """Якоря: перекошенный NOUN и сильно перекошенный ADJ; сбалансированные — нет."""
    from src.query.compare import _collect_anchor_terms
    index_a = {
        "Behandlung": [(0, i) for i in range(30)],
        "günstig": [(1, i) for i in range(20)],
        "teuer": [(2, i) for i in range(16)],
        "Büro": [(3, i) for i in range(14)],
    }
    index_b = {
        "Behandlung": [(0, i) for i in range(2)],
        "günstig": [(1, 0)],
        "teuer": [(2, i) for i in range(6)],
        "Büro": [(3, i) for i in range(2)],
        "Füller": [(4, i) for i in range(29)],
    }
    pos = {"Behandlung": ["NOUN"], "günstig": ["ADJ"], "teuer": ["ADJ"],
           "Büro": ["NOUN"], "Füller": ["NOUN"]}
    anchors = _collect_anchor_terms(index_a, index_b, pos, pos, top_nouns=0)
    assert set(anchors["a"]) == {"Behandlung", "günstig"}
    assert anchors["b"] == []
    # топ частотных NOUN-якорей добавляется отдельно
    anchors_top = _collect_anchor_terms(index_a, index_b, pos, pos, top_nouns=2)
    assert "Büro" in anchors_top["a"]
    assert "Füller" in anchors_top["b"]


def test_discovery_payload_and_batches_carry_anchors():
    """Якоря доходят до payload, каждого батча и промпта Discovery."""
    res = {
        "doc_a": {"country": "DE"},
        "doc_b": {"country": "AT"},
        "semantic_candidates": {
            "distinctive_a": [{"lemma": "Hausarzt", "word_forms": ["Hausarzt"]}],
            "distinctive_b": [{"lemma": "Ordination", "word_forms": ["Ordination"]}],
            "distinctive_overflow_a": [],
            "distinctive_overflow_b": [],
            "anchor_terms": {"a": ["Behandlung"], "b": ["Behandlung"]},
        },
        "function_words": [],
    }
    payload = compare_llm.build_discovery_payload(res)
    assert "Behandlung" in payload["anchors_a"]
    assert "Behandlung" in payload["anchors_b"]
    batches = compare_llm.build_discovery_batches(payload)
    assert batches
    assert all("Behandlung" in b["anchors_a"] for b in batches)
    assert all("Behandlung" in b["anchors_b"] for b in batches)
    prompt = compare_llm._discovery_prompt(batches[0])
    assert "ЯКОРЯ" in prompt
    assert "Behandlung" in prompt


def test_discovery_drops_anchor_anchor_pairs_keeps_core_anchor():
    """anchor<->anchor отсекается детерминированно; core<->anchor проходит."""
    payload = {
        "country_a": "DE", "country_b": "AT",
        "core_terms_a": ["Klinik"],
        "core_terms_b": ["Ordination"],
        "rare_terms_a": [], "rare_terms_b": [],
        "anchors_a": ["Behandlung"],
        "anchors_b": ["Therapie"],
    }

    def fake_llm(prompt):
        return json.dumps({
            "pairs": [
                {"lemma_a": "Behandlung", "lemma_b": "Therapie",
                 "relation_type": "lexical_equivalent", "confidence": 0.8},
                {"lemma_a": "Klinik", "lemma_b": "Therapie",
                 "relation_type": "lexical_equivalent", "confidence": 0.8},
            ],
            "regionalisms": [],
        }, ensure_ascii=False)

    out = compare_llm.discover_compare_candidates(payload, llm_call=fake_llm)
    keys = {(p["lemma_a"], p["lemma_b"]) for p in out["pairs"]}
    assert ("Behandlung", "Therapie") not in keys   # anchor <-> anchor отсечена
    assert ("Klinik", "Therapie") in keys            # core <-> anchor прошла
