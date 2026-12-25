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
            "region_confirmed": True,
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


def test_region_review_flag_for_empty_lemma_a_and_country_mismatch():
    # Пустой lemma_a — повод для проверки региона
    item_empty = {
        "lemma_a": "",
        "lemma_b": "Jänner",
        "kind": "regional_word",
        "country": "AT",
    }
    reason = compare_llm.region_review_reason(item_empty, country_a="AT", country_b="DE")
    assert reason is not None
    assert compare_llm.REGION_REVIEW_FLAG in reason
    assert "lemma_a пуст" in reason

    # Общенемецкий термин Verfassungsschutz из DE-документа с регионом AT
    item_false_at = {
        "lemma_a": "Verfassungsschutz",
        "lemma_b": "",
        "kind": "regional_word",
        "country": "AT",
    }
    reason_mismatch = compare_llm.region_review_reason(
        item_false_at, country_a="DE", country_b="AT",
    )
    assert reason_mismatch is not None
    assert compare_llm.REGION_REVIEW_FLAG in reason_mismatch
    assert "документа A (DE)" in reason_mismatch

    # Совпадающая страна документа для lemma_b — без пометки
    item_ok = {
        "lemma_a": "Aprikose",
        "lemma_b": "Marille",
        "kind": "regional_word",
        "country": "AT",
    }
    assert compare_llm.region_review_reason(
        item_ok, country_a="AT", country_b="AT",
    ) is None

    # Не regional_word — не проверяем
    assert compare_llm.region_review_reason(
        {"lemma_a": "", "lemma_b": "Marille", "kind": "lexical_pair", "country": "AT"},
        country_a="AT", country_b="DE",
    ) is None

    marked = compare_llm.mark_region_review(
        [item_empty, {"lemma_a": "Staatsschutz", "kind": "regional_word", "country": "AT"}],
        country_a="AT", country_b="DE",
    )
    assert marked[0]["region_review"].startswith(compare_llm.REGION_REVIEW_FLAG)
    assert marked[1]["region_review"] == ""


def test_save_skips_unconfirmed_region_review_items(db):
    items = [
        {
            "lemma_a": "Verfassungsschutz",
            "lemma_b": "",
            "kind": "regional_word",
            "concept": "Ведомство безопасности",
            "country": "AT",
            "meaning": "Verfassungsschutz",
            "confidence": 0.9,
            "comment": "Ложный AT-термин из DE-документа",
        },
    ]
    # Без подтверждения: ComparisonResult пишется, но не в regional_dictionary
    first = compare_llm.save_verified_compare_items(
        db, items, country_a="DE", country_b="AT",
    )
    assert first["comparison_results"] == 1
    assert first["regional_dictionary"] == 0
    assert db.query(RegionalWord).count() == 0

    # С явным подтверждением региона элемент сохраняется
    confirmed = [{**items[0], "region_confirmed": True}]
    second = compare_llm.save_verified_compare_items(
        db, confirmed, country_a="DE", country_b="AT",
    )
    assert second["regional_dictionary"] == 1
    assert db.query(RegionalWord).count() == 1


def test_region_review_reason_side_aware():
    ok = {"side": "B", "lemma": "BetmG", "country": "CH", "kind": "regional_word"}
    assert compare_llm.region_review_reason(ok, "DE", "CH") is None

    mismatch = {"side": "B", "lemma": "BetmG", "country": "AT",
                "kind": "regional_word"}
    reason = compare_llm.region_review_reason(mismatch, "DE", "CH")
    assert reason is not None
    assert compare_llm.REGION_REVIEW_FLAG in reason
    assert "документа B (CH)" in reason

    empty = {"side": "A", "lemma": "", "country": "DE", "kind": "regional_word"}
    reason_empty = compare_llm.region_review_reason(empty, "DE", "CH")
    assert reason_empty is not None and "lemma пуст" in reason_empty


def test_save_discovery_items_maps_regions_and_saves_regionalisms(db):
    items = [
        {
            "lemma_a": "Verstoß", "lemma_b": "Widerhandlung", "kind": "lexical_pair",
            "relation_type": "functional_equivalent", "concept": "нарушение",
            "meaning": "нарушение нормы", "confidence": 0.95, "comment": "DE/CH",
        },
        {
            "side": "B", "lemma": "BetmG", "lemma_a": "", "lemma_b": "BetmG",
            "country": "CH", "kind": "regional_word",
            "meaning": "Betäubungsmittelgesetz", "confidence": 1.0, "comment": "CH",
        },
        {
            "side": "A", "lemma": "SKiD", "lemma_a": "SKiD", "lemma_b": "",
            "country": "DE", "kind": "regional_word",
            "meaning": "Sicherheit und Kriminalität in Deutschland",
            "confidence": 1.0, "comment": "DE",
        },
    ]
    saved = compare_llm.save_verified_compare_items(
        db, items, country_a="DE", country_b="CH",
    )
    assert saved["lexical_pairs"] == 1
    assert saved["regional_dictionary"] == 1  # только CH BetmG (DE не в regional_dictionary)
    assert saved["comparison_results"] == 3

    pair = db.query(LexicalPair).one()
    assert pair.de_word == "Verstoß"
    assert pair.ch_word == "Widerhandlung"
    assert pair.at_word is None

    regional = db.query(RegionalWord).one()
    assert regional.lemma == "BetmG"
    assert regional.region == "CH"
    assert regional.standard_de == "Betäubungsmittelgesetz"


# --- Discovery: _term(), reverse-map surface -> lemma, контексты -------------

def test_build_discovery_payload_keeps_lemma_present_in_word_forms():
    """Лемма из word_forms не подменяется формой; усечённая лемма -> форма."""
    res = {
        "doc_a": {"country": "DE"},
        "doc_b": {"country": "CH"},
        "semantic_candidates": {
            "distinctive_a": [
                {"lemma": "Bedrohung", "word_forms": ["Bedrohung", "Bedrohungen"]},
                {"lemma": "Kraftwag", "word_forms": ["Kraftwagen", "Kraftwagens"]},
            ],
            "distinctive_b": [
                {"lemma": "Drohung", "word_forms": ["Drohung"]},
            ],
        },
    }
    payload = compare_llm.build_discovery_payload(res)
    assert payload["terms_a"][0] == "Bedrohung"   # лемма есть в словоформах
    assert "Kraftwagen" in payload["terms_a"]     # усечённая лемма -> словоформа
    # Обратная карта surface -> lemma для Grounding
    assert payload["surface_to_lemma_a"]["bedrohungen"] == "Bedrohung"
    assert payload["surface_to_lemma_a"]["kraftwagen"] == "Kraftwag"
    assert payload["surface_to_lemma_a"]["kraftwagens"] == "Kraftwag"


def test_ground_discovered_items_resolves_surface_via_reverse_map():
    """Термин-поверхностная форма резолвится в реальную лемму БД через карту."""
    discovered = {
        "pairs": [{
            "lemma_a": "Kraftwagen", "lemma_b": "Fahrzeugdiebstahl",
            "relation_type": "lexical_equivalent", "confidence": 0.9,
        }],
        "regionalisms": [{
            "side": "A", "lemma": "Kraftwagens", "country": "DE",
            "meaning": "транспортное средство", "confidence": 0.8,
        }],
    }
    index_a = {"Kraftwag": [(0, 0)]}
    index_b = {"Fahrzeugdiebstahl": [(0, 0)]}
    grounded = compare_llm.ground_discovered_items(
        discovered, index_a, index_b,
        surface_to_lemma_a={"kraftwagen": "Kraftwag", "kraftwagens": "Kraftwag"},
    )
    assert grounded["pairs"][0]["lemma_a"] == "Kraftwag"  # реальная лемма БД
    assert grounded["pairs"][0]["lemma_b"] == "Fahrzeugdiebstahl"
    assert grounded["regionalisms"][0]["lemma"] == "Kraftwag"


def test_ground_discovered_items_from_db_builds_surface_map_from_word_forms(db):
    from src.db.crud import get_document_index_from_db

    doc_a = create_document(db, filename="de.pdf", country="DE")
    doc_b = create_document(db, filename="ch.pdf", country="CH")
    save_nlp_data_to_db(db, doc_a.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Kraftwagen", "lemma": "Kraftwag", "pos": "NOUN"},
    ]}]})
    save_nlp_data_to_db(db, doc_b.id, {"sentences": [{"sent_id": 0, "tokens": [
        {"word": "Fahrzeugdiebstahl", "lemma": "Fahrzeugdiebstahl", "pos": "NOUN"},
    ]}]})
    index_a = get_document_index_from_db(db, doc_a.id)
    index_b = get_document_index_from_db(db, doc_b.id)
    discovered = {
        "pairs": [{
            "lemma_a": "Kraftwagen", "lemma_b": "Fahrzeugdiebstahl",
            "relation_type": "lexical_equivalent", "confidence": 0.9,
        }],
        "regionalisms": [],
    }
    grounded = compare_llm.ground_discovered_items_from_db(
        db, discovered, index_a, index_b, doc_a.id, doc_b.id,
    )
    assert [p["lemma_a"] for p in grounded["pairs"]] == ["Kraftwag"]


def test_fetch_contexts_for_lemmas_prefers_prose_over_table_and_heading(db):
    """Скоринг контекстов: связная проза предпочитается таблице и заголовку."""
    target = "Ladendiebstahl"
    texts = [
        target,  # короткий обрывок заголовка
        f"Merkmal; Wert; 12 345; {target}",  # табличная строка
        (f"Die Polizei registrierte im vergangenen Jahr eine deutliche Zunahme "
         f"von {target} in den Innenstädten des Landes."),
        (f"{target} wird in der Kriminalstatistik gesondert ausgewiesen und "
         f"jährlich veröffentlicht."),
    ]
    doc = create_document(db, filename="de.pdf", country="DE")
    sentences = []
    for idx, text in enumerate(texts):
        tokens = []
        for word in text.split():
            clean = word.strip(".,;")
            if clean == target:
                tokens.append({"word": word, "lemma": target, "pos": "NOUN"})
            else:
                tokens.append({"word": word, "lemma": word.lower(), "pos": "NOUN"})
        sentences.append({"sent_id": idx, "tokens": tokens})
    save_nlp_data_to_db(db, doc.id, {"sentences": sentences})

    contexts = compare_llm.fetch_contexts_for_lemmas(
        db, doc.id, [target], max_contexts=2,
    )
    chosen = contexts[target.lower()]
    assert len(chosen) == 2
    assert all(target in text for text in chosen)
    assert texts[0] not in chosen and texts[1] not in chosen
    assert chosen == [texts[2], texts[3]]  # порядок (sentence_number, position)
    # Проза скорована выше табличной строки и обрывка заголовка
    assert compare_llm._context_score(texts[2]) > compare_llm._context_score(texts[1])
    assert compare_llm._context_score(texts[1]) < compare_llm._context_score(texts[0])


def test_build_discovery_batches_cross_symmetric_large():
    """Большой payload: перекрёстные A->B и B->A без слепых зон."""
    core_a = [f"TermA{i}x" for i in range(150)]
    core_b = [f"TermB{i}x" for i in range(150)]
    payload = {
        "country_a": "DE",
        "country_b": "CH",
        "core_terms_a": core_a,
        "core_terms_b": core_b,
        "rare_terms_a": ["RareAx"],
        "rare_terms_b": ["RareBx"],
    }
    all_a = core_a + ["RareAx"]
    all_b = core_b + ["RareBx"]
    batches = compare_llm.build_discovery_batches(payload)
    assert len(batches) == 4  # 2 чанка A->B (151/140) + 2 чанка B->A
    focus_a = [b for b in batches if b["focus_side"] == "A"]
    focus_b = [b for b in batches if b["focus_side"] == "B"]
    assert len(focus_a) == 2 and len(focus_b) == 2

    for batch in focus_a:
        assert len(batch["terms_a"]) <= 140
        assert batch["terms_b"] == all_b          # весь список B целиком
        assert set(batch["terms_a"]) <= set(all_a)
    for batch in focus_b:
        assert len(batch["terms_b"]) <= 140
        assert batch["terms_a"] == all_a          # весь список A целиком
        assert set(batch["terms_b"]) <= set(all_b)

    # Покрытие без слепых зон: объединение чанков == полный список стороны
    assert [t for b in focus_a for t in b["terms_a"]] == all_a
    assert [t for b in focus_b for t in b["terms_b"]] == all_b

    # rare_a встречается в одном батче со всем core_b (и симметрично)
    rare_batch_a = next(b for b in focus_a if "RareAx" in b["terms_a"])
    assert set(core_b) <= set(rare_batch_a["terms_b"])
    rare_batch_b = next(b for b in focus_b if "RareBx" in b["terms_b"])
    assert set(core_a) <= set(rare_batch_b["terms_a"])


def test_build_discovery_batches_small_payload_single_both_batch():
    """Малый payload (<=140 на сторону): ровно 1 батч focus_side=BOTH."""
    payload = {
        "country_a": "DE",
        "country_b": "CH",
        "core_terms_a": ["Bedrohung", "bedrohung", "Drohung"],
        "core_terms_b": ["Drohung", "Opfer"],
        "rare_terms_a": ["insgesamt"],
        "rare_terms_b": [],
    }
    batches = compare_llm.build_discovery_batches(payload)
    assert len(batches) == 1
    batch = batches[0]
    assert batch["focus_side"] == "BOTH"
    # дедупликация case-insensitive, порядок сохранён
    assert batch["terms_a"] == ["Bedrohung", "Drohung", "insgesamt"]
    assert batch["terms_b"] == ["Drohung", "Opfer"]


def test_discovery_prompt_focus_side_instructions():
    base = {
        "country_a": "DE", "country_b": "CH",
        "terms_a": ["TermA"], "terms_b": ["TermB"],
    }
    prompt_a = compare_llm._discovery_prompt({**base, "focus_side": "A"})
    assert "ФОКУС БАТЧА: terms_a" in prompt_a
    assert "только 'A'" in prompt_a
    prompt_b = compare_llm._discovery_prompt({**base, "focus_side": "B"})
    assert "ФОКУС БАТЧА: terms_b" in prompt_b
    assert "только 'B'" in prompt_b
    prompt_both = compare_llm._discovery_prompt({**base, "focus_side": "BOTH"})
    assert "ФОКУС БАТЧА" not in prompt_both
    assert "- side: 'A' или 'B'" in prompt_both


def test_discover_compare_candidates_chunks_and_dedupes():
    """Перекрёстные батчи: 4 вызова, пары/регионализмы сливаются по confidence."""
    payload = {
        "country_a": "DE",
        "country_b": "CH",
        "core_terms_a": [f"TermA{i}x" for i in range(150)],
        "core_terms_b": [f"TermB{i}x" for i in range(150)],
        "rare_terms_a": ["RareA"],
        "rare_terms_b": ["RareB"],
    }
    prompts: list[str] = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        if "ФОКУС БАТЧА: terms_b" in prompt:  # проход B->A
            return json.dumps({"pairs": [
                {"lemma_a": "TermA0x", "lemma_b": "TermB0x", "confidence": 0.9},
                {"lemma_a": "TermA2x", "lemma_b": "TermB2x", "confidence": 0.85},
            ], "regionalisms": [
                {"side": "B", "lemma": "RareB", "country": "CH", "confidence": 0.8},
            ]}, ensure_ascii=False)
        return json.dumps({"pairs": [
            {"lemma_a": "TermA0x", "lemma_b": "TermB0x", "confidence": 0.6},
            {"lemma_a": "TermA1x", "lemma_b": "TermB1x", "confidence": 0.8},
        ], "regionalisms": [
            {"side": "A", "lemma": "RareA", "country": "DE", "confidence": 0.5},
        ]}, ensure_ascii=False)

    result = compare_llm.discover_compare_candidates(payload, llm_call=fake_llm)
    assert len(prompts) == 4  # 2 чанка A->B + 2 чанка B->A
    pairs = {(p["lemma_a"], p["lemma_b"]): p for p in result["pairs"]}
    assert len(result["pairs"]) == 3  # дубль (TermA0x, TermB0x) слит
    assert pairs[("TermA0x", "TermB0x")]["confidence"] == 0.9  # выше confidence
    regional = {(r["side"], r["lemma"]): r for r in result["regionalisms"]}
    assert len(result["regionalisms"]) == 2
    assert regional[("A", "RareA")]["confidence"] == 0.5
    assert regional[("B", "RareB")]["confidence"] == 0.8


@pytest.mark.parametrize("lemma_a,lemma_b", [
    ("Fahrrädern", "Fahrrad"),
    ("Kraftwage", "Kraftwagen"),
    ("Verstoß", "Verstöße"),
    ("Häufigkeitszahle", "Häufigkeitszahl"),
    ("Verstoß", "Verstoss"),
    ("Dunkelfeldstudi", "Dunkelfeldstudie"),
    ("Tatverdächtiger", "tatverdächtige"),
])
def test_is_inflectional_same_lexeme_true(lemma_a, lemma_b):
    assert compare_llm._is_inflectional_same_lexeme(lemma_a, lemma_b) is True
    assert compare_llm._is_inflectional_same_lexeme(lemma_b, lemma_a) is True


@pytest.mark.parametrize("lemma_a,lemma_b", [
    ("Kasse", "Kassa"),
    ("Drohung", "Bedrohung"),
    ("Aufklärung", "Aufklärungsquote"),
    ("Januar", "Jänner"),
    ("Bundestag", "Nationalrat"),
])
def test_is_inflectional_same_lexeme_false(lemma_a, lemma_b):
    assert compare_llm._is_inflectional_same_lexeme(lemma_a, lemma_b) is False


def test_ground_discovered_items_drops_inflectional_same_lexeme_pair():
    """Fahrrädern <-> Fahrrad отбрасывается до Verification, реальная пара остаётся."""
    discovered = {
        "pairs": [
            {"lemma_a": "Fahrrädern", "lemma_b": "Fahrrad",
             "relation_type": "lexical_equivalent", "confidence": 1.0},
            {"lemma_a": "Opfer", "lemma_b": "Geschädigte",
             "relation_type": "functional_equivalent", "confidence": 0.9},
        ],
        "regionalisms": [],
    }
    grounded = compare_llm.ground_discovered_items(
        discovered,
        {"Fahrrädern": [(0, 0)], "Opfer": [(0, 1)]},
        {"Fahrrad": [(0, 0)], "Geschädigte": [(0, 1)]},
    )
    assert [(p["lemma_a"], p["lemma_b"]) for p in grounded["pairs"]] == [
        ("Opfer", "Geschädigte"),
    ]


def test_discover_compare_candidates_small_payload_single_call():
    prompts: list[str] = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps({"pairs": [], "regionalisms": []})

    result = compare_llm.discover_compare_candidates({
        "country_a": "DE", "country_b": "CH",
        "core_terms_a": ["Bedrohung"], "core_terms_b": ["Drohung"],
        "rare_terms_a": ["insgesamt"], "rare_terms_b": ["total"],
    }, llm_call=fake_llm)
    assert len(prompts) == 1  # малые документы — ровно один вызов
    assert result == {"pairs": [], "regionalisms": []}


def test_discover_compare_candidates_retries_once_on_broken_json():
    prompts: list[str] = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        if len(prompts) == 1:
            return "Извините, не могу ответить в JSON"
        return json.dumps({"pairs": [], "regionalisms": []})

    result = compare_llm.discover_compare_candidates({
        "country_a": "DE", "country_b": "CH",
        "terms_a": ["Bedrohung"], "terms_b": ["Drohung"],
    }, llm_call=fake_llm)
    assert len(prompts) == 2  # один повтор того же батча
    assert result == {"pairs": [], "regionalisms": []}


def test_verify_grounded_items_applies_verdict_relation_type():
    """Верификатор уточняет relation_type пары, не снося пару в rejected."""
    grounded = {
        "pairs": [{
            "lemma_a": "AufenthG", "lemma_b": "AIG",
            "relation_type": "lexical_equivalent", "confidence": 0.6,
            "context_a": "ctx A", "context_b": "ctx B",
        }],
        "regionalisms": [],
    }

    def fake_llm(prompt: str) -> str:
        return json.dumps({"items": [{
            "id": 0, "verified": True, "confidence": 0.92,
            "relation_type": "functional_equivalent",
            "comment": "Законы одной правовой сферы; тип связи уточнён.",
        }]}, ensure_ascii=False)

    result = compare_llm.verify_grounded_items(grounded, llm_call=fake_llm)
    assert len(result["pairs"]) == 1
    pair = result["pairs"][0]
    assert pair["relation_type"] == "functional_equivalent"
    assert pair["confidence"] == 0.92
    assert pair["verified"] is True


def test_verify_grounded_items_retries_batch_on_broken_json():
    """Битый JSON одного батча -> 1 повтор, остальные батчи не теряются."""
    grounded = {
        "pairs": [
            {"lemma_a": "A1", "lemma_b": "B1", "relation_type": "lexical_equivalent"},
            {"lemma_a": "A2", "lemma_b": "B2", "relation_type": "lexical_equivalent"},
        ],
        "regionalisms": [],
    }
    prompts: list[str] = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        if len(prompts) == 1:
            return "not a json at all"
        items = []
        for line in prompt.splitlines():
            if line.startswith("items: "):
                entries = json.loads(line[len("items: "):])
                items = [
                    {"id": e["id"], "verified": True, "confidence": 0.9}
                    for e in entries
                ]
        return json.dumps({"items": items}, ensure_ascii=False)

    result = compare_llm.verify_grounded_items(
        grounded, llm_call=fake_llm, batch_size=1,
    )
    assert len(prompts) == 3  # 2 батча + 1 повтор битого
    assert len(result["pairs"]) == 2


# --- Дедупликация Grounding и отсев артефактов общих слов -------------------

def test_ground_discovered_items_dedupes_exact_and_inflectional_pairs():
    """Точные дубли и инфлексионные почти-дубликаты схлопываются после Grounding."""
    discovered = {
        "pairs": [
            {"lemma_a": "tatverdächtige", "lemma_b": "beschuldigt",
             "relation_type": "functional_equivalent", "confidence": 0.7,
             "comment": "low"},
            {"lemma_a": "Tatverdächtige", "lemma_b": "beschuldigt",
             "relation_type": "functional_equivalent", "confidence": 0.9,
             "comment": "high"},
            {"lemma_a": "Tatverdächtiger", "lemma_b": "beschuldigt",
             "relation_type": "functional_equivalent", "confidence": 0.8,
             "comment": "inflection"},
        ],
        "regionalisms": [],
    }
    grounded = compare_llm.ground_discovered_items(
        discovered,
        {"Tatverdächtige": [(0, 0)], "Tatverdächtiger": [(0, 1)]},
        {"beschuldigt": [(0, 0)]},
        contexts_a={"tatverdächtige": ["Satz A"]},
        contexts_b={"beschuldigt": ["Satz B"]},
    )
    assert len(grounded["pairs"]) == 1
    pair = grounded["pairs"][0]
    assert (pair["lemma_a"], pair["lemma_b"]) == ("Tatverdächtige", "beschuldigt")
    assert pair["confidence"] == 0.9
    assert pair["comment"] == "high"
    assert pair["context_a"] == "Satz A"
    assert pair["context_b"] == "Satz B"


def test_ground_discovered_items_dedupe_tiebreak_by_frequency():
    """При равном confidence у почти-дублей остаётся более частотная пара."""
    discovered = {
        "pairs": [
            {"lemma_a": "Tatverdächtige", "lemma_b": "beschuldigt",
             "relation_type": "functional_equivalent", "confidence": 0.8,
             "comment": "rare"},
            {"lemma_a": "Tatverdächtiger", "lemma_b": "beschuldigt",
             "relation_type": "functional_equivalent", "confidence": 0.8,
             "comment": "frequent"},
        ],
        "regionalisms": [],
    }
    grounded = compare_llm.ground_discovered_items(
        discovered,
        {"Tatverdächtige": [(0, 0)], "Tatverdächtiger": [(0, 1), (0, 2), (0, 3)]},
        {"beschuldigt": [(0, 0)]},
    )
    assert [(p["lemma_a"], p["comment"]) for p in grounded["pairs"]] == [
        ("Tatverdächtiger", "frequent"),
    ]


def test_ground_discovered_items_dedupes_regionalisms_after_surface_resolve():
    """Разные поверхностные формы, резолвнутые в одну лемму БД, не дублируются."""
    discovered = {
        "pairs": [],
        "regionalisms": [
            {"side": "B", "lemma": "BetmG", "country": "CH", "confidence": 0.5},
            {"side": "B", "lemma": "betmg", "country": "CH", "confidence": 0.7},
            {"side": "B", "lemma": "BetmGs", "country": "CH", "confidence": 0.9},
            {"side": "A", "lemma": "BKA", "country": "DE", "confidence": 0.8},
        ],
    }
    grounded = compare_llm.ground_discovered_items(
        discovered,
        {"BKA": [(0, 0)]},
        {"BetmG": [(0, 0)]},
        surface_to_lemma_b={"betmgs": "BetmG"},
    )
    assert len(grounded["regionalisms"]) == 2
    by_key = {(r["side"], r["lemma"]): r for r in grounded["regionalisms"]}
    assert by_key[("B", "BetmG")]["confidence"] == 0.9
    assert ("A", "BKA") in by_key


def test_ground_discovered_items_drops_inflectional_artifact_of_shared_word():
    """HZ <-> Häufigkeitszahle отбрасывается при сбалансированно-общем Häufigkeitszahl."""
    discovered = {
        "pairs": [
            {"lemma_a": "HZ", "lemma_b": "Häufigkeitszahle",
             "relation_type": "lexical_equivalent", "confidence": 1.0},
            {"lemma_a": "Drohung", "lemma_b": "Bedrohung",
             "relation_type": "lexical_equivalent", "confidence": 0.9},
            {"lemma_a": "Kasse", "lemma_b": "Kassa",
             "relation_type": "lexical_equivalent", "confidence": 0.9},
            {"lemma_a": "Tatverdächtiger", "lemma_b": "beschuldigt",
             "relation_type": "functional_equivalent", "confidence": 0.9},
            {"lemma_a": "Opfer", "lemma_b": "Geschädigte",
             "relation_type": "functional_equivalent", "confidence": 0.9},
        ],
        "regionalisms": [],
    }
    index_a = {
        "HZ": [(0, 0)],
        "Häufigkeitszahl": [(0, 1), (0, 2), (0, 3)],
        "Drohung": [(0, 4)],
        "Kasse": [(0, 5)],
        "Tatverdächtiger": [(0, 6)],
        "Opfer": [(0, 7)],
    }
    index_b = {
        "Häufigkeitszahl": [(0, 0), (0, 1), (0, 2)],
        "Häufigkeitszahle": [(0, 3)],
        "Bedrohung": [(0, 4)],
        "Kassa": [(0, 5)],
        "beschuldigt": [(0, 6)],
        "Geschädigte": [(0, 7)],
    }
    grounded = compare_llm.ground_discovered_items(discovered, index_a, index_b)
    labels = {(p["lemma_a"], p["lemma_b"]) for p in grounded["pairs"]}
    assert ("HZ", "Häufigkeitszahle") not in labels
    assert ("Drohung", "Bedrohung") in labels
    assert ("Kasse", "Kassa") in labels
    assert ("Tatverdächtiger", "beschuldigt") in labels
    assert ("Opfer", "Geschädigte") in labels
    assert len(grounded["pairs"]) == 4


def test_verification_prompt_forbids_derivatives_and_abbreviation_expansions():
    prompt = compare_llm._verification_prompt([{"id": 0, "type": "pair"}])
    assert "Prüfung <-> prüfen" in prompt
    assert "Meldung <-> melden" in prompt
    assert "Abk. <-> Abkürzung" in prompt
    assert "LKW <-> Lastkraftwagen" in prompt
    assert "дериват" in prompt.lower()
    assert "аббревиатура" in prompt.lower()