"""Тесты санитайзера токенов и идемпотентной вставки в tokens.

Регрессия: PDF-импорт падал на UniqueViolation (uq_tokens_lemma_pos) из-за
лемм с управляющими символами/мягким переносом (\x07, \u00ad) и повторных
загрузок того же документа.
"""

import os
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.crud import create_document, get_document_index_from_db, save_nlp_data_to_db
from src.db.models import Base, LexicalIndex, Sentence, Token
from src.nlp import processor
from src.nlp.sanitize import clean_lemma_pos, dehyphenate_german, sanitize_text
from src.parser.reader import normalize_text


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


def test_sanitize_text_strips_control_chars_and_soft_hyphen():
    assert sanitize_text("\x07Bundes\u00adwehr\x07") == "Bundeswehr"
    assert sanitize_text("  Ab\u00adkürzungs\x07  \n") == "Abkürzungs"
    assert sanitize_text("\x07 \u00ad \x1f") == ""
    assert sanitize_text(None) == ""


def test_normalize_text_removes_control_chars():
    assert normalize_text("Bundes\u00adwehr\x07  übt.") == "Bundeswehr übt."


def test_sanitize_text_joins_soft_hyphen_across_linebreak():
    """\u00ad + перевод строки — это перенос слова: «Bundes\xad\namt» -> «Bundesamt»."""
    assert sanitize_text("Bundes\u00ad\namt") == "Bundesamt"
    assert sanitize_text("Be\u00ad\ndienstete") == "Bedienstete"
    assert sanitize_text("Bundes\u00ad \n amt") == "Bundesamt"
    assert normalize_text("Bundes\u00ad\namt") == "Bundesamt"
    assert normalize_text("Be\u00ad\ndienstete") == "Bedienstete"


def test_sanitize_text_strips_c1_zero_width_and_nbsp():
    """C1 (\x7f-\x9f) и zero-width (\u200b, \u200c, \u200d, \ufeff) вычищаются, \xa0 -> пробел."""
    assert sanitize_text("Absatz\u200bzeichen") == "Absatzzeichen"
    assert sanitize_text("\ufeffBundes\u200camt\u200d") == "Bundesamt"
    assert sanitize_text("Bundes\x85amt\x9f\x7f") == "Bundesamt"
    assert sanitize_text("Bundes\xa0amt") == "Bundes amt"
    assert sanitize_text("Bundes\u00a0\u00a0amt\xa0.") == "Bundes amt ."


def test_dehyphenate_german_joins_lowercase_linebreak():
    assert dehyphenate_german("die aus-\nländerrechtliche Regelung") == "die ausländerrechtliche Regelung"
    assert dehyphenate_german("Tat-\nverdächtige") == "Tatverdächtige"
    # юникодные дефисы переноса: U+2010 и U+2011
    assert dehyphenate_german("aus\u2010\nländerrechtliche") == "ausländerrechtliche"
    assert dehyphenate_german("aus\u2011\nländerrechtliche") == "ausländerrechtliche"


def test_dehyphenate_german_keeps_hyphen_before_uppercase():
    """Заглавная буква — составное слово, дефис сохраняется без пробела."""
    assert dehyphenate_german("IT-\nAbteilung") == "IT-Abteilung"
    assert dehyphenate_german("Cyber-\nWirtschaftskriminalität") == "Cyber-Wirtschaftskriminalität"
    assert dehyphenate_german("Übergangs-\nRegelung") == "Übergangs-Regelung"


def test_dehyphenate_german_keeps_ergaenzungsbindestrich():
    """Висячий дефис перед союзом/связкой — не перенос: «Ein- und Ausreise», не «Einund»."""
    assert dehyphenate_german("Ein-\nund Ausreise") == "Ein- und Ausreise"
    assert dehyphenate_german("Bundes-\nund Landesgesetze") == "Bundes- und Landesgesetze"
    assert dehyphenate_german("Schneid-\noder Stichwaffe") == "Schneid- oder Stichwaffe"
    assert dehyphenate_german("Bundes-\nbzw. Landesrecht") == "Bundes- bzw. Landesrecht"
    assert dehyphenate_german("Kapitel-\nsowie Anhang") == "Kapitel- sowie Anhang"
    assert dehyphenate_german("Text-\nUnd Anhang") == "Text- Und Anhang"  # case-insensitive
    # союз должен идти целым словом: «untergang» — обычный перенос
    assert dehyphenate_german("Wort-\nuntergang") == "Wortuntergang"
    assert dehyphenate_german("Wort-\nbisher") == "Wortbisher"


def test_dehyphenate_german_keeps_spaced_dashes():
    assert dehyphenate_german("Abschnitt – Unterabschnitt") == "Abschnitt – Unterabschnitt"
    assert dehyphenate_german("Abschnitt - Unterabschnitt") == "Abschnitt - Unterabschnitt"
    assert dehyphenate_german("Zeile -\nneue Zeile") == "Zeile -\nneue Zeile"
    assert dehyphenate_german("Text ohne Umbruch") == "Text ohne Umbruch"


def test_clean_lemma_pos_skips_empty_lemma():
    assert clean_lemma_pos("Bundes\u00adwehr", "NOUN") == ("Bundeswehr", "NOUN")
    assert clean_lemma_pos("\x07\u00ad", "NOUN") is None
    assert clean_lemma_pos("Wort", "") == ("Wort", "_")


def test_process_text_sanitizes_tokens(monkeypatch):
    class FakeNlp:
        def pipe(self, chunks):
            for _chunk in chunks:
                toks = [
                    SimpleNamespace(text="Bundes\u00adwehr", lemma_="Bundes\u00adwehr",
                                    pos_="NOUN", is_space=False),
                    SimpleNamespace(text="\x07", lemma_="\x07\u00ad", pos_="NOUN",
                                    is_space=False),
                ]
                yield SimpleNamespace(sents=[toks])

    monkeypatch.setattr(processor, "nlp", FakeNlp())
    res = processor.process_text("Bundeswehr")
    tokens = res["sentences"][0]["tokens"]
    assert tokens == [{"word": "Bundeswehr", "lemma": "Bundeswehr", "pos": "NOUN"}]


def test_process_text_restores_noun_capitalization(monkeypatch):
    """T2: лемма NOUN/PROPN получает заглавную букву; прочие POS не трогаются."""
    class FakeNlp:
        def pipe(self, chunks):
            for _chunk in chunks:
                toks = [
                    SimpleNamespace(text="Vollstreckungsbeamte",
                                    lemma_="vollstreckungsbeamter",
                                    pos_="NOUN", is_space=False),
                    SimpleNamespace(text="gut", lemma_="gut", pos_="ADJ",
                                    is_space=False),
                    SimpleNamespace(text="Die", lemma_="der", pos_="DET",
                                    is_space=False),
                ]
                yield SimpleNamespace(sents=[toks])

    monkeypatch.setattr(processor, "nlp", FakeNlp())
    res = processor.process_text("x")
    tokens = res["sentences"][0]["tokens"]
    by_word = {t["word"]: t for t in tokens}
    assert by_word["Vollstreckungsbeamte"]["lemma"] == "Vollstreckungsbeamter"
    assert by_word["gut"]["lemma"] == "gut"    # ADJ не трогаем
    assert by_word["Die"]["lemma"] == "der"    # DET не трогаем


def test_save_drops_bad_chars_and_empty_lemmas(db):
    doc = create_document(db, filename="bad.pdf", country="DE")
    nlp_data = {"sentences": [{
        "sent_id": 0,
        "tokens": [
            {"word": "Bundes\u00adwehr", "lemma": "Bundes\u00adwehr\x07", "pos": "NOUN"},
            {"word": "\x07", "lemma": "\x07", "pos": "NOUN"},
            {"word": "\u00ad", "lemma": "\u00ad", "pos": "ADJ"},
        ],
    }]}
    save_nlp_data_to_db(db, doc.id, nlp_data)

    lemmas = [t.lemma for t in db.query(Token).all()]
    assert lemmas == ["Bundeswehr"]
    assert db.query(LexicalIndex).count() == 1
    assert db.query(LexicalIndex).first().word_form == "Bundeswehr"


def test_repeated_save_does_not_raise_unique_violation(db):
    """Повторная (и параллельная) загрузка того же текста не роняет импорт."""
    nlp_data = {"sentences": [{
        "sent_id": 0,
        "tokens": [
            {"word": "Die", "lemma": "der", "pos": "DET"},
            {"word": "Marille", "lemma": "Marille", "pos": "NOUN"},
            {"word": ".", "lemma": ".", "pos": "PUNCT"},
        ],
    }]}

    doc_a = create_document(db, filename="AT-01.pdf", country="AT")
    save_nlp_data_to_db(db, doc_a.id, nlp_data)
    token_ids_before = {
        (t.lemma, t.pos): t.id for t in db.query(Token).all()
    }

    # Вторая загрузка того же документа: (lemma, pos) уже заняты в tokens.
    doc_b = create_document(db, filename="AT-01.pdf", country="AT")
    save_nlp_data_to_db(db, doc_b.id, nlp_data)

    token_ids_after = {
        (t.lemma, t.pos): t.id for t in db.query(Token).all()
    }
    assert token_ids_after == token_ids_before  # дубликаты не созданы
    assert db.query(Token).count() == 2

    # Вхождения второго документа привязаны к существующим id из БД.
    rows = (
        db.query(LexicalIndex.token_id, Token.lemma, Token.pos)
        .join(Sentence, LexicalIndex.sentence_id == Sentence.id)
        .join(Token, LexicalIndex.token_id == Token.id)
        .filter(Sentence.document_id == doc_b.id)
        .all()
    )
    assert sorted((lemma, pos) for _token_id, lemma, pos in rows) == [
        ("Marille", "NOUN"),
        ("der", "DET"),
    ]
    assert all(
        token_id == token_ids_before[(lemma, pos)]
        for token_id, lemma, pos in rows
    )

    idx = get_document_index_from_db(db, doc_b.id)
    assert idx["Marille"] == [(0, 1)]


def test_processor_resolves_spacy_model_from_env_file(monkeypatch, tmp_path):
    """processor.py читает SPACY_MODEL из .env до импорта модели (порядок импортов не важен)."""
    saved = os.environ.pop("SPACY_MODEL", None)
    env_file = tmp_path / ".env"
    env_file.write_text("SPACY_MODEL=de_core_news_custom\n", encoding="utf-8")
    monkeypatch.setattr(processor, "_ENV_PATH", env_file)
    try:
        assert processor._resolve_model_name() == "de_core_news_custom"
    finally:
        os.environ.pop("SPACY_MODEL", None)
        if saved is not None:
            os.environ["SPACY_MODEL"] = saved

    # Без .env и без переменной окружения — прежний дефолт
    monkeypatch.setattr(processor, "_ENV_PATH", tmp_path / "missing.env")
    os.environ.pop("SPACY_MODEL", None)
    try:
        assert processor._resolve_model_name() == "de_core_news_sm"
    finally:
        if saved is not None:
            os.environ["SPACY_MODEL"] = saved
