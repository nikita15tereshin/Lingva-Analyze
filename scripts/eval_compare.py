#!/usr/bin/env python3
"""
Standalone DE/AT evaluation script for Lingva-Analyze.
Measures real pipeline performance without data leakage.
"""

import io
import os
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.analysis.compare_llm import build_candidate_payload, verify_compare_candidates
from src.db.crud import get_document_index_from_db
from src.db.models import Base, LexicalIndex, RegionalWord, Sentence, Token
from src.query.compare import compare_documents
from src.services.document_service import process_and_store_document

# (expected_de_lemma, expected_at_lemma, de_sentence, at_sentence)
POSITIVE_CASES = [
    ("Januar", "Jänner", "Im Januar beginnt das neue Haushaltsjahr der Behörde.", "Im Jänner beginnt das neue Haushaltsjahr der Behörde."),
    ("Aprikose", "Marille", "Auf dem Markt kauften wir frische Aprikosen für den Kuchen.", "Auf dem Markt kauften wir frische Marillen für den Kuchen."),
    ("Tomate", "Paradeiser", "Für die Suppe schneiden wir reife Tomaten in kleine Würfel.", "Für die Suppe schneiden wir reife Paradeiser in kleine Würfel."),
    ("Kartoffel", "Erdapfel", "Der Landwirt liefert wöchentlich frische Kartoffeln an die Kantine.", "Der Landwirt liefert wöchentlich frische Erdäpfel an die Kantine."),
    ("Tüte", "Sackerl", "An der Kasse verzichtete der Kunde auf eine Tüte aus Plastik.", "An der Kasse verzichtete der Kunde auf ein Sackerl aus Plastik."),
    ("Brötchen", "Semmel", "Zum Frühstück gab es warme Brötchen mit Butter und Honig.", "Zum Frühstück gab es warme Semmeln mit Butter und Honig."),
    ("Sahne", "Obers", "Der Konditor schlägt die kalte Sahne für die Torte steif.", "Der Konditor schlägt das kalte Obers für die Torte steif."),
    ("Quark", "Topfen", "Das traditionelle Rezept verlangt frischen Quark und Rosinen.", "Das traditionelle Rezept verlangt frischen Topfen und Rosinen."),
    ("Krankenhaus", "Spital", "Nach dem Unfall wurde der Verletzte in mehrere Krankenhäuser verlegt.", "Nach dem Unfall wurde der Verletzte in mehrere Spitäler verlegt."),
    ("Abitur", "Matura", "Nach zwölf Schuljahren legen die Schüler ihr Abitur erfolgreich ab.", "Nach zwölf Schuljahren legen die Schüler ihre Matura erfolgreich ab."),
    ("Treppenhaus", "Stiegenhaus", "Die Hausverwaltung lässt beide Treppenhäuser im Herbst renovieren.", "Die Hausverwaltung lässt beide Stiegenhäuser im Herbst renovieren."),
    ("Kühlschrank", "Eiskasten", "Die Medikamente müssen dauerhaft im Kühlschrank gelagert werden.", "Die Medikamente müssen dauerhaft im Eiskasten gelagert werden."),
    ("Gehweg", "Gehsteig", "Bei starkem Schneefall müssen Anwohner den Gehweg früh räumen.", "Bei starkem Schneefall müssen Anwohner den Gehsteig früh räumen."),
    ("Metzger", "Fleischhauer", "Die Familie bestellt den Sonntagsbraten beim örtlichen Metzger.", "Die Familie bestellt den Sonntagsbraten beim örtlichen Fleischhauer."),
    ("Schornsteinfeger", "Rauchfangkehrer", "Einmal jährlich prüft der Schornsteinfeger alle Heizungsanlagen.", "Einmal jährlich prüft der Rauchfangkehrer alle Heizungsanlagen."),
    ("Kissen", "Polster", "Das Hotel tauscht regelmäßig alle Kissen in den Gästezimmern aus.", "Das Hotel tauscht regelmäßig alle Polster in den Gästezimmern aus."),
    ("Bundeswehr", "Bundesheer", "Bei schwerem Hochwasser leistet die Bundeswehr schnelle Katastrophenhilfe.", "Bei schwerem Hochwasser leistet das Bundesheer schnelle Katastrophenhilfe."),
    ("Polizeirevier", "Polizeiinspektion", "Die Zeugin erstattete ihre Anzeige direkt beim nächsten Polizeirevier.", "Die Zeugin erstattete ihre Anzeige direkt bei der nächsten Polizeiinspektion."),
    ("Grundgesetz", "Bundesverfassung", "Die Meinungsfreiheit ist ausdrücklich im Grundgesetz verankert.", "Die Meinungsfreiheit ist ausdrücklich in der Bundesverfassung verankert."),
    ("Bundestag", "Nationalrat", "Am Donnerstag debattierte der Bundestag über den neuen Gesetzentwurf.", "Am Donnerstag debattierte der Nationalrat über den neuen Gesetzentwurf."),
]

# Semantically close words that are NOT regional equivalents
HARD_NEGATIVE_CASES = [
    ("Haus", "Wohnung", "Die Familie sanierte das alte Haus am Stadtrand.", "Die Familie sanierte die alte Wohnung am Stadtrand."),
    ("Auto", "Fahrzeug", "Das geparkte Auto blockierte die schmale Einfahrt.", "Das geparkte Fahrzeug blockierte die schmale Einfahrt."),
    ("Polizei", "Behörde", "Die Polizei informierte die Bürger über die Sperrung.", "Die Behörde informierte die Bürger über die Sperrung."),
    ("Gesetz", "Verordnung", "Das neue Gesetz tritt ab dem nächsten Monat in Kraft.", "Die neue Verordnung tritt ab dem nächsten Monat in Kraft."),
    ("Schule", "Universität", "Die örtliche Schule erhielt zusätzliche Mittel für Digitalisierung.", "Die örtliche Universität erhielt zusätzliche Mittel für Digitalisierung."),
    ("Arzt", "Patient", "Der behandelnde Arzt erklärte den weiteren Ablauf genau.", "Der betroffene Patient erklärte den weiteren Ablauf genau."),
    ("Stadt", "Dorf", "Die wachsende Stadt plant eine neue Buslinie ins Zentrum.", "Das wachsende Dorf plant eine neue Buslinie ins Zentrum."),
    ("Brief", "Paket", "Der Zusteller brachte den eingeschriebenen Brief am Vormittag.", "Der Zusteller brachte das versicherte Paket am Vormittag."),
    ("Vertrag", "Rechnung", "Die Buchhaltung prüfte den unterschriebenen Vertrag noch einmal.", "Die Buchhaltung prüfte die eingegangene Rechnung noch einmal."),
    ("Richter", "Zeuge", "Der zuständige Richter befragte alle Beteiligten sehr gründlich.", "Der geladene Zeuge schilderte alle Beobachtungen sehr gründlich."),
]

SHARED_TEXT = (
    "Die jährliche Sitzung der Verwaltung befasste sich mit der aktuellen wirtschaftlichen Lage "
    "und den langfristigen Zielen der öffentlichen Infrastruktur. Alle Teilnehmer betonten die "
    "Bedeutung klarer Abläufe, transparenter Kommunikation und verlässlicher Berichte."
)


def seed_real_dictionary(engine, SessionFactory) -> int:
    import src.db.seed_dictionary as seed_mod

    seed_mod.engine = engine
    seed_mod.SessionLocal = SessionFactory
    seed_mod.seed_data()
    with SessionFactory() as check_db:
        return check_db.query(RegionalWord).count()


def inspect_doc_tokens(db, doc_id: int) -> list[tuple[str, str]]:
    rows = (
        db.query(LexicalIndex.word_form, Token.lemma)
        .join(Token, LexicalIndex.token_id == Token.id)
        .join(Sentence, LexicalIndex.sentence_id == Sentence.id)
        .filter(Sentence.document_id == doc_id)
        .all()
    )
    return [(wf, lem) for wf, lem in rows]


def check_embedder_status() -> str:
    try:
        import sentence_transformers  # noqa: F401
        return "sentence_transformers installed (check model weights / compare_documents flags)"
    except ImportError as exc:
        return f"sentence_transformers NOT installed ({exc})"


def main():
    start_time = time.time()
    with_llm = "--with-llm" in sys.argv

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    SessionFactory = sessionmaker(bind=engine)
    seeded_count = seed_real_dictionary(engine, SessionFactory)
    db = SessionFactory()

    seeded_at_lemmas = {
        r.lemma.lower()
        for r in db.query(RegionalWord).filter(RegionalWord.region == "AT").all()
    }

    doc_a_text = " ".join(
        [SHARED_TEXT]
        + [de_s for _, _, de_s, _ in POSITIVE_CASES]
        + [de_s for _, _, de_s, _ in HARD_NEGATIVE_CASES]
    )
    doc_b_text = " ".join(
        [SHARED_TEXT]
        + [at_s for _, _, _, at_s in POSITIVE_CASES]
        + [at_s for _, _, _, at_s in HARD_NEGATIVE_CASES]
    )

    doc_a = process_and_store_document(db, io.BytesIO(doc_a_text.encode("utf-8")), filename="DE.txt", country="DE")
    doc_b = process_and_store_document(db, io.BytesIO(doc_b_text.encode("utf-8")), filename="AT.txt", country="AT")

    res = compare_documents(db, doc_a.id, doc_b.id)
    payload = build_candidate_payload(res)

    llm_out = None
    if with_llm:
        llm_out = verify_compare_candidates(payload, limit=30)

    elapsed = time.time() - start_time

    idx_a = {k.lower() for k in get_document_index_from_db(db, doc_a.id)}
    idx_b = {k.lower() for k in get_document_index_from_db(db, doc_b.id)}
    tokens_a = inspect_doc_tokens(db, doc_a.id)
    tokens_b = inspect_doc_tokens(db, doc_b.id)

    raw_diff_a = idx_a - idx_b
    raw_diff_b = idx_b - idx_a

    reg_b_matched = {item["lemma"].lower() for item in res.get("unique_b_regional", [])}
    sem = res.get("semantic_candidates", {})
    sem_pairs = sem.get("llm_pool", []) + sem.get("orthographic", [])

    def extract_words(items) -> set[str]:
        found = set()
        if isinstance(items, dict):
            items = items.get("candidates", items.get("items", []))
        for item in items or []:
            if isinstance(item, dict):
                for key in ("lemma", "lemma_a", "lemma_b", "word", "word_a", "word_b", "a", "b"):
                    val = item.get(key)
                    if isinstance(val, str):
                        found.add(val.lower())
        return found

    sem_words = extract_words(sem_pairs)
    payload_words = extract_words(payload)

    in_seed = [(de, at) for de, at, _, _ in POSITIVE_CASES if at.lower() in seeded_at_lemmas]
    out_of_seed = [(de, at) for de, at, _, _ in POSITIVE_CASES if at.lower() not in seeded_at_lemmas]

    s1_ok, s2_ok, dict_ok, payload_both_ok = 0, 0, 0, 0
    mangled = []

    for de, at, _, _ in POSITIVE_CASES:
        de_l, at_l = de.lower(), at.lower()
        de_in_a = de_l in idx_a
        at_in_b = at_l in idx_b
        if de_in_a and at_in_b:
            s1_ok += 1
        else:
            if not de_in_a:
                actual = [(wf, l) for wf, l in tokens_a if de_l[:5] in wf.lower()]
                mangled.append(f"DE expected '{de}' -> spaCy got {actual}")
            if not at_in_b:
                actual = [(wf, l) for wf, l in tokens_b if at_l[:5] in wf.lower()]
                mangled.append(f"AT expected '{at}' -> spaCy got {actual}")

        if de_l in raw_diff_a and at_l in raw_diff_b:
            s2_ok += 1
        if at_l in reg_b_matched:
            dict_ok += 1
        if de_l in payload_words and at_l in payload_words:
            payload_both_ok += 1

    hn_in_payload = [
        (a, b) for a, b, _, _ in HARD_NEGATIVE_CASES
        if a.lower() in payload_words or b.lower() in payload_words
    ]
    hn_in_sem = [
        (a, b) for a, b, _, _ in HARD_NEGATIVE_CASES
        if a.lower() in sem_words and b.lower() in sem_words
    ]

    print("=" * 68)
    print("REAL DE vs. AT BENCHMARK (NO DATA LEAKAGE)")
    print("=" * 68)
    print(f"Execution time      : {elapsed:.2f}s")
    print(f"Seeded RegionalWord : {seeded_count} rows total (AT in seed: {len(in_seed)}/20, out-of-seed: {len(out_of_seed)}/20)")
    print(f"Embedder available  : {sem.get('embedder_available')} | {check_embedder_status()}")
    print(f"compare_documents() : keys = {list(res.keys())}")
    print(f"semantic_candidates : total_unique={sem.get('total_unique')}, llm_budget={sem.get('llm_budget')}, "
          f"ortho={len(sem.get('orthographic', []))}, llm_pool={len(sem.get('llm_pool', []))}, "
          f"deferred={len(sem.get('deferred_pool', []))}")
    print(f"build_candidate_payload(): type={type(payload).__name__}, len={len(payload) if hasattr(payload, '__len__') else 'N/A'}")
    if isinstance(payload, list) and payload:
        print(f"  payload[:3] = {payload[:3]}")
    elif isinstance(payload, dict):
        print(f"  payload keys = {list(payload.keys())}")

    print("\n--- FUNNEL METRICS (20 Positive Pairs, 10 Hard Negatives) ---")
    print(f"Stage 1 (Exact spaCy lemma in both docs) : {s1_ok}/20")
    print(f"Stage 2 (Both lemmas in raw unique diff) : {s2_ok}/20")
    print(f"Stage 3a (Matched real RegionalWord AT)  : {dict_ok}/20 (out of {len(in_seed)} present in seed)")
    print(f"Stage 3b (Both DE & AT in LLM payload)   : {payload_both_ok}/20")
    print(f"Hard-Negatives in LLM payload (either)   : {len(hn_in_payload)}/10 -> {hn_in_payload}")
    print(f"Hard-Negatives paired in semantic pool   : {len(hn_in_sem)}/10 -> {hn_in_sem}")

    print("\n--- MANGLING BY spaCy (de_core_news_sm) ---")
    if mangled:
        for line in mangled:
            print(f"  ! {line}")
    else:
        print("  None")

    if with_llm:
        print("\n--- LLM VERIFICATION OUTPUT ---")
        print(llm_out)

    print("=" * 68)
    db.close()


if __name__ == "__main__":
    main()