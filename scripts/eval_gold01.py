#!/usr/bin/env python3
"""Честная сверка DE <-> CH с эталоном GOLD-01 (25 соответствий).

Без LLM скрипт измеряет ДЕТЕРМИНИРОВАННОЕ покрытие эталона слоями:
EXACT_MATCH, служебные слова/аббревиатуры, орфография, кандидаты (distinctive +
overflow). Строки «разные слова» (lexical/functional/conceptual/institutional)
детерминированно НЕ сопоставляются — они помечаются как «только кандидат» и
требуют LLM-контура (Discovery -> Grounding -> Verification).

Запуск:
  ./venv/bin/python scripts/eval_gold01.py                       # только детерминизм
  ./venv/bin/python scripts/eval_gold01.py --llm --fake-llm      # LLM smoke без сети
  ./venv/bin/python scripts/eval_gold01.py --llm                 # реальный LLM (нужен ключ)

Читает PDF (пути переопределяются --ch / --de):
  CH: /home/l33t/Загрузки/1116-2400.pdf
  DE: /home/l33t/Загрузки/IMK-Bericht.pdf
БД изолирована во временном SQLite.
"""

import argparse
import io
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(PROJECT_ROOT))

# (понятие, CH-лемма, DE-лемма, kind: exact | function | semantic)
BENCHMARK = [
    ("Подозреваемый", "beschuldigt", "tatverdächtiger", "semantic"),
    ("Потерпевший", "geschädigt", "opfer", "semantic"),
    ("Наркотики", "betmg", "rauschgiftdelikt", "semantic"),
    ("Миграц. право", "aig", "ausländerrechtlich", "semantic"),
    ("Раскрываемость", "aufklärung", "aufklärungsquot", "semantic"),
    ("Частота/нагрузка", "häufigkeitszahl", "häufigkeitszahl", "exact"),
    ("Кража в магазине", "ladendiebstahl", "ladendiebstahl", "exact"),
    ("Карманная кража", "taschendiebstahl", "taschendiebstahl", "exact"),
    ("Квартирная кража", "einschleichdiebstahl", "wohnungseinbruchdiebstahl", "semantic"),
    ("Угон авто", "fahrzeugdiebstahl", "kraftwag", "semantic"),
    ("Ущерб имуществу", "sachbeschädigung", "sachbeschädigung", "exact"),
    ("Мошенничество", "betrug", "betrug", "exact"),
    ("Вымогательство", "erpressung", "erpressung", "exact"),
    ("Угроза", "drohung", "bedrohung", "semantic"),
    ("Принуждение", "nötigung", "nötigung", "exact"),
    ("Оскорбление", "beschimpfung", "beleidigung", "semantic"),
    ("Отмывание денег", "geldwäscherei", "", "one_sided"),
    ("Скрытая преступность", "dunkelziffer", "dunkelfeld", "semantic"),
    ("Исход расследования", "ausgangsstatistik", "ausgangsstatistik", "exact"),
    ("Место совершения", "tatortprinzip", "handlungsort", "semantic"),
    ("Должностные лица", "behörde", "pvb", "semantic"),
    ("Население", "wohnbevölkerung", "bevölkerung", "semantic"),
    ("Иностранцы", "ausländer", "zuwanderer", "semantic"),
    ("Итого", "total", "insgesamt", "function"),
    ("Включая", "inkl.", "einschl", "function"),
]


def _lower(value):
    return (value or "").strip().lower()


def main() -> int:
    parser = argparse.ArgumentParser(description="Eval GOLD-01 (DE <-> CH).")
    parser.add_argument("--ch", default="/home/l33t/Загрузки/1116-2400.pdf")
    parser.add_argument("--de", default="/home/l33t/Загрузки/IMK-Bericht.pdf")
    parser.add_argument("--llm", action="store_true", help="прогнать LLM-контур")
    parser.add_argument("--fake-llm", action="store_true", help="fake-LLM (без сети)")
    args = parser.parse_args()

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from src.db.models import Base
    from src.query.compare import compare_documents
    from src.services.document_service import process_and_store_document

    tmp = Path(tempfile.mkdtemp(prefix="eval_gold01_"))
    engine = create_engine(f"sqlite:///{tmp}/eval.db")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        with open(args.ch, "rb") as f:
            ch_bytes = f.read()
        with open(args.de, "rb") as f:
            de_bytes = f.read()
        ch = process_and_store_document(
            db, io.BytesIO(ch_bytes), filename=Path(args.ch).name, country="CH")
        de = process_and_store_document(
            db, io.BytesIO(de_bytes), filename=Path(args.de).name, country="DE")
        res = compare_documents(db, ch.id, de.id)
    finally:
        db.close()

    sem = res["semantic_candidates"]
    exact = {_lower(it["lemma"]) for it in res["exact_matches"]}
    func = {_lower(it["lemma"]) for it in res["function_words"]}
    ortho = {(it["word_a"], it["word_b"]) for it in sem["orthographic"]}
    pool_ch = {_lower(it["lemma"]) for it in sem["distinctive_a"]} | \
              {_lower(it["lemma"]) for it in sem["distinctive_overflow_a"]}
    pool_de = {_lower(it["lemma"]) for it in sem["distinctive_b"]} | \
              {_lower(it["lemma"]) for it in sem["distinctive_overflow_b"]}

    print("=== слои (детерминированно) ===")
    print(f"exact_matches={len(exact)} orthographic={len(ortho)} "
          f"function_words={len(func)}")
    print(f"distinctive CH={len(sem['distinctive_a'])} DE={len(sem['distinctive_b'])} "
          f"| overflow CH={len(sem['distinctive_overflow_a'])} "
          f"DE={len(sem['distinctive_overflow_b'])}")
    print()

    print("=== эталон GOLD-01: детерминированное покрытие ===")
    print(f"{'понятие':20s} {'kind':10s} {'статус'}")
    recovered = 0
    candidate_only = 0
    one_sided = 0
    for concept, ch_key, de_key, kind in BENCHMARK:
        ch_k, de_k = _lower(ch_key), _lower(de_key)
        if kind == "exact":
            status = "EXACT" if ch_k == de_k and ch_k in exact else "НЕ найдено"
        elif kind == "function":
            status = "FUNCTION" if (ch_k in func or de_k in func) else "НЕ найдено"
        elif kind == "one_sided":
            status = "CH-only (реалия)" if (ch_k and ch_k in pool_ch) else "не виден"
        else:
            visible = bool(ch_k and ch_k in pool_ch) or bool(de_k and de_k in pool_de)
            status = "только кандидат" if visible else "не виден"
        if status in ("EXACT", "FUNCTION"):
            recovered += 1
        elif kind == "one_sided":
            one_sided += 1
        elif kind == "semantic":
            candidate_only += 1
        print(f"{concept:20s} {kind:10s} {status}")

    total_pairs = sum(1 for _c, _ch, _de, kind in BENCHMARK if kind != "one_sided")
    print()
    print(f"Детерминированно восстановлено пар: {recovered}/{total_pairs}")
    print(f"Односторонних реалий (CH-only): {one_sided}")
    print(f"Семантических пар (нужен LLM): {candidate_only}")

    if args.llm:
        from src.analysis.compare_llm import run_llm_compare
        from src.analysis.llm import complete_once

        if args.fake_llm:
            def _llm(prompt):
                if "terms_a:" in prompt:
                    return '{"pairs": [], "regionalisms": []}'
                return '{"items": []}'
        else:
            def _llm(prompt):
                return complete_once(prompt, temperature=0.0)

        db = Session()
        try:
            outcome = run_llm_compare(res, db=db, llm_call=_llm)
            print(f"[LLM] verified pairs={len(outcome['pairs'])} "
                  f"regionalisms={len(outcome['regionalisms'])}")
        except RuntimeError as exc:
            print(f"[LLM] не запущен: {exc}")
        finally:
            db.close()
    else:
        print("Для семантического сопоставления запустите с --llm (нужен ключ "
              "провайдера; --fake-llm — smoke без сети).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

