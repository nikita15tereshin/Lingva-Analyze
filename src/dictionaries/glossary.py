"""Единый хелпер чтения подтверждённых словарей (case-insensitive).

Источники (в порядке приоритета, первый победивший ключ не перезаписывается):
1) RegionalWord     — рабочий словарь региональной лексики (seed + approve);
2) DictionaryEntry  — staging-таблица, только строки со статусом "approved";
3) LexicalPair      — справочник лексических замен (члены пары AT/CH).

Ключ словаря — термин в нижнем регистре, значение:
    {"lemma": <оригинал>, "region": "AT" | "CH", "meaning": <немецкий эквивалент>,
     "source": "regional_word" | "dictionary_entry" | "lexical_pair"}

`meaning` — всегда немецкий эквивалент (Topfen -> Quark, Marille -> Aprikose),
а не перевод: именно он сверяется с леммами второго документа при сравнении.
В словарь попадают только региональные регионы (AT/CH), поэтому P5/P6 не
срабатывает на общеупотребительную немецкую лексику.
"""

from sqlalchemy.orm import Session

from src.db.models import DictionaryEntry, LexicalPair, RegionalWord

REGIONAL_REGIONS = ("AT", "CH")


def norm_term(term: str | None) -> str:
    """Ключ словаря: термин без краевых пробелов в нижнем регистре."""
    return (term or "").strip().lower()


def _put(
    lookup: dict[str, dict],
    term: str | None,
    region: str | None,
    meaning: str | None,
    source: str,
) -> None:
    key = norm_term(term)
    region_code = (region or "").strip().upper()
    if not key or region_code not in REGIONAL_REGIONS or key in lookup:
        return
    lookup[key] = {
        "lemma": (term or "").strip(),
        "region": region_code,
        "meaning": (meaning or "").strip(),
        "source": source,
    }


def load_approved_dictionary(db: Session) -> dict[str, dict]:
    """Подтверждённый словарь: {term_lower: {lemma, region, meaning, source}}."""
    lookup: dict[str, dict] = {}
    for row in db.query(RegionalWord).all():
        _put(lookup, row.lemma, row.region, row.standard_de, "regional_word")
    for row in db.query(DictionaryEntry).filter(DictionaryEntry.status == "approved").all():
        _put(lookup, row.term, row.region, row.definition, "dictionary_entry")
    for pair in db.query(LexicalPair).all():
        # Члены пары попадают в словарь регионализмов только если это реально
        # региональный вариант. Вырожденные пары (AT/CH-член совпадает с DE-словом
        # или AT == CH) не дают регионализма: иначе общенемецкое слово
        # (например, Verfassungsschutz или Bier) помечается регионом AT/CH.
        de_key = norm_term(pair.de_word)
        at_key = norm_term(pair.at_word)
        ch_key = norm_term(pair.ch_word)
        ambiguous = bool(at_key and ch_key and at_key == ch_key)
        if at_key and at_key != de_key and not ambiguous:
            _put(lookup, pair.at_word, "AT", pair.de_word, "lexical_pair")
        if ch_key and ch_key != de_key and not ambiguous:
            _put(lookup, pair.ch_word, "CH", pair.de_word, "lexical_pair")
    return lookup
