from sqlalchemy.orm import Session
from src.dictionaries.glossary import load_approved_dictionary, norm_term

def classify_unique_words(db: Session, unique_words: list) -> dict:
    """
    Принимает список лемм и сверяет их с подтверждённым словарём в БД
    (RegionalWord + approved DictionaryEntry + LexicalPair, case-insensitive).
    Возвращает словарь с разбиением по регионам и стандартам.
    """
    result = {
        "AT_matches": [],  # Найденные австрицизмы (с метаданными)
        "CH_matches": [],  # Найденные гельветизмы (с метаданными)
        "unknown": []      # Обычный шум или новые слова
    }

    if not unique_words:
        return result

    dict_lookup = load_approved_dictionary(db)

    # Распределяем слова по корзинам
    for word in unique_words:
        word_info = dict_lookup.get(norm_term(word))

        if word_info:
            match_data = {
                "lemma": word,
                "standard_de": word_info["meaning"]
            }

            if word_info["region"] == "AT":
                result["AT_matches"].append(match_data)
            elif word_info["region"] == "CH":
                result["CH_matches"].append(match_data)
        else:
            # Неизвестные слова можно оставлять просто строками
            result["unknown"].append(word)

    return result