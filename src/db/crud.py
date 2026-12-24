from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from src.db.models import Document, Sentence, Token, LexicalIndex
from src.nlp.sanitize import clean_lemma_pos, sanitize_text

# Размер батча для чтения/вставки токенов (не упираемся в лимит параметров).
TOKEN_BATCH_SIZE = 500

# Допустимые страны документа: совпадает с CHECK-ограничением ck_documents_country
# (см. src/db/models.py) и валидацией API (src/api/main.py:VALID_COUNTRIES).
VALID_DOCUMENT_COUNTRIES = ("DE", "AT", "CH")

# Сентинел «поле не передано» для частичного обновления метаданных.
_UNSET = object()


def _token_upsert_stmt(db: Session, values: list[dict]):
    """INSERT ... ON CONFLICT (lemma, pos) DO NOTHING.

    Ключ uq_tokens_lemma_pos может быть уже занят: повторный клик по загрузке
    или параллельная обработка того же документа не должны ронять импорт
    через UniqueViolation. Для PostgreSQL/SQLite используется диалектный
    on_conflict_do_nothing, для прочих диалектов — обычный insert
    (в проекте БД — PostgreSQL, см. src/dictionaries/validator.py).
    """
    dialect = db.get_bind().dialect.name
    if dialect == "postgresql":
        stmt = pg_insert(Token.__table__).values(values)
        return stmt.on_conflict_do_nothing(index_elements=["lemma", "pos"])
    if dialect == "sqlite":
        stmt = sqlite_insert(Token.__table__).values(values)
        return stmt.on_conflict_do_nothing(index_elements=["lemma", "pos"])
    return Token.__table__.insert().values(values)


def _load_token_ids(db: Session, lemmas: set[str]) -> dict[tuple[str, str], int]:
    """Читает id существующих токенов по леммам (батчами)."""
    cache: dict[tuple[str, str], int] = {}
    lemma_list = sorted(lemmas)
    for i in range(0, len(lemma_list), TOKEN_BATCH_SIZE):
        batch = lemma_list[i:i + TOKEN_BATCH_SIZE]
        for tok in db.query(Token).filter(Token.lemma.in_(batch)).all():
            cache[(tok.lemma, tok.pos)] = tok.id
    return cache


def create_document(
    db: Session,
    filename: str,
    language: str = "de",
    external_code: str | None = None,
    country: str | None = None,
    doc_type: str | None = None,
    title: str | None = None,
    year: int | None = None,
) -> Document:
    """Создает запись о новом документе в БД (код DE-01/AT-02 и страна — опционально)."""
    db_doc = Document(
        filename=filename,
        language=language,
        external_code=external_code,
        country=country,
        doc_type=doc_type,
        title=title,
        year=year,
    )
    db.add(db_doc)
    db.commit()
    db.refresh(db_doc)
    return db_doc


def normalize_document_country(country: str | None) -> str | None:
    """Нормализует страну документа к 'DE'/'AT'/'CH' либо к None (не указана).

    Пустая строка/None очищают значение. Недопустимая страна — ValueError,
    чтобы не ловить DataError/IntegrityError на CHECK-ограничении схемы.
    """
    clean = (country or "").strip().upper() or None
    if clean is not None and clean not in VALID_DOCUMENT_COUNTRIES:
        raise ValueError(
            f"Страна должна быть одной из {list(VALID_DOCUMENT_COUNTRIES)}, получено: {country!r}"
        )
    return clean


def update_document_metadata(
    db: Session,
    doc_id: int,
    country=_UNSET,
    external_code=_UNSET,
    doc_type=_UNSET,
) -> Document | None:
    """Обновляет метаданные документа (страна, код, тип) в одной транзакции.

    Поля, которые не переданы (сентинел _UNSET), не меняются. Пустая строка
    или None очищают значение. Возвращает обновлённый Document или None,
    если документа нет. При IntegrityError (например, занятый external_code)
    транзакция откатывается и исключение пробрасывается вызывающему коду.
    """
    doc = db.get(Document, doc_id)
    if doc is None:
        return None

    if country is not _UNSET:
        doc.country = normalize_document_country(country)
    if external_code is not _UNSET:
        doc.external_code = (external_code or "").strip() or None
    if doc_type is not _UNSET:
        doc.doc_type = (doc_type or "").strip() or None

    try:
        db.commit()
    except Exception:
        db.rollback()
        raise
    db.refresh(doc)
    return doc


def save_nlp_data_to_db(db: Session, doc_id: int, nlp_data: dict):
    """
    Сохраняет предложения и лексический индекс пакетно (для больших документов).

    Позиция считается по реальным словам (PUNCT/SPACE не индексируются), заодно
    фиксируется точная словоформа (word_form) — без нее невозможен поиск
    по суффиксам (P9) и подсветка найденного слова в предложении.
    """
    sentences_data = nlp_data.get("sentences", [])
    if not sentences_data:
        return

    # 1. Собираем уникальные (lemma, pos) и пакетно синхронизируем таблицу tokens.
    #    Леммы санируются (управляющие символы/мягкий перенос из PDF), пустые
    #    после очистки строки в tokens не отправляются.
    needed_keys: set[tuple[str, str]] = set()
    for sent_data in sentences_data:
        for token_data in sent_data["tokens"]:
            if token_data["pos"] in ("PUNCT", "SPACE"):
                continue
            key = clean_lemma_pos(token_data["lemma"], token_data["pos"])
            if key is not None:
                needed_keys.add(key)

    token_cache: dict[tuple[str, str], int] = _load_token_ids(
        db, {lemma for lemma, _ in needed_keys}
    )

    missing_keys = sorted(key for key in needed_keys if key not in token_cache)
    for i in range(0, len(missing_keys), TOKEN_BATCH_SIZE):
        batch = missing_keys[i:i + TOKEN_BATCH_SIZE]
        db.execute(_token_upsert_stmt(
            db, [{"lemma": lemma, "pos": pos} for lemma, pos in batch]
        ))
    if missing_keys:
        # Добираем id из БД: строки могли вставить параллельные загрузки,
        # тогда ON CONFLICT DO NOTHING ничего не вернул, а id уже есть.
        token_cache.update(_load_token_ids(
            db, {lemma for lemma, _ in missing_keys}
        ))

    # 2. Пакетно вставляем предложения одним flush
    db_sentences = [
        Sentence(
            document_id=doc_id,
            sentence_number=sent_data["sent_id"],
            text=" ".join(sanitize_text(t["word"]) for t in sent_data["tokens"]),
            page=sent_data.get("page"),
        )
        for sent_data in sentences_data
    ]
    db.add_all(db_sentences)
    db.flush()

    # 3. Пакетно вставляем лексический индекс
    index_mappings: list[dict] = []
    for db_sent, sent_data in zip(db_sentences, sentences_data):
        word_position = 0
        for token_data in sent_data["tokens"]:
            pos_tag = token_data["pos"]
            if pos_tag in ("PUNCT", "SPACE"):
                continue
            key = clean_lemma_pos(token_data["lemma"], pos_tag)
            token_id = token_cache.get(key) if key is not None else None
            if token_id is None:
                continue  # пустая после очистки лемма или id не найден в БД
            index_mappings.append({
                "token_id": token_id,
                "sentence_id": db_sent.id,
                "position": word_position,
                "word_form": sanitize_text(token_data["word"]) or key[0],
            })
            word_position += 1

    for i in range(0, len(index_mappings), 5000):
        db.bulk_insert_mappings(LexicalIndex, index_mappings[i:i + 5000])

    db.commit()

def get_document_index_from_db(db: Session, doc_id: int) -> dict:
    """
    Восстанавливает лексический индекс документа из БД.
    Формат: {lemma: [(sent_num, position), ...]}
    """
    index_dict = {}

    occurrences = (
        db.query(LexicalIndex.position, Token.lemma, Sentence.sentence_number)
        .join(Token, LexicalIndex.token_id == Token.id)
        .join(Sentence, LexicalIndex.sentence_id == Sentence.id)
        .filter(Sentence.document_id == doc_id)
        .all()
    )

    for position, lemma, sent_num in occurrences:
        index_dict.setdefault(lemma, []).append((sent_num, position))

    return index_dict


def get_frequency_table(db: Session, doc_id: int) -> list[dict]:
    """Частотный словарь лемм документа (количественный показатель, пункт 4.1)."""
    rows = (
        db.query(Token.lemma, Token.pos, LexicalIndex.position)
        .join(LexicalIndex, LexicalIndex.token_id == Token.id)
        .join(Sentence, LexicalIndex.sentence_id == Sentence.id)
        .filter(Sentence.document_id == doc_id)
        .all()
    )

    counts: dict[tuple[str, str], int] = {}
    for lemma, pos, _ in rows:
        counts[(lemma, pos)] = counts.get((lemma, pos), 0) + 1

    return [
        {"lemma": lemma, "pos": pos, "count": count}
        for (lemma, pos), count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
