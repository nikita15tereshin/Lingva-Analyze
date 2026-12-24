"""Разовая чистка БД от последствий битого импорта PDF.

Что делает (одна транзакция, PostgreSQL из .env, без psql):
1. Удаляет незавершённые импорты — документы без предложений (например,
   битые загрузки 1116-2400.pdf и IMK-Bericht.pdf): они висят в списке
   документов с нулевым индексом. Вместе с ними чистятся зависимые
   hits/sentences/lexical_index.
2. Удаляет строки tokens с управляющими символами и мягким переносом
   [\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f\\x7f\\u00ad], предварительно сняв
   зависящие записи lexical_index (FK token_id).
3. Печатает счётчики до/после и проверяет, что remaining_bad_tokens == 0.

Скрипт идемпотентен: повторный запуск на чистой БД ничего не удаляет.

Запуск: ./venv/bin/python scripts/cleanup_bad_tokens.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import text

from src.db.session import engine  # автозагрузка .env и DATABASE_URL

BAD_CHARS_PATTERN = r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad]"

_COUNTERS_SQL = {
    "documents": "SELECT count(*) FROM documents",
    "sentences": "SELECT count(*) FROM sentences",
    "tokens": "SELECT count(*) FROM tokens",
    "lexical_index": "SELECT count(*) FROM lexical_index",
    "bad_tokens": (
        "SELECT count(*) FROM tokens "
        "WHERE lemma ~ :pat OR pos ~ :pat"
    ),
}


def collect_counters(conn) -> dict[str, int]:
    counters = {}
    for name, sql in _COUNTERS_SQL.items():
        params = {"pat": BAD_CHARS_PATTERN} if "pat" in sql else {}
        counters[name] = conn.execute(text(sql), params).scalar() or 0
    return counters


def main() -> int:
    with engine.begin() as conn:
        before = collect_counters(conn)
        print("До очистки:", before)

        # 1. Незавершённые импорты — документы без предложений
        #    (битые загрузки вроде 1116-2400.pdf / IMK-Bericht.pdf).
        unfinished = [
            (row[0], row[1])
            for row in conn.execute(text(
                "SELECT d.id, d.filename FROM documents d "
                "WHERE NOT EXISTS (SELECT 1 FROM sentences s WHERE s.document_id = d.id) "
                "ORDER BY d.id"
            ))
        ]
        unfinished_ids = [doc_id for doc_id, _ in unfinished]
        if unfinished:
            print("Незавершённые импорты:", ", ".join(
                f"{doc_id}: {filename}" for doc_id, filename in unfinished
            ))
        docs_sentences = hits_deleted = occ_deleted = sentences_deleted = 0
        if unfinished_ids:
            ids = tuple(unfinished_ids)
            # hits ссылаются на документ и предложения (sentence_id — SET NULL,
            # но снимаем явно, чтобы не оставлять висячих строк отчёта).
            hits_deleted = conn.execute(text(
                "DELETE FROM hits WHERE document_id = ANY(:ids) "
                "   OR sentence_id IN (SELECT id FROM sentences WHERE document_id = ANY(:ids))"
            ), {"ids": list(ids)}).rowcount or 0
            occ_deleted = conn.execute(text(
                "DELETE FROM lexical_index "
                "WHERE sentence_id IN (SELECT id FROM sentences WHERE document_id = ANY(:ids))"
            ), {"ids": list(ids)}).rowcount or 0
            sentences_deleted = conn.execute(text(
                "DELETE FROM sentences WHERE document_id = ANY(:ids)"
            ), {"ids": list(ids)}).rowcount or 0
            docs_sentences = conn.execute(text(
                "DELETE FROM documents WHERE id = ANY(:ids)"
            ), {"ids": list(ids)}).rowcount or 0

        # 2. Токены с управляющими символами / мягким переносом + их вхождения.
        bad_occ_deleted = conn.execute(text(
            "DELETE FROM lexical_index WHERE token_id IN ("
            "  SELECT id FROM tokens WHERE lemma ~ :pat OR pos ~ :pat)"
        ), {"pat": BAD_CHARS_PATTERN}).rowcount or 0
        bad_tokens_deleted = conn.execute(text(
            "DELETE FROM tokens WHERE lemma ~ :pat OR pos ~ :pat"
        ), {"pat": BAD_CHARS_PATTERN}).rowcount or 0

        after = collect_counters(conn)

    print(
        "Удалено: documents={} sentences={} lexical_index={} hits={}".format(
            docs_sentences, sentences_deleted, occ_deleted, hits_deleted
        )
    )
    print(
        "Удалено: bad_tokens={} (их вхождений в lexical_index={})".format(
            bad_tokens_deleted, bad_occ_deleted
        )
    )
    print("После очистки:", after)
    print("remaining_bad_tokens =", after["bad_tokens"])
    return 0 if after["bad_tokens"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
