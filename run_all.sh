#!/usr/bin/env bash
set -e

echo "=== 1. Проверяем наличие .env ==="
if [ ! -f .env ]; then
    echo "DATABASE_URL=sqlite:///./lingva.db" > .env
    echo "Создан файл .env с SQLite по умолчанию."
fi

echo "=== 2. Применяем миграции БД ==="
alembic upgrade head

echo "=== 3. Заполняем начальные словари (seed) ==="
./venv/bin/python src/db/seed_dictionary.py || true

echo "=== 4. Запускаем FastAPI (в фоне) ==="
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 &
API_PID=$!

echo "=== 5. Запускаем Streamlit UI ==="
streamlit run src/ui/app.py --server.port 8501 &
UI_PID=$!

echo "----------------------------------------"
echo " FastAPI запущен на http://localhost:8000"
echo " Streamlit UI запущен на http://localhost:8501"
echo " Нажмите Ctrl+C для остановки всех служб."
echo "----------------------------------------"

trap "kill $API_PID $UI_PID 2>/dev/null" EXIT
wait
