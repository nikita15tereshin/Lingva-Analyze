# Lingva-Analyze Frontend (Vue 3 + Vite + TypeScript)

Каркас SPA (Этап 0 roadmap v1.1). Legacy Streamlit-UI (`src/ui/app.py`) остаётся
рабочим до Этапа 4.

## Запуск

```bash
npm install
npm run dev        # http://localhost:5173, proxy '/api' -> http://localhost:8000
```

Бэкенд должен быть запущен: `uvicorn src.api.main:app --reload`.

## Типы API

FastAPI отдаёт `/openapi.json`; типы для эндпоинтов генерируются командой:

```bash
npm run gen:api    # -> src/api/schema.d.ts
```

## Структура

- `src/api/client.ts` — axios-инстансы (`api`, `apiV1`, timeout 120s);
- `src/api/types.ts` — базовые DTO v1 (`DocumentDto`, `ComparePayload`, ...);
- `src/stores/` — Pinia-сторы;
- `src/router/` — vue-router;
- `src/layouts/AppLayout.vue` — оболочка приложения;
- `src/views/` — экраны (заглушки на Этапе 0).

## Стек

Vue 3, Vite, TypeScript, Tailwind CSS v4 (`@tailwindcss/vite`), vue-router,
Pinia, axios, openapi-typescript.

