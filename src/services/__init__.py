"""Пакет сервисов: process_and_store_document живёт в document_service.

Здесь только реэкспорт (без копипасты), чтобы старые импорты
`from src.services import process_and_store_document` продолжали работать.
"""

from src.services.document_service import process_and_store_document

__all__ = ["process_and_store_document"]
