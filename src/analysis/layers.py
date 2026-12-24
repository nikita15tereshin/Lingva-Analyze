"""Слои регионализмов/реалий (T5): не смешивать бытовую лексику, правовые
реалии и ведомственные термины отчётов.

Три слоя (LAYERS):
- lexical_regionalism — лексический регионализм (тевтонизм/гельветизм/австрицизм);
- legal_institution   — правовая/институциональная реалия (кодексы, ведомства,
  §/Art., административное деление);
- departmental_term   — ведомственный термин или метрика отчёта (НЕ засчитывается
  в счётчик регионализмов, чтобы не завышать его).

Классификация детерминированная (эвристики по лемме и немецкому значению). Она
не заменяет экспертную разметку, но отделяет ведомственные метрики и правовые
реалии от бытовой региональной лексики.
"""

import re

LAYER_LEXICAL = "lexical_regionalism"
LAYER_LEGAL = "legal_institution"
LAYER_DEPARTMENTAL = "departmental_term"

LAYERS = (LAYER_LEXICAL, LAYER_LEGAL, LAYER_DEPARTMENTAL)

# Правовые/институциональные маркеры (кодексы, ведомства, конституция, §/Art.).
_LEGAL_RE = re.compile(
    r"(gesetz|verordnung|ministerium|behörde|bundes|verfassung|"
    r"strafgesetz|asylgesetz|aufenthaltsgesetz|§|\bart\.)",
    re.IGNORECASE,
)
# Ведомственные метрики/термины отчёта (статистические показатели, категории дел).
_DEPARTMENTAL_RE = re.compile(
    r"(quote|häufigkeitszahl|fallzahl|belastungszahl|statistik|delikt|"
    r"ausgangsstatistik|erfassung)",
    re.IGNORECASE,
)


def _looks_like_abbreviation(lemma: str) -> bool:
    """Аббревиатура вида AIG/BetmG/PVB: >=2 заглавных, без пробелов, короткая."""
    text = (lemma or "").strip()
    if not text or " " in text or len(text) > 8:
        return False
    return sum(1 for ch in text if ch.isupper()) >= 2


def classify_regional_layer(lemma: str, meaning: str = "", country: str = "") -> str:
    """Определить слой регионализма/реалии по лемме и немецкому значению.

    Порядок: аббревиатура/правовой маркер -> legal_institution; метрика отчёта ->
    departmental_term; иначе lexical_regionalism. Параметр country на слой не
    влияет: региональная принадлежность хранится отдельно и не смешивается с
    типом реалии.
    """
    lemma_text = (lemma or "").strip()
    text = f"{lemma_text} {meaning or ''}".strip()
    if not text:
        return LAYER_LEXICAL
    if _looks_like_abbreviation(lemma_text) or _LEGAL_RE.search(text):
        return LAYER_LEGAL
    if _DEPARTMENTAL_RE.search(text):
        return LAYER_DEPARTMENTAL
    return LAYER_LEXICAL
