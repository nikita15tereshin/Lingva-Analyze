# Lingva Analyze

- Goal: compare German documents from DE, AT and CH.
- Core workflow: parse → tokenize → lemmatize → index → compare → analyze → export.
- Main features: lexical differences, regionalisms, semantic equivalents with different spellings.
- Keep regional classification separate from semantic equivalence.
- Preserve original word forms, lemmas and sentence context.
- Reuse existing modules and architecture.
- Stack: Python, FastAPI, Streamlit, SQLAlchemy, spaCy.
- Do not introduce new technologies or dependencies without approval.
- Prefer minimal changes; avoid unrelated refactoring.
- Prioritize linguistic accuracy and usable comparison results over infrastructure improvements.