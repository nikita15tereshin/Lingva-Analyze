"""Fix false CH mapping fedpol -> Verfassungsschutz in lexical_pairs

В Швейцарии аналог немецкого Verfassungsschutz — Nachrichtendienst des Bundes
(NDB), а fedpol — федеральное полицейское ведомство (Bundesamt für Polizei).
Старая пара 'Ведомство безопасности' давала в glossary.py
fedpol -> CH with meaning 'Verfassungsschutz', что лингвистически неверно.

Revision ID: f1a2b3c4d5e6
Revises: e7c4a9b2d5f1
Create Date: 2026-12-24

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'f1a2b3c4d5e6'
down_revision: Union[str, Sequence[str], None] = 'e7c4a9b2d5f1'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_CONCEPT = "Ведомство безопасности"
_OLD_CH = "fedpol"
_NEW_CH = "Nachrichtendienst des Bundes"


def upgrade() -> None:
    op.execute(
        sa.text(
            "UPDATE lexical_pairs SET ch_word = :new_ch "
            "WHERE concept = :concept AND lower(ch_word) = lower(:old_ch)"
        ).bindparams(new_ch=_NEW_CH, concept=_CONCEPT, old_ch=_OLD_CH)
    )


def downgrade() -> None:
    op.execute(
        sa.text(
            "UPDATE lexical_pairs SET ch_word = :old_ch "
            "WHERE concept = :concept AND lower(ch_word) = lower(:new_ch)"
        ).bindparams(old_ch=_OLD_CH, concept=_CONCEPT, new_ch=_NEW_CH)
    )
