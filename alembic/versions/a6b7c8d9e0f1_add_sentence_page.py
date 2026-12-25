"""Add sentences.page (PDF page number for evidence binding, T6)

Revision ID: a6b7c8d9e0f1
Revises: f1a2b3c4d5e6
Create Date: 2026-12-24

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a6b7c8d9e0f1'
down_revision: Union[str, Sequence[str], None] = 'f1a2b3c4d5e6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('sentences', sa.Column('page', sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column('sentences', 'page')
