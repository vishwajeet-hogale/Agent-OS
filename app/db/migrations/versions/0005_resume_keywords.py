"""resume_chunks.tsv: full-text (keyword) index next to the pgvector one, for hybrid search

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-22
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import TSVECTOR

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "resume_chunks",
        sa.Column("tsv", TSVECTOR, sa.Computed("to_tsvector('english', text)", persisted=True)),
    )
    op.create_index("ix_resume_chunks_tsv", "resume_chunks", ["tsv"], postgresql_using="gin")


def downgrade() -> None:
    op.drop_index("ix_resume_chunks_tsv", table_name="resume_chunks")
    op.drop_column("resume_chunks", "tsv")
