"""chat_memory: long-term memory of chat turns and session summaries (full text + pgvector)

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-22
"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR

from app.config import get_settings

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    dim = get_settings().embeddings.profile.dim
    op.create_table(
        "chat_memory",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("kind", sa.String(16), nullable=False, index=True),
        sa.Column("thread_id", sa.String(64), nullable=False, index=True),
        sa.Column("run_id", sa.String(64), unique=True),
        sa.Column("intents", JSONB),
        sa.Column("user_text", sa.Text),
        sa.Column("assistant_text", sa.Text),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("turns", sa.Integer),
        sa.Column(
            "tsv",
            TSVECTOR,
            sa.Computed("to_tsvector('english', content)", persisted=True),
        ),
        sa.Column("embedding", Vector(dim), nullable=True),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", TS, nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_chat_memory_tsv", "chat_memory", ["tsv"], postgresql_using="gin")
    # one summary row per session
    op.create_index(
        "ux_chat_memory_session",
        "chat_memory",
        ["thread_id"],
        unique=True,
        postgresql_where=sa.text("kind = 'session'"),
    )
    # the ivfflat index is built by the store once embedded rows exist (lists sized from rows)


def downgrade() -> None:
    op.drop_table("chat_memory")
