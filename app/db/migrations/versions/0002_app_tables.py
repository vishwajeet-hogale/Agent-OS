"""contacts, outreach, resumes (pgvector), interviews, approvals, idempotency

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-22
"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB

from app.config import get_settings

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    dim = get_settings().embeddings.profile.dim
    op.create_table(
        "contacts",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("first_name", sa.String(100)),
        sa.Column("last_name", sa.String(100)),
        sa.Column("title", sa.String(300)),
        sa.Column("company", sa.String(200), index=True),
        sa.Column("linkedin_url", sa.String(400), unique=True),
        sa.Column("email", sa.String(320), unique=True),
        sa.Column("source_pdf", sa.String(600)),
        sa.Column("parsed_json", JSONB),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
    )
    op.create_table(
        "outreach",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "contact_id",
            sa.Integer,
            sa.ForeignKey("contacts.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("status", sa.String(16), nullable=False, server_default="new"),
        sa.Column("gmail_thread_id", sa.String(64)),
        sa.Column("last_sent_at", TS),
        sa.Column("next_follow_up_at", TS, index=True),
        sa.Column("template", sa.String(100)),
        sa.Column("category", sa.String(100)),
        sa.Column("notes", sa.Text),
        sa.Column("updated_at", TS, nullable=False, server_default=sa.func.now()),
    )
    op.create_table(
        "resume_docs",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("variant", sa.String(200), nullable=False, unique=True),
        sa.Column("file_path", sa.String(600), nullable=False),
        sa.Column("file_hash", sa.String(64), nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("indexed_at", TS, nullable=False, server_default=sa.func.now()),
    )
    op.create_table(
        "resume_chunks",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "doc_id",
            sa.Integer,
            sa.ForeignKey("resume_docs.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("chunk_index", sa.Integer, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("embedding", Vector(dim), nullable=False),
    )
    # the IVF (ivfflat) index is built by the indexer once rows exist (lists sized from row count)
    op.create_table(
        "interviews",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("company", sa.String(200), index=True),
        sa.Column("round", sa.String(100)),
        sa.Column("date", sa.Date),
        sa.Column("source", sa.String(16), nullable=False, server_default="chat"),
        sa.Column("source_file", sa.String(600)),
        sa.Column("notes", sa.Text, nullable=False),
        sa.Column("notes_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("rubric_scores_json", JSONB),
        sa.Column("overall", sa.Float),
        sa.Column("summary", sa.Text),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.Column("scored_at", TS),
    )
    op.create_table(
        "approvals",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("thread_id", sa.String(64), nullable=False, index=True),
        sa.Column("run_id", sa.String(64), nullable=False),
        sa.Column("graph", sa.String(64), nullable=False),
        sa.Column("agent", sa.String(64), nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("interrupt_id", sa.String(64)),
        sa.Column("payload_json", JSONB, nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="pending", index=True),
        sa.Column("decision_json", JSONB),
        sa.Column("token_hash", sa.String(64), unique=True),
        sa.Column("token_tool", sa.String(100)),
        sa.Column("token_args_hash", sa.String(64)),
        sa.Column("token_used_at", TS),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.Column("decided_at", TS),
    )
    op.create_table(
        "idempotency",
        sa.Column("key", sa.String(200), primary_key=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("result_json", JSONB),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
    )


def downgrade() -> None:
    for t in (
        "idempotency",
        "approvals",
        "interviews",
        "resume_chunks",
        "resume_docs",
        "outreach",
        "contacts",
    ):
        op.drop_table(t)
