"""App tables (Alembic-managed). LangGraph's checkpointer and store manage their own tables.

Migrations: 0001 runs, 0002 app tables, 0003 runs.request, 0004 chat_memory.
"""

from __future__ import annotations

from datetime import UTC, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    BigInteger,
    Computed,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy import text as sql_text
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Run(Base):
    __tablename__ = "runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    thread_id: Mapped[str] = mapped_column(String(64), index=True)
    intent: Mapped[str | None] = mapped_column(String(128))
    trigger: Mapped[str] = mapped_column(String(16))  # chat | schedule
    status: Mapped[str] = mapped_column(String(16))  # running | ok | error | interrupted
    summary: Mapped[str | None] = mapped_column(Text)
    request: Mapped[str | None] = mapped_column(Text)  # the user's message (chat runs)
    langfuse_trace_id: Mapped[str | None] = mapped_column(String(64))
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# ----- Phase 2+ tables ----------------------------------------------------------------------

JSONType = JSON().with_variant(JSONB(), "postgresql")
EMBED_DIM = 768  # the migration uses the configured embeddings.dim; the indexer fixes drift


class Contact(Base):
    __tablename__ = "contacts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    first_name: Mapped[str | None] = mapped_column(String(100))
    last_name: Mapped[str | None] = mapped_column(String(100))
    title: Mapped[str | None] = mapped_column(String(300))
    company: Mapped[str | None] = mapped_column(String(200), index=True)
    linkedin_url: Mapped[str | None] = mapped_column(String(400), unique=True)
    email: Mapped[str | None] = mapped_column(String(320), unique=True)
    source_pdf: Mapped[str | None] = mapped_column(String(600))
    parsed_json: Mapped[dict | None] = mapped_column(JSONType)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )


class Outreach(Base):
    __tablename__ = "outreach"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    contact_id: Mapped[int] = mapped_column(
        ForeignKey("contacts.id", ondelete="CASCADE"), unique=True
    )
    # new, sent, follow_up_1, follow_up_2, replied, closed, skipped
    status: Mapped[str] = mapped_column(String(16), default="new", server_default="new")
    gmail_thread_id: Mapped[str | None] = mapped_column(String(64))
    last_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_follow_up_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    template: Mapped[str | None] = mapped_column(String(100))
    category: Mapped[str | None] = mapped_column(String(100))
    resume_file: Mapped[str | None] = mapped_column(String(600))  # what the first email attached
    notes: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )


class ResumeDoc(Base):
    __tablename__ = "resume_docs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    variant: Mapped[str] = mapped_column(String(200), unique=True)
    file_path: Mapped[str] = mapped_column(String(600))
    file_hash: Mapped[str] = mapped_column(String(64))
    text: Mapped[str] = mapped_column(Text)
    indexed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )


class ResumeChunk(Base):
    __tablename__ = "resume_chunks"
    __table_args__ = (Index("ix_resume_chunks_tsv", "tsv", postgresql_using="gin"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    doc_id: Mapped[int] = mapped_column(
        ForeignKey("resume_docs.id", ondelete="CASCADE"), index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBED_DIM))
    tsv: Mapped[str | None] = mapped_column(
        TSVECTOR, Computed("to_tsvector('english', text)", persisted=True)
    )


class Interview(Base):
    __tablename__ = "interviews"
    __table_args__ = (UniqueConstraint("notes_hash"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company: Mapped[str | None] = mapped_column(String(200), index=True)
    round: Mapped[str | None] = mapped_column(String(100))
    date: Mapped[datetime | None] = mapped_column(Date)
    source: Mapped[str] = mapped_column(
        String(16), default="chat", server_default="chat"
    )  # chat | file
    source_file: Mapped[str | None] = mapped_column(String(600))
    notes: Mapped[str] = mapped_column(Text)
    notes_hash: Mapped[str] = mapped_column(String(64))
    rubric_scores_json: Mapped[dict | None] = mapped_column(JSONType)
    overall: Mapped[float | None] = mapped_column(Float)
    summary: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )
    scored_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Approval(Base):
    __tablename__ = "approvals"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    thread_id: Mapped[str] = mapped_column(String(64), index=True)
    run_id: Mapped[str] = mapped_column(String(64))
    graph: Mapped[str] = mapped_column(String(64))  # which graph to resume
    agent: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(32))  # send_email | memory_diff
    interrupt_id: Mapped[str | None] = mapped_column(String(64))
    payload_json: Mapped[dict] = mapped_column(JSONType)
    status: Mapped[str] = mapped_column(String(16), default="pending", server_default="pending")
    decision_json: Mapped[dict | None] = mapped_column(JSONType)
    token_hash: Mapped[str | None] = mapped_column(String(64), unique=True)
    token_tool: Mapped[str | None] = mapped_column(String(100))
    token_args_hash: Mapped[str | None] = mapped_column(String(64))
    token_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Idempotency(Base):
    __tablename__ = "idempotency"

    key: Mapped[str] = mapped_column(String(200), primary_key=True)
    status: Mapped[str] = mapped_column(String(16))  # pending | succeeded
    result_json: Mapped[dict | list | str | None] = mapped_column(JSONType)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )


class ChatMemory(Base):
    """Long-term chat memory: one row per chat turn, plus one summary row per session.

    `tsv` (generated) backs keyword search; `embedding` (nullable until embedded) backs vector
    search through an ivfflat index that the store builds and resizes as rows grow.
    """

    __tablename__ = "chat_memory"
    __table_args__ = (
        Index("ix_chat_memory_tsv", "tsv", postgresql_using="gin"),
        Index(
            "ux_chat_memory_session",
            "thread_id",
            unique=True,
            postgresql_where=sql_text("kind = 'session'"),
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    kind: Mapped[str] = mapped_column(String(16), index=True)  # turn | session
    thread_id: Mapped[str] = mapped_column(String(64), index=True)
    run_id: Mapped[str | None] = mapped_column(String(64), unique=True)
    intents: Mapped[list | None] = mapped_column(JSONType)
    user_text: Mapped[str | None] = mapped_column(Text)
    assistant_text: Mapped[str | None] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)  # what is searched and shown
    turns: Mapped[int | None] = mapped_column(Integer)  # session rows: turns summarized
    tsv: Mapped[str | None] = mapped_column(
        TSVECTOR, Computed("to_tsvector('english', content)", persisted=True)
    )
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBED_DIM), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now()
    )
