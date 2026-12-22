"""Interview notes and rubric scores in Postgres (the `interviews` table)."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Interview
from app.registry.tools import register_tool
from app.tools.deps import engine

DIMENSIONS = ("coding", "system_design", "communication", "project_depth", "behavioral")


def notes_hash(notes: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", notes.strip().lower()).encode()).hexdigest()


def parse_date(value: Any) -> date | None:
    if value in (None, ""):
        return None
    if isinstance(value, date):
        return value
    s = str(value).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d %b %Y", "%b %d %Y", "%B %d %Y"):
        try:
            return datetime.strptime(s.replace(",", ""), fmt).date()
        except ValueError:
            continue
    return None


def interview_dict(i: Interview, *, with_notes: bool = False) -> dict[str, Any]:
    d = {
        "id": i.id,
        "company": i.company,
        "round": i.round,
        "date": i.date.isoformat() if i.date else None,
        "source": i.source,
        "source_file": i.source_file,
        "scores": i.rubric_scores_json,
        "overall": i.overall,
        "summary": i.summary,
        "created_at": i.created_at.isoformat() if i.created_at else None,
        "scored": i.scored_at is not None,
    }
    if with_notes:
        d["notes"] = i.notes
    return d


@register_tool(
    "interviews.add",
    "Store interview notes (deduplicated by content); returns the interview and whether it was new",
    "write",
)
async def add_interview(
    notes: str,
    company: str | None = None,
    round: str | None = None,
    date: str | None = None,
    source: str = "chat",
    source_file: str | None = None,
) -> dict[str, Any]:
    notes = notes.strip()
    if len(notes) < 30:
        raise ValueError("interview notes are too short to score")
    h = notes_hash(notes)
    async with AsyncSession(engine(), expire_on_commit=False) as s, s.begin():
        existing = (
            await s.execute(select(Interview).where(Interview.notes_hash == h))
        ).scalar_one_or_none()
        if existing is not None:
            for attr, val in (("company", company), ("round", round)):
                if val and not getattr(existing, attr):
                    setattr(existing, attr, val)
            if date and existing.date is None:
                existing.date = parse_date(date)
            return {"interview": interview_dict(existing, with_notes=True), "created": False}
        i = Interview(
            company=company or None,
            round=round or None,
            date=parse_date(date),
            source=source,
            source_file=source_file,
            notes=notes,
            notes_hash=h,
        )
        s.add(i)
        await s.flush()
        return {"interview": interview_dict(i, with_notes=True), "created": True}


@register_tool(
    "interviews.save_scores", "Save rubric scores, overall and summary for an interview", "write"
)
async def save_scores(
    interview_id: int, scores: dict[str, Any], overall: float | None, summary: str | None
) -> dict[str, Any]:
    async with AsyncSession(engine(), expire_on_commit=False) as s, s.begin():
        i = await s.get(Interview, interview_id)
        if i is None:
            raise ValueError(f"no interview {interview_id}")
        i.rubric_scores_json = scores
        i.overall = overall
        i.summary = summary
        i.scored_at = datetime.now(UTC)
        await s.flush()
        return interview_dict(i)


@register_tool(
    "interviews.list",
    "List interviews oldest first (optionally one company); notes included only when asked",
    "read",
)
async def list_interviews(
    company: str | None = None, limit: int = 50, with_notes: bool = False
) -> list[dict[str, Any]]:
    async with AsyncSession(engine()) as s:
        q = select(Interview)
        if company:
            q = q.where(Interview.company.ilike(f"%{company.strip()}%"))
        q = q.order_by(Interview.date.asc().nulls_last(), Interview.created_at.asc()).limit(limit)
        rows = (await s.execute(q)).scalars().all()
        return [interview_dict(i, with_notes=with_notes) for i in rows]
