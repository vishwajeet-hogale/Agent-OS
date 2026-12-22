"""One-time import of contacts from the cold mail app's SQLite database.

The cold mail app is never modified: its database is opened with a read-only URI
(`mode=ro`), so SQLite itself refuses writes. Re-running is safe: contacts are matched by
email and only fields that are empty here are filled.

Status mapping: replied_to_mail=Yes -> replied, followed_up=Yes -> follow_up_1,
reached_out=Yes -> sent, otherwise new. Follow-up dates are not scheduled unless asked,
so an import never queues hundreds of follow-ups at once.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.db.models import Contact, Outreach
from app.tools.db_tools import next_follow_up

RANK = {"new": 0, "sent": 1, "follow_up_1": 2, "follow_up_2": 3, "replied": 4, "closed": 5}


@dataclass
class ImportReport:
    read: int = 0
    created: int = 0
    updated: int = 0
    skipped: int = 0
    statuses: dict[str, int] = field(default_factory=dict)


def read_rows(db_path: Path) -> list[dict]:
    uri = f"file:{db_path.resolve()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute("SELECT * FROM contacts ORDER BY id")]
    finally:
        con.close()


def status_of(row: dict) -> str:
    yes = {
        k: str(row.get(k) or "").strip().lower() == "yes"
        for k in ("reached_out", "followed_up", "replied_to_mail")
    }
    if yes["replied_to_mail"]:
        return "replied"
    if yes["followed_up"]:
        return "follow_up_1"
    if yes["reached_out"]:
        return "sent"
    return "new"


def parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    return dt.astimezone(UTC) if dt.tzinfo else dt.astimezone().astimezone(UTC)  # naive = local


async def import_contacts(
    engine: AsyncEngine,
    db_path: Path,
    *,
    follow_up_days: list[int],
    schedule_follow_ups: bool = False,
) -> ImportReport:
    rows = read_rows(db_path)
    rep = ImportReport(read=len(rows))
    async with AsyncSession(engine, expire_on_commit=False) as s, s.begin():
        for row in rows:
            email = (row.get("email") or "").strip().lower() or None
            first = (row.get("first_name") or "").strip() or None
            last = (row.get("last_name") or "").strip() or None
            name = " ".join(x for x in (first, last) if x)
            if not email or not name:
                rep.skipped += 1
                continue
            c = (
                await s.execute(select(Contact).where(Contact.email == email))
            ).scalar_one_or_none()
            created = c is None
            if c is None:
                c = Contact(name=name, email=email)
                s.add(c)
            for attr, val in (
                ("first_name", first),
                ("last_name", last),
                ("title", row.get("title")),
                ("company", row.get("company")),
            ):
                if val and not getattr(c, attr):
                    setattr(c, attr, str(val).strip())
            await s.flush()
            o = (
                await s.execute(select(Outreach).where(Outreach.contact_id == c.id))
            ).scalar_one_or_none()
            if o is None:
                o = Outreach(contact_id=c.id, status="new")
                s.add(o)
            status = status_of(row)
            sent_at = parse_ts(row.get("timestamp")) if status != "new" else None
            if RANK.get(status, 0) > RANK.get(o.status or "new", 0):  # never move backwards
                o.status = status
                o.last_sent_at = sent_at or o.last_sent_at
                o.next_follow_up_at = (
                    next_follow_up(sent_at, status, follow_up_days)
                    if schedule_follow_ups and sent_at
                    else None
                )
                o.notes = ((o.notes or "") + "\n[import] from cold mail app").strip()
                o.updated_at = datetime.now(UTC)
            rep.statuses[o.status] = rep.statuses.get(o.status, 0) + 1
            if created:
                rep.created += 1
            else:
                rep.updated += 1
    return rep
