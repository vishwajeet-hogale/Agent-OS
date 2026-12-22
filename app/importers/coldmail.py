"""Import contacts from the cold mail app: its SQLite database and its CSV lead lists.

The cold mail app is never modified: its database is opened with a read-only URI
(`mode=ro`), so SQLite itself refuses writes, and CSVs are only read. Re-running is safe:
contacts are matched by email (then LinkedIn URL) and only fields that are empty here are filled.

Status mapping uses the app's own tracking columns: replied_to_mail=Yes -> replied,
followed_up=Yes -> follow_up_1, reached_out=Yes -> sent, otherwise new. Apollo's own
"Status"/"Stage" columns in CSV exports are not the app's tracking; they are kept as a note
and in parsed_json["apollo"], never used as outreach status. Phone numbers are not imported.
Follow-up dates are not scheduled unless asked, so an import never queues hundreds at once.
"""

from __future__ import annotations

import csv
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


# Apollo-style CSV columns -> extra profile fields (no phone numbers)
CSV_EXTRAS = {
    "Seniority": "seniority",
    "Departments": "departments",
    "Industry": "industry",
    "City": "city",
    "State": "state",
    "Country": "country",
    "Keywords": "keywords",
    "Website": "website",
    "Company Linkedin Url": "company_linkedin_url",
    "# Employees": "employees",
    "Status": "apollo_status",
    "Stage": "apollo_stage",
}


def read_csv_rows(path: Path) -> list[dict]:
    """CSV rows in the same shape as the SQLite rows, plus linkedin_url and `extras`."""
    with path.open(newline="", encoding="utf-8-sig") as fh:
        out = []
        for r in csv.DictReader(fh):

            def get(k: str, r: dict = r) -> str:
                return (r.get(k) or "").strip()

            extras = {v: get(k)[:400] for k, v in CSV_EXTRAS.items() if get(k)}
            out.append(
                {
                    "first_name": get("First Name"),
                    "last_name": get("Last Name"),
                    "title": get("Title"),
                    "company": get("Company") or get("Company Name for Emails"),
                    "email": get("Email"),
                    "linkedin_url": get("Person Linkedin Url"),
                    "reached_out": get("Reached Out"),
                    "followed_up": get("Followed Up"),
                    "replied_to_mail": get("Replied to mail"),
                    "timestamp": get("Timestamp"),
                    "extras": extras,
                }
            )
        return out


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
    """Import from the cold mail app's SQLite database."""
    return await import_rows(
        engine,
        read_rows(db_path),
        source="cold mail app",
        follow_up_days=follow_up_days,
        schedule_follow_ups=schedule_follow_ups,
    )


async def import_csv(
    engine: AsyncEngine,
    csv_path: Path,
    *,
    follow_up_days: list[int],
    schedule_follow_ups: bool = False,
) -> ImportReport:
    """Import from a cold mail CSV lead list (Apollo export columns)."""
    return await import_rows(
        engine,
        read_csv_rows(csv_path),
        source=csv_path.name,
        follow_up_days=follow_up_days,
        schedule_follow_ups=schedule_follow_ups,
    )


def _linkedin(url: str | None) -> str | None:
    url = (url or "").strip()
    if not url:
        return None
    if not url.startswith("http"):
        url = "https://" + url
    return url.replace("http://", "https://").rstrip("/").split("?")[0]


async def import_rows(
    engine: AsyncEngine,
    rows: list[dict],
    *,
    source: str,
    follow_up_days: list[int],
    schedule_follow_ups: bool = False,
) -> ImportReport:
    rep = ImportReport(read=len(rows))
    async with AsyncSession(engine, expire_on_commit=False) as s, s.begin():
        for row in rows:
            email = (row.get("email") or "").strip().lower() or None
            first = (row.get("first_name") or "").strip() or None
            last = (row.get("last_name") or "").strip() or None
            name = " ".join(x for x in (first, last) if x)
            linkedin = _linkedin(row.get("linkedin_url"))
            if not email or not name:
                rep.skipped += 1
                continue
            c = (
                await s.execute(select(Contact).where(Contact.email == email))
            ).scalar_one_or_none()
            if c is None and linkedin:
                c = (
                    await s.execute(select(Contact).where(Contact.linkedin_url == linkedin))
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
                ("email", email),
            ):
                if val and not getattr(c, attr):
                    setattr(c, attr, str(val).strip())
            if linkedin and not c.linkedin_url:
                taken = (
                    await s.execute(select(Contact.id).where(Contact.linkedin_url == linkedin))
                ).first()
                if not taken:
                    c.linkedin_url = linkedin
            extras = row.get("extras") or {}
            if extras and "apollo" not in (c.parsed_json or {}):
                c.parsed_json = {**(c.parsed_json or {}), "apollo": extras}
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
                o.notes = ((o.notes or "") + f"\n[import] from {source}").strip()
                o.updated_at = datetime.now(UTC)
            if created:
                note = f"[import] from {source}"
                if extras.get("apollo_status"):
                    note += (
                        f" (Apollo status: {extras['apollo_status']}; not used as outreach status)"
                    )
                if note not in (o.notes or ""):
                    o.notes = ((o.notes or "") + "\n" + note).strip()
            rep.statuses[o.status] = rep.statuses.get(o.status, 0) + 1
            if created:
                rep.created += 1
            else:
                rep.updated += 1
    return rep
