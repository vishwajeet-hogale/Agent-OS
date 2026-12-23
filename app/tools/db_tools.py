"""Contacts and outreach state in Postgres (the source of truth for who got which email)."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, or_, select

from app.db.models import Contact, Outreach
from app.registry.tools import register_tool
from app.tools.deps import engine

CONTACT_FIELDS = ("name", "first_name", "last_name", "title", "company", "linkedin_url", "email")
OUTREACH_FIELDS = (
    "status",
    "gmail_thread_id",
    "last_sent_at",
    "next_follow_up_at",
    "template",
    "category",
    "resume_file",
)
STATUSES = ("new", "sent", "follow_up_1", "follow_up_2", "replied", "closed", "skipped")
SEND_KEY_PREFIX = "send:"  # idempotency keys of real sends: send:<contact_id>:<step>


def _iso(v: Any) -> Any:
    return v.isoformat() if isinstance(v, datetime) else v


def contact_dict(c: Contact) -> dict[str, Any]:
    return {f: getattr(c, f) for f in ("id", *CONTACT_FIELDS, "source_pdf")}


def outreach_dict(o: Outreach | None) -> dict[str, Any] | None:
    if o is None:
        return None
    return {f: _iso(getattr(o, f)) for f in ("id", "contact_id", *OUTREACH_FIELDS, "notes")}


def _norm(fields: dict[str, Any]) -> dict[str, Any]:
    out = {k: (str(v).strip() or None) if v is not None else None for k, v in fields.items()}
    if out.get("email"):
        out["email"] = out["email"].lower()
    if out.get("linkedin_url"):
        out["linkedin_url"] = out["linkedin_url"].rstrip("/").split("?")[0]
    if not out.get("name"):
        out["name"] = (
            " ".join(x for x in (out.get("first_name"), out.get("last_name")) if x) or None
        )
    return out


@register_tool(
    "contacts.upsert",
    "Create or update a contact (matched by email, LinkedIn URL, or name+company); "
    "ensures an outreach row exists",
    "write",
)
async def upsert_contact(
    fields: dict[str, Any],
    source_pdf: str | None = None,
    parsed: dict | None = None,
    contact_id: int | None = None,
) -> dict[str, Any]:
    f = _norm({k: fields.get(k) for k in CONTACT_FIELDS})
    if not f.get("name") and contact_id is None:
        raise ValueError("a contact needs at least a name")
    from sqlalchemy.ext.asyncio import AsyncSession

    async with AsyncSession(engine(), expire_on_commit=False) as s, s.begin():
        conds = []
        if f.get("email"):
            conds.append(Contact.email == f["email"])
        if f.get("linkedin_url"):
            conds.append(Contact.linkedin_url == f["linkedin_url"])
        if f.get("company") and f.get("name"):
            conds.append(
                (func.lower(Contact.name) == f["name"].lower())
                & (func.lower(Contact.company) == f["company"].lower())
            )
        if contact_id is not None:
            existing = await s.get(Contact, contact_id)
            if existing is None:
                raise ValueError(f"no contact {contact_id}")
        elif conds:
            existing = (
                await s.execute(select(Contact).where(or_(*conds)).limit(1))
            ).scalar_one_or_none()
        else:
            existing = None
        created = existing is None
        c = existing or Contact(name=f["name"])
        for k, v in f.items():
            if v is not None:  # never blank out known data
                setattr(c, k, v)
        if source_pdf:
            c.source_pdf = source_pdf
        if parsed is not None:
            c.parsed_json = parsed
        s.add(c)
        await s.flush()
        o = (
            await s.execute(select(Outreach).where(Outreach.contact_id == c.id))
        ).scalar_one_or_none()
        if o is None:
            o = Outreach(contact_id=c.id, status="new")
            s.add(o)
            await s.flush()
        return {"contact": contact_dict(c), "outreach": outreach_dict(o), "created": created}


@register_tool("outreach.get", "Get a contact and its outreach state by contact id", "read")
async def get_outreach(contact_id: int) -> dict[str, Any]:
    from sqlalchemy.ext.asyncio import AsyncSession

    async with AsyncSession(engine()) as s:
        c = await s.get(Contact, contact_id)
        if c is None:
            raise ValueError(f"no contact {contact_id}")
        o = (
            await s.execute(select(Outreach).where(Outreach.contact_id == contact_id))
        ).scalar_one_or_none()
        return {"contact": contact_dict(c), "outreach": outreach_dict(o)}


@register_tool(
    "contacts.find", "Find contacts by name, email or company (case-insensitive)", "read"
)
async def find_contacts(query: str, limit: int = 5) -> list[dict[str, Any]]:
    from sqlalchemy.ext.asyncio import AsyncSession

    q = f"%{query.strip().lower()}%"
    conds = [
        func.lower(Contact.name).like(q),
        func.lower(Contact.email).like(q),
        func.lower(Contact.company).like(q),
    ]
    # "saigokhale" / "saigokhale2002" (an email handle) -> "Sai Gokhale"
    compact = re.sub(r"[^a-z]", "", query.lower())
    if len(compact) >= 5 and "@" not in query:
        squashed = func.regexp_replace(func.lower(Contact.name), "[^a-z]", "", "g")
        conds.append(squashed.like(f"%{compact}%"))
    async with AsyncSession(engine()) as s:
        rows = (
            await s.execute(
                select(Contact, Outreach)
                .outerjoin(Outreach, Outreach.contact_id == Contact.id)
                .where(or_(*conds))
                .order_by(Contact.email.is_(None), Contact.id)  # real contacts before stubs
                .limit(limit)
            )
        ).all()
        return [{"contact": contact_dict(c), "outreach": outreach_dict(o)} for c, o in rows]


@register_tool(
    "outreach.update",
    "Update a contact's outreach state (status, thread, send dates, template); appends notes",
    "write",
)
async def update_outreach(
    contact_id: int, changes: dict[str, Any], note: str | None = None
) -> dict[str, Any]:
    from sqlalchemy.ext.asyncio import AsyncSession

    bad = set(changes) - set(OUTREACH_FIELDS)
    if bad:
        raise ValueError(f"cannot update {sorted(bad)}")
    if "status" in changes and changes["status"] not in STATUSES:
        raise ValueError(f"unknown status {changes['status']!r}")
    async with AsyncSession(engine(), expire_on_commit=False) as s, s.begin():
        o = (
            await s.execute(select(Outreach).where(Outreach.contact_id == contact_id))
        ).scalar_one_or_none()
        if o is None:
            o = Outreach(contact_id=contact_id)
            s.add(o)
        for k, v in changes.items():
            if k in ("last_sent_at", "next_follow_up_at") and isinstance(v, str):
                v = datetime.fromisoformat(v)
            setattr(o, k, v)
        if note:
            stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
            o.notes = ((o.notes or "") + f"\n[{stamp}] {note}").strip()
        o.updated_at = datetime.now(UTC)
        await s.flush()
        return outreach_dict(o) or {}


@register_tool("outreach.sends_today", "How many real emails were sent today (local time)", "read")
async def sends_today() -> int:
    from sqlalchemy import text

    midnight = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
    async with engine().connect() as conn:
        n = (
            await conn.execute(
                text(
                    "SELECT count(*) FROM idempotency WHERE key LIKE :p "
                    "AND status = 'succeeded' AND created_at >= :m"
                ),
                {"p": SEND_KEY_PREFIX + "%", "m": midnight},
            )
        ).scalar_one()
    return int(n)


@register_tool("outreach.due_follow_ups", "Contacts whose next follow-up date has passed", "read")
async def due_follow_ups(limit: int = 50) -> list[dict[str, Any]]:
    from sqlalchemy.ext.asyncio import AsyncSession

    now = datetime.now(UTC)
    async with AsyncSession(engine()) as s:
        rows = (
            await s.execute(
                select(Contact, Outreach)
                .join(Outreach, Outreach.contact_id == Contact.id)
                .where(
                    Outreach.status.in_(("sent", "follow_up_1")),
                    Outreach.next_follow_up_at.is_not(None),
                    Outreach.next_follow_up_at <= now,
                    Contact.email.is_not(None),
                )
                .order_by(Outreach.next_follow_up_at)
                .limit(limit)
            )
        ).all()
        return [{"contact": contact_dict(c), "outreach": outreach_dict(o)} for c, o in rows]


@register_tool(
    "outreach.sent_threads", "Outreach rows awaiting a reply that have a Gmail thread", "read"
)
async def sent_threads(limit: int = 200) -> list[dict[str, Any]]:
    from sqlalchemy.ext.asyncio import AsyncSession

    async with AsyncSession(engine()) as s:
        rows = (
            await s.execute(
                select(Contact, Outreach)
                .join(Outreach, Outreach.contact_id == Contact.id)
                .where(Outreach.status.in_(("sent", "follow_up_1", "follow_up_2")))
                .order_by(Outreach.last_sent_at.desc().nulls_last())
                .limit(limit)
            )
        ).all()
        return [{"contact": contact_dict(c), "outreach": outreach_dict(o)} for c, o in rows]


def next_follow_up(sent_at: datetime, step: str, follow_up_days: list[int]) -> datetime | None:
    """Follow-up dates count from the first send: e.g. [5, 10] -> day 5 and day 10."""
    idx = {"sent": 0, "follow_up_1": 1}.get(step)
    if idx is None or idx >= len(follow_up_days):
        return None
    prev = 0 if idx == 0 else follow_up_days[idx - 1]
    return sent_at + timedelta(days=follow_up_days[idx] - prev)


@register_tool(
    "contacts.by_emails", "Contacts (with outreach state) for a list of email addresses", "read"
)
async def contacts_by_emails(emails: list[str]) -> list[dict[str, Any]]:
    from sqlalchemy.ext.asyncio import AsyncSession

    wanted = sorted({e.strip().lower() for e in emails if e and "@" in e})
    if not wanted:
        return []
    async with AsyncSession(engine()) as s:
        rows = (
            await s.execute(
                select(Contact, Outreach)
                .outerjoin(Outreach, Outreach.contact_id == Contact.id)
                .where(func.lower(Contact.email).in_(wanted))
            )
        ).all()
        return [{"contact": contact_dict(c), "outreach": outreach_dict(o)} for c, o in rows]


# ----- contact search (by company, title, location, status ...) --------------------------------

STATUS_WORDS: dict[str, tuple[str, ...]] = {
    "new": ("new",),
    "not contacted": ("new",),
    "uncontacted": ("new",),
    "never emailed": ("new",),
    "not emailed": ("new",),
    "haven't emailed": ("new",),
    "followed up": ("follow_up_1", "follow_up_2"),
    "follow up": ("follow_up_1", "follow_up_2"),
    "follow_up": ("follow_up_1", "follow_up_2"),
    "awaiting": ("sent", "follow_up_1", "follow_up_2"),
    "no reply": ("sent", "follow_up_1", "follow_up_2"),
    "not replied": ("sent", "follow_up_1", "follow_up_2"),
    "pending": ("sent", "follow_up_1", "follow_up_2"),
    "emailed": ("sent", "follow_up_1", "follow_up_2", "replied", "closed"),
    "contacted": ("sent", "follow_up_1", "follow_up_2", "replied", "closed"),
    "reached out": ("sent", "follow_up_1", "follow_up_2", "replied", "closed"),
    "sent": ("sent", "follow_up_1", "follow_up_2", "replied", "closed"),
    "replied": ("replied",),
    "responded": ("replied",),
    "closed": ("closed",),
    "rejected": ("closed",),
    "skipped": ("skipped",),
}
TITLE_ALIASES: dict[str, tuple[str, ...]] = {
    "recruiter": ("recruit", "talent", "sourc"),
    "recruiters": ("recruit", "talent", "sourc"),
    "hr": ("hr", "human resources", "people"),
    "ml": ("ml", "machine learning"),
    "ai": ("ai", "artificial intelligence", "machine learning"),
    "manager": ("manager", "head", "lead", "director"),
    "swe": ("software", "swe"),
    "founder": ("founder", "ceo"),
}
COMPANY_SUFFIX = re.compile(
    r"\b(inc|llc|ltd|corp|corporation|co|company|technologies|technology|labs|group|plc|gmbh)\b\.?",
    re.I,
)


def find_sector(term: str | None) -> tuple[str, list[str]] | None:
    """(sector, company entries) when `term` names a sector or one of its aliases ('AV')."""
    if not term or not term.strip():
        return None
    from app.tools.deps import deps

    t = re.sub(r"\b(companies|company|industry|sector|space|startups?)\b", " ", term.lower())
    t = re.sub(r"\s+", " ", t).strip(" .,")
    for name, sec in deps().settings.sectors.items():
        names = {name.lower(), name.lower().replace("_", " "), *(a.lower() for a in sec.aliases)}
        if t in names:
            return name, sec.companies
    return None


def sector_condition(companies: list[str], params: dict[str, Any], prefix: str = "sec") -> str:
    """SQL matching contacts.company against a sector's entries (substring, or '=exact')."""
    ors = []
    for i, entry in enumerate(companies):
        key = f"{prefix}{i}"
        if entry.startswith("="):
            params[key] = entry[1:].strip().lower()
            ors.append(f"lower(trim(coalesce(c.company, ''))) = :{key}")
        else:
            params[key] = f"%{entry.strip().lower()}%"
            ors.append(f"lower(coalesce(c.company, '')) LIKE :{key}")
    return "(" + (" OR ".join(ors) or "FALSE") + ")"


def status_filter(status: str | None) -> list[str] | None:
    """Outreach statuses for a phrase like 'not contacted' or 'replied' (None = any)."""
    if not status or not status.strip():
        return None
    s = status.strip().lower()
    if s in STATUSES:
        return [s]
    for phrase in sorted(STATUS_WORDS, key=len, reverse=True):  # longest phrase first
        if phrase in s:
            return list(STATUS_WORDS[phrase])
    return None


SQUASHED_COMPANY = "regexp_replace(lower(coalesce(c.company, '')), '[^a-z0-9]', '', 'g')"


def _squash(key: str) -> str:
    """Letters and digits only, so spacing and dots don't matter: 'helm.ai' -> 'helmai'."""
    return re.sub(r"[^a-z0-9]", "", key.lower())


def _company_key(company: str) -> str:
    return re.sub(r"\s+", " ", COMPANY_SUFFIX.sub(" ", company.lower())).strip(" .,")


@register_tool(
    "contacts.search",
    "Search my contacts by company, sector (e.g. AV = autonomous vehicles), title, name, "
    "location, industry, seniority, outreach status or free text",
    "read",
)
async def search_contacts(
    company: str | None = None,
    title: str | None = None,
    name: str | None = None,
    location: str | None = None,
    industry: str | None = None,
    seniority: str | None = None,
    status: str | None = None,
    query: str | None = None,
    sector: str | None = None,
    limit: int = 25,
    offset: int = 0,
) -> dict[str, Any]:
    from sqlalchemy import text

    apollo = "coalesce(c.parsed_json->'apollo', '{}'::jsonb)"
    where, params = ["TRUE"], {}
    # "AV" may arrive as sector, industry or even company: a sector name wins in each case
    sec = find_sector(sector) or find_sector(industry) or find_sector(company)
    if sec:
        where.append(sector_condition(sec[1], params))
        if find_sector(industry):
            industry = None
        if find_sector(company):
            company = None
    elif sector:
        raise ValueError(f"unknown sector {sector!r}; known: {', '.join(deps_sectors())}")
    if company and (key := _squash(_company_key(company))):  # "Helm.ai" finds "Helm AI" too
        where.append(f"{SQUASHED_COMPANY} LIKE :company")
        params["company"] = f"%{key}%"
    if title:
        for i, word in enumerate(w for w in re.findall(r"[\w+#]+", title.lower()) if w):
            alts = TITLE_ALIASES.get(word, (word,))
            ors = []
            for j, alt in enumerate(alts):
                params[f"t{i}_{j}"] = f"%{alt}%"
                ors.append(f"lower(coalesce(c.title, '')) LIKE :t{i}_{j}")
            where.append("(" + " OR ".join(ors) + ")")
    if name:
        where.append("lower(c.name) LIKE :name")
        params["name"] = f"%{name.strip().lower()}%"
    if location:
        where.append(
            f"lower(concat_ws(' ', {apollo}->>'city', {apollo}->>'state', {apollo}->>'country')) "
            "LIKE :loc"
        )
        params["loc"] = f"%{location.strip().lower()}%"
    if industry:
        where.append(f"lower(coalesce({apollo}->>'industry', '')) LIKE :ind")
        params["ind"] = f"%{industry.strip().lower()}%"
    if seniority:
        where.append(f"lower(coalesce({apollo}->>'seniority', '')) LIKE :sen")
        params["sen"] = f"%{seniority.strip().lower()}%"
    if statuses := status_filter(status):
        where.append("coalesce(o.status, 'new') = ANY(:statuses)")
        params["statuses"] = statuses
    if query:
        for i, word in enumerate(re.findall(r"[\w+#.-]{2,}", query.lower())[:6]):
            params[f"q{i}"] = f"%{word}%"
            where.append(
                f"lower(concat_ws(' ', c.name, c.company, c.title, c.email, "
                f"{apollo}->>'industry', {apollo}->>'keywords', {apollo}->>'departments')) "
                f"LIKE :q{i}"
            )
    cond = " AND ".join(where)
    base = f"FROM contacts c LEFT JOIN outreach o ON o.contact_id = c.id WHERE {cond}"
    limit = max(1, min(limit, 200))
    async with engine().connect() as conn:
        total = (await conn.execute(text(f"SELECT count(*) {base}"), params)).scalar_one()
        rows = (
            await conn.execute(
                text(
                    "SELECT c.id, c.name, c.title, c.company, c.email, c.linkedin_url, "
                    f"concat_ws(', ', {apollo}->>'city', {apollo}->>'state') AS location, "
                    "coalesce(o.status, 'new') AS status, o.last_sent_at, o.next_follow_up_at "
                    f"{base} ORDER BY lower(c.company), lower(c.name) LIMIT :lim OFFSET :off"
                ),
                {**params, "lim": limit, "off": max(0, offset)},
            )
        ).all()
    return {
        "total": total,
        "statuses": statuses,
        "sector": sec[0] if sec else None,
        "contacts": [
            {
                "id": r.id,
                "name": r.name,
                "title": r.title,
                "company": r.company,
                "email": r.email,
                "linkedin_url": r.linkedin_url,
                "location": r.location or None,
                "status": r.status,
                "last_sent_at": _iso(r.last_sent_at),
                "next_follow_up_at": _iso(r.next_follow_up_at),
            }
            for r in rows
        ],
    }


@register_tool(
    "contacts.companies",
    "Companies I have contacts at, with how many contacts and their outreach statuses",
    "read",
)
async def contact_companies(
    query: str | None = None, limit: int = 30, sector: str | None = None
) -> list[dict[str, Any]]:
    from sqlalchemy import text

    params: dict[str, Any] = {"lim": max(1, min(limit, 500))}
    cond = "c.company IS NOT NULL AND c.company <> ''"
    if sec := (find_sector(sector) or find_sector(query)):
        cond += " AND " + sector_condition(sec[1], params)
        query = None
    if query and (key := _squash(_company_key(query))):
        cond += f" AND {SQUASHED_COMPANY} LIKE :q"
        params["q"] = f"%{key}%"
    async with engine().connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT c.company, sum(k) AS n, "
                    "jsonb_object_agg_strict(st, k) AS statuses FROM ("
                    "  SELECT c.company, coalesce(o.status, 'new') AS st, count(*) AS k "
                    "  FROM contacts c LEFT JOIN outreach o ON o.contact_id = c.id "
                    f"  WHERE {cond} GROUP BY 1, 2"
                    ") c GROUP BY c.company ORDER BY sum(k) DESC, c.company LIMIT :lim"
                ),
                params,
            )
        ).all()
    return [{"company": r.company, "contacts": int(r.n), "statuses": r.statuses} for r in rows]


def deps_sectors() -> list[str]:
    from app.tools.deps import deps

    return list(deps().settings.sectors)
