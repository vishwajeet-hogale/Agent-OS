"""Outreach: find the person -> decide the step in code -> draft -> my approval -> send.

The step (reach out, follow-up 1/2, or skip) is decided by code from Postgres state and dates,
never by the model. Sending needs an approval token from my decision, goes through the cold
mail MCP server, and is a dry run while `outreach.dry_run` is true.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel

from app.agents.context import AgentContext
from app.agents.outreach import resume_pick
from app.agents.outreach.schemas import OutreachInput, OutreachResult, ParsedProfile
from app.llm.gateway import STRUCTURED_TAG, emit_custom
from app.llm.structured import StructuredOutputError, structured
from app.observability.redact import Sealed, without_tracing
from app.prompts import load_prompt
from app.registry.tools import REGISTRY, ToolRejected
from app.skills.loader import skills_block
from app.tools.db_tools import next_follow_up

log = logging.getLogger(__name__)

NAME = "outreach"
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+", re.I)
SEND_TOOL = "coldmail.send_email"
# outreach status -> the next step, if any
MAX_REVISIONS = 8
# a role/title must be this close to one resume label, and this much closer than the next
# (measured with nomic-embed-text: "Senior Manager in Perception" 0.63 vs 0.47; "CEO" 0.53 vs 0.51)
LABEL_MIN, LABEL_MARGIN = 0.42, 0.05
# resumes tailored to past jobs are nearly the same text: content must lead the next distinct
# resume by this much (by meaning) to count, e.g. 0.756 vs 0.711; most leads are under 0.01
CONTENT_MARGIN = 0.02
BATCH_LIST = 30  # people shown when I ask to email a company's people
# recruiters and HR: their title says nothing about which resume fits
NON_TECH_TITLE = re.compile(
    r"recruit|talent|sourc|human resources|\bhr\b|people (ops|partner)|university|campus|hiring",
    re.I,
)


class Edit(BaseModel):
    find: str
    replace: str = ""


class Revision(BaseModel):
    """Targeted edits to the draft, applied by code, so the rest of my template stays as is."""

    subject: str | None = None
    edits: list[Edit] = []


NEXT_STEP = {"new": "reach_out", "sent": "follow_up_1", "follow_up_1": "follow_up_2"}
STEP_STATUS = {"reach_out": "sent", "follow_up_1": "follow_up_1", "follow_up_2": "follow_up_2"}


class State(TypedDict, total=False):
    input: dict
    contact: dict
    outreach: dict
    profile: dict
    step: str
    skip_reason: str
    draft: dict
    decision: dict
    resume: dict  # {path, variant, reason} picked for this person
    revisions: int
    result: dict
    # emailing several people at a company: who is left, the batch, and each person's result
    queue: list[int]
    batch: dict  # {company, job}
    people: list[dict]


def decide_step(
    outreach: dict | None,
    now: datetime,
    *,
    manual: bool = False,
    asked_now: bool = False,
    want: str | None = None,
    again_days: int = 7,
) -> tuple[str | None, str]:
    """(step, reason). Pure function of the stored state, so it is easy to test.

    Scheduled runs (manual=False) only send a follow-up that is due. When I ask in chat:
    - `want="follow_up"`: the next follow-up; a future date stops it unless `asked_now`.
    - `want="reach_out"`: a fresh first email, but only `again_days` after the last email.
    - no preference: the follow-up if it is due (or `asked_now`), else a fresh first email if
      `again_days` have passed, else nothing (the reason gives both dates).
    A reply or a closed thread always stops it.
    """
    o = outreach or {}
    status = o.get("status") or "new"
    if status == "new":
        return "reach_out", ""
    if status not in NEXT_STEP and status != "follow_up_2":
        return None, f"status is {status}: nothing more to send"
    follow = NEXT_STEP.get(status)  # None after follow-up 2
    due_raw = o.get("next_follow_up_at")
    due_at = (
        (datetime.fromisoformat(due_raw) if isinstance(due_raw, str) else due_raw)
        if due_raw
        else None
    )
    follow_ok = follow is not None and (
        (due_at is not None and due_at <= now) or (manual and (asked_now or due_at is None))
    )
    if not manual:
        if follow is None:
            return None, "both follow-ups were sent"
        if due_at is None:
            return None, "no follow-up is scheduled"
        return (
            (follow, "")
            if due_at <= now
            else (None, f"next follow-up is not due until {due_at.date().isoformat()}")
        )

    last = o.get("last_sent_at")
    last_at = (datetime.fromisoformat(last) if isinstance(last, str) else last) if last else None
    again_at = last_at + timedelta(days=again_days) if last_at else None
    again_ok = again_at is not None and again_at <= now
    if want == "follow_up":
        if follow is None:
            return None, "both follow-ups were sent" + _again_hint(again_at, now)
        if follow_ok:
            return follow, ""
        return None, f"next follow-up is not due until {due_at.date().isoformat()}"  # type: ignore[union-attr]
    if want == "reach_out" or follow is None or not follow_ok:
        if again_ok:
            return "reach_out", ""
        if again_at is None:
            return None, "no date of the last email is on record, so I can't tell if 7 days passed"
        why = f"last emailed {last_at.date().isoformat()}; you can reach out again on {again_at.date().isoformat()}"  # type: ignore[union-attr]
        if want != "reach_out" and follow is not None and due_at is not None:
            why += f" (next follow-up is due {due_at.date().isoformat()})"
        elif follow is None:
            why = "the first email and both follow-ups were sent; " + why
        return None, why
    return follow, ""


def _again_hint(again_at: datetime | None, now: datetime) -> str:
    if again_at is None:
        return ""
    if again_at <= now:
        return '; say "reach out" to send a fresh first email'
    return f"; you can reach out again on {again_at.date().isoformat()}"


GENERIC = frozenset(
    [
        "your",
        "their",
        "about",
        "work",
        "team",
        "caught",
        "attention",
        "really",
        "great",
        "recent",
        "recently",
        "would",
        "love",
        "interested",
        "impressed",
        "noticed",
        "company",
        "role",
        "working",
        "building",
        "seeing",
        "reading",
    ]
)


def _words(text: str) -> set[str]:
    return {w[:6] for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in GENERIC}


def grounded(line: str, sources: list[str]) -> bool:
    """A personal line must share a specific word with the facts it was written from."""
    return bool(_words(line) & _words(" ".join(sources)))


def template_blanks(text: str) -> str | None:
    """Spots of an empty field in a rendered template, e.g. 'as  at .' or 'at ,'."""
    m = re.search(r"\b(?:as|at|from|with)\s+(?:at\b|[.,;:!?])|\b(?:as|at)\s*$", text, re.M)
    return m.group(0).strip() if m else None


def parse_role(answer: str) -> tuple[str | None, str | None]:
    """'Senior ML Engineer at Acme' -> (title, company); 'Acme' alone -> (None, 'Acme')."""
    a = answer.strip().strip(".")
    if not a:
        return None, None
    if " at " in a:
        title, company = a.rsplit(" at ", 1)
        return title.strip(" ,") or None, company.strip(" ,") or None
    if "," in a:
        title, company = a.split(",", 1)
        return title.strip() or None, company.strip() or None
    return None, a


EMAIL_LIKE = re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}")


def pick_category(hint: str | None, categories: list[str]) -> str | None:
    """Map 'CV', 'computer vision', 'ML', 'agentic' ... to one of the template categories."""
    if not hint:
        return None
    h = hint.lower()
    aliases = {"cv": "vision", "vision": "vision", "ml": "ml", "agent": "agentic", "eval": "eval"}
    for c in categories:
        cl = c.lower()
        if h in cl or any(k in h.split() and v in cl for k, v in aliases.items()):
            return c
    for c in categories:  # any shared word
        if set(re.findall(r"[a-z]+", h)) & set(re.findall(r"[a-z]+", c.lower())):
            return c
    return None


def resolve_profile_path(profile: str, folder: Path | None) -> Path:
    """A bare file name (jane-doe.pdf) is looked up in paths.linkedin_pdfs, then as given."""
    p = Path(profile.strip()).expanduser()
    if not p.is_absolute() and folder is not None:
        for cand in (folder / p, folder / p.name):
            if cand.is_file():
                return cand
    return p


def looks_like_path(s: str) -> bool:
    s = s.strip()
    return "\n" not in s and len(s) < 500 and bool(re.search(r"\.(pdf|txt|md)$", s, re.I))


def split_name(name: str) -> tuple[str | None, str | None]:
    parts = name.split()
    if not parts:
        return None, None
    return parts[0], " ".join(parts[1:]) or None


def build_graph(ctx: AgentContext, checkpointer=None):
    tools = ctx.tools
    assert tools is not None
    settings = ctx.settings

    def done(state: State, action: str, reason: str = "", **extra: Any) -> dict:
        c = state.get("contact") or {}
        d = state.get("draft") or {}
        r = OutreachResult(
            action=action,  # type: ignore[arg-type]
            reason=reason,
            contact_id=c.get("id"),
            name=c.get("name"),
            email=c.get("email"),
            company=c.get("company"),
            step=state.get("step"),
            category=d.get("category"),
            subject=d.get("subject"),
            attachment=d.get("attachment_name")
            or (Path(d["attachment_path"]).name if d.get("attachment_path") else None),
            status=(state.get("outreach") or {}).get("status"),
            **extra,
        )
        return {"result": r.model_dump()}

    async def categories(config: RunnableConfig) -> list[dict]:
        return await tools.call("coldmail.list_templates", {}, config=config)

    # ----- who --------------------------------------------------------------------------

    async def resolve(state: State, config: RunnableConfig) -> dict:
        inp = OutreachInput.model_validate(state["input"])
        if inp.contact_id is not None:
            got = await tools.call("outreach.get", {"contact_id": inp.contact_id}, config=config)
            return {"contact": got["contact"], "outreach": got["outreach"] or {}}
        profile = (inp.profile or "").strip()
        if profile and (looks_like_path(profile) or len(profile) >= 200):
            return await from_profile(profile, inp, config)
        query = (inp.contact or profile or inp.email or "").strip()
        got = await from_query(query, inp, config)
        return {**got, "profile": {**chat_profile(inp), **(got.get("profile") or {})}}

    def chat_profile(inp: OutreachInput) -> dict:
        """What I said in chat about the person, in the same shape as a parsed profile."""
        out: dict = {}
        if inp.about and not is_command(inp.about):
            out["facts"] = [inp.about.strip()[:400]]
        if inp.title:
            out["title"] = inp.title
        if inp.company:
            out["company"] = inp.company
        if inp.template:
            out["template_hint"] = inp.template
        return out

    async def from_query(query: str, inp: OutreachInput, config: RunnableConfig) -> dict:
        matches = []
        for q in dict.fromkeys(x for x in (query, inp.email) if x):  # name, then email
            matches = await tools.call("contacts.find", {"query": q, "limit": 5}, config=config)
            if matches:
                break
        unsure = False
        if matches and inp.company:  # a different company may be a different person: ask
            key = inp.company.strip().lower()
            same = [m for m in matches if key in (m["contact"].get("company") or "").lower()]
            matches, unsure = (same, False) if same else (matches, True)
        if not matches:
            return await new_contact(query, inp, config)
        pick = matches[0]
        if len(matches) > 1 or unsure:
            listing = "\n".join(
                f"{i}. {m['contact']['name']} ({m['contact'].get('company') or '?'}, "
                f"{m['contact'].get('email') or 'no email'}, "
                f"{(m['outreach'] or {}).get('status', 'new')})"
                for i, m in enumerate(matches, 1)
            )
            question = (
                f"Is it one of these?\n{listing}\n0. No, someone new"
                if unsure
                else f"Which one?\n{listing}"
            )
            answer = str(interrupt({"kind": "question", "question": question})).strip()
            if unsure and answer == "0":
                return await new_contact(query, inp, config)
            idx = int(answer) - 1 if answer.isdigit() else -1
            if not 0 <= idx < len(matches):
                return {"skip_reason": "no contact picked"}
            pick = matches[idx]
        return {"contact": pick["contact"], "outreach": pick["outreach"] or {}}

    async def by_email(email: str, config: RunnableConfig) -> dict | None:
        """The contact that already has this exact email, if any."""
        hits = await tools.call("contacts.find", {"query": email, "limit": 5}, config=config)
        return next(
            (h for h in hits if (h["contact"].get("email") or "").lower() == email.lower()),
            None,
        )

    async def new_contact(query: str, inp: OutreachInput, config: RunnableConfig) -> dict:
        """Someone not in my contacts and no profile: add them from what I said in chat."""
        name = query if query and not EMAIL_LIKE.fullmatch(query) else ""
        if not name:
            name = str(
                interrupt(
                    {
                        "kind": "question",
                        "question": "I don't know this person yet. What's their full name "
                        "(and company)?",
                    }
                )
            ).strip()
            if not name:
                return {"skip_reason": "no name given"}
        email = inp.email  # regex-extracted from my words; never model-written
        if not email:
            answer = str(
                interrupt(
                    {
                        "kind": "question",
                        "question": f"{name} isn't in my contacts. What's their email "
                        "address? (leave empty to stop)",
                    }
                )
            )
            m = EMAIL_RE.search(answer)
            if not m:
                return {"skip_reason": "no email address given"}
            email = m.group(0).lower()
        if known := await by_email(email, config):  # it's someone I already have
            return {"contact": known["contact"], "outreach": known["outreach"] or {}}
        first, last = split_name(name)
        fields = {
            "name": name,
            "first_name": first,
            "last_name": last,
            "company": inp.company,
            "title": inp.title,
            "email": email,
        }
        about = inp.about if inp.about and not is_command(inp.about) else None
        parsed = {"source": "chat", **({"about": about} if about else {})}
        up = await tools.call(
            "contacts.upsert", {"fields": fields, "parsed": parsed}, config=config
        )
        return {"contact": up["contact"], "outreach": up["outreach"] or {}}

    async def from_profile(profile: str, inp: OutreachInput, config: RunnableConfig) -> dict:
        source_pdf = None
        if looks_like_path(profile):
            path = str(resolve_profile_path(profile, settings.paths.linkedin_pdfs))
            name = "pdf.extract" if path.lower().endswith(".pdf") else "fs.read_text"
            text = await tools.call(name, {"path": path}, config=config)
            source_pdf = path
        else:
            text = profile
        cats = [c["category"] for c in await categories(config)]
        msgs = [
            SystemMessage(
                content=load_prompt(__file__, "parse_profile.md").format(
                    categories="\n".join(f"- {c}" for c in cats)
                )
            ),
            HumanMessage(content=text[:6000]),
        ]
        try:
            parsed = await structured(
                ctx.gateway,
                ParsedProfile,
                msgs,
                node="outreach_parse",
                config=config,
                thinking=ctx.thinking("outreach_parse"),
            )
        except StructuredOutputError as e:
            return {"skip_reason": f"could not read the profile ({e.last_error})"}
        p = parsed.model_dump()
        # regexes beat a small model for exact strings; never accept an email not in the text
        found_emails = [e.lower() for e in EMAIL_RE.findall(text)]
        p["email"] = inp.email or (p["email"].lower() if p.get("email") in found_emails else None)
        if p["email"] is None and found_emails:
            p["email"] = found_emails[0]
        if m := LINKEDIN_RE.search(text):
            p["linkedin_url"] = "https://" + m.group(0).split("://")[-1]
        if p.get("category") not in cats:
            p["category"] = cats[0] if cats else None
        if not (p.get("first_name") or p.get("last_name")):
            return {"skip_reason": "could not find the person's name in the profile"}
        fields = {
            k: p.get(k)
            for k in ("first_name", "last_name", "title", "company", "email", "linkedin_url")
        }
        up = await tools.call(
            "contacts.upsert",
            {"fields": fields, "source_pdf": source_pdf, "parsed": p},
            config=config,
        )
        return {"contact": up["contact"], "outreach": up["outreach"] or {}, "profile": p}

    # ----- what -------------------------------------------------------------------------

    async def decide(state: State, config: RunnableConfig) -> dict:
        if state.get("skip_reason"):
            return {}
        outreach = state.get("outreach") or {}
        contact = state["contact"]
        # a reply in Gmail means stop, whatever the stored status says
        if (
            contact.get("email")
            and outreach.get("status") not in (None, "new")
            and "gmail.search_threads" in REGISTRY
            and "gmail.search_threads" in tools.allowed
        ):
            since = parse_when(outreach.get("last_sent_at"))
            query = f"from:{contact['email']}"
            if since:  # Gmail's after: takes epoch seconds
                query += f" after:{int(since.timestamp())}"
            try:
                hits = await tools.call(
                    "gmail.search_threads", {"query": query, "max_results": 10}, config=config
                )
            except Exception:
                hits = []
            if any(
                is_reply(h, contact["email"], since, outreach.get("gmail_thread_id")) for h in hits
            ):
                updated = await tools.call(
                    "outreach.update",
                    {
                        "contact_id": contact["id"],
                        "changes": {"status": "replied"},
                        "note": "reply found in Gmail",
                    },
                    config=config,
                )
                return {"outreach": updated, "skip_reason": "they already replied"}
        inp = OutreachInput.model_validate(state["input"])
        want = (
            "follow_up"
            if inp.want_follow_up and not inp.want_reach_out
            else "reach_out"
            if inp.want_reach_out and not inp.want_follow_up
            else None
        )
        step, reason = decide_step(
            outreach,
            datetime.now(UTC),
            manual=not inp.scheduled,
            asked_now=inp.now,
            want=want,
            again_days=settings.outreach.reach_out_again_days,
        )
        if step is None and not inp.scheduled and reason.startswith("next follow-up is not due"):
            reason += ' (say "follow up now" to send it today)'
        if step is None:
            return {"skip_reason": reason}
        return {"step": step}

    def after_decide(state: State) -> str:
        return "finish" if state.get("skip_reason") else "ensure_email"

    async def ensure_email(state: State, config: RunnableConfig) -> dict:
        contact = state["contact"]
        if contact.get("email"):
            return {}
        answer = str(
            interrupt(
                {
                    "kind": "question",
                    "question": f"What is {contact['name']}'s email address? (leave empty to stop)",
                }
            )
        )
        m = EMAIL_RE.search(answer)
        if not m:
            return {"skip_reason": "no email address given"}
        email = m.group(0).lower()
        if known := await by_email(email, config):
            # same person saved twice: use the one that has the email and its history
            return {"contact": known["contact"], "outreach": known["outreach"] or {}, "step": ""}
        up = await tools.call(
            "contacts.upsert",
            {"fields": {"email": email}, "contact_id": contact["id"]},
            config=config,
        )
        return {"contact": up["contact"]}

    def after_email(state: State) -> str:
        if state.get("skip_reason"):
            return "finish"
        return "decide" if not state.get("step") else "ensure_details"  # switched contact

    async def ensure_details(state: State, config: RunnableConfig) -> dict:
        """The templates say "your work as <title> at <company>": ask for missing ones."""
        contact = state["contact"]
        if state.get("step") != "reach_out" or (contact.get("title") and contact.get("company")):
            return {}  # follow-up templates do not use them; render is still checked for blanks
        answer = str(
            interrupt(
                {
                    "kind": "question",
                    "question": f"What is {contact['name']}'s role and company? The email says "
                    '"your work as <role> at <company>". e.g. "Senior ML Engineer at Acme" '
                    "(leave empty to stop)",
                }
            )
        ).strip()
        title, company = parse_role(answer)
        title = contact.get("title") or title
        company = contact.get("company") or company
        if not (title and company):
            return {"skip_reason": "the email needs their role and company"}
        up = await tools.call(
            "contacts.upsert",
            {"fields": {"title": title, "company": company}, "contact_id": contact["id"]},
            config=config,
        )
        return {"contact": up["contact"]}

    def after_details(state: State) -> str:
        return "finish" if state.get("skip_reason") else "pick_resume"

    async def pick_resume(state: State, config: RunnableConfig) -> dict:
        """Pick the resume for this person (its own step). A first email asks which job it is
        for and what they do, unless I said; follow-ups reuse the first email's resume."""
        inp = OutreachInput.model_validate(state["input"])
        contact, step = state["contact"], state.get("step")
        stored = (state.get("outreach") or {}).get("resume_file")
        if step != "reach_out" and stored and Path(stored).is_file() and not inp.resume:
            emit_custom(
                {
                    "type": "progress",
                    "message": f"resume: {Path(stored).name} (same as the first email)",
                }
            )
            return {
                "resume": {
                    "path": stored,
                    "variant": Path(stored).stem,
                    "reason": "same as the first email",
                }
            }
        batch = state.get("batch") or {}
        job = batch.get("job") if batch else await job_text(inp, config)
        if (
            job is None
            and not batch
            and step == "reach_out"
            and not inp.scheduled
            and not (inp.resume or inp.resume_file)
            and settings.outreach.resume.enabled
        ):
            first = contact.get("first_name") or split_name(contact["name"])[0] or "they"
            at = f" at {contact['company']}" if contact.get("company") else ""
            answer = str(
                interrupt(
                    {
                        "kind": "question",
                        "question": f"Which job is this email for{at}, and what does {first} do? "
                        "I'll pick the resume from it. e.g. \"Perception ML Engineer role; "
                        'she leads the tracking team", or paste the job description or a path '
                        "to it. (Enter to skip)",
                    }
                )
            ).strip()
            job = await job_text(inp.model_copy(update={"job": answer}), config) if answer else ""
        got = await choose_resume(contact, state.get("profile") or {}, inp, config, job=job or "")
        if got is None:
            emit_custom({"type": "progress", "message": "resume: the template's default"})
            return {"resume": {}}
        sent_as = resume_pick.attachment_name(
            settings.outreach.resume.rename, state["contact"].get("company"), got.path
        )
        emit_custom(
            {
                "type": "progress",
                "message": f"resume: {got.path.name} ({got.reason})"
                + (f", sent as {sent_as}" if sent_as and sent_as != got.path.name else ""),
            }
        )
        role_template = resume_pick.role_template(job, settings.outreach.resume) if job else None
        return {
            "resume": {
                "path": str(got.path),
                "variant": got.variant,
                "reason": got.reason,
                "template": role_template,
            }
        }

    def after_draft(state: State) -> str:
        return "finish" if state.get("skip_reason") else "approve"

    async def draft(state: State, config: RunnableConfig) -> dict:
        contact, step = state["contact"], state["step"]
        outreach = state.get("outreach") or {}
        profile = state.get("profile") or {}
        cats = [c["category"] for c in await categories(config)]
        r = state.get("resume") or {}
        resume = resume_pick.Pick(Path(r["path"]), r["variant"], r["reason"]) if r else None
        resume_hint = settings.outreach.resume.template_for.get(resume.variant) if resume else None
        from_role = bool(r) and r.get("reason", "").startswith("the job")
        role_hint = r.get("template") if r else None  # from the role I named
        category = (
            pick_category(profile.get("template_hint"), cats)
            # a role I named this time beats the first email's template ("perception" -> CV)
            or pick_category(role_hint, cats)
            or (pick_category(resume_hint, cats) if from_role else None)
            or outreach.get("category")  # a follow-up keeps the first email's template
            or pick_category(resume_hint, cats)
            or profile.get("category")
        )
        if category not in cats:
            category = cats[0]
        personal = None
        notes = await chat_notes(contact, config)
        # only real facts (LinkedIn profile, or what I said about them) start a personal line;
        # past-chat notes can enrich it but never trigger it
        if step == "reach_out" and profile.get("facts"):
            personal = await personal_line(profile, notes, config)
        first, last = contact.get("first_name"), contact.get("last_name")
        if not first:
            first, last = split_name(contact["name"])
        rendered = await tools.call(
            "coldmail.render_template",
            {
                "category": category,
                "kind": "reach_out" if step == "reach_out" else "follow_up",
                "contact_fields": {
                    "first_name": first,
                    "last_name": last,
                    "title": contact.get("title"),
                    "company": contact.get("company"),
                    "email": contact.get("email"),
                },
                "personal_line": personal,
            },
            config=config,
        )
        attachment = str(resume.path) if resume else rendered.get("attachment_path")
        if blanks := template_blanks(rendered["subject"] + "\n" + rendered["body"]):
            return {"skip_reason": f"the template has empty fields ({blanks}); add the details"}
        name = (
            resume_pick.attachment_name(
                settings.outreach.resume.rename, contact.get("company"), Path(attachment)
            )
            if attachment
            else None
        )
        return {
            "draft": {
                "category": category,
                "subject": rendered["subject"],
                "body": rendered["body"],
                "attachment_path": attachment,
                "attachment_name": name,
                "resume_reason": (
                    f"{Path(attachment).name}: {resume.reason}" if resume and attachment else None
                ),
                "chat_notes": notes,
            }
        }

    async def job_text(inp: OutreachInput, config: RunnableConfig) -> str | None:
        """The job I'm writing about, as text (a JD file is read). None if I said nothing."""
        job = (inp.job or "").strip()
        if not job:
            return None
        if looks_like_path(job):
            path = str(Path(job).expanduser())
            try:
                name = "pdf.extract" if path.lower().endswith(".pdf") else "fs.read_text"
                return str(await tools.call(name, {"path": path}, config=config))[:6000]
            except Exception as e:
                log.info("job file not read: %s", e.__class__.__name__)
        return job[:6000]

    async def search_pick(
        query: str, allowed: list[str], found: dict[str, Path], config: RunnableConfig
    ) -> str | None:
        """The best of `allowed` for `query` by the resume index (keywords + meaning)."""
        if not query.strip() or not allowed or "resumes.search" not in tools.allowed:
            return None
        try:
            await tools.call("resumes.index", {}, config=config)
            hits = await tools.call("resumes.search", {"query": query}, config=config)
        except Exception as e:
            log.info("resume search skipped: %s", e.__class__.__name__)
            return None
        ok = {str(found[v].resolve()): v for v in allowed}
        for h in hits:
            if v := ok.get(str(Path(h["file_path"]).expanduser().resolve())):
                return v
        return None

    async def content_pick(
        query: str, found: dict[str, Path], config: RunnableConfig
    ) -> tuple[str, float, float] | None:
        """The resume whose content is closest to `query` (keywords + meaning), only when it
        clearly leads the next distinct one. Identical copies score the same: counted once."""
        if "resumes.search" not in tools.allowed:
            return None
        try:
            await tools.call("resumes.index", {}, config=config)
            hits = await tools.call("resumes.search", {"query": query}, config=config)
        except Exception as e:
            log.info("resume content search skipped: %s", e.__class__.__name__)
            return None
        ok = {str(p.resolve()): v for v, p in found.items()}
        ranked, seen = [], set()
        for h in hits:
            v = ok.get(str(Path(h["file_path"]).expanduser().resolve()))
            key = (h["score"], h["keyword"])
            if v is None or key in seen:
                continue
            seen.add(key)
            ranked.append((v, float(h["score"])))
        if not ranked:
            return None
        best, top = ranked[0]
        runner_up = max((sc for _, sc in ranked[1:]), default=0.0)
        return (best, top, runner_up) if top - runner_up >= CONTENT_MARGIN else None

    async def label_pick(text: str, found: dict[str, Path], config: RunnableConfig) -> str | None:
        """My role resume whose label (name + focus words) is closest in meaning to `text`,
        only with a clear winner: a CEO's or a recruiter's title is close to none of them."""
        if "resumes.closest_focus" not in tools.allowed:
            return None
        try:
            ranked = await tools.call("resumes.closest_focus", {"text": text}, config=config)
        except Exception as e:
            log.info("resume label match skipped: %s", e.__class__.__name__)
            return None
        ranked = [r for r in ranked if r["variant"] in found]
        if not ranked:
            return None
        top = ranked[0]["score"]
        runner_up = ranked[1]["score"] if len(ranked) > 1 else 0.0
        if top >= LABEL_MIN and top - runner_up >= LABEL_MARGIN:
            return ranked[0]["variant"]
        return None

    async def choose_resume(
        contact: dict, profile: dict, inp: OutreachInput, config: RunnableConfig, job: str = ""
    ) -> resume_pick.Pick | None:
        """The resume from my resume folders that fits this person and job (resume_pick.py)."""
        rc = settings.outreach.resume
        if inp.resume_file:  # the resume matcher already chose, for a job description
            path = Path(inp.resume_file).expanduser()
            return resume_pick.Pick(path, path.stem, "chosen by the resume matcher")
        folders = rc.folders or ([settings.paths.resumes] if settings.paths.resumes else [])
        if not rc.enabled or not folders:
            return None
        found = resume_pick.variants([Path(f).expanduser() for f in folders])
        if not found:
            return None

        def pick(v: str, why: str) -> resume_pick.Pick:
            return resume_pick.Pick(found[v], v, why)

        if inp.resume and (v := resume_pick.by_name(inp.resume, found)) is not None:
            return pick(v, "you asked for it")
        company, title = contact.get("company"), contact.get("title") or ""
        facts = " ".join(str(f) for f in [*profile.get("facts", []), inp.about or ""] if f)
        short_job = job[:300]
        # 1. a resume made for their company; with several, the one that fits the job
        mine = resume_pick.company_variants(company, found, rc)
        if mine:
            m = resume_pick.for_company(company, found, rc, person=f"{short_job}. {title}. {facts}")
            if m and "role fits" in m[1]:
                return pick(*m)
            if len(mine) > 1 and job and (v := await search_pick(job, mine, found, config)):
                return pick(v, f"made for {company}, closest to the job")
            if m:
                return pick(*m)
        # 2. the job, then their title, then what they do: my role resumes' focus words
        #    (typos allowed), else the closest role by meaning. My resumes share most of their
        #    text, so comparing whole resumes can't tell them apart; their labels can.
        #    With no role resumes (only ones tailored to past jobs), their content decides.
        tech_title = "" if NON_TECH_TITLE.search(title) else title
        roles = resume_pick.has_role_resumes(found, rc)
        for text, what in ((job, "the job"), (tech_title, "their title"), (facts, "what they do")):
            if not text:
                continue
            if not roles:
                if got := await content_pick(text, found, config):
                    v, top, runner_up = got
                    return pick(v, f"{what}: closest by content ({top:.2f} vs {runner_up:.2f})")
                continue
            if m := resume_pick.by_focus(text[:300], found, rc):
                return pick(m[0], f"{what} mentions {m[1]}")
            if v := await label_pick(text, found, config):
                return pick(v, f"{what} is closest to {v} (meaning)")
        sector = resume_pick.sector_of(company, settings.sectors)
        if sector and (v := rc.sector_focus.get(sector)) in found:
            return pick(v, f"{company} is in {sector.replace('_', ' ')}")
        if rc.default in found:
            return pick(rc.default, "default (nothing more specific matched)")
        if not rc.default and (v := resume_pick.newest(found)):
            return pick(v, "your newest resume (nothing more specific stood out)")
        return None

    async def chat_notes(contact: dict, config: RunnableConfig) -> list[str]:
        """What I said about this person in past chats (not outreach's own send reports).
        A hit counts only if it names them: last name plus first name or company."""
        if "chats.search" not in tools.allowed or not settings.chat_memory.enabled:
            return []
        first, last = contact.get("first_name"), contact.get("last_name")
        if not first:
            first, last = split_name(contact["name"])
        if not last:
            return []
        company = contact.get("company") or ""
        try:
            hits = await tools.call(
                "chats.search",
                {
                    "query": " ".join(x for x in (first, last, company) if x),
                    "k": 6,
                    "kind": "turn",
                    "exclude_intents": ["cold_email"],
                },
                config=config,
            )
        except Exception:
            return []
        notes = []
        for h in hits:
            low = h["content"].lower()
            names_them = last.lower() in low and (
                (first and first.lower() in low) or (company and company.lower() in low)
            )
            if names_them:
                user = h["content"].split("\nAssistant:", 1)[0].removeprefix("User: ")
                notes.append(f"{h['at'][:10]}: {user[:300]}")
        return notes[:3]

    async def personal_line(profile: dict, notes: list[str], config: RunnableConfig) -> str | None:
        facts = "\n".join(f"- {f}" for f in profile.get("facts", [])[:3])
        who = ", ".join(x for x in (profile.get("title"), profile.get("company")) if x)
        if notes:
            facts += "\nWhat I said about them in past chats:\n" + "\n".join(
                f"- {n}" for n in notes
            )
        system = load_prompt(__file__, "personal_line.md")
        if block := skills_block(settings.paths.skills, NAME, f"personal line {who}"):
            system += "\n\n" + block
        msgs = [
            SystemMessage(content=system),
            HumanMessage(content=f"Person: {who}\nFacts:\n{facts}"),
        ]
        cfg = config if settings.langfuse.trace_drafts else without_tracing(config)
        msg = await ctx.gateway.ainvoke(
            msgs,
            node="outreach_personal_line",
            config=cfg,
            thinking=ctx.thinking("outreach_personal_line"),
            tags=(STRUCTURED_TAG,),  # drafts are shown in the approval, not streamed
        )
        line = str(msg.content).strip().strip('"').strip()
        line = line.splitlines()[0].strip() if line else ""
        if line and not grounded(line, [*profile.get("facts", []), *notes]):
            log.info("personal line dropped: not supported by the facts")
            return None
        return line or None

    # ----- several people at a company --------------------------------------------------

    def start_route(state: State) -> str:
        inp = OutreachInput.model_validate(state["input"])
        one_person = inp.contact_id is not None or inp.email or (inp.profile or "").strip()
        return "choose_people" if inp.batch and not one_person else "resolve"

    async def choose_people(state: State, config: RunnableConfig) -> dict:
        """List my contacts at the company and ask who to email."""
        inp = OutreachInput.model_validate(state["input"])
        # a small model may file "Zoox" under the person; with no person in a batch, it's the company
        company = (inp.company or inp.contact or "").strip()
        if not company:
            company = str(
                interrupt(
                    {
                        "kind": "question",
                        "question": "Which company's people should I email? (Enter to stop)",
                    }
                )
            ).strip()
            if not company:
                return {"skip_reason": "no company given"}
        args = {"company": company, "limit": BATCH_LIST}
        found = await tools.call(
            "contacts.search", {**args, "title": inp.title} if inp.title else args, config=config
        )
        if inp.title and not found["total"]:  # "the recruiters at X": none, so show everyone
            found = await tools.call("contacts.search", args, config=config)
        rows = found["contacts"]
        if not rows:
            return {
                "skip_reason": f"you have no contacts at {company} yet; add one with "
                f'"reach out to <name> at {company}, <email>"'
            }
        listing = "\n".join(
            f"{i}. {c['name']} · {c.get('title') or 'no title'} · {people_status(c)}"
            for i, c in enumerate(rows, 1)
        )
        more = f" (showing {len(rows)} of {found['total']})" if found["total"] > len(rows) else ""
        answer = str(
            interrupt(
                {
                    "kind": "question",
                    "question": f"People at {company}{more}:\n{listing}\n\nWho should I email? "
                    'Numbers (1,3,5 or 2-4), "all", or "new" for the ones not emailed yet. '
                    "Each gets their own draft and resume, and waits for your approval. "
                    "(Enter to stop)",
                }
            )
        )
        picked = parse_selection(answer, rows)
        if not picked:
            return {"skip_reason": "nobody picked"}
        return {
            "queue": [rows[i]["id"] for i in picked],
            "batch": {"company": rows[picked[0]].get("company") or company, "job": None},
            "people": [],
        }

    def after_choose(state: State) -> str:
        return "finish" if state.get("skip_reason") else "ask_role"

    async def ask_role(state: State, config: RunnableConfig) -> dict:
        """One question for the whole batch: the role, so each resume fits it and the person."""
        inp = OutreachInput.model_validate(state["input"])
        batch = dict(state["batch"])
        job = await job_text(inp, config)
        if job is None and settings.outreach.resume.enabled:
            n = len(state.get("queue") or [])
            answer = str(
                interrupt(
                    {
                        "kind": "question",
                        "question": f"Which role at {batch['company']} are these {n} email(s) "
                        "about? I'll pick each person's resume from it and their title. "
                        'e.g. "Perception ML Engineer", or paste the job description or a path '
                        "to it. (Enter to skip: I'll go by each person's title)",
                    }
                )
            ).strip()
            job = await job_text(inp.model_copy(update={"job": answer}), config) if answer else ""
        batch["job"] = job or ""
        return {"batch": batch}

    async def next_person(state: State, config: RunnableConfig) -> dict:
        """Load the next person and clear what belonged to the one before."""
        inp = OutreachInput.model_validate(state["input"])
        queue = list(state.get("queue") or [])
        cid = queue.pop(0)
        got = await tools.call("outreach.get", {"contact_id": cid}, config=config)
        n = len(state.get("people") or []) + 1
        total = n + len(queue)
        emit_custom(
            {"type": "progress", "message": f"person {n} of {total}: {got['contact']['name']}"}
        )
        return {
            "queue": queue,
            "contact": got["contact"],
            "outreach": got["outreach"] or {},
            "profile": {"template_hint": inp.template} if inp.template else {},
            "skip_reason": "",
            "step": "",
            "draft": {},
            "decision": {},
            "resume": {},
            "revisions": 0,
            "result": {},
        }

    def after_finish(state: State) -> str:
        return "collect" if state.get("batch") else END

    async def collect(state: State) -> dict:
        """Keep this person's result; go on to the next one, or wrap up the batch."""
        people = [*(state.get("people") or []), state.get("result") or {}]
        queue = list(state.get("queue") or [])
        if (state.get("result") or {}).get("action") == "limit":
            queue = []  # the daily limit stops the rest too
        if queue:
            return {"people": people, "queue": queue}
        actions = [p.get("action") for p in people]
        overall = next(
            (a for a in ("sent", "dry_run", "rejected", "limit", "failed") if a in actions),
            "skipped",
        )
        r = OutreachResult(
            action=overall,  # type: ignore[arg-type]
            company=state["batch"]["company"],
            people=people,
        )
        return {"people": people, "queue": [], "result": r.model_dump()}

    def after_collect(state: State) -> str:
        return "next_person" if state.get("queue") else END

    # ----- approval & send --------------------------------------------------------------

    async def approve(state: State) -> dict:
        contact, d, step = state["contact"], state["draft"], state["step"]
        tool_args = {
            "to": contact["email"],
            "subject": d["subject"],
            "body": d["body"],
            "attachment_path": d.get("attachment_path"),
        }
        if d.get("attachment_name"):
            tool_args["attachment_name"] = d["attachment_name"]
        # a (fresh) first email starts a new thread
        thread_id = (
            None if step == "reach_out" else (state.get("outreach") or {}).get("gmail_thread_id")
        )
        label = {
            "reach_out": "first email",
            "follow_up_1": "follow-up 1",
            "follow_up_2": "follow-up 2",
        }[step]
        decision = interrupt(
            Sealed(
                kind="send_email",
                tool=SEND_TOOL,
                tool_args=tool_args,
                edit_field="body",
                display={
                    "contact": f"{contact['name']} ({contact.get('company') or '?'})",
                    "step": label,
                    "category": d["category"],
                    "thread_id": thread_id,
                    "past_chats": d.get("chat_notes") or [],
                    "resume": d.get("resume_reason"),
                },
                note=" · ".join(
                    n
                    for n in (
                        d.get("revision_note"),
                        "DRY RUN: nothing will be sent" if settings.outreach.dry_run else None,
                    )
                    if n
                )
                or None,
                revisable=state.get("revisions", 0) < MAX_REVISIONS,
            )
        )
        if not isinstance(decision, dict):
            decision = {"decision": "rejected"}
        return {
            "decision": {
                k: decision.get(k)
                for k in ("decision", "token", "tool_args", "approval_id", "instruction")
            }
        }

    def after_approve(state: State) -> str:
        d = state.get("decision") or {}
        if d.get("decision") == "revised" and d.get("instruction"):
            return "revise"
        return (
            "send" if d.get("decision") in ("approved", "edited") and d.get("token") else "finish"
        )

    async def revise(state: State, config: RunnableConfig) -> dict:
        """Edit the draft as I asked (the rest stays as is), then show me the card again."""
        d, profile = dict(state["draft"]), state.get("profile") or {}
        instruction = (state.get("decision") or {}).get("instruction") or ""
        facts = "\n".join(f"- {f}" for f in profile.get("facts", [])[:5]) or "(none)"
        system = load_prompt(__file__, "revise.md")
        if block := skills_block(settings.paths.skills, NAME, f"revise email {instruction}"):
            system += "\n\n" + block
        focus = focus_phrase(instruction, d["body"])
        removing = is_removal(instruction)
        request = revise_request(d["body"], d["subject"], facts, instruction, focus)
        cfg = config if settings.langfuse.trace_drafts else without_tracing(config)
        d.pop("revision_note", None)
        result, problem = None, ""
        for _ in range(2):  # one retry, told what was wrong
            content = request + (f"\n\nYour last answer was wrong: {problem}" if problem else "")
            msgs = [SystemMessage(content=system), HumanMessage(content=content)]
            try:
                out = await structured(
                    ctx.gateway, Revision, msgs, node="outreach_revise", config=cfg, thinking=False
                )
            except StructuredOutputError:
                problem = "it was not valid JSON."
                continue
            body, applied, missed = apply_edits(
                d["body"], out.edits, add_only=is_addition(instruction)
            )
            problem = check_revision(d["body"], body, applied, focus, removing)
            if not problem:
                result = (out, body, applied, missed)
                break
            log.info("revision rejected: %s", problem)
        if result is None and focus and removing and (body := remove_phrase(d["body"], focus)):
            applied = [focus]
            result = (Revision(), body, applied, [])
        if result is None:
            d["revision_note"] = (
                f"Couldn't make that change{f' to {focus!r}' if focus else ''}; nothing "
                "changed. Rephrase (quote the words) or [e]dit."
            )
            return {"draft": d, "revisions": state.get("revisions", 0) + 1, "decision": {}}
        out, body, applied, missed = result
        subject = (out.subject or "").strip()
        subject_changed = bool(subject) and subject != d["subject"]
        d["body"] = body
        if subject_changed:
            d["subject"] = subject
        d["revision_note"] = revision_note(len(applied), missed, subject_changed)
        return {"draft": d, "revisions": state.get("revisions", 0) + 1, "decision": {}}

    async def send(state: State, config: RunnableConfig) -> dict:
        contact, step = state["contact"], state["step"]
        dec = state["decision"]
        args = dict(dec.get("tool_args") or {})
        dry = settings.outreach.dry_run
        if not dry:
            sent_today = await tools.call("outreach.sends_today", {}, config=config)
            if sent_today >= settings.outreach.max_sends_per_day:
                return done(
                    state,
                    "limit",
                    f"daily limit reached ({sent_today}/{settings.outreach.max_sends_per_day})",
                )
        # one send per step per state: a retry can't double-send, a fresh reach-out later can
        prev = (state.get("outreach") or {}).get("last_sent_at") or "first"
        key = f"send:{contact['id']}:{step}:{prev}"
        if dry:  # dry runs never block the real send later
            key = f"dry:{key}:{dec.get('approval_id')}"
        try:
            res = await tools.call(
                SEND_TOOL,
                args,
                approval_token=dec.get("token"),
                idempotency_key=key,
                config=config,
            )
        except ToolRejected as e:
            return done(state, "failed", str(e))
        except Exception as e:
            return done(state, "failed", f"{e.__class__.__name__}: {e}")
        cid = contact["id"]
        if res.get("dry_run") or dry:
            await tools.call(
                "outreach.update",
                {
                    "contact_id": cid,
                    "changes": {},
                    "note": f"dry run: would send {step} '{args.get('subject')}'",
                },
                config=config,
            )
            return done(state, "dry_run", "dry run: nothing was sent")
        now = datetime.now(UTC)
        status = STEP_STATUS[step]
        nxt = next_follow_up(now, status, settings.outreach.follow_up_days)
        outreach = state.get("outreach") or {}
        changes = {
            "status": status,
            "last_sent_at": now.isoformat(),
            "next_follow_up_at": nxt.isoformat() if nxt else None,
            "category": state["draft"]["category"],
            "template": "reach_out" if step == "reach_out" else "follow_up",
            **(
                {"resume_file": state["draft"].get("attachment_path")}
                if step == "reach_out" and state["draft"].get("attachment_path")
                else {}
            ),
            "gmail_thread_id": res.get("thread_id")
            if step == "reach_out"
            else outreach.get("gmail_thread_id") or res.get("thread_id"),
        }
        updated = await tools.call(
            "outreach.update",
            {
                "contact_id": cid,
                "changes": changes,
                "note": f"sent {step}"
                + (" (again)" if step == "reach_out" and outreach.get("last_sent_at") else ""),
            },
            config=config,
        )
        return {
            **done({**state, "outreach": updated}, "sent", thread_id=res.get("thread_id")),
            "outreach": updated,
        }

    async def finish(state: State, config: RunnableConfig) -> dict:
        if state.get("result"):
            return {}
        if state.get("skip_reason"):
            return done(state, "skipped", state["skip_reason"])
        d = state.get("decision") or {}
        if d.get("decision") == "rejected":
            if (state.get("step") or "").startswith("follow_up"):
                # stop asking every morning; I can still ask for this follow-up in chat
                await tools.call(
                    "outreach.update",
                    {
                        "contact_id": state["contact"]["id"],
                        "changes": {"next_follow_up_at": None},
                        "note": f"{state['step']} draft rejected; no automatic follow-ups",
                    },
                    config=config,
                )
            return done(state, "rejected", "you rejected the draft")
        return done(state, "failed", "approval did not include a token")

    g = StateGraph(State)
    for name, fn in [
        ("resolve", resolve),
        ("decide", decide),
        ("ensure_email", ensure_email),
        ("ensure_details", ensure_details),
        ("pick_resume", pick_resume),
        ("draft", draft),
        ("approve", approve),
        ("revise", revise),
        ("send", send),
        ("finish", finish),
        ("choose_people", choose_people),
        ("ask_role", ask_role),
        ("next_person", next_person),
        ("collect", collect),
    ]:
        g.add_node(name, fn)
    g.add_conditional_edges(START, start_route, ["choose_people", "resolve"])
    g.add_conditional_edges("choose_people", after_choose, ["finish", "ask_role"])
    g.add_edge("ask_role", "next_person")
    g.add_edge("next_person", "decide")
    g.add_edge("resolve", "decide")
    g.add_conditional_edges("decide", after_decide, ["finish", "ensure_email"])
    g.add_conditional_edges("ensure_email", after_email, ["finish", "decide", "ensure_details"])
    g.add_conditional_edges("ensure_details", after_details, ["finish", "pick_resume"])
    g.add_edge("pick_resume", "draft")
    g.add_conditional_edges("draft", after_draft, ["finish", "approve"])
    g.add_conditional_edges("approve", after_approve, ["send", "revise", "finish"])
    g.add_edge("revise", "approve")
    g.add_edge("send", "finish")
    g.add_conditional_edges("finish", after_finish, ["collect", END])
    g.add_conditional_edges("collect", after_collect, ["next_person", END])
    return g.compile(checkpointer=checkpointer, name=NAME)


def summarize(result: dict) -> str:
    r = OutreachResult.model_validate(result)
    if r.people:
        lines = [f"People at {r.company}:"]
        lines += [f"- {summarize(p)}" for p in r.people]
        return "\n".join(lines)
    who = r.name or "the contact"
    if r.company:
        who += f" ({r.company})"
    step = {
        "reach_out": "first email",
        "follow_up_1": "follow-up 1",
        "follow_up_2": "follow-up 2",
    }.get(r.step or "", r.step or "")
    if r.action == "sent":
        return f'Sent the {step} to {who} <{r.email}>: "{r.subject}". Status: {r.status}.'
    if r.action == "dry_run":
        return (
            f"Dry run: the {step} to {who} <{r.email}> was approved but not sent "
            f"(outreach.dry_run is on)."
        )
    if r.action == "rejected":
        return f"Not sent: you rejected the {step} to {who}."
    if r.action == "limit":
        return f"Not sent to {who}: {r.reason}."
    if r.action == "skipped":
        return f"Nothing to send to {who}: {r.reason}."
    return f"Sending to {who} failed: {r.reason}"


def people_status(c: dict) -> str:
    from app.agents.contact_finder.graph import STATUS_LABEL

    label = STATUS_LABEL.get(c.get("status") or "new", c.get("status") or "new")
    if c.get("last_sent_at"):
        label += f" {str(c['last_sent_at'])[:10]}"
    return label if c.get("email") else label + " · no email"


def parse_selection(answer: str, rows: list[dict]) -> list[int]:
    """'1,3, 5-7' / 'all' / 'new' -> row indexes (0-based), in list order, no repeats."""
    a = answer.strip().lower()
    if not a:
        return []
    if a in ("all", "everyone", "all of them"):
        return list(range(len(rows)))
    if a in ("new", "not contacted", "not emailed"):
        return [i for i, c in enumerate(rows) if (c.get("status") or "new") == "new"]
    out: list[int] = []
    for lo, hi in re.findall(r"(\d+)(?:\s*-\s*(\d+))?", a):
        for n in range(int(lo), int(hi or lo) + 1):
            if 1 <= n <= len(rows) and n - 1 not in out:
                out.append(n - 1)
    return out


def parse_when(value: Any) -> datetime | None:
    """A stored timestamp or an email Date header -> aware datetime (None if unknown)."""
    from email.utils import parsedate_to_datetime

    if not value:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    try:
        dt = datetime.fromisoformat(str(value))
    except ValueError:
        try:
            dt = parsedate_to_datetime(str(value))
        except (TypeError, ValueError):
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def is_reply(hit: dict, email: str, since: datetime | None, thread_id: str | None) -> bool:
    """A Gmail thread counts as their reply only if its latest message is from them AND it
    came after my last send (or is a later message in the thread my email started). Older
    mail from the same address, e.g. my own second account, is not a reply."""
    if (hit.get("from_email") or "").lower() != email.lower():
        return False
    if thread_id and hit.get("thread_id") == thread_id:
        return int(hit.get("message_count") or 0) > 1
    when = parse_when(hit.get("date"))
    return bool(since and when and when > since)


COMMAND_RE = re.compile(
    r"^\W*(?:let'?s|please|can you|could you|i want to|i'd like to)?\s*"
    r"(?:e-?mail|mail|message|write to|reach out|contact|send|follow up)\b",
    re.I,
)


def is_command(text: str) -> bool:
    """'Let's mail jdoe acme' is my instruction, not a fact about the person."""
    return bool(COMMAND_RE.match(text.strip()))


# ---- revising a draft by targeted edits ----------------------------------------------------

SENTENCE_RE = re.compile(r"[^.!?\n]+(?:[.!?]+[\"')\]]*|$)")


def _norm(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"')
    return re.sub(r"\s+", " ", text.replace("\u201d", '"')).strip().lower()


def _sentence_spans(body: str) -> list[tuple[int, int]]:
    spans = []
    for m in SENTENCE_RE.finditer(body):
        start, end = m.start(), m.end()
        while start < end and body[start] in " \t":
            start += 1
        if body[start:end].strip():
            spans.append((start, end))
    return spans


def _locate(body: str, find: str) -> tuple[int, int] | None:
    """Where `find` is in the body: an exact unique match, else the one sentence (or run of
    up to three sentences on a line) that is clearly the closest. None if unsure."""
    import difflib

    if body.count(find) == 1:
        i = body.index(find)
        return i, i + len(find)
    if body.count(find) > 1:
        return None
    target = _norm(find)
    if not target:
        return None
    spans = _sentence_spans(body)
    scored: list[tuple[float, tuple[int, int]]] = []
    for i in range(len(spans)):
        for j in range(i, min(i + 3, len(spans))):
            start, end = spans[i][0], spans[j][1]
            if "\n" in body[start:end].strip():
                break
            ratio = difflib.SequenceMatcher(None, target, _norm(body[start:end])).ratio()
            scored.append((ratio, (start, end)))
    if not scored:
        return None
    scored.sort(key=lambda t: t[0], reverse=True)
    best, span = scored[0]
    if best < 0.8:
        return None
    rivals = [s for r, s in scored[1:] if r > best - 0.05 and not _overlaps(s, span)]
    return None if rivals else span


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


ADD_RE = re.compile(r"^\s*(?:please\s+)?(?:also\s+)?(?:add|include|append|insert)\b", re.I)


def is_addition(instruction: str) -> bool:
    """'add that I ...' keeps what is there; 'say X instead of Y' does not."""
    return bool(ADD_RE.match(instruction)) and "instead" not in instruction.lower()


def apply_edits(
    body: str, edits: list[Edit], *, add_only: bool = False
) -> tuple[str, list[str], list[str]]:
    """Apply find/replace edits; text I didn't ask to change stays byte-for-byte the same.
    `add_only`: I asked to add something, so a replacement never drops the text it targets.
    Returns (new body, the original text of each changed part, finds that couldn't be placed)."""
    applied: list[str] = []
    missed: list[str] = []
    for e in edits:
        find, repl = e.find.strip(), e.replace.strip()
        if not find or find == repl:
            continue
        span = _locate(body, find)
        if span is None:
            missed.append(find)
            continue
        start, end = span
        if add_only and _norm(body[start:end]) not in _norm(repl):
            if not repl:
                missed.append(find)
                continue
            repl = body[start:end].rstrip() + " " + repl
        if not repl:
            line_start = body.rfind("\n", 0, start) + 1
            line_end = body.find("\n", end)
            line_end = len(body) if line_end == -1 else line_end
            if not body[line_start:start].strip() and not body[end:line_end].strip():
                start, end = line_start, min(line_end + 1, len(body))  # drop the whole line
            elif end < len(body) and body[end] == " ":  # take one neighbouring space
                end += 1
            elif start > 0 and body[start - 1] == " ":
                start -= 1
        applied.append(body[start:end].strip())
        body = body[:start] + repl + body[end:]
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return body, applied, missed


# words in my instruction that say *how* to change, not *what* to change
_EDIT_WORDS = """a an the it its this that these those my me i please can you could just also and or
    to of in on at for with from about as by be is are was remove delete drop cut omit strip
    take out get rid change make rewrite reword replace say instead add include mention
    put move keep part line sentence bullet point word words phrase bit email draft mail
    subject body more less much shorter longer"""
EDIT_WORDS = set(_EDIT_WORDS.split())
ADDING_RE = re.compile(r"\b(?:add|include|mention|append|insert|talk about)\b", re.I)
REMOVE_RE = re.compile(r"\b(?:remove|delete|drop|omit|strip|cut|get rid of|take out)\b", re.I)


def is_removal(instruction: str) -> bool:
    return bool(REMOVE_RE.search(instruction))


def _flat(text: str) -> str:
    """Lowercase words only: 'closed-source Models.' -> 'closed source models'."""
    return " ".join(re.findall(r"[a-z0-9]+", _norm(text)))


def focus_phrase(instruction: str, body: str) -> str | None:
    """The longest run of my instruction's words that is also in the draft
    ('closed source models remove it' -> 'closed source models'), if any."""
    if ADDING_RE.search(instruction) and not is_removal(instruction):
        return None  # words I want added are not the text to edit
    words = _flat(instruction).split()
    flat_body = f" {_flat(body)} "
    for n in range(min(len(words), 8), 0, -1):
        for i in range(len(words) - n + 1):
            gram = words[i : i + n]
            if gram[0] in EDIT_WORDS or gram[-1] in EDIT_WORDS:
                continue
            if n == 1 and len(gram[0]) < 4:
                continue
            phrase = " ".join(gram)
            if f" {phrase} " in flat_body:
                return phrase
    return None


def focus_sentences(body: str, focus: str) -> list[str]:
    return [
        body[a:b].strip()
        for a, b in _sentence_spans(body)
        if f" {focus} " in f" {_flat(body[a:b])} "
    ]


def revise_request(body: str, subject: str, facts: str, instruction: str, focus: str | None) -> str:
    text = (
        f"Profile facts about the recipient:\n{facts}\n\n"
        f"Current subject: {subject}\n\nCurrent body:\n{body}\n\n"
        f"My instruction: {instruction}"
    )
    if focus and (where := focus_sentences(body, focus)):
        lines = "\n".join(f"- {w}" for w in where[:3])
        text += (
            f'\n\nMy instruction is about the words "{focus}" in:\n{lines}\n'
            'Edit only that text. Copy it into "find" exactly.'
        )
        if is_removal(instruction):
            text += f' The new text must not contain "{focus}"; keep the rest of the sentence.'
    return text


def check_revision(
    before: str, after: str, applied: list[str], focus: str | None, removing: bool
) -> str:
    """Why an edit is not what I asked for ('' = fine). Checked in code: a small model often
    edits the wrong sentence or removes the wrong words."""
    if not focus:
        return ""
    if not applied:
        return f'you changed nothing; "find" must be copied from the text that has "{focus}".'
    if not any(f" {focus} " in f" {_flat(a)} " for a in applied):
        return f'you edited text that does not contain "{focus}".'
    if removing and f" {_flat(after)} ".count(f" {focus} ") >= f" {_flat(before)} ".count(
        f" {focus} "
    ):
        return f'"{focus}" is still there; remove those words.'
    return ""


def remove_phrase(body: str, focus: str) -> str | None:
    """Remove `focus` in code when that is clearly safe: one item of an 'A and B' list
    ('open-source and closed-source models' -> 'open-source models'), or a whole sentence
    or bullet. Anything else is left to me (None)."""
    words = focus.split()
    pattern = re.compile(r"\b" + r"[\s\-]+".join(map(re.escape, words)) + r"\b", re.I)
    found = list(pattern.finditer(body))
    if len(found) != 1:
        return None
    start, end = found[0].span()
    before, after = body[:start], body[end:]
    if m := re.search(r"[\w-]+(,?\s+(?:and|or)\s+|,\s+)$", before):  # "A and <focus>"
        cut_start = start - len(m.group(1))
        if len(words) > 1:  # "A and B-adj noun": keep the shared noun
            last = re.search(r"[\s\-]+(\S+)$", body[start:end])
            cut_end = end - len(last.group(0)) if last else end
            out = body[:cut_start] + body[cut_end:]
        else:
            out = body[:cut_start] + after
    elif m := re.match(r",?\s+(?:and|or)\s+[\w-]+", after):  # "<focus> and A"
        out = before + after[len(m.group(0)) - len(m.group(0).split()[-1]) :]
    else:
        span = next(((a, b) for a, b in _sentence_spans(body) if a <= start and end <= b), None)
        if not span or _flat(body[span[0] : span[1]]) != focus:
            return None  # part of a sentence: a cut could break the grammar
        out, _, _ = apply_edits(body, [Edit(find=body[span[0] : span[1]], replace="")])
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    if out == body or f" {focus} " in f" {_flat(out)} ":
        return None
    return out


def revision_note(applied: int, missed: list[str], subject_changed: bool) -> str:
    parts = []
    if applied or subject_changed:
        what = [f"{applied} part{'s' if applied != 1 else ''}"] if applied else []
        if subject_changed:
            what.append("the subject")
        parts.append(f"Changed {' and '.join(what)}; the rest of the template is unchanged.")
    if missed:
        quoted = "; ".join(f'"{m[:60]}"' for m in missed[:3])
        parts.append(f"Couldn't find {quoted} in the draft. Rephrase or [e]dit.")
    return " ".join(parts) or "No change made. Say which sentence to change, or [e]dit."
