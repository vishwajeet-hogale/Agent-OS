"""Inbox watcher, read-only Gmail server helpers, scheduler jobs and catch-up."""

import base64
import json
from datetime import UTC, datetime, timedelta

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import text

from app.bootstrap import AppServices
from app.config import Secrets
from app.db.session import Persistence, RunsRepo
from app.registry import tools as tool_registry
from app.registry.agents import AgentRegistry
from app.registry.approvals import Approvals, DbGuard
from app.registry.tools import ToolSpec
from app.scheduler.jobs import last_fire_before, missed_jobs, queue_follow_ups, run_job
from app.streaming.events import ApprovalNeeded
from app.streaming.sinks import JsonlSink
from app.tools.deps import ToolDeps, set_tool_deps
from tests.conftest import make_settings, stream_reply

# ----- Gmail server helpers ---------------------------------------------------------------


def test_gmail_scope_must_be_exactly_readonly():
    from mcp.server.mcpserver.exceptions import ToolError

    from mcp_servers.gmail_readonly.server import READONLY, check_scopes

    check_scopes([READONLY])
    check_scopes(f"openid {READONLY}")
    for bad in (
        [READONLY, "https://www.googleapis.com/auth/gmail.send"],
        ["https://mail.google.com/"],
        [],
    ):
        with pytest.raises(ToolError):
            check_scopes(bad)


def test_gmail_body_text_and_quote_stripping():
    from mcp_servers.gmail_readonly.server import body_text, strip_quoted

    enc = lambda s: base64.urlsafe_b64encode(s.encode()).decode().rstrip("=")  # noqa: E731
    payload = {
        "mimeType": "multipart/alternative",
        "parts": [
            {"mimeType": "text/html", "body": {"data": enc("<p>html</p>")}},
            {
                "mimeType": "text/plain",
                "body": {"data": enc("Thanks, let's talk!\n\nOn Mon, X wrote:\n> old")},
            },
        ],
    }
    assert strip_quoted(body_text(payload)) == "Thanks, let's talk!"
    html_only = {"mimeType": "text/html", "body": {"data": enc("<p>Hi<br>there</p>")}}
    assert "Hi" in body_text(html_only) and "<" not in body_text(html_only)


def test_gmail_server_has_no_write_tools():
    import asyncio

    from mcp_servers.gmail_readonly.server import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert names == {"search_threads", "get_thread"}


# ----- fixtures -------------------------------------------------------------------------------


def handler(body):
    system = body["messages"][0]["content"]
    if system.startswith("You classify a reply"):
        text_ = body["messages"][-1]["content"]
        if "out of office" in text_.lower():
            return stream_reply(json.dumps({"label": "out_of_office", "reason": "away"}))
        return stream_reply(json.dumps({"label": "interested", "reason": "wants a call"}))
    if system.startswith("You write one personal"):
        return stream_reply("Nice work.")
    return stream_reply("{}")


async def seed(engine, rows):
    """rows: (name, email, status, next_follow_up_at)"""
    async with engine.begin() as c:
        for i, (name, email, status, nxt) in enumerate(rows, 1):
            await c.execute(
                text("INSERT INTO contacts (id, name, first_name, email) VALUES (:i, :n, :f, :e)"),
                {"i": i, "n": name, "f": name.split()[0], "e": email},
            )
            await c.execute(
                text(
                    "INSERT INTO outreach (contact_id, status, next_follow_up_at, last_sent_at) "
                    "VALUES (:i, :s, :x, :l)"
                ),
                {"i": i, "s": status, "x": nxt, "l": datetime.now(UTC) - timedelta(days=6)},
            )


@pytest.fixture
def gmail(monkeypatch):
    threads = {
        "t-ada": ("ada@acme.ai", "Thanks! Happy to chat next week."),
        "t-bob": ("bob@beta.io", "I am out of office until Jan 5."),
        "t-zed": ("zed@spam.com", "Buy now"),
        "t-cy": ("cy@corp.com", "Following up again"),
    }

    async def search_threads(query, max_results=20):
        return [
            {"thread_id": tid, "from_email": em, "subject": "Re: hi", "date": "", "labels": []}
            for tid, (em, _) in threads.items()
        ]

    async def get_thread(thread_id, max_chars=4000):
        em, body = threads[thread_id]
        return {
            "thread_id": thread_id,
            "messages": [{"from_email": em, "email_text": body, "date": "", "subject": ""}],
        }

    for name, fn in [("gmail.search_threads", search_threads), ("gmail.get_thread", get_thread)]:
        monkeypatch.setitem(
            tool_registry.REGISTRY,
            name,
            ToolSpec(name=name, description="", side_effect="read", func=fn),
        )


@pytest.fixture
def coldmail(monkeypatch):
    async def list_templates():
        return [{"category": "ML"}]

    async def render_template(category, kind, contact_fields, personal_line=None):
        return {"subject": "Following up", "body": "Hi there", "attachment_path": None}

    for name, fn in [
        ("coldmail.list_templates", list_templates),
        ("coldmail.render_template", render_template),
    ]:
        monkeypatch.setitem(
            tool_registry.REGISTRY,
            name,
            ToolSpec(name=name, description="", side_effect="read", func=fn),
        )


def make_app(gw, pg_engine, **overrides) -> AppServices:
    settings = make_settings(**overrides)
    gw.settings = settings
    tool_registry.load_local_tools()
    set_tool_deps(ToolDeps(settings, pg_engine, None))
    reg = AgentRegistry.discover(known_tools=set(tool_registry.REGISTRY))
    persist = Persistence(InMemorySaver(), RunsRepo(pg_engine), True, None, pg_engine)
    return AppServices(
        settings,
        Secrets(),
        gw,
        None,
        persist,
        reg,
        DbGuard(pg_engine),
        False,  # type: ignore[arg-type]
    )


async def statuses(engine):
    async with engine.connect() as c:
        rows = await c.execute(
            text(
                "SELECT c.email, o.status, o.next_follow_up_at, o.notes FROM outreach o "
                "JOIN contacts c ON c.id = o.contact_id ORDER BY c.id"
            )
        )
        return {r[0]: r[1:] for r in rows}


# ----- inbox watcher --------------------------------------------------------------------------


async def test_inbox_classifies_replies_and_lists_due(
    fake_llm, gateway_factory, pg_engine, gmail, coldmail
):
    fake_llm.handler = handler
    gw = gateway_factory()
    past = datetime.now(UTC) - timedelta(days=1)
    await seed(
        pg_engine,
        [
            ("Ada L", "ada@acme.ai", "sent", past),
            ("Bob M", "bob@beta.io", "sent", past),
            ("Cy N", "cy@corp.com", "replied", None),  # already replied: ignored
            ("Dee O", "dee@d.com", "follow_up_1", past),  # no reply, follow-up due
        ],
    )
    app = make_app(gw, pg_engine, schedule={"inbox_watcher": "0 8 * * *"})
    out = await run_job(app, "inbox_watcher")
    assert out.status == "ok", out.summary
    st = await statuses(pg_engine)
    assert st["ada@acme.ai"][0] == "replied" and st["ada@acme.ai"][1] is None
    assert st["bob@beta.io"][0] == "sent"  # out of office: status kept, follow-up pushed
    assert st["bob@beta.io"][1] > datetime.now(UTC) + timedelta(days=6)
    assert "ooo:t-bob" in st["bob@beta.io"][2]
    assert "Ada L (interested)" in out.summary and "Bob M (out_of_office)" in out.summary
    # only Dee is due (Bob's date moved): her follow-up waits for my approval, nothing was sent
    assert len(out.queued) == 1 and out.queued[0].startswith("followup-4-")
    pending = await Approvals(pg_engine).pending()
    assert len(pending) == 1 and pending[0].payload["tool_args"]["to"] == "dee@d.com"
    assert st["dee@d.com"][0] == "follow_up_1"  # unchanged until I approve

    # the next morning: the OOO thread is not re-processed and Dee is not queued twice
    out2 = await run_job(app, "inbox_watcher")
    assert "Bob" not in out2.summary and out2.queued == []
    assert len(await Approvals(pg_engine).pending()) == 1


async def test_inbox_without_gmail_says_how_to_connect(fake_llm, gateway_factory, pg_engine):
    gw = gateway_factory()
    tool_registry.REGISTRY.pop("gmail.search_threads", None)
    app = make_app(gw, pg_engine, schedule={"inbox_watcher": "0 8 * * *"})
    out = await run_job(app, "inbox_watcher")
    assert out.status == "ok" and "agent-os gmail auth" in out.summary


async def test_job_missed_when_runtime_down(fake_llm, gateway_factory, pg_engine):
    gw = gateway_factory()
    fake_llm.models = ["some-other-model"]  # configured model not served
    app = make_app(gw, pg_engine, schedule={"inbox_watcher": "0 8 * * *"})
    out = await run_job(app, "inbox_watcher")
    assert out.status == "missed"
    async with pg_engine.connect() as c:
        st = (await c.execute(text("SELECT status FROM runs WHERE intent='inbox_watcher'"))).all()
    assert [r[0] for r in st] == ["missed"]


# ----- catch-up -------------------------------------------------------------------------------


def test_last_fire_before():
    now = datetime(2026, 12, 22, 9, 30).astimezone()
    assert last_fire_before("0 8 * * *", now).hour == 8
    assert last_fire_before("0 8 * * *", now).day == 22
    early = datetime(2026, 12, 22, 7, 0).astimezone()
    assert last_fire_before("0 8 * * *", early).day == 21


async def test_missed_jobs_after_sleep(fake_llm, gateway_factory, pg_engine):
    gw = gateway_factory()
    app = make_app(
        gw, pg_engine, schedule={"inbox_watcher": "0 8 * * *", "memory_curator": "0 23 * * *"}
    )
    now = datetime.now().astimezone()
    missed = await missed_jobs(app, now)
    assert "inbox_watcher" in missed  # never ran
    runs = RunsRepo(pg_engine)
    await runs.start(run_id="r1", thread_id="x", intent="inbox_watcher", trigger="schedule")
    await runs.finish("r1", status="ok", summary="", trace_id=None)
    assert "inbox_watcher" not in await missed_jobs(app, now)


async def test_queue_follow_ups_dedupes(fake_llm, gateway_factory, pg_engine, coldmail):
    fake_llm.handler = handler
    gw = gateway_factory()
    past = datetime.now(UTC) - timedelta(days=1)
    await seed(pg_engine, [("Dee O", "dee@d.com", "sent", past)])
    app = make_app(gw, pg_engine)
    approvals = Approvals(pg_engine)
    due = {"due": [{"contact_id": 1}]}
    assert len(await queue_follow_ups(app, due, approvals)) == 1
    assert await queue_follow_ups(app, due, approvals) == []
    (p,) = await approvals.pending()
    assert p.kind == "send_email" and p.graph == "outreach"


# ----- logs -----------------------------------------------------------------------------------


async def test_jsonl_log_never_holds_draft_bodies(tmp_path):
    path = tmp_path / "job.jsonl"
    with JsonlSink(path) as sink:
        await sink.handle(
            ApprovalNeeded(
                run_id="r",
                agent="outreach",
                interrupt_id="i",
                kind="send_email",
                payload={"tool_args": {"to": "a@b.c", "body": "SECRET BODY"}, "token": "T0K3N"},
            )
        )
    logged = path.read_text()
    assert "SECRET BODY" not in logged and "T0K3N" not in logged and "a@b.c" in logged
