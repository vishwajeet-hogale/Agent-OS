"""Outreach: step decisions, approval-gated sends, dry run, idempotency, redaction."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.context import AgentContext
from app.agents.outreach.graph import build_graph, decide_step, summarize
from app.observability.redact import Sealed, mask_data
from app.registry import tools as tool_registry
from app.registry.approvals import Approvals, DbGuard
from app.registry.tools import ToolBox, ToolRejected, ToolSpec
from app.runtime import run_graph
from app.streaming.events import ApprovalNeeded
from app.streaming.sinks import CollectingSink
from app.tools.deps import ToolDeps, set_tool_deps
from tests.conftest import make_settings, stream_reply

PROFILE = """Ada Lovelace
Head of Machine Learning at Acme Robotics
www.linkedin.com/in/ada-lovelace
Contact: ada@acme.ai
Experience
Head of Machine Learning, Acme Robotics
Leads the team building evaluation tooling for robot learning policies.
"""
NOW = datetime(2026, 12, 22, tzinfo=UTC)


# ----- pure decisions ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("outreach", "step"),
    [
        (None, "reach_out"),
        ({"status": "new"}, "reach_out"),
        (
            {"status": "sent", "next_follow_up_at": (NOW - timedelta(days=1)).isoformat()},
            "follow_up_1",
        ),
        ({"status": "sent", "next_follow_up_at": (NOW + timedelta(days=2)).isoformat()}, None),
        ({"status": "sent", "next_follow_up_at": None}, None),
        ({"status": "follow_up_1", "next_follow_up_at": NOW.isoformat()}, "follow_up_2"),
        ({"status": "follow_up_2"}, None),
        ({"status": "replied"}, None),
        ({"status": "skipped"}, None),
    ],
)
def test_decide_step(outreach, step):
    got, reason = decide_step(outreach, NOW)
    assert got == step
    assert bool(reason) == (step is None)


def test_mask_and_sealed_hide_drafts_and_tokens():
    data = {
        "tool_args": {"to": "a@b.c", "body": "secret draft"},
        "token": "tok-SECRET",
        "n": [{"body": "x"}],
    }
    masked = mask_data(data, drafts=True)
    assert "secret draft" not in json.dumps(masked) and "tok-SECRET" not in json.dumps(masked)
    assert masked["tool_args"]["to"] == "a@b.c"
    kept = mask_data(data, drafts=False)  # trace_drafts on: drafts kept, tokens still hidden
    assert kept["tool_args"]["body"] == "secret draft" and kept["token"] != "tok-SECRET"
    assert "secret draft" not in repr(Sealed(data)) and "secret draft" not in str(Sealed(data))


# ----- graph against Postgres with fake cold mail tools ----------------------------------


def handler(body):
    system = body["messages"][0]["content"]
    if system.startswith("You read a LinkedIn profile"):
        return stream_reply(
            json.dumps(
                {
                    "first_name": "Ada",
                    "last_name": "Lovelace",
                    "title": "Head of Machine Learning",
                    "company": "Acme Robotics",
                    "email": "invented@nowhere.com",  # not in the text: must be ignored
                    "facts": ["leads evaluation tooling for robot learning policies"],
                    "category": "ML, Evaluation & Agentic",
                }
            )
        )
    if system.startswith("You write one personal opening sentence"):
        return stream_reply("Your team's evaluation tooling for robot policies caught my eye.")
    return stream_reply("{}")


@pytest.fixture
def coldmail(monkeypatch):
    calls: list[dict] = []

    async def list_templates():
        return [
            {"category": "ML, Evaluation & Agentic"},
            {"category": "Computer Vision & Deep Learning"},
        ]

    async def render_template(category, kind, contact_fields, personal_line=None):
        body = f"Dear {contact_fields['first_name']},\n\n{personal_line or ''}\n\n{kind} body"
        return {"subject": f"{kind} subject", "body": body, "attachment_path": "/r/General.pdf"}

    async def send_email(
        to, subject, body, attachment_path=None, thread_id=None, attachment_name=None
    ):
        calls.append(
            {"to": to, "subject": subject, "body": body, "attachment_name": attachment_name}
        )
        return {"dry_run": False, "message_id": "m1", "thread_id": "th1"}

    for name, fn, se in [
        ("coldmail.list_templates", list_templates, "read"),
        ("coldmail.render_template", render_template, "read"),
        ("coldmail.send_email", send_email, "external"),
    ]:
        monkeypatch.setitem(
            tool_registry.REGISTRY,
            name,
            ToolSpec(name=name, description="", side_effect=se, func=fn, redact_args=("body",)),
        )
    return calls


def outreach_graph(gw, pg_engine, *, dry_run: bool, resume: dict | None = None):
    # never my real Resumes folder: resume picking is off unless a test sets it up
    settings = make_settings(
        outreach={
            "dry_run": dry_run,
            "max_sends_per_day": 2,
            "resume": resume or {"enabled": False},
        }
    )
    gw.settings = settings
    tool_registry.load_local_tools()
    set_tool_deps(ToolDeps(settings, pg_engine, None))
    from app.registry.agents import AgentRegistry

    spec = AgentRegistry.discover(known_tools=set(tool_registry.REGISTRY)).get("outreach")
    box = ToolBox("outreach", spec.manifest.tools, allowlist=[], guard=DbGuard(pg_engine))
    return build_graph(AgentContext(settings, gw, box, "outreach"), checkpointer=InMemorySaver())


async def run(graph, gw, pg_engine, thread, inp=None, resume=None):
    sink = CollectingSink()
    out = await run_graph(
        graph,
        {"input": inp} if inp is not None else None,
        settings=gw.settings,
        sink=sink,
        thread_id=thread,
        root_agent="outreach",
        intent="cold_email",
        resume=resume,
        approvals=Approvals(pg_engine),
        graph_name="outreach",
    )
    return out, sink.events


async def outreach_row(pg_engine):
    from sqlalchemy import text

    async with pg_engine.connect() as c:
        return (
            await c.execute(
                text("SELECT status, gmail_thread_id, next_follow_up_at, notes FROM outreach")
            )
        ).one()


async def first_approval(events):
    (ev,) = [e for e in events if isinstance(e, ApprovalNeeded)]
    return ev


async def test_new_contact_sent_after_approval(fake_llm, gateway_factory, pg_engine, coldmail):
    fake_llm.handler = handler
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=False)
    out, events = await run(graph, gw, pg_engine, "o1", {"profile": PROFILE})
    assert out.status == "interrupted" and not coldmail  # nothing sent before approval
    ev = await first_approval(events)
    assert ev.kind == "send_email" and ev.payload["tool"] == "coldmail.send_email"
    args = ev.payload["tool_args"]
    assert args["to"] == "ada@acme.ai"  # from the text, not the model's invented address
    assert "evaluation tooling" in args["body"]

    approvals = Approvals(pg_engine)
    decision = await approvals.decide(ev.payload["approval_id"], "approved", args)
    out, _ = await run(graph, gw, pg_engine, "o1", resume=decision)
    assert out.status == "ok"
    assert len(coldmail) == 1 and coldmail[0]["to"] == "ada@acme.ai"
    status, thread, nxt, _ = await outreach_row(pg_engine)
    assert status == "sent" and thread == "th1" and nxt is not None

    # same token again: consumed, so the send is refused
    box = ToolBox("outreach", ["coldmail.send_email"], allowlist=[], guard=DbGuard(pg_engine))
    with pytest.raises(ToolRejected):
        await box.call("coldmail.send_email", args, approval_token=decision["token"])

    # running again right away: the follow-up is not due yet
    out, events = await run(graph, gw, pg_engine, "o2", {"contact": "Ada"})
    assert out.status == "ok" and not [e for e in events if isinstance(e, ApprovalNeeded)]
    assert len(coldmail) == 1


async def test_dry_run_never_sends_and_keeps_status(fake_llm, gateway_factory, pg_engine, coldmail):
    fake_llm.handler = handler
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=True)

    async def server_side_dry_run(to, subject, body, attachment_path=None, **_):
        coldmail.append({"to": to, "dry": True})
        return {"dry_run": True, "to": to}

    tool_registry.REGISTRY["coldmail.send_email"].func = server_side_dry_run
    out, events = await run(graph, gw, pg_engine, "d1", {"profile": PROFILE})
    ev = await first_approval(events)
    assert "DRY RUN" in (ev.payload.get("note") or "")
    decision = await Approvals(pg_engine).decide(ev.payload["approval_id"], "approved")
    out, _ = await run(graph, gw, pg_engine, "d1", resume=decision)
    assert out.status == "ok"
    status, _, _, notes = await outreach_row(pg_engine)
    assert status == "new" and "dry run" in notes  # state untouched; the real send stays possible


async def test_reject_and_edit(fake_llm, gateway_factory, pg_engine, coldmail):
    fake_llm.handler = handler
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=False)
    approvals = Approvals(pg_engine)

    _, events = await run(graph, gw, pg_engine, "r1", {"profile": PROFILE})
    ev = await first_approval(events)
    out, _ = await run(
        graph,
        gw,
        pg_engine,
        "r1",
        resume=await approvals.decide(ev.payload["approval_id"], "rejected"),
    )
    assert out.status == "ok" and not coldmail

    _, events = await run(graph, gw, pg_engine, "r2", {"contact": "ada@acme.ai"})
    ev = await first_approval(events)
    edited = {**ev.payload["tool_args"], "body": "My own words."}
    dec = await approvals.decide(ev.payload["approval_id"], "edited", edited)
    out, _ = await run(graph, gw, pg_engine, "r2", resume=dec)
    assert coldmail and coldmail[-1]["body"] == "My own words."


async def test_asks_for_missing_email(fake_llm, gateway_factory, pg_engine, coldmail):
    fake_llm.handler = handler
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=False)
    _, events = await run(
        graph, gw, pg_engine, "e1", {"profile": PROFILE.replace("ada@acme.ai", "")}
    )
    (q,) = [e for e in events if isinstance(e, ApprovalNeeded)]
    assert q.kind == "question" and "email" in q.payload["question"]
    _, events = await run(graph, gw, pg_engine, "e1", resume="it's ada.l@acme.ai")
    ev = await first_approval(events)
    assert ev.payload["tool_args"]["to"] == "ada.l@acme.ai"


def test_summarize_mentions_dry_run():
    s = summarize({"action": "dry_run", "name": "Ada", "email": "a@b.c", "step": "reach_out"})
    assert "Dry run" in s and "first email" in s


async def test_chat_turn_pauses_for_approval_and_resumes(
    fake_llm, gateway_factory, pg_engine, coldmail
):
    """The approval interrupt inside the outreach subgraph surfaces through the orchestrator."""
    from langchain_core.messages import HumanMessage

    from app.orchestrator.graph import build_orchestrator
    from app.registry.agents import AgentRegistry

    def chat_handler(body):
        system = body["messages"][0]["content"]
        if system.startswith("You route"):
            return stream_reply(
                json.dumps({"intents": [{"intent": "cold_email", "confidence": 0.9}]})
            )
        if system.startswith("Extract these fields"):
            return stream_reply("{}")
        return handler(body)

    fake_llm.handler = chat_handler
    gw = gateway_factory()
    settings = make_settings(outreach={"dry_run": False, "resume": {"enabled": False}})
    gw.settings = settings
    tool_registry.load_local_tools()
    set_tool_deps(ToolDeps(settings, pg_engine, None))
    reg = AgentRegistry.discover(known_tools=set(tool_registry.REGISTRY))
    graph = build_orchestrator(
        settings, gw, reg, guard=DbGuard(pg_engine), checkpointer=InMemorySaver()
    )
    approvals = Approvals(pg_engine)

    async def turn(text=None, resume=None):
        sink = CollectingSink()
        out = await run_graph(
            graph,
            {"messages": [HumanMessage(content=text)]} if text else None,
            settings=settings,
            sink=sink,
            thread_id="chat1",
            root_agent="orchestrator",
            intent="chat",
            resume=resume,
            approvals=approvals,
            graph_name="orchestrator",
        )
        return out, sink.events

    out, events = await turn("please reach out to this person:\n" + PROFILE * 2)
    assert out.status == "interrupted"
    ev = await first_approval(events)
    assert ev.kind == "send_email" and ev.agent == "outreach"
    assert len(await approvals.pending()) == 1
    dec = await approvals.decide(ev.payload["approval_id"], "approved")
    out, _ = await turn(resume=dec)
    assert out.status == "ok" and "Sent the first email to Ada Lovelace" in out.final
    assert len(coldmail) == 1


async def test_change_by_talking_then_approve(fake_llm, gateway_factory, pg_engine, coldmail):
    """[c]hange: I tell the agent what to change, only that part changes, I approve."""
    added = "reach_out body. I built evaluation tooling at Bosch."

    def llm(body):
        system = body["messages"][0]["content"]
        if system.startswith("You revise a cold email"):
            assert "mention my Bosch evaluation work" in body["messages"][-1]["content"]
            edit = {"find": "reach_out body", "replace": added}
            return stream_reply(json.dumps({"subject": None, "edits": [edit]}))
        return handler(body)

    fake_llm.handler = llm
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=False)
    approvals = Approvals(pg_engine)
    _, events = await run(graph, gw, pg_engine, "v1", {"profile": PROFILE})
    ev = await first_approval(events)
    assert ev.payload["revisable"] is True
    dec = await approvals.decide(
        ev.payload["approval_id"], "revised", instruction="mention my Bosch evaluation work"
    )
    assert dec["token"] is None  # asking for a change never authorizes a send
    out, events = await run(graph, gw, pg_engine, "v1", resume=dec)
    assert out.status == "interrupted" and not coldmail
    ev2 = await first_approval(events)
    assert ev2.payload["approval_id"] != ev.payload["approval_id"]
    before, after = ev.payload["tool_args"], ev2.payload["tool_args"]
    assert after["body"] == before["body"].replace("reach_out body", added)
    assert after["subject"] == before["subject"]  # not asked to change it
    assert "rest of the template is unchanged" in ev2.payload["note"]
    old = await approvals.get(ev.payload["approval_id"])
    assert old.status == "revised"
    dec2 = await approvals.decide(ev2.payload["approval_id"], "approved")
    out, _ = await run(graph, gw, pg_engine, "v1", resume=dec2)
    assert out.status == "ok" and coldmail[-1]["body"] == after["body"]


async def test_new_person_from_chat_without_profile(fake_llm, gateway_factory, pg_engine, coldmail):
    """No LinkedIn PDF: name, company, email and what I said about them are enough."""
    from sqlalchemy import text

    seen = {}

    def llm(body):
        system = body["messages"][0]["content"]
        if system.startswith("You write one personal opening sentence"):
            seen["facts"] = body["messages"][-1]["content"]
            return stream_reply("Your perception work at Acme caught my eye.")
        return handler(body)

    fake_llm.handler = llm
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=True)
    inp = {
        "contact": "Jane Doe",
        "company": "Acme",
        "title": "Perception Lead",
        "email": "jane@acme.com",
        "about": "leads the perception team; we met at CVPR",
        "template": "computer vision",
    }
    out, events = await run(graph, gw, pg_engine, "n1", inp)
    ev = await first_approval(events)
    assert out.status == "interrupted"
    assert ev.payload["tool_args"]["to"] == "jane@acme.com"
    assert ev.payload["display"]["category"] == "Computer Vision & Deep Learning"
    assert "we met at CVPR" in seen["facts"]
    async with pg_engine.connect() as c:
        row = (
            await c.execute(text("SELECT name, first_name, company, parsed_json FROM contacts"))
        ).one()
    assert row[:3] == ("Jane Doe", "Jane", "Acme") and row[3]["source"] == "chat"


async def test_only_an_email_asks_for_the_name(fake_llm, gateway_factory, pg_engine, coldmail):
    fake_llm.handler = handler
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=True)
    _, events = await run(graph, gw, pg_engine, "n2", {"email": "sam@beta.io"})
    (q,) = [e for e in events if isinstance(e, ApprovalNeeded)]
    assert q.kind == "question" and "full name" in q.payload["question"]
    _, events = await run(graph, gw, pg_engine, "n2", resume="Sam Lee")
    (q,) = [e for e in events if isinstance(e, ApprovalNeeded)]
    assert q.kind == "question" and "role and company" in q.payload["question"]
    _, events = await run(graph, gw, pg_engine, "n2", resume="Staff Engineer at Beta")
    ev = await first_approval(events)
    assert ev.payload["tool_args"]["to"] == "sam@beta.io"
    assert ev.payload["display"]["contact"] == "Sam Lee (Beta)"


async def test_handle_and_other_company_find_the_saved_contact(
    fake_llm, gateway_factory, pg_engine, coldmail
):
    """Regression: 'mail saigokhale (Georgia Tech)' made a new contact instead of finding
    Sai Gokhale (AMD), then crashed on the email that contact already had."""
    from sqlalchemy import text

    from app.tools.db_tools import upsert_contact

    fake_llm.handler = handler
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=True)
    saved = await upsert_contact(
        {"name": "Sai Gokhale", "company": "AMD", "title": "Intern", "email": "sg@gatech.edu"}
    )
    _, events = await run(
        graph, gw, pg_engine, "s1", {"contact": "saigokhale2002", "company": "Georgia Tech"}
    )
    (q,) = [e for e in events if isinstance(e, ApprovalNeeded)]
    assert (
        "Is it one of these?" in q.payload["question"]
        and "Sai Gokhale (AMD" in (q.payload["question"])
    )
    _, events = await run(graph, gw, pg_engine, "s1", resume="1")
    ev = await first_approval(events)
    assert ev.payload["tool_args"]["to"] == "sg@gatech.edu"
    async with pg_engine.connect() as c:
        assert (await c.execute(text("SELECT count(*) FROM contacts"))).scalar() == 1
    assert saved["contact"]["id"]


async def test_email_of_a_saved_contact_switches_to_it(
    fake_llm, gateway_factory, pg_engine, coldmail
):
    """A contact without email + an email someone else already has = the same person."""
    from app.tools.db_tools import upsert_contact

    fake_llm.handler = handler
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=True)
    await upsert_contact(
        {"name": "Sai Gokhale", "company": "AMD", "title": "Intern", "email": "sg@gatech.edu"}
    )
    stub = await upsert_contact({"name": "S Gokhale", "company": "Georgia Tech"})
    _, events = await run(graph, gw, pg_engine, "s2", {"contact_id": stub["contact"]["id"]})
    (q,) = [e for e in events if isinstance(e, ApprovalNeeded)]
    assert "email address" in q.payload["question"]
    out, events = await run(graph, gw, pg_engine, "s2", resume="mailto:sg@gatech.edu")
    assert out.status == "interrupted"  # no IntegrityError
    ev = await first_approval(events)
    assert ev.payload["tool_args"]["to"] == "sg@gatech.edu"
    assert ev.payload["display"]["contact"] == "Sai Gokhale (AMD)"


def test_my_instruction_is_not_a_fact():
    from app.agents.outreach.graph import is_command

    assert is_command("Let's mail jdoe acme") and is_command("email him about roles")
    assert not is_command("leads the perception team; we met at CVPR")


async def test_no_invented_personal_line_and_no_blank_template(
    fake_llm, gateway_factory, pg_engine, coldmail, monkeypatch
):
    """Regression: no facts -> no personal line; an empty template field is never shown."""
    from app.agents.outreach.graph import grounded, template_blanks

    calls = []

    def llm(body):
        if body["messages"][0]["content"].startswith("You write one personal opening sentence"):
            calls.append(1)
            return stream_reply("I saw your recent paper on sustainable logistics.")
        return handler(body)

    fake_llm.handler = llm
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=True)
    inp = {"contact": "Kim Park", "company": "Gamma", "title": "CTO", "email": "kim@gamma.io"}
    _, events = await run(graph, gw, pg_engine, "g1", inp)
    await first_approval(events)
    assert calls == []  # nothing known about Kim: no personal line requested at all
    assert not grounded("I saw your recent paper on sustainable logistics.", ["test user hogale"])
    assert template_blanks("I came across your work as  at . I am") == "as  at"
    assert template_blanks("your work as CTO at Gamma. I am") is None


def test_pick_category():
    from app.agents.outreach.graph import pick_category

    cats = ["ML, Evaluation & Agentic", "Computer Vision & Deep Learning"]
    assert pick_category("CV", cats) == cats[1]
    assert pick_category("computer vision", cats) == cats[1]
    assert pick_category("ML", cats) == cats[0]
    assert pick_category("agentic", cats) == cats[0]
    assert pick_category(None, cats) is None


TEMPLATE = (
    "Hi Sam,\n\n"
    "I came across your work as Perception Lead at Rivian. I'm in my final semester of the MS "
    "in AI program at Northeastern University, graduating in December 2026. I'd love to learn "
    "about ML openings at Rivian.\n\n"
    "Portfolio: https://example.com\n\n"
    "Best,\nVishwajeet"
)


def test_apply_edits_keeps_the_template():
    from app.agents.outreach.graph import Edit, apply_edits

    find = (
        "I'm in my final semester of the MS in AI program at Northeastern University, "
        "graduating in December 2026."
    )
    new = "I recently completed my MS in AI at Northeastern University (December 2026)."
    body, applied, missed = apply_edits(TEMPLATE, [Edit(find=find, replace=new)])
    assert body == TEMPLATE.replace(find, new) and applied == [find] and not missed

    # the model misquotes a little (curly quote, dropped word): the closest sentence is used
    sloppy = "I\u2019m in my final semester of the MS in AI program at Northeastern, graduating in December 2026."
    body, applied, _ = apply_edits(TEMPLATE, [Edit(find=sloppy, replace=new)])
    assert body == TEMPLATE.replace(find, new) and applied

    # deleting a sentence leaves no double space; everything else is untouched
    body, _, _ = apply_edits(TEMPLATE, [Edit(find=find, replace="")])
    assert "Rivian. I'd love" in body and body.startswith("Hi Sam,") and "  " not in body

    # text that isn't in the draft, or is ambiguous, changes nothing
    body, applied, missed = apply_edits(
        TEMPLATE,
        [
            Edit(find="I led a team of 40 at Waymo.", replace="x"),
            Edit(find="Rivian", replace="Lucid"),
        ],
    )
    assert body == TEMPLATE and not applied and len(missed) == 2


def test_apply_edits_adding_and_deleting_lines():
    from app.agents.outreach.graph import Edit, apply_edits, is_addition

    body = "Dear Sam,\n\nI'm exploring ML roles.\n\nAt Bosch:\n\t1. Evals\n\t2. VLMs\n\t3. Prompts\n\nBest,\nV"
    # "add ..." -> the model replaced the sentence; code keeps it and appends the new text
    assert is_addition("add that I'm into perception") and not is_addition("add X instead of Y")
    edit = Edit(find="I'm exploring ML roles.", replace="I'm especially interested in perception.")
    out, applied, _ = apply_edits(body, [edit], add_only=True)
    assert "I'm exploring ML roles. I'm especially interested in perception." in out and applied
    # deleting a whole bullet removes its line, not just its text
    out, _, _ = apply_edits(body, [Edit(find="3. Prompts", replace="")])
    assert out == body.replace("\t3. Prompts\n", "")


def test_edit_is_checked_against_my_words():
    """Regression: 'closed source models remove it' deleted a different sentence."""
    from app.agents.outreach.graph import Edit, apply_edits, check_revision, focus_phrase

    body = (
        "Dear Sam,\n\nI'm in my final semester. I'm exploring ML roles.\n\n"
        "\t4. Benchmarking open-source and closed-source models across agents.\n\nBest,\nV"
    )
    ins = "closed source models remove it"
    focus = focus_phrase(ins, body)
    assert focus == "closed source models"
    assert focus_phrase("mention my Bosch work", body) is None  # adding, not editing
    assert focus_phrase("make it shorter", body) is None

    wrong = Edit(find="I'm in my final semester.", replace="")
    after, applied, _ = apply_edits(body, [wrong])
    assert "does not contain" in check_revision(body, after, applied, focus, True)

    kept = Edit(
        find="Benchmarking open-source and closed-source models across agents.",
        replace="Benchmarking closed-source models across agents.",
    )
    after, applied, _ = apply_edits(body, [kept])
    assert "still there" in check_revision(body, after, applied, focus, True)

    right = Edit(
        find="Benchmarking open-source and closed-source models across agents.",
        replace="Benchmarking open-source models across agents.",
    )
    after, applied, _ = apply_edits(body, [right])
    assert check_revision(body, after, applied, focus, True) == ""


def test_remove_phrase_in_code():
    from app.agents.outreach.graph import remove_phrase

    body = "\t4. Benchmarking open-source and closed-source models across agents.\n\nBest"
    assert remove_phrase(body, "closed source models") == (
        "4. Benchmarking open-source models across agents.\n\nBest"
    )
    assert "Benchmarking closed-source models" in remove_phrase(body, "open source")
    assert remove_phrase("I'm in my final semester of the MS.", "final semester") is None


def test_revision_note():
    from app.agents.outreach.graph import revision_note

    assert "unchanged" in revision_note(1, [], False)
    assert "the subject" in revision_note(0, [], True)
    assert "Couldn't find" in revision_note(0, ["foo"], False)
    assert revision_note(0, [], False).startswith("No change made")


def resume_folder(tmp_path):
    for v in ("General", "Perception", "Infra", "Apple", "Tesla"):
        (tmp_path / f"VishwajeetHogale{v}.pdf").write_bytes(b"%PDF-1.4 test")
    return {
        "enabled": True,
        "folders": [str(tmp_path)],
        "default": "General",
        "focus": {"Perception": ["perception", "vision"], "Infra": ["platform", "mlops"]},
        "sector_focus": {"autonomous_vehicles": "Perception"},
        "template_for": {"Perception": "computer vision"},
        "rename": "VishwajeetHogale{company}.pdf",
    }


def test_resume_pick_rules(tmp_path):
    from app.agents.outreach import resume_pick as rp
    from app.config import ResumePickSettings

    cfg = ResumePickSettings(**resume_folder(tmp_path))
    found = rp.variants(tmp_path)
    assert set(found) == {"General", "Perception", "Infra", "Apple", "Tesla"}
    assert rp.for_company("Apple Inc.", found, cfg)[0] == "Apple"
    assert rp.for_company("Tesla, Inc.", found, cfg)[0] == "Tesla"
    assert rp.for_company("Rivian", found, cfg) is None
    assert rp.for_company("Infra Corp", found, cfg) is None  # role variants aren't company ones
    assert rp.by_focus("Senior ML Platform Engineer", found, cfg)[0] == "Infra"
    assert rp.by_focus("Recruiter", found, cfg) is None
    assert rp.by_name("use my perception resume", found) == "Perception"
    assert rp.eligible(found, cfg) == ["General", "Infra", "Perception"]
    pdf = tmp_path / "x.pdf"
    assert (
        rp.attachment_name(cfg.rename, "General Motors", pdf) == "VishwajeetHogaleGeneralMotors.pdf"
    )
    assert rp.attachment_name(cfg.rename, "Apple Inc.", pdf) == "VishwajeetHogaleApple.pdf"
    assert rp.attachment_name(cfg.rename, None, pdf) is None
    assert rp.attachment_name("VishwajeetHogale.pdf", "Apple", pdf) == "VishwajeetHogale.pdf"


def test_safe_attachment_name():
    from mcp_servers.coldmail.gmail_send import safe_attachment_name

    assert (
        safe_attachment_name("VishwajeetHogaleRivian.pdf", "/r/a.pdf")
        == "VishwajeetHogaleRivian.pdf"
    )
    assert safe_attachment_name("../../etc/x.pdf", "/r/a.pdf") == "x.pdf"
    assert safe_attachment_name("x.exe", "/r/a.pdf") is None
    assert safe_attachment_name("bad name!.pdf", "/r/a.pdf") is None


async def test_picks_resume_for_the_person_and_renames_it(
    fake_llm, gateway_factory, pg_engine, coldmail, tmp_path
):
    """Name, email, company, role -> the right resume from my folder, sent as Me<Company>.pdf."""
    fake_llm.handler = handler
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=False, resume=resume_folder(tmp_path))
    inp = {
        "contact": "Sam Lee",
        "email": "sam@rivian.com",
        "company": "Rivian",
        "title": "Perception Engineer",
    }
    _, events = await run(graph, gw, pg_engine, "r1", inp)
    (q,) = [e for e in events if isinstance(e, ApprovalNeeded)]  # it asks which job first
    assert q.kind == "question" and "Which job is this email for at Rivian" in q.payload["question"]
    _, events2 = await run(graph, gw, pg_engine, "r1", resume="ML Platform role; works on serving")
    events = events + events2
    ev = await first_approval(events2)
    args = ev.payload["tool_args"]
    assert args["attachment_path"].endswith("VishwajeetHogaleInfra.pdf")  # the job beats the title
    assert args["attachment_name"] == "VishwajeetHogaleRivian.pdf"
    assert "the job mentions platform" in ev.payload["display"]["resume"]
    from app.streaming.events import Progress, StageStart

    assert any(isinstance(e, StageStart) and e.node == "pick_resume" for e in events)
    notes = [e.message for e in events if isinstance(e, Progress)]
    assert any(n.startswith("resume: VishwajeetHogaleInfra.pdf (the job mentions") for n in notes)
    dec = await Approvals(pg_engine).decide(ev.payload["approval_id"], "approved")
    out, _ = await run(graph, gw, pg_engine, "r1", resume=dec)
    assert out.status == "ok" and coldmail[-1]["attachment_name"] == "VishwajeetHogaleRivian.pdf"
    from sqlalchemy import text

    async with pg_engine.connect() as c:  # stored, so follow-ups reuse it
        stored = (await c.execute(text("SELECT resume_file FROM outreach"))).scalar_one()
    assert stored.endswith("VishwajeetHogaleInfra.pdf")

    # the job given up front: no question; the job says perception
    inp_cv = {**inp, "contact": "Lu Chen", "email": "lu@rivian.com", "job": "Perception Engineer"}
    _, events = await run(graph, gw, pg_engine, "r0", inp_cv)
    ev = await first_approval(events)
    assert ev.payload["tool_args"]["attachment_path"].endswith("VishwajeetHogalePerception.pdf")
    assert ev.payload["display"]["category"] == "Computer Vision & Deep Learning"

    # someone at a company I have a tailored resume for gets that one
    inp2 = {
        "contact": "Ann Kim",
        "email": "ann@apple.com",
        "company": "Apple",
        "title": "Recruiter",
        "job": "ML Engineer",
    }
    _, events = await run(graph, gw, pg_engine, "r2", inp2)
    ev = await first_approval(events)
    assert ev.payload["tool_args"]["attachment_path"].endswith("VishwajeetHogaleApple.pdf")
    assert "made for Apple" in ev.payload["display"]["resume"]

    # I can name the resume myself
    inp3 = {**inp2, "contact": "Bo Park", "email": "bo@apple.com", "resume": "Infra"}
    _, events = await run(graph, gw, pg_engine, "r3", inp3)
    ev = await first_approval(events)
    assert ev.payload["tool_args"]["attachment_path"].endswith("VishwajeetHogaleInfra.pdf")


def test_old_mail_from_their_address_is_not_a_reply():
    """Regression: my own second account had older mail 'from' it -> marked replied."""
    from datetime import UTC, datetime

    from app.agents.outreach.graph import is_reply

    sent = datetime(2026, 12, 22, 23, 43, tzinfo=UTC)
    old = {
        "from_email": "me7@gmail.com",
        "date": "Mon, 21 Dec 2026 10:00:00 +0000",
        "thread_id": "x",
    }
    new = {**old, "date": "Wed, 23 Dec 2026 09:00:00 +0000"}
    assert not is_reply(old, "me7@gmail.com", sent, "t1")
    assert is_reply(new, "me7@gmail.com", sent, "t1")
    assert not is_reply(new, "other@x.com", sent, "t1")
    mine = {"from_email": "me7@gmail.com", "thread_id": "t1", "message_count": 1, "date": ""}
    assert not is_reply(mine, "me7@gmail.com", sent, "t1")  # only my email in the thread
    assert is_reply({**mine, "message_count": 2}, "me7@gmail.com", sent, "t1")
    assert not is_reply(new, "me7@gmail.com", None, None)  # no send on record: can't tell


def test_follow_up_now_overrides_the_date_only_when_i_ask():
    from datetime import UTC, datetime

    now = datetime(2026, 12, 23, tzinfo=UTC)
    o = {"status": "sent", "next_follow_up_at": "2026-12-27T23:43:18+00:00"}
    assert decide_step(o, now, manual=True)[0] is None  # "email them": not due yet
    assert decide_step(o, now, manual=True, asked_now=True)[0] == "follow_up_1"
    assert decide_step(o, now, manual=False, asked_now=True)[0] is None  # scheduler: never early
    replied = {"status": "replied", "next_follow_up_at": None}
    assert decide_step(replied, now, manual=True, asked_now=True)[0] is None


def test_reach_out_again_after_seven_days():
    from datetime import UTC, datetime

    now = datetime(2026, 12, 30, 12, tzinfo=UTC)
    recent = {
        "status": "sent",
        "last_sent_at": "2026-12-27T10:00:00+00:00",
        "next_follow_up_at": "2027-01-01T10:00:00+00:00",
    }
    old = {**recent, "last_sent_at": "2026-12-20T10:00:00+00:00"}
    done = {
        "status": "follow_up_2",
        "last_sent_at": "2026-12-01T10:00:00+00:00",
        "next_follow_up_at": None,
    }

    # "reach out": only 7+ days after the last email
    step, why = decide_step(recent, now, manual=True, want="reach_out")
    assert step is None and "reach out again on 2027-01-03" in why
    assert decide_step(old, now, manual=True, want="reach_out")[0] == "reach_out"
    # "email X": follow-up not due + 7 days passed -> fresh first email; under 7 -> both dates
    assert decide_step(old, now, manual=True)[0] == "reach_out"
    step, why = decide_step(recent, now, manual=True)
    assert step is None and "2027-01-03" in why and "follow-up is due 2027-01-01" in why
    # a due follow-up comes first when I don't say which
    due = {**old, "next_follow_up_at": "2026-12-29T10:00:00+00:00"}
    assert decide_step(due, now, manual=True)[0] == "follow_up_1"
    # the sequence is over: reach out again after 7 days
    assert decide_step(done, now, manual=True)[0] == "reach_out"
    assert "reach out" in decide_step(done, now, manual=True, want="follow_up")[1]
    just_done = {**done, "last_sent_at": "2026-12-30T00:06:00+00:00"}
    step, why = decide_step(just_done, now, manual=True)
    assert step is None and why.startswith("the first email and both follow-ups were sent")
    # never to someone who replied; the scheduler never sends a reach-out by itself
    assert decide_step({**old, "status": "replied"}, now, manual=True, want="reach_out")[0] is None
    assert decide_step(done, now)[0] is None
    assert decide_step({**old, "last_sent_at": None}, now, manual=True, want="reach_out")[0] is None


async def test_fresh_reach_out_is_sent_and_tracked(fake_llm, gateway_factory, pg_engine, coldmail):
    from datetime import UTC, datetime, timedelta

    from app.tools.db_tools import update_outreach, upsert_contact

    fake_llm.handler = handler
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=False)
    c = await upsert_contact(
        {"name": "Ann Kim", "email": "ann@beta.io", "company": "Beta", "title": "ML Lead"}
    )
    cid = c["contact"]["id"]
    sent_at = datetime.now(UTC) - timedelta(days=9)
    await update_outreach(
        cid,
        {
            "status": "sent",
            "last_sent_at": sent_at.isoformat(),
            "gmail_thread_id": "old",
            "next_follow_up_at": (datetime.now(UTC) + timedelta(days=3)).isoformat(),
        },
    )
    _, events = await run(graph, gw, pg_engine, "ra1", {"contact_id": cid, "want_reach_out": True})
    ev = await first_approval(events)
    assert (
        ev.payload["display"]["step"] == "first email"
        and ev.payload["display"]["thread_id"] is None
    )
    dec = await Approvals(pg_engine).decide(ev.payload["approval_id"], "approved")
    out, _ = await run(graph, gw, pg_engine, "ra1", resume=dec)
    assert out.status == "ok" and out.result["action"] == "sent" and len(coldmail) == 1
    status, thread, _, notes = await outreach_row(pg_engine)
    assert status == "sent" and thread == "th1" and "sent reach_out (again)" in notes

    # straight after: under 7 days, so no second reach-out
    out, _ = await run(graph, gw, pg_engine, "ra2", {"contact_id": cid, "want_reach_out": True})
    assert out.result["action"] == "skipped" and "reach out again on" in out.result["reason"]


async def test_follow_up_reuses_the_first_emails_resume(
    fake_llm, gateway_factory, pg_engine, coldmail, tmp_path
):
    from app.tools.db_tools import update_outreach, upsert_contact

    fake_llm.handler = handler
    gw = gateway_factory()
    cfg = resume_folder(tmp_path)
    graph = outreach_graph(gw, pg_engine, dry_run=True, resume=cfg)
    c = await upsert_contact(
        {"name": "Ann Kim", "email": "ann@beta.io", "company": "Beta", "title": "Perception Lead"}
    )
    first = str(tmp_path / "VishwajeetHogaleInfra.pdf")
    await update_outreach(
        c["contact"]["id"],
        {
            "status": "sent",
            "resume_file": first,
            "last_sent_at": (datetime.now(UTC) - timedelta(days=6)).isoformat(),
            "next_follow_up_at": (datetime.now(UTC) - timedelta(days=1)).isoformat(),
        },
    )
    _, events = await run(graph, gw, pg_engine, "fu1", {"contact_id": c["contact"]["id"]})
    ev = await first_approval(events)  # no job question for a follow-up
    assert ev.payload["display"]["step"] == "follow-up 1"
    assert ev.payload["tool_args"]["attachment_path"] == first  # not Perception from the title
    assert "same as the first email" in ev.payload["display"]["resume"]


def test_parse_selection():
    from app.agents.outreach.graph import parse_selection

    rows = [{"status": "new"}, {"status": "sent"}, {"status": "new"}, {"status": "replied"}]
    assert parse_selection("1, 3", rows) == [0, 2]
    assert parse_selection("2-4", rows) == [1, 2, 3]
    assert parse_selection("all", rows) == [0, 1, 2, 3]
    assert parse_selection("new", rows) == [0, 2]
    assert parse_selection("9", rows) == [] and parse_selection("", rows) == []


async def test_email_people_at_a_company_one_draft_and_resume_each(
    fake_llm, gateway_factory, pg_engine, coldmail, tmp_path
):
    """'email people at Lumen': list them, I pick, one role question, then a card per person
    with a resume picked for that person."""
    from app.streaming.events import Progress
    from app.tools.db_tools import upsert_contact

    fake_llm.handler = handler
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=False, resume=resume_folder(tmp_path))
    people = [
        ("Ann Kim", "ann@lumen.ai", "Perception Engineer"),
        ("Bo Park", "bo@lumen.ai", "Recruiter"),
        ("Cy Diaz", "cy@lumen.ai", "ML Platform Engineer"),
    ]
    for name, email, title in people:
        await upsert_contact({"name": name, "email": email, "company": "Lumen AI", "title": title})
    await upsert_contact({"name": "Di Wu", "email": "di@other.com", "company": "Other"})

    _, events = await run(graph, gw, pg_engine, "b1", {"batch": True, "company": "Lumen"})
    (q,) = [e for e in events if isinstance(e, ApprovalNeeded)]
    question = q.payload["question"]
    assert "People at Lumen" in question and "Di Wu" not in question
    assert "1. Ann Kim · Perception Engineer · not contacted" in question

    _, events = await run(graph, gw, pg_engine, "b1", resume="1, 3")
    (q,) = [e for e in events if isinstance(e, ApprovalNeeded)]
    assert "Which role at Lumen AI are these 2 email(s) about" in q.payload["question"]

    _, events = await run(graph, gw, pg_engine, "b1", resume="")  # skip: go by their titles
    ev = await first_approval(events)
    assert ev.payload["tool_args"]["to"] == "ann@lumen.ai"
    assert ev.payload["tool_args"]["attachment_path"].endswith("VishwajeetHogalePerception.pdf")
    assert any(isinstance(e, Progress) and e.message == "person 1 of 2: Ann Kim" for e in events)
    dec = await Approvals(pg_engine).decide(ev.payload["approval_id"], "approved")

    _, events = await run(graph, gw, pg_engine, "b1", resume=dec)
    ev = await first_approval(events)  # the next person, without asking again
    assert ev.payload["tool_args"]["to"] == "cy@lumen.ai"
    assert ev.payload["tool_args"]["attachment_path"].endswith("VishwajeetHogaleInfra.pdf")
    dec = await Approvals(pg_engine).decide(ev.payload["approval_id"], "rejected")

    out, _ = await run(graph, gw, pg_engine, "b1", resume=dec)
    assert out.status == "ok"
    assert [c["to"] for c in coldmail] == ["ann@lumen.ai"]  # only the approved one
    text = summarize(out.result)
    assert text.startswith("People at Lumen AI:")
    assert (
        "Sent the first email to Ann Kim" in text
        and "you rejected the first email to Cy Diaz" in text
    )


async def test_email_people_at_a_company_with_no_contacts(
    fake_llm, gateway_factory, pg_engine, coldmail
):
    fake_llm.handler = handler
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=False)
    out, events = await run(graph, gw, pg_engine, "b2", {"batch": True, "company": "Nowhere"})
    assert out.status == "ok" and not [e for e in events if isinstance(e, ApprovalNeeded)]
    assert "no contacts at Nowhere" in summarize(out.result)

    # the company filed under the person (small models do this): still the company
    out, _ = await run(graph, gw, pg_engine, "b3", {"batch": True, "contact": "Elsewhere"})
    assert "no contacts at Elsewhere" in summarize(out.result)


def test_focus_words_allow_typos_but_not_false_friends(tmp_path):
    from app.agents.outreach import resume_pick as rp
    from app.config import ResumePickSettings

    cfg = ResumePickSettings(**resume_folder(tmp_path))
    found = rp.variants(tmp_path)
    assert rp.by_focus("Percpetion focussed", found, cfg)[0] == "Perception"
    assert rp.by_focus("an infra role", found, cfg)[0] == "Infra"  # the variant's own name
    cfg.focus["Perception"].append("sensor")
    assert rp.by_focus("Senior Manager", found, cfg) is None  # senior is not sensor


async def test_title_matched_by_meaning_only_with_a_clear_winner(
    fake_llm, gateway_factory, pg_engine, coldmail, tmp_path, monkeypatch
):
    from app.tools.db_tools import upsert_contact

    fake_llm.handler = handler
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=False, resume=resume_folder(tmp_path))

    async def closest_focus(text):
        if "autonomy" in text:
            return [{"variant": "Perception", "score": 0.62}, {"variant": "Infra", "score": 0.48}]
        return [{"variant": "Infra", "score": 0.50}, {"variant": "Perception", "score": 0.49}]

    monkeypatch.setitem(
        tool_registry.REGISTRY,
        "resumes.closest_focus",
        ToolSpec(
            name="resumes.closest_focus", description="", side_effect="read", func=closest_focus
        ),
    )
    a = await upsert_contact(
        {"name": "Al Ng", "email": "al@x.io", "company": "X", "title": "Staff Engineer, autonomy"}
    )
    _, events = await run(graph, gw, pg_engine, "m1", {"contact_id": a["contact"]["id"]})
    (q,) = [e for e in events if isinstance(e, ApprovalNeeded)]
    assert "Which job" in q.payload["question"]  # skip it: go by their title
    _, events = await run(graph, gw, pg_engine, "m1", resume="")
    ev = await first_approval(events)
    assert ev.payload["tool_args"]["attachment_path"].endswith("VishwajeetHogalePerception.pdf")
    assert "their title is closest to Perception (meaning)" in ev.payload["display"]["resume"]

    b = await upsert_contact({"name": "Bo Li", "email": "bo@x.io", "company": "X", "title": "CEO"})
    _, events = await run(graph, gw, pg_engine, "m2", {"contact_id": b["contact"]["id"]})
    _, events = await run(graph, gw, pg_engine, "m2", resume="")
    ev = await first_approval(events)  # no clear winner: the default
    assert ev.payload["tool_args"]["attachment_path"].endswith("VishwajeetHogaleGeneral.pdf")


async def test_a_role_i_name_sets_the_template_even_for_a_follow_up(
    fake_llm, gateway_factory, pg_engine, coldmail, tmp_path
):
    from app.tools.db_tools import update_outreach, upsert_contact

    fake_llm.handler = handler
    gw = gateway_factory()
    graph = outreach_graph(gw, pg_engine, dry_run=True, resume=resume_folder(tmp_path))
    c = await upsert_contact({"name": "Cy Wu", "email": "cy@x.io", "company": "X", "title": "VP"})
    cid = c["contact"]["id"]
    await update_outreach(
        cid,
        {
            "status": "sent",
            "category": "ML, Evaluation & Agentic",  # the first email's template
            "last_sent_at": (datetime.now(UTC) - timedelta(days=3)).isoformat(),
            "next_follow_up_at": (datetime.now(UTC) - timedelta(days=1)).isoformat(),
        },
    )
    _, events = await run(graph, gw, pg_engine, "t1", {"contact_id": cid})
    ev = await first_approval(events)  # no role named: keeps the first email's template
    assert ev.payload["display"]["category"] == "ML, Evaluation & Agentic"

    _, events = await run(graph, gw, pg_engine, "t2", {"contact_id": cid, "job": "Percpetion"})
    ev = await first_approval(events)
    assert ev.payload["tool_args"]["attachment_path"].endswith("VishwajeetHogalePerception.pdf")
    assert ev.payload["display"]["category"] == "Computer Vision & Deep Learning"


async def test_only_tailored_resumes_pick_by_content_else_the_newest(
    fake_llm, gateway_factory, pg_engine, coldmail, tmp_path, monkeypatch
):
    """A folder of resumes made for past jobs (no Perception/Infra/... ones): the job or title
    is matched to their content, a clear lead only; otherwise my newest resume."""
    import os

    from app.tools.db_tools import upsert_contact

    fake_llm.handler = handler
    gw = gateway_factory()
    for i, name in enumerate(("Me_Acme_Robots", "Me_Beta_Copy", "Me_Gamma_Infra")):
        f = tmp_path / f"{name}.pdf"
        f.write_bytes(b"%PDF-1.4 test")
        os.utime(f, (1_000_000 + i, 1_000_000 + i))  # Gamma is the newest
    cfg = {
        "enabled": True,
        "folders": [str(tmp_path)],
        "default": "",  # my newest resume
        "focus": {"Perception": ["perception"]},  # no Perception file: content decides
        "template_for": {"Perception": "computer vision"},
        "rename": "VishwajeetHogale{company}.pdf",
    }
    graph = outreach_graph(gw, pg_engine, dry_run=False, resume=cfg)

    async def index():
        return {}

    async def search(query):
        def hit(n, s):
            return {
                "variant": n,
                "file_path": str(tmp_path / f"{n}.pdf"),
                "score": s,
                "keyword": 0.5,
                "fused": s,
            }

        if "robot" in query.lower():  # a clear lead; Beta is an identical copy of Acme
            return [
                hit("Me_Acme_Robots", 0.75),
                hit("Me_Beta_Copy", 0.75),
                hit("Me_Gamma_Infra", 0.70),
            ]
        return [hit("Me_Acme_Robots", 0.651), hit("Me_Gamma_Infra", 0.649)]  # a near tie

    for name, fn in (("resumes.index", index), ("resumes.search", search)):
        monkeypatch.setitem(
            tool_registry.REGISTRY,
            name,
            ToolSpec(name=name, description="", side_effect="read", func=fn),
        )
    a = await upsert_contact(
        {"name": "Al Ng", "email": "al@z.io", "company": "Z", "title": "Robotics Engineer"}
    )
    _, events = await run(
        graph, gw, pg_engine, "c1", {"contact_id": a["contact"]["id"], "job": "robot learning"}
    )
    ev = await first_approval(events)
    assert ev.payload["tool_args"]["attachment_path"].endswith("Me_Acme_Robots.pdf")
    assert "the job: closest by content (0.75 vs 0.70)" in ev.payload["display"]["resume"]
    assert ev.payload["tool_args"]["attachment_name"] == "VishwajeetHogaleZ.pdf"

    b = await upsert_contact(
        {"name": "Bo Li", "email": "bo@z.io", "company": "Z", "title": "Staff Engineer"}
    )
    _, events = await run(
        graph, gw, pg_engine, "c2", {"contact_id": b["contact"]["id"], "job": "Perception focused"}
    )
    ev = await first_approval(events)  # near tie -> newest; the role still picks the CV template
    assert ev.payload["tool_args"]["attachment_path"].endswith("Me_Gamma_Infra.pdf")
    assert "your newest resume" in ev.payload["display"]["resume"]
    assert ev.payload["display"]["category"] == "Computer Vision & Deep Learning"
