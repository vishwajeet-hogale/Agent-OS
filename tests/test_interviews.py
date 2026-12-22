"""Interview log + coach: evidence checks, trends, Postgres storage, chat flow, folder import."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import text

from app.agents.context import AgentContext
from app.agents.interview_coach.scoring import (
    RubricOutput,
    check_evidence,
    quote_in,
    slope,
    trends,
    weakest,
)
from app.registry import tools as tool_registry
from app.registry.agents import AgentRegistry
from app.registry.tools import ToolBox
from app.runtime import run_graph
from app.streaming.sinks import CollectingSink
from app.tools.deps import ToolDeps, set_tool_deps
from tests.conftest import make_settings, stream_reply

NOTES = (
    "Phone screen with Acme. Coding: two-sum variant, I jumped into code without clarifying "
    "edge cases and needed a hint for the hash map approach. Finished with 2 minutes left. "
    "Talked through my Bosch evaluation infra project and explained the metric design well. "
    "Interviewer said my explanation of trade-offs was clear."
)


def rubric_json(coding_quote="needed a hint for the hash map approach", coding=2):
    return json.dumps(
        {
            "coding": {"score": coding, "evidence": [coding_quote], "comment": "needed help"},
            "communication": {
                "score": 4,
                "evidence": ["my explanation of trade-offs was clear"],
                "comment": "clear",
            },
            "project_depth": {
                "score": 4,
                "evidence": ["explained the metric design well"],
                "comment": "good depth",
            },
            "behavioral": {
                "score": 5,
                "evidence": ["I led a team of 40 engineers"],  # invented: not in the notes
                "comment": "great",
            },
            "summary": "Solid project talk; coding needs work.",
        }
    )


# ----- pure -------------------------------------------------------------------------------


def test_quote_in_accepts_real_and_rejects_invented():
    assert quote_in("needed a hint for the hash map approach", NOTES)
    assert quote_in("Needed a hint for the hash-map approach.", NOTES)  # small differences ok
    assert quote_in("“my explanation of trade-offs was clear”", NOTES)
    assert not quote_in("I led a team of 40 engineers", NOTES)
    assert not quote_in("hint", NOTES)  # too short to be evidence


def test_check_evidence_drops_unsupported_scores():
    scores = check_evidence(RubricOutput.model_validate_json(rubric_json()), NOTES)
    assert scores["coding"]["supported"] and scores["coding"]["score"] == 2
    assert not scores["behavioral"]["supported"] and scores["behavioral"]["evidence"] == []
    assert "system_design" not in scores  # not in the notes: not scored


def test_trends_and_weakest():
    def iv(i, coding, comm):
        return {
            "id": i,
            "company": f"C{i}",
            "round": None,
            "date": None,
            "scores": {
                "coding": {"score": coding, "evidence": [f"q{i}"], "supported": True},
                "communication": {"score": comm, "evidence": [f"c{i}"], "supported": True},
                "behavioral": {"score": 1, "evidence": [], "supported": False},
            },
        }

    ivs = [iv(1, 2, 4), iv(2, 3, 4), iv(3, 4, 3)]
    t = trends(ivs)
    assert t["coding"]["trend"] == "improving" and t["coding"]["average"] == 3.0
    assert t["communication"]["trend"] == "steady" or t["communication"]["slope"] < 0
    assert "behavioral" not in t  # unsupported scores never count
    w = weakest(t, ivs)
    assert [x["area"] for x in w] == ["coding", "communication"]
    assert w[0]["evidence"][0]["interview_id"] == 1  # lowest-scored interview first
    assert slope([1, 2, 3]) == pytest.approx(1.0)


# ----- graphs against Postgres -----------------------------------------------------------


def llm(body):
    system = body["messages"][0]["content"]
    if system.startswith("You score a software/ML engineering interview"):
        return stream_reply(rubric_json())
    if system.startswith("You coach a job seeker"):
        return stream_reply(
            json.dumps({"tips": [{"area": "coding", "tip": "Clarify edge cases out loud first."}]})
        )
    if system.startswith("You route"):
        return stream_reply(
            json.dumps({"intents": [{"intent": "add_interview", "confidence": 0.9}]})
        )
    if system.startswith("Extract these fields"):
        return stream_reply(json.dumps({"company": "Acme", "round": "phone screen"}))
    return stream_reply("{}")


def agent(gw, pg_engine, name):
    settings = gw.settings
    tool_registry.load_local_tools()
    set_tool_deps(ToolDeps(settings, pg_engine, None))
    spec = AgentRegistry.discover(known_tools=set(tool_registry.REGISTRY)).get(name)
    box = ToolBox(name, spec.manifest.tools, allowlist=[])
    graph = spec.build_graph(AgentContext(settings, gw, box, name), checkpointer=InMemorySaver())
    return graph, spec


async def run(graph, spec, gw, inp, thread="t"):
    out = await run_graph(
        graph,
        {"input": inp},
        settings=gw.settings,
        sink=CollectingSink(),
        thread_id=thread,
        root_agent=spec.name,
        intent=spec.name,
        summarize=spec.summarize,
    )
    assert out.status == "ok", out.error
    return out


async def test_log_stores_in_postgres_and_scores(fake_llm, gateway_factory, pg_engine):
    fake_llm.handler = llm
    gw = gateway_factory()
    graph, spec = agent(gw, pg_engine, "interview_log")
    out = await run(graph, spec, gw, {"notes": NOTES, "company": "Acme", "date": "2026-12-10"})
    assert out.result["created"] and out.result["overall"] == pytest.approx(3.33, abs=0.01)
    assert "no quote found" in out.final  # the invented behavioral quote is called out
    async with pg_engine.connect() as c:
        row = (await c.execute(text("SELECT company, date, overall, notes FROM interviews"))).one()
    assert row[0] == "Acme" and str(row[1]) == "2026-12-10" and row[3] == NOTES

    n_calls = len(fake_llm.requests)
    again = await run(graph, spec, gw, {"notes": NOTES + "  "}, thread="t2")
    assert not again.result["created"] and len(fake_llm.requests) == n_calls  # no rescoring


async def test_log_reads_notes_file(fake_llm, gateway_factory, pg_engine, tmp_path):
    fake_llm.handler = llm
    gw = gateway_factory()
    f = tmp_path / "acme.md"
    f.write_text(NOTES)
    graph, spec = agent(gw, pg_engine, "interview_log")
    await run(graph, spec, gw, {"notes": str(f)})
    async with pg_engine.connect() as c:
        src = (await c.execute(text("SELECT source, source_file FROM interviews"))).one()
    assert src == ("file", str(f))


async def test_coach_scores_unscored_and_reports(fake_llm, gateway_factory, pg_engine):
    fake_llm.handler = llm
    gw = gateway_factory()
    set_tool_deps(ToolDeps(gw.settings, pg_engine, None))
    from app.tools.interviews import add_interview

    await add_interview(notes=NOTES, company="Acme", date="2026-12-01")
    await add_interview(notes=NOTES + " Second onsite.", company="Beta", date="2026-12-15")
    graph, spec = agent(gw, pg_engine, "interview_coach")
    out = await run(graph, spec, gw, {})
    r = out.result
    assert r["interviews"] == 2 and r["scored_now"] == 2
    assert r["weakest"][0]["area"] == "coding"
    assert r["weakest"][0]["tip"].startswith("Clarify")
    assert "behavioral" not in r["trends"]
    assert "Top areas to improve" in out.final and "#1 Acme" in out.final


async def test_coach_with_no_interviews(fake_llm, gateway_factory, pg_engine):
    gw = gateway_factory()
    graph, spec = agent(gw, pg_engine, "interview_coach")
    out = await run(graph, spec, gw, {})
    assert "No interviews stored yet" in out.final


async def test_add_interview_from_chat(fake_llm, gateway_factory, pg_engine):
    from langchain_core.messages import HumanMessage

    from app.orchestrator.graph import build_orchestrator

    fake_llm.handler = llm
    gw = gateway_factory()
    tool_registry.load_local_tools()
    set_tool_deps(ToolDeps(gw.settings, pg_engine, None))
    reg = AgentRegistry.discover(known_tools=set(tool_registry.REGISTRY))
    graph = build_orchestrator(gw.settings, gw, reg, checkpointer=InMemorySaver())
    out = await run_graph(
        graph,
        {"messages": [HumanMessage(content="add this interview:\n" + NOTES)]},
        settings=gw.settings,
        sink=CollectingSink(),
        thread_id="c1",
        root_agent="orchestrator",
        intent="chat",
    )
    assert out.status == "ok" and "Saved Acme · phone screen as #1" in out.final


async def test_import_folder(pg_engine, tmp_path):
    from app.importers.interviews import import_folder

    set_tool_deps(ToolDeps(make_settings(), pg_engine, None))
    (tmp_path / "acme-2026-12-01.md").write_text(NOTES)
    (tmp_path / "tiny.txt").write_text("short")
    (tmp_path / "ignore.json").write_text("{}")
    rep = await import_folder(tmp_path)
    assert rep.added == ["acme-2026-12-01.md"] and rep.skipped == ["tiny.txt"]
    rep2 = await import_folder(tmp_path)
    assert rep2.existing == ["acme-2026-12-01.md"]
    async with pg_engine.connect() as c:
        d = (await c.execute(text("SELECT date FROM interviews"))).scalar_one()
    assert str(d) == "2026-12-01"
