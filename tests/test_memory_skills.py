"""Memory curator (approval-gated memory.md writes) and skills loading."""

import json

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.context import AgentContext
from app.agents.memory_curator.graph import apply_update
from app.agents.memory_curator.schemas import MemoryUpdate
from app.db.session import RunsRepo
from app.registry import tools as tool_registry
from app.registry.agents import AgentRegistry
from app.registry.approvals import Approvals, DbGuard
from app.registry.tools import ToolBox
from app.runtime import run_graph
from app.skills.loader import catalog, discover, relevant, skills_block
from app.streaming.events import ApprovalNeeded
from app.streaming.sinks import CollectingSink
from app.tools.deps import ToolDeps, set_tool_deps
from tests.conftest import make_settings, stream_reply

# ----- pure -------------------------------------------------------------------------------


def test_apply_update_adds_removes_dedupes_and_blocks_secrets():
    current = "# Memory\n\n- Targets ML engineer roles\n- Lives in Boston\n"
    upd = MemoryUpdate(
        add=[
            "Targets ML engineer roles",  # duplicate
            "Prefers the General resume for agentic roles",
            "Email is me@example.com",  # never stored
            "API key sk-abcdef123456",
        ],
        remove=["- Lives in Boston"],
    )
    content, added, removed = apply_update(current, upd)
    assert added == ["- Prefers the General resume for agentic roles"]
    assert removed == ["- Lives in Boston"]
    assert "Boston" not in content and "example.com" not in content and "sk-" not in content
    assert content.startswith("# Memory")
    first, added2, _ = apply_update("", MemoryUpdate(add=["Graduating December 2026"]))
    assert first.startswith("# Memory") and added2 == ["- Graduating December 2026"]


def write_skill(root, name, desc, agents=None, body="Body of " + "skill"):
    d = root / name
    d.mkdir(parents=True)
    fm = f"---\nname: {name}\ndescription: {desc}\n"
    if agents is not None:
        fm += f"agents: {json.dumps(agents)}\n"
    (d / "SKILL.md").write_text(fm + f"---\n{body} {name}\n")


def test_skills_catalog_relevance_and_scoping(tmp_path):
    write_skill(
        tmp_path,
        "system-design",
        "Checklist for system design interview rounds",
        ["interview_coach", "general_chat"],
    )
    write_skill(tmp_path, "cold-email-style", "Personal lines for cold emails", ["outreach"])
    write_skill(tmp_path, "cooking", "Weeknight dinner recipes")  # all agents
    (tmp_path / "broken.md").write_text("no frontmatter, no description")
    skills = discover(tmp_path)
    assert {s.name for s in skills} == {"system-design", "cold-email-style", "cooking"}
    assert "cold-email-style" not in catalog(skills, "general_chat")
    assert [
        s.name for s in relevant(skills, "general_chat", "help me prep a system design round")
    ] == ["system-design"]
    assert relevant(skills, "general_chat", "what's the weather") == []
    # a skill scoped only to this agent always applies
    assert [s.name for s in relevant(skills, "outreach", "anything")] == ["cold-email-style"]
    assert "Body of skill cold-email-style" in skills_block(tmp_path, "outreach", "x")


# ----- curator graph against Postgres -------------------------------------------------------


def curator_llm(body):
    system = body["messages"][0]["content"]
    if system.startswith("You maintain memory.md"):
        assert "which resume should I use" in body["messages"][-1]["content"]
        return stream_reply(
            json.dumps({"add": ["Prefers the General resume for ML eval roles"], "remove": []})
        )
    return stream_reply("{}")


async def seed_runs(pg_engine):
    runs = RunsRepo(pg_engine)
    await runs.start(
        run_id="r1",
        thread_id="t",
        intent="chat",
        trigger="chat",
        request="which resume should I use for the Acme ML eval role?",
    )
    await runs.finish("r1", status="ok", summary="Best match: General", trace_id=None)


def curator(gw, pg_engine, memory_file, allowlist):
    settings = make_settings(
        paths={"memory_file": str(memory_file), "allowlist": [str(a) for a in allowlist]}
    )
    gw.settings = settings
    tool_registry.load_local_tools()
    set_tool_deps(ToolDeps(settings, pg_engine, None))
    spec = AgentRegistry.discover(known_tools=set(tool_registry.REGISTRY)).get("memory_curator")
    box = ToolBox(
        "memory_curator",
        spec.manifest.tools,
        allowlist=settings.paths.allowlist,
        guard=DbGuard(pg_engine),
    )
    return spec.build_graph(
        AgentContext(settings, gw, box, "memory_curator"), checkpointer=InMemorySaver()
    ), spec


async def run(graph, spec, gw, pg_engine, thread, resume=None):
    sink = CollectingSink()
    out = await run_graph(
        graph,
        None if resume is not None else {"input": {}},
        settings=gw.settings,
        sink=sink,
        thread_id=thread,
        root_agent=spec.name,
        intent=spec.name,
        resume=resume,
        approvals=Approvals(pg_engine),
        graph_name=spec.name,
        summarize=spec.summarize,
    )
    return out, [e for e in sink.events if isinstance(e, ApprovalNeeded)]


async def test_curator_writes_only_after_approval(fake_llm, gateway_factory, pg_engine, tmp_path):
    fake_llm.handler = curator_llm
    gw = gateway_factory()
    mem = tmp_path / "memory.md"
    mem.write_text("# Memory\n\n- Targets ML engineer roles\n")
    await seed_runs(pg_engine)
    graph, spec = curator(gw, pg_engine, mem, [mem])
    out, (ev,) = await run(graph, spec, gw, pg_engine, "m1")
    assert out.status == "interrupted" and ev.kind == "memory_diff"
    assert "+- Prefers the General resume" in ev.payload["diff"]
    assert "General resume" not in mem.read_text()  # nothing written yet

    dec = await Approvals(pg_engine).decide(ev.payload["approval_id"], "approved")
    out, _ = await run(graph, spec, gw, pg_engine, "m1", resume=dec)
    assert out.status == "ok" and "Updated memory.md" in out.final
    assert mem.read_text().endswith("- Prefers the General resume for ML eval roles\n")


async def test_curator_edit_reject_and_stale(fake_llm, gateway_factory, pg_engine, tmp_path):
    fake_llm.handler = curator_llm
    gw = gateway_factory()
    mem = tmp_path / "memory.md"
    mem.write_text("# Memory\n")
    await seed_runs(pg_engine)
    graph, spec = curator(gw, pg_engine, mem, [mem])
    approvals = Approvals(pg_engine)

    _, (ev,) = await run(graph, spec, gw, pg_engine, "rej")
    out, _ = await run(
        graph,
        spec,
        gw,
        pg_engine,
        "rej",
        resume=await approvals.decide(ev.payload["approval_id"], "rejected"),
    )
    assert "rejected" in out.final and mem.read_text() == "# Memory\n"

    _, (ev,) = await run(graph, spec, gw, pg_engine, "edit")
    args = {**ev.payload["tool_args"], "content": "# Memory\n\n- My own wording\n"}
    out, _ = await run(
        graph,
        spec,
        gw,
        pg_engine,
        "edit",
        resume=await approvals.decide(ev.payload["approval_id"], "edited", args),
    )
    assert mem.read_text() == "# Memory\n\n- My own wording\n"

    _, (ev,) = await run(graph, spec, gw, pg_engine, "stale")
    mem.write_text("# Memory\n\n- I edited this by hand meanwhile\n")
    out, _ = await run(
        graph,
        spec,
        gw,
        pg_engine,
        "stale",
        resume=await approvals.decide(ev.payload["approval_id"], "approved"),
    )
    assert "changed since" in out.final and "by hand" in mem.read_text()


async def test_curator_cannot_write_outside_allowlist(
    fake_llm, gateway_factory, pg_engine, tmp_path
):
    fake_llm.handler = curator_llm
    gw = gateway_factory()
    mem = tmp_path / "elsewhere" / "memory.md"
    await seed_runs(pg_engine)
    graph, spec = curator(gw, pg_engine, mem, [tmp_path / "skills"])
    _, (ev,) = await run(graph, spec, gw, pg_engine, "out")
    out, _ = await run(
        graph,
        spec,
        gw,
        pg_engine,
        "out",
        resume=await Approvals(pg_engine).decide(ev.payload["approval_id"], "approved"),
    )
    assert "outside paths.allowlist" in out.final and not mem.exists()


async def test_curator_nothing_to_do(fake_llm, gateway_factory, pg_engine, tmp_path):
    gw = gateway_factory()
    graph, spec = curator(gw, pg_engine, tmp_path / "m.md", [tmp_path / "m.md"])
    out, evs = await run(graph, spec, gw, pg_engine, "n")
    assert out.status == "ok" and not evs and "no activity" in out.final


# ----- chat uses memory and skills; runs record the request ------------------------------------


async def test_chat_prompt_has_memory_and_skills(fake_llm, gateway_factory, pg_engine, tmp_path):
    from app.orchestrator.graph import build_orchestrator

    mem = tmp_path / "memory.md"
    mem.write_text("# Memory\n\n- Graduating December 2026\n")
    skills = tmp_path / "skills"
    write_skill(
        skills,
        "system-design",
        "Checklist for system design interview rounds",
        ["general_chat"],
        body="Requirements first.",
    )

    def llm(body):
        system = body["messages"][0]["content"]
        if system.startswith("You route"):
            return stream_reply(
                json.dumps({"intents": [{"intent": "general_chat", "confidence": 0.9}]})
            )
        return stream_reply("ok")

    fake_llm.handler = llm
    gw = gateway_factory()
    gw.settings = make_settings(paths={"memory_file": str(mem), "skills": str(skills)})
    tool_registry.load_local_tools()
    reg = AgentRegistry.discover(known_tools=set(tool_registry.REGISTRY))
    graph = build_orchestrator(gw.settings, gw, reg, checkpointer=InMemorySaver())
    await run_graph(
        graph,
        {"messages": [HumanMessage(content="tips for a system design round?")]},
        settings=gw.settings,
        sink=CollectingSink(),
        thread_id="c",
        root_agent="orchestrator",
        intent="chat",
        runs=RunsRepo(pg_engine),
    )
    chat_system = fake_llm.requests[-1]["messages"][0]["content"]
    assert "Graduating December 2026" in chat_system and "Requirements first." in chat_system
    from sqlalchemy import text

    async with pg_engine.connect() as c:
        req = (await c.execute(text("SELECT request FROM runs"))).scalar_one()
    assert req == "tips for a system design round?"


@pytest.mark.parametrize("name", ["memory_curator", "inbox_watcher"])
def test_scheduled_agents_are_jobs(name):
    tool_registry.load_local_tools()
    reg = AgentRegistry.discover(known_tools=set(tool_registry.REGISTRY))
    assert reg.get(name).manifest.trigger in ("schedule", "both")
