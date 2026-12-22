"""DB tools: Postgres-enforced read-only queries, previewed writes, approval-gated execution."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import text

from app.agents.context import AgentContext
from app.agents.db_assistant.graph import build_graph, summarize
from app.registry import tools as tool_registry
from app.registry.approvals import Approvals, DbGuard
from app.registry.tools import ToolBox, ToolError, ToolRejected
from app.runtime import run_graph
from app.streaming.events import ApprovalNeeded
from app.streaming.sinks import CollectingSink
from app.tools.db_admin import SqlRejected, check_sql, execute, preview, query, schema
from app.tools.deps import ToolDeps, set_tool_deps
from tests.conftest import make_settings, stream_reply


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM contacts",  # not a read
        "SELECT 1; DROP TABLE contacts",  # two statements
        "SELECT set_config('role', 'agent', true)",  # role escape
        "SELECT pg_read_file('/etc/passwd')",
        "WITH x AS (DELETE FROM contacts RETURNING *) SELECT * FROM x",
        "COPY contacts TO '/tmp/x'",
    ],
)
def test_read_rejections(sql):
    with pytest.raises(SqlRejected):
        check_sql(sql, "read")


def test_read_allows_semicolon_in_literal_and_comments():
    assert check_sql("SELECT ';' AS x -- hi\n;", "read") == "SELECT ';' AS x"


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM contacts",
        "DROP TABLE contacts",
        "UPDATE approvals SET status = 'approved'",
        "DELETE FROM idempotency",
        "TRUNCATE contacts",
        "INSERT INTO checkpoints VALUES (1)",
    ],
)
def test_write_rejections(sql):
    with pytest.raises(SqlRejected):
        check_sql(sql, "write")


async def seed(pg_engine):
    set_tool_deps(ToolDeps(make_settings(), pg_engine, None))
    async with pg_engine.begin() as c:
        await c.execute(
            text(
                "INSERT INTO contacts (id, name, company, email) VALUES "
                "(1, 'Ada Lovelace', 'Acme', 'ada@acme.com'), (2, 'Bo Chen', 'Beta', 'bo@beta.com')"
            )
        )
        await c.execute(
            text("INSERT INTO outreach (contact_id, status) VALUES (1, 'sent'), (2, 'new')")
        )
        await c.execute(
            text(
                "INSERT INTO approvals (id, thread_id, run_id, graph, agent, kind, payload_json) "
                "VALUES ('a1', 't', 'r', 'g', 'outreach', 'send_email', '{}')"
            )
        )


async def test_query_is_read_only_and_limited_to_data_tables(pg_engine):
    await seed(pg_engine)
    out = await query(
        "SELECT c.name, o.status FROM contacts c JOIN outreach o ON o.contact_id = c.id ORDER BY 1"
    )
    assert out["rows"] == [
        {"name": "Ada Lovelace", "status": "sent"},
        {"name": "Bo Chen", "status": "new"},
    ]
    with pytest.raises(ToolError, match="permission denied"):
        await query("SELECT * FROM approvals")  # the safety machinery is not readable
    tables = {t["table"]: t for t in await schema()}
    assert tables["contacts"]["writable"] and not tables["runs"]["writable"]
    assert "approvals" not in tables
    assert not any("embedding" in c for c in tables["chat_memory"]["columns"])


async def test_preview_rolls_back_and_execute_needs_token(pg_engine):
    await seed(pg_engine)
    pv = await preview("UPDATE outreach SET status = 'replied' WHERE contact_id = 1")
    assert pv["affected"] == 1 and pv["sample"][0]["status"] == "replied" and not pv["all_rows"]
    assert (await query("SELECT status FROM outreach WHERE contact_id = 1"))["rows"][0][
        "status"
    ] == "sent"
    assert (await preview("DELETE FROM outreach"))["all_rows"]
    box = ToolBox("db_assistant", ["db.execute"], allowlist=[], guard=DbGuard(pg_engine))
    tool_registry.load_local_tools()
    with pytest.raises(ToolRejected):  # no approval token, no write
        await box.call("db.execute", {"sql": "DELETE FROM contacts WHERE id = 2"})
    out = await execute("DELETE FROM contacts WHERE id = 2")  # the function itself, as approved
    assert out["affected"] == 1


def sql_llm(plan):
    def handler(body):
        return stream_reply(json.dumps(plan))

    return handler


async def run(graph, settings, pg_engine, thread, inp=None, resume=None):
    sink = CollectingSink()
    out = await run_graph(
        graph,
        {"input": inp} if inp is not None else None,
        settings=settings,
        sink=sink,
        thread_id=thread,
        root_agent="db_assistant",
        intent="query_db",
        resume=resume,
        approvals=Approvals(pg_engine),
        graph_name="db_assistant",
        summarize=summarize,
    )
    return out, sink.events


def agent(gw, pg_engine):
    tool_registry.load_local_tools()
    set_tool_deps(ToolDeps(gw.settings, pg_engine, None))
    tools = ["db.schema", "db.query", "db.preview", "db.execute"]
    box = ToolBox("db_assistant", tools, allowlist=[], guard=DbGuard(pg_engine))
    return build_graph(
        AgentContext(gw.settings, gw, box, "db_assistant"), checkpointer=InMemorySaver()
    )


async def test_agent_answers_reads(fake_llm, gateway_factory, pg_engine):
    await seed(pg_engine)
    fake_llm.handler = sql_llm(
        {
            "kind": "read",
            "sql": "SELECT count(*) AS contacts FROM contacts",
            "explanation": "Counts contacts.",
        }
    )
    gw = gateway_factory()
    out, _ = await run(
        agent(gw, pg_engine), gw.settings, pg_engine, "q1", {"request": "how many contacts?"}
    )
    assert out.status == "ok" and "**contacts:** 2" in out.final


async def test_agent_write_waits_for_approval_and_edit_is_previewed_again(
    fake_llm, gateway_factory, pg_engine
):
    await seed(pg_engine)
    fake_llm.handler = sql_llm(
        {
            "kind": "write",
            "sql": "UPDATE outreach SET status = 'replied' WHERE contact_id = 1",
            "explanation": "Marks Ada Lovelace as replied.",
        }
    )
    gw = gateway_factory()
    graph = agent(gw, pg_engine)
    approvals = Approvals(pg_engine)
    out, events = await run(graph, gw.settings, pg_engine, "w1", {"request": "mark Ada as replied"})
    (ev,) = [e for e in events if isinstance(e, ApprovalNeeded)]
    assert out.status == "interrupted" and ev.kind == "db_write"
    assert ev.payload["display"]["affected"] == 1
    # I edit the SQL: it is previewed and shown again instead of running unseen
    edited = {"sql": "UPDATE outreach SET status = 'closed' WHERE contact_id = 1"}
    dec = await approvals.decide(ev.payload["approval_id"], "edited", edited)
    out, events = await run(graph, gw.settings, pg_engine, "w1", resume=dec)
    (ev2,) = [e for e in events if isinstance(e, ApprovalNeeded)]
    assert ev2.payload["tool_args"]["sql"] == edited["sql"]
    async with pg_engine.connect() as c:
        st = (
            await c.execute(text("SELECT status FROM outreach WHERE contact_id = 1"))
        ).scalar_one()
    assert st == "sent"  # nothing changed yet
    dec2 = await approvals.decide(ev2.payload["approval_id"], "approved")
    out, _ = await run(graph, gw.settings, pg_engine, "w1", resume=dec2)
    assert out.status == "ok" and "(1 row(s))" in out.final
    async with pg_engine.connect() as c:
        st = (
            await c.execute(text("SELECT status FROM outreach WHERE contact_id = 1"))
        ).scalar_one()
    assert st == "closed"


async def test_agent_retries_with_db_error_then_fails_cleanly(fake_llm, gateway_factory, pg_engine):
    await seed(pg_engine)
    fake_llm.handler = sql_llm(
        {"kind": "read", "sql": "SELECT nope FROM contacts", "explanation": "x"}
    )
    gw = gateway_factory()
    out, _ = await run(agent(gw, pg_engine), gw.settings, pg_engine, "e1", {"request": "?"})
    assert out.status == "ok" and out.final.startswith("Could not do that: database said")
    assert len(fake_llm.requests) == 2  # one retry with the error


def test_summarize_rejected():
    assert summarize({"action": "rejected", "sql": "DELETE FROM contacts WHERE id = 1"}).startswith(
        "Not changed"
    )
