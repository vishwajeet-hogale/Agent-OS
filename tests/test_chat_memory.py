"""Long-term chat memory: storing turns, hybrid search, recall in chat, sessions, outreach notes."""

import json
from datetime import UTC, datetime, timedelta

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import text

from app.memory.chat_store import (
    ChatStore,
    Hit,
    format_hits,
    keyword_query,
    query_terms,
    time_window,
    turn_content,
)
from app.memory.sessions import summarize_sessions
from app.observability.redact import scrub_secrets
from app.registry import tools as tool_registry
from app.registry.agents import AgentRegistry
from app.runtime import run_graph, turn_request
from app.streaming.sinks import CollectingSink
from app.tools.deps import ToolDeps, set_tool_deps
from tests.conftest import FakeEmbedder, make_settings, stream_reply

# ----- pure helpers ---------------------------------------------------------------------------


def test_scrub_secrets_keeps_ordinary_text():
    assert scrub_secrets("key sk-proj-abcdefghijklmnop1234 here") == "key [secret] here"
    assert scrub_secrets("my password: hunter22!") == "my password: [secret]"
    assert scrub_secrets("Bearer abcdefghijklmnopqrstuvwxyz") == "[secret]"
    plain = "email jane@acme.com about tokens and passwords in general"
    assert scrub_secrets(plain) == plain


def test_turn_content_keeps_user_words():
    c = turn_content("u" * 3000, "a" * 3000, 4000)
    assert c.count("u") >= 2000 and len(c) <= 4000 + 30
    assert turn_content("hi", "hello", 100) == "User: hi\nAssistant: hello"


def test_query_terms_and_tsquery():
    terms = query_terms("What did we talk about regarding my Stripe interview last week?")
    assert terms == ["regarding", "stripe", "interview"]
    assert keyword_query(["c++", "node.js"]) == "node | js"  # only [a-z0-9] reaches Postgres
    assert keyword_query(["'; drop table"]) == "drop | table"
    assert keyword_query([]) is None


def test_time_window():
    now = datetime(2026, 12, 22, 15, 0, tzinfo=UTC)
    since, until = time_window("what did I say yesterday", now)
    assert since == datetime(2026, 12, 21, tzinfo=UTC) and until == datetime(
        2026, 12, 22, tzinfo=UTC
    )
    assert time_window("in the last 3 days", now)[0] == now - timedelta(days=3)
    assert time_window("last week", now)[0] == now - timedelta(days=7)
    assert time_window("about stripe", now) == (None, None)


def test_format_hits_budget():
    at = datetime(2026, 12, 1, tzinfo=UTC)
    hits = [
        Hit(i, "turn", "t", "User: x\nAssistant: " + "y" * 500, at, 0.9, False, 1) for i in range(5)
    ]
    out = format_hits(hits, 800)
    assert out.startswith("- [2026-12-01, past chat] User: x / Assistant:") and len(out) <= 800


def test_turn_request_includes_answers():
    vals = {"request": "email Jane", "answers": ["jane@acme.com"]}
    assert turn_request(vals, None, None) == "email Jane\njane@acme.com"
    assert turn_request({}, {"messages": [HumanMessage(content="hi")]}, None) == "hi"


# ----- store on Postgres ----------------------------------------------------------------------


def store_for(pg_engine, **cfg) -> ChatStore:
    return ChatStore(pg_engine, FakeEmbedder(), make_settings(chat_memory=cfg))


async def test_record_and_hybrid_search(pg_engine):
    st = store_for(pg_engine)
    await st.record_turn(
        thread_id="a",
        run_id="r1",
        user="I had my Stripe onsite today, the system design round was about rate limiting",
        assistant="Nice. Rate limiting designs: token bucket, sliding window.",
        intents=["general_chat"],
    )
    await st.record_turn(
        thread_id="b",
        run_id="r2",
        user="I prefer roles in Boston or remote",
        assistant="Noted: Boston or remote.",
    )
    await st.record_turn(
        thread_id="b", run_id="r2", user="duplicate run id", assistant="ignored"
    )  # same run is stored once
    hits = await st.search("stripe system design")
    assert hits and hits[0].thread_id == "a" and hits[0].keyword
    hits = await st.search("where do I want to work? boston")
    assert hits[0].thread_id == "b"
    assert await st.search("kubernetes helm charts") == []  # nothing relevant -> nothing
    async with pg_engine.connect() as c:
        n = (await c.execute(text("SELECT count(*) FROM chat_memory"))).scalar_one()
        idx = (
            await c.execute(
                text(
                    "SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_chat_memory_embedding_ivf'"
                )
            )
        ).scalar_one()
    assert n == 2 and "ivfflat" in idx and "lists='1'" in idx


async def test_secrets_never_stored_and_exclusions(pg_engine):
    st = store_for(pg_engine, exclude_intents=["cold_email"])
    await st.record_turn(
        thread_id="a", run_id="r1", user="my api key = sk-abcdefghijklmnopqrstuv", assistant="ok"
    )
    assert (
        await st.record_turn(
            thread_id="a", run_id="r2", user="email jane", assistant="sent", intents=["cold_email"]
        )
        is None
    )
    async with pg_engine.connect() as c:
        rows = (await c.execute(text("SELECT content FROM chat_memory"))).scalars().all()
    assert rows == ["User: my api key = [secret]\nAssistant: ok"]


async def test_exclude_recent_and_filters(pg_engine):
    st = store_for(pg_engine)
    for i in range(4):
        await st.record_turn(
            thread_id="cur", run_id=f"c{i}", user=f"stripe question {i}", assistant="answer"
        )
    await st.record_turn(
        thread_id="old",
        run_id="o1",
        user="stripe recruiter call notes",
        assistant="ok",
        intents=["general_chat"],
    )
    ids = {h.thread_id for h in await st.search("stripe", k=10, exclude_recent=("cur", 4))}
    assert ids == {"old"}
    got = await st.search("stripe", k=10, exclude_intents=["general_chat"])
    assert {h.thread_id for h in got} == {"cur"}
    future = datetime.now(UTC) + timedelta(days=1)
    assert await st.search("stripe", since=future) == []


async def test_embedding_failure_keeps_turn_and_keyword_search(pg_engine):
    class Down(FakeEmbedder):
        async def embed_documents(self, texts):
            raise RuntimeError("down")

        async def embed_query(self, text):
            raise RuntimeError("down")

    st = ChatStore(pg_engine, Down(), make_settings())
    await st.record_turn(
        thread_id="a", run_id="r1", user="Datadog referral from Priya", assistant="ok"
    )
    hits = await st.search("datadog referral")
    assert hits and hits[0].similarity is None and hits[0].keyword
    st.embedder = FakeEmbedder()
    assert await st.embed_missing() == 1
    assert (await st.stats())["unembedded"] == 0


async def test_forget(pg_engine):
    st = store_for(pg_engine)
    await st.record_turn(thread_id="a", run_id="r1", user="one", assistant="x")
    await st.record_turn(thread_id="b", run_id="r2", user="two", assistant="y")
    assert await st.forget(thread_id="a") == 1
    assert (await st.stats())["turns"] == 1


async def test_backfill_from_runs(pg_engine):
    from app.db.session import RunsRepo

    runs = RunsRepo(pg_engine)
    await runs.start(
        run_id="x1", thread_id="t", intent="chat", trigger="chat", request="hello there"
    )
    await runs.finish("x1", status="ok", summary="hi!", trace_id=None)
    await runs.start(run_id="x2", thread_id="j", intent="inbox", trigger="schedule")
    await runs.finish("x2", status="ok", summary="no replies", trace_id=None)
    st = store_for(pg_engine)
    assert await st.backfill_from_runs() == 1
    assert await st.backfill_from_runs() == 0
    assert await st.embed_missing() == 1


async def test_session_summaries(pg_engine, gateway_factory, fake_llm):
    fake_llm.handler = lambda body: stream_reply("- You prepared for the Stripe onsite.")
    st = store_for(pg_engine, session_idle_minutes=0, session_min_turns=2)
    await st.record_turn(thread_id="s", run_id="r1", user="stripe onsite prep", assistant="ok")
    await st.record_turn(thread_id="s", run_id="r2", user="rate limiter design", assistant="ok")
    await st.record_turn(thread_id="lone", run_id="r3", user="hi", assistant="hello")
    out = await summarize_sessions(st, gateway_factory())
    assert out["summarized"] == ["s"] and not out["failed"]
    assert await st.sessions_to_summarize() == []  # up to date until a new turn arrives
    hits = await st.search("stripe onsite", kinds=["session"])
    assert hits[0].content == "- You prepared for the Stripe onsite."
    await st.record_turn(thread_id="s", run_id="r4", user="more prep", assistant="ok")
    assert await st.sessions_to_summarize() == [("s", 3)]
    await summarize_sessions(st, gateway_factory())
    async with pg_engine.connect() as c:
        n = (
            await c.execute(text("SELECT count(*) FROM chat_memory WHERE kind='session'"))
        ).scalar_one()
    assert n == 1  # replaced, not duplicated


# ----- end to end: a chat turn is remembered and recalled in another session ------------------


async def test_chat_turn_is_remembered_and_recalled(fake_llm, gateway_factory, pg_engine):
    from app.orchestrator.graph import build_orchestrator

    def llm(body):
        system = body["messages"][0]["content"]
        if system.startswith("You route"):
            return stream_reply(
                json.dumps({"intents": [{"intent": "general_chat", "confidence": 0.9}]})
            )
        return stream_reply("Got it.")

    fake_llm.handler = llm
    gw = gateway_factory()
    tool_registry.load_local_tools()
    emb = FakeEmbedder()
    set_tool_deps(ToolDeps(gw.settings, pg_engine, emb))
    store = ChatStore(pg_engine, emb, gw.settings)
    reg = AgentRegistry.discover(known_tools=set(tool_registry.REGISTRY))
    graph = build_orchestrator(gw.settings, gw, reg, checkpointer=InMemorySaver())

    async def say(msg, thread):
        return await run_graph(
            graph,
            {"messages": [HumanMessage(content=msg)]},
            settings=gw.settings,
            sink=CollectingSink(),
            thread_id=thread,
            root_agent="orchestrator",
            intent="chat",
            chat_store=store,
        )

    await say("My Datadog recruiter is Priya and the onsite is on January 9", "s1")
    assert (await store.stats())["turns"] == 1
    await say("when is my Datadog onsite?", "s2")
    system = fake_llm.requests[-1]["messages"][0]["content"]
    assert "From our past conversations" in system and "January 9" in system
    # the same session's recent turns are not repeated as 'past' (they are in the history)
    await say("and who is the Datadog recruiter?", "s1")
    system = fake_llm.requests[-1]["messages"][0]["content"]
    assert "From our past conversations" in system  # s2 is another session: recalled
    assert "Priya and the onsite" not in system.split("From our past conversations")[1]


async def test_outreach_uses_chat_notes_naming_the_contact(pg_engine):
    """chat_notes keeps only turns naming the person, and never outreach's own reports."""
    st = store_for(pg_engine)
    await st.record_turn(
        thread_id="a",
        run_id="r1",
        user="I met Jane Doe from Acme at the NeurIPS career fair",
        assistant="Nice, note it.",
    )
    await st.record_turn(
        thread_id="b",
        run_id="r2",
        user="reach out to Jane Doe at Acme",
        assistant="Dry run: ...",
        intents=["cold_email"],
    )
    await st.record_turn(thread_id="c", run_id="r3", user="Acme stock is up", assistant="ok")
    hits = await st.search("Jane Doe Acme", k=6, kinds=["turn"], exclude_intents=["cold_email"])
    named = [h for h in hits if "doe" in h.content.lower()]
    assert [h.thread_id for h in named] == ["a"]
