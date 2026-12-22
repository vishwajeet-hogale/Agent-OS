"""Eval datasets are valid and the runners score correctly (fake model)."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.bootstrap import AppServices
from app.config import Secrets
from app.db.session import Persistence
from app.evals import NAMES, load, run_eval
from app.registry import tools as tool_registry
from app.registry.agents import AgentRegistry
from tests.conftest import stream_reply

LABELS = {"interested", "rejection", "out_of_office", "other"}


def registry():
    tool_registry.load_local_tools()
    return AgentRegistry.discover(known_tools=set(tool_registry.REGISTRY))


@pytest.mark.parametrize("name", NAMES)
def test_datasets_load_and_use_known_labels(name):
    rows = load(name)
    assert len(rows) >= 5
    if name == "intent":
        intents = {c["intent"] for c in registry().intent_catalog()} | {"general_chat"}
        for r in rows:
            assert set(r["expected"]) <= intents, r
    if name == "inbox_classify":
        assert {r["expected"] for r in rows} == LABELS
    if name == "resume_matcher":
        assert all(r["expected_any"] and len(r["jd"]) >= 20 for r in rows)


def app_for(gw):
    persist = Persistence(InMemorySaver(), None, False, None, None)
    return AppServices(gw.settings, Secrets(), gw, None, persist, registry(), None, False)  # type: ignore[arg-type]


async def test_inbox_eval_scores_labels(fake_llm, gateway_factory):
    def llm(body):
        text = body["messages"][-1]["content"].lower()
        label = "out_of_office" if "office" in text else "interested"
        return stream_reply(json.dumps({"label": label, "reason": "x"}))

    fake_llm.handler = llm
    rep = await run_eval(app_for(gateway_factory()), "inbox_classify")
    by_text = {i.input: i for i in rep.items}
    assert by_text[
        "I am out of the office until January 6 with limited access to email. For urgent matters contact hr@example.com."
    ].correct
    assert 0 < rep.accuracy < 1 and rep.confusion()


async def test_intent_eval_counts_multi_intent_sets(fake_llm, gateway_factory):
    def llm(body):
        return stream_reply(
            json.dumps({"intents": [{"intent": "general_chat", "confidence": 0.9}]})
        )

    fake_llm.handler = llm
    rep = await run_eval(app_for(gateway_factory()), "intent", limit=20)
    chat_rows = [i for i in rep.items if i.expected == ["general_chat"]]
    assert chat_rows and all(i.correct for i in chat_rows)
    # keyword hints still route "which resume ..." even when the model says chat
    assert next(i for i in rep.items if i.input.startswith("which resume")).correct
