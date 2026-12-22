"""Evals: `agent-os eval <name>` runs a JSONL dataset through the real code path.

  intent           orchestrator intent classification (incl. keyword hints and thresholds)
  inbox_classify   the inbox watcher's reply classifier
  resume_matcher   the full resume matcher graph (needs Postgres + embeddings + indexed resumes)

Each item is traced in Langfuse (tag `eval`, session `eval-<name>-<time>`) and scored
`eval_correct` 1/0, so runs can be compared across models and prompt changes. Datasets live
in evals/datasets/<name>.jsonl.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from app.bootstrap import AppServices
from app.config import ROOT
from app.observability import langfuse as lf

DATASETS = ROOT / "evals" / "datasets"
NAMES = ("intent", "inbox_classify", "resume_matcher")


@dataclass
class ItemResult:
    input: str
    expected: Any
    got: Any
    correct: bool
    extra: dict = field(default_factory=dict)
    seconds: float = 0.0


@dataclass
class EvalReport:
    name: str
    items: list[ItemResult]
    session: str

    @property
    def accuracy(self) -> float:
        return sum(i.correct for i in self.items) / len(self.items) if self.items else 0.0

    def extra_rate(self, key: str) -> float:
        vals = [i.extra[key] for i in self.items if key in i.extra]
        return sum(vals) / len(vals) if vals else 0.0

    def confusion(self) -> Counter:
        return Counter((str(i.expected), str(i.got)) for i in self.items if not i.correct)


def load(name: str, path: Path | None = None) -> list[dict]:
    p = path or DATASETS / f"{name}.jsonl"
    rows = []
    for n, line in enumerate(p.read_text().splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError as e:
                raise ValueError(f"{p.name} line {n}: {e}") from e
    return rows


def _config(name: str, session: str) -> tuple[dict, list]:
    callbacks = lf.run_callbacks()
    return {
        "callbacks": callbacks,
        "metadata": {
            "langfuse_session_id": session,
            "langfuse_tags": ["eval", name],
            "langfuse_trace_name": f"eval:{name}",
        },
        "run_name": f"eval:{name}",
    }, callbacks


async def run_eval(app: AppServices, name: str, *, limit: int | None = None) -> EvalReport:
    if name not in NAMES:
        raise KeyError(f"unknown eval {name!r}; have {', '.join(NAMES)}")
    rows = load(name)[:limit] if limit else load(name)
    session = f"eval-{name}-{datetime.now():%Y%m%d-%H%M%S}"
    fn = {"intent": _intent, "inbox_classify": _inbox, "resume_matcher": _resume}[name]
    items = []
    for row in rows:
        config, callbacks = _config(name, session)
        started = time.monotonic()
        item = await fn(app, row, config)
        item.seconds = round(time.monotonic() - started, 1)
        if tid := lf.trace_id_of(callbacks):
            lf.score(tid, "eval_correct", 1.0 if item.correct else 0.0, comment=str(item.got)[:200])
        items.append(item)
    lf.flush()
    return EvalReport(name, items, session)


async def _intent(app: AppServices, row: dict, config: dict) -> ItemResult:
    from langchain_core.messages import HumanMessage

    from app.orchestrator.nodes import Nodes

    nodes = Nodes(app.settings, app.gateway, app.registry)
    out = await nodes.classify_intent(
        {"request": row["text"], "messages": [HumanMessage(content=row["text"])]},  # type: ignore[typeddict-item]
        config,  # type: ignore[arg-type]
    )
    if out.get("confirm"):
        got = [out["confirm"]["intent"]]
        confirm = True
    else:
        got = [i["intent"] for i in out.get("intents") or []]
        confirm = False
    expected = row["expected"]
    return ItemResult(
        row["text"],
        expected,
        got,
        set(got) == set(expected),
        {"primary_correct": bool(got) and got[0] == expected[0], "asked_to_confirm": confirm},
    )


async def _inbox(app: AppServices, row: dict, config: dict) -> ItemResult:
    from app.agents.inbox_watcher.graph import classify_reply
    from app.llm.structured import StructuredOutputError
    from app.orchestrator.graph import agent_context

    ctx = agent_context(app.settings, app.gateway, app.registry, "inbox_watcher", None)
    try:
        got = (await classify_reply(ctx, row["text"], config)).label  # type: ignore[arg-type]
    except StructuredOutputError as e:
        got = f"error: {e.last_error}"
    return ItemResult(row["text"], row["expected"], got, got == row["expected"])


async def _resume(app: AppServices, row: dict, config: dict) -> ItemResult:
    from langgraph.checkpoint.memory import InMemorySaver

    from app.orchestrator.graph import agent_context

    spec = app.registry.get("resume_matcher")
    ctx = agent_context(app.settings, app.gateway, app.registry, "resume_matcher", app.guard)
    graph = spec.build_graph(ctx, checkpointer=InMemorySaver())
    run_config = {**config, "configurable": {"thread_id": f"eval-{time.time_ns()}"}}
    out = await graph.ainvoke({"input": {"jd": row["jd"]}}, run_config)
    result = out.get("result") or {}
    ranked = [r["variant"] for r in result.get("ranked") or []]
    ok_set = set(row["expected_any"])
    top = ranked[0] if ranked else None
    return ItemResult(
        row["jd"][:80],
        row["expected_any"],
        top,
        top in ok_set,
        {"top3": bool(ok_set & set(ranked[:3])), "top3_list": ranked[:3]},
    )
