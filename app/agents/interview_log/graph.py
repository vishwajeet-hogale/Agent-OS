"""Interview log: read notes (pasted or file) -> store in Postgres -> rubric score."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.agents.context import AgentContext
from app.agents.interview_coach.graph import NICE
from app.agents.interview_coach.scoring import score_notes
from app.agents.interview_log.schemas import InterviewLogInput, InterviewLogResult
from app.llm.structured import StructuredOutputError

NAME = "interview_log"


class State(TypedDict, total=False):
    input: dict
    result: dict


def looks_like_path(s: str) -> bool:
    s = s.strip()
    return "\n" not in s and len(s) < 500 and bool(re.search(r"\.(pdf|txt|md)$", s, re.I))


def build_graph(ctx: AgentContext, checkpointer=None):
    tools = ctx.tools
    assert tools is not None

    async def save_and_score(state: State, config: RunnableConfig) -> dict:
        inp = InterviewLogInput.model_validate(state["input"])
        notes, source, source_file = inp.notes, "chat", None
        if looks_like_path(notes):
            path = str(Path(notes).expanduser())
            tool = "pdf.extract" if path.lower().endswith(".pdf") else "fs.read_text"
            notes = await tools.call(tool, {"path": path}, config=config)
            source, source_file = "file", path
        added = await tools.call(
            "interviews.add",
            {
                "notes": notes,
                "company": inp.company,
                "round": inp.round,
                "date": inp.date,
                "source": source,
                "source_file": source_file,
            },
            config=config,
        )
        i = added["interview"]
        res = InterviewLogResult(
            interview_id=i["id"],
            created=added["created"],
            company=i["company"],
            round=i["round"],
            date=i["date"],
            scores=i["scores"] or {},
            overall=i["overall"],
            summary=i["summary"],
        )
        if not i["scored"]:
            try:
                scores, overall, summary = await score_notes(ctx, notes, config)
                await tools.call(
                    "interviews.save_scores",
                    {
                        "interview_id": i["id"],
                        "scores": scores,
                        "overall": overall,
                        "summary": summary,
                    },
                    config=config,
                )
                res.scores, res.overall, res.summary = scores, overall, summary
            except StructuredOutputError as e:
                res.note = f"saved, but scoring failed ({e.last_error}); it will be retried in the next report"
        return {"result": res.model_dump()}

    g = StateGraph(State)
    g.add_node("save_and_score", save_and_score)
    g.add_edge(START, "save_and_score")
    g.add_edge("save_and_score", END)
    return g.compile(checkpointer=checkpointer, name=NAME)


def summarize(result: dict) -> str:
    r = InterviewLogResult.model_validate(result)
    what = " · ".join(x for x in (r.company, r.round, r.date) if x) or "interview"
    head = (
        f"Saved {what} as #{r.interview_id}."
        if r.created
        else f"Already saved as #{r.interview_id} ({what})."
    )
    lines = [head]
    if r.scores:
        lines += ["", "| Area | Score | Evidence |", "|---|---|---|"]
        for dim, s in r.scores.items():
            ev = f"“{s['evidence'][0]}”" if s.get("evidence") else "_no quote found: not counted_"
            lines.append(f"| {NICE.get(dim, dim)} | {s['score']}/5 | {ev} |")
        if r.overall is not None:
            lines.append(f"\nOverall {r.overall}/5. {r.summary or ''}".rstrip())
    if r.note:
        lines.append(f"_{r.note}_")
    return "\n".join(lines)
