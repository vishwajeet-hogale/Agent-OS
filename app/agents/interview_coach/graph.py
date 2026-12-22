"""Interview coach: score any unscored interviews -> trends -> top 3 areas -> tips."""

from __future__ import annotations

from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.agents.context import AgentContext
from app.agents.interview_coach.schemas import InterviewReport, InterviewReportInput, WeakArea
from app.agents.interview_coach.scoring import Advice, label, score_notes, trends, weakest
from app.llm.structured import StructuredOutputError, structured
from app.prompts import load_prompt
from app.skills.loader import skills_block

NAME = "interview_coach"
NICE = {
    "coding": "Coding",
    "system_design": "System design",
    "communication": "Communication",
    "project_depth": "Project depth",
    "behavioral": "Behavioral",
}


class State(TypedDict, total=False):
    input: dict
    interviews: list[dict]
    scored_now: int
    notes: list[str]
    result: dict


def build_graph(ctx: AgentContext, checkpointer=None):
    tools = ctx.tools
    assert tools is not None

    async def load(state: State, config: RunnableConfig) -> dict:
        inp = InterviewReportInput.model_validate(state.get("input") or {})
        rows = await tools.call(
            "interviews.list",
            {"company": inp.company, "limit": 200, "with_notes": True},
            config=config,
        )
        notes: list[str] = []
        scored = 0
        for i in rows:
            if i["scored"]:
                continue
            try:
                scores, overall, summary = await score_notes(ctx, i["notes"], config)
            except StructuredOutputError as e:
                notes.append(f"could not score {label(i)} ({e.last_error})")
                continue
            saved = await tools.call(
                "interviews.save_scores",
                {"interview_id": i["id"], "scores": scores, "overall": overall, "summary": summary},
                config=config,
            )
            i.update(saved)
            scored += 1
        for i in rows:
            i.pop("notes", None)  # keep notes out of graph state
        return {"interviews": rows, "scored_now": scored, "notes": notes}

    async def report(state: State, config: RunnableConfig) -> dict:
        interviews = state.get("interviews") or []
        notes = list(state.get("notes") or [])
        if not interviews:
            notes.append("No interviews stored yet. Paste your notes and say “add this interview”.")
            return {"result": InterviewReport(notes=notes).model_dump()}
        t = trends(interviews)
        weak = weakest(t, interviews)
        tips: dict[str, str] = {}
        if weak:
            listing = "\n\n".join(
                f"## {w['area']} (average {w['average']}, {w['trend']})\n"
                + "\n".join(f'- "{q}"' for e in w["evidence"] for q in e["quotes"])
                for w in weak
            )
            try:
                advice = await structured(
                    ctx.gateway,
                    Advice,
                    [
                        SystemMessage(content=advice_prompt(ctx, weak)),
                        HumanMessage(content=listing),
                    ],
                    node="interview_coach",
                    config=config,
                    thinking=ctx.thinking("interview_coach"),
                )
                areas = {w["area"] for w in weak}
                tips = {x.area: x.tip for x in advice.tips if x.area in areas}
            except StructuredOutputError as e:
                notes.append(f"tips unavailable ({e.last_error})")
        result = InterviewReport(
            interviews=len(interviews),
            scored_now=state.get("scored_now", 0),
            trends=t,
            weakest=[WeakArea(**w, tip=tips.get(w["area"])) for w in weak],
            timeline=[
                {"id": i["id"], "label": label(i), "overall": i["overall"]} for i in interviews
            ],
            notes=notes,
        )
        return {"result": result.model_dump()}

    g = StateGraph(State)
    g.add_node("load", load)
    g.add_node("report", report)
    g.add_edge(START, "load")
    g.add_edge("load", "report")
    g.add_edge("report", END)
    return g.compile(checkpointer=checkpointer, name=NAME)


def advice_prompt(ctx: AgentContext, weak: list[dict]) -> str:
    base = load_prompt(__file__, "advice.md")
    areas = " ".join(w["area"].replace("_", " ") for w in weak)
    block = skills_block(ctx.settings.paths.skills, NAME, f"interview {areas}")
    return base + ("\n\n" + block if block else "")


def summarize(result: dict) -> str:
    r = InterviewReport.model_validate(result)
    if not r.interviews:
        return " ".join(r.notes)
    lines = [
        f"**{r.interviews} interview(s)**"
        + (f" ({r.scored_now} scored now)" if r.scored_now else "")
    ]
    if r.trends:
        lines += ["", "| Area | Avg | Latest | Trend | n |", "|---|---|---|---|---|"]
        for dim, t in sorted(r.trends.items(), key=lambda kv: kv[1]["average"]):
            lines.append(
                f"| {NICE.get(dim, dim)} | {t['average']} | {t['latest']:g} | {t['trend']} | {t['n']} |"
            )
    if r.weakest:
        lines += ["", "**Top areas to improve**"]
        for n, w in enumerate(r.weakest, 1):
            lines.append(f"{n}. **{NICE.get(w.area, w.area)}** (avg {w.average}, {w.trend})")
            if w.tip:
                lines.append(f"   - Tip: {w.tip}")
            for e in w.evidence:
                for q in e["quotes"][:1]:
                    lines.append(f"   - {e['label']}: “{q}” ({e['score']}/5)")
    lines += [f"_{n}_" for n in r.notes]
    return "\n".join(lines)
