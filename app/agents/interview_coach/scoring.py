"""Rubric scoring, evidence checks and trends (shared by interview_log and interview_coach).

A score counts only if at least one of its evidence quotes is really in the notes: the model's
quotes are checked against the text, so a made-up quote cannot support a score.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from statistics import mean
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.agents.context import AgentContext
from app.llm.structured import structured
from app.prompts import load_prompt
from app.tools.interviews import DIMENSIONS

MIN_MATCH = 0.85  # share of a quote that must match the notes verbatim (after normalising)
TREND_STEP = 0.25  # score change per interview that counts as improving/declining
SMART_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'"})


class DimScore(BaseModel):
    score: int = Field(ge=1, le=5)
    evidence: list[str] = Field(
        default_factory=list, description="1-2 short quotes copied exactly from the notes"
    )
    comment: str = Field("", description="one short sentence")


class RubricOutput(BaseModel):
    coding: DimScore | None = None
    system_design: DimScore | None = None
    communication: DimScore | None = None
    project_depth: DimScore | None = None
    behavioral: DimScore | None = None
    summary: str = Field("", description="two sentences on how the interview went")


class Tip(BaseModel):
    area: str
    tip: str = Field(description="one concrete thing to practise, in one or two sentences")


class Advice(BaseModel):
    tips: list[Tip]


def _norm(s: str) -> str:
    """Lowercase words only: punctuation, quotes and hyphens do not decide a match."""
    s = s.lower().translate(SMART_QUOTES)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9']+", " ", s)).strip(" '")


def quote_in(quote: str, notes: str) -> bool:
    q, n = _norm(quote), _norm(notes)
    if len(q) < 8:
        return False
    if q in n:
        return True
    m = SequenceMatcher(None, n, q, autojunk=False).find_longest_match(0, len(n), 0, len(q))
    return m.size / len(q) >= MIN_MATCH


def check_evidence(rubric: RubricOutput, notes: str) -> dict[str, dict[str, Any]]:
    """Scores as stored: {dim: {score, evidence (verified only), comment, supported}}."""
    out: dict[str, dict[str, Any]] = {}
    for dim in DIMENSIONS:
        d: DimScore | None = getattr(rubric, dim)
        if d is None:
            continue
        good = [q.strip() for q in d.evidence if quote_in(q, notes)][:2]
        out[dim] = {
            "score": d.score,
            "evidence": good,
            "comment": d.comment,
            "supported": bool(good),
        }
    return out


def overall_of(scores: dict[str, dict[str, Any]]) -> float | None:
    vals = [v["score"] for v in scores.values() if v.get("supported")]
    return round(mean(vals), 2) if vals else None


async def score_notes(
    ctx: AgentContext, notes: str, config: RunnableConfig
) -> tuple[dict[str, dict[str, Any]], float | None, str]:
    msgs = [
        SystemMessage(content=load_prompt(__file__, "rubric.md")),
        HumanMessage(content=notes[:8000]),
    ]
    rubric = await structured(
        ctx.gateway,
        RubricOutput,
        msgs,
        node="interview_coach",
        config=config,
        thinking=ctx.thinking("interview_coach"),
    )
    scores = check_evidence(rubric, notes)
    return scores, overall_of(scores), rubric.summary


def slope(ys: list[float]) -> float:
    n = len(ys)
    if n < 2:
        return 0.0
    xbar, ybar = (n - 1) / 2, mean(ys)
    den = sum((x - xbar) ** 2 for x in range(n))
    return sum((x - xbar) * (y - ybar) for x, y in enumerate(ys)) / den


def trends(interviews: list[dict]) -> dict[str, dict[str, Any]]:
    """Per dimension over interviews (oldest first), supported scores only."""
    out: dict[str, dict[str, Any]] = {}
    for dim in DIMENSIONS:
        series = [
            (i, i["scores"][dim])
            for i in interviews
            if (i.get("scores") or {}).get(dim, {}).get("supported")
        ]
        if not series:
            continue
        ys = [float(s["score"]) for _, s in series]
        k = slope(ys)
        label = "improving" if k >= TREND_STEP else "declining" if k <= -TREND_STEP else "steady"
        out[dim] = {
            "n": len(ys),
            "average": round(mean(ys), 2),
            "latest": ys[-1],
            "slope": round(k, 2),
            "trend": label if len(ys) > 1 else "single interview",
            "points": [{"interview_id": i["id"], "score": s["score"]} for i, s in series],
        }
    return out


def weakest(trend: dict[str, dict[str, Any]], interviews: list[dict], k: int = 3) -> list[dict]:
    """The k lowest-average dimensions, each with evidence from its lowest-scored interviews."""
    by_id = {i["id"]: i for i in interviews}
    order = sorted(trend.items(), key=lambda kv: (kv[1]["average"], kv[1]["latest"]))
    out = []
    for dim, t in order[:k]:
        worst = sorted(t["points"], key=lambda p: p["score"])[:2]
        evidence = []
        for p in worst:
            i = by_id[p["interview_id"]]
            s = i["scores"][dim]
            evidence.append(
                {
                    "interview_id": i["id"],
                    "label": label(i),
                    "score": s["score"],
                    "quotes": s["evidence"],
                    "comment": s.get("comment", ""),
                }
            )
        out.append(
            {"area": dim, "average": t["average"], "trend": t["trend"], "evidence": evidence}
        )
    return out


def label(i: dict) -> str:
    parts = [i.get("company") or "unknown company", i.get("round"), i.get("date")]
    return f"#{i['id']} " + " · ".join(p for p in parts if p)
