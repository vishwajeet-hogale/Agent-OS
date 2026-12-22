"""Resume matcher: load JD -> index changed resumes -> retrieve -> rank -> missing keywords."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.agents.context import AgentContext
from app.agents.resume_matcher.schemas import (
    JDKeywords,
    RankedVariant,
    RankOutput,
    ResumeMatchInput,
    ResumeMatchResult,
)
from app.llm.structured import StructuredOutputError, structured
from app.prompts import load_prompt
from app.tools.vectors import resume_text

NAME = "resume_matcher"
CANDIDATES = 5  # variants shown to the model for ranking


class State(TypedDict, total=False):
    input: dict
    jd_text: str
    jd_source: str
    index: dict
    hits: list[dict]
    ranked: list[dict]
    notes: list[str]
    result: dict


def looks_like_path(s: str) -> bool:
    s = s.strip()
    return "\n" not in s and len(s) < 500 and bool(re.search(r"\.(pdf|txt|md)$", s, re.I))


def build_graph(ctx: AgentContext, checkpointer=None):
    tools = ctx.tools
    assert tools is not None

    async def load_jd(state: State, config: RunnableConfig) -> dict:
        jd = ResumeMatchInput.model_validate(state["input"]).jd.strip()
        if looks_like_path(jd):
            path = str(Path(jd).expanduser())
            name = "pdf.extract" if path.lower().endswith(".pdf") else "fs.read_text"
            body = await tools.call(name, {"path": path}, config=config)
            return {"jd_text": body, "jd_source": path}
        return {"jd_text": jd, "jd_source": "text"}

    async def index(state: State, config: RunnableConfig) -> dict:
        return {"index": await tools.call("resumes.index", {}, config=config)}

    async def retrieve(state: State, config: RunnableConfig) -> dict:
        hits = await tools.call("resumes.search", {"query": state["jd_text"]}, config=config)
        return {"hits": hits}

    async def rank(state: State, config: RunnableConfig) -> dict:
        hits = state["hits"]
        notes: list[str] = []
        if not hits:
            return {"ranked": [], "notes": ["no indexed resumes matched"]}
        cands = hits[:CANDIDATES]
        listing = "\n\n".join(
            f"## {h['variant']}\n" + "\n---\n".join(c[:400] for c in h["chunks"][:2]) for h in cands
        )
        msgs = [
            SystemMessage(content=load_prompt(__file__, "rank.md")),
            HumanMessage(
                content=f"# Job description\n{state['jd_text'][:2500]}\n\n"
                f"# Candidate variants\n{listing}"
            ),
        ]
        reasons: dict[str, str] = {}
        order: list[str] = []
        try:
            out = await structured(
                ctx.gateway,
                RankOutput,
                msgs,
                node="resume_rank",
                config=config,
                thinking=ctx.thinking("resume_rank"),
            )
            names = {h["variant"] for h in cands}
            for item in out.ranking:
                if item.variant in names and item.variant not in order:
                    order.append(item.variant)
                    reasons[item.variant] = item.reason
        except StructuredOutputError as e:
            notes.append(f"model ranking failed ({e.last_error}); ordered by similarity")
        # model order for the variants it ranked, then everything else by similarity
        rest = [h["variant"] for h in hits if h["variant"] not in order]
        by_name = {h["variant"]: h for h in hits}
        ranked = [
            RankedVariant(
                variant=v,
                file_path=by_name[v]["file_path"],
                score=by_name[v]["score"],
                reason=reasons.get(v, "similarity to the job description"),
            ).model_dump()
            for v in order + rest
        ]
        return {"ranked": ranked, "notes": notes}

    async def keywords(state: State, config: RunnableConfig) -> dict:
        ranked = state.get("ranked") or []
        notes = list(state.get("notes") or [])
        missing: list[str] = []
        if ranked:
            msgs = [
                SystemMessage(content=load_prompt(__file__, "keywords.md")),
                HumanMessage(content=state["jd_text"][:4000]),
            ]
            try:
                kw = await structured(
                    ctx.gateway,
                    JDKeywords,
                    msgs,
                    node="resume_keywords",
                    config=config,
                    thinking=False,
                )
                top_text = await resume_text(ranked[0]["variant"]) or ""
                missing = missing_keywords(kw.keywords, top_text)
            except StructuredOutputError as e:
                notes.append(f"keyword extraction failed ({e.last_error})")
        top = ranked[0] if ranked else None
        result = ResumeMatchResult(
            ranked=[RankedVariant.model_validate(r) for r in ranked],
            top_variant=top["variant"] if top else None,
            top_file=top["file_path"] if top else None,
            missing_keywords=missing,
            jd_source=state.get("jd_source", "text"),
            index=state.get("index") or {},
            notes=notes,
        )
        return {"result": result.model_dump()}

    g = StateGraph(State)
    for name, fn in [
        ("load_jd", load_jd),
        ("index", index),
        ("retrieve", retrieve),
        ("rank", rank),
        ("keywords", keywords),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "load_jd")
    g.add_edge("load_jd", "index")
    g.add_edge("index", "retrieve")
    g.add_edge("retrieve", "rank")
    g.add_edge("rank", "keywords")
    g.add_edge("keywords", END)
    return g.compile(checkpointer=checkpointer, name=NAME)


STOPWORDS = {
    "a",
    "an",
    "and",
    "or",
    "the",
    "of",
    "for",
    "with",
    "in",
    "on",
    "to",
    "using",
    "via",
    "experience",
    "knowledge",
    "strong",
    "familiarity",
    "proficiency",
    "ability",
    "skills",
}


def _tokens(s: str) -> list[str]:
    words = re.findall(r"[a-z0-9+#]+", s.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


def missing_keywords(keywords: list[str], resume: str) -> list[str]:
    """Keywords whose significant words are not all present in the resume (word level, so
    "3D object detection" matches "object detection in 3D"; plurals are folded)."""
    have = set(_tokens(resume))
    out, seen = [], set()
    for k in keywords:
        words = [w for w in _tokens(k) if w not in STOPWORDS]
        key = " ".join(words)
        if not words or key in seen:
            continue
        seen.add(key)
        if not all(w in have for w in words):
            out.append(k.strip())
    return out


def summarize(r: ResumeMatchResult) -> str:
    if not r.ranked:
        return "I could not rank any resumes. " + " ".join(r.notes)
    lines = [
        f"**Best match: {r.top_variant}**  (`{r.top_file}`)",
        "",
        "| # | Variant | Score | Why |",
        "|---|---|---|---|",
    ]
    for i, v in enumerate(r.ranked[:5], 1):
        lines.append(f"| {i} | {v.variant} | {v.score:.2f} | {v.reason} |")
    if r.missing_keywords:
        lines += ["", "**JD keywords missing from the top pick:** " + ", ".join(r.missing_keywords)]
    idx = r.index
    if idx:
        changed = len(idx.get("added", [])) + len(idx.get("updated", []))
        lines += [
            "",
            f"_Index: {idx.get('chunks', 0)} chunks, {changed} re-indexed, "
            f"IVF lists={idx.get('ivf_lists')}._",
        ]
    if r.notes:
        lines += ["", "_" + " ".join(r.notes) + "_"]
    return "\n".join(lines)
