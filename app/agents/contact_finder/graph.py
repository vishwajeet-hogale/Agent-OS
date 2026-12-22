"""Contact finder: filters from my message -> contacts.search (or contacts.companies) -> table.

No model call here: the orchestrator already extracted the filters into the input fields.
"""

from __future__ import annotations

from typing import TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.agents.contact_finder.schemas import ContactFinderInput, ContactFinderResult
from app.agents.context import AgentContext

NAME = "contact_finder"
SHOW = 25
FILTERS = ("company", "title", "name", "location", "industry", "status")
STATUS_LABEL = {
    "new": "not contacted",
    "sent": "emailed",
    "follow_up_1": "followed up",
    "follow_up_2": "followed up twice",
    "replied": "replied",
    "closed": "closed",
    "skipped": "skipped",
}


class State(TypedDict, total=False):
    input: dict
    result: dict


def build_graph(ctx: AgentContext, checkpointer=None):
    tools = ctx.tools
    assert tools is not None

    async def find(state: State, config: RunnableConfig) -> dict:
        inp = ContactFinderInput.model_validate(state.get("input") or {})
        filters = {f: getattr(inp, f) for f in FILTERS if getattr(inp, f)}
        if inp.list_companies or not filters:
            companies = await tools.call(
                "contacts.companies", {"query": inp.company, "limit": 30}, config=config
            )
            res = ContactFinderResult(filters=filters, companies=companies)
            return {"result": res.model_dump()}
        found = await tools.call("contacts.search", {**filters, "limit": SHOW}, config=config)
        res = ContactFinderResult(filters=filters, total=found["total"], contacts=found["contacts"])
        return {"result": res.model_dump()}

    g = StateGraph(State)
    g.add_node("find", find)
    g.add_edge(START, "find")
    g.add_edge("find", END)
    return g.compile(checkpointer=checkpointer, name=NAME)


def _cell(v: object) -> str:
    return str(v or "").replace("|", "/").replace("\n", " ")


def summarize(result: dict) -> str:
    r = ContactFinderResult.model_validate(result)
    if r.companies or (not r.filters and not r.contacts):
        if not r.companies:
            return (
                "No contacts with a company yet. Import them: `agent-os import coldmail-contacts`."
            )
        lines = ["| company | contacts | statuses |", "|---|---|---|"]
        for c in r.companies:
            st = ", ".join(
                f"{STATUS_LABEL.get(k, k)} {v}"
                for k, v in sorted((c.get("statuses") or {}).items())
            )
            lines.append(f"| {_cell(c['company'])} | {c['contacts']} | {st} |")
        return f"Companies you have contacts at (top {len(r.companies)}):\n\n" + "\n".join(lines)
    what = ", ".join(f"{k}: {v}" for k, v in r.filters.items())
    if not r.total:
        return f"No contacts match ({what})."
    lines = ["| # | name | title | company | email | status |", "|---|---|---|---|---|---|"]
    for c in r.contacts:
        status = STATUS_LABEL.get(c.status, c.status)
        if c.last_sent_at:
            status += f" ({c.last_sent_at[:10]})"
        lines.append(
            f"| {c.id} | {_cell(c.name)} | {_cell(c.title)} | {_cell(c.company)} | "
            f"{_cell(c.email)} | {status} |"
        )
    more = f"\n\nShowing {len(r.contacts)} of {r.total}." if r.total > len(r.contacts) else ""
    head = f"{r.total} contact(s) match ({what}):\n\n"
    tail = "\n\nTo email one, say `reach out to <name>` (every send waits for your approval)."
    return head + "\n".join(lines) + more + tail
