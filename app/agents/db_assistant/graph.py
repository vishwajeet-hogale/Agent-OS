"""DB assistant: my request -> one SQL statement -> read it, or preview + approve + run a write.

The model only proposes SQL. Code validates it, Postgres enforces it (restricted roles,
read-only transactions), and a write runs only with my approval token for that exact SQL.
If I edit the SQL in the approval card, the edited statement is previewed and shown again.
"""

from __future__ import annotations

from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.context import AgentContext
from app.agents.db_assistant.schemas import DbAssistantInput, DbAssistantResult, SqlPlan
from app.llm.structured import StructuredOutputError, structured
from app.observability.redact import Sealed
from app.prompts import load_prompt
from app.registry.tools import ToolError

NAME = "db_assistant"
NODE = "db_sql"
MAX_SQL_TRIES = 2
MAX_EDIT_ROUNDS = 3


class State(TypedDict, total=False):
    input: dict
    plan: dict
    preview: dict
    decision: dict
    rounds: int
    result: dict


def schema_text(tables: list[dict]) -> str:
    return "\n".join(
        f"- {t['table']} ({t['rows']} rows{', writable' if t['writable'] else ''}): "
        + ", ".join(t["columns"])
        for t in tables
    )


def sectors_text(sectors: dict) -> str:
    """Company groups as SQL hints, e.g. AV = autonomous_vehicles = company ILIKE any of ..."""
    lines = []
    for name, sec in sectors.items():
        pats = [f"'{c[1:]}' (exact)" if c.startswith("=") else f"'%{c}%'" for c in sec.companies]
        alias = f" (also called: {', '.join(sec.aliases[:4])})" if sec.aliases else ""
        lines.append(f"- {name}{alias}: contacts.company ILIKE any of {', '.join(pats)}")
    return "\n".join(lines) or "- (none defined)"


def build_graph(ctx: AgentContext, checkpointer=None):
    tools = ctx.tools
    assert tools is not None

    async def plan_and_read(state: State, config: RunnableConfig) -> dict:
        """Ask for SQL; a read runs at once (retrying once with the database's error)."""
        req = DbAssistantInput.model_validate(state["input"]).request
        tables = await tools.call("db.schema", {}, config=config)
        system = load_prompt(__file__, "sql.md").format(
            schema=schema_text(tables), sectors=sectors_text(ctx.settings.sectors)
        )
        msgs = [SystemMessage(content=system), HumanMessage(content=req)]
        error = None
        for _ in range(MAX_SQL_TRIES):
            if error:
                msgs.append(
                    HumanMessage(content=f"That failed: {error}\nFix it and reply with JSON only.")
                )
            try:
                plan = await structured(
                    ctx.gateway,
                    SqlPlan,
                    msgs,
                    node=NODE,
                    config=config,
                    thinking=ctx.thinking(NODE),
                )
            except StructuredOutputError as e:
                return _fail(f"could not turn that into SQL ({e.last_error})")
            if plan.kind == "write":
                try:
                    pv = await tools.call("db.preview", {"sql": plan.sql}, config=config)
                except ToolError as e:
                    error = str(e)
                    continue
                return {"plan": plan.model_dump(), "preview": pv, "rounds": 0}
            try:
                out = await tools.call("db.query", {"sql": plan.sql}, config=config)
            except ToolError as e:
                error = str(e)
                continue
            res = DbAssistantResult(
                action="answered",
                kind="read",
                sql=out["sql"],
                explanation=plan.explanation,
                columns=out["columns"],
                rows=out["rows"],
                truncated=out["truncated"],
            )
            return {"result": res.model_dump()}
        return _fail(error or "no valid SQL")

    async def approve(state: State) -> dict:
        plan, pv = state["plan"], state["preview"]
        decision = interrupt(
            Sealed(
                kind="db_write",
                tool="db.execute",
                tool_args={"sql": pv["sql"]},
                edit_field="sql",
                display={
                    "explanation": plan.get("explanation"),
                    "affected": pv["affected"],
                    "all_rows": pv["all_rows"],
                    "sample": pv["sample"],
                },
            )
        )
        return {"decision": decision if isinstance(decision, dict) else {"decision": "rejected"}}

    async def apply(state: State, config: RunnableConfig) -> dict:
        d, plan, pv = state["decision"], state["plan"], state["preview"]
        sql = (d.get("tool_args") or {}).get("sql") or pv["sql"]
        base = {"kind": "write", "sql": sql, "explanation": plan.get("explanation")}
        if d.get("decision") == "rejected":
            return {"result": DbAssistantResult(action="rejected", **base).model_dump()}
        if d.get("decision") == "edited" and sql.strip() != pv["sql"].strip():
            # never run an edited statement unseen: preview it and ask again
            if state.get("rounds", 0) + 1 >= MAX_EDIT_ROUNDS:
                return _fail("too many edits; ask again with the change you want")
            try:
                new_pv = await tools.call("db.preview", {"sql": sql}, config=config)
            except ToolError as e:
                return _fail(f"the edited SQL failed: {e}", sql=sql)
            return {"preview": new_pv, "rounds": state.get("rounds", 0) + 1, "decision": {}}
        try:
            out = await tools.call(
                "db.execute", {"sql": sql}, approval_token=d.get("token"), config=config
            )
        except ToolError as e:
            return _fail(str(e), sql=sql)
        res = DbAssistantResult(action="changed", affected=out["affected"], **base)
        return {"result": res.model_dump()}

    def after_plan(state: State) -> str:
        return END if state.get("result") else "approve"

    def after_apply(state: State) -> str:
        return END if state.get("result") else "approve"

    g = StateGraph(State)
    g.add_node("plan_and_read", plan_and_read)
    g.add_node("approve", approve)
    g.add_node("apply", apply)
    g.add_edge(START, "plan_and_read")
    g.add_conditional_edges("plan_and_read", after_plan, ["approve", END])
    g.add_edge("approve", "apply")
    g.add_conditional_edges("apply", after_apply, ["approve", END])
    return g.compile(checkpointer=checkpointer, name=NAME)


def _fail(reason: str, sql: str | None = None) -> dict:
    return {"result": DbAssistantResult(action="failed", reason=reason, sql=sql).model_dump()}


def _cell(v: object) -> str:
    return "" if v is None else str(v).replace("|", "/").replace("\n", " ")[:80]


def summarize(result: dict) -> str:
    r = DbAssistantResult.model_validate(result)
    sql = f"\n\n```sql\n{r.sql}\n```" if r.sql else ""
    if r.action == "failed":
        return f"Could not do that: {r.reason}{sql}"
    if r.action == "rejected":
        return f"Not changed: you rejected it.{sql}"
    if r.action == "changed":
        return f"Done: {r.explanation or 'changed'} ({r.affected} row(s)).{sql}"
    if not r.rows:
        return f"No rows. {r.explanation or ''}{sql}".strip()
    if len(r.rows) == 1 and len(r.columns) == 1:
        return f"**{r.columns[0]}:** {_cell(r.rows[0][r.columns[0]])}{sql}"
    cols = r.columns[:8]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(_cell(row.get(c)) for c in cols) + " |" for row in r.rows[:50]]
    more = "\n\n(more rows not shown)" if r.truncated or len(r.rows) > 50 else ""
    head = f"{r.explanation}\n\n" if r.explanation else ""
    return head + "\n".join(lines) + more + sql
