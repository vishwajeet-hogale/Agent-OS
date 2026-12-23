"""agent-os command line. Phase 1: chat, health, llm probe, db init/backup."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path

import typer
from langchain_core.messages import HumanMessage
from rich.console import Console

from app.config import ROOT, Secrets, Settings, get_secrets, get_settings

app = typer.Typer(help="Personal multi-agent system", no_args_is_help=True)
llm_app = typer.Typer(help="Model runtime commands")
db_app = typer.Typer(help="Database commands")
app.add_typer(llm_app, name="llm")
app.add_typer(db_app, name="db")
import_app = typer.Typer(help="One-time imports (sources are opened read-only)")
app.add_typer(import_app, name="import")
gmail_app = typer.Typer(help="Gmail (read-only) for the inbox watcher")
app.add_typer(gmail_app, name="gmail")
memory_app = typer.Typer(help="Long-term chat memory (past sessions, searchable by agents)")
app.add_typer(memory_app, name="memory")
resumes_app = typer.Typer(help="Resume index (keyword + semantic) over my resume folders")
app.add_typer(resumes_app, name="resumes")
console = Console()


def _setup_logging(settings: Settings) -> None:
    """Log to a file only: console output belongs to the TUI."""
    settings.logging.dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=settings.logging.dir / "agent-os.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _settings(no_thinking: bool = False) -> Settings:
    s = get_settings()
    if no_thinking:
        s = s.model_copy(update={"thinking": s.thinking.model_copy(update={"enabled": False})})
    _setup_logging(s)
    return s


# ----- chat ------------------------------------------------------------------------------------


@app.command()
def chat(
    thread: str = typer.Option(None, help="Resume a conversation thread id"),
    no_thinking: bool = typer.Option(False, "--no-thinking", help="Disable model thinking"),
    hide_thinking: bool = typer.Option(False, "--hide-thinking", help="Think, but do not show it"),
) -> None:
    """Chat with agent-os (Phase 1: the echo agent)."""
    settings = _settings(no_thinking)
    asyncio.run(_chat(settings, get_secrets(), thread, hide_thinking))


async def _chat(settings: Settings, secrets: Secrets, thread: str | None, hide: bool) -> None:
    from app.bootstrap import open_app
    from app.graphs import CHAT_GRAPH, build_named_graph
    from app.runtime import new_id
    from app.ui.tui import TuiSink, read_input

    async with open_app(settings, secrets) as app:
        health = await app.gateway.healthy()
        if not health.ok:
            console.print(f"[red]Model runtime not ready:[/] {health.detail}")
            console.print(f"[dim]active profile: {settings.llm.active} (config.yaml llm.active)[/]")
            raise typer.Exit(1)
        caps = await app.gateway.capabilities()
        approvals = _approvals(app)
        graph = build_named_graph(CHAT_GRAPH, app)
        thread_id = thread or new_id()
        _banner(settings, caps, app.persistence, app.traced, thread_id)
        await _startup_notices(app, approvals)
        sink = TuiSink(console, show_thinking=settings.thinking.show_in_ui and not hide)
        store = _chat_store(app)
        private = False
        while True:
            try:
                text = (await asyncio.to_thread(read_input, console, "[bold]› [/]")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                continue
            if text in ("/exit", "/quit"):
                break
            if text == "/think":
                sink.print_last_thinking()
                continue
            if text == "/tools":
                sink.print_tools()
                continue
            if text == "/new":
                thread_id = new_id()
                console.print(f"[dim]new thread {thread_id}[/]")
                continue
            if text == "/private":
                private = not private
                state = "paused: this chat is not remembered" if private else "on"
                console.print(f"[dim]chat memory {state}[/]")
                continue
            if text.startswith("/recall"):
                await _print_recall(store, text.removeprefix("/recall").strip())
                continue
            await _drive(
                app,
                graph,
                CHAT_GRAPH,
                sink,
                thread_id,
                approvals,
                {"messages": [HumanMessage(content=text)]},
                chat_store=None if private else store,
            )


async def _drive(
    app, graph, graph_name, sink, thread_id, approvals, graph_input, resume=None, chat_store=None
):
    """Run a graph turn and keep resolving interrupts with me until it finishes or I defer."""
    from app.runtime import run_graph

    while True:
        sink.start()
        try:
            outcome = await run_graph(
                graph,
                graph_input,
                settings=app.settings,
                sink=sink,
                thread_id=thread_id,
                root_agent=graph_name,
                intent="chat" if graph_name == "orchestrator" else graph_name,
                runs=app.persistence.runs,
                resume=resume,
                approvals=approvals,
                graph_name=graph_name,
                chat_store=chat_store,
            )
        finally:
            await sink.close()
            console.print()
        if outcome.status != "interrupted" or not outcome.interrupts:
            return outcome
        resume = await _resolve_interrupts(sink, approvals, outcome.interrupts)
        if resume is None:
            console.print("[yellow]Saved for later: run `agent-os approvals` to decide.[/]")
            return outcome


async def _resolve_interrupts(sink, approvals, interrupts):
    """Ask me about each interrupt. Returns the resume value, an id->value map, or None (later)."""
    from app.registry.approvals import APPROVAL_KINDS
    from app.ui.tui import ask_approval, ask_instruction, edit_in_editor, render_approval

    values: dict = {}
    for ev in interrupts:
        if ev.kind in APPROVAL_KINDS:
            if approvals is None or "approval_id" not in ev.payload:
                console.print("[red]Approvals need Postgres; rejecting this action.[/]")
                values[ev.interrupt_id] = {"decision": "rejected", "token": None}
                continue
            render_approval(console, ev.payload, ev.agent)
            revisable = bool(ev.payload.get("revisable"))
            instruction = ""
            while True:
                choice = await asyncio.to_thread(ask_approval, console, revisable)
                if choice != "change":
                    break
                instruction = await asyncio.to_thread(ask_instruction, console)
                if instruction:
                    break
            if choice == "later":
                return None
            if choice == "change":
                values[ev.interrupt_id] = await approvals.decide(
                    ev.payload["approval_id"], "revised", None, instruction=instruction
                )
                continue
            tool_args = dict(ev.payload.get("tool_args") or {})
            decision = {"approve": "approved", "reject": "rejected", "edit": "edited"}[choice]
            if choice == "edit":
                field = ev.payload.get("edit_field", "body")
                tool_args[field] = await asyncio.to_thread(
                    edit_in_editor, str(tool_args.get(field, ""))
                )
            values[ev.interrupt_id] = await approvals.decide(
                ev.payload["approval_id"], decision, tool_args
            )
        else:
            values[ev.interrupt_id] = await asyncio.to_thread(sink.ask_interrupt, ev)
    return next(iter(values.values())) if len(values) == 1 else values


def _approvals(app):
    if app.persistence.engine is None:
        return None
    from app.registry.approvals import Approvals

    return Approvals(app.persistence.engine)


async def _startup_notices(app, approvals) -> None:
    """Pending approvals and scheduled-run summaries since I last opened chat."""
    if approvals is None:
        return
    from sqlalchemy import text

    seen_file = ROOT / "data" / "cache" / "tui_last_seen"
    last_seen = seen_file.read_text().strip() if seen_file.exists() else "1970-01-01T00:00:00+00:00"
    async with app.persistence.engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT intent, status, summary, ended_at FROM runs WHERE trigger = 'schedule' "
                    "AND ended_at > CAST(:t AS timestamptz) ORDER BY ended_at"
                ),
                {"t": last_seen},
            )
        ).all()
    for intent, status, summary, ended in rows:
        console.print(f"[cyan]⏰ {intent}[/] [dim]{ended:%a %H:%M} · {status}[/] {summary or ''}")
    n = await approvals.count_pending()
    if n:
        console.print(f"[bold yellow]{n} pending approval(s)[/] · run `agent-os approvals`")
    seen_file.parent.mkdir(parents=True, exist_ok=True)
    seen_file.write_text(datetime.now().astimezone().isoformat())


def _banner(settings: Settings, caps, persist, traced: bool, thread_id: str) -> None:
    p = settings.llm.profile
    think = "on" if settings.thinking.enabled else "off"
    console.print(
        f"[bold]agent-os[/] · {settings.llm.active}: {p.model} · thinking {think}"
        f" ({caps.thinking_control}) · structured: {caps.structured_output}"
    )
    if persist.durable:
        console.print("[dim]history: Postgres (durable)[/]", end="  ")
    else:
        console.print(f"[yellow]history: memory only, Postgres unreachable ({persist.reason})[/]")
    console.print("[dim]tracing: Langfuse[/]" if traced else "[dim]tracing: off[/]")
    console.print(f"[dim]thread {thread_id} · /think /tools /recall /private /new /exit[/]")


# ----- approvals -------------------------------------------------------------------------------


@app.command()
def approvals() -> None:
    """Review pending approvals (from chat or scheduled runs) and resume their threads."""
    settings, secrets = _settings(), get_secrets()
    asyncio.run(_approvals_cmd(settings, secrets))


async def _approvals_cmd(settings: Settings, secrets: Secrets) -> None:
    from langgraph.types import Command  # noqa: F401  (resume happens in run_graph)

    from app.bootstrap import open_app
    from app.graphs import build_named_graph
    from app.streaming.events import ApprovalNeeded
    from app.ui.tui import TuiSink

    async with open_app(settings, secrets, require_db=True) as app:
        svc = _approvals(app)
        pending = await svc.pending()
        if not pending:
            console.print("[green]No pending approvals.[/]")
            return
        console.print(f"[bold]{len(pending)} pending approval(s)[/]")
        sink = TuiSink(console, show_thinking=False)
        graphs: dict[str, object] = {}
        for row in pending:
            console.print(
                f"[dim]{row.created_at:%Y-%m-%d %H:%M} · {row.graph} · thread {row.thread_id}[/]"
            )
            event = ApprovalNeeded(
                run_id=row.run_id,
                agent=row.agent,
                kind=row.kind,
                interrupt_id=row.interrupt_id,
                payload={**row.payload, "approval_id": row.id},
            )
            resume = await _resolve_interrupts(sink, svc, [event])
            if resume is None:
                continue
            graph = graphs.setdefault(row.graph, build_named_graph(row.graph, app))
            await _drive(
                app,
                graph,
                row.graph,
                sink,
                row.thread_id,
                svc,
                None,
                resume=resume,
                chat_store=_chat_store(app) if row.graph == "orchestrator" else None,
            )


# ----- chat memory -----------------------------------------------------------------------------


def _chat_store(app):
    """The long-term chat memory store, or None without Postgres or when disabled."""
    if app.persistence.engine is None or not app.settings.chat_memory.enabled:
        return None
    from app.memory.chat_store import ChatStore

    return ChatStore(app.persistence.engine, app.embedder, app.settings)


async def _print_recall(store, query: str, k: int = 5) -> None:
    from rich.markup import escape

    from app.memory.chat_store import time_window

    if store is None:
        console.print("[yellow]chat memory is unavailable (Postgres down or disabled)[/]")
        return
    if not query:
        console.print("[dim]usage: /recall <what to look for>[/]")
        return
    since, until = time_window(query)
    hits = await store.search(query, k=k, since=since, until=until)
    if not hits:
        console.print("[dim]nothing relevant in past chats[/]")
        return
    for h in hits:
        sim = f" · sim {h.similarity:.2f}" if h.similarity is not None else ""
        kw = " · keywords" if h.keyword else ""
        console.print(
            f"[bold]#{h.id}[/] [dim]{h.at:%Y-%m-%d %H:%M} · {h.kind} · thread {h.thread_id}"
            f"{sim}{kw}[/]"
        )
        console.print(escape(h.content[:600]) + ("…" if len(h.content) > 600 else ""))
        console.print()


@resumes_app.command("index")
def resumes_index(
    folder: str = typer.Option(None, help="Index only this folder (default: all resume folders)"),
    rebuild: bool = typer.Option(
        False, "--rebuild", help="Forget the current index for these folders and embed every PDF"
    ),
) -> None:
    """Build or refresh the resume index; only new or changed PDFs are read and embedded."""
    settings, secrets = _settings(), get_secrets()

    async def go() -> None:
        from app.bootstrap import open_app
        from app.tools.vectors import index_resumes

        async with open_app(settings, secrets, require_db=True, with_mcp=False):
            note = "rebuilding: embedding every PDF" if rebuild else "first run embeds every PDF"
            with console.status(f"indexing resumes ({note})…"):
                out = await index_resumes(folder, rebuild=rebuild)
        if rebuild:
            console.print(f"Cleared {out['cleared']} old entries")
        console.print(
            f"[green]Indexed[/] {len(out['added'])} new, {len(out['updated'])} changed, "
            f"{len(out['removed'])} removed, {out['unchanged']} unchanged · {out['chunks']} chunks"
            f" · folders: {', '.join(out['folders'])}"
        )
        if out["failed"]:
            console.print(f"[yellow]Could not read:[/] {', '.join(out['failed'][:20])}")

    asyncio.run(go())


@resumes_app.command("search")
def resumes_search(
    query: str = typer.Argument(..., help="e.g. 'perception lidar tracking' or a pasted JD"),
    k: int = typer.Option(8, help="How many resumes"),
    mode: str = typer.Option("hybrid", help="hybrid | keyword | semantic"),
) -> None:
    """Which resumes match a text (keywords + meaning)."""
    settings, secrets = _settings(), get_secrets()

    async def go() -> None:
        from rich.table import Table

        from app.bootstrap import open_app
        from app.tools.vectors import search_resumes

        async with open_app(settings, secrets, require_db=True, with_mcp=False):
            hits = await search_resumes(query, mode=mode)
        table = Table("resume", "meaning", "keywords", "fused")
        for h in hits[:k]:
            table.add_row(
                h["variant"], f"{h['score']:.3f}", f"{h['keyword']:.3f}", f"{h['fused']:.4f}"
            )
        console.print(table)

    asyncio.run(go())


@memory_app.command("search")
def memory_search(
    query: str = typer.Argument(..., help="What to look for, e.g. 'stripe interview last week'"),
    k: int = typer.Option(5, help="How many results"),
) -> None:
    """Search past chat sessions (meaning + keywords)."""
    settings, secrets = _settings(), get_secrets()

    async def go() -> None:
        from app.bootstrap import open_app

        async with open_app(settings, secrets, require_db=True, with_mcp=False) as app:
            await _print_recall(_chat_store(app), query, k)

    asyncio.run(go())


@memory_app.command("stats")
def memory_stats() -> None:
    """How much is remembered, and the IVF index size."""
    settings, secrets = _settings(), get_secrets()

    async def go() -> None:
        from app.bootstrap import open_app
        from app.memory.chat_store import ChatStore

        async with open_app(settings, secrets, require_db=True, with_mcp=False) as app:
            st = await ChatStore(app.persistence.engine, app.embedder, settings).stats()
            for k_, v in st.items():
                console.print(f"{k_:18} {v}")
            console.print(
                f"{'recording':18} {'on' if settings.chat_memory.enabled else 'off'}"
                f" · auto recall {'on' if settings.chat_memory.auto_recall else 'off'}"
            )

    asyncio.run(go())


@memory_app.command("backfill")
def memory_backfill() -> None:
    """Store past chat runs that predate chat memory, and embed rows that lack an embedding."""
    settings, secrets = _settings(), get_secrets()

    async def go() -> None:
        from app.bootstrap import open_app
        from app.memory.chat_store import ChatStore

        async with open_app(settings, secrets, require_db=True, with_mcp=False) as app:
            store = ChatStore(app.persistence.engine, app.embedder, settings)
            added = await store.backfill_from_runs()
            embedded = await store.embed_missing()
            console.print(f"stored {added} past turn(s); embedded {embedded} row(s)")

    asyncio.run(go())


@memory_app.command("summarize")
def memory_summarize() -> None:
    """Summarize idle chat sessions now (the nightly chat_memory job)."""
    settings, secrets = _settings(), get_secrets()

    async def go() -> None:
        from rich.markup import escape

        from app.bootstrap import open_app
        from app.scheduler.jobs import chat_memory_job

        async with open_app(settings, secrets, require_db=True, with_mcp=False) as app:
            out = await chat_memory_job(app)
            console.print(f"[{out.status}] {escape(out.summary)}")

    asyncio.run(go())


@memory_app.command("forget")
def memory_forget(
    thread: str = typer.Option(None, "--thread", help="Forget a whole session"),
    ids: list[int] = typer.Option(None, "--id", help="Forget specific rows (from search)"),
    yes: bool = typer.Option(False, "--yes", help="Do not ask for confirmation"),
) -> None:
    """Delete remembered chat turns (a session or rows). Asks first."""
    if not thread and not ids:
        console.print("[red]give --thread or --id[/]")
        raise typer.Exit(2)
    what = f"session {thread}" if thread else f"rows {ids}"
    if not yes and not typer.confirm(f"Forget {what} from chat memory?"):
        raise typer.Exit(1)
    settings, secrets = _settings(), get_secrets()

    async def go() -> None:
        from app.bootstrap import open_app
        from app.memory.chat_store import ChatStore

        async with open_app(settings, secrets, require_db=True, with_mcp=False) as app:
            n = await ChatStore(app.persistence.engine, app.embedder, settings).forget(
                thread_id=thread, ids=ids
            )
            console.print(f"forgot {n} row(s)")

    asyncio.run(go())


# ----- health / llm ------------------------------------------------------------------------


@app.command()
def health() -> None:
    """Check the model runtime, embeddings, Postgres and Langfuse."""
    settings = _settings()
    asyncio.run(_health(settings, get_secrets()))


async def _health(settings: Settings, secrets: Secrets) -> None:
    import httpx

    from app.db.session import db_reachable
    from app.llm.gateway import Gateway
    from app.observability import langfuse as lf

    gw = Gateway(settings)
    h = await gw.healthy()
    _line("llm", h.ok, f"[{settings.llm.active}] {h.detail}")
    if h.ok:
        caps = await gw.capabilities()
        _line(
            "llm caps",
            True,
            f"thinking={caps.thinking_control} structured={caps.structured_output}",
        )
    ep = settings.embeddings.profile
    try:
        async with httpx.AsyncClient(timeout=60) as c:  # first call may load the model
            r = await c.post(
                ep.base_url.rstrip("/") + "/embeddings",
                json={"model": ep.model, "input": ["ping"]},
                headers={"Authorization": f"Bearer {ep.api_key}"},
            )
        dim = len(r.json()["data"][0]["embedding"]) if r.status_code == 200 else 0
        ok = dim == ep.dim
        _line(
            "embeddings", ok, f"[{settings.embeddings.active}] {ep.model} dim={dim} (want {ep.dim})"
        )
    except (httpx.HTTPError, KeyError, ValueError) as e:
        _line("embeddings", False, f"{ep.model}: {e.__class__.__name__}")
    reason = await db_reachable(settings, secrets)
    _line("postgres", reason is None, reason or "reachable")
    if lf.init_langfuse(settings, secrets):
        _line("langfuse", lf.auth_check(), secrets.langfuse_base_url or "default host")
    else:
        _line("langfuse", False, "disabled or LANGFUSE_PUBLIC_KEY/SECRET_KEY not set in .env")
    from app.mcp.hub import McpHub

    async with McpHub(settings) as hub:
        for name, st in hub.status.items():
            detail = f"{len(st.tools)} tools" if st.ok else (st.error or "failed")
            _line(f"mcp {name}", st.ok, detail)
    mode = (
        "DRY RUN (nothing is sent)"
        if settings.outreach.dry_run
        else "LIVE: approved emails are sent"
    )
    _line("outreach", True, mode)


def _line(name: str, ok: bool, detail: str) -> None:
    from rich.markup import escape

    mark = "[green]✓[/]" if ok else "[red]✗[/]"
    console.print(f"{mark} {name:<11} {escape(detail)}")


@llm_app.command("probe")
def llm_probe(force: bool = typer.Option(True, help="Ignore the cached result")) -> None:
    """Probe the active runtime's thinking switch and structured-output support."""
    settings = _settings()

    async def run() -> None:
        from app.llm.gateway import Gateway

        caps = await Gateway(settings).capabilities(force=force)
        console.print_json(caps.model_dump_json())

    asyncio.run(run())


# ----- db --------------------------------------------------------------------------------------


@db_app.command("init")
def db_init() -> None:
    """Create the pgvector extension, run migrations, create LangGraph tables."""
    settings, secrets = _settings(), get_secrets()

    async def run() -> None:
        from app.db.session import db_reachable, setup_langgraph_tables

        if reason := await db_reachable(settings, secrets):
            console.print(f"[red]Postgres unreachable:[/] {reason}")
            console.print("[dim]start it with: docker compose up -d db[/]")
            raise typer.Exit(1)
        await asyncio.to_thread(_alembic_upgrade)
        await setup_langgraph_tables(settings, secrets)

    asyncio.run(run())
    console.print("[green]database ready[/]")


def _alembic_upgrade() -> None:
    from alembic import command
    from alembic.config import Config

    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")


@db_app.command("backup")
def db_backup() -> None:
    """pg_dump (custom format) into db.backup_dir, keeping the newest db.backup_keep files."""
    from app.scheduler.jobs import backup_db

    code, msg = backup_db(_settings(), get_secrets())
    console.print(f"[green]{msg}[/]" if code == 0 else f"[red]{msg}[/]")
    if code != 0:
        raise typer.Exit(1)


def _rows_table(columns: list[str], rows: list[dict]):
    from rich.table import Table

    table = Table(show_header=True, header_style="bold")
    for c in columns[:12]:
        table.add_column(c, overflow="fold", max_width=40)
    for r in rows:
        table.add_row(*["" if r.get(c) is None else str(r.get(c)) for c in columns[:12]])
    return table


@db_app.command("query")
def db_query(
    sql: str = typer.Argument(..., help="one SELECT; runs read-only under a restricted role"),
    limit: int = typer.Option(50, help="max rows"),
) -> None:
    """Run a read-only SQL query over my data tables."""
    settings, secrets = _settings(), get_secrets()

    async def go() -> None:
        from app.bootstrap import open_app
        from app.registry.tools import ToolError
        from app.tools.db_admin import query

        async with open_app(settings, secrets, require_db=True, with_mcp=False):
            try:
                out = await query(sql, limit=limit)
            except ToolError as e:
                console.print(f"[red]{e}[/]")
                raise typer.Exit(1) from e
            console.print(_rows_table(out["columns"], out["rows"]))
            if out["truncated"]:
                console.print(f"[dim](first {limit} rows)[/]")

    asyncio.run(go())


@db_app.command("exec")
def db_exec(
    sql: str = typer.Argument(..., help="one INSERT/UPDATE/DELETE on a writable table"),
    yes: bool = typer.Option(False, "--yes", help="skip the confirmation (not recommended)"),
) -> None:
    """Change my data: previews the statement (rolled back), then asks before running it."""
    settings, secrets = _settings(), get_secrets()

    async def go() -> None:
        from app.bootstrap import open_app
        from app.registry.tools import ToolError
        from app.tools.db_admin import execute, preview

        async with open_app(settings, secrets, require_db=True, with_mcp=False):
            try:
                pv = await preview(sql)
            except ToolError as e:
                console.print(f"[red]{e}[/]")
                raise typer.Exit(1) from e
            warn = " [bold red](no WHERE: every row)[/]" if pv["all_rows"] else ""
            console.print(f"[bold]Would change {pv['affected']} row(s)[/]{warn}")
            if pv["sample"]:
                console.print(_rows_table(pv["columns"], pv["sample"]))
            if not yes and not typer.confirm("Run it?"):
                console.print("not changed")
                return
            out = await execute(pv["sql"])
            console.print(f"changed {out['affected']} row(s)")

    asyncio.run(go())


@app.command()
def worker() -> None:
    """Run scheduled jobs (inbox watcher, memory curator, backups); catches up missed runs."""
    from app.bootstrap import open_app
    from app.scheduler.worker import Worker

    settings, secrets = _settings(), get_secrets()

    async def go():
        async with open_app(settings, secrets, require_db=True) as svc:
            await Worker(svc, echo=console.print).serve()

    asyncio.run(go())


@app.command("run-job")
def run_job_cmd(name: str) -> None:
    """Run one scheduled job now (same checks and logging as the worker)."""
    from rich.markup import escape

    from app.bootstrap import open_app
    from app.scheduler.jobs import job_names, run_job

    settings, secrets = _settings(), get_secrets()

    async def go():
        async with open_app(settings, secrets, require_db=True) as svc:
            if name not in job_names(svc):
                console.print(f"[red]unknown job {name!r}[/]; have: {', '.join(job_names(svc))}")
                raise typer.Exit(1)
            out = await run_job(svc, name)
            colour = "green" if out.status in ("ok", "interrupted") else "red"
            console.print(f"[{colour}]{name} \\[{out.status}][/] {escape(out.summary)}")
            if out.queued:
                console.print("Review them with `agent-os approvals`.")

    asyncio.run(go())


@import_app.command("coldmail-contacts")
def import_coldmail_contacts(
    db: Path | None = typer.Option(None, help="cold mail SQLite file (default: data/app.db)"),
    csv_files: list[Path] = typer.Option(
        None, "--csv", help="CSV lead list(s) (default: contacts*.csv in the cold mail repo)"
    ),
    no_csv: bool = typer.Option(False, "--no-csv", help="Only import the SQLite database"),
    schedule_follow_ups: bool = typer.Option(
        False, help="set follow-up dates from the old send dates (they then show up as due)"
    ),
) -> None:
    """Copy contacts and their reached-out/followed-up/replied state from the cold mail app
    (its database and CSV lead lists, all opened read-only)."""
    from app.db.session import make_engine
    from app.importers.coldmail import import_contacts, import_csv

    settings, secrets = _settings(), get_secrets()
    repo = (
        Path(secrets.coldmail_app_path).expanduser().parent if secrets.coldmail_app_path else None
    )
    if db is None:
        if repo is None:
            console.print("[red]Set COLDMAIL_APP_PATH in .env or pass --db[/]")
            raise typer.Exit(1)
        db = repo / "data" / "app.db"
    if not csv_files and not no_csv and repo is not None:
        csv_files = sorted(repo.glob("contacts*.csv"))
    sources: list[tuple[str, Path]] = []
    if db.is_file():
        sources.append(("db", db))
    else:
        console.print(f"[yellow]not found, skipped:[/] {db}")
    for f in [] if no_csv else csv_files or []:
        if f.is_file():
            sources.append(("csv", f))
        else:
            console.print(f"[yellow]not found, skipped:[/] {f}")
    if not sources:
        raise typer.Exit(1)

    async def go():
        engine = make_engine(settings, secrets)
        days = settings.outreach.follow_up_days
        try:
            for kind, path in sources:
                fn = import_contacts if kind == "db" else import_csv
                rep = await fn(
                    engine, path, follow_up_days=days, schedule_follow_ups=schedule_follow_ups
                )
                console.print(
                    f"[bold]{path.name}[/]: read {rep.read}, created {rep.created}, "
                    f"updated {rep.updated}, skipped {rep.skipped}"
                )
            async with engine.connect() as conn:
                from sqlalchemy import text as sql

                rows = await conn.execute(
                    sql("SELECT status, count(*) FROM outreach GROUP BY status ORDER BY status")
                )
                console.print("outreach statuses now: " + ", ".join(f"{k} {v}" for k, v in rows))
        finally:
            await engine.dispose()

    asyncio.run(go())


@import_app.command("interviews")
def import_interviews(
    folder: Path | None = typer.Argument(None, help="folder of notes (default: paths.interviews)"),
) -> None:
    """Add interview notes from a folder (.md/.txt/.pdf) to Postgres; files are only read."""
    from app.db.session import make_engine
    from app.importers.interviews import import_folder
    from app.tools.deps import ToolDeps, set_tool_deps

    settings, secrets = _settings(), get_secrets()
    folder = folder or settings.paths.interviews
    if folder is None or not Path(folder).is_dir():
        console.print("[red]Give a folder, or set paths.interviews in config.yaml[/]")
        raise typer.Exit(1)

    async def go():
        engine = make_engine(settings, secrets)
        set_tool_deps(ToolDeps(settings, engine, None))
        try:
            return await import_folder(Path(folder))
        finally:
            await engine.dispose()

    rep = asyncio.run(go())
    console.print(
        f"added {len(rep.added)}, already there {len(rep.existing)}, skipped {len(rep.skipped)}"
    )
    if rep.added:
        console.print("Scores are computed in your next interview report (ask in `agent-os chat`).")


@app.command("eval")
def eval_cmd(
    name: str = typer.Argument(..., help="intent | inbox_classify | resume_matcher"),
    limit: int | None = typer.Option(None, help="only the first N items"),
    show: bool = typer.Option(False, help="print every item, not just the misses"),
) -> None:
    """Run an eval dataset through the real code path; prints accuracy, scores in Langfuse."""
    from rich.markup import escape
    from rich.table import Table

    from app.bootstrap import open_app
    from app.evals import NAMES, run_eval

    if name not in NAMES:
        console.print(f"[red]unknown eval {name!r}[/]; have: {', '.join(NAMES)}")
        raise typer.Exit(1)
    settings, secrets = _settings(), get_secrets()

    async def go():
        async with open_app(settings, secrets, with_mcp=False) as svc:
            return await run_eval(svc, name, limit=limit)

    rep = asyncio.run(go())
    table = Table(title=f"eval {name}: {rep.accuracy:.0%} of {len(rep.items)}")
    for col in ("ok", "input", "expected", "got", "s"):
        table.add_column(col)
    for i in rep.items:
        if show or not i.correct:
            table.add_row(
                "✓" if i.correct else "✗",
                escape(i.input[:60]),
                escape(str(i.expected)[:40]),
                escape(str(i.got)[:40]),
                f"{i.seconds}",
            )
    console.print(table)
    if name == "intent":
        console.print(
            f"primary intent right: {rep.extra_rate('primary_correct'):.0%} · "
            f"asked to confirm: {rep.extra_rate('asked_to_confirm'):.0%}"
        )
    if name == "resume_matcher":
        console.print(f"acceptable variant in top 3: {rep.extra_rate('top3'):.0%}")
    console.print(f"[dim]model {settings.llm.profile.model} · Langfuse session {rep.session}[/]")


@app.command()
def golive() -> None:
    """Check everything that must be true before setting outreach.dry_run to false."""
    from rich.markup import escape

    from app.bootstrap import open_app
    from app.golive import run_checks

    settings, secrets = _settings(), get_secrets()

    async def go():
        async with open_app(settings, secrets) as svc:
            return await run_checks(svc)

    checks = asyncio.run(go())
    for c in checks:
        mark = "[green]✓[/]" if c.ok else ("[red]✗[/]" if c.required else "[yellow]![/]")
        console.print(f"{mark} {c.name:<26} {escape(c.detail)}")
    failed = [c.name for c in checks if c.required and not c.ok]
    if failed:
        console.print(f"[red]Not ready to go live:[/] fix {', '.join(failed)}. See GO_LIVE.md.")
        raise typer.Exit(1)
    console.print("[green]Required checks pass.[/] Finish the manual steps in GO_LIVE.md.")


@gmail_app.command("auth")
def gmail_auth(
    send: bool = typer.Option(
        False,
        "--send",
        help="Renew the gmail.send token used by the coldmail server (COLDMAIL_GMAIL_TOKEN_PATH)",
    ),
) -> None:
    """Sign in once in the browser; stores a refresh token with exactly one Gmail scope.

    Default: gmail.readonly at GMAIL_TOKEN_PATH. --send: gmail.send at COLDMAIL_GMAIL_TOKEN_PATH,
    reusing the OAuth client of the existing send token (the cold mail app's) if there is one.
    """
    import os

    from app.gmail_auth import READONLY, SEND, AuthError, authorize, client_from_token

    secrets = get_secrets()
    if send:
        from dotenv import dotenv_values  # same lookup the coldmail server's env uses

        env = {**dotenv_values(ROOT / ".env"), **os.environ}
        raw = env.get("COLDMAIL_GMAIL_TOKEN_PATH") or "./secrets/coldmail_gmail_token.json"
    else:
        raw = secrets.gmail_token_path or "./secrets/gmail_token.json"
    path = Path(raw).expanduser()
    path = path if path.is_absolute() else ROOT / path
    client = client_from_token(path) if send else None
    if client is None:
        if not (secrets.google_oauth_client_id and secrets.google_oauth_client_secret):
            console.print(
                "[red]Set GOOGLE_OAUTH_CLIENT_ID and GOOGLE_OAUTH_CLIENT_SECRET in .env[/]"
            )
            raise typer.Exit(1)
        client = (
            secrets.google_oauth_client_id,
            secrets.google_oauth_client_secret.get_secret_value(),
        )
    if send:
        console.print(
            "[bold]Signing in for gmail.send[/] (send only; no read access). Use the Gmail "
            "account your cold emails come from."
        )
    try:
        out = authorize(*client, path, scope=SEND if send else READONLY)
    except AuthError as e:
        console.print(f"[red]Gmail sign-in failed:[/] {e}")
        raise typer.Exit(1) from e
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    kind = "send-only" if send else "read-only"
    console.print(f"[green]Gmail {kind} token saved:[/] {shown}")


def _size(p: Path) -> str:
    n = p.stat().st_size
    return f"{n / 1024:.0f} KB" if n < 1024**2 else f"{n / 1024**2:.1f} MB"


def main() -> None:
    app()


if __name__ == "__main__":
    main()
