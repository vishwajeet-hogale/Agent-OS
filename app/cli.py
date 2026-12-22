"""agent-os command line. Phase 1: chat, health, llm probe, db init/backup."""

from __future__ import annotations

import asyncio
import logging
import subprocess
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
    from app.agents.context import AgentContext
    from app.agents.echo.graph import NAME, build_graph
    from app.db.session import open_persistence
    from app.llm.gateway import Gateway
    from app.observability import langfuse as lf
    from app.runtime import new_id, run_graph
    from app.ui.tui import TuiSink

    gateway = Gateway(settings)
    health = await gateway.healthy()
    if not health.ok:
        console.print(f"[red]Model runtime not ready:[/] {health.detail}")
        console.print(f"[dim]active profile: {settings.llm.active} (config.yaml llm.active)[/]")
        raise typer.Exit(1)
    caps = await gateway.capabilities()
    traced = lf.init_langfuse(settings, secrets)
    show = settings.thinking.show_in_ui and not hide

    async with open_persistence(settings, secrets) as persist:
        graph = build_graph(AgentContext(settings, gateway), checkpointer=persist.checkpointer)
        thread_id = thread or new_id()
        _banner(settings, caps, persist, traced, thread_id)
        sink = TuiSink(console, show_thinking=show)
        while True:
            try:
                text = (await asyncio.to_thread(console.input, "[bold]› [/]")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                continue
            if text in ("/exit", "/quit"):
                break
            if text == "/think":
                sink.print_last_thinking()
                continue
            if text == "/new":
                thread_id = new_id()
                console.print(f"[dim]new thread {thread_id}[/]")
                continue
            graph_input: object = {"messages": [HumanMessage(content=text)]}
            resume = None
            while True:
                sink.start()
                try:
                    outcome = await run_graph(
                        graph,
                        graph_input,
                        settings=settings,
                        sink=sink,
                        thread_id=thread_id,
                        root_agent=NAME,
                        intent="chat",
                        runs=persist.runs,
                        resume=resume,
                    )
                finally:
                    await sink.close()
                    console.print()
                if outcome.status != "interrupted" or not outcome.interrupts:
                    break
                resume = sink.ask_interrupt(outcome.interrupts[0])
    lf.flush()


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
    console.print(f"[dim]thread {thread_id} · /think /new /exit[/]")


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
    settings, secrets = _settings(), get_secrets()
    out_dir = (
        settings.db.backup_dir
        if settings.db.backup_dir.is_absolute()
        else ROOT / settings.db.backup_dir
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"agentos-{datetime.now():%Y%m%d-%H%M%S}.dump"
    user = secrets.postgres_user or "agent"
    dbname = secrets.postgres_db or "agentos"
    cmd = ["docker", "compose", "exec", "-T", "db", "pg_dump", "-U", user, "-d", dbname, "-Fc"]
    with target.open("wb") as fh:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        target.unlink(missing_ok=True)
        console.print(f"[red]backup failed:[/] {proc.stderr.decode(errors='replace')[:300]}")
        raise typer.Exit(1)
    backups = sorted(out_dir.glob("agentos-*.dump"))
    for old in backups[: max(0, len(backups) - settings.db.backup_keep)]:
        old.unlink()
    console.print(f"[green]backup written:[/] {target.relative_to(ROOT)} ({_size(target)})")


def _size(p: Path) -> str:
    n = p.stat().st_size
    return f"{n / 1024:.0f} KB" if n < 1024**2 else f"{n / 1024**2:.1f} MB"


def main() -> None:
    app()


if __name__ == "__main__":
    main()
