"""Terminal UI (Rich Live): stages with spinners and timers grouped by agent, dimmed thinking,
the answer streamed token by token, and inline prompts for interrupts."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from app.streaming.events import (
    ApprovalNeeded,
    Error,
    Event,
    Progress,
    RunDone,
    StageEnd,
    StageStart,
    Thinking,
    Token,
    ToolCall,
    ToolResult,
)

THINKING_TAIL_LINES = 6


@dataclass
class _Stage:
    agent: str
    node: str
    started: float
    ended: float | None = None
    error: str | None = None


@dataclass
class _Tool:
    name: str
    args: dict
    result: str | None = None
    is_error: bool = False


@dataclass
class _RunView:
    stages: dict[str, _Stage] = field(default_factory=dict)
    tools: dict[str, _Tool] = field(default_factory=dict)
    thinking: str = ""
    thinking_started: float | None = None
    thinking_ended: float | None = None
    answer: str = ""
    notes: list[Text] = field(default_factory=list)
    done: RunDone | None = None


class TuiSink:
    def __init__(self, console: Console, *, show_thinking: bool = True) -> None:
        self.console = console
        self.show_thinking = show_thinking
        self.view = _RunView()
        self._live: Live | None = None

    # ----- Sink protocol -------------------------------------------------------------------

    async def handle(self, event: Event) -> None:
        v = self.view
        now = time.monotonic()
        match event:
            case StageStart():
                v.stages[event.task_id] = _Stage(event.agent, event.node or "?", now)
            case StageEnd():
                if st := v.stages.get(event.task_id):
                    st.ended, st.error = now, event.error
                self._end_thinking(now)
            case Thinking():
                v.thinking_started = v.thinking_started or now
                v.thinking += event.text
            case Token():
                self._end_thinking(now)
                v.answer += event.text
            case ToolCall():
                v.tools[event.tool_call_id] = _Tool(event.name, event.args)
            case ToolResult():
                tool = v.tools.setdefault(event.tool_call_id, _Tool(event.name or "?", {}))
                tool.result, tool.is_error = event.output, event.is_error
            case Progress():
                v.notes.append(Text(f"  · {event.message}", style="yellow"))
            case Error():
                v.notes.append(Text(f"  ✗ {event.message}", style="bold red"))
            case ApprovalNeeded():
                pass  # prompted after the run pauses, see ask_interrupt()
            case RunDone():
                self._end_thinking(now)
                v.done = event
        if self._live:
            self._live.update(self.render())

    async def close(self) -> None:
        if self._live:
            self._live.update(self.render())
            self._live.stop()
            self._live = None

    # ----- lifecycle -----------------------------------------------------------------------

    def start(self) -> None:
        self.view = _RunView()
        self._live = Live(
            self.render(),
            console=self.console,
            refresh_per_second=12,
            vertical_overflow="visible",
            transient=False,
        )
        self._live.start()

    def _end_thinking(self, now: float) -> None:
        if self.view.thinking_started and not self.view.thinking_ended:
            self.view.thinking_ended = now

    # ----- rendering -----------------------------------------------------------------------

    def render(self) -> RenderableType:
        v = self.view
        parts: list[RenderableType] = []
        agents: dict[str, list[_Stage]] = {}
        for st in v.stages.values():
            agents.setdefault(st.agent, []).append(st)
        multi = len(agents) > 1
        for agent, stages in agents.items():
            if multi:
                parts.append(Text(f"▸ {agent}", style="bold cyan"))
            for st in stages:
                parts.append(self._stage_line(st, indent="  " if multi else ""))
        for tool in v.tools.values():
            parts.append(self._tool_line(tool))
        if t := self._thinking_block():
            parts.append(t)
        parts.extend(v.notes)
        if v.answer:
            parts.append(Markdown(v.answer))
        if v.done:
            style = {"ok": "dim", "interrupted": "yellow", "error": "red"}[v.done.status]
            secs = (v.done.duration_ms or 0) / 1000
            parts.append(Text(f"{v.done.status} · {secs:.1f}s", style=style))
        return Group(*parts) if parts else Text("")

    def _stage_line(self, st: _Stage, indent: str) -> RenderableType:
        elapsed = (st.ended or time.monotonic()) - st.started
        grid = Table.grid(padding=(0, 1))
        if st.ended is None:
            grid.add_row(
                Text(indent),
                Spinner("dots", style="cyan"),
                Text(st.node, style="bold"),
                Text(f"{elapsed:.1f}s", style="dim"),
            )
        else:
            mark = Text("✗", style="red") if st.error else Text("✓", style="green")
            grid.add_row(Text(indent), mark, Text(st.node), Text(f"{elapsed:.1f}s", style="dim"))
        return grid

    def _tool_line(self, tool: _Tool) -> RenderableType:
        args = ", ".join(f"{k}={_short(v)}" for k, v in tool.args.items())
        status = "…" if tool.result is None else ("✗" if tool.is_error else "✓")
        return Text(f"  ⚙ {tool.name}({args}) {status}", style="magenta")

    def _thinking_block(self) -> RenderableType | None:
        v = self.view
        if not v.thinking or not self.show_thinking:
            return None
        if v.thinking_ended:
            secs = v.thinking_ended - (v.thinking_started or v.thinking_ended)
            return Text(f"✻ Thought for {secs:.1f}s  (/think to show)", style="dim italic")
        tail = "\n".join(v.thinking.rstrip().splitlines()[-THINKING_TAIL_LINES:])
        return Text("✻ thinking…\n" + tail, style="dim italic")

    def print_last_thinking(self) -> None:
        if self.view.thinking:
            self.console.print(Panel(Text(self.view.thinking, style="dim"), title="thinking"))
        else:
            self.console.print("[dim]no thinking in the last answer[/]")

    def ask_interrupt(self, event: ApprovalNeeded) -> str:
        question = event.payload.get("question") or event.payload.get("message") or event.kind
        self.console.print(Panel(str(question), title=f"{event.agent} needs input", style="yellow"))
        return read_input(self.console, "[bold yellow]answer ›[/] ")

    def print_tools(self) -> None:
        if not self.view.tools:
            self.console.print("[dim]no tool calls in the last run[/]")
            return
        for tool in self.view.tools.values():
            self.console.print(
                Panel(
                    Text.assemble(
                        ("args   ", "bold"),
                        json.dumps(tool.args, indent=1, default=str),
                        "\n",
                        ("result ", "bold"),
                        tool.result or "…",
                    ),
                    title=f"⚙ {tool.name}",
                    style="red" if tool.is_error else "magenta",
                )
            )


def attach_label(args: dict) -> str:
    """'VishwajeetHogaleRivian.pdf (your VishwajeetHogalePerception.pdf)', or the file name."""
    if not args.get("attachment_path"):
        return "-"
    real = Path(str(args["attachment_path"])).name
    sent = args.get("attachment_name")
    return f"{sent}  (your {real})" if sent and sent != real else real


def render_approval(console: Console, event_payload: dict, agent: str) -> None:
    kind = event_payload.get("kind")
    shown = event_payload.get("tool_args") or {}
    info = event_payload.get("display") or {}
    if kind == "send_email":
        about = " · ".join(str(info[k]) for k in ("contact", "step", "category") if info.get(k))
        head = Text.assemble(
            (about + "\n\n" if about else "", "dim"),
            ("To:      ", "bold"),
            str(shown.get("to", "")),
            "\n",
            ("Subject: ", "bold"),
            str(shown.get("subject", "")),
            "\n",
            ("Attach:  ", "bold"),
            attach_label(shown),
            "\n",
        )
        note = event_payload.get("note")
        body = Text(str(shown.get("body", "")))
        parts: list[RenderableType] = [head, Text(""), body]
        if why := info.get("resume"):
            parts += [Text(""), Text(f"Resume: {why}", style="dim")]
        if past := info.get("past_chats"):
            lines = "\n".join(f"  {p}" for p in past)
            parts += [Text(""), Text(f"From past chats:\n{lines}", style="dim")]
        if note:
            parts += [Text(""), Text(note, style="yellow")]
        console.print(Panel(Group(*parts), title=f"{agent}: approve this email?", style="cyan"))
    elif kind == "db_write":
        console.print(db_write_panel(event_payload, agent))
    elif kind == "memory_diff":
        console.print(
            Panel(
                Text(str(event_payload.get("diff", ""))),
                title=f"{agent}: approve this change to memory.md?",
                style="cyan",
            )
        )
    else:
        console.print(Panel(json.dumps(event_payload, indent=1, default=str), title=kind))


def db_write_panel(payload: dict, agent: str) -> Panel:
    """SQL, what it does, how many rows change and a sample of them (from the rolled-back
    preview)."""
    from rich.table import Table

    args = payload.get("tool_args") or {}
    info = payload.get("display") or {}
    parts: list[RenderableType] = []
    if info.get("explanation"):
        parts.append(Text(str(info["explanation"]), style="bold"))
    parts += [Text(""), Text(str(args.get("sql", "")), style="cyan"), Text("")]
    n = info.get("affected")
    style = "bold red" if info.get("all_rows") or (isinstance(n, int) and n > 20) else "bold"
    line = f"Would change {n} row(s)"
    if info.get("all_rows"):
        line += ": no WHERE clause, this touches every row"
    parts.append(Text(line, style=style))
    sample = info.get("sample") or []
    if sample:
        cols = list(sample[0])[:8]
        table = Table(show_header=True, header_style="dim", box=None, pad_edge=False)
        for c in cols:
            table.add_column(c, overflow="ellipsis", max_width=28)
        for row in sample:
            table.add_row(*["" if row.get(c) is None else str(row.get(c))[:60] for c in cols])
        parts += [Text(""), Text("after the change (preview):", style="dim"), table]
    parts += [
        Text(""),
        Text("Edit changes the SQL; it is previewed again before it runs.", style="dim"),
    ]
    return Panel(Group(*parts), title=f"{agent}: approve this database change?", style="cyan")


def ask_approval(console: Console, revisable: bool = False) -> str:
    """Returns approve | change | edit | reject | later (change only when the agent can revise)."""
    choices = {"a": "approve", "e": "edit", "r": "reject", "l": "later"}
    prompt = "[a]pprove / [e]dit / [r]eject / [l]ater ›"
    if revisable:
        choices["c"] = "change"
        prompt = "[a]pprove / [c]hange (tell the agent) / [e]dit / [r]eject / [l]ater ›"
    while True:
        ans = console.input(f"[bold cyan]{prompt}[/] ").strip().lower()
        if ans[:1] in choices:
            return choices[ans[:1]]


PASTE_START, PASTE_END = "\x1b[200~", "\x1b[201~"
FENCE = '"""'


def read_input(console: Console, prompt: str, line_reader=input) -> str:
    """One answer that may span lines. A paste with line breaks (a job description) arrives
    whole: the terminal's bracketed-paste markers say where it starts and ends. Without them,
    type \"\"\" , paste, then \"\"\" again on its own line."""
    tty = sys.stdin.isatty() and sys.stdout.isatty()
    if tty:
        sys.stdout.write("\x1b[?2004h")  # ask the terminal to mark pastes
        sys.stdout.flush()
    try:
        line = console.input(prompt)
        if PASTE_START in line:
            parts = [line]
            while PASTE_END not in parts[-1]:
                try:
                    parts.append(line_reader())
                except EOFError:
                    break
            line = "\n".join(parts)
        elif line.strip() == FENCE:
            parts = []
            while True:
                try:
                    nxt = line_reader()
                except EOFError:
                    break
                if nxt.strip() == FENCE:
                    break
                parts.append(nxt)
            line = "\n".join(parts)
        return line.replace(PASTE_START, "").replace(PASTE_END, "")
    finally:
        if tty:
            sys.stdout.write("\x1b[?2004l")
            sys.stdout.flush()


def ask_instruction(console: Console) -> str:
    """What should the agent change? (empty = back to the choices)"""
    return read_input(
        console,
        "[bold cyan]What should change?[/] [dim](e.g. shorter, mention my Bosch eval work, "
        "warmer subject)[/] › ",
    ).strip()


def edit_in_editor(text: str, suffix: str = ".txt") -> str:
    """Open $EDITOR (default: nano) on a temp file and return the edited text."""
    import os
    import subprocess
    import tempfile

    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "nano"
    with tempfile.NamedTemporaryFile("w+", suffix=suffix, delete=False) as fh:
        fh.write(text)
        path = fh.name
    try:
        subprocess.run([*editor.split(), path], check=False)
        with open(path) as fh:
            return fh.read()
    finally:
        os.unlink(path)


def _short(v: object, n: int = 40) -> str:
    s = repr(v)
    return s if len(s) <= n else s[: n - 1] + "…"
