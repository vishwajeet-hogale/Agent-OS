"""Separating model "thinking" from the answer.

Runtimes deliver reasoning in one of two ways:
  * a separate field (`reasoning` on Ollama, `reasoning_content` on SGLang/vLLM), which the
    gateway's ChatOpenAI subclass copies into `additional_kwargs["reasoning_content"]`;
  * inline `<think>...</think>` in the content (runtimes without a reasoning parser).
Both are handled here. Empty or whitespace-only think blocks are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

OPEN = "<think>"
CLOSE = "</think>"
REASONING_KEY = "reasoning_content"


@dataclass(frozen=True)
class Split:
    thinking: str | None
    content: str


def split_thinking(content: str, reasoning: str | None = None) -> Split:
    """Split a complete response into (thinking, content), stripping inline think blocks.

    Handles a leading orphan `</think>` (chat templates that put `<think>` in the prompt).
    """
    parts: list[str] = [reasoning] if reasoning and reasoning.strip() else []
    text = content or ""
    close_at = text.find(CLOSE)
    open_at = text.find(OPEN)
    if close_at != -1 and (open_at == -1 or close_at < open_at):
        parts.append(text[:close_at])
        text = text[close_at + len(CLOSE) :]
    out: list[str] = []
    while True:
        start = text.find(OPEN)
        if start == -1:
            out.append(text)
            break
        out.append(text[:start])
        end = text.find(CLOSE, start)
        if end == -1:  # unterminated: everything after <think> is thinking
            parts.append(text[start + len(OPEN) :])
            break
        parts.append(text[start + len(OPEN) : end])
        text = text[end + len(CLOSE) :]
    thinking = "\n".join(p.strip() for p in parts if p and p.strip()) or None
    return Split(thinking=thinking, content="".join(out).strip())


Kind = Literal["thinking", "content"]


class ThinkStreamParser:
    """Incremental splitter for streamed content that may contain inline think tags.

    Tags can be split across chunks, so a possible partial tag at the end of the buffer is
    held back until the next chunk. Thinking that is only whitespace is never emitted, and
    whitespace right after `</think>` is trimmed.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False
        self._pending_ws = ""  # whitespace-only thinking held until real text shows up
        self._trim_content_ws = True  # strip leading whitespace of the answer
        self._trim_think_ws = True  # strip leading whitespace of each think block

    def feed(self, text: str) -> list[tuple[Kind, str]]:
        self._buf += text
        out: list[tuple[Kind, str]] = []
        while self._buf:
            tag = CLOSE if self._in_think else OPEN
            idx = self._buf.find(tag)
            if idx != -1:
                self._emit(out, self._buf[:idx])
                self._buf = self._buf[idx + len(tag) :]
                self._switch(out)
                continue
            if not self._in_think and (cidx := self._buf.find(CLOSE)) != -1:
                # orphan close tag: text before it was thinking we could not know about
                self._buf = self._buf[cidx + len(CLOSE) :]
                self._trim_content_ws = True
                continue
            keep = _partial_suffix(self._buf, tag)
            if not self._in_think:
                keep = max(keep, _partial_suffix(self._buf, CLOSE))
            ready, self._buf = (
                self._buf[: len(self._buf) - keep],
                self._buf[len(self._buf) - keep :],
            )
            self._emit(out, ready)
            break
        return out

    def flush(self) -> list[tuple[Kind, str]]:
        out: list[tuple[Kind, str]] = []
        self._emit(out, self._buf)
        self._buf = ""
        return out

    def _switch(self, out: list[tuple[Kind, str]]) -> None:
        self._in_think = not self._in_think
        if self._in_think:  # opened a block
            self._trim_think_ws = True
        else:  # closed a block
            self._pending_ws = ""
            self._trim_content_ws = True

    def _emit(self, out: list[tuple[Kind, str]], text: str) -> None:
        if not text:
            return
        if self._in_think:
            if not text.strip():
                self._pending_ws += text
                return
            text, self._pending_ws = self._pending_ws + text, ""
            if self._trim_think_ws:
                text = text.lstrip()
                self._trim_think_ws = False
            out.append(("thinking", text))
            return
        if self._trim_content_ws:
            text = text.lstrip()
            if not text:
                return
            self._trim_content_ws = False
        out.append(("content", text))


def _partial_suffix(buf: str, tag: str) -> int:
    """Length of the longest suffix of buf that is a proper prefix of tag."""
    for n in range(min(len(tag) - 1, len(buf)), 0, -1):
        if buf.endswith(tag[:n]):
            return n
    return 0
