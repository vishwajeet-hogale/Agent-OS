"""Prompts live in .md files in a `prompts/` folder next to the code that uses them."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path


@lru_cache
def load_prompt(base: Path | str, name: str) -> str:
    """Read `<base>/prompts/<name>`; `base` is a directory or a module's __file__."""
    base = Path(base)
    folder = base if base.is_dir() else base.parent
    return (folder / "prompts" / name).read_text().strip()
