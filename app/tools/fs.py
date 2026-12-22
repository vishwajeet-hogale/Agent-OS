"""Filesystem tools. Reads are allowed anywhere the user points; writes only inside the allowlist
(enforced by the ToolBox via path_args)."""

from __future__ import annotations

from pathlib import Path

from app.registry.tools import ToolError, register_tool

TEXT_EXTS = {".txt", ".md", ".markdown", ".text"}
MAX_CHARS = 200_000


@register_tool("fs.read_text", "Read a text or markdown file", "read")
async def read_text(path: str) -> str:
    p = Path(path).expanduser()
    if not p.is_file():
        raise ToolError(f"no such file: {p}")
    if p.suffix.lower() == ".pdf":
        from app.tools.pdf import extract_text

        return extract_text(p)
    if p.suffix.lower() not in TEXT_EXTS:
        raise ToolError(f"unsupported file type {p.suffix!r}; use .txt, .md or .pdf")
    return p.read_text(errors="replace")[:MAX_CHARS]


@register_tool(
    "fs.write_text", "Write a text file (allowlisted paths only)", "write", path_args=("path",)
)
async def write_text(path: str, content: str) -> dict:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(content)
    tmp.replace(p)  # atomic on the same filesystem
    return {"path": str(p), "chars": len(content)}


@register_tool("fs.list", "List files in a folder", "read")
async def list_files(folder: str, pattern: str = "*") -> list[str]:
    p = Path(folder).expanduser()
    if not p.is_dir():
        raise ToolError(f"no such folder: {p}")
    return sorted(str(x) for x in p.glob(pattern) if x.is_file())
