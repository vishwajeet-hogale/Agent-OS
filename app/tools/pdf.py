"""PDF text extraction (pypdf)."""

from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

from app.registry.tools import ToolError, register_tool


def extract_text(path: Path, max_chars: int = 200_000) -> str:
    try:
        reader = PdfReader(str(path))
    except Exception as e:  # pypdf raises many types for bad files
        raise ToolError(f"cannot read PDF {path.name}: {e}") from e
    pages = [(page.extract_text() or "") for page in reader.pages]
    text = "\n\n".join(pages)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()[:max_chars]


@register_tool("pdf.extract", "Extract the text of a PDF file", "read")
async def pdf_extract(path: str) -> str:
    p = Path(path).expanduser()
    if not p.is_file():
        raise ToolError(f"no such file: {p}")
    text = extract_text(p)
    if not text:
        raise ToolError(f"{p.name} has no extractable text (scanned image?)")
    return text
