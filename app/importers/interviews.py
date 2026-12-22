"""Optional import of interview notes from a folder (.md/.txt/.pdf) into Postgres.

Files are only read. Each file becomes one interview (source=file); re-importing the same
notes is a no-op. A YYYY-MM-DD in the file name becomes the date. Scoring happens later, in
the next interview report (or right away when added through chat).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from app.tools.interviews import add_interview
from app.tools.pdf import extract_text

EXTS = {".md", ".txt", ".pdf"}


@dataclass
class InterviewImport:
    added: list[str] = field(default_factory=list)
    existing: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


async def import_folder(folder: Path) -> InterviewImport:
    rep = InterviewImport()
    for p in sorted(folder.expanduser().rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXTS or p.name.startswith("."):
            continue
        text = extract_text(p) if p.suffix.lower() == ".pdf" else p.read_text(errors="replace")
        if len(text.strip()) < 30:
            rep.skipped.append(p.name)
            continue
        m = re.search(r"(\d{4}-\d{2}-\d{2})", p.stem)
        out = await add_interview(
            notes=text, date=m.group(1) if m else None, source="file", source_file=str(p)
        )
        (rep.added if out["created"] else rep.existing).append(p.name)
    return rep
