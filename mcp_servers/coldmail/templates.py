"""Load the cold mail app's templates without importing (or modifying) app.py.

app.py imports Streamlit, pandas and Google libraries at module level. Instead of importing it, we
parse its source and execute only what the templates need: the CATEGORIES dict, the functions it
references, `_safe_get`, and the constants they use (SUBJECT, RESUME_*_PATH). The cold mail app stays
the single source of truth for wording.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Category:
    name: str
    resume: Path | None
    subject: str
    reach_out: Callable[[dict], str]
    follow_up: Callable[[dict], str]
    follow_up_subject: Callable[[dict], str]


def _names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def load_categories(app_path: Path) -> dict[str, Category]:
    src = app_path.read_text()
    tree = ast.parse(src, filename=str(app_path))
    funcs: dict[str, ast.FunctionDef] = {}
    assigns: dict[str, ast.Assign] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            funcs[node.name] = node  # later definitions win, as in Python
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name):
                assigns[t.id] = node
    if "CATEGORIES" not in assigns:
        raise ValueError(f"{app_path} has no CATEGORIES dict")
    needed: set[str] = set()
    frontier = {"CATEGORIES"}
    while frontier:  # transitive closure over names used by the needed code
        name = frontier.pop()
        if name in needed:
            continue
        needed.add(name)
        node = assigns.get(name) or funcs.get(name)
        if node is not None:
            frontier |= {n for n in _names_in(node) if n in assigns or n in funcs} - needed
    body = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in needed and funcs[n.name] is n)
        or (
            isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in needed
            and assigns[n.targets[0].id] is n
        )
    ]
    module = ast.Module(body=body, type_ignores=[])
    ns: dict[str, Any] = {}
    exec(compile(module, str(app_path), "exec"), ns)  # only template code and constants
    out = {}
    for name, cfg in ns["CATEGORIES"].items():
        resume = cfg.get("resume")
        resume_path = (app_path.parent / resume).resolve() if resume else None
        out[name] = Category(
            name=name,
            resume=resume_path,
            subject=cfg["subject"],
            reach_out=cfg["reach_out"],
            follow_up=cfg["follow_up"],
            follow_up_subject=cfg["follow_up_subject"],
        )
    return out


def app_contact(fields: dict[str, Any]) -> dict[str, str]:
    """Our snake_case contact fields -> the cold mail app's dict keys."""
    return {
        "First Name": fields.get("first_name") or "",
        "Last Name": fields.get("last_name") or "",
        "Title": fields.get("title") or "",
        "Company": fields.get("company") or "",
    }


def insert_personal_line(body: str, line: str | None) -> str:
    """Put a short personal paragraph right after the greeting paragraph."""
    if not line or not line.strip():
        return body
    head, sep, rest = body.partition("\n\n")
    if not sep:
        return f"{line.strip()}\n\n{body}"
    return f"{head}\n\n{line.strip()}\n\n{rest}"
