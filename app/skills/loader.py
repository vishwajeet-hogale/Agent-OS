"""Skills: markdown playbooks in `paths.skills`, loaded on demand.

A skill is `skills/<name>/SKILL.md` (or `skills/<name>.md`) with YAML frontmatter:

    ---
    name: cold-email-style
    description: How I like cold email personal lines written
    agents: [outreach]          # which agents may use it; omit for all
    ---
    body...

Agents see a short catalog (name + description). A skill's body is only read when it is
relevant to the request (keyword overlap with its name and description), so prompts stay small.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

STOP = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "for",
    "how",
    "i",
    "my",
    "me",
    "in",
    "on",
    "with",
    "is",
    "it",
    "this",
    "that",
    "what",
    "do",
    "be",
    "about",
    "like",
    "write",
}


@dataclass
class Skill:
    name: str
    description: str
    path: Path
    agents: list[str] = field(default_factory=list)

    def body(self) -> str:
        return split_frontmatter(self.path.read_text(encoding="utf-8"))[1].strip()

    def for_agent(self, agent: str) -> bool:
        return not self.agents or agent in self.agents


def split_frontmatter(text: str) -> tuple[dict, str]:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if not m:
        return {}, text
    meta = yaml.safe_load(m.group(1)) or {}
    return (meta if isinstance(meta, dict) else {}), m.group(2)


def discover(folder: Path) -> list[Skill]:
    if not folder.is_dir():
        return []
    files = sorted(folder.glob("*/SKILL.md")) + sorted(folder.glob("*.md"))
    out = []
    for f in files:
        meta, _ = split_frontmatter(f.read_text(encoding="utf-8"))
        name = str(meta.get("name") or (f.parent.name if f.name == "SKILL.md" else f.stem))
        desc = str(meta.get("description") or "").strip()
        if not desc:
            continue  # a skill without a description can never be chosen
        agents = meta.get("agents") or []
        out.append(Skill(name, desc, f, [str(a) for a in agents]))
    return out


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 2}


def catalog(skills: list[Skill], agent: str) -> str:
    return "\n".join(f"- {s.name}: {s.description}" for s in skills if s.for_agent(agent))


def relevant(skills: list[Skill], agent: str, request: str, k: int = 2) -> list[Skill]:
    """Skills for this agent whose name/description share words with the request.
    A skill scoped to exactly this agent always applies (it was written for it)."""
    want = _words(request)
    scored = []
    for s in skills:
        if not s.for_agent(agent):
            continue
        overlap = len(want & _words(s.name.replace("-", " ") + " " + s.description))
        dedicated = s.agents == [agent]
        if overlap or dedicated:
            scored.append((overlap + (10 if dedicated else 0), s))
    scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored[:k]]


def skills_block(folder: Path, agent: str, request: str) -> str:
    """Prompt text: the relevant skills' bodies (empty when none apply)."""
    picked = relevant(discover(folder), agent, request)
    return "\n\n".join(f"## Skill: {s.name}\n{s.body()}" for s in picked)
