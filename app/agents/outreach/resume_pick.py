"""Pick the resume from my resume folders that fits the person I am emailing.

Folders (config outreach.resume.folders): role resumes (VishwajeetHogalePerception.pdf) and
resumes made for one company, sometimes one role there (VishwajeetHogale_Apple_VisionVLM.pdf).

Decided in code, in this order, so the choice is predictable and explained on the card:
1. a resume I named in chat ("use my Perception resume"), or one the resume matcher chose
2. a resume made for their company; with several, the one whose role part fits their title
   (Apple_VisionVLM for a perception engineer at Apple), else the plain company one
3. the job I named, then their title, then what they do: a variant's focus words
   (config: outreach.resume.focus; typos allowed), else the variant whose label is clearly
   closest in meaning (resumes.closest_focus)
   With no role resumes in my folders (only resumes tailored to past jobs), the job, title
   or profile is matched against their content instead (resumes.search), counting copies
   once, and only a clear lead counts.
4. their company's sector (config: outreach.resume.sector_focus)
5. the default variant; with `default: ""`, my newest resume
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from app.config import ResumePickSettings

LEGAL = {"inc", "llc", "ltd", "corp", "corporation", "co", "gmbh", "plc", "ag", "sa", "limited"}
GENERIC = {"", "resume", "cv_resume"}


@dataclass
class Pick:
    path: Path
    variant: str  # "Perception", "Apple", ... ("" for the plain one)
    reason: str


DUPLICATE = re.compile(r"\s*\(\d+\)$")  # "Resume (1).pdf": a browser's second copy


def _prefix(stems: list[str]) -> str:
    if len(stems) < 2:
        return ""
    prefix = stems[0]
    for s in stems[1:]:
        while not s.startswith(prefix):
            prefix = prefix[:-1]
    return prefix


def variants(folders: Path | list[Path]) -> dict[str, Path]:
    """{'Perception': .../VishwajeetHogalePerception.pdf, 'Apple_VisionVLM': ...}: each file
    named by what follows its folder's common file-name prefix. Earlier folders win a clash;
    later ones get ' (Folder)' appended. Browser copies like 'x (1).pdf' are skipped."""
    out: dict[str, Path] = {}
    for folder in [folders] if isinstance(folders, Path) else folders:
        folder = Path(folder).expanduser()
        if not folder.is_dir():
            continue
        files = sorted(p for p in folder.glob("*.pdf") if p.is_file())
        stems = {p.stem for p in files}
        files = [
            p
            for p in files
            if not (DUPLICATE.search(p.stem) and DUPLICATE.sub("", p.stem) in stems)
        ]
        prefix = _prefix([p.stem for p in files])
        for p in files:
            name = DUPLICATE.sub("", p.stem[len(prefix) :]).strip("_- ")
            key = name if name not in out else f"{name} ({folder.name})"
            if key not in out:
                out[key] = p
    return out


def squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def company_words(company: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9]+", company)
    return [w for w in words if w.lower() not in LEGAL]


def attachment_name(pattern: str | None, company: str | None, original: Path) -> str | None:
    """'VishwajeetHogale.pdf' as is; 'Me{company}.pdf' + 'General Motors' -> 'MeGeneralMotors.pdf'."""
    if not pattern:
        return None
    if "{company}" in pattern:
        camel = "".join(w[0].upper() + w[1:] for w in company_words(company or ""))
        if not camel:
            return None
        name = pattern.replace("{company}", camel)
    else:
        name = pattern
    name = re.sub(r"[^A-Za-z0-9._-]", "", Path(name).name)
    if not name.lower().endswith(original.suffix.lower()):
        name += original.suffix
    return name


def _has(text: str, word: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(word.lower())}(?![a-z0-9])", text) is not None


def by_name(asked: str, found: dict[str, Path]) -> str | None:
    """'perception', 'my Apple resume', 'VishwajeetHogaleEval.pdf' -> the variant."""
    a = squash(Path(asked).stem)
    for v, p in found.items():
        if a == squash(p.stem) or (v and a == squash(v)):
            return v
    words = set(re.findall(r"[a-z0-9]+", asked.lower())) - {"my", "the", "resume", "cv", "use"}
    hits = [v for v in found if v and squash(v) in words]
    if not hits and "cv" in asked.lower().split():
        hits = [v for v in found if squash(v) == "cv"]
    return hits[0] if len(hits) == 1 else None


# short forms in file names -> words that may appear in a job title
ROLE_WORDS = {
    "sde": ["software", "developer", "development", "sde", "swe"],
    "swe": ["software", "swe", "sde"],
    "fde": ["forward deployed", "deployed", "fde", "solutions"],
    "ml": ["machine learning", "ml"],
    "cv": ["computer vision", "vision", "cv"],
    "vlm": ["vision language", "vlm", "multimodal", "vision"],
    "rs": ["research scientist", "research"],
}


def camel_words(text: str) -> list[str]:
    """'VisionVLM' -> ['vision', 'vlm']; 'ResearchScientist' -> ['research', 'scientist']."""
    parts = re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", text)
    return [w.lower() for w in parts]


def company_part(variant: str) -> tuple[str, str]:
    """'Apple_VisionVLM' -> ('Apple', 'VisionVLM'); 'AmazonCV' -> ('AmazonCV', '')."""
    variant = re.sub(r"\s*\(.*\)$", "", variant)
    head, _, rest = variant.partition("_")
    return head, rest


def _same_company(key: str, head: str) -> str | None:
    """None, or the leftover of `head` after the company ('applevcv' -> 'vcv')."""
    h = squash(head)
    if not h or not key:
        return None
    if h == key:
        return ""
    if len(key) >= 4 and h.startswith(key):
        return head[len(head) - (len(h) - len(key)) :]  # AppleVCV -> VCV
    if len(h) >= 4 and key.startswith(h):
        return ""  # Amazon for "Amazon Web Services"
    return None


def company_variants(
    company: str | None, found: dict[str, Path], cfg: ResumePickSettings
) -> list[str]:
    """Every resume made for this company (Apple, Apple_VisionVLM, AppleVCV, ...)."""
    if not company:
        return []
    key = squash(" ".join(company_words(company)))
    role_named = {*cfg.focus, cfg.default}
    return [
        v
        for v in found
        if v not in role_named
        and squash(v) not in GENERIC
        and _same_company(key, company_part(v)[0]) is not None
    ]


def for_company(
    company: str | None, found: dict[str, Path], cfg: ResumePickSettings, person: str = ""
) -> tuple[str, str] | None:
    """The resume made for their company -> (variant, why). With several, the one whose role
    part (Apple_*VisionVLM*) fits `person` (their title and profile), else the plain one."""
    if not company:
        return None
    key = squash(" ".join(company_words(company)))
    role_named = {*cfg.focus, cfg.default}
    person_l = person.lower()
    focus_hit = by_focus(person, found, cfg) if person else None
    focus_words = set(cfg.focus.get(focus_hit[0], [])) if focus_hit else set()
    cands: list[tuple[int, int, float, str, list[str]]] = []
    for v, path in found.items():
        if v in role_named or squash(v) in GENERIC:
            continue
        head, rest = company_part(v)
        extra = _same_company(key, head)
        if extra is None:
            continue
        role = [w for w in camel_words(extra + rest) if w not in ("resume",)]
        matched = []
        for w in role:
            forms = ROLE_WORDS.get(w, [w])
            if (
                any(_has(person_l, f) for f in forms)
                or w in focus_words
                or set(forms) & focus_words
            ):
                matched.append(w)
        plain = 0 if role else 1
        cands.append((len(matched), plain, path.stat().st_mtime, v, matched))
    if not cands:
        return None
    score, _, _, v, matched = max(cands)
    _, rest = company_part(v)
    if score:
        return v, f"made for {company}, role fits ({', '.join(matched)})"
    return v, f"made for {company}" + (f" ({rest})" if rest else "")


FUZZY_MIN_LEN, FUZZY_RATIO = 7, 0.88  # "percpetion" ~ perception; "senior" is not "sensor"


def _fuzzy_has(tokens: list[str], word: str) -> bool:
    """A long single word, misspelled: 'percpetion', 'infrastucture', 'evalution'."""
    if len(word) < FUZZY_MIN_LEN or " " in word:
        return False
    return any(
        abs(len(t) - len(word)) <= 2 and SequenceMatcher(None, t, word).ratio() >= FUZZY_RATIO
        for t in tokens
    )


def by_focus(text: str, found: dict[str, Path], cfg: ResumePickSettings) -> tuple[str, str] | None:
    """The focus variant whose words appear most in `text` -> (variant, the words matched).
    The variant's own name counts as a word, and long words may be misspelled."""
    t = text.lower()
    tokens = re.findall(r"[a-z]+", t)
    best: tuple[int, str, list[str]] | None = None
    for v, words in cfg.focus.items():
        if v not in found:
            continue
        candidates = list(dict.fromkeys([*words, v.lower()]))
        hit = [w for w in candidates if _has(t, w) or _fuzzy_has(tokens, w)]
        if hit and (best is None or len(hit) > best[0]):
            best = (len(hit), v, hit)
    return (best[1], ", ".join(best[2][:3])) if best else None


def has_role_resumes(found: dict[str, Path], cfg: ResumePickSettings) -> bool:
    """Do my folders have role resumes (Perception, Infra, ... in outreach.resume.focus)?"""
    return any(v in found for v in cfg.focus)


def eligible(found: dict[str, Path], cfg: ResumePickSettings) -> list[str]:
    """Variants that suit anyone: my role resumes (focus/default) if I have them, else all of
    them (a folder of resumes tailored to past jobs, all with my latest projects)."""
    roles = [v for v in found if v in cfg.focus or v == cfg.default]
    return roles or list(found)


def newest(found: dict[str, Path]) -> str | None:
    """The most recently changed resume."""
    return max(found, key=lambda v: found[v].stat().st_mtime) if found else None


def role_template(text: str, cfg: ResumePickSettings) -> str | None:
    """The template my focus words point to for this role ('perception' -> computer vision),
    whether or not a resume of that role is in my folders."""
    best = by_focus(text, {v: Path(v) for v in cfg.focus}, cfg)
    return cfg.template_for.get(best[0]) if best else None


def sector_of(company: str | None, sectors: dict) -> str | None:
    if not company:
        return None
    c = company.strip().lower()
    for name, sec in sectors.items():
        for entry in sec.companies:
            if entry.startswith("=") and c == entry[1:].strip().lower():
                return name
            if not entry.startswith("=") and entry.strip().lower() in c:
                return name
    return None
