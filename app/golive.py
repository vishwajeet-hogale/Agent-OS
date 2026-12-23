"""`agent-os golive`: automated checks before setting `outreach.dry_run: false`.

Required checks must all pass; warnings are worth reading. See GO_LIVE.md for the manual steps.
"""

from __future__ import annotations

import json
import stat
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import text

from app.bootstrap import AppServices
from app.config import ROOT

SEND = "https://www.googleapis.com/auth/gmail.send"
READONLY = "https://www.googleapis.com/auth/gmail.readonly"
HEAD_REVISION = "0006"


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = True


def _token_scopes(path: Path) -> tuple[list[str] | None, str]:
    if not path.is_file():
        return None, f"missing: {path}"
    mode = stat.S_IMODE(path.stat().st_mode)
    try:
        scopes = json.loads(path.read_text()).get("scopes") or []
    except ValueError:
        return None, "not valid JSON"
    perm = "" if mode & 0o077 == 0 else f" (permissions {oct(mode)}: run chmod 600)"
    return list(scopes), perm


async def refresh_error(path: Path) -> str | None:
    """Ask Google for an access token with the stored refresh token. None = it works; else
    Google's error code (e.g. invalid_grant = expired or revoked). Nothing secret is returned."""
    import httpx

    try:
        tok = json.loads(path.read_text())
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(
                tok["token_uri"],
                data={
                    "client_id": tok["client_id"],
                    "client_secret": tok["client_secret"],
                    "refresh_token": tok["refresh_token"],
                    "grant_type": "refresh_token",
                },
            )
    except (OSError, ValueError, KeyError) as e:
        return e.__class__.__name__
    except httpx.HTTPError as e:
        return f"network: {e.__class__.__name__}"
    if r.status_code == 200:
        return None
    try:
        return str(r.json().get("error") or f"HTTP {r.status_code}")
    except ValueError:
        return f"HTTP {r.status_code}"


def _abs(p: str | None, default: str) -> Path:
    path = Path(p or default).expanduser()
    return path if path.is_absolute() else ROOT / path


async def run_checks(app: AppServices) -> list[Check]:
    s, out = app.settings, []
    engine = app.persistence.engine

    # --- data safety
    if engine is None:
        out.append(Check("postgres", False, app.persistence.reason or "unreachable"))
        return out
    async with engine.connect() as c:
        rev = (
            await c.execute(text("SELECT version_num FROM alembic_version"))
        ).scalar_one_or_none()
        approved = (
            await c.execute(
                text(
                    "SELECT count(*) FROM approvals WHERE kind = 'send_email' "
                    "AND status IN ('approved', 'edited') AND token_used_at IS NOT NULL"
                )
            )
        ).scalar_one()
        stale = (
            await c.execute(
                text("SELECT count(*) FROM approvals WHERE status = 'pending' AND created_at < :t"),
                {"t": datetime.now(UTC) - timedelta(days=7)},
            )
        ).scalar_one()
    out.append(
        Check(
            "migrations", rev == HEAD_REVISION, f"at {rev}, want {HEAD_REVISION} (agent-os db init)"
        )
    )
    bdir = s.db.backup_dir if s.db.backup_dir.is_absolute() else ROOT / s.db.backup_dir
    backups = sorted(bdir.glob("agentos-*.dump"))
    fresh = bool(backups) and datetime.fromtimestamp(
        backups[-1].stat().st_mtime
    ) > datetime.now() - timedelta(days=2)
    out.append(Check("backup", fresh, backups[-1].name if backups else "none: agent-os db backup"))

    # --- sending path
    st = app.mcp.status.get("coldmail") if app.mcp else None
    out.append(
        Check(
            "coldmail mcp",
            bool(st and st.ok),
            (st.error or "") if st and not st.ok else "running" if st else "not configured",
        )
    )
    if st and st.ok:
        from app.registry.tools import REGISTRY

        try:
            cats = await REGISTRY["coldmail.list_templates"].func()
            missing = [
                c["category"] for c in cats if c.get("resume") and not Path(c["resume"]).is_file()
            ]
            out.append(
                Check(
                    "templates",
                    bool(cats) and not missing,
                    f"{len(cats)} categories"
                    + (f"; missing resume for {missing}" if missing else ""),
                )
            )
        except Exception as e:
            out.append(Check("templates", False, f"{e.__class__.__name__}: {e}"))
    from dotenv import dotenv_values

    env = dotenv_values(ROOT / ".env")
    send_tok = _abs(env.get("COLDMAIL_GMAIL_TOKEN_PATH"), "./secrets/coldmail_gmail_token.json")
    scopes, note = _token_scopes(send_tok)
    gmail_scopes = {x for x in scopes or [] if "gmail" in x or "mail.google" in x}
    send_ok = gmail_scopes == {SEND} and not note
    detail = f"scopes {sorted(gmail_scopes) or note}{note if scopes else ''}"
    if send_ok and (err := await refresh_error(send_tok)):
        send_ok, detail = False, f"Google refused the refresh ({err}): agent-os gmail auth --send"
    out.append(Check("send token", send_ok, detail))
    out.append(
        Check(
            "dry-run rehearsal",
            approved > 0,
            f"{approved} approved send(s) went through the token check; do one dry run end to end first",
        )
    )
    lim = s.outreach.max_sends_per_day
    out.append(Check("daily send limit", 1 <= lim <= 50, f"max_sends_per_day = {lim}"))

    # --- read-only inbox and privacy
    ro_tok = _abs(app.secrets.gmail_token_path, "./secrets/gmail_token.json")
    scopes, note = _token_scopes(ro_tok)
    ro = {x for x in scopes or [] if "gmail" in x or "mail.google" in x}
    ro_ok = ro == {READONLY} and not note
    ro_err = await refresh_error(ro_tok) if ro_ok else None
    out.append(
        Check(
            "gmail read-only",
            ro_ok and not ro_err,
            f"Google refused the refresh ({ro_err}): agent-os gmail auth"
            if ro_err
            else f"scopes {sorted(ro)}{note}"
            if scopes is not None
            else f"{note}: agent-os gmail auth (inbox watcher needs it)",
            required=False,
        )
    )
    out.append(
        Check(
            "drafts kept out of traces",
            not s.langfuse.trace_drafts,
            f"langfuse.trace_drafts = {s.langfuse.trace_drafts}",
            required=False,
        )
    )
    bad = [str(p) for p in s.paths.allowlist if not p.resolve().is_relative_to(ROOT)]
    out.append(
        Check(
            "write allowlist",
            not bad,
            "inside the project" if not bad else f"outside the project: {bad}",
            required=False,
        )
    )
    out.append(
        Check("stale approvals", stale == 0, f"{stale} pending for over 7 days", required=False)
    )
    out.append(
        Check(
            "dry_run",
            True,
            "currently ON (nothing is sent)"
            if s.outreach.dry_run
            else "OFF: approved emails are sent",
            required=False,
        )
    )
    return out
