"""Read-only Gmail MCP server (mcp 2.x MCPServer).

Safety rule: Gmail access is read-only. This server
- only has search and read tools (agent-os also forces `read` and drops write-like names),
- refuses to start a call unless the token's scopes are exactly gmail.readonly,
- only issues GET requests.
"""

from __future__ import annotations

import base64
import html
import json
import os
import re
import sys
import time
from email.utils import parseaddr
from pathlib import Path

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

READONLY = "https://www.googleapis.com/auth/gmail.readonly"
API = "https://gmail.googleapis.com/gmail/v1/users/me"
ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":  # keep stderr out of the agent-os terminal UI
    (ROOT / "logs").mkdir(exist_ok=True)
    sys.stderr = open(ROOT / "logs" / "mcp-gmail.log", "a", buffering=1)  # noqa: SIM115

mcp = MCPServer("gmail", instructions="Search and read Gmail threads (read-only)")
_token: dict = {"access": None, "exp": 0.0}


def token_path() -> Path:
    p = Path(os.environ.get("GMAIL_TOKEN_PATH") or "./secrets/gmail_token.json").expanduser()
    return p if p.is_absolute() else ROOT / p


def check_scopes(scopes: list[str] | str | None) -> None:
    got = set(scopes.split() if isinstance(scopes, str) else (scopes or []))
    gmail = {s for s in got if "mail.google.com" in s or "/auth/gmail" in s}
    if gmail != {READONLY}:
        raise ToolError(
            f"Gmail token must have only the gmail.readonly scope (has {sorted(gmail) or 'none'}); "
            "run `agent-os gmail auth`"
        )


def access_token() -> str:
    if _token["access"] and time.time() < _token["exp"] - 60:
        return _token["access"]
    p = token_path()
    if not p.is_file():
        raise ToolError(f"no Gmail token at {p}; run `agent-os gmail auth`")
    tok = json.loads(p.read_text())
    check_scopes(tok.get("scopes"))
    r = httpx.post(
        tok.get("token_uri", "https://oauth2.googleapis.com/token"),
        data={
            "client_id": tok["client_id"],
            "client_secret": tok["client_secret"],
            "refresh_token": tok["refresh_token"],
            "grant_type": "refresh_token",
        },
        timeout=30,
    )
    if r.status_code != 200:
        raise ToolError(f"Gmail token refresh failed: HTTP {r.status_code}")
    data = r.json()
    if "scope" in data:
        check_scopes(data["scope"])
    _token.update(access=data["access_token"], exp=time.time() + data.get("expires_in", 3600))
    return _token["access"]


def get(path: str, params: dict | list | None = None) -> dict:
    for attempt in range(3):
        r = httpx.get(
            f"{API}/{path}",
            params=params,
            headers={"Authorization": f"Bearer {access_token()}"},
            timeout=30,
        )
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 503) and attempt < 2:  # GETs are safe to retry
            time.sleep(2**attempt)
            continue
        raise ToolError(f"Gmail API {path.split('/')[0]}: HTTP {r.status_code}")
    raise ToolError("Gmail API failed")


def headers_of(msg: dict) -> dict[str, str]:
    return {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}


def _decode(data: str) -> str:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", "replace")


def body_text(payload: dict) -> str:
    """Prefer text/plain; fall back to stripped text/html."""
    plain, rich = [], []

    def walk(p: dict) -> None:
        mt = p.get("mimeType", "")
        data = p.get("body", {}).get("data")
        if data and mt == "text/plain":
            plain.append(_decode(data))
        elif data and mt == "text/html":
            rich.append(_decode(data))
        for sub in p.get("parts", []) or []:
            walk(sub)

    walk(payload)
    if plain:
        return "\n".join(plain)
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", "\n".join(rich), flags=re.S | re.I)
    text = re.sub(r"<br\s*/?>|</p>", "\n", text, flags=re.I)
    return html.unescape(re.sub(r"<[^>]+>", " ", text))


def strip_quoted(text: str) -> str:
    """Drop the quoted earlier message ("On ... wrote:" and "> " lines)."""
    out = []
    for line in text.splitlines():
        if re.match(r"^\s*On .+wrote:\s*$", line) or line.startswith("-----Original Message"):
            break
        if not line.startswith(">"):
            out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


@mcp.tool()
def search_threads(query: str, max_results: int = 20) -> list[dict]:
    """Search threads with Gmail query syntax; returns metadata of each thread's latest message."""
    listed = get("threads", {"q": query, "maxResults": max(1, min(max_results, 100))})
    out = []
    for t in listed.get("threads", []) or []:
        th = get(
            f"threads/{t['id']}",
            [
                ("format", "metadata"),
                *[("metadataHeaders", h) for h in ("From", "Subject", "Date")],
            ],
        )
        msgs = th.get("messages", [])
        if not msgs:
            continue
        last = msgs[-1]
        h = headers_of(last)
        out.append(
            {
                "thread_id": t["id"],
                "from": h.get("from", ""),
                "from_email": parseaddr(h.get("from", ""))[1].lower(),
                "subject": h.get("subject", ""),
                "date": h.get("date", ""),
                "message_count": len(msgs),
                "labels": last.get("labelIds", []),
            }
        )
    return out


@mcp.tool()
def get_thread(thread_id: str, max_chars: int = 4000) -> dict:
    """Read a thread's messages (plain text, quoted history removed, truncated)."""
    th = get(f"threads/{thread_id}", {"format": "full"})
    messages = []
    for m in th.get("messages", []):
        h = headers_of(m)
        messages.append(
            {
                "from": h.get("from", ""),
                "from_email": parseaddr(h.get("from", ""))[1].lower(),
                "to": h.get("to", ""),
                "date": h.get("date", ""),
                "subject": h.get("subject", ""),
                "labels": m.get("labelIds", []),
                "email_text": strip_quoted(body_text(m.get("payload", {})))[:max_chars],
            }
        )
    return {"thread_id": thread_id, "messages": messages}


if __name__ == "__main__":
    mcp.run("stdio")
