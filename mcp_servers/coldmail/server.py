"""Cold mail MCP server (mcp 2.x MCPServer, formerly FastMCP).

The only component allowed to send email. `send_email` is a dry run unless DRY_RUN is exactly
"false" (a second safety net behind agent-os's approval tokens and outreach.dry_run).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for `mcp_servers.*`

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from mcp_servers.coldmail import gmail_send
from mcp_servers.coldmail.templates import (
    app_contact,
    insert_personal_line,
    load_categories,
)

# stderr would otherwise land in the agent-os terminal UI
_LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
if __name__ == "__main__":
    _LOG_DIR.mkdir(exist_ok=True)
    sys.stderr = open(_LOG_DIR / "mcp-coldmail.log", "a", buffering=1)  # noqa: SIM115

APP_PATH = Path(os.environ.get("COLDMAIL_APP_PATH", "")).expanduser()
mcp = MCPServer("coldmail", instructions="Render and send cold emails from the cold mail app")
_categories = None


def categories():
    global _categories
    if _categories is None:
        if not APP_PATH.is_file():
            raise ToolError(f"COLDMAIL_APP_PATH not found: {APP_PATH}")
        _categories = load_categories(APP_PATH)
    return _categories


def dry_run() -> bool:
    return os.environ.get("DRY_RUN", "true").strip().lower() != "false"


@mcp.tool()
def list_templates() -> list[dict]:
    """List email categories with their resume attachment and subject."""
    return [
        {
            "category": c.name,
            "kinds": ["reach_out", "follow_up"],
            "resume": str(c.resume) if c.resume else None,
            "subject": c.subject,
        }
        for c in categories().values()
    ]


@mcp.tool()
def render_template(
    category: str, kind: str, contact_fields: dict, personal_line: str | None = None
) -> dict:
    """Render a reach_out or follow_up email for a contact (first_name, last_name, title, company)."""
    cats = categories()
    if category not in cats:
        raise ToolError(f"unknown category {category!r}; have {list(cats)}")
    c = cats[category]
    contact = app_contact(contact_fields)
    if kind == "reach_out":
        subject, body = c.subject, c.reach_out(contact)
    elif kind == "follow_up":
        subject, body = c.follow_up_subject(contact), c.follow_up(contact)
    else:
        raise ToolError("kind must be reach_out or follow_up")
    return {
        "subject": subject,
        "body": insert_personal_line(body, personal_line),
        "attachment_path": str(c.resume) if c.resume else None,
    }


@mcp.tool()
def send_email(
    to: str,
    subject: str,
    body: str,
    attachment_path: str | None = None,
    thread_id: str | None = None,
    attachment_name: str | None = None,
) -> dict:
    """Send an email through Gmail. Dry run unless DRY_RUN=false.

    `attachment_name` is the file name the recipient sees (the file itself is not renamed);
    it must keep the attachment's extension and use only letters, digits, '.', '_' or '-'."""
    shown_name = gmail_send.safe_attachment_name(attachment_name, attachment_path)
    if dry_run():
        return {
            "dry_run": True,
            "to": to,
            "subject": subject,
            "chars": len(body),
            "attachment": shown_name or (Path(attachment_path).name if attachment_path else None),
        }
    if attachment_path and not Path(attachment_path).is_file():
        raise ToolError(f"attachment not found: {Path(attachment_path).name}")
    try:
        sent = gmail_send.send(
            to, subject, body, attachment_path, thread_id, attachment_name=shown_name
        )
    except gmail_send.GmailSendError as e:
        raise ToolError(f"send failed: {e}") from e
    return {"dry_run": False, **sent}


if __name__ == "__main__":
    mcp.run("stdio")
