"""Cold mail MCP server (real templates, real stdio subprocess) and the contacts import."""

import os
import sqlite3
from pathlib import Path

import pytest
from dotenv import dotenv_values

from app.config import ROOT
from app.mcp.hub import McpHub, parse_result, server_argv
from app.registry.tools import REGISTRY, ToolError
from tests.conftest import make_settings

APP = Path(
    os.environ.get("COLDMAIL_APP_PATH")
    or dotenv_values(ROOT / ".env").get("COLDMAIL_APP_PATH")
    or ""
)
needs_app = pytest.mark.skipif(not APP.is_file(), reason="COLDMAIL_APP_PATH not set")


@needs_app
def test_templates_render_from_app_without_running_it():
    from mcp_servers.coldmail.templates import app_contact, insert_personal_line, load_categories

    cats = load_categories(APP)
    assert len(cats) >= 1
    for c in cats.values():
        body = insert_personal_line(
            c.reach_out(app_contact({"first_name": "Ada", "company": "Acme"})), "PERSONAL."
        )
        head, _, rest = body.partition("\n\n")
        assert "Ada" in head and rest.startswith("PERSONAL.")
        assert c.resume is None or c.resume.is_absolute()


def test_insert_personal_line_none_is_noop():
    from mcp_servers.coldmail.templates import insert_personal_line

    assert insert_personal_line("Hi A,\n\nBody", None) == "Hi A,\n\nBody"


def test_server_argv_uses_this_interpreter():
    import sys

    assert server_argv("uv run python a.py --x")[:2] == [sys.executable, "a.py"]
    assert server_argv("node s.js") == ["node", "s.js"]


def test_parse_result_shapes():
    class R:
        def __init__(self, content=(), sc=None, err=False):
            self.content, self.structured_content, self.is_error = list(content), sc, err

    class T:
        def __init__(self, text):
            self.text = text

    assert parse_result(R(sc={"result": [1]})) == [1]
    assert parse_result(R(sc={"a": 1})) == {"a": 1}
    assert parse_result(R([T('{"x": 2}')])) == {"x": 2}
    assert parse_result(R([T("plain")])) == "plain"
    with pytest.raises(ToolError, match="boom"):
        parse_result(R([T("boom")], err=True))


@needs_app
async def test_hub_registers_coldmail_and_forces_dry_run():
    settings = make_settings(
        outreach={"dry_run": True},
        mcp={
            "coldmail": {
                "command": "python mcp_servers/coldmail/server.py",
                "env": {"COLDMAIL_APP_PATH": str(APP), "DRY_RUN": "false"},  # cannot override
                "side_effects": {"list_templates": "read", "render_template": "read"},
                "redact": {"send_email": ["body"]},
            }
        },
    )
    async with McpHub(settings) as hub:
        assert hub.status["coldmail"].ok, hub.status
        assert REGISTRY["coldmail.send_email"].side_effect == "external"  # default
        assert REGISTRY["coldmail.list_templates"].side_effect == "read"
        cats = await REGISTRY["coldmail.list_templates"].func()
        r = await REGISTRY["coldmail.render_template"].func(
            category=cats[0]["category"], kind="reach_out", contact_fields={"first_name": "Ada"}
        )
        assert "Ada" in r["body"] and r["subject"]
        sent = await REGISTRY["coldmail.send_email"].func(to="x@example.com", subject="s", body="b")
        assert sent["dry_run"] is True
        with pytest.raises(ToolError, match="unknown category"):
            await REGISTRY["coldmail.render_template"].func(
                category="nope", kind="reach_out", contact_fields={}
            )
    assert "coldmail.send_email" not in REGISTRY  # unregistered on close


async def test_hub_survives_broken_server():
    settings = make_settings(mcp={"broken": {"command": "python -c 'import sys; sys.exit(3)'"}})
    async with McpHub(settings) as hub:
        assert not hub.status["broken"].ok


async def test_read_only_server_drops_write_tools(tmp_path):
    server = tmp_path / "srv.py"
    server.write_text(
        "from mcp.server.mcpserver import MCPServer\n"
        "m = MCPServer('t')\n"
        "@m.tool()\ndef search_threads(q: str) -> list: return []\n"
        "@m.tool()\ndef send_message(to: str) -> str: return 'sent'\n"
        "m.run('stdio')\n"
    )
    settings = make_settings(mcp={"gm": {"command": f"python {server}", "read_only": True}})
    async with McpHub(settings) as hub:
        assert hub.status["gm"].tools == ["gm.search_threads"]
        assert REGISTRY["gm.search_threads"].side_effect == "read"


async def test_import_coldmail_contacts_read_only(tmp_path, pg_engine):
    from sqlalchemy import text

    from app.importers.coldmail import import_contacts

    db = tmp_path / "app.db"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE contacts (id INTEGER PRIMARY KEY, first_name TEXT, last_name TEXT, title TEXT,"
        " company TEXT, email TEXT UNIQUE, reached_out TEXT, followed_up TEXT,"
        " replied_to_mail TEXT, timestamp TEXT)"
    )
    con.executemany(
        "INSERT INTO contacts VALUES (?,?,?,?,?,?,?,?,?,?)",
        [
            (
                1,
                "Ada",
                "L",
                "CTO",
                "Acme",
                "ADA@acme.com",
                "Yes",
                "No",
                "No",
                "2026-12-01 10:00:00",
            ),
            (
                2,
                "Bob",
                "M",
                None,
                "Beta",
                "bob@beta.com",
                "Yes",
                "Yes",
                "No",
                "2026-12-02 10:00:00",
            ),
            (3, "Cy", "N", None, "Corp", "cy@corp.com", "Yes", "Yes", "Yes", "2026-12-03 10:00:00"),
            (4, "Dee", "O", None, "D", "dee@d.com", "No", "No", "No", None),
            (5, "", "", None, None, None, "No", "No", "No", None),
        ],
    )
    con.commit()
    con.close()
    before = db.read_bytes()

    rep = await import_contacts(pg_engine, db, follow_up_days=[5, 10])
    assert (rep.read, rep.created, rep.skipped) == (5, 4, 1)
    assert rep.statuses == {"sent": 1, "follow_up_1": 1, "replied": 1, "new": 1}
    assert db.read_bytes() == before  # source untouched
    async with pg_engine.connect() as c:
        due = (
            await c.execute(
                text("SELECT count(*) FROM outreach WHERE next_follow_up_at IS NOT NULL")
            )
        ).scalar_one()
    assert due == 0  # no follow-ups scheduled unless asked

    rep2 = await import_contacts(pg_engine, db, follow_up_days=[5, 10])
    assert rep2.created == 0 and rep2.updated == 4  # idempotent
