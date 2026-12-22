"""Talk to my data: read-only SQL freely, writes only with my approval.

Enforcement is by Postgres itself, not by parsing alone:
* every statement runs inside a transaction that first does `SET LOCAL ROLE` to a NOLOGIN role:
  `agentos_reader` may only SELECT from READABLE tables; `agentos_writer` may also
  INSERT/UPDATE/DELETE the WRITABLE tables. Superuser-only functions (pg_read_file, ...) fail
  under these roles;
* reads also run `SET TRANSACTION READ ONLY` and a statement timeout;
* a single statement only; reads must start with SELECT/WITH, writes with INSERT/UPDATE/DELETE
  (or WITH); `set_config` and similar escapes are refused before execution;
* `db.preview` runs a write in a transaction that is always rolled back (with RETURNING *),
  so the approval card can show how many rows change and how they will look;
* `db.execute` needs a one-time approval token bound to the exact SQL.

Approvals, idempotency, LangGraph checkpoints and Alembic's table are never readable or
writable here: they are the safety machinery.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import text

from app.registry.tools import ToolError, register_tool
from app.tools.deps import engine

log = logging.getLogger(__name__)

READABLE = (
    "contacts",
    "outreach",
    "interviews",
    "chat_memory",
    "runs",
    "resume_docs",
    "resume_chunks",
)
WRITABLE = ("contacts", "outreach", "interviews", "chat_memory")
HIDDEN_COLUMNS = {"embedding", "tsv"}  # vectors and tsvectors are noise in results
READER, WRITER = "agentos_reader", "agentos_writer"
TIMEOUT_MS = 5000
MAX_CELL = 300
FORBIDDEN = re.compile(
    r"\b(set_config|current_setting|dblink\w*|pg_read\w*|pg_ls_\w+|pg_stat_file|lo_\w+|"
    r"pg_terminate_backend|pg_cancel_backend|pg_reload_conf|pg_sleep\w*|copy|grant|revoke|"
    r"vacuum|analyze|truncate|drop|alter|create|comment|reindex|cluster|listen|notify|"
    r"lock|prepare|execute|deallocate|discard|reset|do)\b",
    re.I,
)


class SqlRejected(ToolError):
    pass


def clean_sql(sql: str) -> str:
    """Strip comments and one trailing semicolon; refuse several statements."""
    s = re.sub(r"--[^\n]*", " ", sql or "")
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S).strip()
    s = s.rstrip().removesuffix(";").strip()
    if not s:
        raise SqlRejected("empty SQL")
    if ";" in _strip_literals(s):
        raise SqlRejected("only one statement at a time")
    return s


def _strip_literals(s: str) -> str:
    return re.sub(r"'(?:[^']|'')*'", "''", s)


def check_sql(sql: str, kind: str) -> str:
    """Validate a statement for `read` or `write`; returns the cleaned SQL."""
    s = clean_sql(sql)
    bare = _strip_literals(s)
    first = bare.split(None, 1)[0].lower()
    if kind == "read":
        if first not in ("select", "with", "table", "values"):
            raise SqlRejected("reads must be a single SELECT (or WITH ... SELECT)")
        if re.search(r"\b(insert|update|delete|merge)\b", bare, re.I):
            raise SqlRejected("a read cannot modify data; ask for a change instead")
    elif kind == "write":
        if first not in ("insert", "update", "delete", "with"):
            raise SqlRejected("writes must be a single INSERT, UPDATE or DELETE")
        if first == "with" and not re.search(r"\b(insert|update|delete)\b", bare, re.I):
            raise SqlRejected("this is a read; use db.query")
        tables = {t.lower() for t in re.findall(r"\b(?:into|update|from)\s+([\w.\"]+)", bare, re.I)}
        bad = {t.strip('"').split(".")[-1] for t in tables} - set(READABLE)
        if bad:
            raise SqlRejected(f"cannot touch {sorted(bad)}; writable tables: {', '.join(WRITABLE)}")
    else:
        raise ValueError(kind)
    if m := FORBIDDEN.search(bare):
        raise SqlRejected(f"{m.group(1)!r} is not allowed here")
    return s


def writes_everything(sql: str) -> bool:
    bare = _strip_literals(sql).lower()
    return bool(re.match(r"\s*(update|delete)\b", bare)) and " where " not in f" {bare} "


async def ensure_roles(conn) -> None:
    """Create the two NOLOGIN roles (cluster-wide) and grant them, if anything is missing.

    A cheap privilege check runs every time, so recreated tables get their grants back."""
    existing = set(
        (
            await conn.execute(text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'"))
        ).scalars()
    )
    readable = [t for t in READABLE if t in existing]
    writable = [t for t in WRITABLE if t in existing]
    ok = (
        (
            await conn.execute(
                text(
                    "SELECT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :r) "
                    "AND EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :w) "
                    "AND coalesce(bool_and(has_table_privilege(:r, t, 'SELECT')), true) "
                    "AND coalesce(bool_and(has_table_privilege(:w, t, 'SELECT')), true) "
                    "FROM unnest(CAST(:readable AS text[])) t"
                ),
                {"r": READER, "w": WRITER, "readable": readable},
            )
        ).scalar_one()
        if readable
        else False
    )
    if ok and writable:
        ok = (
            await conn.execute(
                text(
                    "SELECT bool_and(has_table_privilege(:w, t, 'INSERT,UPDATE,DELETE')) "
                    "FROM unnest(CAST(:writable AS text[])) t"
                ),
                {"w": WRITER, "writable": writable},
            )
        ).scalar_one()
    if ok:
        return
    await conn.execute(
        text(
            f"""DO $$ BEGIN
              IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{READER}') THEN
                CREATE ROLE {READER} NOLOGIN; END IF;
              IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{WRITER}') THEN
                CREATE ROLE {WRITER} NOLOGIN; END IF;
            EXCEPTION WHEN duplicate_object OR unique_violation THEN NULL; END $$"""
        )
    )
    await conn.execute(text(f"GRANT USAGE ON SCHEMA public TO {READER}, {WRITER}"))
    await conn.execute(text(f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {READER}, {WRITER}"))
    if readable:
        await conn.execute(text(f"GRANT SELECT ON {', '.join(readable)} TO {READER}, {WRITER}"))
    if writable:
        await conn.execute(
            text(f"GRANT INSERT, UPDATE, DELETE ON {', '.join(writable)} TO {WRITER}")
        )
        await conn.execute(
            text(f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {WRITER}")
        )


def _cell(v: Any) -> Any:
    if isinstance(v, datetime | date):
        return v.isoformat()
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, str) and len(v) > MAX_CELL:
        return v[:MAX_CELL] + "…"
    if isinstance(v, dict | list):
        s = str(v)
        return v if len(s) <= MAX_CELL else s[:MAX_CELL] + "…"
    return v


def _rows(result, limit: int) -> tuple[list[str], list[dict[str, Any]], bool]:
    cols = [c for c in result.keys() if c not in HIDDEN_COLUMNS]  # noqa: SIM118 (a Result)
    out, more = [], False
    for i, r in enumerate(result):
        if i >= limit:
            more = True
            break
        m = r._mapping
        out.append({c: _cell(m[c]) for c in cols})
    return cols, out, more


async def _begin(conn, role: str, read_only: bool) -> None:
    await ensure_roles(conn)
    if read_only:
        await conn.execute(text("SET TRANSACTION READ ONLY"))
    await conn.execute(text(f"SET LOCAL statement_timeout = {TIMEOUT_MS}"))
    await conn.execute(text(f"SET LOCAL ROLE {role}"))


def _db_error(e: Exception) -> ToolError:
    orig = getattr(e, "orig", None)
    msg = str(orig or e).strip().splitlines()[0]
    if "permission denied" in msg:
        msg += " (only these tables are allowed: " + ", ".join(READABLE) + ")"
    return ToolError(f"database said: {msg}")


@register_tool(
    "db.schema",
    "Tables I can query (columns, types, row counts) and which ones may be changed",
    "read",
)
async def schema() -> list[dict[str, Any]]:
    async with engine().connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT table_name, column_name, data_type, udt_name FROM "
                    "information_schema.columns WHERE table_schema = 'public' "
                    "AND table_name = ANY(:t) ORDER BY table_name, ordinal_position"
                ),
                {"t": list(READABLE)},
            )
        ).all()
        counts = {}
        for t in {r.table_name for r in rows}:
            counts[t] = (await conn.execute(text(f"SELECT count(*) FROM {t}"))).scalar_one()
    tables: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r.column_name in HIDDEN_COLUMNS:
            continue
        typ = r.udt_name if r.data_type == "USER-DEFINED" else r.data_type
        t = tables.setdefault(
            r.table_name,
            {
                "table": r.table_name,
                "rows": counts.get(r.table_name, 0),
                "writable": r.table_name in WRITABLE,
                "columns": [],
            },
        )
        t["columns"].append(f"{r.column_name} {typ}")
    return [tables[t] for t in READABLE if t in tables]


@register_tool("db.query", "Run one read-only SQL SELECT over my data (max 200 rows)", "read")
async def query(sql: str, limit: int = 50) -> dict[str, Any]:
    s = check_sql(sql, "read")
    limit = max(1, min(limit, 200))
    async with engine().connect() as conn:
        try:
            async with conn.begin():
                await _begin(conn, READER, read_only=True)
                res = await conn.execute(text(s))
                cols, rows, more = _rows(res, limit)
        except ToolError:
            raise
        except Exception as e:
            raise _db_error(e) from e
    return {"sql": s, "columns": cols, "rows": rows, "truncated": more}


@register_tool(
    "db.preview",
    "Dry-run an INSERT/UPDATE/DELETE: how many rows it would change and how they would look "
    "(always rolled back)",
    "read",
)
async def preview(sql: str, sample: int = 5) -> dict[str, Any]:
    s = check_sql(sql, "write")
    run = s if re.search(r"\breturning\b", _strip_literals(s), re.I) else f"{s} RETURNING *"
    async with engine().connect() as conn:
        tx = await conn.begin()
        try:
            await _begin(conn, WRITER, read_only=False)
            res = await conn.execute(text(run))
            cols = [c for c in res.keys() if c not in HIDDEN_COLUMNS]  # noqa: SIM118
            returned = res.fetchall()
            count = len(returned)  # rowcount is unreliable with RETURNING
            rows = [{c: _cell(r._mapping[c]) for c in cols} for r in returned[:sample]]
        except ToolError:
            raise
        except Exception as e:
            raise _db_error(e) from e
        finally:
            await tx.rollback()  # a preview never changes anything
    return {
        "sql": s,
        "affected": count,
        "columns": cols,
        "sample": rows,
        "all_rows": writes_everything(s),
    }


@register_tool(
    "db.execute",
    "Run one approved INSERT/UPDATE/DELETE on contacts, outreach, interviews or chat_memory",
    "write",
    requires_approval=True,
)
async def execute(sql: str) -> dict[str, Any]:
    s = check_sql(sql, "write")
    async with engine().connect() as conn:
        try:
            async with conn.begin():
                await _begin(conn, WRITER, read_only=False)
                res = await conn.execute(text(s))
                count = res.rowcount
        except ToolError:
            raise
        except Exception as e:
            raise _db_error(e) from e
    log.info("db.execute changed %s row(s)", count)
    return {"sql": s, "affected": count}
