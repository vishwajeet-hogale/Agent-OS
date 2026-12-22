"""Approval tokens and idempotency against a real Postgres test database."""

import pytest

from app.registry.approvals import Approvals, DbGuard
from app.registry.tools import ToolRejected

ARGS = {"to": "jane@acme.com", "subject": "Hi", "body": "Hello", "attachment_path": None}


async def _pending(svc: Approvals) -> str:
    return await svc.record(
        thread_id="t1",
        run_id="r1",
        graph="orchestrator",
        agent="outreach",
        kind="send_email",
        interrupt_id="i1",
        payload={"kind": "send_email", "tool": "coldmail.send_email", "tool_args": ARGS},
    )


async def test_token_single_use_and_bound_to_content(pg_engine):
    svc, guard = Approvals(pg_engine), DbGuard(pg_engine)
    aid = await _pending(svc)
    assert await _pending(svc) == aid  # same interrupt is recorded once
    assert await svc.count_pending() == 1
    resume = await svc.decide(aid, "approved")
    token = resume["token"]
    with pytest.raises(ToolRejected):  # different body than approved
        await guard.consume_token(token, "coldmail.send_email", {**ARGS, "body": "changed"})
    await guard.consume_token(token, "coldmail.send_email", ARGS)
    with pytest.raises(ToolRejected):  # already used
        await guard.consume_token(token, "coldmail.send_email", ARGS)
    assert await svc.count_pending() == 0


async def test_edit_binds_token_to_edited_content(pg_engine):
    svc, guard = Approvals(pg_engine), DbGuard(pg_engine)
    aid = await _pending(svc)
    edited = {**ARGS, "body": "Edited hello"}
    resume = await svc.decide(aid, "edited", edited)
    with pytest.raises(ToolRejected):
        await guard.consume_token(resume["token"], "coldmail.send_email", ARGS)
    await guard.consume_token(resume["token"], "coldmail.send_email", edited)


async def test_reject_issues_no_token(pg_engine):
    svc = Approvals(pg_engine)
    resume = await svc.decide(await _pending(svc), "rejected")
    assert resume["token"] is None
    with pytest.raises(ToolRejected):
        await DbGuard(pg_engine).consume_token(None, "coldmail.send_email", ARGS)


async def test_idempotency(pg_engine):
    g = DbGuard(pg_engine)
    assert await g.idem_begin("k1")
    assert not await g.idem_begin("k1")  # pending blocks
    await g.idem_finish("k1", True, {"id": "x"})
    assert not await g.idem_begin("k1")  # succeeded blocks
    assert await g.idem_begin("k2")
    await g.idem_finish("k2", False, None)
    assert await g.idem_begin("k2")  # failure released it
