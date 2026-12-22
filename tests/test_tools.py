import pytest

from app.registry.tools import REGISTRY, ToolBox, ToolRejected, ToolSpec, add_tool


class MemGuard:
    def __init__(self):
        self.tokens = {"good"}
        self.idem: dict[str, str] = {}

    async def consume_token(self, token, tool, args):
        if token not in self.tokens:
            raise ToolRejected("bad token")
        self.tokens.remove(token)

    async def idem_begin(self, key):
        if key in self.idem:
            return False
        self.idem[key] = "pending"
        return True

    async def idem_finish(self, key, ok, result):
        if ok:
            self.idem[key] = "succeeded"
        else:
            self.idem.pop(key, None)


calls: list[dict] = []


async def _send(to: str, body: str) -> dict:
    calls.append({"to": to})
    return {"id": "m1"}


async def _boom(x: int) -> None:
    raise RuntimeError("fail")


async def _write(path: str) -> str:
    return path


@pytest.fixture(autouse=True)
def tools():
    add_tool(
        ToolSpec(
            "t.send",
            "send",
            "external",
            _send,
            idempotency_key=lambda a: f"send:{a['to']}",
            redact_args=("body",),
        )
    )
    add_tool(ToolSpec("t.flaky", "flaky", "external", _boom, idempotency_key=lambda a: "flaky"))
    add_tool(ToolSpec("t.write", "write", "write", _write, path_args=("path",)))
    calls.clear()
    yield
    for n in ("t.send", "t.flaky", "t.write"):
        REGISTRY.pop(n, None)


def box(guard=None, tmp=None):
    return ToolBox(
        "agent", ["t.send", "t.flaky", "t.write"], allowlist=[tmp] if tmp else [], guard=guard
    )


async def test_tool_not_in_manifest_rejected():
    with pytest.raises(ToolRejected, match="not allowed"):
        await ToolBox("agent", [], allowlist=[]).call("t.send", {"to": "a", "body": "b"})


async def test_external_needs_token():
    g = MemGuard()
    with pytest.raises(ToolRejected):
        await box(g).call("t.send", {"to": "a", "body": "b"})
    with pytest.raises(ToolRejected):
        await box(g).call("t.send", {"to": "a", "body": "b"}, approval_token="forged")
    assert calls == []


async def test_token_is_single_use_and_idempotency_blocks_repeat():
    g = MemGuard()
    assert await box(g).call("t.send", {"to": "a", "body": "b"}, approval_token="good") == {
        "id": "m1"
    }
    g.tokens.add("good2")
    with pytest.raises(ToolRejected, match="already done"):
        await box(g).call("t.send", {"to": "a", "body": "b"}, approval_token="good2")
    assert len(calls) == 1


async def test_failed_call_releases_idempotency_key():
    g = MemGuard()
    g.tokens.add("t2")
    with pytest.raises(RuntimeError):
        await box(g).call("t.flaky", {"x": 1}, approval_token="good")
    assert "flaky" not in g.idem


async def test_write_outside_allowlist_rejected(tmp_path):
    inside = tmp_path / "ok.txt"
    assert await box(tmp=tmp_path).call("t.write", {"path": str(inside)}) == str(inside)
    with pytest.raises(ToolRejected, match="allowlist"):
        await box(tmp=tmp_path).call("t.write", {"path": str(tmp_path / ".." / "escape.txt")})
