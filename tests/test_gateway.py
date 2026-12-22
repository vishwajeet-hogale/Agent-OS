from langchain_core.messages import HumanMessage, SystemMessage

from tests.conftest import chunk, json_reply, sse, stream_reply

MSGS = [SystemMessage(content="be brief"), HumanMessage(content="17*3?")]


async def test_thinking_on_separate_field(fake_llm, gateway_factory):
    fake_llm.handler = lambda body: stream_reply("51", reasoning="multiply")
    gw = gateway_factory()
    res = await gw.ainvoke(MSGS, node="chat")
    assert res.thinking == "multiply"
    assert res.content == "51"
    assert "reasoning_effort" not in fake_llm.requests[0]


async def test_sglang_reasoning_content_field(fake_llm, gateway_factory):
    fake_llm.handler = lambda body: stream_reply("ok", reasoning="hm", field="reasoning_content")
    res = await gateway_factory().ainvoke(MSGS, node="chat")
    assert res.thinking == "hm"
    assert res.content == "ok"


async def test_thinking_off_reasoning_effort(fake_llm, gateway_factory):
    fake_llm.handler = lambda body: stream_reply("51")
    res = await gateway_factory().ainvoke(MSGS, node="router")
    assert fake_llm.requests[0]["reasoning_effort"] == "none"
    assert res.thinking is None


async def test_master_switch_disables_thinking(fake_llm, gateway_factory):
    gw = gateway_factory()
    gw.settings.thinking.enabled = False
    await gw.ainvoke(MSGS, node="chat")
    assert fake_llm.requests[0]["reasoning_effort"] == "none"


async def test_chat_template_kwargs_strategy(fake_llm, gateway_factory):
    gw = gateway_factory(thinking_control="chat_template_kwargs")
    await gw.ainvoke(MSGS, node="router")
    await gw.ainvoke(MSGS, node="chat")
    assert fake_llm.requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert fake_llm.requests[1]["chat_template_kwargs"] == {"enable_thinking": True}


async def test_no_think_strategy_appends_to_system(fake_llm, gateway_factory):
    gw = gateway_factory(thinking_control="no_think")
    await gw.ainvoke(MSGS, node="router")
    system = fake_llm.requests[0]["messages"][0]
    assert system["role"] == "system"
    assert system["content"].endswith("/no_think")


async def test_inline_think_tags_stripped(fake_llm, gateway_factory):
    fake_llm.handler = lambda body: stream_reply("<think>add</think>\n\nThe answer is 51")
    res = await gateway_factory().ainvoke(MSGS, node="chat")
    assert res.thinking == "add"
    assert res.content == "The answer is 51"


async def test_empty_think_block_dropped(fake_llm, gateway_factory):
    fake_llm.handler = lambda body: stream_reply("<think>\n\n</think>\n\nHi")
    res = await gateway_factory().ainvoke(MSGS, node="chat")
    assert res.thinking is None
    assert res.content == "Hi"


async def test_thinking_budget_retries_without_thinking(fake_llm, gateway_factory):
    def handler(body):
        if body.get("reasoning_effort") == "none":
            return stream_reply("51")
        return stream_reply("never reached", reasoning="x" * 50)

    fake_llm.handler = handler
    res = await gateway_factory(max_thinking_tokens=10).ainvoke(MSGS, node="chat")
    assert res.content == "51"
    assert len(fake_llm.requests) == 2
    assert fake_llm.requests[1]["reasoning_effort"] == "none"


async def test_probe_picks_first_working_switch(fake_llm, gateway_factory):
    def handler(body):
        if "response_format" in body:
            return (500, {"message": "Grammar accept_token failed"})
        if body.get("chat_template_kwargs") == {"enable_thinking": False}:
            return json_reply({"content": "OK"})
        return json_reply({"content": "", "reasoning_content": "thinking anyway"})

    fake_llm.handler = handler
    gw = gateway_factory(thinking_control="auto", structured_output="auto")
    caps = await gw.capabilities()
    assert caps.thinking_control == "chat_template_kwargs"
    assert caps.structured_output == "validate_retry"


async def test_probe_detects_json_schema(fake_llm, gateway_factory):
    def handler(body):
        if "response_format" in body:
            return json_reply({"content": '{"ok": true}'})
        return json_reply({"content": "OK"})

    fake_llm.handler = handler
    caps = await gateway_factory(thinking_control="auto", structured_output="auto").capabilities()
    assert caps.thinking_control == "reasoning_effort"
    assert caps.structured_output == "json_schema"


async def test_probe_inline_think_means_switch_failed(fake_llm, gateway_factory):
    fake_llm.handler = lambda body: json_reply({"content": "<think>I should say OK"})
    caps = await gateway_factory(thinking_control="auto").capabilities()
    assert caps.thinking_control == "none"


async def test_healthy(fake_llm, gateway_factory):
    gw = gateway_factory()
    assert (await gw.healthy()).ok
    fake_llm.models = ["other"]
    h = await gw.healthy()
    assert not h.ok and "not served" in h.detail


async def test_usage_is_kept(fake_llm, gateway_factory):
    usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    fake_llm.handler = lambda body: sse(
        [
            chunk({"role": "assistant", "content": "hi"}),
            chunk({}, "stop"),
            {
                "id": "cmpl-1",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "m",
                "choices": [],
                "usage": usage,
            },
        ]
    )
    res = await gateway_factory().ainvoke(MSGS, node="router")
    assert res.message.usage_metadata["total_tokens"] == 7
