from typing import Literal

import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from app.llm.structured import StructuredOutputError, extract_json, structured
from tests.conftest import stream_reply


class Label(BaseModel):
    label: Literal["interested", "rejection", "out_of_office", "other"]
    confidence: float


MSGS = [HumanMessage(content="Classify: we went with another candidate")]


async def test_invalid_then_valid_on_retry(fake_llm, gateway_factory):
    replies = iter(["not json at all", '{"label": "rejection", "confidence": 0.9}'])
    fake_llm.handler = lambda body: stream_reply(next(replies))
    out = await structured(gateway_factory(), Label, MSGS, node="router")
    assert out == Label(label="rejection", confidence=0.9)
    assert len(fake_llm.requests) == 2
    retry_msg = fake_llm.requests[1]["messages"][-1]["content"]
    assert "not valid" in retry_msg


async def test_schema_violation_fed_back(fake_llm, gateway_factory):
    replies = iter(['{"label": "maybe", "confidence": 1}', '{"label": "other", "confidence": 0.2}'])
    fake_llm.handler = lambda body: stream_reply(next(replies))
    out = await structured(gateway_factory(), Label, MSGS, node="router")
    assert out.label == "other"
    assert "label" in fake_llm.requests[1]["messages"][-1]["content"]


async def test_gives_up_with_typed_error(fake_llm, gateway_factory):
    fake_llm.handler = lambda body: stream_reply("nope")
    with pytest.raises(StructuredOutputError) as exc:
        await structured(gateway_factory(), Label, MSGS, node="router")
    assert exc.value.attempts == 3
    assert exc.value.schema_name == "Label"
    assert len(fake_llm.requests) == 3


async def test_schema_in_system_prompt_and_low_temperature(fake_llm, gateway_factory):
    fake_llm.handler = lambda body: stream_reply('{"label": "other", "confidence": 0}')
    await structured(gateway_factory(), Label, MSGS, node="router")
    req = fake_llm.requests[0]
    assert req["messages"][0]["role"] == "system"
    assert '"confidence"' in req["messages"][0]["content"]
    assert req["temperature"] == 0.0
    assert "response_format" not in req


async def test_json_schema_mode_sends_response_format(fake_llm, gateway_factory):
    fake_llm.handler = lambda body: stream_reply('{"label": "other", "confidence": 0}')
    await structured(gateway_factory(structured_output="json_schema"), Label, MSGS, node="router")
    rf = fake_llm.requests[0]["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "Label"


async def test_thinking_stripped_before_parsing(fake_llm, gateway_factory):
    fake_llm.handler = lambda body: stream_reply(
        '<think>hmm</think>{"label": "interested", "confidence": 1}'
    )
    out = await structured(gateway_factory(), Label, MSGS, node="router")
    assert out.label == "interested"


def test_extract_json_fenced():
    assert extract_json('Sure:\n```json\n{"a": 1}\n```') == '{"a": 1}'


def test_extract_json_missing():
    with pytest.raises(ValueError):
        extract_json("no braces here")
