"""Structured output: a validated Pydantic object from the model.

With JSON-schema constrained decoding (when the probe found it works) the schema is sent as
`response_format`. Otherwise the schema goes into the system prompt and the reply is parsed,
validated and retried with the validation error fed back, up to `llm.retries` times.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ValidationError

from app.llm.gateway import STRUCTURED_TAG, Gateway
from app.prompts import load_prompt

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class StructuredOutputError(Exception):
    """The model could not produce valid output; the orchestrator turns this into a question."""

    def __init__(self, schema: type[BaseModel], attempts: int, last_error: str, raw: str):
        self.schema_name = schema.__name__
        self.attempts = attempts
        self.last_error = last_error
        self.raw = raw
        super().__init__(f"{schema.__name__}: no valid output after {attempts} attempts")


async def structured(
    gateway: Gateway,
    schema: type[T],
    messages: list[BaseMessage],
    *,
    node: str,
    config: RunnableConfig | None = None,
    thinking: bool | None = None,
) -> T:
    caps = await gateway.capabilities()
    temperature = gateway.settings.llm.classify_temperature
    json_schema = schema.model_json_schema()
    extra_body = None
    if caps.structured_output == "json_schema":
        extra_body = {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": json_schema},
            }
        }
    msgs = _with_schema_instructions(messages, json_schema)
    attempts = gateway.settings.llm.retries + 1
    raw, error = "", ""
    for attempt in range(1, attempts + 1):
        result = await gateway.ainvoke(
            msgs,
            node=node,
            config=config,
            thinking=thinking,
            temperature=temperature,
            extra_body=extra_body,
            tags=(STRUCTURED_TAG,),
        )
        raw = result.content
        try:
            return schema.model_validate_json(extract_json(raw))
        except (ValidationError, ValueError) as e:
            error = _short_error(e)
            if attempt == attempts:
                break
            msgs = [
                *msgs,
                AIMessage(content=raw),
                HumanMessage(content=_RETRY.format(error=error)),
            ]
    raise StructuredOutputError(schema, attempts, error, raw)


def extract_json(text: str) -> str:
    """Pull a JSON object out of a reply: fenced block, or first '{' to last '}'."""
    if m := _FENCE.search(text):
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object found in the reply")
    candidate = text[start : end + 1]
    json.loads(candidate)  # raise ValueError early with a clear message
    return candidate


_PROMPTS = Path(__file__).parent
_RETRY = load_prompt(_PROMPTS, "structured_retry.md")


def _with_schema_instructions(messages: list[BaseMessage], json_schema: dict) -> list[BaseMessage]:
    instructions = load_prompt(_PROMPTS, "structured_instructions.md").format(
        schema=json.dumps(json_schema, separators=(",", ":"))
    )
    msgs = list(messages)
    if msgs and isinstance(msgs[0], SystemMessage) and isinstance(msgs[0].content, str):
        msgs[0] = SystemMessage(content=msgs[0].content.rstrip() + "\n\n" + instructions)
    else:
        msgs.insert(0, SystemMessage(content=instructions))
    return msgs


def _short_error(e: Exception) -> str:
    if isinstance(e, ValidationError):
        return "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in e.errors()[:5]
        )
    return str(e)[:300]
