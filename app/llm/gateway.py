"""Model gateway: the only place that talks to the LLM runtime.

Runtime is chosen by config (`llm.active` profile) and reached over its OpenAI-compatible API.
On first use the gateway probes the runtime once (cached in data/cache/) to learn:
  * how to switch Qwen thinking off (reasoning_effort / chat_template_kwargs / /no_think / none)
  * whether JSON-schema constrained decoding works
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx2
import openai
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, SystemMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.config import ROOT, LLMProfile, Settings
from app.llm.thinking import REASONING_KEY, ThinkStreamParser, split_thinking

log = logging.getLogger(__name__)

CACHE_PATH = ROOT / "data" / "cache" / "llm_capabilities.json"
STRUCTURED_TAG = "agentos:structured"
THINKING_STRATEGIES = ("reasoning_effort", "chat_template_kwargs", "no_think")

ThinkingStrategy = Literal["reasoning_effort", "chat_template_kwargs", "no_think", "none"]
StructuredStrategy = Literal["json_schema", "validate_retry"]


class ReasoningChatOpenAI(ChatOpenAI):
    """ChatOpenAI that keeps the runtime's separate reasoning field.

    Upstream ChatOpenAI drops non-OpenAI fields. Ollama sends `reasoning`, SGLang and vLLM
    send `reasoning_content`; both end up in `additional_kwargs["reasoning_content"]`.
    """

    def _convert_chunk_to_generation_chunk(
        self, chunk: dict, default_chunk_class: type, base_generation_info: dict | None
    ):
        gen = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if gen is not None:
            choices = chunk.get("choices") or chunk.get("chunk", {}).get("choices") or []
            delta = choices[0].get("delta") if choices else None
            if delta and (reasoning := _reasoning_of(delta)):
                gen.message.additional_kwargs[REASONING_KEY] = reasoning
        return gen

    def _create_chat_result(
        self, response: dict | openai.BaseModel, generation_info: dict | None = None
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        for gen, choice in zip(result.generations, data.get("choices") or [], strict=False):
            if reasoning := _reasoning_of(choice.get("message") or {}):
                gen.message.additional_kwargs[REASONING_KEY] = reasoning
        return result


def _reasoning_of(d: dict) -> str | None:
    return d.get("reasoning_content") or d.get("reasoning") or None


class Capabilities(BaseModel):
    base_url: str
    model: str
    thinking_control: ThinkingStrategy
    structured_output: StructuredStrategy
    probed_at: datetime


@dataclass
class LLMResult:
    message: AIMessage  # content has thinking stripped
    thinking: str | None
    budget_hit: bool = False
    profile: str = ""

    @property
    def content(self) -> str:
        return self.message.content if isinstance(self.message.content, str) else ""


@dataclass
class Health:
    ok: bool
    detail: str


class Gateway:
    def __init__(
        self,
        settings: Settings,
        *,
        cache_path: Path | None = CACHE_PATH,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self._cache_path = cache_path
        # One HTTP client for model calls, probes and health checks (injectable for tests).
        self._http = http_client or httpx2.AsyncClient(timeout=settings.llm.request_timeout_s)
        self._sem = asyncio.Semaphore(settings.llm.max_concurrency)
        self._caps: dict[str, Capabilities] = {}
        self._caps_lock = asyncio.Lock()
        self._models: dict[str, ReasoningChatOpenAI] = {}

    # ----- configuration -------------------------------------------------------------------

    @property
    def profile_name(self) -> str:
        return self.settings.llm.active

    def _profile(self, name: str | None = None) -> LLMProfile:
        return self.settings.llm.profiles[name or self.profile_name]

    def thinking_for(self, node: str) -> bool:
        return self.settings.thinking.for_node(node)

    def _base_model(self, profile_name: str) -> ReasoningChatOpenAI:
        if profile_name not in self._models:
            p = self._profile(profile_name)
            self._models[profile_name] = ReasoningChatOpenAI(
                model=p.model,
                base_url=p.base_url,
                api_key=p.api_key,
                temperature=self.settings.llm.temperature,
                timeout=self.settings.llm.request_timeout_s,
                max_retries=1,
                http_async_client=self._http,
                streaming=True,
                stream_usage=True,
            )
        return self._models[profile_name]

    # ----- capability probing --------------------------------------------------------------

    async def capabilities(self, profile_name: str | None = None, *, force: bool = False):
        name = profile_name or self.profile_name
        async with self._caps_lock:
            if not force and name in self._caps:
                return self._caps[name]
            p = self._profile(name)
            caps = None if force else self._load_cached(p)
            if caps is None:
                caps = await self._probe(p)
                self._store_cached(caps)
            # explicit config beats probing
            if p.thinking_control != "auto":
                caps = caps.model_copy(update={"thinking_control": p.thinking_control})
            if p.structured_output != "auto":
                caps = caps.model_copy(update={"structured_output": p.structured_output})
            self._caps[name] = caps
            return caps

    async def _probe(self, p: LLMProfile) -> Capabilities:
        thinking: ThinkingStrategy = (
            await self._probe_thinking(p) if p.thinking_control == "auto" else p.thinking_control
        )
        structured: StructuredStrategy = (
            await self._probe_structured(p, thinking)
            if p.structured_output == "auto"
            else p.structured_output
        )
        log.info("probed %s: thinking=%s structured=%s", p.model, thinking, structured)
        return Capabilities(
            base_url=p.base_url,
            model=p.model,
            thinking_control=thinking,
            structured_output=structured,
            probed_at=datetime.now(UTC),
        )

    async def _post(self, p: LLMProfile, body: dict[str, Any]) -> httpx2.Response:
        return await self._http.post(
            p.base_url.rstrip("/") + "/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {p.api_key}"},
            timeout=60,
        )

    async def _probe_thinking(self, p: LLMProfile) -> ThinkingStrategy:
        """First off-switch that yields an answer with no reasoning wins; else 'none'."""
        for strategy in THINKING_STRATEGIES:
            try:
                r = await self._post(p, _probe_body(p.model, strategy))
            except httpx2.HTTPError as e:
                log.warning("thinking probe %s failed: %s", strategy, e)
                continue
            if r.status_code == 200 and _probe_no_thinking(r.json()):
                return strategy
        return "none"

    async def _probe_structured(
        self, p: LLMProfile, thinking: ThinkingStrategy
    ) -> StructuredStrategy:
        body = _probe_body(p.model, thinking)
        body["messages"][-1]["content"] = 'Reply with JSON {"ok": true}.'
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "probe",
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                },
            },
        }
        try:
            r = await self._post(p, body)
            if r.status_code == 200:
                content = r.json()["choices"][0]["message"].get("content") or ""
                if "ok" in json.loads(split_thinking(content).content):
                    return "json_schema"
        except (httpx2.HTTPError, ValueError, KeyError, TypeError) as e:
            log.info("json_schema probe failed: %s", e)
        return "validate_retry"

    def _cache_key(self, p: LLMProfile) -> str:
        return f"{p.base_url}|{p.model}"

    def _load_cached(self, p: LLMProfile) -> Capabilities | None:
        if not self._cache_path or not self._cache_path.exists():
            return None
        try:
            data = json.loads(self._cache_path.read_text())
            raw = data.get(self._cache_key(p))
            return Capabilities.model_validate(raw) if raw else None
        except (OSError, ValueError):
            return None

    def _store_cached(self, caps: Capabilities) -> None:
        if not self._cache_path:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = json.loads(self._cache_path.read_text()) if self._cache_path.exists() else {}
        except ValueError:
            data = {}
        data[f"{caps.base_url}|{caps.model}"] = caps.model_dump(mode="json")
        self._cache_path.write_text(json.dumps(data, indent=2))

    # ----- calls ---------------------------------------------------------------------------

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        *,
        node: str,
        config: RunnableConfig | None = None,
        thinking: bool | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
        tags: tuple[str, ...] = (),
    ) -> LLMResult:
        """Call the model with per-node thinking control; tokens stream through LangGraph."""
        want = self.thinking_for(node) if thinking is None else thinking
        async with self._sem:
            try:
                return await self._call(
                    self.profile_name, messages, want, config, temperature, extra_body, tags
                )
            except (openai.APIConnectionError, openai.APITimeoutError):
                fb = self.settings.llm.fallback
                if not fb:
                    raise
                log.warning("primary model unreachable, using fallback profile %s", fb)
                return await self._call(fb, messages, want, config, temperature, extra_body, tags)

    async def _call(self, profile_name, messages, want, config, temperature, extra_body, tags):
        result = await self._stream_once(
            profile_name, messages, want, config, temperature, extra_body, tags
        )
        if result.budget_hit:
            budget = self.settings.thinking.max_thinking_tokens
            emit_custom(
                {
                    "type": "progress",
                    "message": f"thinking passed {budget} tokens; answering without thinking",
                }
            )
            result = await self._stream_once(
                profile_name, messages, False, config, temperature, extra_body, tags
            )
        return result

    async def _stream_once(
        self, profile_name, messages, want, config, temperature, extra_body, tags
    ) -> LLMResult:
        caps = await self.capabilities(profile_name)
        body, no_think = thinking_request(caps.thinking_control, want)
        body.update(extra_body or {})
        msgs = _with_no_think(messages) if no_think else list(messages)
        model = self._base_model(profile_name).bind(
            temperature=self.settings.llm.temperature if temperature is None else temperature,
            extra_body=body or None,
        )
        if tags:
            model = model.with_config(tags=list(tags))
        # The budget only applies when we can actually turn thinking off on retry.
        budget = self.settings.thinking.max_thinking_tokens
        enforce = want and budget > 0 and caps.thinking_control != "none"
        parser = ThinkStreamParser()
        thought = 0
        agg: AIMessageChunk | None = None
        budget_hit = False
        async with aclosing(model.astream(msgs, config=config)) as stream:
            async for chunk in stream:
                agg = chunk if agg is None else agg + chunk
                if not enforce:
                    continue
                if chunk.additional_kwargs.get(REASONING_KEY):
                    thought += 1
                if isinstance(chunk.content, str) and chunk.content:
                    thought += sum(
                        1 for kind, _ in parser.feed(chunk.content) if kind == "thinking"
                    )
                if thought > budget:
                    budget_hit = True
                    break
        return _finish(agg, budget_hit, profile_name)

    async def healthy(self, profile_name: str | None = None) -> Health:
        p = self._profile(profile_name)
        try:
            r = await self._http.get(
                p.base_url.rstrip("/") + "/models",
                headers={"Authorization": f"Bearer {p.api_key}"},
                timeout=5,
            )
        except httpx2.HTTPError as e:
            return Health(False, f"{p.base_url} unreachable: {e.__class__.__name__}")
        if r.status_code != 200:
            return Health(False, f"{p.base_url}/models returned HTTP {r.status_code}")
        ids = [m.get("id") for m in r.json().get("data", [])]
        if p.model not in ids:
            return Health(False, f"model {p.model!r} not served; available: {ids}")
        return Health(True, f"{p.model} @ {p.base_url}")

    async def aclose(self) -> None:
        await self._http.aclose()


def thinking_request(strategy: ThinkingStrategy, enabled: bool) -> tuple[dict[str, Any], bool]:
    """Request-body fields for the thinking switch, and whether to append /no_think."""
    if strategy == "reasoning_effort":
        return ({} if enabled else {"reasoning_effort": "none"}), False
    if strategy == "chat_template_kwargs":
        return {"chat_template_kwargs": {"enable_thinking": enabled}}, False
    if strategy == "no_think":
        return {}, not enabled
    return {}, False


def _with_no_think(messages: list[BaseMessage]) -> list[BaseMessage]:
    msgs = list(messages)
    if msgs and isinstance(msgs[0], SystemMessage) and isinstance(msgs[0].content, str):
        msgs[0] = SystemMessage(content=msgs[0].content.rstrip() + "\n/no_think")
    else:
        msgs.insert(0, SystemMessage(content="/no_think"))
    return msgs


def _probe_body(model: str, strategy: str) -> dict[str, Any]:
    body, no_think = thinking_request(strategy, False)  # type: ignore[arg-type]
    system = "Reply with exactly: OK" + ("\n/no_think" if no_think else "")
    return {
        "model": model,
        "max_tokens": 48,
        "temperature": 0,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": "Ping"}],
        **body,
    }


def _probe_no_thinking(data: dict) -> bool:
    try:
        msg = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return False
    split = split_thinking(msg.get("content") or "", _reasoning_of(msg))
    return split.thinking is None and bool(split.content)


def _finish(agg: AIMessageChunk | None, budget_hit: bool, profile: str) -> LLMResult:
    if agg is None:
        return LLMResult(AIMessage(content=""), None, budget_hit, profile)
    content = agg.content if isinstance(agg.content, str) else ""
    extra = dict(agg.additional_kwargs)
    split = split_thinking(content, extra.pop(REASONING_KEY, None))
    message = AIMessage(
        content=split.content,
        id=agg.id,
        additional_kwargs=extra,
        tool_calls=agg.tool_calls,
        usage_metadata=agg.usage_metadata,
        response_metadata=agg.response_metadata,
    )
    return LLMResult(message, split.thinking, budget_hit, profile)


def emit_custom(payload: dict[str, Any]) -> None:
    """Send a custom event to the LangGraph stream if we are inside a graph run."""
    try:
        from langgraph.config import get_stream_writer

        get_stream_writer()(payload)
    except Exception:  # outside a graph run there is no writer
        log.debug("no stream writer for %s", payload.get("type"))


_gateway: Gateway | None = None


def get_gateway(settings: Settings | None = None) -> Gateway:
    global _gateway
    if _gateway is None:
        from app.config import get_settings

        _gateway = Gateway(settings or get_settings())
    return _gateway
