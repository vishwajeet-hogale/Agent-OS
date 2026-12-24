"""Orchestrator nodes: intent, slot filling, asking, planning, dispatch and aggregation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphBubbleUp
from langgraph.types import Send, interrupt
from pydantic import BaseModel, Field, ValidationError, create_model

from app.config import Settings
from app.llm.gateway import Gateway, emit_custom
from app.llm.structured import StructuredOutputError, structured
from app.orchestrator.state import OrchestratorState
from app.prompts import load_prompt
from app.registry.agents import AgentRegistry, AgentSpec

FALLBACK_INTENT = "general_chat"
PATH_RE = re.compile(r"(?:~|/)[^\s'\"]+\.[A-Za-z0-9]{1,5}|[A-Za-z]:\\[^\s'\"]+\.[A-Za-z0-9]{1,5}")
BARE_FILE_RE = re.compile(r"(?<![\w/~.-])[\w][\w.-]*\.[A-Za-z0-9]{2,4}\b")  # jane-doe.pdf
LONG_TEXT = 200  # a message this long can itself be the payload (e.g. a pasted JD)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


class IntentScore(BaseModel):
    intent: str
    confidence: float = Field(ge=0, le=1)


class IntentDecision(BaseModel):
    intents: list[IntentScore]


def last_human(state: OrchestratorState) -> str:
    for m in reversed(state.get("messages") or []):
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else ""
    return ""


def find_paths(text: str, exts: list[str] | None = None) -> list[str]:
    """Paths in a message. With `exts`, bare file names (jane-doe.pdf) count too; the agent
    resolves them (outreach looks in paths.linkedin_pdfs)."""
    out = []
    for m in PATH_RE.findall(text or ""):
        p = m.rstrip(".,);:")
        if exts and Path(p).suffix.lower() not in exts:
            continue
        out.append(p)
    if exts and not out:
        for m in BARE_FILE_RE.findall(text or ""):
            if Path(m).suffix.lower() in exts and "@" not in m:
                out.append(m)
    return out


class Nodes:
    def __init__(self, settings: Settings, gateway: Gateway, registry: AgentRegistry) -> None:
        self.settings = settings
        self.gateway = gateway
        self.registry = registry

    # ----- turn setup ----------------------------------------------------------------------

    async def start(self, state: OrchestratorState) -> dict:
        """New human message: reset everything that belongs to the previous turn."""
        return {
            "request": last_human(state),
            "answers": [],
            "intents": [],
            "confirm": None,
            "slots": {},
            "missing": {},
            "plan": [],
            "results": None,
            "errors": None,
            "ask_rounds": 0,
            "final": "",
        }

    # ----- intent --------------------------------------------------------------------------

    async def classify_intent(self, state: OrchestratorState, config: RunnableConfig) -> dict:
        request = state["request"]
        catalog = self.registry.intent_catalog()
        known = {c["intent"]: c["agent"] for c in catalog}
        scores: dict[str, float] = {}
        lines = []
        for c in catalog:
            ex = "; ".join(c["examples"][:2])
            lines.append(f"- {c['intent']}: {c['description']}" + (f" (e.g. {ex})" if ex else ""))
        context = recent_context(state.get("recent") or {})
        msgs = [
            SystemMessage(
                content=load_prompt(__file__, "intent.md").format(catalog="\n".join(lines))
            ),
            HumanMessage(content=f"{context}\n\nMy message: {request}" if context else request),
        ]
        try:
            decision = await structured(
                self.gateway, IntentDecision, msgs, node="intent", config=config
            )
            for s in decision.intents:
                if s.intent in known:
                    scores[s.intent] = max(scores.get(s.intent, 0.0), s.confidence)
        except StructuredOutputError:
            pass  # keyword hints and the fallback below still apply
        o = self.settings.orchestrator
        model_found_task = any(
            c >= o.intent_threshold for i, c in scores.items() if i != FALLBACK_INTENT
        )
        if not model_found_task:  # keywords rescue a miss; they never add a second intent
            low = request.lower()
            for spec in self.registry.chat_agents():
                if any(k.lower() in low for k in spec.manifest.keywords) or any(
                    re.search(p, request, re.I) for p in spec.manifest.patterns
                ):
                    for intent in spec.manifest.intents:
                        scores[intent] = max(scores.get(intent, 0.0), 0.6)
        task = {i: c for i, c in scores.items() if i != FALLBACK_INTENT}
        accepted = {i: c for i, c in task.items() if c >= o.intent_threshold}
        if accepted:
            return {"intents": self._intents(accepted, known)}
        if task:
            best, conf = max(task.items(), key=lambda kv: kv[1])
            if conf >= o.confirm_threshold:
                return {"confirm": {"intent": best, "agent": known[best], "confidence": conf}}
        return {"intents": self._intents({FALLBACK_INTENT: 1.0}, known)}

    def _intents(self, scores: dict[str, float], known: dict[str, str]) -> list[dict]:
        items = sorted(scores.items(), key=lambda kv: -kv[1])
        return [{"intent": i, "agent": known[i], "confidence": round(c, 2)} for i, c in items]

    async def confirm_intent(self, state: OrchestratorState) -> dict:
        c = state["confirm"] or {}
        spec = self.registry.get(c["agent"])
        answer = interrupt(
            {
                "kind": "question",
                "question": f"Do you want me to: {spec.manifest.description.lower()}? (yes/no)",
            }
        )
        yes = str(answer).strip().lower() in {"y", "yes", "yeah", "yep", "sure", "ok", "please"}
        chosen = c["intent"] if yes else FALLBACK_INTENT
        known = {i["intent"]: i["agent"] for i in self.registry.intent_catalog()}
        return {"confirm": None, "intents": self._intents({chosen: 1.0}, known)}

    # ----- slots ---------------------------------------------------------------------------

    async def check_requirements(self, state: OrchestratorState, config: RunnableConfig) -> dict:
        slots = {k: dict(v) for k, v in (state.get("slots") or {}).items()}
        missing: dict[str, list[dict[str, str]]] = {}
        planned_agents = {i["agent"] for i in state.get("intents") or []}
        texts = [state.get("request", ""), *(state.get("answers") or [])]
        for item in state.get("intents") or []:
            spec = self.registry.get(item["agent"])
            current = slots.setdefault(item["intent"], {})
            from_upstream = {
                field
                for up, mapping in spec.manifest.depends_on.items()
                if up in planned_agents
                for field in mapping
            }
            text_fields: dict[str, Any] = {}
            for name, f in spec.input_model.model_fields.items():
                if current.get(name) not in (None, "", []):
                    continue
                extra = f.json_schema_extra if isinstance(f.json_schema_extra, dict) else {}
                kind = extra.get("slot", "text")
                value = self._fill(kind, extra, state, texts)
                if value is not None:
                    current[name] = value
                elif kind == "text" and name not in from_upstream:
                    text_fields[name] = f
            if text_fields:
                current.update(await self._extract(text_fields, texts, config))
            self._carry_over(spec, current, state.get("recent") or {})
            gaps = self._validate(spec, current, from_upstream)
            if gaps:
                missing[item["intent"]] = gaps
        return {"slots": slots, "missing": missing}

    def _carry_over(self, spec: AgentSpec, current: dict, recent: dict) -> None:
        """'follow up now' names nobody: use the person the last outreach in this chat was
        about. Only when this turn gives no person of its own."""
        fields = spec.input_model.model_fields
        last = last_person(recent)
        if "contact_id" not in fields or not last.get("contact_id"):
            return
        if is_reference(current.get("contact")):  # "her", or my whole sentence copied
            current.pop("contact")
        if any(current.get(k) for k in ("contact_id", "contact", "email", "profile", "batch")):
            return  # this turn names its own person, or a company's people
        current["contact_id"] = last["contact_id"]

    def _fill(self, kind: str, extra: dict, state: OrchestratorState, texts: list[str]) -> Any:
        if kind == "pattern":  # a yes/no read from my words by regex, e.g. "now"
            rx = re.compile(extra.get("pattern", r"(?!)"), re.I)
            return True if any(rx.search(t) for t in texts if t) else None
        if kind == "last_message":
            return state.get("request") or None
        if kind == "history":
            msgs = (state.get("messages") or [])[:-1]
            return [
                {
                    "role": "user" if isinstance(m, HumanMessage) else "assistant",
                    "content": m.content,
                }
                for m in msgs
                if isinstance(m, HumanMessage | AIMessage) and isinstance(m.content, str)
            ][-10:]
        if kind in ("path", "path_or_text"):
            for t in reversed(texts):
                if paths := find_paths(t, extra.get("exts")):
                    return paths[0]
            if kind == "path_or_text":
                for t in reversed(texts):
                    if len(t) >= LONG_TEXT:
                        return t
            return None
        if kind == "email":  # regex only: a model must never invent an address
            for t in reversed(texts):
                if m := EMAIL_RE.search(t):
                    return m.group(0).lower()
            return None
        if kind == "none":  # filled by upstream agents or callers, never from the chat
            return None
        if kind.startswith("config:"):
            obj: Any = self.settings
            for part in kind.removeprefix("config:").split("."):
                obj = getattr(obj, part, None)
            return str(obj) if obj is not None else None
        return None

    async def _extract(self, fields: dict[str, Any], texts: list[str], config) -> dict[str, Any]:
        model = create_model(  # type: ignore[call-overload]
            "Extracted",
            **{
                n: (str | None, Field(None, description=f.description or n))
                for n, f in fields.items()
            },
        )
        listing = "\n".join(f"- {n}: {f.description or n}" for n, f in fields.items())
        msgs = [
            SystemMessage(content=load_prompt(__file__, "extract.md").format(fields=listing)),
            HumanMessage(content="\n\n".join(t for t in texts if t)),
        ]
        try:
            out = await structured(self.gateway, model, msgs, node="slot_filling", config=config)
        except StructuredOutputError:
            return {}
        return {k: v for k, v in out.model_dump().items() if v not in (None, "")}

    def _validate(self, spec: AgentSpec, values: dict, skip: set[str]) -> list[dict[str, str]]:
        try:
            spec.input_model.model_validate(values)
            return []
        except ValidationError as e:
            gaps, seen = [], set()
            for err in e.errors():
                field = str(err["loc"][0]) if err["loc"] else ""
                if not field or field in skip or field in seen:
                    continue
                seen.add(field)
                f = spec.input_model.model_fields.get(field)
                desc = f.description if f and f.description else field
                if err["type"] != "missing":
                    desc = f"{desc} ({err['msg'].lower()})"
                gaps.append({"field": field, "description": desc})
            return gaps

    async def ask_user(self, state: OrchestratorState) -> dict:
        missing = state["missing"]
        lines = []
        for intent, gaps in missing.items():
            agent = self.registry.by_intent(intent)
            who = agent.name.replace("_", " ") if agent else intent
            for g in gaps:
                lines.append(f"- {g['description']}  (for {who})")
        question = "I need a bit more information:\n" + "\n".join(lines)
        answer = str(interrupt({"kind": "question", "question": question, "missing": missing}))
        slots = {k: dict(v) for k, v in state["slots"].items()}
        flat = [(i, g["field"]) for i, gaps in missing.items() for g in gaps]
        if len(flat) == 1:  # one gap: the answer is the value
            intent, field = flat[0]
            slots[intent][field] = answer.strip()
        return {
            "answers": [*(state.get("answers") or []), answer],
            "slots": slots,
            "ask_rounds": state.get("ask_rounds", 0) + 1,
            "messages": [HumanMessage(content=answer)],
        }

    async def give_up(self, state: OrchestratorState) -> dict:
        gaps = [g["description"] for gs in state["missing"].values() for g in gs]
        final = "I still don't have " + "; ".join(gaps) + ". Stopping here; ask again any time."
        _stream_text(final)
        return {"final": final, "messages": [AIMessage(content=final)]}

    # ----- plan & dispatch -----------------------------------------------------------------

    async def plan(self, state: OrchestratorState) -> dict:
        intents = state["intents"]
        agents = [i["agent"] for i in intents]
        steps = []
        for item in intents:
            spec = self.registry.get(item["agent"])
            deps = [a for a in spec.manifest.depends_on if a in agents and a != spec.name]
            steps.append(
                {
                    "id": spec.name,
                    "agent": spec.name,
                    "intent": item["intent"],
                    "input": state["slots"].get(item["intent"], {}),
                    "depends_on": deps,
                    "mapping": {a: spec.manifest.depends_on[a] for a in deps},
                }
            )
        return {"plan": steps}

    def route_ready(self, state: OrchestratorState) -> list[Send] | str:
        results = state.get("results") or {}
        sends = []
        for step in state.get("plan") or []:
            if step["id"] in results:
                continue
            if not all(d in results for d in step["depends_on"]):
                continue
            inp = dict(step["input"])
            blocked = None
            for up, mapping in step["mapping"].items():
                up_res = results[up]
                if not up_res.get("ok"):
                    blocked = up
                    continue
                for mine, theirs in mapping.items():
                    if inp.get(mine) in (None, ""):
                        inp[mine] = up_res["data"].get(theirs)
            sends.append(Send(step["agent"], {"step": step, "input": inp, "blocked_by": blocked}))
        return sends or "aggregate"

    def agent_node(self, spec: AgentSpec, subgraph: Any):
        async def run(payload: dict, config: RunnableConfig) -> dict:
            step = payload["step"]
            if payload.get("blocked_by"):
                msg = f"skipped because {payload['blocked_by']} failed"
                return {"results": {step["id"]: {"agent": spec.name, "ok": False, "error": msg}}}
            try:
                inp = spec.input_model.model_validate(payload["input"]).model_dump()
                out = await subgraph.ainvoke({"input": inp}, config)
                data = out.get("result") or {}
                summary = spec.summarize(data)
                return {
                    "results": {
                        step["id"]: {
                            "agent": spec.name,
                            "ok": True,
                            "data": data,
                            "summary": summary,
                        }
                    }
                }
            except GraphBubbleUp:  # interrupts must reach the parent graph
                raise
            except Exception as e:
                err = f"{e.__class__.__name__}: {e}"
                return {
                    "results": {step["id"]: {"agent": spec.name, "ok": False, "error": err}},
                    "errors": [f"{spec.name}: {err}"],
                }

        return run

    async def gate(self, state: OrchestratorState) -> dict:
        return {}

    # ----- answer --------------------------------------------------------------------------

    async def aggregate(self, state: OrchestratorState) -> dict:
        results = state.get("results") or {}
        plan = state.get("plan") or []
        parts = []
        streamed_only = len(plan) == 1
        for step in plan:
            r = results.get(step["id"], {})
            spec = self.registry.get(step["agent"])
            if r.get("ok"):
                body = r.get("summary", "")
                if not spec.manifest.streams_answer:
                    streamed_only = False
            else:
                streamed_only = False
                body = f"**{step['agent'].replace('_', ' ')} failed:** {r.get('error', 'unknown error')}"
            parts.append(
                body if len(plan) == 1 else f"### {step['agent'].replace('_', ' ')}\n{body}"
            )
        final = "\n\n".join(parts) or "Nothing to do."
        if not streamed_only:  # the general chat agent already streamed its answer
            _stream_text(final)
        recent = dict(state.get("recent") or {})
        for step in plan:
            r = results.get(step["id"], {})
            data = r.get("data") or {}
            if r.get("ok") and step["agent"] == "outreach" and data.get("contact_id"):
                recent["person"] = {
                    "via": "emailed",
                    **{
                        k: data.get(k) for k in ("contact_id", "name", "company", "email", "status")
                    },
                }
            elif r.get("ok") and step["agent"] == "contact_finder":
                found = data.get("contacts") or []
                if len(found) == 1:  # one person shown: "email her" now means them
                    c = found[0]
                    recent["person"] = {
                        "via": "looked up",
                        "contact_id": c.get("id"),
                        **{k: c.get(k) for k in ("name", "company", "email", "status")},
                    }
        return {"final": final, "messages": [AIMessage(content=final)], "recent": recent}


def last_person(recent: dict) -> dict:
    """The person this chat last emailed or looked up (older chats stored it as 'outreach')."""
    return recent.get("person") or recent.get("outreach") or {}


PRONOUN = re.compile(
    r"^(?:to\s+)?(?:her|him|them|she|he|they|this person|that person|the same person|"
    r"this contact|that contact|the contact|this guy|that guy)$",
    re.I,
)


def is_reference(value: Any) -> bool:
    """True for a 'name' that only points back ("her") or is a whole sentence the model
    copied instead of extracting a name ("Can you please reach out to her ...")."""
    if not isinstance(value, str):
        return False
    v = value.strip().strip(".!?,")
    return bool(PRONOUN.match(v)) or len(v.split()) > 6


def recent_context(recent: dict) -> str:
    """One line about the person this chat last emailed or looked up, for routing."""
    last = last_person(recent)
    if not last.get("name"):
        return ""
    who = last["name"] + (f" ({last['company']})" if last.get("company") else "")
    status = f", status {last['status']}" if last.get("status") else ""
    return f"Earlier in this chat: we {last.get('via', 'emailed')} {who}{status}."


def _stream_text(text: str, size: int = 24) -> None:
    """Deterministic text still reaches the UI token by token."""
    for i in range(0, len(text), size):
        emit_custom({"type": "token", "text": text[i : i + size]})
