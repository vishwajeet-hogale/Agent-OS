"""Orchestrator state. `results` merges by step id; None resets transient lists/maps per turn."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def merge_results(a: dict | None, b: dict | None) -> dict:
    return {} if b is None else {**(a or {}), **b}


def add_errors(a: list | None, b: list | None) -> list:
    return [] if b is None else [*(a or []), *b]


class OrchestratorState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    request: str  # the human message that started this turn
    answers: list[str]  # answers to ask_user questions this turn
    intents: list[dict[str, Any]]  # [{intent, agent, confidence}]
    confirm: dict[str, Any] | None  # intent waiting for my yes/no
    slots: dict[str, dict[str, Any]]  # intent -> input fields
    missing: dict[str, list[dict[str, str]]]  # intent -> [{field, description}]
    plan: list[dict[str, Any]]
    results: Annotated[dict[str, Any], merge_results]
    errors: Annotated[list[str], add_errors]
    run_id: str
    ask_rounds: int
    final: str
    recent: dict[str, Any]  # what earlier turns acted on, e.g. the last outreach contact
