from typing import Literal

from pydantic import BaseModel, Field


class DbAssistantInput(BaseModel):
    request: str = Field(
        description="what to look up or change in my data",
        json_schema_extra={"slot": "last_message"},
    )


class SqlPlan(BaseModel):
    """What the model proposes; validated and run by code, never trusted."""

    kind: Literal["read", "write"] = Field(
        description="read = SELECT only; write = INSERT/UPDATE/DELETE"
    )
    sql: str = Field(description="exactly one PostgreSQL statement")
    explanation: str = Field(description="one short sentence: what this does, in plain words")


class DbAssistantResult(BaseModel):
    action: Literal["answered", "changed", "rejected", "failed"]
    kind: Literal["read", "write"] | None = None
    sql: str | None = None
    explanation: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[dict] = Field(default_factory=list)
    truncated: bool = False
    affected: int | None = None
    reason: str | None = None
