from pydantic import BaseModel, Field


class MemoryInput(BaseModel):
    since: str | None = Field(
        None, description="ISO time to read activity from", json_schema_extra={"slot": "none"}
    )


class MemoryResult(BaseModel):
    action: str  # written | rejected | nothing | failed
    added: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    runs_read: int = 0
    reason: str = ""


class MemoryUpdate(BaseModel):
    add: list[str] = Field(
        default_factory=list, description="new durable facts, one short line each (max 5)"
    )
    remove: list[str] = Field(
        default_factory=list,
        description="existing lines (copied exactly) that are now wrong or obsolete",
    )
