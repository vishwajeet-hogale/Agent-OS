from typing import Literal

from pydantic import BaseModel, Field


class InboxInput(BaseModel):
    lookback_days: int | None = Field(
        None, description="days of inbox to read", json_schema_extra={"slot": "none"}
    )


Label = Literal["interested", "rejection", "out_of_office", "other"]


class Reply(BaseModel):
    contact_id: int
    name: str
    email: str
    company: str | None = None
    label: Label
    reason: str = ""
    thread_id: str
    new_status: str | None = None


class Due(BaseModel):
    contact_id: int
    name: str
    company: str | None = None
    status: str
    due: str | None = None


class InboxResult(BaseModel):
    checked_threads: int = 0
    replies: list[Reply] = Field(default_factory=list)
    due: list[Due] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ReplyClass(BaseModel):
    label: Label
    reason: str = Field("", description="one short phrase")
