from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator


class OutreachInput(BaseModel):
    contact_id: int | None = Field(
        None, description="id of a known contact", json_schema_extra={"slot": "none"}
    )
    contact: str | None = Field(
        None,
        description="name or email of an existing contact to follow up with",
        json_schema_extra={"slot": "text"},
    )
    email: str | None = Field(
        None, description="the contact's email address", json_schema_extra={"slot": "email"}
    )
    scheduled: bool = Field(
        False, description="started by the scheduler", json_schema_extra={"slot": "none"}
    )
    resume_file: str | None = Field(
        None,
        description="resume to attach instead of the template's default",
        json_schema_extra={"slot": "none"},
    )
    profile: str | None = Field(
        None,
        description="the LinkedIn profile PDF of the person to reach out to (path), "
        "or the name/email of an existing contact",
        json_schema_extra={"slot": "path_or_text", "exts": [".pdf"]},
        validate_default=True,
    )

    @field_validator("profile", mode="after")
    @classmethod
    def need_someone(cls, v: str | None, info: ValidationInfo) -> str | None:
        if not (v or info.data.get("contact") or info.data.get("contact_id")):
            raise ValueError("no person given")
        return v


Action = Literal["sent", "dry_run", "skipped", "rejected", "failed", "limit"]


class OutreachResult(BaseModel):
    action: Action
    reason: str = ""
    contact_id: int | None = None
    name: str | None = None
    email: str | None = None
    company: str | None = None
    step: str | None = None  # reach_out | follow_up_1 | follow_up_2
    category: str | None = None
    subject: str | None = None
    attachment: str | None = None
    thread_id: str | None = None
    status: str | None = None  # outreach status after this run


# --- model-facing ---


class ParsedProfile(BaseModel):
    first_name: str | None = None
    last_name: str | None = None
    title: str | None = Field(None, description="current job title")
    company: str | None = Field(None, description="current company")
    email: str | None = None
    linkedin_url: str | None = None
    headline: str | None = None
    facts: list[str] = Field(
        default_factory=list,
        description="up to 3 specific facts about their work, useful for a personal note",
    )
    category: str | None = Field(None, description="the best matching email category")
