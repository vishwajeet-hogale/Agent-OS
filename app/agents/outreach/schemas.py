from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator

# "people at Helm.ai", "everyone from Zoox", "my contacts at Waymo", "the recruiters at Nuro"
BATCH_PATTERN = (
    r"\b(people|everyone|everybody|folks|contacts|employees|recruiters|engineers|managers|"
    r"researchers|scientists|leads|persons)\s+(at|from|in|working at|who work at)\b"
)


class OutreachInput(BaseModel):
    contact_id: int | None = Field(
        None, description="id of a known contact", json_schema_extra={"slot": "none"}
    )
    contact: str | None = Field(
        None,
        description="the person's full name (or their email if no name is given)",
        json_schema_extra={"slot": "text"},
    )
    company: str | None = Field(None, description="the person's company, if mentioned")
    title: str | None = Field(None, description="the person's job title or role, if mentioned")
    about: str | None = Field(
        None,
        description="anything said about the person or how I know them "
        "(their work, where we met, who referred me)",
    )
    template: str | None = Field(
        None,
        description="which email template to use if mentioned, e.g. ML or computer vision",
    )
    job: str | None = Field(
        None,
        description="the job or role I'm reaching out about, if mentioned: a title "
        "(e.g. Perception ML Engineer), a pasted job description, or a path to one",
    )
    resume: str | None = Field(
        None,
        description="which of my resumes to attach if mentioned, e.g. Perception, Infra or Apple",
    )
    email: str | None = Field(
        None, description="the contact's email address", json_schema_extra={"slot": "email"}
    )
    scheduled: bool = Field(
        False, description="started by the scheduler", json_schema_extra={"slot": "none"}
    )
    now: bool = Field(
        False,
        description="I asked to send it now/today even though the follow-up is not due yet",
        json_schema_extra={
            "slot": "pattern",
            "pattern": r"\b(now|right now|today|right away|asap|immediately|anyway|already)\b",
        },
    )
    want_reach_out: bool = Field(
        False,
        description="I asked to reach out (a fresh first email), not to follow up",
        json_schema_extra={
            "slot": "pattern",
            "pattern": r"\b(reach(ing)?[\s-]out|first email|fresh email|new email|cold[\s-]?e?mail)\b",
        },
    )
    want_follow_up: bool = Field(
        False,
        description="I asked to follow up",
        json_schema_extra={"slot": "pattern", "pattern": r"\bfollow(ing)?[\s-]?ups?\b"},
    )
    resume_file: str | None = Field(
        None,
        description="resume to attach instead of the template's default",
        json_schema_extra={"slot": "none"},
    )
    batch: bool = Field(
        False,
        description="I asked to email several people at a company (e.g. 'people at Helm.ai'): "
        "list them, I pick who, then one draft each",
        json_schema_extra={"slot": "pattern", "pattern": BATCH_PATTERN},
    )
    profile: str | None = Field(
        None,
        description="the person's LinkedIn profile PDF (path) or pasted profile text; optional",
        json_schema_extra={"slot": "path_or_text", "exts": [".pdf"]},
        validate_default=True,
    )

    @field_validator("profile", mode="after")
    @classmethod
    def need_someone(cls, v: str | None, info: ValidationInfo) -> str | None:
        if not (
            v
            or info.data.get("contact")
            or info.data.get("contact_id")
            or info.data.get("email")
            or info.data.get("batch")  # the people are picked from the company's contacts
        ):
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
    people: list[dict] = Field(default_factory=list)  # one result per person, for a batch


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
