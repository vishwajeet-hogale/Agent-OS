from pydantic import BaseModel, Field


class InterviewLogInput(BaseModel):
    notes: str = Field(
        description="the interview notes: paste them, or give a path to a .md/.txt/.pdf file",
        min_length=30,
        json_schema_extra={"slot": "path_or_text", "exts": [".md", ".txt", ".pdf"]},
    )
    company: str | None = Field(None, description="the company interviewed with")
    round: str | None = Field(None, description="the interview round, e.g. phone screen, onsite 2")
    date: str | None = Field(None, description="the interview date (YYYY-MM-DD)")


class InterviewLogResult(BaseModel):
    interview_id: int
    created: bool
    company: str | None = None
    round: str | None = None
    date: str | None = None
    scores: dict = Field(default_factory=dict)
    overall: float | None = None
    summary: str | None = None
    note: str | None = None
