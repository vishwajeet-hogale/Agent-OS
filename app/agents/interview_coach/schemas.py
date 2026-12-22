from pydantic import BaseModel, Field


class InterviewReportInput(BaseModel):
    company: str | None = Field(
        None, description="only interviews with this company", json_schema_extra={"slot": "text"}
    )


class WeakArea(BaseModel):
    area: str
    average: float
    trend: str
    tip: str | None = None
    evidence: list[dict] = Field(default_factory=list)


class InterviewReport(BaseModel):
    interviews: int = 0
    scored_now: int = 0
    trends: dict[str, dict] = Field(default_factory=dict)
    weakest: list[WeakArea] = Field(default_factory=list)
    timeline: list[dict] = Field(default_factory=list)  # id, label, overall
    notes: list[str] = Field(default_factory=list)
