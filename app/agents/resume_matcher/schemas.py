from pydantic import BaseModel, Field


class ResumeMatchInput(BaseModel):
    jd: str = Field(
        description="the job description: paste its text, or give a path to a .pdf/.txt/.md file",
        min_length=20,
        json_schema_extra={"slot": "path_or_text", "exts": [".pdf", ".txt", ".md"]},
    )


class RankedVariant(BaseModel):
    variant: str
    file_path: str
    score: float
    reason: str


class ResumeMatchResult(BaseModel):
    ranked: list[RankedVariant]
    top_variant: str | None = None
    top_file: str | None = None
    missing_keywords: list[str] = Field(default_factory=list)
    jd_source: str = "text"
    index: dict = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


# --- model-facing schemas (kept small for a small local model) ---


class RankItem(BaseModel):
    variant: str
    reason: str = Field(description="one short sentence")


class RankOutput(BaseModel):
    ranking: list[RankItem]


class JDKeywords(BaseModel):
    keywords: list[str] = Field(description="up to 20 skills, tools or domains the JD asks for")
