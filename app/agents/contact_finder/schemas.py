from pydantic import BaseModel, Field


class ContactFinderInput(BaseModel):
    company: str | None = Field(None, description="company name to filter by, e.g. Stripe")
    title: str | None = Field(
        None, description="role or job title words, e.g. recruiter, ML engineer, manager"
    )
    name: str | None = Field(None, description="the person's name, if one is given")
    location: str | None = Field(None, description="city, state or country, e.g. Boston")
    industry: str | None = Field(
        None,
        description="industry or sector, e.g. AV (autonomous vehicles), automotive, robotics",
    )
    status: str | None = Field(
        None,
        description=(
            "outreach status wanted: not contacted, emailed, followed up, awaiting reply, "
            "replied or closed"
        ),
    )
    list_companies: bool = Field(
        False, description="list companies instead of people", json_schema_extra={"slot": "none"}
    )


class ContactRow(BaseModel):
    id: int
    name: str
    title: str | None = None
    company: str | None = None
    email: str | None = None
    location: str | None = None
    status: str = "new"
    last_sent_at: str | None = None


class ContactFinderResult(BaseModel):
    filters: dict = Field(default_factory=dict)
    total: int = 0
    contacts: list[ContactRow] = Field(default_factory=list)
    companies: list[dict] = Field(default_factory=list)
