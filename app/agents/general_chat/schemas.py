from pydantic import BaseModel, Field


class GeneralChatInput(BaseModel):
    message: str = Field(
        description="The user's message", json_schema_extra={"slot": "last_message"}
    )
    history: list[dict] = Field(default_factory=list, json_schema_extra={"slot": "history"})


class GeneralChatResult(BaseModel):
    answer: str
