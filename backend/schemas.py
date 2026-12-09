
from typing import Literal
from pydantic import BaseModel, Field
from typing import Annotated


ObjectLabel = Annotated[
    str,
    Field(min_length=1, max_length=80)
]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]

    content: str = Field(
        min_length=1,
        max_length=2000,
    )


class ChatIn(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=1000,
    )

    objects: list[ObjectLabel] = Field(
        default_factory=list,
        max_length=20,
    )

    history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=20,
    )


class ChatOut(BaseModel):
    answer: str


class ErrorDetail(BaseModel):
    code: str
    message: str
