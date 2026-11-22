from typing import Annotated

from pydantic import BaseModel, Field, StrictInt, StringConstraints

Nonblank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
TokenCount = Annotated[StrictInt, Field(ge=0)]


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, pattern=r"\S")
    max_tokens: int = Field(default=128, ge=1, le=4096, strict=True)
    temperature: float = Field(
        default=0.0, ge=0, le=2, allow_inf_nan=False, strict=True
    )


class Usage(BaseModel):
    prompt_tokens: TokenCount
    completion_tokens: TokenCount


class GenerateResponse(BaseModel):
    text: str
    model: Nonblank
    usage: Usage | None


class ChatMessage(BaseModel):
    content: str = Field(min_length=1, pattern=r"\S")


class ChatChoice(BaseModel):
    message: ChatMessage


class ChatCompletion(BaseModel):
    model: Nonblank
    choices: list[ChatChoice] = Field(min_length=1)
    usage: Usage | None = None


class BackendModel(BaseModel):
    id: Nonblank


class ModelList(BaseModel):
    data: list[BackendModel]
