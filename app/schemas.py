from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatCompletionRequest(BaseModel):
    # Shown as the ready-to-run example body on /docs.
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "model": "llama3.2",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                }
            ]
        }
    }

    model: str = Field(..., description="Model name, e.g. gpt-4o-mini, claude-3-5-sonnet, llama3")
    messages: list[ChatMessage]
    temperature: float = 1.0
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    model: str
    provider: str
    choices: list[ChatCompletionChoice]
    usage: Usage
    cost_usd: float
