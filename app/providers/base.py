from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from app.schemas import ChatCompletionRequest


class ProviderError(Exception):
    """Raised when an upstream provider fails or can't be reached."""

    def __init__(self, provider: str, message: str, status_code: int | None = None):
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.message = message
        self.status_code = status_code


class Provider(ABC):
    """Common interface every upstream LLM provider implements.

    The router only talks to this interface, so adding a provider (Anthropic,
    vLLM, ...) never requires changing the request-handling code.
    """

    name: str

    @abstractmethod
    async def chat(self, request: ChatCompletionRequest) -> dict[str, Any]:
        """Send a non-streaming chat request; return an OpenAI-format response body."""

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[bytes]:
        """Send a streaming chat request; yield raw server-sent-event chunks."""
        raise NotImplementedError(f"{self.name} does not support streaming yet")
        yield b""  # pragma: no cover - makes this an async generator

    async def aclose(self) -> None:
        """Release network resources (connection pools) on shutdown."""
