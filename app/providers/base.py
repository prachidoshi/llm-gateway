from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any, Literal

from app.schemas import ChatCompletionRequest

ErrorKind = Literal["timeout", "connection", "upstream"]


class ProviderError(Exception):
    """Raised when an upstream provider fails or can't be reached.

    kind tells the gateway what went wrong:
      - "timeout":    the provider took too long
      - "connection": the provider could not be reached at all
      - "upstream":   the provider answered with an error status (status_code)
    """

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        kind: ErrorKind = "upstream",
        status_code: int | None = None,
        body: dict[str, Any] | None = None,
        retry_after: str | None = None,
    ):
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.message = message
        self.kind = kind
        self.status_code = status_code
        self.body = body  # the provider's JSON error body, when it sent one
        self.retry_after = retry_after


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
