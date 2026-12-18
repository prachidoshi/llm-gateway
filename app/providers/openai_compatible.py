import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.providers.base import Provider, ProviderError
from app.schemas import ChatCompletionRequest


class OpenAICompatibleProvider(Provider):
    """Provider for any server that speaks the OpenAI chat-completions API.

    The same class covers Ollama (http://localhost:11434/v1), vLLM and OpenAI
    itself; only base_url and api_key differ.
    """

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str = "",
        timeout_s: float = 60.0,
        connect_timeout_s: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,  # injected in tests
    ):
        self.name = name
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # One shared client = connection pooling across requests.
        # A short connect timeout makes "provider is down" fail fast; the longer
        # timeout covers slow generations (for streams: the gap between chunks).
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(timeout_s, connect=connect_timeout_s),
            transport=transport,
        )

    async def chat(self, request: ChatCompletionRequest) -> dict[str, Any]:
        payload = request.model_dump(exclude_none=True)
        try:
            resp = await self._client.post("/chat/completions", json=payload)
        except httpx.HTTPError as exc:
            raise self._transport_error(exc) from exc

        if resp.status_code >= 400:
            raise self._status_error(resp.status_code, resp.content, resp.headers)
        return resp.json()

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[bytes]:
        payload = request.model_dump(exclude_none=True)
        try:
            # client.stream() keeps the connection open and hands us the body
            # piece by piece instead of waiting for the whole answer.
            async with self._client.stream(
                "POST", "/chat/completions", json=payload
            ) as resp:
                if resp.status_code >= 400:
                    raw = await resp.aread()
                    raise self._status_error(resp.status_code, raw, resp.headers)
                async for chunk in resp.aiter_bytes():
                    yield chunk
        except httpx.HTTPError as exc:
            raise self._transport_error(exc) from exc

    async def aclose(self) -> None:
        await self._client.aclose()

    def _transport_error(self, exc: httpx.HTTPError) -> ProviderError:
        """The request never got a complete answer: too slow, or no connection."""
        if isinstance(exc, httpx.TimeoutException):
            return ProviderError(self.name, "request timed out", kind="timeout")
        if isinstance(exc, httpx.ConnectError):
            return ProviderError(
                self.name, f"could not reach provider: {exc}", kind="connection"
            )
        return ProviderError(
            self.name, f"connection to provider failed: {exc}", kind="connection"
        )

    def _status_error(
        self, status: int, raw: bytes, headers: httpx.Headers
    ) -> ProviderError:
        """The provider answered, but with an error status."""
        text = raw.decode(errors="replace")
        try:
            body = json.loads(text)
        except ValueError:
            body = None
        if not isinstance(body, dict):
            body = None

        # OpenAI-style bodies look like {"error": {"message": "..."}}.
        message = text[:500]
        if body and isinstance(body.get("error"), dict):
            message = str(body["error"].get("message", message))
        elif body and isinstance(body.get("error"), str):
            message = body["error"]

        return ProviderError(
            self.name,
            message,
            kind="upstream",
            status_code=status,
            body=body,
            retry_after=headers.get("retry-after"),
        )
