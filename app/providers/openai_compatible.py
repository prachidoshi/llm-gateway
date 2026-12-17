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
        transport: httpx.AsyncBaseTransport | None = None,  # injected in tests
    ):
        self.name = name
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # One shared client = connection pooling across requests.
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=timeout_s,
            transport=transport,
        )

    async def chat(self, request: ChatCompletionRequest) -> dict[str, Any]:
        payload = request.model_dump(exclude_none=True)
        try:
            resp = await self._client.post("/chat/completions", json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError(self.name, "request timed out") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, f"could not reach provider: {exc}") from exc

        if resp.status_code >= 400:
            raise ProviderError(
                self.name, resp.text[:500], status_code=resp.status_code
            )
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
                    body = (await resp.aread()).decode(errors="replace")
                    raise ProviderError(
                        self.name, body[:500], status_code=resp.status_code
                    )
                async for chunk in resp.aiter_bytes():
                    yield chunk
        except httpx.TimeoutException as exc:
            raise ProviderError(self.name, "request timed out") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, f"stream failed: {exc}") from exc

    async def aclose(self) -> None:
        await self._client.aclose()
