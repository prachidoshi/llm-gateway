import asyncio
import json

import httpx
import pytest

from app.providers import OpenAICompatibleProvider, ProviderError
from app.schemas import ChatCompletionRequest

REQUEST = ChatCompletionRequest(
    model="llama3.2", messages=[{"role": "user", "content": "hi"}]
)


def make_provider(handler, api_key: str = "") -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        name="ollama",
        base_url="http://ollama.test/v1/",
        api_key=api_key,
        transport=httpx.MockTransport(handler),
    )


def test_no_auth_header_when_api_key_empty():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "Authorization" not in request.headers
        return httpx.Response(200, json={})

    asyncio.run(make_provider(handler).chat(REQUEST))


def test_chat_posts_openai_payload_and_returns_body():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"id": "x", "choices": []})

    result = asyncio.run(make_provider(handler).chat(REQUEST))

    assert result == {"id": "x", "choices": []}
    assert seen["url"] == "http://ollama.test/v1/chat/completions"
    assert seen["body"]["model"] == "llama3.2"
    assert "max_tokens" not in seen["body"]  # unset optional fields are not forwarded


def test_api_key_sent_as_bearer_header():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sk-test"
        return httpx.Response(200, json={})

    asyncio.run(make_provider(handler, api_key="sk-test").chat(REQUEST))


def test_upstream_error_status_raises_provider_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'llama3.2' not found"})

    with pytest.raises(ProviderError) as info:
        asyncio.run(make_provider(handler).chat(REQUEST))
    assert info.value.status_code == 404
    assert "not found" in info.value.message


def test_connection_failure_raises_provider_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(ProviderError, match="could not reach provider"):
        asyncio.run(make_provider(handler).chat(REQUEST))


async def collect(provider: OpenAICompatibleProvider) -> list[bytes]:
    return [chunk async for chunk in provider.stream_chat(REQUEST)]


def test_stream_chat_yields_upstream_bytes():
    sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["model"] == "llama3.2"
        return httpx.Response(
            200, content=sse, headers={"content-type": "text/event-stream"}
        )

    chunks = asyncio.run(collect(make_provider(handler)))
    assert b"".join(chunks) == sse


def test_stream_chat_error_status_raises_provider_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'llama3.2' not found"})

    with pytest.raises(ProviderError) as info:
        asyncio.run(collect(make_provider(handler)))
    assert info.value.status_code == 404
    assert "not found" in info.value.message


def test_stream_chat_connection_failure_raises_provider_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(ProviderError, match="could not reach provider") as info:
        asyncio.run(collect(make_provider(handler)))
    assert info.value.kind == "connection"
