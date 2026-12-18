"""Step 5: provider failures map to the right gateway status (see app/errors.py)."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.providers import (
    OpenAICompatibleProvider,
    Provider,
    ProviderError,
    get_provider,
)
from app.schemas import ChatCompletionRequest

AUTH = {"Authorization": "Bearer dev-local-key"}
BODY = {"model": "llama3.2", "messages": [{"role": "user", "content": "hi"}]}
OLLAMA_404 = {
    "error": {
        "message": "model 'nope' not found",
        "type": "not_found_error",
        "param": None,
        "code": None,
    }
}

client = TestClient(app)


class FailingProvider(Provider):
    name = "ollama"

    def __init__(self, error: ProviderError):
        self.error = error

    async def chat(self, request: ChatCompletionRequest) -> dict[str, Any]:
        raise self.error

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[bytes]:
        raise self.error
        yield b""  # pragma: no cover


def call_with(error: ProviderError, stream: bool = False) -> httpx.Response:
    app.dependency_overrides[get_provider] = lambda: FailingProvider(error)
    try:
        return client.post(
            "/v1/chat/completions", headers=AUTH, json={**BODY, "stream": stream}
        )
    finally:
        app.dependency_overrides.clear()


def upstream(status: int, body: dict | None = None, **kw) -> ProviderError:
    return ProviderError("ollama", "provider said no", status_code=status, body=body, **kw)


# --- the mapping table, for normal and streaming requests -------------------

CASES = [
    # (error, expected status, expected error type)
    (upstream(400), 400, "invalid_request_error"),
    (upstream(422), 422, "invalid_request_error"),
    (upstream(401), 502, "upstream_auth_error"),
    (upstream(403), 502, "upstream_auth_error"),
    (upstream(429), 429, "rate_limit_exceeded"),
    (upstream(500), 502, "upstream_error"),
    (upstream(503), 502, "upstream_error"),
    (ProviderError("ollama", "request timed out", kind="timeout"), 504, "upstream_timeout"),
    (ProviderError("ollama", "refused", kind="connection"), 502, "upstream_unavailable"),
]


@pytest.mark.parametrize("stream", [False, True], ids=["normal", "stream"])
@pytest.mark.parametrize(("error", "status", "error_type"), CASES)
def test_provider_error_maps_to_status(error, status, error_type, stream):
    resp = call_with(error, stream=stream)
    assert resp.status_code == status
    err = resp.json()["error"]
    assert err["type"] == error_type
    assert err["provider"] == "ollama"


def test_caller_mistake_passes_provider_body_through():
    resp = call_with(upstream(404, OLLAMA_404))
    assert resp.status_code == 404
    assert resp.json() == OLLAMA_404


def test_provider_5xx_body_is_not_passed_through():
    resp = call_with(upstream(500, {"error": {"message": "internal stack trace"}}))
    assert resp.status_code == 502
    assert resp.json()["error"]["upstream_status"] == 500


def test_rate_limit_forwards_retry_after():
    resp = call_with(upstream(429, retry_after="7"))
    assert resp.status_code == 429
    assert resp.headers["retry-after"] == "7"


# --- the provider classifies httpx failures correctly -------------------------

REQUEST = ChatCompletionRequest(**BODY)


def provider_raising(handler) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        name="ollama",
        base_url="http://ollama.test/v1",
        transport=httpx.MockTransport(handler),
    )


def chat_error(handler) -> ProviderError:
    with pytest.raises(ProviderError) as info:
        asyncio.run(provider_raising(handler).chat(REQUEST))
    return info.value


def test_read_timeout_is_kind_timeout():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    assert chat_error(handler).kind == "timeout"


def test_connect_error_is_kind_connection():
    def handler(request):
        raise httpx.ConnectError("refused")

    assert chat_error(handler).kind == "connection"


def test_error_status_extracts_openai_message_and_retry_after():
    def handler(request):
        return httpx.Response(429, json={"error": {"message": "slow down"}}, headers={"Retry-After": "3"})

    err = chat_error(handler)
    assert (err.kind, err.status_code, err.message, err.retry_after) == ("upstream", 429, "slow down", "3")


def test_error_status_with_non_json_body_keeps_text():
    def handler(request):
        return httpx.Response(502, text="Bad Gateway from nginx")

    err = chat_error(handler)
    assert err.body is None
    assert err.message == "Bad Gateway from nginx"
