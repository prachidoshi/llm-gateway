from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.providers import Provider, ProviderError, get_provider
from app.schemas import ChatCompletionRequest

AUTH = {"Authorization": "Bearer dev-local-key"}
BODY = {"model": "llama3.2", "messages": [{"role": "user", "content": "hi"}]}


class FakeProvider(Provider):
    name = "fake"

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.fail_mid_stream = False
        self.last_request: ChatCompletionRequest | None = None

    async def chat(self, request: ChatCompletionRequest) -> dict[str, Any]:
        self.last_request = request
        if self.fail:
            raise ProviderError(self.name, "connection refused", kind="connection")
        return {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }


    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[bytes]:
        self.last_request = request
        if self.fail:
            raise ProviderError(self.name, "connection refused", kind="connection")
        yield b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n'
        if self.fail_mid_stream:
            raise ProviderError(self.name, "connection dropped", kind="connection")
        yield b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
        yield b"data: [DONE]\n\n"


@pytest.fixture
def fake():
    provider = FakeProvider()
    app.dependency_overrides[get_provider] = lambda: provider
    yield provider
    app.dependency_overrides.clear()


client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_root_redirects_to_docs():
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code == 307
    assert resp.headers["location"] == "/docs"


def test_openapi_declares_bearer_auth():
    schemes = client.get("/openapi.json").json()["components"]["securitySchemes"]
    assert schemes["HTTPBearer"]["scheme"] == "bearer"


def test_chat_completions_rejects_wrong_key(fake):
    resp = client.post(
        "/v1/chat/completions", headers={"Authorization": "Bearer nope"}, json=BODY
    )
    assert resp.status_code == 401
    assert resp.json()["detail"] == "Invalid API key"


def test_docs_example_body_is_a_working_request():
    schema = client.get("/openapi.json").json()["components"]["schemas"]
    example = schema["ChatCompletionRequest"]["examples"][0]
    assert example["model"] == "llama3.2"
    assert "max_tokens" not in example


def test_max_tokens_must_be_positive(fake):
    resp = client.post(
        "/v1/chat/completions", headers=AUTH, json={**BODY, "max_tokens": 0}
    )
    assert resp.status_code == 422


def test_chat_completions_requires_auth(fake):
    resp = client.post("/v1/chat/completions", json=BODY)
    assert resp.status_code == 401


def test_chat_completions_rejects_malformed_body(fake):
    bad = {"model": "llama3.2", "messages": [{"role": "not-a-role", "content": "hi"}]}
    resp = client.post("/v1/chat/completions", headers=AUTH, json=bad)
    assert resp.status_code == 422


def test_chat_completions_passes_through_provider_response(fake):
    resp = client.post("/v1/chat/completions", headers=AUTH, json=BODY)
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "hello"
    assert fake.last_request.model == "llama3.2"


def test_chat_completions_maps_provider_failure_to_502(fake):
    fake.fail = True
    resp = client.post("/v1/chat/completions", headers=AUTH, json=BODY)
    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "upstream_unavailable"
    assert "connection refused" in resp.json()["error"]["message"]


STREAM_BODY = {**BODY, "stream": True}


def test_streaming_relays_chunks_in_order(fake):
    resp = client.post("/v1/chat/completions", headers=AUTH, json=STREAM_BODY)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.text == (
        'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    assert fake.last_request.stream is True


def test_streaming_error_before_first_chunk_returns_502(fake):
    fake.fail = True
    resp = client.post("/v1/chat/completions", headers=AUTH, json=STREAM_BODY)
    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "upstream_unavailable"
    assert "connection refused" in resp.json()["error"]["message"]


def test_streaming_error_mid_stream_sends_error_event(fake):
    fake.fail_mid_stream = True
    resp = client.post("/v1/chat/completions", headers=AUTH, json=STREAM_BODY)
    assert resp.status_code == 200  # already sent before the failure
    events = [e for e in resp.text.split("\n\n") if e]
    assert events[0].startswith('data: {"choices"')
    assert '"type": "upstream_unavailable"' in events[-1]
    assert "connection dropped" in events[-1]
