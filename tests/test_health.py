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
        self.last_request: ChatCompletionRequest | None = None

    async def chat(self, request: ChatCompletionRequest) -> dict[str, Any]:
        self.last_request = request
        if self.fail:
            raise ProviderError(self.name, "connection refused")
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
    assert "connection refused" in resp.json()["detail"]


def test_chat_completions_streaming_not_supported_yet(fake):
    resp = client.post(
        "/v1/chat/completions", headers=AUTH, json={**BODY, "stream": True}
    )
    assert resp.status_code == 501
