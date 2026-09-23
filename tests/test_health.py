from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_chat_completions_requires_auth():
    resp = client.post("/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": []})
    assert resp.status_code == 401


def test_chat_completions_validates_and_returns_not_implemented():
    resp = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer dev-local-key"},
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 501
    assert "gpt-4o-mini" in resp.json()["detail"]


def test_chat_completions_rejects_malformed_body():
    resp = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer dev-local-key"},
        json={"model": "gpt-4o-mini", "messages": [{"role": "not-a-role", "content": "hi"}]},
    )
    assert resp.status_code == 422
