import pytest
from fastapi.testclient import TestClient
import app as module

class MockLLM:
    async def answer(self, history):
        return "mock answer"

class BrokenLLM:
    async def answer(self, history):
        raise RuntimeError("provider unavailable")

@pytest.fixture
def client():
    module.STORE.clear()
    module.app.dependency_overrides[module.llm_dependency] = lambda: MockLLM()
    with TestClient(module.app) as test_client:
        yield test_client
    module.app.dependency_overrides.clear()

@pytest.fixture
def auth_headers():
    return {"x-api-key": module.APP_API_KEY}

def test_health_is_public(client):
    assert client.get("/health").status_code == 200

def test_missing_key_is_401(client):
    assert client.post("/sessions").status_code == 401

def test_invalid_key_is_403(client):
    assert client.post("/sessions", headers={"x-api-key":"wrong"}).status_code == 403

def test_create_session_and_chat(client, auth_headers):
    created = client.post("/sessions", headers=auth_headers)
    assert created.status_code == 200
    sid = created.json()["session_id"]
    response = client.post(f"/sessions/{sid}/chat", headers=auth_headers, json={"message":"hello"})
    assert response.status_code == 200
    assert response.json()["answer"] == "mock answer"

def test_empty_message_is_422(client, auth_headers):
    sid = client.post("/sessions", headers=auth_headers).json()["session_id"]
    assert client.post(f"/sessions/{sid}/chat", headers=auth_headers, json={"message":""}).status_code == 422

def test_message_over_2000_is_413(client, auth_headers):
    sid = client.post("/sessions", headers=auth_headers).json()["session_id"]
    # Route returns the assessment-required 413 for messages over 2000 characters.
    assert client.post(f"/sessions/{sid}/chat", headers=auth_headers, json={"message":"x"*2001}).status_code == 413

def test_missing_session_is_404(client, auth_headers):
    assert client.get("/sessions/missing/messages", headers=auth_headers).status_code == 404

def test_messages_endpoint_returns_history(client, auth_headers):
    sid = client.post("/sessions", headers=auth_headers).json()["session_id"]
    client.post(f"/sessions/{sid}/chat", headers=auth_headers, json={"message":"hello"})
    body = client.get(f"/sessions/{sid}/messages", headers=auth_headers).json()
    assert len(body["messages"]) == 2

def test_llm_failure_is_502(client, auth_headers):
    module.app.dependency_overrides[module.llm_dependency] = lambda: BrokenLLM()
    sid = client.post("/sessions", headers=auth_headers).json()["session_id"]
    response = client.post(f"/sessions/{sid}/chat", headers=auth_headers, json={"message":"hello"})
    assert response.status_code == 502
    assert response.json() == {"error":"LLM failure"}

def test_token_counter_and_cost_log(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "USAGE_FILE", tmp_path / "usage.jsonl")
    assert module.count_tokens([{"role":"user","content":"hello world"}]) >= 1
    record = module.log_usage("test", "mock-model", 10, 5)
    assert record["total_tokens"] == 15
    assert module.get_today_usage()["total_tokens"] == 15

def test_retry_status_filter():
    assert module.is_retryable_status(429)
    assert module.is_retryable_status(503)
    assert not module.is_retryable_status(401)
    assert not module.is_retryable_status(400)
