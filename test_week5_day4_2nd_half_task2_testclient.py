from fastapi.testclient import TestClient

from conftest import FakeLLMClient


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_auth_missing_key_401(client: TestClient) -> None:
    res = client.post("/chat", json={"session_id": "s1", "message": "Hello"})
    assert res.status_code == 401


def test_auth_invalid_key_403(client: TestClient) -> None:
    res = client.post(
        "/chat",
        json={"session_id": "s1", "message": "Hello"},
        headers={"x-api-key": "wrong-key"},
    )
    assert res.status_code == 403


def test_auth_valid_key_200_session_lookup(client: TestClient) -> None:
    res = client.get("/sessions/s1", headers={"x-api-key": "valid-key-1"})
    assert res.status_code == 200
    assert res.json()["user_id"] == "user_1"


def test_validation_error_422(client: TestClient) -> None:
    res = client.post(
        "/chat",
        json={"session_id": "s1", "message": ""},
        headers={"x-api-key": "valid-key-1"},
    )
    assert res.status_code == 422


def test_chat_success_with_mocked_llm(
    client: TestClient,
    fake_llm: FakeLLMClient,
) -> None:
    res = client.post(
        "/chat",
        json={"session_id": "s1", "message": "Summarize this"},
        headers={"x-api-key": "valid-key-1"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["reply"] == "MOCKED_REPLY: Summarize this"
    assert body["request_count"] == 1
    assert fake_llm.calls == [("Summarize this", "s1")]


def test_session_not_found_404(client: TestClient) -> None:
    res = client.get(
        "/sessions/missing-session",
        headers={"x-api-key": "valid-key-2", "x-request-id": "a1b2"},
    )
    assert res.status_code == 404
    assert res.json() == {
        "error": "not_found",
        "detail": "Session not found",
        "request_id": "a1b2",
    }


def test_global_error_handler_500(client: TestClient) -> None:
    res = client.get(
        "/boom",
        headers={"x-api-key": "valid-key-1", "x-request-id": "e500"},
    )
    assert res.status_code == 500
    assert res.json() == {
        "error": "internal_server_error",
        "detail": "Unexpected server error",
        "request_id": "e500",
    }
