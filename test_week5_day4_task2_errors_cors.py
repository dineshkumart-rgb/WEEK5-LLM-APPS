from fastapi.testclient import TestClient

from week5_day4_task2_errors_cors import app

client = TestClient(app)


def test_session_not_found_404_with_expected_request_id() -> None:
    res = client.get("/sessions/unknown", headers={"X-Request-ID": "a1b2"})
    assert res.status_code == 404
    assert res.json() == {
        "error": "not_found",
        "detail": "Session not found",
        "request_id": "a1b2",
    }


def test_message_too_long_413() -> None:
    long_msg = "x" * 501
    res = client.post(
        "/chat",
        json={"session_id": "demo-session", "message": long_msg},
        headers={"X-Request-ID": "b2c3"},
    )
    assert res.status_code == 413
    body = res.json()
    assert body["error"] == "payload_too_large"
    assert body["request_id"] == "b2c3"


def test_upstream_llm_failure_502() -> None:
    res = client.post(
        "/chat",
        json={
            "session_id": "demo-session",
            "message": "hello",
            "simulate_upstream_failure": True,
        },
        headers={"X-Request-ID": "c3d4"},
    )
    assert res.status_code == 502
    body = res.json()
    assert body["error"] == "upstream_llm_failure"
    assert body["detail"] == "Upstream LLM failure"
    assert body["request_id"] == "c3d4"


def test_cors_allowed_and_blocked_origins() -> None:
    allowed = client.options(
        "/sessions/demo-session",
        headers={
            "Origin": "http://localhost:5500",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5500"

    blocked = client.options(
        "/sessions/demo-session",
        headers={
            "Origin": "http://evil-site.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert blocked.headers.get("access-control-allow-origin") is None
