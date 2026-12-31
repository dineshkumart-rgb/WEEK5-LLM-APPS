from pathlib import Path

from fastapi.testclient import TestClient

import week5_day4_2nd_half_task1_api_key_auth as auth_mod


def _setup_isolated_db(tmp_path: Path, monkeypatch) -> Path:
    db_file = tmp_path / "test_api_keys.db"
    monkeypatch.setenv("API_KEY_USER_1", "secret-key-alpha")
    monkeypatch.setenv("API_KEY_USER_2", "secret-key-beta")
    monkeypatch.setattr(auth_mod, "DB_PATH", db_file)
    auth_mod.init_db(db_file)
    return db_file


def test_health_is_public(tmp_path: Path, monkeypatch) -> None:
    _setup_isolated_db(tmp_path, monkeypatch)
    client = TestClient(auth_mod.app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_no_key_returns_401(tmp_path: Path, monkeypatch) -> None:
    _setup_isolated_db(tmp_path, monkeypatch)
    client = TestClient(auth_mod.app)
    res = client.post("/chat", json={"session_id": "s1", "message": "Hi"})
    assert res.status_code == 401


def test_wrong_key_returns_403(tmp_path: Path, monkeypatch) -> None:
    _setup_isolated_db(tmp_path, monkeypatch)
    client = TestClient(auth_mod.app)
    res = client.post(
        "/chat",
        json={"session_id": "s1", "message": "Hi"},
        headers={"x-api-key": "wrong-key"},
    )
    assert res.status_code == 403


def test_valid_key_returns_200_and_increments_per_key_counter(tmp_path: Path, monkeypatch) -> None:
    _setup_isolated_db(tmp_path, monkeypatch)
    client = TestClient(auth_mod.app)

    r1 = client.post(
        "/chat",
        json={"session_id": "s1", "message": "First"},
        headers={"x-api-key": "secret-key-alpha"},
    )
    r2 = client.get(
        "/sessions/s1",
        headers={"x-api-key": "secret-key-alpha"},
    )
    r3 = client.post(
        "/chat",
        json={"session_id": "s2", "message": "Second user"},
        headers={"x-api-key": "secret-key-beta"},
    )

    assert r1.status_code == 200
    assert r1.json()["user_id"] == "user_1"
    assert r1.json()["request_count"] == 1

    assert r2.status_code == 200
    assert r2.json()["request_count"] == 2

    assert r3.status_code == 200
    assert r3.json()["user_id"] == "user_2"
    assert r3.json()["request_count"] == 1
