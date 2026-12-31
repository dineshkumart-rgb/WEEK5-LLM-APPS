from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import week5_day4_2nd_half_task2_testclient as app_mod


class FakeLLMClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def generate(self, prompt: str, session_id: str) -> str:
        self.calls.append((prompt, session_id))
        return f"MOCKED_REPLY: {prompt}"


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def test_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> app_mod.DatabaseStore:
    monkeypatch.setenv("API_KEY_USER_1", "valid-key-1")
    monkeypatch.setenv("API_KEY_USER_2", "valid-key-2")
    db_file = tmp_path / "test_auth.db"
    return app_mod.DatabaseStore(db_file)


@pytest.fixture
def client(
    test_db: app_mod.DatabaseStore,
    fake_llm: FakeLLMClient,
) -> TestClient:
    app_mod.app.dependency_overrides[app_mod.get_db] = lambda: test_db
    app_mod.app.dependency_overrides[app_mod.get_llm] = lambda: fake_llm
    try:
        with TestClient(app_mod.app, raise_server_exceptions=False) as c:
            yield c
    finally:
        app_mod.app.dependency_overrides.clear()
