from fastapi.testclient import TestClient

from week5_day4_task1_async_di import (
    LLMClient,
    app,
    get_llm_client,
)


class FakeLLMClient:
    def __init__(self) -> None:
        self.client_id = 999
        self.calls: list[tuple[str, str]] = []

    async def generate(self, prompt: str, model: str) -> str:
        self.calls.append((prompt, model))
        return f"FAKE_REPLY: {prompt}"


def test_llm_client_is_shared_across_requests() -> None:
    app.dependency_overrides.clear()
    client = TestClient(app)

    r1 = client.post("/chat", json={"session_id": "s1", "message": "Hi"})
    r2 = client.post("/chat", json={"session_id": "s2", "message": "Hello"})

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json()["client_id"] == r2.json()["client_id"]


def test_override_get_llm_client_with_fake() -> None:
    fake_llm = FakeLLMClient()

    def override_llm() -> LLMClient:
        return fake_llm

    app.dependency_overrides[get_llm_client] = override_llm
    try:
        client = TestClient(app)
        res = client.post(
            "/chat",
            json={"session_id": "s-test", "message": "Test override"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["reply"] == "FAKE_REPLY: Test override"
        assert body["client_id"] == 999
        assert len(fake_llm.calls) == 1
    finally:
        app.dependency_overrides.clear()
