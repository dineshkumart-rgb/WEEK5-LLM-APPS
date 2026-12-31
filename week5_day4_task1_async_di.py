from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import AsyncGenerator, Protocol

from fastapi import Depends, FastAPI
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    openrouter_api_key: str = "demo-key"
    default_model: str = "openrouter/free"
    app_env: str = "dev"


@lru_cache
def get_settings() -> Settings:
    return Settings()


class FakeDBSession:
    def __init__(self, name: str) -> None:
        self.name = name
        self.closed = False

    async def save_turn(self, session_id: str, role: str, content: str) -> None:
        await asyncio.sleep(0.01)

    async def close(self) -> None:
        await asyncio.sleep(0.01)
        self.closed = True


async def get_db() -> AsyncGenerator[FakeDBSession, None]:
    db = FakeDBSession(name="session_db")
    try:
        yield db
    finally:
        await db.close()


class LLMClient(Protocol):
    client_id: int

    async def generate(self, prompt: str, model: str) -> str: ...


class SharedOpenRouterClient:
    _instance_count = 0

    def __init__(self, api_key: str) -> None:
        SharedOpenRouterClient._instance_count += 1
        self.client_id = SharedOpenRouterClient._instance_count
        self.api_key = api_key

    async def generate(self, prompt: str, model: str) -> str:
        await asyncio.sleep(0.02)
        return f"[client#{self.client_id} | {model}] Reply to: {prompt}"


@lru_cache
def _build_llm_client(api_key: str) -> SharedOpenRouterClient:
    return SharedOpenRouterClient(api_key=api_key)


def get_llm_client(settings: Settings = Depends(get_settings)) -> LLMClient:
    return _build_llm_client(settings.openrouter_api_key)


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    client_id: int
    model: str


app = FastAPI(title="Week 5 Day 4 - Async & DI")


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    payload: ChatRequest,
    settings: Settings = Depends(get_settings),
    db: FakeDBSession = Depends(get_db),
    llm: LLMClient = Depends(get_llm_client),
) -> ChatResponse:
    await db.save_turn(payload.session_id, "user", payload.message)
    reply = await llm.generate(payload.message, settings.default_model)
    await db.save_turn(payload.session_id, "assistant", reply)
    return ChatResponse(
        session_id=payload.session_id,
        reply=reply,
        client_id=llm.client_id,
        model=settings.default_model,
    )


@app.get("/health")
async def health_check(llm: LLMClient = Depends(get_llm_client)) -> dict[str, int | str]:
    await asyncio.sleep(0.01)
    return {"status": "ok", "shared_client_id": llm.client_id}