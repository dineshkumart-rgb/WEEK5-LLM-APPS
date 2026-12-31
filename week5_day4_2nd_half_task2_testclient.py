from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "api_keys_auth.db"


class LLMClientProtocol(Protocol):
    async def generate(self, prompt: str, session_id: str) -> str: ...


@dataclass
class DefaultLLMClient:
    model: str = "default-llm"

    async def generate(self, prompt: str, session_id: str) -> str:
        return f"[{self.model}] {session_id}: {prompt}"


class DatabaseStore:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self.sessions: dict[str, list[dict[str, str]]] = {
            "s1": [{"role": "assistant", "content": "Ready"}]
        }
        self._init_db()

    def _hash_key(self, key: str) -> str:
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def _init_db(self) -> None:
        keys = {
            "user_1": os.getenv("API_KEY_USER_1", "dev-key-user-1"),
            "user_2": os.getenv("API_KEY_USER_2", "dev-key-user-2"),
        }
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_key_users (
                    user_id TEXT PRIMARY KEY,
                    key_hash TEXT NOT NULL,
                    request_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            for user_id, plain_key in keys.items():
                conn.execute(
                    """
                    INSERT INTO api_key_users (user_id, key_hash, request_count)
                    VALUES (?, ?, 0)
                    ON CONFLICT(user_id) DO UPDATE SET key_hash = excluded.key_hash
                    """,
                    (user_id, self._hash_key(plain_key)),
                )
            conn.commit()

    def authenticate_and_increment(self, api_key: str) -> dict[str, Any] | None:
        candidate_hash = self._hash_key(api_key)
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT user_id, key_hash, request_count FROM api_key_users"
            ).fetchall()
            matched_user: str | None = None
            for row in rows:
                if secrets.compare_digest(row["key_hash"], candidate_hash):
                    matched_user = row["user_id"]
                    break
            if matched_user is None:
                return None
            conn.execute(
                "UPDATE api_key_users SET request_count = request_count + 1 WHERE user_id = ?",
                (matched_user,),
            )
            conn.commit()
            updated = conn.execute(
                "SELECT user_id, request_count FROM api_key_users WHERE user_id = ?",
                (matched_user,),
            ).fetchone()
            return {
                "user_id": updated["user_id"],
                "request_count": updated["request_count"],
            }


_DEFAULT_STORE: DatabaseStore | None = None
_DEFAULT_LLM = DefaultLLMClient()


def get_db() -> DatabaseStore:
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = DatabaseStore(DEFAULT_DB_PATH)
    return _DEFAULT_STORE


def get_llm() -> LLMClientProtocol:
    return _DEFAULT_LLM


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="x-api-key"),
    db: DatabaseStore = Depends(get_db),
) -> dict[str, Any]:
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing x-api-key header",
        )
    user = db.authenticate_and_increment(x_api_key)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key",
        )
    return user


app = FastAPI(title="Week 5 Day 4 (2nd Half) - TestClient Suite")


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:4]
    error_map = {
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
        500: "internal_server_error",
    }
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": error_map.get(exc.status_code, "http_error"),
            "detail": exc.detail,
            "request_id": request_id,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:4]
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "detail": "Unexpected server error",
            "request_id": request_id,
        },
    )


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1)
    message: str = Field(min_length=1)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/sessions/{session_id}")
async def get_session(
    session_id: str,
    auth_user: dict[str, Any] = Depends(verify_api_key),
    db: DatabaseStore = Depends(get_db),
) -> dict[str, Any]:
    if session_id not in db.sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "session_id": session_id,
        "messages": db.sessions[session_id],
        "user_id": auth_user["user_id"],
    }


@app.post("/chat")
async def chat(
    payload: ChatRequest,
    auth_user: dict[str, Any] = Depends(verify_api_key),
    db: DatabaseStore = Depends(get_db),
    llm: LLMClientProtocol = Depends(get_llm),
) -> dict[str, Any]:
    if payload.session_id not in db.sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    reply = await llm.generate(payload.message, payload.session_id)
    db.sessions[payload.session_id].append({"role": "user", "content": payload.message})
    db.sessions[payload.session_id].append({"role": "assistant", "content": reply})
    return {
        "session_id": payload.session_id,
        "reply": reply,
        "user_id": auth_user["user_id"],
        "request_count": auth_user["request_count"],
    }


@app.get("/boom")
async def boom(_: dict[str, Any] = Depends(verify_api_key)) -> dict[str, str]:
    raise RuntimeError("Simulated crash")
