from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "api_keys_auth.db"


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_env_file(BASE_DIR / ".env")


def _hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _configured_env_keys() -> dict[str, str]:
    user1_key = os.getenv("API_KEY_USER_1", "dev-key-user-1")
    user2_key = os.getenv("API_KEY_USER_2", "dev-key-user-2")
    return {
        "user_1": user1_key,
        "user_2": user2_key,
    }


def init_db(db_path: Path = DB_PATH) -> None:
    keys_map = _configured_env_keys()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS api_key_users (
                user_id TEXT PRIMARY KEY,
                key_hash TEXT NOT NULL,
                request_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        for user_id, plain_key in keys_map.items():
            conn.execute(
                """
                INSERT INTO api_key_users (user_id, key_hash, request_count)
                VALUES (?, ?, 0)
                ON CONFLICT(user_id) DO UPDATE SET key_hash = excluded.key_hash
                """,
                (user_id, _hash_key(plain_key)),
            )
        conn.commit()


def _lookup_and_increment_user(api_key: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    if not db_path.exists():
        init_db(db_path)

    candidate_hash = _hash_key(api_key)
    with sqlite3.connect(db_path) as conn:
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
            """
            UPDATE api_key_users
            SET request_count = request_count + 1
            WHERE user_id = ?
            """,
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


def verify_api_key(x_api_key: str | None = Header(default=None, alias="x-api-key")) -> dict[str, Any]:
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing x-api-key header",
        )

    env_keys = _configured_env_keys()
    env_matched = any(
        secrets.compare_digest(x_api_key, configured_key)
        for configured_key in env_keys.values()
    )
    if not env_matched:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key",
        )

    user_record = _lookup_and_increment_user(x_api_key, DB_PATH)
    if user_record is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key",
        )

    return user_record


app = FastAPI(title="Week 5 Day 4 (2nd Half) - API Key Auth")

SESSIONS: dict[str, list[dict[str, str]]] = {
    "s1": [{"role": "assistant", "content": "Hello!"}]
}


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1)
    message: str = Field(min_length=1)


@app.on_event("startup")
def on_startup() -> None:
    init_db(DB_PATH)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/sessions/{session_id}")
async def get_session(
    session_id: str,
    auth_user: dict[str, Any] = Depends(verify_api_key),
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "messages": SESSIONS.get(session_id, []),
        "user_id": auth_user["user_id"],
        "request_count": auth_user["request_count"],
    }


@app.post("/chat")
async def chat(
    payload: ChatRequest,
    auth_user: dict[str, Any] = Depends(verify_api_key),
) -> dict[str, Any]:
    history = SESSIONS.setdefault(payload.session_id, [])
    history.append({"role": "user", "content": payload.message})
    reply = f"[{auth_user['user_id']}] Echo: {payload.message}"
    history.append({"role": "assistant", "content": reply})
    return {
        "session_id": payload.session_id,
        "reply": reply,
        "user_id": auth_user["user_id"],
        "request_count": auth_user["request_count"],
    }
