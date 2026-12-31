Set-Location "C:\Users\Dell\Documents\week5_LLM_APPS"

@'
from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("week5_day4_task2")

MAX_MESSAGE_CHARS = 500

SESSIONS: dict[str, dict[str, Any]] = {
    "demo-session": {
        "session_id": "demo-session",
        "messages": [{"role": "assistant", "content": "Ready"}],
    }
}

ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5500",
]

app = FastAPI(title="Week 5 Day 4 - Errors & CORS")

# NOTE: Never combine allow_origins=["*"] with allow_credentials=True.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _error_code_for_status(status_code: int) -> str:
    mapping = {
        404: "not_found",
        413: "payload_too_large",
        502: "upstream_llm_failure",
    }
    return mapping.get(status_code, "http_error")


def _get_request_id(request: Request) -> str:
    req_id = getattr(request.state, "request_id", None)
    if req_id:
        return str(req_id)
    header_id = request.headers.get("x-request-id")
    return header_id if header_id else uuid.uuid4().hex[:4]


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:4]
    request.state.request_id = request_id
    start = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            json.dumps(
                {
                    "event": "request_error",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "origin": request.headers.get("origin"),
                    "status_code": 500,
                    "duration_ms": duration_ms,
                }
            )
        )
        raise

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        json.dumps(
            {
                "event": "request_complete",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "origin": request.headers.get("origin"),
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            }
        )
    )
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    request_id = _get_request_id(request)
    payload = {
        "error": _error_code_for_status(exc.status_code),
        "detail": exc.detail,
        "request_id": request_id,
    }
    return JSONResponse(
        status_code=exc.status_code,
        content=payload,
        headers={"X-Request-ID": request_id},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = _get_request_id(request)
    payload = {
        "error": "internal_server_error",
        "detail": "Unexpected server error",
        "request_id": request_id,
    }
    return JSONResponse(
        status_code=500,
        content=payload,
        headers={"X-Request-ID": request_id},
    )


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    simulate_upstream_failure: bool = False


@app.get("/sessions/{session_id}")
async def get_session(session_id: str) -> dict[str, Any]:
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@app.post("/chat")
async def chat_endpoint(payload: ChatRequest) -> dict[str, Any]:
    if payload.session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found")

    if len(payload.message) > MAX_MESSAGE_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Message too long (max {MAX_MESSAGE_CHARS} characters)",
        )

    if payload.simulate_upstream_failure:
        raise HTTPException(status_code=502, detail="Upstream LLM failure")

    SESSIONS[payload.session_id]["messages"].append(
        {"role": "user", "content": payload.message}
    )
    reply = f"Echo: {payload.message}"
    SESSIONS[payload.session_id]["messages"].append(
        {"role": "assistant", "content": reply}
    )
    return {"session_id": payload.session_id, "reply": reply}