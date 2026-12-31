import os
import uuid
from typing import Any
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning:free"

app = FastAPI(title="Week 5 Day 3 - FastAPI & Pydantic Demo", version="1.0.0")

# In-memory session store for demonstration
SESSIONS: dict[str, list[dict[str, str]]] = {
    "demo-session": [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi! How can I help you today?"},
    ]
}


# Bonus: Middleware adding X-Request-ID header to every response
@app.middleware("http")
async def add_request_id_header(request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


class ChatRequest(BaseModel):
    session_id: str = Field(default="demo-session", min_length=1, max_length=100)
    message: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    turns: int
    model: str


def generate_reply(message: str) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key:
        try:
            client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
            resp = client.chat.completions.create(
                model=DEFAULT_MODEL,
                messages=[
                    {"role": "system", "content": "You are a concise, helpful assistant."},
                    {"role": "user", "content": message},
                ],
                max_tokens=200,
            )
            content = (resp.choices[0].message.content or "").strip()
            if content:
                return content
        except Exception as exc:
            return f"[Fallback response due to API limit: {exc}] Echo: {message}"
    return f"[Mock response] Received: {message}"


@app.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return {
        "session_id": session_id,
        "message_count": len(SESSIONS[session_id]),
        "messages": SESSIONS[session_id],
    }


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    # 1. model_validate(): ensures incoming dict/data matches ChatRequest schema & constraints
    validated = ChatRequest.model_validate(payload.model_dump())

    history = SESSIONS.setdefault(validated.session_id, [])
    history.append({"role": "user", "content": validated.message})

    reply_text = generate_reply(validated.message)
    history.append({"role": "assistant", "content": reply_text})

    response_obj = ChatResponse(
        session_id=validated.session_id,
        reply=reply_text,
        turns=len(history),
        model=DEFAULT_MODEL,
    )

    # 2. model_dump(): serializes the Pydantic model into a plain Python dict for logging/storage
    _serialized_for_log: dict[str, Any] = response_obj.model_dump()
    return response_obj


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("week5_day3_2nd_half_task2_fastapi_models:app", host="127.0.0.1", port=8000, reload=True)