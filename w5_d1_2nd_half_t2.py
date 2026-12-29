import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import tiktoken
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "pricing_config.json"
DB_PATH = BASE_DIR / "usage_logs.db"

MODEL = "nvidia/nemotron-3.5-lightning:free"

app = FastAPI(title="Week 5 Token Counting & Cost Tracking")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS usage_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                date_utc TEXT NOT NULL,
                model TEXT NOT NULL,
                estimated_tokens INTEGER NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL
            )
            """
        )
        conn.commit()


init_db()


def get_encoding(model: str):
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(messages: List[dict], model: str) -> int:
    enc = get_encoding(model)
    total = 0
    for msg in messages:
        total += 4
        for k, v in msg.items():
            if isinstance(v, str):
                total += len(enc.encode(v))
            if k == "name":
                total -= 1
    total += 2
    return total


def compute_cost(prompt_tokens: int, completion_tokens: int, model: str, cfg: dict) -> float:
    model_cfg = cfg.get("models", {}).get(model, {})
    in_rate = float(model_cfg.get("input_per_1m", 0.0))
    out_rate = float(model_cfg.get("output_per_1m", 0.0))
    cost = (prompt_tokens / 1_000_000) * in_rate + (completion_tokens / 1_000_000) * out_rate
    return round(cost, 6)


def get_today_usage(date_utc: str) -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            """
            SELECT COALESCE(SUM(total_tokens), 0), COALESCE(SUM(cost_usd), 0.0), COUNT(*)
            FROM usage_logs
            WHERE date_utc = ?
            """,
            (date_utc,),
        ).fetchone()
    return {
        "date_utc": date_utc,
        "total_tokens": int(row[0]),
        "total_cost_usd": round(float(row[1]), 6),
        "calls": int(row[2]),
    }


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: Optional[List[ChatMessage]] = None
    prompt: Optional[str] = None
    model: str = MODEL


@app.post("/chat")
def chat(req: ChatRequest):
    cfg = load_config()
    model = req.model or MODEL

    if req.messages:
        messages = [m.model_dump() for m in req.messages]
    elif req.prompt:
        messages = [{"role": "user", "content": req.prompt}]
    else:
        raise HTTPException(status_code=400, detail="Provide 'messages' or 'prompt'.")

    now = datetime.now(timezone.utc)
    today_str = now.strftime("%Y-%m-%d")
    today_stats = get_today_usage(today_str)

    budget_limit = float(cfg.get("daily_budget_usd", 1.0))
    if today_stats["total_cost_usd"] >= budget_limit:
        raise HTTPException(status_code=429, detail="Daily budget limit exceeded.")

    model_cfg = cfg.get("models", {}).get(model, {})
    context_limit = int(model_cfg.get("context_limit", cfg.get("default_context_limit", 128000)))

    estimated_input_tokens = count_tokens(messages, model)
    if estimated_input_tokens > context_limit:
        raise HTTPException(
            status_code=400,
            detail=f"Request exceeds context limit ({estimated_input_tokens} > {context_limit}).",
        )

    response = client.chat.completions.create(
        model=model,
        messages=messages,
    )

    usage = response.usage
    prompt_tokens = int(usage.prompt_tokens) if usage and usage.prompt_tokens is not None else estimated_input_tokens
    completion_tokens = int(usage.completion_tokens) if usage and usage.completion_tokens is not None else 0
    total_tokens = int(usage.total_tokens) if usage and usage.total_tokens is not None else (prompt_tokens + completion_tokens)

    cost_usd = compute_cost(prompt_tokens, completion_tokens, model, cfg)

    if today_stats["total_cost_usd"] + cost_usd > budget_limit:
        raise HTTPException(status_code=429, detail="Daily budget limit exceeded.")

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO usage_logs
            (timestamp, date_utc, model, estimated_tokens, prompt_tokens, completion_tokens, total_tokens, cost_usd)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now.isoformat(),
                today_str,
                model,
                estimated_input_tokens,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                cost_usd,
            ),
        )
        conn.commit()

    reply_text = response.choices[0].message.content
    summary_line = f"Estimated input tokens: {estimated_input_tokens} | Actual: {prompt_tokens} | Cost: ${cost_usd:.4f}"

    return {
        "summary": summary_line,
        "reply": reply_text,
        "usage": {
            "estimated_input_tokens": estimated_input_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": cost_usd,
        },
    }


@app.get("/usage")
def usage_today():
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return get_today_usage(today_str)