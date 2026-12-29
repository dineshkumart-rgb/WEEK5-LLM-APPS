import asyncio
import json
import os
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="Week 5 SSE Streaming Endpoint")

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

MODEL = "nvidia/nemotron-3.5-lightning:free"


class ChatRequest(BaseModel):
    prompt: str


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>SSE Stream Test</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 720px; margin: 40px auto; padding: 0 16px; }
    textarea { width: 100%; height: 80px; }
    button { padding: 8px 16px; margin-top: 8px; cursor: pointer; }
    #output { white-space: pre-wrap; background: #111; color: #0f0; padding: 16px; border-radius: 8px; min-height: 160px; margin-top: 16px; }
  </style>
</head>
<body>
  <h2>FastAPI SSE Streaming Test</h2>
  <textarea id="prompt">Explain Server-Sent Events in 3 short points.</textarea><br />
  <button id="sendBtn" onclick="startStream()">Send Stream</button>
  <div id="output"></div>

  <script>
    async function startStream() {
      const out = document.getElementById("output");
      const btn = document.getElementById("sendBtn");
      const prompt = document.getElementById("prompt").value;

      out.textContent = "";
      btn.disabled = true;

      const controller = new AbortController();
      const response = await fetch("/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt }),
        signal: controller.signal,
      });

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          const events = buffer.split("\\n\\n");
          buffer = events.pop();

          for (const evt of events) {
            const line = evt.trim();
            if (!line.startsWith("data:")) continue;
            const payload = line.slice(5).trim();
            if (payload === "[DONE]") {
              out.textContent += "\\n[DONE]";
              return;
            }
            try {
              const parsed = JSON.parse(payload);
              if (parsed.token) out.textContent += parsed.token;
            } catch {
              out.textContent += payload;
            }
          }
        }
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


async def sse_generator(prompt: str, request: Request):
    try:
        stream = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )

        async for chunk in stream:
            if await request.is_disconnected():
                break

            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                payload = json.dumps({"token": delta})
                yield f"data: {payload}\n\n"
                await asyncio.sleep(0)

    except asyncio.CancelledError:
        return
    except Exception as exc:
        err_payload = json.dumps({"error": str(exc)})
        yield f"data: {err_payload}\n\n"
    finally:
        if not await request.is_disconnected():
            yield "data: [DONE]\n\n"


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    return StreamingResponse(
        sse_generator(req.prompt, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )