import json
import os
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openrouter/free"


def ask_openrouter(prompt: str, system: str = "Be clear and short.", model: str = DEFAULT_MODEL) -> dict:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing in .env")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }

    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost",
            "X-Title": "Week 5 Task 1",
        },
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    answer = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    return {
        "model": data.get("model", model),
        "usage": usage,
        "answer": answer,
    }


def ask_gemini(prompt: str, system: str = "Be clear and short.") -> dict:
    return ask_openrouter(prompt=prompt, system=system, model=DEFAULT_MODEL)


def ask_openai(prompt: str, system: str = "Be clear and short.") -> dict:
    return ask_openrouter(prompt=prompt, system=system, model=DEFAULT_MODEL)


def ask_claude(prompt: str, system: str = "Be clear and short.") -> dict:
    return ask_openrouter(prompt=prompt, system=system, model=DEFAULT_MODEL)

questions = [
    "Explain RAG in two short sentences.",
    "What is the difference between temperature and top_p?",
    "Give one reason to use streaming in production LLM apps.",
]

for i, q in enumerate(questions, 1):
    res = ask_openai(q)
    print(f"\n--- Week 5 Task 1 | Q{i}: {q} ---")
    print("Model:", res["model"])
    print("Usage:", res["usage"])
    print("Answer:", res["answer"])