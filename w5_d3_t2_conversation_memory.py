import argparse
import json
import os
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning:free"
HISTORY_FILE = Path("conversation_history.json")


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        text = "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in messages)
        return len(enc.encode(text))
    except Exception:
        serialized = json.dumps(messages, ensure_ascii=False)
        return max(1, len(serialized) // 4)


class Conversation:
    def __init__(self, system_prompt: str = "You are a helpful, concise assistant.") -> None:
        self.messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    def add_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})

    def reset(self) -> None:
        """Clear history while keeping the system prompt."""
        system_msg = next(
            (m for m in self.messages if m.get("role") == "system"),
            {"role": "system", "content": "You are a helpful, concise assistant."},
        )
        self.messages = [dict(system_msg)]

    def token_count(self) -> int:
        return estimate_tokens(self.messages)

    def save_json(self, filepath: Path = HISTORY_FILE) -> None:
        filepath.write_text(json.dumps(self.messages, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_json(cls, filepath: Path = HISTORY_FILE) -> "Conversation":
        data = json.loads(filepath.read_text(encoding="utf-8"))
        conv = cls()
        conv.messages = data
        return conv


def get_client() -> OpenAI | None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return None
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def mock_reply(messages: list[dict[str, str]]) -> str:
    last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "").lower()
    joined = " ".join(m["content"].lower() for m in messages if m["role"] == "user")

    if "what is my name" in last_user:
        if "my name is arun" in joined and len([m for m in messages if m["role"] == "user"]) > 1:
            return "Your name is Arun."
        return "I don't know your name because I don't have previous conversation history."
    if "my name is arun" in last_user:
        return "Nice to meet you, Arun!"
    if "favorite language" in last_user or "python" in last_user:
        return "Got it, I'll remember that Python is your favorite language."
    if "what did i tell you" in last_user or "summarize" in last_user:
        return "You told me your name is Arun and your favorite language is Python."
    if "role" in last_user:
        return "You are learning LLM application development with Python."
    return "Understood."


def ask_stateless(prompt: str, client: OpenAI | None, use_mock: bool) -> str:
    messages = [{"role": "user", "content": prompt}]
    if use_mock or client is None:
        return mock_reply(messages)
    try:
        resp = client.chat.completions.create(model=DEFAULT_MODEL, messages=messages)
        return (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        return f"[fallback mock due to {exc}] " + mock_reply(messages)


def send_turn(conv: Conversation, user_input: str, client: OpenAI | None, use_mock: bool) -> str:
    cleaned = user_input.strip()
    if cleaned == "/reset":
        conv.reset()
        tokens = conv.token_count()
        print(f"[COMMAND] /reset -> History cleared except system prompt. Tokens: {tokens}")
        return "[System prompt retained]"

    conv.add_user(cleaned)
    if use_mock or client is None:
        reply = mock_reply(conv.messages)
    else:
        try:
            resp = client.chat.completions.create(model=DEFAULT_MODEL, messages=conv.messages)
            reply = (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            reply = mock_reply(conv.messages)
            print(f"[Live fallback -> mock: {exc}]")

    conv.add_assistant(reply)
    tokens = conv.token_count()
    print(f"User: {cleaned}")
    print(f"Assistant: {reply}")
    print(f"Tokens in history after turn: {tokens}\n")
    return reply


def main(use_mock: bool) -> None:
    client = None if use_mock else get_client()

    print("=== 1. STATELESS LLM PROOF (NO HISTORY) ===")
    r1 = ask_stateless("My name is Arun", client=client, use_mock=use_mock)
    print(f"Call 1 - User: My name is Arun\nCall 1 - Assistant: {r1}")
    r2 = ask_stateless("What is my name?", client=client, use_mock=use_mock)
    print(f"Call 2 - User: What is my name?\nCall 2 - Assistant: {r2}\n")

    print("=== 2. 6-TURN CONVERSATION WITH MEMORY ===")
    conv = Conversation(system_prompt="You are a helpful AI tutor. Keep answers brief.")
    turns = [
        "My name is Arun.",
        "My favorite language is Python.",
        "What is my name?",
        "What is my favorite language?",
        "Summarize what you know about me in one line.",
        "Confirm my name and language one last time.",
    ]
    for i, turn in enumerate(turns, start=1):
        print(f"--- Turn {i} ---")
        send_turn(conv, turn, client=client, use_mock=use_mock)

    print("=== 3. SAVE & LOAD JSON ===")
    conv.save_json(HISTORY_FILE)
    loaded = Conversation.load_json(HISTORY_FILE)
    print(f"Saved {len(conv.messages)} messages to {HISTORY_FILE}; loaded {len(loaded.messages)} messages.")
    print(f"Loaded token count: {loaded.token_count()}\n")

    print("=== 4. BONUS: /reset COMMAND ===")
    send_turn(loaded, "/reset", client=client, use_mock=use_mock)
    print("Messages after /reset:", json.dumps(loaded.messages, indent=2))
    send_turn(loaded, "What is my name?", client=client, use_mock=use_mock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Run offline with mock responses")
    args = parser.parse_args()
    main(use_mock=args.mock)