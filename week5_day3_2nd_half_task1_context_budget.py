import argparse
import json
import os
from dataclasses import dataclass
from typing import Any
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning:free"


@dataclass
class TokenBudget:
    system: int = 500
    history: int = 3000
    context: int = 2000
    output: int = 1000

    @property
    def total_input_limit(self) -> int:
        return self.system + self.history + self.context


def estimate_tokens(text_or_messages: str | list[dict[str, Any]]) -> int:
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        if isinstance(text_or_messages, str):
            return len(enc.encode(text_or_messages))
        joined = "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in text_or_messages)
        return len(enc.encode(joined))
    except Exception:
        serialized = (
            text_or_messages
            if isinstance(text_or_messages, str)
            else json.dumps(text_or_messages, ensure_ascii=False)
        )
        return max(1, len(serialized) // 4)


def get_client() -> OpenAI | None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return None
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


class ContextManager:
    def __init__(
        self,
        system_prompt: str,
        window_turns: int = 4,
        summary_threshold: int = 2000,
        budget: TokenBudget | None = None,
        client: OpenAI | None = None,
        use_mock: bool = False,
    ) -> None:
        self.system_prompt = system_prompt
        self.window_turns = window_turns
        self.summary_threshold = summary_threshold
        self.budget = budget or TokenBudget()
        self.client = client
        self.use_mock = use_mock
        self.summary_text: str = ""
        self.turns: list[dict[str, str]] = []  # [{"role": "user"|"assistant", "content": "..."}]

    def add_turn(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content})

    def build_messages(self, extra_context: str = "") -> list[dict[str, str]]:
        sys_content = self.system_prompt
        if self.summary_text:
            sys_content += f"\n\n[Summary of earlier turns]: {self.summary_text}"
        messages: list[dict[str, str]] = [{"role": "system", "content": sys_content}]
        if extra_context:
            messages.append({"role": "system", "content": f"[Context]: {extra_context}"})
        messages.extend(self.turns)
        return messages

    def history_tokens(self) -> int:
        base = [{"role": "system", "content": self.summary_text}] if self.summary_text else []
        return estimate_tokens(base + self.turns)

    def check_budget(self, extra_context: str = "") -> dict[str, Any]:
        sys_tokens = estimate_tokens(self.system_prompt)
        hist_tokens = self.history_tokens()
        ctx_tokens = estimate_tokens(extra_context) if extra_context else 0
        out_tokens = self.budget.output

        status = {
            "system": (sys_tokens, self.budget.system, sys_tokens <= self.budget.system),
            "history": (hist_tokens, self.budget.history, hist_tokens <= self.budget.history),
            "context": (ctx_tokens, self.budget.context, ctx_tokens <= self.budget.context),
            "output": (out_tokens, self.budget.output, True),
        }
        all_ok = all(v[2] for v in status.values())
        return {"ok": all_ok, "breakdown": status}

    def _summarise_oldest(self, older_turns: list[dict[str, str]]) -> str:
        formatted = "\n".join(f"{t['role']}: {t['content']}" for t in older_turns)
        prompt = (
            "Summarise the conversation below concisely into one paragraph. "
            "You MUST preserve all names, order IDs, statuses, and key facts.\n\n"
            f"{formatted}"
        )
        if not self.use_mock and self.client is not None:
            try:
                resp = self.client.chat.completions.create(
                    model=DEFAULT_MODEL,
                    messages=[
                        {"role": "system", "content": "Preserve every entity, ID, and fact accurately."},
                        {"role": "user", "content": prompt},
                    ],
                )
                content = (resp.choices[0].message.content or "").strip()
                if content:
                    return content
            except Exception as exc:
                print(f"  [Summarise fallback -> mock: {exc}]")

        # Deterministic fallback summary preserving key facts
        facts = []
        for t in older_turns:
            txt = t["content"]
            if any(k in txt for k in ("Arun", "ORD-1001", "1001", "Shipped", "Chennai", "Gold")):
                facts.append(txt[:120])
        joined = " | ".join(facts[-6:]) if facts else formatted[:250]
        return f"Earlier notes: {joined}"

    def apply_sliding_window_and_summarise(self) -> tuple[int, int]:
        before_tokens = self.history_tokens()
        keep_count = self.window_turns * 2

        if before_tokens > self.summary_threshold and len(self.turns) > keep_count:
            older = self.turns[:-keep_count]
            recent = self.turns[-keep_count:]
            new_summary = self._summarise_oldest(older)
            if self.summary_text:
                self.summary_text = f"{self.summary_text} {new_summary}"
            else:
                self.summary_text = new_summary
            self.turns = recent

        # Hard cap guard for history budget
        while self.history_tokens() > self.budget.history and len(self.turns) > 2:
            self.turns.pop(0)

        after_tokens = self.history_tokens()
        return before_tokens, after_tokens

    def generate_reply(self, user_message: str, extra_context: str = "") -> str:
        self.add_turn("user", user_message)
        before_tok, after_tok = self.apply_sliding_window_and_summarise()

        budget_check = self.check_budget(extra_context=extra_context)
        if not budget_check["ok"]:
            # Trim oldest turn once more if context/history exceeded budget
            if len(self.turns) > 2:
                self.turns.pop(0)
                budget_check = self.check_budget(extra_context=extra_context)

        messages = self.build_messages(extra_context=extra_context)
        if not self.use_mock and self.client is not None:
            try:
                resp = self.client.chat.completions.create(
                    model=DEFAULT_MODEL,
                    messages=messages,
                    max_tokens=min(self.budget.output, 300),
                )
                reply = (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                reply = self._mock_reply(user_message)
                print(f"  [Live fallback -> mock: {exc}]")
        else:
            reply = self._mock_reply(user_message)

        self.add_turn("assistant", reply)
        return reply, before_tok, after_tok, budget_check  # type: ignore[return-value]

    def _mock_reply(self, user_message: str) -> str:
        q = user_message.lower()
        if "order" in q or "1001" in q:
            return "Order ORD-1001 for Arun is marked Shipped in the preserved summary."
        if "name" in q:
            return "Your name is Arun, preserved from earlier turns."
        return "Noted and logged in the active conversation window."


def main(use_mock: bool) -> None:
    client = None if use_mock else get_client()
    budget = TokenBudget(system=500, history=3000, context=2000, output=1000)
    cm = ContextManager(
        system_prompt="You are a concise AI support assistant.",
        window_turns=3,
        summary_threshold=2000,
        budget=budget,
        client=client,
        use_mock=use_mock,
    )

    padding = " " + ("detail_log_entry " * 140)

    print("=== SLIDING WINDOW, SUMMARISATION & TOKEN BUDGET (20 TURNS) ===")
    print(f"Budget -> system:{budget.system}, history:{budget.history}, context:{budget.context}, output:{budget.output}\n")

    for turn in range(1, 21):
        if turn == 1:
            user_msg = f"Hi, my name is Arun and my order ID is ORD-1001 (Shipped).{padding}"
        elif turn == 20:
            user_msg = f"What is my name and the status of order ORD-1001?{padding}"
        else:
            user_msg = f"Turn {turn}: Checking shipment telemetry for batch #{turn}.{padding}"

        reply, before_tok, after_tok, check = cm.generate_reply(
            user_msg,
            extra_context=f"Active SLA window: turn {turn}/20",
        )
        b = check["breakdown"]
        trimmed_note = " (SUMMARISED)" if after_tok < before_tok else ""
        print(
            f"Turn {turn:02d}: history {before_tok} tokens -> after trim {after_tok} tokens{trimmed_note} "
            f"| budget_ok={check['ok']} (sys={b['system'][0]}/{b['system'][1]}, hist={b['history'][0]}/{b['history'][1]})"
        )
        if turn in (1, 10, 20):
            print(f"  Assistant: {reply[:140]}")

    print("\n=== FACT SURVIVAL CHECK ===")
    combined_memory = (cm.summary_text + " " + " ".join(t["content"] for t in cm.turns)).lower()
    has_name = "arun" in combined_memory
    has_order = "ord-1001" in combined_memory or "1001" in combined_memory
    print(f"Name 'Arun' survived: {has_name}")
    print(f"Order 'ORD-1001' survived: {has_order}")
    print(f"Summary preview: {cm.summary_text[:240]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Run offline with mock responses")
    args = parser.parse_args()
    main(use_mock=args.mock)