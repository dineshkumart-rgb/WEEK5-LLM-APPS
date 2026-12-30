import argparse
import json
import os
from typing import Any
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

ORDERS_DB = {
    "ORD-101": {"order_id": "ORD-101", "customer_id": "CUST-1", "status": "Shipped", "total": 2500},
    "ORD-102": {"order_id": "ORD-102", "customer_id": "CUST-2", "status": "Processing", "total": 1200},
}

CUSTOMERS_DB = {
    "CUST-1": {"customer_id": "CUST-1", "name": "Arun", "tier": "Gold"},
    "CUST-2": {"customer_id": "CUST-2", "name": "Meera", "tier": "Silver"},
}


def get_order_status(order_id: str) -> str:
    order = ORDERS_DB.get(order_id.upper())
    if not order:
        return json.dumps({"error": f"Order {order_id} not found"})
    return json.dumps(order)


def get_customer(customer_id: str) -> str:
    customer = CUSTOMERS_DB.get(customer_id.upper())
    if not customer:
        return json.dumps({"error": f"Customer {customer_id} not found"})
    return json.dumps(customer)


def calculate_discount(amount: float, percent: float) -> str:
    discount_amount = round(amount * (percent / 100.0), 2)
    final_amount = round(amount - discount_amount, 2)
    return json.dumps(
        {
            "amount": amount,
            "percent": percent,
            "discount_amount": discount_amount,
            "final_amount": final_amount,
        }
    )


TOOL_REGISTRY = {
    "get_order_status": get_order_status,
    "get_customer": get_customer,
    "calculate_discount": calculate_discount,
}

SPECIFIC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": (
                "Use ONLY when the user asks about the shipping or fulfillment status of a specific order ID. "
                "Returns JSON with order_id, customer_id, status, and total."
            ),
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "Order ID, e.g. ORD-101"}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer",
            "description": (
                "Use ONLY when the user asks for customer profile details (name or membership tier) for a customer ID. "
                "Returns JSON with customer_id, name, and tier."
            ),
            "parameters": {
                "type": "object",
                "properties": {"customer_id": {"type": "string", "description": "Customer ID, e.g. CUST-1"}},
                "required": ["customer_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_discount",
            "description": (
                "Use ONLY when computing a percentage discount on a monetary amount. "
                "Returns JSON with amount, percent, discount_amount, and final_amount."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "Original price or amount"},
                    "percent": {"type": "number", "description": "Discount percentage, e.g. 15"},
                },
                "required": ["amount", "percent"],
                "additionalProperties": False,
            },
        },
    },
]

VAGUE_TOOLS_DEMO = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Helper for numbers and records.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_discount",
            "description": "Calculate stuff.",
            "parameters": {
                "type": "object",
                "properties": {"amount": {"type": "number"}, "percent": {"type": "number"}},
                "required": ["amount", "percent"],
            },
        },
    },
]


def get_client() -> OpenAI | None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return None
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def mock_next_message(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
    if tools is VAGUE_TOOLS_DEMO:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_vague_1",
                    "type": "function",
                    "function": {
                        "name": "calculate_discount",
                        "arguments": json.dumps({"amount": 101, "percent": 0}),
                    },
                }
            ],
        }

    last_msg = messages[-1]
    if last_msg["role"] == "tool":
        payload = json.loads(last_msg["content"])
        if "status" in payload:
            return {"role": "assistant", "content": f"Order {payload['order_id']} is {payload['status']}."}
        if "name" in payload:
            return {"role": "assistant", "content": f"Customer {payload['name']} is on the {payload['tier']} tier."}
        if "final_amount" in payload:
            return {"role": "assistant", "content": f"Final price after discount is {payload['final_amount']}."}

    user_text = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "").lower()
    if "order" in user_text or "ord-" in user_text:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_ord",
                    "type": "function",
                    "function": {"name": "get_order_status", "arguments": json.dumps({"order_id": "ORD-101"})},
                }
            ],
        }
    if "customer" in user_text or "cust-" in user_text or "tier" in user_text:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_cust",
                    "type": "function",
                    "function": {"name": "get_customer", "arguments": json.dumps({"customer_id": "CUST-1"})},
                }
            ],
        }
    if "discount" in user_text or "%" in user_text:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_disc",
                    "type": "function",
                    "function": {"name": "calculate_discount", "arguments": json.dumps({"amount": 2000, "percent": 15})},
                }
            ],
        }
    return {
        "role": "assistant",
        "content": "A semaphore limits how many async tasks can run at the same time.",
    }


def run_tool_loop(
    question: str,
    client: OpenAI | None,
    tools: list[dict[str, Any]] = SPECIFIC_TOOLS,
    max_rounds: int = 5,
    use_mock: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    model = "nvidia/nemotron-3.5-lightning:free"

    for _round in range(max_rounds):
        if use_mock or client is None:
            assistant_msg = mock_next_message(messages, tools)
            messages.append(assistant_msg)
            tool_calls = assistant_msg.get("tool_calls") or []
            if not tool_calls:
                return assistant_msg.get("content") or "", messages
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                args = json.loads(tc["function"]["arguments"])
                fn = TOOL_REGISTRY.get(fn_name)
                result = fn(**args) if fn else json.dumps({"error": f"Unknown tool {fn_name}"})
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
            continue

        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        msg = resp.choices[0].message
        tool_calls = msg.tool_calls or []

        messages.append(
            {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ]
                if tool_calls
                else None,
            }
        )

        if not tool_calls:
            return (msg.content or "").strip(), messages

        for tc in tool_calls:
            fn_name = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            fn = TOOL_REGISTRY.get(fn_name)
            result = fn(**args) if fn else json.dumps({"error": f"Unknown tool {fn_name}"})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "Max tool rounds reached without final text.", messages


def main(use_mock: bool) -> None:
    client = None if use_mock else get_client()
    questions = [
        "What is the status of order ORD-101?",
        "Who is customer CUST-1 and what is their tier?",
        "Calculate a 15% discount on 2000.",
        "Check order ORD-102 status for me.",
        "Explain asyncio semaphore in one sentence.",
    ]

    all_conversations: list[list[dict[str, Any]]] = []
    for idx, q in enumerate(questions, start=1):
        try:
            answer, convo = run_tool_loop(q, client=client, use_mock=use_mock)
        except Exception as exc:
            print(f"[Q{idx} live fallback -> mock: {exc}]")
            answer, convo = run_tool_loop(q, client=None, use_mock=True)
        print(f"Q{idx}: {q}\nA{idx}: {answer}\n")
        all_conversations.append(convo)

    print("=== BONUS: VAGUE DESCRIPTION DEMO ===")
    _, vague_convo = run_tool_loop(
        "What is the status of order ORD-101?",
        client=None,
        tools=VAGUE_TOOLS_DEMO,
        max_rounds=1,
        use_mock=True,
    )
    vague_tool_calls = next(
        (m.get("tool_calls") for m in reversed(vague_convo) if m.get("tool_calls")),
        None,
    )
    print("Vague tool call:", vague_tool_calls)
    print("Fix: Specify exact domain, inputs, and return schema in each tool description.\n")

    print("=== FULL MESSAGE LIST (5 QUESTIONS) ===")
    print(json.dumps(all_conversations, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Run tool loop offline with mock responses")
    args = parser.parse_args()
    main(use_mock=args.mock)