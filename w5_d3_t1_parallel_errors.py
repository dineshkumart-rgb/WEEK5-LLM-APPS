import argparse
import asyncio
import json
import os
from typing import Any
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

ORDERS_DB = {
    "1001": {"order_id": "1001", "customer_id": "5", "status": "Shipped", "total": 2500},
    "1002": {"order_id": "1002", "customer_id": "8", "status": "Processing", "total": 1200},
}

CUSTOMERS_DB = {
    "5": {"customer_id": "5", "name": "Arun", "tier": "Gold"},
    "8": {"customer_id": "8", "name": "Meera", "tier": "Silver"},
}


async def get_order_status(order_id: str) -> str:
    await asyncio.sleep(0.2)
    order_key = str(order_id).strip()
    if not order_key.isdigit():
        return json.dumps({"error": f"Invalid order_id '{order_id}'. Expected a numeric order ID."})
    order = ORDERS_DB.get(order_key)
    if not order:
        return json.dumps({"error": f"Order {order_key} not found"})
    return json.dumps(order)


async def get_customer(customer_id: str) -> str:
    await asyncio.sleep(0.2)
    cust_key = str(customer_id).strip()
    if not cust_key.isdigit():
        return json.dumps({"error": f"Invalid customer_id '{customer_id}'. Expected a numeric customer ID."})
    customer = CUSTOMERS_DB.get(cust_key)
    if not customer:
        return json.dumps({"error": f"Customer {cust_key} not found"})
    return json.dumps(customer)


TOOL_REGISTRY = {
    "get_order_status": get_order_status,
    "get_customer": get_customer,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Use ONLY when checking the status of a specific numeric order ID (e.g., '1001'). Returns order JSON or an error JSON.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "Numeric order ID, e.g. 1001"}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer",
            "description": "Use ONLY when looking up customer profile details by numeric customer ID (e.g., '5'). Returns customer JSON or an error JSON.",
            "parameters": {
                "type": "object",
                "properties": {"customer_id": {"type": "string", "description": "Numeric customer ID, e.g. 5"}},
                "required": ["customer_id"],
                "additionalProperties": False,
            },
        },
    },
]


async def execute_tool_call(tc: dict[str, Any]) -> dict[str, Any]:
    """Execute one tool call safely and always return a tool message with tool_call_id."""
    call_id = tc["id"]
    fn_name = tc["function"]["name"]
    raw_args = tc["function"]["arguments"]

    fn = TOOL_REGISTRY.get(fn_name)
    if not fn:
        return {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps({"error": f"Tool '{fn_name}' does not exist"}),
        }

    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        if not isinstance(args, dict):
            raise ValueError("Arguments must be a JSON object")
    except Exception as exc:
        return {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps({"error": f"Invalid JSON arguments for '{fn_name}': {exc}"}),
        }

    try:
        result = await fn(**args)
    except TypeError as exc:
        result = json.dumps({"error": f"Invalid argument(s) for '{fn_name}': {exc}"})
    except Exception as exc:
        result = json.dumps({"error": f"Tool '{fn_name}' failed: {exc}"})

    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": result,
    }


def mock_model_reply(messages: list[dict[str, Any]]) -> dict[str, Any]:
    last = messages[-1]
    if last["role"] == "tool":
        # Summarize all tool results from the latest round
        tool_msgs = []
        for m in reversed(messages):
            if m["role"] == "tool":
                tool_msgs.append(json.loads(m["content"]))
            else:
                break
        tool_msgs.reverse()

        errors = [t["error"] for t in tool_msgs if "error" in t]
        if errors:
            return {
                "role": "assistant",
                "content": (
                    f"I'm sorry, I couldn't complete that request ({'; '.join(errors)}). "
                    "Please check and provide a valid ID or request."
                ),
            }
        parts = []
        for t in tool_msgs:
            if "status" in t:
                parts.append(f"Order {t['order_id']} is {t['status']} (total: {t['total']}).")
            elif "name" in t:
                parts.append(f"Customer {t['customer_id']} is {t['name']} ({t['tier']} tier).")
        return {"role": "assistant", "content": " ".join(parts)}

    user_text = last["content"].lower()
    if "1001" in user_text and "1002" in user_text and "5" in user_text:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_order_status", "arguments": json.dumps({"order_id": "1001"})}},
                {"id": "call_2", "type": "function", "function": {"name": "get_order_status", "arguments": json.dumps({"order_id": "1002"})}},
                {"id": "call_3", "type": "function", "function": {"name": "get_customer", "arguments": json.dumps({"customer_id": "5"})}},
            ],
        }
    return {"role": "assistant", "content": "Please provide an order ID or customer ID."}


async def run_parallel_case(
    title: str,
    user_prompt: str,
    client: AsyncOpenAI | None = None,
    forced_tool_calls: list[dict[str, Any]] | None = None,
    use_mock: bool = False,
) -> None:
    print(f"=== {title} ===")
    print(f"User: {user_prompt}")
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]

    if forced_tool_calls is not None:
        assistant_msg = {"role": "assistant", "content": None, "tool_calls": forced_tool_calls}
    elif use_mock or client is None:
        assistant_msg = mock_model_reply(messages)
    else:
        resp = await client.chat.completions.create(
            model="nvidia/nemotron-3.5-lightning:free",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        msg = resp.choices[0].message
        assistant_msg = {
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in (msg.tool_calls or [])
            ]
            if msg.tool_calls
            else None,
        }

    messages.append(assistant_msg)
    tool_calls = assistant_msg.get("tool_calls") or []
    print(f"Tool calls in one round: {len(tool_calls)}")

    if tool_calls:
        # Execute all independent tools concurrently
        tool_results = await asyncio.gather(*(execute_tool_call(tc) for tc in tool_calls))
        for tr in tool_results:
            print(f"  Tool result ({tr['tool_call_id']}): {tr['content']}")
        messages.extend(tool_results)

        # Send tool results back to the model for recovery / final answer
        if use_mock or client is None or forced_tool_calls is not None:
            final_msg = mock_model_reply(messages)
        else:
            resp2 = await client.chat.completions.create(
                model="nvidia/nemotron-3.5-lightning:free",
                messages=messages,
                tools=TOOLS,
            )
            final_msg = {"role": "assistant", "content": resp2.choices[0].message.content or ""}
        messages.append(final_msg)
        print(f"Assistant: {final_msg['content']}\n")
    else:
        print(f"Assistant: {assistant_msg.get('content')}\n")


async def main(use_mock: bool) -> None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    client = None if (use_mock or not api_key) else AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    # Main parallel tool call test (3 tools in one round)
    try:
        await run_parallel_case(
            "PARALLEL TOOL CALLS",
            "Status of orders 1001 and 1002 and customer 5",
            client=client,
            use_mock=use_mock,
        )
    except Exception as exc:
        print(f"[Live fallback -> mock: {exc}]\n")
        await run_parallel_case(
            "PARALLEL TOOL CALLS (MOCK)",
            "Status of orders 1001 and 1002 and customer 5",
            client=None,
            use_mock=True,
        )

    # 4 Required Error Cases
    error_cases = [
        (
            "ERROR CASE 1: Unknown Order",
            "What is the status of order 9999?",
            [{"id": "err_1", "type": "function", "function": {"name": "get_order_status", "arguments": json.dumps({"order_id": "9999"})}}],
        ),
        (
            "ERROR CASE 2: Invalid Argument (Non-numeric / Wrong Key)",
            "Check order ABC!",
            [{"id": "err_2", "type": "function", "function": {"name": "get_order_status", "arguments": json.dumps({"order_id": "ABC"})}}],
        ),
        (
            "ERROR CASE 3: Invalid JSON / Wrong Parameter Name",
            "Check order 1001 with wrong arg",
            [{"id": "err_3", "type": "function", "function": {"name": "get_order_status", "arguments": json.dumps({"wrong_key": "1001"})}}],
        ),
        (
            "ERROR CASE 4: Non-existent Tool Name",
            "Delete order 1001",
            [{"id": "err_4", "type": "function", "function": {"name": "delete_order", "arguments": json.dumps({"order_id": "1001"})}}],
        ),
    ]

    for title, prompt, forced_calls in error_cases:
        await run_parallel_case(title, prompt, client=None, forced_tool_calls=forced_calls, use_mock=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Run offline with mock LLM responses")
    args = parser.parse_args()
    asyncio.run(main(use_mock=args.mock))