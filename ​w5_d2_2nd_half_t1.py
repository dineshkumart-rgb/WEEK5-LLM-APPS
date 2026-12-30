import argparse
import json
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

WEATHER_DB = {
    "chennai": {"city": "Chennai", "temp_c": 31, "condition": "light rain", "raining": True},
    "bengaluru": {"city": "Bengaluru", "temp_c": 24, "condition": "partly cloudy", "raining": False},
    "mumbai": {"city": "Mumbai", "temp_c": 30, "condition": "humid breeze", "raining": False},
}


def get_weather(city: str) -> str:
    """Return weather data for a city from a small dictionary."""
    key = city.strip().lower()
    data = WEATHER_DB.get(
        key,
        {"city": city, "temp_c": 29, "condition": "clear sky", "raining": False},
    )
    return json.dumps(data)


WEATHER_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather details including temperature and rain status for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "Name of the city, for example Chennai.",
                    }
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }
]


def get_client() -> OpenAI | None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return None
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


def run_mock_tool_loop(question: str) -> None:
    messages = [{"role": "user", "content": question}]

    # Simulated first LLM response requesting a tool call
    tool_call_id = "call_weather_001"
    fn_name = "get_weather"
    fn_args = {"city": "Chennai"}

    print(f"Tool requested: {fn_name}({json.dumps(fn_args)})")

    messages.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tool_call_id,
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": json.dumps(fn_args),
                    },
                }
            ],
        }
    )

    tool_result = get_weather(**fn_args)
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": tool_result,
        }
    )

    weather_data = json.loads(tool_result)
    final_answer = (
        f"It is {weather_data['temp_c']} C with {weather_data['condition']} "
        f"in {weather_data['city']}."
    )
    print(f"Final: {final_answer}")


def run_live_tool_loop(question: str, client: OpenAI) -> None:
    model = "nvidia/nemotron-3.5-lightning:free"
    messages = [{"role": "user", "content": question}]

    first_resp = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=WEATHER_TOOL_SCHEMA,
        tool_choice="auto",
    )

    msg = first_resp.choices[0].message
    tool_calls = msg.tool_calls or []

    if not tool_calls:
        print("No tool_calls returned by live model; falling back to mock tool loop.")
        run_mock_tool_loop(question)
        return

    messages.append(
        {
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ],
        }
    )

    for tc in tool_calls:
        fn_name = tc.function.name
        raw_args = tc.function.arguments or "{}"
        args = json.loads(raw_args)
        print(f"Tool requested: {fn_name}({json.dumps(args)})")

        if fn_name == "get_weather":
            tool_output = get_weather(city=args.get("city", "Chennai"))
        else:
            tool_output = json.dumps({"error": f"Unknown tool: {fn_name}"})

        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": tool_output,
            }
        )

    second_resp = client.chat.completions.create(
        model=model,
        messages=messages,
    )
    final_text = (second_resp.choices[0].message.content or "").strip()
    print(f"Final: {final_text}")


def main(use_mock: bool) -> None:
    question = "Is it raining in Chennai?"
    client = None if use_mock else get_client()

    if use_mock or client is None:
        run_mock_tool_loop(question)
        return

    try:
        run_live_tool_loop(question, client)
    except Exception as exc:
        print(f"Live call failed ({exc}); running mock tool loop for verification.")
        run_mock_tool_loop(question)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Run tool loop with mock LLM response")
    args = parser.parse_args()
    main(use_mock=args.mock)