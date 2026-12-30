import os
from dotenv import load_dotenv
from openai import OpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

load_dotenv()


class MockAPIError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def is_retryable_error(exc: BaseException) -> bool:
    """Retry only on HTTP 429 (rate limit) and 5xx server errors."""
    status = getattr(exc, "status_code", None)
    if status is None and hasattr(exc, "response") and exc.response is not None:
        status = getattr(exc.response, "status_code", None)

    if status == 429:
        return True
    if isinstance(status, int) and 500 <= status < 600:
        return True
    return False


def log_retry_attempt(retry_state) -> None:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    status = getattr(exc, "status_code", "err")
    sleep_time = retry_state.next_action.sleep if retry_state.next_action else 0
    print(f"Attempt {retry_state.attempt_number} failed ({status}) -> wait {sleep_time:.0f} s")


@retry(
    retry=retry_if_exception(is_retryable_error),
    wait=wait_exponential(min=1, max=20),
    stop=stop_after_attempt(5),
    before_sleep=log_retry_attempt,
    reraise=True,
)
def call_llm_with_retry(llm_fn):
    return llm_fn()


def run_mock_429_test() -> None:
    print("=== Test 1: Mock 429 (fails twice, succeeds on 3rd attempt) ===")
    attempts = {"count": 0}

    def mock_llm():
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise MockAPIError(429, "Too Many Requests")
        return "Mock LLM response: rate limit handled."

    result = call_llm_with_retry(mock_llm)
    print(f"Attempt {attempts['count']} succeeded")
    print(f"Result: {result}\n")


def run_non_retryable_tests() -> None:
    print("=== Test 2: Non-retryable errors (400 and 401 must NOT retry) ===")
    for code in (400, 401):
        attempts = {"count": 0}

        def failing_llm(status=code):
            attempts["count"] += 1
            raise MockAPIError(status, f"Simulated HTTP {status}")

        try:
            call_llm_with_retry(failing_llm)
        except MockAPIError as exc:
            print(
                f"Status {exc.status_code} did NOT retry "
                f"(total attempts: {attempts['count']}, expected: 1)"
            )
            assert attempts["count"] == 1, f"Expected 1 attempt for {code}"
    print()


def get_openrouter_client() -> OpenAI | None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return None
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


if __name__ == "__main__":
    run_mock_429_test()
    run_non_retryable_tests()

    # Optional live OpenRouter call wrapped with the same retry policy
    client = get_openrouter_client()
    if client:
        print("=== Optional Live OpenRouter Call ===")

        def live_call():
            resp = client.chat.completions.create(
                model="nvidia/nemotron-3.5-lightning:free",
                messages=[{"role": "user", "content": "Say OK in one word."}],
                max_tokens=10,
            )
            return resp.choices[0].message.content

        try:
            print("Live reply:", call_llm_with_retry(live_call))
        except Exception as e:
            print("Live call skipped/failed:", e)