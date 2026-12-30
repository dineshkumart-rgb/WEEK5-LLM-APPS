import argparse
import asyncio
import os
import time
from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

load_dotenv()

QUESTIONS = [
    "What is an LLM in one sentence?",
    "Define temperature in decoding.",
    "Why use exponential backoff?",
    "What does HTTP 429 mean?",
    "Difference between sync and async I/O?",
    "What is a semaphore in asyncio?",
    "Why use return_exceptions=True?",
    "What is token estimation used for?",
    "Explain prompt caching briefly.",
    "What is SSE in streaming APIs?",
]


def get_async_client() -> AsyncOpenAI | None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return None
    return AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


async def ask(
    q: str,
    client: AsyncOpenAI | None,
    semaphore: asyncio.Semaphore | None = None,
    fail_index: int | None = None,
    index: int = 0,
    use_mock: bool = False,
) -> dict:
    start = time.perf_counter()

    async def _run() -> str:
        if fail_index is not None and index == fail_index:
            await asyncio.sleep(0.3)
            raise RuntimeError("Simulated API error (partial failure)")

        if use_mock or client is None:
            await asyncio.sleep(1.5)
            return f"Mock answer for: {q[:28]}"

        resp = await client.chat.completions.create(
            model="nvidia/nemotron-3.5-lightning:free",
            messages=[{"role": "user", "content": q}],
            max_tokens=40,
        )
        return (resp.choices[0].message.content or "").strip()

    try:
        if semaphore is not None:
            async with semaphore:
                answer = await _run()
        else:
            answer = await _run()
        elapsed = time.perf_counter() - start
        return {"question": q, "status": "OK", "time": elapsed, "answer": answer}
    except Exception as exc:
        elapsed = time.perf_counter() - start
        return {
            "question": q,
            "status": f"ERR ({type(exc).__name__})",
            "time": elapsed,
            "answer": str(exc),
        }


async def run_sequential(questions: list[str], client: AsyncOpenAI | None, use_mock: bool) -> tuple[list[dict], float]:
    start = time.perf_counter()
    results = []
    for i, q in enumerate(questions):
        res = await ask(q, client=client, semaphore=None, fail_index=4, index=i, use_mock=use_mock)
        results.append(res)
    return results, time.perf_counter() - start


async def run_parallel(
    questions: list[str],
    client: AsyncOpenAI | None,
    limit: int = 3,
    use_mock: bool = False,
) -> tuple[list[dict], float]:
    semaphore = asyncio.Semaphore(limit)
    start = time.perf_counter()

    tasks = [
        ask(q, client=client, semaphore=semaphore, fail_index=4, index=i, use_mock=use_mock)
        for i, q in enumerate(questions)
    ]

    gathered = await tqdm_asyncio.gather(
        *tasks,
        desc=f"Parallel (limit {limit})",
        return_exceptions=True,
    )

    results: list[dict] = []
    for i, item in enumerate(gathered):
        if isinstance(item, BaseException):
            results.append(
                {
                    "question": questions[i],
                    "status": f"ERR ({type(item).__name__})",
                    "time": 0.0,
                    "answer": str(item),
                }
            )
        else:
            results.append(item)

    return results, time.perf_counter() - start


def print_table(rows: list[dict]) -> None:
    print("\nquestion | status | time")
    print("-" * 78)
    for r in rows:
        q_short = (r["question"][:46] + "...") if len(r["question"]) > 49 else r["question"]
        print(f"{q_short:<49} | {r['status']:<18} | {r['time']:.2f} s")


async def main(use_mock: bool) -> None:
    client = None if use_mock else get_async_client()
    if not use_mock and client is None:
        print("OPENROUTER_API_KEY not found in .env; falling back to --mock mode.")
        use_mock = True

    seq_results, seq_time = await run_sequential(QUESTIONS, client, use_mock=use_mock)
    par_results, par_time = await run_parallel(QUESTIONS, client, limit=3, use_mock=use_mock)

    print_table(par_results)
    print(f"\nSequential: {seq_time:.1f} s | Parallel (limit 3): {par_time:.1f} s")
    ok_count = sum(1 for r in par_results if r["status"] == "OK")
    print(f"Succeeded: {ok_count}/{len(par_results)} (partial failure preserved)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Run without live API calls")
    args = parser.parse_args()
    asyncio.run(main(use_mock=args.mock))