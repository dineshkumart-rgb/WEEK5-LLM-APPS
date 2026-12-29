import os
import sys
import time
import threading
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

MODEL = "nvidia/nemotron-3.5-lightning:free"
PROMPT = "Explain in 3 short bullet points how caching speeds up LLM apps."


def spinner_worker(stop_event: threading.Event, label: str = "Waiting for first token"):
    frames = ["|", "/", "-", "\\"]
    i = 0
    while not stop_event.is_set():
        sys.stdout.write(f"\r{label} {frames[i % len(frames)]}")
        sys.stdout.flush()
        i += 1
        time.sleep(0.1)
    sys.stdout.write("\r" + " " * (len(label) + 4) + "\r")
    sys.stdout.flush()


def non_streaming_call(prompt: str):
    start = time.perf_counter()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        stream=False,
    )
    end = time.perf_counter()
    text = resp.choices[0].message.content or ""
    elapsed = end - start
    return text, elapsed, elapsed


def streaming_call(prompt: str, typing_delay: float = 0.01):
    start = time.perf_counter()
    ttft = None
    chunks = []

    stop_spinner = threading.Event()
    spinner_thread = threading.Thread(target=spinner_worker, args=(stop_spinner,))
    spinner_thread.start()

    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )

        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                if ttft is None:
                    ttft = time.perf_counter() - start
                    stop_spinner.set()
                    spinner_thread.join()
                    sys.stdout.write("Streaming output: ")
                    sys.stdout.flush()

                chunks.append(delta)
                for ch in delta:
                    sys.stdout.write(ch)
                    sys.stdout.flush()
                    if typing_delay > 0:
                        time.sleep(typing_delay)
    except Exception as e:
        stop_spinner.set()
        spinner_thread.join()
        print(f"\n[Stream interrupted: {e}]")
    finally:
        if not stop_spinner.is_set():
            stop_spinner.set()
            spinner_thread.join()
        print()

    total_time = time.perf_counter() - start
    final_text = "".join(chunks)
    return final_text, (ttft if ttft is not None else total_time), total_time


def main():
    print("--- Non-streaming ---")
    ns_text, ns_first, ns_total = non_streaming_call(PROMPT)
    print(ns_text)
    print(f"Non-streaming total: {ns_total:.2f} s\n")

    print("--- Streaming ---")
    s_text, s_ttft, s_total = streaming_call(PROMPT, typing_delay=0.008)
    print(f"Streaming TTFT: {s_ttft:.2f} s | Total: {s_total:.2f} s\n")

    matches = ns_text.strip() == s_text.strip()
    print(f"Non-streaming: first output after {ns_first:.1f} s | Streaming: first token after {s_ttft:.1f} s")
    print(f"Collected text length match (approx check): non_stream={len(ns_text)}, stream={len(s_text)}, exact_match={matches}")

    print("\nWhy streaming improves UX:")
    print("1. Reduces perceived wait time by showing the first token immediately.")
    print("2. Lets users start reading or cancel early if the answer is off-track.")
    print("3. Prevents UI/CLI freezes and timeout anxiety on long responses.")
    print("4. Builds trust by making progress visible in real time.")


if __name__ == "__main__":
    main()