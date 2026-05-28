
import os
import time
from typing import Any, Callable

import openai

# ---------------------------------------------------------------------------
# Estimated costs per 1K OUTPUT tokens (USD)
# ---------------------------------------------------------------------------
COST_PER_1K_OUTPUT_TOKENS = {
    "gpt-4o": 0.010,
    "gpt-4o-mini": 0.0006,
}

OPENAI_MODEL = "gpt-4o"
OPENAI_MINI_MODEL = "gpt-4o-mini"


# ---------------------------------------------------------------------------
# Create OpenAI client
# ---------------------------------------------------------------------------
def create_client():
    """
    Create OpenAI client.
    Using function instead of global client so unit tests can mock correctly.
    """

    return openai.OpenAI(
        api_key=os.getenv("OPENAI_API_KEY")
    )


# ---------------------------------------------------------------------------
# Task 1 — Call GPT-4o
# ---------------------------------------------------------------------------
def call_openai(
    prompt: str,
    model: str = OPENAI_MODEL,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 256,
) -> tuple[str, float]:
    """
    Call OpenAI Chat Completions API.
    Returns:
        tuple[str, float]
        (response_text, latency)
    """

    client = create_client()

    start_time = time.time()

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )

    latency = time.time() - start_time

    response_text = response.choices[0].message.content

    if response_text is None:
        response_text = ""

    return response_text, latency


# ---------------------------------------------------------------------------
# Task 2 — Call GPT-4o-mini
# ---------------------------------------------------------------------------
def call_openai_mini(
    prompt: str,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 256,
) -> tuple[str, float]:
    """
    Call GPT-4o-mini model.
    """

    return call_openai(
        prompt=prompt,
        model=OPENAI_MINI_MODEL,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )


# ---------------------------------------------------------------------------
# Task 3 — Compare GPT-4o vs GPT-4o-mini
# ---------------------------------------------------------------------------
def compare_models(prompt: str) -> dict:
    """
    Compare GPT-4o and GPT-4o-mini.
    Returns comparison dictionary.
    """

    gpt4o_response, gpt4o_latency = call_openai(
        prompt=prompt,
        model=OPENAI_MODEL,
    )

    mini_response, mini_latency = call_openai_mini(
        prompt=prompt,
    )

    estimated_tokens = len(gpt4o_response.split()) / 0.75

    gpt4o_cost_estimate = (
        estimated_tokens / 1000
    ) * COST_PER_1K_OUTPUT_TOKENS["gpt-4o"]

    return {
        "gpt4o_response": gpt4o_response,
        "mini_response": mini_response,
        "gpt4o_latency": gpt4o_latency,
        "mini_latency": mini_latency,
        "gpt4o_cost_estimate": gpt4o_cost_estimate,
    }


# ---------------------------------------------------------------------------
# Task 4 — Streaming chatbot
# ---------------------------------------------------------------------------
def streaming_chatbot() -> None:
    """
    Interactive chatbot with streaming responses.
    """

    client = create_client()

    history = []

    print("Chatbot started.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:

        user_input = input("You: ")

        if user_input.lower() in ["quit", "exit"]:
            print("Goodbye!")
            break

        history.append(
            {
                "role": "user",
                "content": user_input,
            }
        )

        # Keep only last 3 turns
        history = history[-6:]

        stream = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=history,
            stream=True,
        )

        assistant_reply = ""

        print("Assistant: ", end="", flush=True)

        for chunk in stream:

            delta = chunk.choices[0].delta.content

            if delta is not None:
                print(delta, end="", flush=True)
                assistant_reply += delta

        print()

        history.append(
            {
                "role": "assistant",
                "content": assistant_reply,
            }
        )

        history = history[-6:]


# ---------------------------------------------------------------------------
# Bonus Task A — Retry with exponential backoff
# ---------------------------------------------------------------------------
def retry_with_backoff(
    fn: Callable,
    max_retries: int = 3,
    base_delay: float = 0.1,
) -> Any:
    """
    Retry function using exponential backoff.
    """

    for attempt in range(max_retries):

        try:
            return fn()

        except Exception:

            if attempt == max_retries - 1:
                raise

            delay = base_delay * (2 ** attempt)

            time.sleep(delay)


# ---------------------------------------------------------------------------
# Bonus Task B — Batch compare
# ---------------------------------------------------------------------------
def batch_compare(prompts: list[str]) -> list[dict]:
    """
    Compare multiple prompts.
    """

    results = []

    for prompt in prompts:

        comparison = compare_models(prompt)

        comparison["prompt"] = prompt

        results.append(comparison)

    return results


# ---------------------------------------------------------------------------
# Bonus Task C — Format comparison table
# ---------------------------------------------------------------------------
def format_comparison_table(results: list[dict]) -> str:
    """
    Create formatted table string.
    """

    headers = (
        f"{'Prompt':<20} | "
        f"{'GPT-4o Response':<40} | "
        f"{'Mini Response':<40} | "
        f"{'GPT-4o Latency':<15} | "
        f"{'Mini Latency':<15}"
    )

    separator = "-" * len(headers)

    rows = [headers, separator]

    for result in results:

        prompt = result["prompt"][:20]

        gpt4o_response = result["gpt4o_response"][:40]

        mini_response = result["mini_response"][:40]

        gpt4o_latency = f"{result['gpt4o_latency']:.2f}"

        mini_latency = f"{result['mini_latency']:.2f}"

        row = (
            f"{prompt:<20} | "
            f"{gpt4o_response:<40} | "
            f"{mini_response:<40} | "
            f"{gpt4o_latency:<15} | "
            f"{mini_latency:<15}"
        )

        rows.append(row)

    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    test_prompt = (
        "Explain the difference between "
        "temperature and top_p in one sentence."
    )

    print("=== Comparing models ===\n")

    result = compare_models(test_prompt)

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\n=== Streaming Chatbot ===\n")

    streaming_chatbot()

