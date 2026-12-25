#!/usr/bin/env python3
"""Run a small, repeatable quality check against Pern's local chat endpoint."""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request


ENDPOINT = os.environ.get(
    "PERN_MODEL_ENDPOINT", "http://127.0.0.1:4891/v1/chat/completions"
)
CASES = [
    (
        "Arithmetic",
        "What is 17 + 25? Reply with only the number.",
        lambda text: re.sub(r"[^0-9]", "", text) == "42",
    ),
    (
        "Exact instruction",
        "Reply with exactly the word READY and nothing else.",
        lambda text: text.strip().upper() == "READY",
    ),
    (
        "Factual answer",
        "What is the capital of Japan? Reply with one word.",
        lambda text: text.strip().lower().strip(".!? ") == "tokyo",
    ),
    (
        "Information extraction",
        'Sentence: "Mina placed the blue notebook beside the lamp." Return only the person\'s name.',
        lambda text: text.strip().lower().strip(".!? ") == "mina",
    ),
    (
        "JSON formatting",
        'Return only a JSON object with exactly these values: color is "blue" and count is 3.',
        lambda text: extract_json(text) == {"color": "blue", "count": 3},
    ),
]


def extract_json(text):
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char == "{":
            try:
                value, _ = decoder.raw_decode(text[index:])
                return value
            except json.JSONDecodeError:
                continue
    return None


def query(prompt):
    payload = json.dumps(
        {
            "model": "local",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 96,
            "stream": False,
        }
    ).encode()
    request = urllib.request.Request(
        ENDPOINT,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.load(response)
    elapsed = time.perf_counter() - started
    answer = result["choices"][0]["message"]["content"]
    tokens = result.get("usage", {}).get("completion_tokens")
    return answer, elapsed, tokens


def main():
    passed = 0
    total_seconds = 0.0
    print("Pern local model quality check")
    for name, prompt, check in CASES:
        try:
            answer, elapsed, tokens = query(prompt)
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as error:
            print(f"FAIL {name}: request failed ({error})")
            return 2

        ok = check(answer)
        passed += int(ok)
        total_seconds += elapsed
        throughput = f", {tokens / elapsed:.1f} tokens/s" if tokens and elapsed else ""
        verdict = "PASS" if ok else "FAIL"
        print(f"{verdict} {name} ({elapsed:.2f}s{throughput})")
        print(f"  reply: {answer.strip().replace(chr(10), ' ')[:180]}")

    print(f"Score: {passed}/{len(CASES)} ({passed / len(CASES) * 100:.0f}%)")
    print(f"Total response time: {total_seconds:.2f}s")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
