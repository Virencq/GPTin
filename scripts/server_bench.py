"""Measure the running model without loading a second copy."""
import argparse
import json
from time import perf_counter
from urllib.request import Request, urlopen


def measure(port, limit):
    payload = {"model": "gptin", "stream": True, "stream_options": {"include_usage": True},
               "max_tokens": limit, "messages": [{"role": "user", "content":
                   "Explain in detail how a solar panel works, in at least 300 words."}]}
    request = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                      json.dumps(payload).encode(), {"Content-Type": "application/json"})
    start = perf_counter()
    first = count = None
    with urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            data = json.loads(line[6:])
            if "error" in data:
                raise RuntimeError(data["error"])
            if data["choices"] and data["choices"][0]["delta"].get("content") and first is None:
                first = perf_counter() - start
            if data.get("usage"):
                count = data["usage"]["completion_tokens"]
    elapsed = perf_counter() - start
    if count is None:
        raise RuntimeError("Missing final token count")
    return dict(first_text_seconds=first, generated_tokens=count, total_seconds=elapsed,
                end_to_end_tokens_per_second=count / elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    for run in ("warmup", "measured"):
        print(run, json.dumps(measure(args.port, args.tokens)), flush=True)
