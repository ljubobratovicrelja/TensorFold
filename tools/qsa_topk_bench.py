#!/usr/bin/env python3
"""QSA indexer top-k A/B: one 200k-token prompt, one needle, N repeats an arm.

Sends the same prompt to a TensorFold server and records the answer, usage and wall time.
The prompt file is the book prefix; the question goes at the end.
"""
import argparse, json, sys, time
import requests

PROMPT = "/home/relja/.hermes/cache/scratch/qsa-bench/prefix200k.txt"
QUESTION = (
    "\n\nThe text above is from 'Multiple View Geometry in Computer Vision'. Answer using only "
    "that text. In Example 8.25 ('Measuring a person's height in a single image'), how close "
    "were the measured heights to ground truth? State the tolerance exactly as the book gives it."
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    text = open(PROMPT, encoding="utf-8").read()
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": text + QUESTION}],
        "temperature": 0,
        "max_tokens": 256,
        "seed": 7,
        "stream": False,
    }
    url = f"http://127.0.0.1:{a.port}/v1/chat/completions"
    rows = []
    for i in range(a.repeats):
        t0 = time.time()
        r = requests.post(url, json=body, timeout=3600)
        dt = time.time() - t0
        r.raise_for_status()
        j = r.json()
        msg = j["choices"][0]["message"]
        answer = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
        row = {
            "arm": a.label,
            "repeat": i,
            "prompt_tokens": j.get("usage", {}).get("prompt_tokens"),
            "completion_tokens": j.get("usage", {}).get("completion_tokens"),
            "latency_s": round(dt, 2),
            "answer": answer.strip(),
            "hit_2cm": ("2cm" in answer.lower().replace(" ", "")) or ("2 cm" in answer.lower()),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
