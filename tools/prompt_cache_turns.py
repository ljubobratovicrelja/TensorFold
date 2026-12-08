#!/usr/bin/env python3
"""Simulate a multi-turn long-context chat session to verify server-side prompt cache reuse."""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import uuid


def build_log_chunk(approx_tokens: int, start_entry: int) -> tuple[str, int]:
    """Build deterministic numbered log lines (~40 Qwen tokens per line) and return (text, next_entry)."""
    unit = (
        "Entry {i:05d}: subsystem=cache-sim status=nominal "
        "alpha=17 beta=42 gamma=99 delta=128 notes=steady_state_check.\n"
    )
    lines_needed = max(1, approx_tokens // 40)
    body = "".join(unit.format(i=start_entry + k) for k in range(lines_needed))
    return body, start_entry + lines_needed


def build_long_context(approx_tokens: int, run_id: str) -> tuple[str, int]:
    """Build a deterministic long-context user prompt with a unique run prefix."""
    header = (
        f"[session:{run_id}] Below is a numbered reference log. "
        "Read it carefully and answer the question at the end concisely.\n\n"
    )
    body, next_entry = build_log_chunk(approx_tokens, 0)
    footer = "\nQuestion: What is the session id in the header, and what is the last Entry number?"
    return header + body + footer, next_entry


def extract_cached_tokens(usage: dict) -> int:
    """Extract cached prompt tokens from OpenAI-compatible usage payloads."""
    if not isinstance(usage, dict):
        return 0
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        return details["cached_tokens"]
    if isinstance(usage.get("cached_tokens"), int):
        return usage["cached_tokens"]
    return 0


def post_chat(
    base_url: str,
    model: str,
    messages: list,
    max_tokens: int,
    temperature: float,
    stream: bool,
    timeout: float,
    api_key: str | None,
) -> dict:
    """Send one /chat/completions request and return reply text, usage, and timing."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t0 = time.monotonic()
    first_token_t = None
    content_parts: list[str] = []
    usage: dict = {}
    finish_reason = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if not stream:
            data = json.loads(resp.read().decode("utf-8"))
            elapsed = time.monotonic() - t0
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            return {
                "content": msg.get("content") or "",
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage") or {},
                "ttft_s": elapsed,
                "elapsed_s": elapsed,
            }

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            text = delta.get("content")
            reasoning = delta.get("reasoning_content")
            if (text or reasoning) and first_token_t is None:
                first_token_t = time.monotonic()
            if text:
                content_parts.append(text)

    elapsed = time.monotonic() - t0
    ttft = (first_token_t - t0) if first_token_t is not None else elapsed
    return {
        "content": "".join(content_parts),
        "finish_reason": finish_reason,
        "usage": usage,
        "ttft_s": ttft,
        "elapsed_s": elapsed,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://127.0.0.1:8005/v1", help="OpenAI-compatible base URL")
    p.add_argument("--model", default="qwen4-35b-a3b", help="Model name/alias")
    p.add_argument("--context-tokens", type=int, default=4000, help="Approximate Turn 1 prompt size in tokens")
    p.add_argument("--step-tokens", type=int, default=0, help="Approximate new tokens appended per turn > 1 (agentic tool output)")
    p.add_argument("--target-tokens", type=int, default=0, help="Keep running turns until prompt_tokens reaches this target")
    p.add_argument("--turns", type=int, default=2, help="Number of turns to run (>= 2) when --target-tokens is 0")
    p.add_argument("--lanes", type=int, default=1, help="Number of parallel agent lanes to run concurrently")
    p.add_argument("--max-tokens", type=int, default=256, help="Max tokens per turn")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p.add_argument("--no-stream", action="store_true", help="Disable SSE streaming")
    p.add_argument("--run-id", default=None, help="Optional fixed session id (default: random UUID)")
    p.add_argument("--api-key-env", default=None, help="Env var holding Bearer API key")
    p.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP timeout in seconds")
    args = p.parse_args(argv)

    if args.lanes < 1:
        p.error("--lanes must be >= 1")
    if args.turns < 2:
        p.error("--turns must be >= 2")
    if args.target_tokens > 0 and args.step_tokens <= 0:
        p.error("--target-tokens requires --step-tokens > 0")

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    base_run_id = args.run_id or uuid.uuid4().hex[:12]
    print_lock = threading.Lock()

    if args.lanes == 1:
        return run_lane(0, args, api_key, base_run_id, print_lock)

    rc = 0
    with ThreadPoolExecutor(max_workers=args.lanes) as pool:
        futs = [
            pool.submit(run_lane, lane_idx, args, api_key, f"{base_run_id}-L{lane_idx}", print_lock)
            for lane_idx in range(args.lanes)
        ]
        for fut in as_completed(futs):
            lane_rc = fut.result()
            if lane_rc != 0 and rc == 0:
                rc = lane_rc
    return rc


def run_lane(
    lane_idx: int,
    args: argparse.Namespace,
    api_key: str | None,
    run_id: str,
    print_lock: threading.Lock,
) -> int:

    first_prompt, next_entry = build_long_context(args.context_tokens, run_id)
    messages = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": first_prompt},
    ]

    results = []
    turn = 0
    while True:
        turn += 1
        if turn > 1:
            if args.step_tokens > 0:
                chunk, next_entry = build_log_chunk(args.step_tokens, next_entry)
                messages.append({
                    "role": "user",
                    "content": (
                        f"[Tool output step {turn}]\n{chunk}\n"
                        f"Turn {turn}: confirm session id and state the last Entry number above."
                    ),
                })
            else:
                messages.append({
                    "role": "user",
                    "content": f"Follow-up turn {turn}: repeat the session id from the header and multiply the last Entry number by {turn}.",
                })

        try:
            res = post_chat(
                base_url=args.base,
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                stream=not args.no_stream,
                timeout=args.timeout,
                api_key=api_key,
            )
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            print(f"HTTP {e.code} on turn {turn}: {err_body}", file=sys.stderr)
            return 1
        except Exception as e:
            print(f"Request failed on turn {turn}: {e}", file=sys.stderr)
            return 1

        usage = res["usage"]
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        cached_tokens = extract_cached_tokens(usage)
        uncached_tokens = max(0, prompt_tokens - cached_tokens)
        hit_pct = (100.0 * cached_tokens / prompt_tokens) if prompt_tokens else 0.0

        decode_s = max(1e-6, res["elapsed_s"] - res["ttft_s"])
        decode_tps = completion_tokens / decode_s if completion_tokens else 0.0

        row = {
            "lane": lane_idx,
            "turn": turn,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "uncached_tokens": uncached_tokens,
            "cache_hit_pct": round(hit_pct, 2),
            "completion_tokens": completion_tokens,
            "ttft_s": round(res["ttft_s"], 3),
            "elapsed_s": round(res["elapsed_s"], 3),
            "decode_tps": round(decode_tps, 1),
            "finish_reason": res["finish_reason"],
            "reply_preview": res["content"][:120].replace("\n", " "),
        }
        results.append(row)
        with print_lock:
            print(json.dumps(row), flush=True)

        messages.append({"role": "assistant", "content": res["content"]})

        if args.target_tokens > 0:
            if prompt_tokens >= args.target_tokens and turn >= 2:
                break
        elif turn >= args.turns:
            break

    zero_cache_turns = [r["turn"] for r in results[1:] if r["cached_tokens"] == 0]
    if zero_cache_turns:
        print(f"FAIL: Turn(s) {zero_cache_turns} reported 0 cached_tokens", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
