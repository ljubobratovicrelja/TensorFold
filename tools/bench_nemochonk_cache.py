#!/usr/bin/env python3
"""Benchmark & verification script for NemoChonk KV cache reuse and disk persistence.

Tests three capabilities with a Hermes-style system prompt (default ~12k tokens, capped <= 20k):
  1. sequential:   Cold prefill vs. warm cross-lane reuse (different user turn, same system prompt).
  2. concurrent:   Two simultaneous cold requests with the same unseen system prompt
                   (verifies in-flight prefix coalescing: second lane should hit cache instead of re-prefilling).
  3. disk-persist: Two-phase (--phase save / --phase restore --run-id <id>) check across a server restart
                   to prove the initial prompt loads from disk in under a second.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor


def build_hermes_system_prompt(approx_tokens: int, run_id: str) -> str:
    """Build a deterministic Hermes-style system prompt (~approx_tokens, capped at 20k)."""
    if approx_tokens > 20000:
        raise ValueError(f"approx_tokens={approx_tokens} exceeds 20,000 cap for fast iteration")
    header = (
        f"You are Hermes (profile={run_id}), a precise engineering assistant.\n"
        "Follow the tool schemas, coding standards, and operational rules below.\n\n"
        "## Operational Reference\n"
    )
    unit = (
        "Rule {i:04d}: When inspecting subsystem module_{i:04d}, verify invariants "
        "(alignment=64, checksum=sha256, retry_budget=3) before emitting structured tool calls.\n"
    )
    # ~28 tokens per line in Mistral/Tekken tokenizer
    lines = max(1, (approx_tokens - 60) // 28)
    body = "".join(unit.format(i=k) for k in range(lines))
    return header + body


def extract_cached_tokens(usage: dict) -> int:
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
    system_prompt: str,
    user_text: str,
    max_tokens: int,
    timeout: float,
    api_key: str | None,
    with_cache_control: bool = True,
) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    sys_msg: dict = {"role": "system", "content": system_prompt}
    if with_cache_control:
        sys_msg["cache_control"] = {"type": "ephemeral"}
    payload = {
        "model": model,
        "messages": [
            sys_msg,
            {"role": "user", "content": user_text},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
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
    usage: dict = {}
    chunks_text: list[str] = []

    with urllib.request.urlopen(req, timeout=timeout) as resp:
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
            delta = choices[0].get("delta") or {}
            piece = delta.get("content") or delta.get("reasoning_content")
            if piece:
                if first_token_t is None:
                    first_token_t = time.monotonic()
                chunks_text.append(piece)

    elapsed = time.monotonic() - t0
    ttft = (first_token_t - t0) if first_token_t is not None else elapsed
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cached_tokens = extract_cached_tokens(usage)
    return {
        "ttft_s": ttft,
        "elapsed_s": elapsed,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "preview": "".join(chunks_text)[:80].replace("\n", " "),
    }


def run_sequential(args, run_id: str) -> bool:
    print(f"\n=== [1] Sequential Cold vs. Warm Cross-Lane Reuse (run_id={run_id}) ===")
    sys_prompt = build_hermes_system_prompt(args.tokens, run_id)

    cold = post_chat(
        args.base_url, args.model, sys_prompt,
        "Reply with the single word: ALPHA.",
        args.max_tokens, args.timeout, args.api_key,
    )
    print(
        f"  Cold: prompt={cold['prompt_tokens']} cached={cold['cached_tokens']} "
        f"ttft={cold['ttft_s']:.3f}s elapsed={cold['elapsed_s']:.3f}s"
    )

    warm = post_chat(
        args.base_url, args.model, sys_prompt,
        "Reply with the single word: BETA.",
        args.max_tokens, args.timeout, args.api_key,
    )
    speedup = cold["ttft_s"] / max(warm["ttft_s"], 1e-6)
    print(
        f"  Warm: prompt={warm['prompt_tokens']} cached={warm['cached_tokens']} "
        f"ttft={warm['ttft_s']:.3f}s elapsed={warm['elapsed_s']:.3f}s speedup={speedup:.2f}x"
    )
    ok = warm["cached_tokens"] > 0 and speedup > 1.5
    print(f"  Result: {'PASS' if ok else 'FAIL'}")
    return ok


def run_concurrent(args, run_id: str) -> bool:
    print(f"\n=== [2] Concurrent Cold-Start Stampede / Coalescing (run_id={run_id}) ===")
    sys_prompt = build_hermes_system_prompt(args.tokens, run_id)

    def fire(label: str, delay: float) -> tuple[str, dict]:
        if delay > 0:
            time.sleep(delay)
        res = post_chat(
            args.base_url, args.model, sys_prompt,
            f"Reply with the single word: {label}.",
            args.max_tokens, args.timeout, args.api_key,
        )
        return label, res

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(fire, "LANE_A", 0.0)
        f2 = pool.submit(fire, "LANE_B", 0.05)  # 50ms stagger so LANE_A starts prefill first
        _, r1 = f1.result()
        _, r2 = f2.result()

    print(
        f"  Lane A: prompt={r1['prompt_tokens']} cached={r1['cached_tokens']} "
        f"ttft={r1['ttft_s']:.3f}s"
    )
    print(
        f"  Lane B: prompt={r2['prompt_tokens']} cached={r2['cached_tokens']} "
        f"ttft={r2['ttft_s']:.3f}s"
    )
    coalesced = (r1["cached_tokens"] > 0) or (r2["cached_tokens"] > 0)
    print(f"  Result: {'PASS (coalesced!)' if coalesced else 'FAIL (both lanes re-prefilled)'}")
    return coalesced


def run_disk_phase(args, phase: str, run_id: str) -> bool:
    print(f"\n=== [3] Disk Persistence ({phase}, run_id={run_id}) ===")
    sys_prompt = build_hermes_system_prompt(args.tokens, run_id)
    res = post_chat(
        args.base_url, args.model, sys_prompt,
        f"Reply with the single word: {phase.upper()}.",
        args.max_tokens, args.timeout, args.api_key,
    )
    print(
        f"  {phase}: prompt={res['prompt_tokens']} cached={res['cached_tokens']} "
        f"ttft={res['ttft_s']:.3f}s elapsed={res['elapsed_s']:.3f}s"
    )
    if phase == "restore":
        ok = res["cached_tokens"] > 0 and res["ttft_s"] < 1.5
        print(f"  Result: {'PASS (loaded from disk <1.5s)' if ok else 'FAIL (cache miss or slow)'}")
        return ok
    return True


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark NemoChonk KV cache reuse and disk persistence.")
    p.add_argument("--base-url", default="http://127.0.0.1:8005/v1")
    p.add_argument("--model", default="mistral-nemochonk-nano-95b")
    p.add_argument("--tokens", type=int, default=12000, help="Approx system prompt tokens (<= 20000)")
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--api-key", default=None)
    p.add_argument("--mode", choices=["all", "sequential", "concurrent", "disk-save", "disk-restore"], default="all")
    p.add_argument("--run-id", default=None, help="Deterministic run id (required for disk-restore)")
    args = p.parse_args()

    if args.tokens > 20000:
        print("Error: --tokens must be <= 20000 for fast iteration.", file=sys.stderr)
        return 2

    ok = True
    if args.mode in ("all", "sequential"):
        ok = run_sequential(args, args.run_id or f"seq-{uuid.uuid4().hex[:8]}") and ok
    if args.mode in ("all", "concurrent"):
        ok = run_concurrent(args, args.run_id or f"conc-{uuid.uuid4().hex[:8]}") and ok
    if args.mode == "disk-save":
        rid = args.run_id or "hermes-disk-v1"
        ok = run_disk_phase(args, "save", rid) and ok
    if args.mode == "disk-restore":
        if not args.run_id:
            print("Error: --run-id is required for disk-restore.", file=sys.stderr)
            return 2
        ok = run_disk_phase(args, "restore", args.run_id) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
