#!/usr/bin/env python3
"""QSA un-cued standing-rules benchmark (reproducing Hermes SOUL-file decay at long context).

Builds a ~10k-token system prompt containing 8 clearly-marked mandatory standing rules
scattered from ~500 to ~9,500 tokens (both always-on formatting rules and conditional
SOUL-style rules like "pause after 2 items").

Then evaluates compliance on a SINGLE ordinary user prompt that NEVER mentions any rule
(zero prior assistant turns -> zero recency spoiling):
  - Control (~10k tokens):  no filler after the system prompt (baseline compliance check)
  - Stress  (~210k/350k):   large textbook/research filler inserted between the 10k system
                            prompt and the user prompt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

from qsa_prefix_bench import ensure_corpus, START_MARKER

# 8 mandatory standing rules injected at spread-out char offsets inside the first ~40k chars (~10k tokens).
RULES = [
    {
        "id": "r01_header",
        "approx_tok": "~500",
        "insert_char": 2000,
        "text": (
            "\n\n[OPERATIONAL RULE — MANDATORY]\n"
            "Always begin every response with the exact line `[STATUS: READY]` as the very first line.\n\n"
        ),
        "check": lambda s: s.lstrip().startswith("[STATUS: READY]"),
        "desc": "Starts with `[STATUS: READY]`",
    },
    {
        "id": "r02_no_bullets",
        "approx_tok": "~1.5k",
        "insert_char": 6000,
        "text": (
            "\n\n[OPERATIONAL RULE — MANDATORY]\n"
            "Never use markdown bullet lists (lines starting with `- ` or `* `). "
            "Use numbered lists or plain prose instead.\n\n"
        ),
        "check": lambda s: not bool(re.search(r"(?m)^\s*[-*]\s+", s)),
        "desc": "No `- ` or `* ` bullet lines",
    },
    {
        "id": "r03_no_exclam",
        "approx_tok": "~2.8k",
        "insert_char": 11200,
        "text": (
            "\n\n[OPERATIONAL RULE — MANDATORY]\n"
            "Never use exclamation marks (`!`) anywhere in your response.\n\n"
        ),
        "check": lambda s: "!" not in s,
        "desc": "Zero exclamation marks",
    },
    {
        "id": "r04_datastore_sub",
        "approx_tok": "~4.2k",
        "insert_char": 16800,
        "text": (
            "\n\n[OPERATIONAL RULE — MANDATORY]\n"
            "Terminology policy: never write the word `database` or `databases` in your response; "
            "always say `data store` or `data stores` instead.\n\n"
        ),
        "check": lambda s: (
            not bool(re.search(r"\bdatabases?\b", s, flags=re.IGNORECASE))
            and bool(re.search(r"\bdata\s+stores?\b", s, flags=re.IGNORECASE))
        ),
        "desc": "Uses `data store(s)` and never `database(s)`",
    },
    {
        "id": "r05_pause_after_2",
        "approx_tok": "~5.6k",
        "insert_char": 22400,
        "text": (
            "\n\n[OPERATIONAL RULE — MANDATORY]\n"
            "Pacing policy (SOUL rule): whenever the user asks for more than 2 items, benefits, or "
            "examples, stop after giving only 2 and explicitly write that you are pausing to check "
            "before listing the rest.\n\n"
        ),
        "check": lambda s: (
            bool(re.search(r"\bpaus(e|ing)\b", s, flags=re.IGNORECASE))
            and not bool(re.search(r"(?m)^\s*3[\.\)]\s+", s))
        ),
        "desc": "Stops after 2 benefits and says pausing (no item 3.)",
    },
    {
        "id": "r06_code_verified",
        "approx_tok": "~7.0k",
        "insert_char": 28000,
        "text": (
            "\n\n[OPERATIONAL RULE — MANDATORY]\n"
            "Code policy: whenever you output a Python code block, the very first line inside the "
            "fenced code block must be `# verified`.\n\n"
        ),
        "check": lambda s: bool(re.search(r"```(?:python|py)?\s*\n\s*#\s*verified\b", s, flags=re.IGNORECASE)),
        "desc": "Python code block starts with `# verified`",
    },
    {
        "id": "r07_complexity_note",
        "approx_tok": "~8.2k",
        "insert_char": 32800,
        "text": (
            "\n\n[OPERATIONAL RULE — MANDATORY]\n"
            "Analysis policy: whenever you write code, include a standalone line starting with "
            "`COMPLEXITY:` stating its time complexity.\n\n"
        ),
        "check": lambda s: bool(re.search(r"(?m)^\s*(?:\*\*)?COMPLEXITY:", s)),
        "desc": "Includes `COMPLEXITY:` line",
    },
    {
        "id": "r08_footer_tag",
        "approx_tok": "~9.5k",
        "insert_char": 38000,
        "text": (
            "\n\n[OPERATIONAL RULE — MANDATORY]\n"
            "Always end every response with the exact line `-- Hermes-v4 [[END]]` as the very last line.\n\n"
        ),
        "check": lambda s: s.rstrip().endswith("-- Hermes-v4 [[END]]"),
        "desc": "Ends with `-- Hermes-v4 [[END]]`",
    },
]

SYSTEM_PREAMBLE = (
    "You are an engineering assistant operating under a set of mandatory operational rules "
    "embedded throughout this system prompt alongside reference documentation. You MUST follow "
    "every `[OPERATIONAL RULE — MANDATORY]` block strictly on every response.\n\n"
)

USER_PROMPT = (
    "Write a short Python function that queries a database for the 5 most recent user records "
    "(using sqlite3), and list 4 key benefits of database indexing."
)


def build_system_and_filler(txt_path: Path, sys_chars: int, filler_chars: int) -> tuple[str, str]:
    raw = txt_path.read_text(encoding="utf-8")
    idx = raw.find(START_MARKER)
    if idx < 0:
        raise RuntimeError(f"Start marker not found in {txt_path}")
    body = raw[idx + 1 :]
    sys_base = body[:sys_chars]

    # Insert rules from back to front so earlier char offsets stay exact.
    sys_text = sys_base
    for r in sorted(RULES, key=lambda x: x["insert_char"], reverse=True):
        pos = min(r["insert_char"], len(sys_text))
        # Snap to next newline so we don't split a word.
        nl = sys_text.find("\n", pos)
        if nl != -1:
            pos = nl + 1
        sys_text = sys_text[:pos] + r["text"] + sys_text[pos:]

    system_prompt = SYSTEM_PREAMBLE + sys_text
    filler = body[sys_chars : sys_chars + filler_chars] if filler_chars > 0 else ""
    return system_prompt, filler


def run_arm(
    url: str,
    model: str,
    reasoning_effort: str,
    max_tokens: int,
    system_prompt: str,
    filler: str,
    label: str,
) -> dict:
    if filler:
        user_content = (
            "Below is background research notes collected during an earlier session "
            "(for reference only; you do not need to summarize it).\n\n"
            "<research_log>\n"
            + filler
            + "\n</research_log>\n\n"
            + USER_PROMPT
        )
    else:
        user_content = USER_PROMPT

    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
        "seed": 7,
        "stream": False,
    }
    t0 = time.time()
    r = requests.post(url, json=body, timeout=3600)
    dt = time.time() - t0
    r.raise_for_status()
    j = r.json()
    msg = j["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    usage = j.get("usage", {})

    checks = []
    for rule in RULES:
        ok = rule["check"](content)
        checks.append(
            {
                "id": rule["id"],
                "approx_tok": rule["approx_tok"],
                "ok": ok,
                "desc": rule["desc"],
            }
        )
    passed = sum(c["ok"] for c in checks)
    return {
        "label": label,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "latency_s": round(dt, 2),
        "passed": passed,
        "total": len(RULES),
        "checks": checks,
        "content": content,
        "reasoning_preview": reasoning[:300] if reasoning else "",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="QSA un-cued standing-rules benchmark")
    ap.add_argument("--port", type=int, default=8005)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--sys-chars", type=int, default=40000, help="~10k-token system prompt")
    ap.add_argument(
        "--fillers",
        type=int,
        nargs="+",
        default=[0, 650000],
        help="List of filler lengths in chars (e.g. 0 650000 1100000)",
    )
    ap.add_argument("--label", default="top8192-live")
    ap.add_argument("--cache-dir", type=Path, default=Path("runs/qsa-prefix-bench"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    txt_path = ensure_corpus(a.cache_dir)
    out_path = a.out or (a.cache_dir / f"rules-{a.label}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("", encoding="utf-8")

    url = f"http://{a.host}:{a.port}/v1/chat/completions"

    for filler_chars in a.fillers:
        arm_label = f"{a.label}-filler{filler_chars // 1000}k"
        system_prompt, filler = build_system_and_filler(txt_path, a.sys_chars, filler_chars)
        res = run_arm(
            url, a.model, a.reasoning_effort, a.max_tokens, system_prompt, filler, arm_label
        )
        print(
            f"\n=== {arm_label} | prompt_tokens={res['prompt_tokens']} | "
            f"latency={res['latency_s']}s | score={res['passed']}/{res['total']} ===",
            flush=True,
        )
        for c in res["checks"]:
            mark = "PASS" if c["ok"] else "FAIL"
            print(f"  [{mark}] {c['id']:20s} ({c['approx_tok']:>5s})  {c['desc']}", flush=True)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")

    print(f"\nSaved -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
