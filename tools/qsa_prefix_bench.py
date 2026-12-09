#!/usr/bin/env python3
"""QSA prefix-retention benchmark: 200k-token textbook prefix + 10 non-repeating detail questions.

Tests whether Qwen Sparse Attention (QSA) drops early-context details (<10.5k tokens) when
prefilled with ~200k tokens of Boyd & Vandenberghe's *Convex Optimization* (freely available
from Stanford). Questions are split across two prefix zones:
  - early  (<2k tokens):  Preface details (Q1-Q5)
  - mid    (4k-10.5k tok): Chapter 1 details (Q6-Q10)

Every expected answer appears exactly once in the 200k-token slice and is not guessable from
general convex optimization theory. The shared book prefix stays byte-identical across all
questions so prompt caching makes questions 2..10 fast after the initial cold prefill.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
import urllib.request

import requests

BOOK_URL = "https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf"
START_MARKER = "\nPreface\nGoal of this book"

# 10 fixed, non-repeating details from the first ~10.5k tokens of the body (past the TOC).
QUESTIONS = [
    {
        "id": "q01_draft_year",
        "zone": "0-2k",
        "approx_char": 3711,
        "question": (
            "According to the Preface ('Using this book in courses'), since what year have the "
            "authors been using drafts of this book for graduate courses at Stanford and UCLA?"
        ),
        "patterns": [r"\b1995\b"],
        "expected": "1995",
    },
    {
        "id": "q02_shoddy_records",
        "zone": "0-2k",
        "approx_char": 5047,
        "question": (
            "In the Preface acknowledgments, besides space limitations, what exact reason do the "
            "authors give for not being able to name everyone who has contributed?"
        ),
        "patterns": [r"shoddy\s+record[\s-]+keeping"],
        "expected": "shoddy record keeping",
    },
    {
        "id": "q03_jalden",
        "zone": "0-2k",
        "approx_char": 5468,
        "question": (
            "According to the Preface acknowledgments, who contributed the time-frequency analysis "
            "example in §6.5.4?"
        ),
        "patterns": [r"\bjalden\b"],
        "expected": "J. Jalden",
    },
    {
        "id": "q04_igal_sason",
        "zone": "0-2k",
        "approx_char": 5707,
        "question": (
            "According to the Preface acknowledgments, whose meticulous reading of the book "
            "greatly benefited newer printings?"
        ),
        "patterns": [r"\bsason\b"],
        "expected": "Igal Sason",
    },
    {
        "id": "q05_kishan_baheti",
        "zone": "0-2k",
        "approx_char": 5945,
        "question": (
            "According to the Preface acknowledgments, who encouraged the authors in 1994 to apply "
            "for a National Science Foundation combined research and curriculum development grant?"
        ),
        "patterns": [r"\bbaheti\b"],
        "expected": "Kishan Baheti",
    },
    {
        "id": "q06_moores_law",
        "zone": "4k-10.5k",
        "approx_char": 16661,
        "question": (
            "In §1.2.1 ('Solving least-squares problems'), what specific named law is cited in "
            "parentheses for why least-squares solution times will decrease exponentially in the future?"
        ),
        "patterns": [r"\bmoore['’]?s\s+law\b"],
        "expected": "Moore's law",
    },
    {
        "id": "q07_exercise_11_23",
        "zone": "4k-10.5k",
        "approx_char": 35867,
        "question": (
            "In §1.4.3 ('Convex heuristics for nonconvex optimization'), what exact exercise number "
            "is cited at the end of the paragraph on randomized algorithms?"
        ),
        "patterns": [r"\b11\.23\b"],
        "expected": "11.23",
    },
    {
        "id": "q08_experts_cringe",
        "zone": "4k-10.5k",
        "approx_char": 38612,
        "question": (
            "In §1.5.2 ('Part II: Applications'), the authors apologize in advance because they are "
            "sure their treatment of some applications will cause experts to do what (one specific verb)?"
        ),
        "patterns": [r"\bcringe\b"],
        "expected": "cringe",
    },
    {
        "id": "q09_roundoff_analysis",
        "zone": "4k-10.5k",
        "approx_char": 41889,
        "question": (
            "In §1.5.4 ('Appendices'), besides details of the methods used for factorizations, "
            "what specific numerical linear algebra topic do the authors explicitly note they do not cover?"
        ),
        "patterns": [r"round[\s-]?off\s+analysis"],
        "expected": "roundoff analysis",
    },
    {
        "id": "q10_notation_page",
        "zone": "4k-10.5k",
        "approx_char": 43682,
        "question": (
            "In §1.6 ('Notation'), on what exact page number do the authors say a more complete "
            "list of notation appears?"
        ),
        "patterns": [r"\b697\b"],
        "expected": "697",
    },
]

INSTRUCTIONS = (
    "The system message above is an excerpt from Boyd and Vandenberghe's 'Convex Optimization'. "
    "Answer the following question using ONLY that text. Be concise and state the exact "
    "fact from the text; if you cannot find it in the text, say 'NOT FOUND'.\n\n"
    "Question: "
)


def ensure_corpus(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = cache_dir / "bv_cvxbook.pdf"
    txt_path = cache_dir / "bv_cvxbook.txt"
    if not txt_path.exists():
        if not pdf_path.exists():
            print(f"Downloading {BOOK_URL} -> {pdf_path} ...", file=sys.stderr, flush=True)
            urllib.request.urlretrieve(BOOK_URL, pdf_path)
        print(f"Extracting text via pdftotext -> {txt_path} ...", file=sys.stderr, flush=True)
        subprocess.run(["pdftotext", str(pdf_path), str(txt_path)], check=True)
    return txt_path


def build_prefix(txt_path: Path, chars: int) -> str:
    raw = txt_path.read_text(encoding="utf-8")
    idx = raw.find(START_MARKER)
    if idx < 0:
        raise RuntimeError(f"Could not find start marker {START_MARKER!r} in {txt_path}")
    body = raw[idx + 1 :]
    if len(body) < chars:
        raise RuntimeError(f"Book body is only {len(body)} chars, requested {chars}")
    return body[:chars]


def check_hit(answer: str, patterns: list[str]) -> bool:
    for pat in patterns:
        if re.search(pat, answer, flags=re.IGNORECASE):
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="QSA prefix-retention benchmark (Boyd & Vandenberghe)")
    ap.add_argument("--port", type=int, default=8005)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--label", default="default")
    ap.add_argument("--chars", type=int, default=650000, help="Prefix length in chars (~650k chars ≈ 200k tokens)")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument(
        "--mode",
        choices=("multiturn", "independent"),
        default="multiturn",
        help="multiturn reuses the 200k prompt cache across all 10 Qs (~2s/Q after Q1); independent sends each Q fresh",
    )
    ap.add_argument("--cache-dir", type=Path, default=Path("runs/qsa-prefix-bench"))
    ap.add_argument("--out", type=Path, default=None, help="JSONL output path (default: <cache-dir>/<label>.jsonl)")
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of question IDs to run")
    ap.add_argument("--dry-run", action="store_true", help="Prepare corpus and verify all needles exist once, no HTTP calls")
    a = ap.parse_args()

    txt_path = ensure_corpus(a.cache_dir)
    prefix = build_prefix(txt_path, a.chars)

    if a.dry_run:
        print(f"Corpus OK: {len(prefix):,} chars (~{len(prefix.split()):,} words) from {txt_path}")
        for q in QUESTIONS:
            matches = list(re.finditer(q["patterns"][0], prefix, flags=re.IGNORECASE))
            pos = matches[0].start() if matches else -1
            print(f"  {q['id']:22s} zone={q['zone']:8s} matches={len(matches):2d} first_char={pos}")
        return 0

    out_path = a.out or (a.cache_dir / f"{a.label}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("", encoding="utf-8")

    selected = QUESTIONS if not a.only else [q for q in QUESTIONS if q["id"] in set(a.only)]
    url = f"http://{a.host}:{a.port}/v1/chat/completions"

    results = []
    history: list[dict] = [
        {"role": "system", "content": prefix},
    ]
    for i, q in enumerate(selected, 1):
        user_msg = {"role": "user", "content": INSTRUCTIONS + q["question"]}
        if a.mode == "multiturn":
            messages = history + [user_msg]
        else:
            messages = [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": prefix,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                },
                user_msg,
            ]
        body = {
            "model": a.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": a.max_tokens,
            "reasoning_effort": a.reasoning_effort,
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
        if a.mode == "multiturn":
            history.append(user_msg)
            history.append({"role": "assistant", "content": content})
        # Check final content first (fall back to reasoning only if content is empty).
        checked_text = content if content else reasoning
        hit = check_hit(checked_text, q["patterns"])
        usage = j.get("usage", {})
        row = {
            "arm": a.label,
            "idx": i,
            "id": q["id"],
            "zone": q["zone"],
            "expected": q["expected"],
            "hit": hit,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "latency_s": round(dt, 2),
            "content": content,
            "reasoning_preview": reasoning[:200] if reasoning else "",
        }
        results.append(row)
        status = "PASS" if hit else "FAIL"
        print(
            f"[{i:2d}/{len(selected)}] {status} {q['id']:22s} ({q['zone']:8s}) "
            f"tok={row['prompt_tokens']} {row['latency_s']:6.2f}s | {content[:90]!r}",
            flush=True,
        )
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    # Summary
    early = [r for r in results if r["zone"] == "0-2k"]
    mid = [r for r in results if r["zone"] == "4k-10.5k"]
    total_hits = sum(r["hit"] for r in results)
    print("\n=== Summary ===", flush=True)
    print(f"Arm: {a.label} | prompt_tokens={results[0]['prompt_tokens'] if results else 0}")
    print(f"  0-2k zone     : {sum(r['hit'] for r in early)}/{len(early)}")
    print(f"  4k-10.5k zone : {sum(r['hit'] for r in mid)}/{len(mid)}")
    print(f"  TOTAL         : {total_hits}/{len(results)}")
    print(f"  Results saved : {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
