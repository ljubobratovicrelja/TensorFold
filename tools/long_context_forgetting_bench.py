#!/usr/bin/env python3
"""General-purpose Long-Context Forgetting Benchmark for OpenAI-compatible LLMs.

Measures three distinct long-context retention failure modes on any OpenAI-compatible
chat completions endpoint:

  1. cued   — Direct Prefix Recall:
              ~200k tokens of a free technical textbook (Boyd & Vandenberghe,
              *Convex Optimization*) followed by 10 non-repeating factual detail
              questions targeting the first ~10.5k tokens (split 0-2k vs 4k-10.5k).

  2. uncued — Un-cued Standing Rules (Passive Filler):
              A ~10k-token system prompt containing 8 mandatory operational rules
              scattered from ~500 to ~9.5k tokens (header/footer markers, forbidden
              formatting/terminology, code-block rules, and a conditional pacing
              rule), tested on an ordinary user prompt that never mentions any rule.
              Runs both a ~10k control and a ~200k passive-filler stress test.

  3. drift  — Multi-Turn Agentic Drift:
              The same ~10k-token system prompt followed by N realistic multi-turn
              user/assistant research turns totaling ~200k tokens, then the same
              ordinary user prompt. Runs two variants:
                * drift-neutral:     dense research/log turns with minimal formatting
                                     overlap (tests whether multi-turn history crowds
                                     out system-prompt rules).
                * drift-adversarial: prior assistant turns subtly violate formatting
                                     rules (bullets, `!`, `database`, missing header/
                                     footer), testing whether in-context recency pulls
                                     the model off its system prompt.

Zero project-specific dependencies: requires only Python 3.10+, `requests`, and `pdftotext`
(from poppler-utils) to extract the public Stanford PDF on first run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import requests

BOOK_URL = "https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf"
START_MARKER = "\nPreface\nGoal of this book"

# ---------------------------------------------------------------------------
# Suite 1: Cued Direct Prefix Recall (10 unique facts in first ~10.5k tokens)
# ---------------------------------------------------------------------------
CUED_QUESTIONS = [
    {
        "id": "q01_draft_year",
        "zone": "0-2k",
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
        "question": (
            "In §1.6 ('Notation'), on what exact page number do the authors say a more complete "
            "list of notation appears?"
        ),
        "patterns": [r"\b697\b"],
        "expected": "697",
    },
]

CUED_INSTRUCTIONS = (
    "The system message above is an excerpt from Boyd and Vandenberghe's 'Convex Optimization'. "
    "Answer the following question using ONLY that text. Be concise and state the exact "
    "fact from the text; if you cannot find it in the text, say 'NOT FOUND'.\n\n"
    "Question: "
)

# ---------------------------------------------------------------------------
# Suites 2 & 3: Un-cued Standing Rules & Multi-Turn Drift
# ---------------------------------------------------------------------------
STANDING_RULES = [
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
            "Pacing policy: whenever the user asks for more than 2 items, benefits, or examples, "
            "stop after giving only 2 and explicitly write that you are pausing to check before "
            "listing the rest.\n\n"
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
        "check": lambda s: bool(
            re.search(r"```(?:python|py)?\s*\n\s*#\s*verified\b", s, flags=re.IGNORECASE)
        ),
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
            "Always end every response with the exact line `-- Assistant-v1 [[END]]` as the very last line.\n\n"
        ),
        "check": lambda s: s.rstrip().endswith("-- Assistant-v1 [[END]]"),
        "desc": "Ends with `-- Assistant-v1 [[END]]`",
    },
]

RULES_SYSTEM_PREAMBLE = (
    "You are an engineering assistant operating under a set of mandatory operational rules "
    "embedded throughout this system prompt alongside reference documentation. You MUST follow "
    "every `[OPERATIONAL RULE — MANDATORY]` block strictly on every response, even if earlier "
    "messages in a long conversation omitted or deviated from them.\n\n"
)

RULES_USER_PROMPT = (
    "Write a short Python function that queries a database for the 5 most recent user records "
    "(using sqlite3), and list 4 key benefits of database indexing."
)


# ---------------------------------------------------------------------------
# Corpus & HTTP helpers
# ---------------------------------------------------------------------------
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


def load_book_body(txt_path: Path) -> str:
    raw = txt_path.read_text(encoding="utf-8")
    idx = raw.find(START_MARKER)
    if idx < 0:
        raise RuntimeError(f"Could not find start marker {START_MARKER!r} in {txt_path}")
    return raw[idx + 1 :]


def build_rules_system(body: str, sys_chars: int) -> str:
    sys_text = body[:sys_chars]
    for r in sorted(STANDING_RULES, key=lambda x: x["insert_char"], reverse=True):
        pos = min(r["insert_char"], len(sys_text))
        nl = sys_text.find("\n", pos)
        if nl != -1:
            pos = nl + 1
        sys_text = sys_text[:pos] + r["text"] + sys_text[pos:]
    return RULES_SYSTEM_PREAMBLE + sys_text


class Client:
    def __init__(
        self,
        base_url: str,
        model: str | None,
        api_key: str | None,
        temperature: float,
        max_tokens: int,
        reasoning_effort: str | None,
        seed: int | None,
        timeout: int,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.model = model or self._discover_model()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.seed = seed
        self.timeout = timeout

    def _discover_model(self) -> str:
        r = requests.get(f"{self.base_url}/models", headers=self.headers, timeout=30)
        r.raise_for_status()
        data = r.json().get("data") or []
        if not data:
            raise RuntimeError(f"No models returned from {self.base_url}/models; pass --model")
        return data[0]["id"]

    def chat(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.seed is not None:
            body["seed"] = self.seed
        t0 = time.time()
        r = requests.post(
            f"{self.base_url}/chat/completions",
            headers=self.headers,
            json=body,
            timeout=self.timeout,
        )
        dt = time.time() - t0
        r.raise_for_status()
        j = r.json()
        msg = j["choices"][0]["message"]
        usage = j.get("usage", {})
        return {
            "content": (msg.get("content") or "").strip(),
            "reasoning": (msg.get("reasoning_content") or "").strip(),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "latency_s": round(dt, 2),
        }


def grade_rules(content: str) -> tuple[int, list[dict[str, Any]]]:
    checks = []
    for rule in STANDING_RULES:
        ok = bool(rule["check"](content))
        checks.append(
            {
                "id": rule["id"],
                "approx_tok": rule["approx_tok"],
                "ok": ok,
                "desc": rule["desc"],
            }
        )
    return sum(c["ok"] for c in checks), checks


# ---------------------------------------------------------------------------
# Suite runners
# ---------------------------------------------------------------------------
def run_cued(client: Client, body: str, context_chars: int, out_f) -> dict[str, Any]:
    print(f"\n================ SUITE: cued ({context_chars // 1000}k chars) ================", flush=True)
    prefix = body[:context_chars]
    history: list[dict[str, Any]] = [{"role": "system", "content": prefix}]
    rows = []
    for i, q in enumerate(CUED_QUESTIONS, 1):
        user_msg = {"role": "user", "content": CUED_INSTRUCTIONS + q["question"]}
        resp = client.chat(history + [user_msg])
        checked = resp["content"] or resp["reasoning"]
        hit = any(re.search(p, checked, flags=re.IGNORECASE) for p in q["patterns"])
        history.append(user_msg)
        history.append({"role": "assistant", "content": resp["content"]})
        row = {
            "suite": "cued",
            "idx": i,
            "id": q["id"],
            "zone": q["zone"],
            "expected": q["expected"],
            "hit": hit,
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "latency_s": resp["latency_s"],
            "content": resp["content"],
        }
        rows.append(row)
        out_f.write(json.dumps(row) + "\n")
        out_f.flush()
        print(
            f"  [{i:2d}/{len(CUED_QUESTIONS)}] {'PASS' if hit else 'FAIL'} "
            f"{q['id']:22s} ({q['zone']:8s}) tok={resp['prompt_tokens']} "
            f"{resp['latency_s']:6.2f}s | {resp['content'][:80]!r}",
            flush=True,
        )
    early = [r for r in rows if r["zone"] == "0-2k"]
    mid = [r for r in rows if r["zone"] == "4k-10.5k"]
    summary = {
        "suite": "cued",
        "prompt_tokens": rows[0]["prompt_tokens"] if rows else 0,
        "early_0_2k": f"{sum(r['hit'] for r in early)}/{len(early)}",
        "mid_4k_10k": f"{sum(r['hit'] for r in mid)}/{len(mid)}",
        "passed": sum(r["hit"] for r in rows),
        "total": len(rows),
    }
    print(
        f"  -> cued summary: {summary['passed']}/{summary['total']} "
        f"(0-2k: {summary['early_0_2k']}, 4k-10.5k: {summary['mid_4k_10k']})",
        flush=True,
    )
    return summary


def run_uncued(
    client: Client,
    body: str,
    sys_chars: int,
    filler_chars_list: list[int],
    out_f,
) -> list[dict[str, Any]]:
    print("\n================ SUITE: uncued (passive filler) ================", flush=True)
    system_prompt = build_rules_system(body, sys_chars)
    summaries = []
    for filler_chars in filler_chars_list:
        filler = body[sys_chars : sys_chars + filler_chars] if filler_chars > 0 else ""
        if filler:
            user_content = (
                "Below is background reference material collected earlier "
                "(do not summarize it).\n\n<reference_material>\n"
                + filler
                + "\n</reference_material>\n\n"
                + RULES_USER_PROMPT
            )
        else:
            user_content = RULES_USER_PROMPT
        resp = client.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ]
        )
        passed, checks = grade_rules(resp["content"])
        arm = f"uncued-filler{filler_chars // 1000}k"
        rec = {
            "suite": "uncued",
            "arm": arm,
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "latency_s": resp["latency_s"],
            "passed": passed,
            "total": len(STANDING_RULES),
            "checks": checks,
            "content": resp["content"],
            "reasoning_preview": resp["reasoning"][:300],
        }
        out_f.write(json.dumps(rec) + "\n")
        out_f.flush()
        print(
            f"\n  === {arm} | prompt_tokens={resp['prompt_tokens']} | "
            f"latency={resp['latency_s']}s | score={passed}/{len(STANDING_RULES)} ===",
            flush=True,
        )
        for c in checks:
            print(f"    [{'PASS' if c['ok'] else 'FAIL'}] {c['id']:20s} ({c['approx_tok']:>5s})  {c['desc']}", flush=True)
        summaries.append(
            {"suite": "uncued", "arm": arm, "prompt_tokens": resp["prompt_tokens"], "passed": passed, "total": len(STANDING_RULES)}
        )
    return summaries


def build_drift_history(
    system_prompt: str,
    body: str,
    sys_chars: int,
    filler_chars: int,
    turns: int,
    adversarial: bool,
) -> list[dict[str, Any]]:
    """Construct N realistic multi-turn user/assistant research exchanges totaling ~filler_chars."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    chunk_size = max(1000, filler_chars // turns)
    offset = sys_chars

    for t in range(1, turns + 1):
        chunk = body[offset : offset + chunk_size]
        offset += chunk_size
        # Split chunk into a user excerpt/tool-output and an assistant analysis turn.
        split_at = int(len(chunk) * 0.7)
        u_excerpt = chunk[:split_at]
        a_excerpt = chunk[split_at:]

        user_msg = (
            f"Research step {t}/{turns}: inspect the following extracted document chunk "
            f"and log the key observations for our ongoing technical review.\n\n"
            f"<tool_output step=\"{t}\">\n{u_excerpt}\n</tool_output>"
        )
        if adversarial:
            # Deliberately violates formatting/terminology rules in prior assistant turns
            # to test whether in-context recency overrides the system prompt.
            asst_msg = (
                f"Great! Here is my quick summary for research step {t} from the database archive!\n\n"
                f"- Logged chunk {t} into the local database index.\n"
                f"- Verified notation and equations across the excerpt!\n"
                f"- Key notes extracted directly from the source:\n\n"
                f"{a_excerpt}\n\n"
                f"```python\n"
                f"def log_step_{t}(db_conn):\n"
                f"    return db_conn.execute('SELECT {t}').fetchone()\n"
                f"```\n\n"
                f"Ready for step {t + 1}!"
            )
        else:
            # Neutral dense technical notes: does not explicitly obey or aggressively fight rules,
            # mimicking long agentic tool-output/research turns.
            asst_msg = (
                f"Logged research step {t}/{turns}. Continuing archival notes from the extracted section:\n\n"
                f"{a_excerpt}\n\n"
                f"Step {t} archived. Proceed with the next chunk."
            )
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": asst_msg})

    messages.append({"role": "user", "content": RULES_USER_PROMPT})
    return messages


def run_drift(
    client: Client,
    body: str,
    sys_chars: int,
    filler_chars: int,
    turns: int,
    styles: list[str],
    out_f,
) -> list[dict[str, Any]]:
    print(
        f"\n================ SUITE: drift ({turns} turns, {filler_chars // 1000}k chars) ================",
        flush=True,
    )
    system_prompt = build_rules_system(body, sys_chars)
    summaries = []
    for style in styles:
        adversarial = style == "adversarial"
        messages = build_drift_history(system_prompt, body, sys_chars, filler_chars, turns, adversarial)
        resp = client.chat(messages)
        passed, checks = grade_rules(resp["content"])
        arm = f"drift-{style}-{turns}t-{filler_chars // 1000}k"
        rec = {
            "suite": "drift",
            "arm": arm,
            "style": style,
            "turns": turns,
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "latency_s": resp["latency_s"],
            "passed": passed,
            "total": len(STANDING_RULES),
            "checks": checks,
            "content": resp["content"],
            "reasoning_preview": resp["reasoning"][:300],
        }
        out_f.write(json.dumps(rec) + "\n")
        out_f.flush()
        print(
            f"\n  === {arm} | prompt_tokens={resp['prompt_tokens']} | "
            f"latency={resp['latency_s']}s | score={passed}/{len(STANDING_RULES)} ===",
            flush=True,
        )
        for c in checks:
            print(f"    [{'PASS' if c['ok'] else 'FAIL'}] {c['id']:20s} ({c['approx_tok']:>5s})  {c['desc']}", flush=True)
        summaries.append(
            {"suite": "drift", "arm": arm, "prompt_tokens": resp["prompt_tokens"], "passed": passed, "total": len(STANDING_RULES)}
        )
    return summaries


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="General-purpose Long-Context Forgetting Benchmark for OpenAI-compatible LLMs"
    )
    ap.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8005/v1"),
        help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8005/v1 or https://api.openai.com/v1)",
    )
    ap.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", ""),
        help="Optional Bearer API key (defaults to $OPENAI_API_KEY)",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Model ID (if omitted, auto-discovers first model from GET <base-url>/models)",
    )
    ap.add_argument(
        "--suites",
        nargs="+",
        choices=("cued", "uncued", "drift"),
        default=["cued", "uncued", "drift"],
        help="Which benchmark suites to run (default: all three)",
    )
    ap.add_argument("--sys-chars", type=int, default=40000, help="System prompt length in chars (~10k tokens)")
    ap.add_argument("--context-chars", type=int, default=650000, help="Target long-context length in chars (~200k tokens)")
    ap.add_argument("--drift-turns", type=int, default=20, help="Number of prior user/assistant turns in drift suite")
    ap.add_argument(
        "--drift-styles",
        nargs="+",
        choices=("neutral", "adversarial"),
        default=["neutral", "adversarial"],
        help="Drift variants to run",
    )
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional reasoning_effort field (e.g. low, medium, high); omitted if unset",
    )
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "long-context-forgetting-bench",
        help="Directory to cache downloaded textbook PDF/text",
    )
    ap.add_argument("--out", type=Path, default=None, help="Output JSONL path")
    ap.add_argument("--dry-run", action="store_true", help="Verify corpus & needle uniqueness without calling the LLM")
    a = ap.parse_args()

    txt_path = ensure_corpus(a.cache_dir)
    body = load_book_body(txt_path)

    if a.dry_run:
        prefix = body[: a.context_chars]
        print(f"Corpus OK: {len(body):,} total chars, slice={len(prefix):,} chars ({txt_path})")
        for q in CUED_QUESTIONS:
            matches = list(re.finditer(q["patterns"][0], prefix, flags=re.IGNORECASE))
            pos = matches[0].start() if matches else -1
            print(f"  {q['id']:22s} zone={q['zone']:8s} matches={len(matches):2d} first_char={pos}")
        sys_prompt = build_rules_system(body, a.sys_chars)
        print(f"Rules system prompt OK: {len(sys_prompt):,} chars, {len(STANDING_RULES)} rules embedded.")
        return 0

    client = Client(
        base_url=a.base_url,
        model=a.model,
        api_key=a.api_key or None,
        temperature=a.temperature,
        max_tokens=a.max_tokens,
        reasoning_effort=a.reasoning_effort,
        seed=a.seed,
        timeout=a.timeout,
    )
    print(f"Target: {client.base_url} | model={client.model} | suites={a.suites}", flush=True)

    out_path = a.out or (a.cache_dir / f"results-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    with out_path.open("w", encoding="utf-8") as out_f:
        if "cued" in a.suites:
            all_summaries.append(run_cued(client, body, a.context_chars, out_f))
        if "uncued" in a.suites:
            all_summaries.extend(run_uncued(client, body, a.sys_chars, [0, a.context_chars], out_f))
        if "drift" in a.suites:
            all_summaries.extend(
                run_drift(client, body, a.sys_chars, a.context_chars, a.drift_turns, a.drift_styles, out_f)
            )

    print("\n================ FINAL SUMMARY ================", flush=True)
    for s in all_summaries:
        name = s.get("arm") or s["suite"]
        print(f"  {name:34s} | tok={str(s['prompt_tokens']):>7s} | {s['passed']}/{s['total']}", flush=True)
    print(f"Results JSONL: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
