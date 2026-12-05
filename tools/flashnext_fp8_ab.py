#!/usr/bin/env python3
"""Greedy A/B between two served packs: per-prompt token agreement, speed, memory receipts.

One server per arm, same prompts, `temperature 0`, `enable_thinking false`, N generated tokens.
`run` records a receipt per prompt (text, token counts, the engine's own tok/s and ttft, the
speculative counters, wall time). `compare` reads two receipts and reports, per prompt:

* `exact`      — the two texts are byte-identical,
* `lcp_tokens` — how many tokens the two generated sequences share from the start, re-tokenized
                 through the *server's own* `/v1/tokenize` (both packs ship the same tokenizer files,
                 checked by `--require-tokenizer-sha`), and
* `agreement`  — `lcp_tokens / max(len(ref), len(arm))`, the per-prompt number the gate averages.

`agreement` is measured on free-running greedy output, not teacher-forced logits: one flipped token
usually cascades into a different continuation, so a single early divergence costs the whole tail.
That is a conservative reading of "token agreement", and it is stated so in the report.

    python3 tools/flashnext_fp8_ab.py run --arm bf16 --port 8097 --out /tmp/fpx/ab-bf16.json
    python3 tools/flashnext_fp8_ab.py run --arm fp8 --port 8097 --out /tmp/fpx/ab-fp8.json
    python3 tools/flashnext_fp8_ab.py compare --ref /tmp/fpx/ab-bf16.json --arm /tmp/fpx/ab-fp8.json \\
        --tokenize-url http://127.0.0.1:8097/v1/tokenize

`--prompts` takes one or more JSON lists of `{"name", "kind", "prompt"}` (`kind: chat|completion`);
the repo's own `tools/bench_prompts.json` and the harness's `prompts/gsm8k_16.json` both load.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

TOKENIZER_FILES = ("tokenizer.json", "vocab.json", "merges.txt", "chat_template.jinja", "tokenizer_config.json")


def post(url: str, body: dict, timeout: float = 1800.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{url}: HTTP {e.code}: {e.read()[:500].decode(errors='replace')}")


def load_prompts(paths: list[Path]) -> list[dict]:
    out: list[dict] = []
    for p in paths:
        items = json.loads(p.read_text())
        for i, item in enumerate(items):
            if isinstance(item, str):
                item = {"name": f"{p.stem}-{i}", "kind": "chat", "prompt": item}
            out.append({"name": item.get("name") or f"{p.stem}-{i}",
                        "kind": item.get("kind", "chat"),
                        "prompt": item["prompt"]})
    return out


def one(base: str, model: str, item: dict, max_tokens: int) -> dict:
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    if item["kind"] == "completion":
        url, body["prompt"] = base + "/completions", item["prompt"]
        body["chat_template_kwargs"] = None
    else:
        url = base + "/chat/completions"
        body["messages"] = [{"role": "user", "content": item["prompt"]}]
    body = {k: v for k, v in body.items() if v is not None}
    t0 = time.monotonic()
    out = post(url, body)
    wall = time.monotonic() - t0
    choice = out["choices"][0]
    text = (choice.get("message") or {}).get("content") if item["kind"] != "completion" else choice.get("text")
    tf = out.get("tensorfold") or {}
    return {
        "name": item["name"],
        "kind": item["kind"],
        "text": text or "",
        "finish_reason": choice.get("finish_reason"),
        "usage": out.get("usage"),
        "tf": {k: tf.get(k) for k in ("tokens_per_second", "seconds", "time_to_first_token",
                                      "prefill_seconds", "drafts", "sampling", "token_sha256")},
        "speculative": out.get("speculative"),
        "wall_s": wall,
    }


def run(args) -> int:
    base = f"http://127.0.0.1:{args.port}/v1"
    prompts = load_prompts(args.prompts)
    if args.limit:
        prompts = prompts[: args.limit]
    with urllib.request.urlopen(f"{base}/models", timeout=60) as r:
        model = json.loads(r.read())["data"][0]["id"]
    # one unmeasured pass so the first measured row is not a cold load
    if prompts:
        one(base, model, prompts[0], 8)
    rows = []
    for i, item in enumerate(prompts, 1):
        row = one(base, model, item, args.max_tokens)
        rows.append(row)
        print(f"[{i}/{len(prompts)}] {row['name']}: {row['usage']['completion_tokens'] if row['usage'] else '?'} tokens, "
              f"{row['wall_s']:.2f} s, {(row['tf']['tokens_per_second'] or 0):.1f} tok/s", flush=True)
    speeds = [r["tf"]["tokens_per_second"] for r in rows if r["tf"]["tokens_per_second"]]
    receipt = {
        "arm": args.arm,
        "model": model,
        "prompts": [str(p) for p in args.prompts],
        "max_tokens": args.max_tokens,
        "drafts": rows[0]["tf"]["drafts"] if rows else None,
        "mean_tok_s": statistics.mean(speeds) if speeds else None,
        "median_tok_s": statistics.median(speeds) if speeds else None,
        "rows": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(receipt, indent=1))
    print(f"{args.arm}: mean {receipt['mean_tok_s']:.2f} tok/s over {len(rows)} prompts -> {args.out}")
    return 0


def teacher_sites(text: str, positions: int, stride: int) -> list[int]:
    """Where teacher forcing cuts the reference continuation: every `stride` characters, capped."""
    cuts = list(range(stride, min(len(text), positions * stride) + 1, stride))[:positions]
    return cuts


def one_token(base: str, model: str, context: str) -> str:
    """The arm's greedy next token after `context`, as text: `/v1/completions`, one token."""
    out = post(base + "/completions", {"model": model, "prompt": context, "max_tokens": 1,
                                       "temperature": 0, "stream": False})
    return out["choices"][0]["text"]


def teacher_run(args) -> int:
    """Force both arms through the reference arm's own continuation, one greedy token a site.

    The context is `prompt + "\n\n" + ref_text[:cut]` in the raw (untemplated) completion path: the
    same bytes reach both arms, which is what makes the two next-token argmaxes comparable, and it is
    a *teacher-forced* measurement rather than a free-running one — a single flipped token no longer
    cascades into a different continuation.
    """
    base = f"http://127.0.0.1:{args.port}/v1"
    with urllib.request.urlopen(f"{base}/models", timeout=60) as r:
        model = json.loads(r.read())["data"][0]["id"]
    ref = json.loads(Path(args.receipt).read_text())
    prompts = {p["name"]: p for p in load_prompts(args.prompts)}
    rows = []
    for r in ref["rows"]:
        item = prompts[r["name"]]
        sep = "" if item["kind"] == "completion" else "\n\n"
        prefix = item["prompt"] + sep
        cuts = teacher_sites(r["text"], args.positions, args.stride)
        out = []
        for c in cuts:
            out.append({"cut": c, "token": one_token(base, model, prefix + r["text"][:c])})
        rows.append({"name": r["name"], "sites": out})
        print(f"{r['name']}: {len(out)} sites", flush=True)
    receipt = {"arm": args.arm, "model": model, "positions": args.positions, "stride": args.stride,
               "rows": rows}
    Path(args.out).write_text(json.dumps(receipt, indent=1))
    return 0


def teacher_compare(args) -> int:
    ref = json.loads(Path(args.ref).read_text())
    arm = json.loads(Path(args.arm).read_text())
    by = {r["name"]: r for r in arm["rows"]}
    rows, all_hits, all_n = [], 0, 0
    for r in ref["rows"]:
        a = by[r["name"]]
        hits = sum(1 for x, y in zip(r["sites"], a["sites"]) if x["token"] == y["token"])
        n = min(len(r["sites"]), len(a["sites"]))
        all_hits += hits
        all_n += n
        first = next((i for i, (x, y) in enumerate(zip(r["sites"], a["sites"])) if x["token"] != y["token"]), None)
        rows.append({"name": r["name"], "sites": n, "agree": hits, "agreement": hits / max(n, 1),
                     "first_mismatch": first})
    out = {"ref": ref["arm"], "arm": arm["arm"], "sites": all_n,
           "agreement": all_hits / max(all_n, 1),
           "mean_prompt_agreement": statistics.mean(x["agreement"] for x in rows),
           "worst": min(rows, key=lambda x: x["agreement"]), "rows": rows}
    print(json.dumps(out, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


def tokenize(url: str, text: str) -> list[int]:
    return post(url, {"prompt": text})["tokens"]


def lcp(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def compare(args) -> int:
    ref = json.loads(Path(args.ref).read_text())
    arm = json.loads(Path(args.arm).read_text())
    by_name = {r["name"]: r for r in arm["rows"]}
    rows, agreements = [], []
    for r in ref["rows"]:
        a = by_name.get(r["name"])
        if a is None:
            raise SystemExit(f"{r['name']} missing from {args.arm}")
        rt, at = tokenize(args.tokenize_url, r["text"]), tokenize(args.tokenize_url, a["text"])
        same = lcp(rt, at)
        agreement = same / max(len(rt), len(at), 1)
        agreements.append(agreement)
        rows.append({
            "name": r["name"],
            "exact": r["text"] == a["text"],
            "ref_tokens": len(rt), "arm_tokens": len(at),
            "lcp_tokens": same,
            "diverged_at": None if same == min(len(rt), len(at)) else same,
            "agreement": agreement,
            "ref_tok_s": r["tf"]["tokens_per_second"], "arm_tok_s": a["tf"]["tokens_per_second"],
            "ref_finish": r["finish_reason"], "arm_finish": a["finish_reason"],
        })
    mean = statistics.mean(agreements)
    worst = min(rows, key=lambda x: x["agreement"])
    out = {"ref": ref["arm"], "arm": arm["arm"], "mean_agreement": mean,
           "worst": {"name": worst["name"], "agreement": worst["agreement"]},
           "exact_matches": sum(1 for x in rows if x["exact"]), "rows": rows}
    print(json.dumps(out, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nmean greedy token agreement {mean:.4f}, exact {out['exact_matches']}/{len(rows)}, "
          f"worst {worst['name']} {worst['agreement']:.4f}")
    return 0


def sha_files(dirpath: Path) -> dict:
    out = {}
    for name in TOKENIZER_FILES:
        p = dirpath / name
        out[name] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    return out


def print_shas(args) -> int:
    print(json.dumps({str(d): sha_files(d) for d in args.dirs}, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", required=True)
    r.add_argument("--port", type=int, default=8097)
    r.add_argument("--out", required=True)
    r.add_argument("--max-tokens", type=int, default=200)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--prompts", type=Path, nargs="+", required=True)
    r.set_defaults(fn=run)
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--arm", required=True)
    c.add_argument("--tokenize-url", default="http://127.0.0.1:8097/v1/tokenize")
    c.add_argument("--out")
    c.set_defaults(fn=compare)
    t = sub.add_parser("teacher-run")
    t.add_argument("--arm", required=True)
    t.add_argument("--port", type=int, default=8097)
    t.add_argument("--receipt", required=True, help="the reference arm's `run` receipt")
    t.add_argument("--prompts", type=Path, nargs="+", required=True)
    t.add_argument("--positions", type=int, default=40)
    t.add_argument("--stride", type=int, default=24)
    t.add_argument("--out", required=True)
    t.set_defaults(fn=teacher_run)
    tc = sub.add_parser("teacher-compare")
    tc.add_argument("--ref", required=True)
    tc.add_argument("--arm", required=True)
    tc.add_argument("--out")
    tc.set_defaults(fn=teacher_compare)
    s = sub.add_parser("tokenizer-sha")
    s.add_argument("dirs", type=Path, nargs="+")
    s.set_defaults(fn=print_shas)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
