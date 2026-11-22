#!/usr/bin/env python3
"""Cross-lane-width numerics: the same stream at lane width 1 and at lane width 2.

The engine's losslessness claims were made at one lane and between arms, never between lane
widths. This client asks the narrow question: for one prompt, one seed and one greedy
configuration, is the stream a single lane produces the same stream a batch of lanes produces?

For each prompt it runs, in order:
  warm-up   one request (excluded from the tables; it only puts the prompt in the cache),
  reps      one request alone (width 1) and one wave of `--wave` identical requests fired
            together through a barrier, `--reps` times.

Per stream it keeps the raw SSE chunks (one file per stream under `--raw`) so the token stream can
be decoded from the run's raw output, the reply's token ids (`return_token_ids`, the response's
`tensorfold` block), and the server's own `done` line for that reply id — sha, rounds,
accepted/drafted, cached. The `done` line is read from the server log after the run and matched by
reply id, so every number is attributable to one stream, not to a group.

Two different things can move a stream and the tables separate them:
  * the token ids differ          -> the verified arithmetic differed (batch-width numerics);
  * the tokens agree, the pieces differ -> the round boundaries moved (acceptance shape), which is
    a segmentation effect, not a token effect.

Usage (one server at a time on this box; the server itself is started by the driver, not here):

    python3.12 tools/dflash2/harness/lane_divergence.py \
        --base http://127.0.0.1:8099 --model qwen3.8-flash-next \
        --prompts <prompts.json> --wave 2 --reps 3 --tokens 64 --seed 1234 \
        --log <server boot log> --raw <dir> --out <rows.jsonl>

    python3.12 tools/dflash2/harness/lane_divergence.py --compare <rows.jsonl> --out <table.json>

Rows: one JSON line per stream. `--compare` reads those lines back; nothing is recomputed from a
summary that was thrown away.
"""

import argparse
import json
import re
import statistics
import threading
import time
import urllib.request

DONE = re.compile(
    r"done (\S+) prompt=(\d+) cached=(\d+) thinking=(\w+) effort=(\w+) tokens=(\d+) sha=(\w+) "
    r"finish=(\w+).*?rounds=(\d+) accepted=(\d+)/(\d+) ttft=(\S+) decode=(\S+) elapsed=(\S+) "
    r"queued=(\S+) tok/s=(\S+)"
)

T975 = {7: 2.365, 8: 2.306, 11: 2.201, 15: 2.131, 19: 2.093, 23: 2.069, 31: 2.040}


def t975(df):
    """Two-sided 95% t for the small samples this harness runs at; 1.96 beyond the table."""
    if df < 2:
        return None
    for key in sorted(T975):
        if df <= key:
            return T975[key]
    return 1.96


def get_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def quiescence(base):
    """The load ledger read before a group: `running` and `waiting` must both be 0."""
    try:
        load = get_json(base + "/v1/load", timeout=5)
    except Exception as exc:  # noqa: BLE001 - a telemetry read that fails is recorded, not fatal
        return {"error": type(exc).__name__}
    return {"running": load.get("running"), "waiting": load.get("waiting"), "lanes": load.get("lanes"),
            "lanes_free": (load.get("capacity") or {}).get("lanes_free")}


def one(base, model, prompt, tokens, seed, gate=None, raw_path=None):
    body = {"model": model, "max_tokens": tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "ignore_eos": True, "seed": seed,
            "return_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    if gate is not None:
        gate.wait(timeout=30)
    t0 = time.perf_counter()
    chunks, pieces, usage, finish, reply_id = [], [], None, None, None
    runtime, spec = None, None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            chunks.append(obj)
            reply_id = reply_id or obj.get("id")
            u = obj.get("usage")
            if u:
                usage = u
            tf = obj.get("tensorfold")
            if tf:
                runtime = tf
            sp = obj.get("speculative")
            if sp:
                spec = sp
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ch.get("text") or ""
                if piece:
                    pieces.append(piece)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    wall = time.perf_counter() - t0
    if raw_path:
        with open(raw_path, "w") as f:
            f.write("\n".join(json.dumps(c) for c in chunks) + "\n")
    return {"reply_id": reply_id, "pieces": pieces, "chars": sum(len(p) for p in pieces),
            "token_ids": (runtime or {}).get("token_ids"), "token_sha256": (runtime or {}).get("token_sha256"),
            "speculative": spec, "usage_tokens": (usage or {}).get("completion_tokens"), "finish": finish,
            "wall_s": round(wall, 3)}


def first_diverge(a, b):
    """First index where two sequences differ; None when they are equal. `None` input = ids not captured."""
    if a is None or b is None:
        return "ids not captured"
    n = min(len(a), len(b))
    for k in range(n):
        if a[k] != b[k]:
            return k
    return None if len(a) == len(b) else n


def run(args):
    prompts = json.load(open(args.prompts))
    lock = threading.Lock()
    rows = []
    out = open(args.out, "w")
    for item in prompts:
        base_gate = quiescence(args.base)
        warm = one(args.base, args.model, item["prompt"], args.tokens, args.seed,
                   raw_path=f"{args.raw}/{item['name']}-warm.jsonl")
        rows.append({"prompt": item["name"], "cell": "warm-up", "stream": 0, **base_gate, **warm})
        for rep in range(1, args.reps + 1):
            solo = quiescence(args.base)
            stream1 = one(args.base, args.model, item["prompt"], args.tokens, args.seed,
                          raw_path=f"{args.raw}/{item['name']}-w1-r{rep}-s0.jsonl")
            rows.append({"prompt": item["name"], "cell": "width1", "rep": rep, "stream": 0,
                         **solo, **stream1})
            time.sleep(2)
            gate = threading.Barrier(args.wave)
            wave_gate = quiescence(args.base)
            got = [None] * args.wave
            threads = [threading.Thread(target=lambda i=i: got.__setitem__(
                i, one(args.base, args.model, item["prompt"], args.tokens, args.seed, gate,
                        f"{args.raw}/{item['name']}-w{args.wave}-r{rep}-s{i}.jsonl")))
                for i in range(args.wave)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            for i, s in enumerate(got):
                rows.append({"prompt": item["name"], "cell": f"width{args.wave}", "rep": rep,
                             "stream": i, **wave_gate, **s})
            time.sleep(1)
    for row in rows:
        out.write(json.dumps(row) + "\n")
    out.close()
    print(f"{len(rows)} streams written to {args.out}")


def compare(args):
    rows = [json.loads(line) for line in open(args.out)]
    by = {}
    for row in rows:
        by.setdefault((row["prompt"], row.get("cell"), row.get("rep"), row["stream"]), row)

    done = {}
    if args.log:
        for line in open(args.log):
            m = DONE.search(line)
            if m:
                done[m.group(1)] = {"prompt_tokens": int(m.group(2)), "cached": int(m.group(3)),
                                    "thinking": m.group(4), "effort": m.group(5),
                                    "tokens": int(m.group(6)), "sha": m.group(7), "finish": m.group(8),
                                    "rounds": int(m.group(9)), "accepted": int(m.group(10)),
                                    "drafted": int(m.group(11)), "ttft_s": float(m.group(12)),
                                    "decode_s": float(m.group(13)), "queued_s": float(m.group(14))}
    for row in rows:
        row["done"] = done.get(row["reply_id"])

    # noise floor: do streams agree inside one width?
    within = {"width1": [], f"width{args.wave}": []}
    for prompt in sorted({r["prompt"] for r in rows}):
        w1 = [r for r in rows if r["prompt"] == prompt and r.get("cell") == "width1"]
        ref = w1[0]
        within["width1"].append(all(first_diverge(ref["token_ids"], r["token_ids"]) is None for r in w1))
        waves = {}
        for r in (r for r in rows if r["prompt"] == prompt and r.get("cell") == f"width{args.wave}"):
            waves.setdefault(r["rep"], []).append(r)
        within[f"width{args.wave}"].append(all(
            first_diverge(waves[rep][0]["token_ids"], r["token_ids"]) is None
            for rep in sorted(waves) for r in waves[rep]))

    table, deltas = [], []
    for prompt in sorted({r["prompt"] for r in rows}):
        for rep in range(1, args.reps + 1):
            ref = by[(prompt, "width1", rep, 0)]
            for stream in range(args.wave):
                arm = by[(prompt, f"width{args.wave}", rep, stream)]
                tok = first_diverge(ref["token_ids"], arm["token_ids"])
                piece = first_diverge(ref["pieces"], arm["pieces"])
                text = "".join(ref["pieces"]) == "".join(arm["pieces"])
                r1, r2 = ref.get("done"), arm.get("done")
                table.append({"prompt": prompt, "rep": rep, "stream": stream,
                              "tokens_compared": len(arm["token_ids"] or []),
                              "first_diverging_token": tok, "first_diverging_piece": piece,
                              "text_equal": text, "token_equal": tok is None,
                              "sha_equal": bool(r1 and r2 and r1["sha"] == r2["sha"]),
                              "accept1": (f"{r1['accepted']}/{r1['drafted']}" if r1 else "not measured"),
                              "rounds1": r1["rounds"] if r1 else None,
                              "accept2": (f"{r2['accepted']}/{r2['drafted']}" if r2 else "not measured"),
                              "rounds2": r2["rounds"] if r2 else None,
                              "cached1": r1["cached"] if r1 else None, "cached2": r2["cached"] if r2 else None,
                              "accepted_delta": (r2["accepted"] - r1["accepted"]) if (r1 and r2) else None})
                if r1 and r2:
                    deltas.append(r2["accepted"] - r1["accepted"])

    summary = {
        "streams": len(rows),
        "token_equal_within_width1": f"{sum(within['width1'])}/{len(within['width1'])}",
        "token_equal_within_wave": f"{sum(within[f'width{args.wave}'])}/{len(within[f'width{args.wave}'])}",
        "token_equal_across_widths": f"{sum(1 for t in table if t['token_equal'])}/{len(table)}",
        "sha_equal_across_widths": f"{sum(1 for t in table if t['sha_equal'])}/{len(table)}",
        "text_equal_across_widths": f"{sum(1 for t in table if t['text_equal'])}/{len(table)}",
        "accepted_delta_paired": {
            "n": len(deltas), "mean": round(statistics.mean(deltas), 3) if deltas else None,
            "sd": round(statistics.pstdev(deltas), 3) if len(deltas) > 1 else None,
            "ci95": ([round(statistics.mean(deltas) - t975(len(deltas) - 1) * statistics.stdev(deltas)
                            / (len(deltas) ** 0.5), 3),
                      round(statistics.mean(deltas) + t975(len(deltas) - 1) * statistics.stdev(deltas)
                            / (len(deltas) ** 0.5), 3)] if len(deltas) > 1 else None),
            "note": "paired by prompt and rep (same positions); delta in accepted tokens per stream",
        },
    }
    result = {"summary": summary, "rows": table}
    json.dump(result, open(args.table, "w"), indent=1)
    for key in ("token_equal_within_width1", "token_equal_within_wave",
                "token_equal_across_widths", "sha_equal_across_widths",
                "text_equal_across_widths"):
        print(f"{key}: {summary[key]}")
    print("accepted_delta_paired:", json.dumps(summary["accepted_delta_paired"]))
    diverged = [t for t in table if not t["token_equal"]]
    for t in diverged:
        print(f"  {t['prompt']} rep{t['rep']} stream{t['stream']}: token {t['first_diverging_token']}, "
              f"piece {t['first_diverging_piece']}, accept {t['accept1']} -> {t['accept2']}, "
              f"rounds {t['rounds1']} -> {t['rounds2']}")
    if not diverged:
        print("  no stream diverged at the token level")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8099")
    p.add_argument("--model", default="qwen3.8-flash-next")
    p.add_argument("--prompts")
    p.add_argument("--wave", type=int, default=2)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--log")
    p.add_argument("--raw")
    p.add_argument("--out", required=True)
    p.add_argument("--table")
    p.add_argument("--compare", action="store_true")
    args = p.parse_args()
    if args.compare:
        if not args.table:
            p.error("--compare needs --table")
        compare(args)
    else:
        if not args.prompts or not args.raw:
            p.error("a run needs --prompts and --raw")
        run(args)


if __name__ == "__main__":
    main()
