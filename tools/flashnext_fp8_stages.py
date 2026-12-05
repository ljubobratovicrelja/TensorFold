#!/usr/bin/env python3
"""Aggregate one `TF_FLASHNEXT_LAYER_DUMP` directory into a per-stage table, grouped by family.

Reads `<dir>/rep*/stages.json` (the schema in `docs/design/flashnext-layer-time.md`), keeps the
`decode` passes, and reports, per stage name, the median ms over those passes; then sums each stage
name into its family so the table is readable beside a banner:

    embed, conv_attn_in_*, qkv_*, attn_*, attn_proj_*, conv_mlp_in_*, mlp_*, moe_out_*, head

    python3 tools/flashnext_fp8_stages.py /tmp/fpx/lt-bf16 --json /tmp/fpx/stages-bf16.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def family(stage: str) -> str:
    head, _, _ = stage.rpartition("_")
    return head if head else stage


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--json")
    ap.add_argument("--mode", default="decode")
    args = ap.parse_args(argv)
    passes = []
    for rep in sorted(args.dir.glob("rep*")):
        f = rep / "stages.json"
        if not f.is_file():
            continue
        d = json.loads(f.read_text())
        if d["round"]["mode"] == args.mode:
            passes.append(d)
    if not passes:
        raise SystemExit(f"{args.dir}: no {args.mode} passes")
    per: dict[str, list[float]] = {}
    for d in passes:
        for s in d["stages"]:
            per.setdefault(s["stage"], []).append(s["ms"])
    rows = []
    for name, ms in per.items():
        rows.append({"stage": name, "median_ms": statistics.median(ms), "n": len(ms)})
    rows.sort(key=lambda r: r["stage"])
    fam: dict[str, float] = {}
    for r in rows:
        fam[family(r["stage"])] = fam.get(family(r["stage"]), 0.0) + r["median_ms"]
    total = sum(r["median_ms"] for r in rows)
    out = {"passes": len(passes), "rows": passes[0]["round"]["rows"], "stages": rows,
           "families": [{"family": k, "median_ms": v} for k, v in fam.items()],
           "sum_median_ms": total,
           "round_ms_median": statistics.median(d["round"]["ms"] if "ms" in d["round"] else d["round"]["round_ms"] for d in passes),
           }
    print(f"{len(passes)} {args.mode} passes, rows={out['rows']}, sum of stage medians {total:.3f} ms")
    print(f"{'family':<18}{'ms':>9}{'share':>8}")
    for f in sorted(out["families"], key=lambda x: -x["median_ms"]):
        print(f"{f['family']:<18}{f['median_ms']:>9.3f}{f['median_ms']/total*100:>7.1f}%")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
