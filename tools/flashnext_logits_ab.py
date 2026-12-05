#!/usr/bin/env python3
"""Compare two `flashnext-fidelity-single` logit dumps row by row: is the FP8 arm's logit move
consistent with an additive perturbation of the size its weight error predicts?

    python3 tools/compare_logits.py <ref_dir> <arm_dir> [--vocab N]

Each `<id>.bf16` is `rows x vocab` bf16 logits (the fidelity command's own layout).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load(p: Path) -> np.ndarray:
    u = np.frombuffer(p.read_bytes(), dtype="<u2").astype(np.uint32) << 16
    return u.view("<f4").astype(np.float64)


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("arm")
    ap.add_argument("--vocab", type=int, default=248320)
    args = ap.parse_args()
    ref, arm = Path(args.ref), Path(args.arm)
    out = []
    tot_rows = tot_flips = 0
    pred_flips = 0.0
    for f in sorted(ref.glob("*.bf16")):
        a = load(f)
        b = load(arm / f.name)
        if a.shape != b.shape:
            raise SystemExit(f"{f.name}: {a.shape} vs {b.shape}")
        r = a.reshape(-1, args.vocab)
        p = b.reshape(-1, args.vocab)
        for i in range(r.shape[0]):
            xr, xa = r[i], p[i]
            d = xa - xr
            sigma = float(np.sqrt((d**2).mean()))
            denom = max(float(np.linalg.norm(xr) * np.linalg.norm(xa)), 1e-30)
            cos = float((xr * xa).sum() / denom)
            rel = float(np.linalg.norm(d) / max(np.linalg.norm(xr), 1e-30))
            top = np.argsort(-xr)[:2]
            margin = float(xr[top[0]] - xr[top[1]])
            same = int(np.argmax(xa) == top[0])
            rank = int(np.sum(xa > xa[top[0]]))  # 0 = the arm's top
            in_arm_top2 = int(np.sum(xa >= xa[top[0]] - 1e-9))
            z = margin / max(sigma * math.sqrt(2.0), 1e-12)
            pred = 1.0 - phi(abs(z)) * 2 if margin > 0 else 1.0  # two-sided flip chance under N(0, sigma)
            pred = min(max(pred, 0.0), 1.0)
            pred_flips += pred
            tot_rows += 1
            tot_flips += 1 - same
            out.append({
                "case": f.stem, "row": i, "top1_agree": bool(same),
                "ref_margin": margin, "logit_rms": float(np.sqrt((xr**2).mean())),
                "abs_delta_rms": sigma, "delta_over_logit_rms": sigma / max(float(np.sqrt((xr**2).mean())), 1e-30),
                "rel_l2": rel, "cosine": cos, "ref_top1_rank_in_arm": rank,
                "predicted_flip_p": pred,
            })
    print(json.dumps({"rows": tot_rows, "top1_agree": tot_rows - tot_flips, "top1_flip": tot_flips,
                      "flip_rate": tot_flips / max(tot_rows, 1),
                      "predicted_flip_rate_additive_gaussian": pred_flips / max(tot_rows, 1),
                      "median_rel_l2": float(np.median([o["rel_l2"] for o in out])),
                      "median_cosine": float(np.median([o["cosine"] for o in out])),
                      "median_delta_over_logit_rms": float(np.median([o["delta_over_logit_rms"] for o in out])),
                      "detail": out}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
