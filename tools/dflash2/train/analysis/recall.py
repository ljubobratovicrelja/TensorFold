"""Measure the shipped DFlash2 drafter's candidate recall and selector path on our val fixtures.

Candidate recall = fraction of supervised positions whose ground-truth token is in the head's
top-16. It is the ceiling the selector can reach, so it bounds acceptance before any fine-tune.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/relja/Projects/Qwen3.8-Flash-Next-DFlash2-GB10/tools/dflash2/train")
import forward  # noqa: E402

HF = Path.home() / ".cache/huggingface/hub/models--incoai--Qwen3.8-Flash-Next-DFlash2"
CK = sorted(HF.glob("snapshots/*"))[0]
TARGET = Path.home() / "Models/az-fp4-local-top5"
VAL = Path("/tmp/dflash2-run/fixtures/val")


def main():
    d = forward.Drafter(CK, TARGET, "cuda")
    fix = sorted(p for p in VAL.iterdir() if p.is_dir())
    print("fixtures", len(fix))
    rec_hit = rec_tot = 0
    path_hit = path_tot = 0
    per_slot = {k: [0, 0] for k in range(1, forward.BLOCK)}
    with torch.no_grad():
        for fx in fix:
            f = forward.load_fixture(fx)
            n = len(f["ids"])
            for pos in range(200, n - forward.BLOCK - 2, 97):
                taps = forward.ctx_rows_for(f, pos)
                out = d.round(taps, int(f["ids"][pos]), pos)
                logits = d.head_logits(out["hn"])
                cand = torch.topk(logits, forward.TOP_K, dim=-1).indices
                tgt = f["ids"][pos + 1 : pos + forward.BLOCK].to(logits.device).long()
                hit = (cand == tgt.unsqueeze(1)).any(1)
                rec_hit += int(hit.sum())
                rec_tot += hit.numel()
                for k, h in enumerate(hit.tolist(), start=1):
                    per_slot[k][0] += int(h)
                    per_slot[k][1] += 1
                for k, (p, t) in enumerate(zip(out["proposals"], tgt.tolist(), strict=False), start=1):
                    path_hit += int(p == t)
                    path_tot += 1
    print(f"candidate recall {rec_hit}/{rec_tot} = {rec_hit / rec_tot:.4f}")
    print(f"selector path hit {path_hit}/{path_tot} = {path_hit / path_tot:.4f}")
    for k in sorted(per_slot):
        h, t = per_slot[k]
        if t:
            print(f"  slot {k}: recall {h}/{t} = {h / t:.3f}")


main()
