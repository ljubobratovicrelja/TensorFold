"""Definitive comparison: shipped vs tuned DFlash2 drafter on the held-out val fixtures."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path("/home/relja/Projects/Qwen3.8-Flash-Next-DFlash2-GB10")
sys.path.insert(0, str(REPO / "tools/dflash2/train"))
import forward  # noqa: E402

HF = Path.home() / ".cache/huggingface/hub/models--incoai--Qwen3.8-Flash-Next-DFlash2"
SHIPPED = sorted(HF.glob("snapshots/*"))[-1]
TUNED = Path("/tmp/dflash2-run/ckpt")
TARGET = Path("/home/relja/Models/az-fp4-local-top5")
VAL = Path("/tmp/dflash2-run/fixtures/val")


class TrainableDrafter(torch.nn.Module):
    def __init__(self, ckpt, target, device="cuda"):
        super().__init__()
        self.d = forward.Drafter(ckpt, target, device)
        self.layers = torch.nn.ModuleList(
            [torch.nn.ParameterDict({k: torch.nn.Parameter(v.detach().clone()) for k, v in L.items()}) for L in self.d.layers]
        )

    def block_logits(self, ctx_rows, anchor, pos):
        d = self.d
        ctx = d.fuse(ctx_rows)
        ids = torch.tensor([anchor] + [forward.MASK] * (forward.BLOCK - 1), device=d.device, dtype=torch.long)
        h = F.embedding(ids, d.embed)
        # queries sit at the real position; round() passes lo = pos - ctx_len and pos0 = pos
        lo = pos - ctx.shape[0]
        for i, L in enumerate(self.layers):
            h = d._layer_forward(L, h, ctx, lo, pos, i, None)
        return d.head_logits(forward.rms_norm(h[1:], d.top["norm"]))


def sync_drafter(model):
    for i, layer in enumerate(model.layers):
        for k, v in layer.items():
            model.d.layers[i][k] = v.detach()


@torch.no_grad()
def walk(model, fixtures, stride=16):
    sync_drafter(model)
    total = rounds = 0
    per_slot = np.zeros(forward.BLOCK - 1)
    slot_n = np.zeros(forward.BLOCK - 1)
    for d in fixtures:
        fx = forward.load_fixture(d)
        n = fx["ids"].numel()
        for pos in range(64, n - forward.BLOCK, stride):
            out = model.d.round(forward.ctx_rows_for(fx, pos), int(fx["ids"][pos]), pos)
            hit = 0
            for j, (a, b) in enumerate(zip(list(out["proposals"]), fx["ids"][pos + 1 : pos + forward.BLOCK].tolist(), strict=False)):
                if hit == j:
                    slot_n[j] += 1
                    if int(a) == int(b):
                        hit += 1
                        per_slot[j] += 1
            total += hit
            rounds += 1
    return total / max(rounds, 1), rounds, per_slot / np.maximum(slot_n, 1)


@torch.no_grad()
def ce(model, fixtures):
    out = []
    for d in fixtures:
        fx = forward.load_fixture(d)
        pos = 64
        logits = model.block_logits(forward.ctx_rows_for(fx, pos), int(fx["ids"][pos]), pos)
        t = fx["ids"][pos + 1 : pos + forward.BLOCK].to(model.d.device).long()
        out.append(F.cross_entropy(logits, t).item())
    return float(np.mean(out))


def main():
    fixtures = sorted(p for p in VAL.iterdir() if p.is_dir() and (p / "manifest.json").exists())
    print("val fixtures", len(fixtures))
    for name, ckpt in (("shipped", SHIPPED), ("tuned", TUNED)):
        m = TrainableDrafter(ckpt, TARGET)
        acc, rounds, slots = walk(m, fixtures)
        print(f"{name:8s} accept {acc:.4f} rounds {rounds} ce {ce(m, fixtures):.4f} slots {[round(x, 3) for x in slots]}")
        del m
        torch.cuda.empty_cache()
    print("peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2))


main()
