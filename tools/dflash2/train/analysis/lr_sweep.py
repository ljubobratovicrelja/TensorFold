"""How far can the drafter move before acceptance degrades?"""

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
TARGET = Path("/home/relja/Models/az-fp4-local-top5")
VAL = Path("/tmp/dflash2-run/fixtures/val")
GAMMA = 4.0


class TD(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.d = forward.Drafter(SHIPPED, TARGET, "cuda")
        self.layers = torch.nn.ModuleList(
            [torch.nn.ParameterDict({k: torch.nn.Parameter(v.detach().clone().float()) for k, v in L.items()}) for L in self.d.layers]
        )

    def bf16_layers(self):
        return [{k: v.to(torch.bfloat16) for k, v in L.items()} for L in self.layers]

    def block_logits(self, ctx_rows, anchor, pos):
        d = self.d
        ctx = d.fuse(ctx_rows)
        ids = torch.tensor([anchor] + [forward.MASK] * (forward.BLOCK - 1), device=d.device, dtype=torch.long)
        h = F.embedding(ids, d.embed)
        lo = pos - ctx.shape[0]
        for i, L in enumerate(self.bf16_layers()):
            h = d._layer_forward(L, h, ctx, lo, pos, i, None)
        return d.head_logits(forward.rms_norm(h[1:], d.top["norm"]))

    def loss(self, fx, pos):
        logits = self.block_logits(forward.ctx_rows_for(fx, pos), int(fx["ids"][pos]), pos)
        t = fx["ids"][pos + 1 : pos + forward.BLOCK].to(self.d.device).long()
        ce = F.cross_entropy(logits, t, reduction="none")
        w = torch.exp(-torch.arange(ce.numel(), device=ce.device) / GAMMA)
        return (ce * w).sum() / w.sum()


def sync(m):
    for i, L in enumerate(m.layers):
        for k, v in L.items():
            m.d.layers[i][k] = v.detach().to(torch.bfloat16)


@torch.no_grad()
def evaluate(m, fixtures, stride=16):
    sync(m)
    ce, acc, rounds = [], 0, 0
    for d in fixtures:
        fx = forward.load_fixture(d)
        n = fx["ids"].numel()
        for pos in range(64, n - forward.BLOCK, stride):
            lg = m.block_logits(forward.ctx_rows_for(fx, pos), int(fx["ids"][pos]), pos)
            ce.append(F.cross_entropy(lg, fx["ids"][pos + 1 : pos + forward.BLOCK].to("cuda").long()).item())
            out = m.d.round(forward.ctx_rows_for(fx, pos), int(fx["ids"][pos]), pos)
            hit = 0
            for a, b in zip(out["proposals"], fx["ids"][pos + 1 : pos + forward.BLOCK].tolist(), strict=False):
                if int(a) != int(b):
                    break
                hit += 1
            acc += hit
            rounds += 1
    return float(np.mean(ce)), acc / rounds


def main():
    fixtures = sorted(p for p in VAL.iterdir() if p.is_dir() and (p / "manifest.json").exists())
    fx = [forward.load_fixture(d) for d in fixtures]
    for lr in (2e-6, 1e-5, 3e-5):
        m = TD()
        ce0, acc0 = evaluate(m, fixtures)
        opt = torch.optim.AdamW(list(m.layers.parameters()), lr=lr)
        rng = np.random.default_rng(0)
        m.train()
        for step in range(40):
            f = fx[step % len(fx)]
            pos = int(rng.integers(64, f["ids"].numel() - forward.BLOCK))
            loss = m.loss(f, pos)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.layers.parameters(), 1.0)
            opt.step()
        ce1, acc1 = evaluate(m, fixtures)
        print(f"lr {lr:g}  ce {ce0:.3f}->{ce1:.3f}  accept {acc0:.3f}->{acc1:.3f} ({acc1 - acc0:+.3f})")
        del m
        torch.cuda.empty_cache()


main()
