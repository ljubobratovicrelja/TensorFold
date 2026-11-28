"""Does unfreezing the selector move acceptance where head CE alone did not?

Same 40-step budget as lr_sweep.py so the two are comparable. Trains backbone + fc +
candidate_selector.hidden_projection, with the NeMo-style selector CE term over each row's
top-k candidates scored against the ground-truth predecessor.
"""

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
SEL_W = 1.0


class TD(torch.nn.Module):
    def __init__(self, train_codebooks=False):
        super().__init__()
        self.d = forward.Drafter(SHIPPED, TARGET, "cuda")
        self.layers = torch.nn.ModuleList(
            [torch.nn.ParameterDict({k: torch.nn.Parameter(v.detach().clone().float()) for k, v in L.items()}) for L in self.d.layers]
        )
        self.fc = torch.nn.Parameter(self.d.top["fc"].detach().clone().float())
        self.hidden_proj = torch.nn.Parameter(self.d.top["hidden_proj"].detach().clone().float())
        self.train_codebooks = train_codebooks
        if train_codebooks:
            self.pred = torch.nn.Parameter(self.d.top["pred"].detach().clone().float())
            self.succ = torch.nn.Parameter(self.d.top["succ"].detach().clone().float())

    def bf16_layers(self):
        return [{k: v.to(torch.bfloat16) for k, v in L.items()} for L in self.layers]

    def forward_block(self, ctx_rows, anchor, pos):
        """Return (logits over vocab, selector scores over top-k, candidate ids, hn)."""
        d = self.d
        ctx = F.linear(ctx_rows.to(torch.bfloat16), self.fc.to(torch.bfloat16))
        ctx = forward.rms_norm(ctx, d.top["hidden_norm"])
        ids = torch.tensor([anchor] + [forward.MASK] * (forward.BLOCK - 1), device=d.device, dtype=torch.long)
        h = F.embedding(ids, d.embed)
        lo = pos - ctx.shape[0]
        for i, L in enumerate(self.bf16_layers()):
            h = d._layer_forward(L, h, ctx, lo, pos, i, None)
        hn = forward.rms_norm(h[1:], d.top["norm"])
        logits = d.head_logits(hn)
        unary, cand = torch.topk(logits, forward.TOP_K, dim=-1)
        wproj = self.d.top["hidden_proj"]
        pred = self.pred if self.train_codebooks else self.d.top["pred"]
        succ = self.succ if self.train_codebooks else self.d.top["succ"]
        hp = torch.matmul(hn.float(), wproj.float().t())
        return logits, unary, cand, hp, pred, succ

    def loss(self, fx, pos, gamma=GAMMA):
        d = self.d
        logits, unary, cand, hp, pred, succ = self.forward_block(forward.ctx_rows_for(fx, pos), int(fx["ids"][pos]), pos)
        targets = fx["ids"][pos + 1 : pos + forward.BLOCK].to(d.device).long()
        ce = F.cross_entropy(logits, targets, reduction="none")
        w = torch.exp(-torch.arange(ce.numel(), device=ce.device) / gamma)
        block = (ce * w).sum() / w.sum()

        # selector CE: row t's true predecessor is the target's own token at pos+t
        prev = fx["ids"][pos : pos + forward.BLOCK - 1].to(d.device).long()
        ctxr = pred[prev].float() * hp                       # [7, rank]
        sc = unary.float() + torch.matmul(succ[cand].float(), ctxr.unsqueeze(-1)).squeeze(-1)
        hit = (cand == targets.unsqueeze(-1)).any(-1)
        idx = (cand == targets.unsqueeze(-1)).float().argmax(-1)
        sel = F.cross_entropy(sc[hit], idx[hit]) if hit.any() else torch.zeros((), device=d.device)
        return block + SEL_W * sel, block.detach(), sel.detach(), hit.float().mean().detach()


def sync(m):
    for i, L in enumerate(m.layers):
        for k, v in L.items():
            m.d.layers[i][k] = v.detach().to(torch.bfloat16)
    m.d.top["fc"] = m.fc.detach().to(torch.bfloat16)
    m.d.top["hidden_proj"] = m.hidden_proj.detach().to(torch.bfloat16)
    if m.train_codebooks:
        m.d.top["pred"] = m.pred.detach().to(torch.bfloat16)
        m.d.top["succ"] = m.succ.detach().to(torch.bfloat16)


@torch.no_grad()
def evaluate(m, fixtures, stride=16):
    sync(m)
    ce, acc, rounds = [], 0, 0
    for d in fixtures:
        fx = forward.load_fixture(d)
        n = fx["ids"].numel()
        for pos in range(64, n - forward.BLOCK, stride):
            lg, _, _, _, _, _ = m.forward_block(forward.ctx_rows_for(fx, pos), int(fx["ids"][pos]), pos)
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
    for lr, codebooks in ((2e-6, False), (1e-5, False), (1e-5, True)):
        m = TD(train_codebooks=codebooks)
        ce0, acc0 = evaluate(m, fixtures)
        params = list(m.layers.parameters()) + [m.fc, m.hidden_proj]
        if codebooks:
            params += [m.pred, m.succ]
        opt = torch.optim.AdamW(params, lr=lr)
        rng = np.random.default_rng(0)
        m.train()
        for step in range(40):
            f = fx[step % len(fx)]
            pos = int(rng.integers(64, f["ids"].numel() - forward.BLOCK))
            loss, bl, sl, recall = m.loss(f, pos)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        ce1, acc1 = evaluate(m, fixtures)
        tag = "cb" if codebooks else "  "
        print(f"lr {lr:g} {tag} ce {ce0:.3f}->{ce1:.3f}  accept {acc0:.3f}->{acc1:.3f} ({acc1 - acc0:+.3f})  bl {bl:.3f} sel {sl:.3f} recall {recall:.3f}")
        del m
        torch.cuda.empty_cache()


main()
