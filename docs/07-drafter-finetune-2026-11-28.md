# 07 — Fine-tuning the drafter: what was built, what was measured, what it means

**Status: HISTORY / negative result.** Written 2026-11-28 after a 32.6M-token fine-tune run. The run
completed and produced a checkpoint; the checkpoint does **not** beat the shipped drafter and does not
beat MTP. The reason is a recipe error, not a data or hardware limit — see §4. Nothing here is a
serving claim; the served arm was reverted to MTP.

Scope: this page covers only the **training** side. The serving, kernel and quantisation sides are
pages 01–06 and their `source/` material.

## 1. What was built

An executable notebook, `tools/dflash2/train/notebooks/dflash2_finetune_vemloir.ipynb`, which runs the
whole offline loop end to end on the GB10:

1. **Corpus** — `Vemloir/Qwen3.8-Flash-Next-traces` (5.0M tokens, 845 rows), windowed into contiguous
   slices of ≤ 2,048 tokens that end on an assistant turn.
2. **Tap capture** — the served target on `:8099` with `TF_FLASHNEXT_TAP_DUMP`, harvested by
   `tools/dflash2/harness/harvest.py`, one shard at a time, then the shard's ring is deleted before the
   next is captured. Measured 27.1 KB/token of ring; 34.4 KB/token observed on this corpus.
3. **Training** — a trainable wrapper over the parity-gated `tools/dflash2/train/forward.py`. Backbone
   only (5 layers, ~426M params) as `nn.Parameter`; `fc`, `hidden_norm`, `norm` and the selector frozen;
   `embed_tokens`/`lm_head` shared and frozen. Loss: block CE over positions 1..7 with position decay
   γ = 4, AdamW, LR 1e-4, bf16 compute with fp32 master weights.
4. **Export** — 81 tensors to bf16 safetensors + `config.json`, then `quantize/quantize_drafter.py`
   for the fp8 serving artifact.
5. **Evaluation** — a teacher-forced acceptance walk per shard, plus the paired 16-prompt A/B against
   MTP on `:8099`.

Two runs were executed, both 215 shards / 32.6M tokens / ~271 min on this box:

| run | when | objective | loss | val acceptance walk |
|---|---|---|---|---|
| 1 | 21:45 → 02:27 | **wrong RoPE position** (`lo=0, pos=0`) | 6.843 → 5.239 | 0.721 → 0.738, flat |
| 2 | 03:12 → 07:52 | corrected (`lo=pos-ctx, pos=pos`) | 3.615 → 3.702 | 1.279 → 1.705 peak, mean 1.403 |

Run 1's checkpoint is invalid: the executed notebook called `_layer_forward(..., lo=0, pos=0)` for every
block position, so the loss measured a function that never runs at serving time (RoPE at position 0
instead of the real position). The fix landed in the generator at 02:44, after the run finished. Run 2
used the corrected objective. Its checkpoint is the one measured below.

## 2. The served result

Paired 16-prompt A/B, same 16 real-traffic prompts, 384 max tokens, one server at a time on `:8099`,
`--parallel 1 --context 16384 --kv-cache fp8 --thinking`, 16/16 outputs byte-identical:

| arm | tok/s | accept length | accepted/draft | drafts/round |
|---|---:|---:|---:|---:|
| MTP | 47.7 | 2.228 | 0.618 | 2.18 |
| tuned drafter (fp8) | 35.1 | 1.917 | 0.329 | 2.87 |

The tuned drafter is **behind MTP on both axes** and behind the shipped drafter's 2.134 accept length
from the 2026-11-18 session. Training did not move the number it was supposed to move.

Teacher-forced CE on the same 8 held-out fixtures did fall (shipped 4.71 → tuned 4.76 at the corrected
RoPE; the CE numbers are not comparable across the two runs because run 1's CE was measured at the wrong
position). The lesson is the one already in page 06: **teacher-forced CE is not a proxy for acceptance.**

## 3. The measurement that explains it

On the 8 held-out fixtures, with the shipped checkpoint, at anchor positions 97 tokens apart:

| quantity | value |
|---|---:|
| candidate recall — true token in the head's top-k | **0.642** |
| per-slot recall, slots 1–7 | 0.908 / 0.754 / 0.723 / 0.585 / 0.554 / 0.523 / 0.446 |
| accepted per draft offered (served) | 0.329 |

So the head's top-k already contains the right token 64% of the time, and the served arm realises 33%
of it. The drafter is not failing to *propose* candidates; it is failing to *select* them. That is the
selector's job, and the selector was frozen during training.

## 4. The recipe error

The published objective is not "backbone CE". It is block CE **plus a selector term**, and the selector
is trained. From the vendor's own recipe (`TrainDFlash2Recipe`, NeMo AutoModel):

- only block positions 1..block_size−1 are supervised (position 0 is the clean anchor);
- block CE weighted by position decay `w_k = exp(-(k-1)/gamma)`, gamma 7/5/4 for block sizes 16/10/8;
- **plus** a selector term: CE over each position's top-k candidates scored against the ground-truth
  predecessor, weighted by `selector_loss_weight`, with positions whose true token missed the candidate
  list carrying no signal (reported as `candidate_recall`);
- the draft shares and **freezes** the target's `embed_tokens` and `lm_head`; it trains the draft stack,
  the feature projection and the selector;
- `mask_token_id` must be a reserved rare token, never `pad`.

Freezing `fc` and the selector — which this run did — leaves nothing that can change the argmax. The
proposals are chosen by the selector; a trained backbone with a frozen selector produces a different
loss curve and the same acceptance. That is exactly what was observed.

## 5. What the literature says the realistic yield is

| source | result |
|---|---|
| `san-digital/Qwen3.8-Flash-Next-DFlash2` — a fine-tune of this same upstream checkpoint on 2,013 self-distilled conversations (~1.75M tokens, Japanese/CJK + thinking + code) | top-k recall 80.10% → 84.34%; accepted length +8.1% at depth 4, +10.4% at depth 7; 1.4–2.6× over MTP **on its own domain** |
| `shadowpa0327/Qwen3.8-Flash-Next-DSpark` — 95,596 agent sessions / 2.9B tokens | 3.70 accepted tokens per verify step vs MTP 4.24, still 13% behind |
| D-PACE (arXiv 2605.18810) — position-weighted loss | accept length 3.591 → 3.824 over DFlash2 (+6.5%) |
| Draft-OPD (arXiv 2605.29343) — on-policy distillation at the target's verification boundaries | accept length 3.591 → 4.752 over DFlash2 (+32%); both together 4.887 (+36%) |

The last two are the only published results that move acceptance by more than a few points, and both
change the **loss**, not the data volume. A 32.6M-token run with the wrong loss buys nothing; a 5M-token
run with the right one is the published success case.

## 6. What would actually be tried next (not done)

1. **Train the selector.** Unfreeze `fc` and the selector; add the selector CE term; keep the head
   frozen. Gate on candidate recall and accepted-per-draft, not on CE.
2. **Fix the objective before the data.** D-PACE position weighting and Draft-OPD anchors (train on the
   target's actual verification boundaries) are the two published levers with measured gains. Both are
   loss/anchor changes and cost no extra capture.
3. **Re-calibrate the data requirement.** 10–30M tokens was the sizing from the corpus doc; the
   published fine-tune of this checkpoint used 2,013 conversations. The binding constraint is the loss,
   not the token count.
4. **Quantise before claiming.** The tuned checkpoint was measured as fp8, not the deployed affine4, and
   `quantize_drafter.py` reported 2.65% worst relative error on the body. A deployment claim needs the
   affine4 artifact and a paired A/B on the same session.
5. **Accept the MTP ceiling as the prior.** The drafter is 14.9% behind MTP on real traffic with the
   shipped weights; the fine-tune has to close that *and* keep the lead. On the published evidence that
   is a loss-recipe problem, not a data-volume problem.

## 7. Reproduction

```bash
# capture + train + export, one notebook, headless
cd ~/Projects/Qwen3.8-Flash-Next-DFlash2-GB10
tools/dflash2/train/.venv/bin/jupyter nbconvert --to notebook --execute \
  --output-dir /tmp --output full_run.ipynb \
  --ExecutePreprocessor.timeout=86400 \
  tools/dflash2/train/notebooks/dflash2_finetune_vemloir.ipynb

# quantise the exported checkpoint for serving
tools/dflash2/train/.venv/bin/python tools/dflash2/quantize/quantize_drafter.py \
  --src /tmp/dflash2-run/ckpt --out /tmp/dflash2-run/ckpt-fp8

# paired A/B, one arm at a time on :8099
tools/dflash2/train/.venv/bin/python tools/dflash2/harness/accept_ab.py \
  --arm mtp=/tmp/ab16/mtp.log --out /tmp/ab16/rows.jsonl --prompts /tmp/agentic_16.json --max-tokens 384
```

The generator that builds the notebook is committed beside it as `build_nb.py`; regenerate the notebook
with `python3 build_nb.py` from the notebook directory, then `ruff check --extension ipynb:ipynb` and
`ruff format --extension ipynb:ipynb` on it.

The measurement scripts live in `tools/dflash2/train/analysis/`: `recall.py` (candidate recall and
selector path on the val fixtures), `final_compare.py` (shipped vs tuned acceptance and CE),
`lr_sweep.py` and `selector_sweep.py` (the 40-step probes). Their paths are hardcoded to
`/tmp/dflash2-run` and the local model caches; edit the constants at the top before running elsewhere.
