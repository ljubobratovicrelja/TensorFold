# Qwen4-35B-A3B on the Spark — port record

Status: **deployed** 2026-12-05 on `:8005` (`dgx-qwen4.service`). Branch `qwen4-35b-port`, cut
from `running` at `355b2a8a4`. Worktree `~/Projects/TensorFold/.worktrees/running`. This file is
the record of what the port took, what it measures, and what is still open; the deployment-side
change is journalled in `~/Spark/JOURNAL.md` (2026-12-05).

> Follow-up: [docs/design/flashnext-dual-geometry.md](../design/flashnext-dual-geometry.md) restores
> Qwen3.8-Flash-Next support alongside Qwen4-35B-A3B via `-Dflashnext-geometry=flash_next|qwen4_35b`.

Checkpoint: `RadixArk/Qwen4-35B-A3B-NVFP4` (ModelOpt `MIXED_PRECISION` — experts `NVFP4` g16,
n-gram table `FP8`, every dense projection and `lm_head` BF16; 43.72 GiB, 11 shards, 124,267
tensors). Base geometry: 40 layers, hidden 2048, 256 experts / 8 active, moe 512, shared 512,
head_dim 256, **nv = 32**, nk = 16, `hc_count` 4 / lowrank 256, `ngram_size` 3, PLE 2048 at
layer 2, vocab 248320, `max_position_embeddings` 1048576 (native, no rope-yarn).

## Why this pack and not an MLX one

Every published Qwen4 MLX pack is affine **g64**, and the CUDA glue's affine path carries no g64
expert support — the oQ4e serve was refused with *"config.json's quantization.group_size differs
from the supported Flash Next CUDA layout"*. The ModelOpt pack passes `cuda_config.modeloptMismatch`
structurally with **zero metadata edits**: `quantization_config` lives inside `config.json`
(`hf_quant_config.json` is never read by our loader).

## The bug that mattered: DeltaNet head count

First serve loaded in 26 s and emitted `"!!!!!!!!!!!!"` for every prompt at 38 tok/s, identical
`token_sha256` — input-independent. `TF_FLASHNEXT_NANWATCH` localised it to `s.gout` at layer 38
(8192 of 98304 NaN), spreading to the argmax.

Cause: the CUDA DeltaNet kernels were instantiated for Flash-Next's **NV = 48** value heads against
Qwen4's **nv = 32**. `zig/kernels/cuda/flashnext_batch.cu:49` had `constexpr int NK = 16, NV = 48`
with eight instantiations, and `flashnext_gdn_fused.cuh` / `flashnext_gdn_tpr.cuh` carried the same
constant — per layer, conv channels 10,240 vs 8,192 and out-projection 8192×4096 vs 8192×2731, with
a 3 MiB state stride into a 2 MiB allocation.

Lesson: a green build and a plausible tok/s prove nothing about a geometry port. Change the Zig
geometry, change the CUDA `constexpr` in the same commit.

## Family admission

`zig/src/core/engine_api.zig` gains `qwen4_tags = { "qwen4_exp", "qwen4_moe" }`;
`families/flashnext/cuda_lanes.zig` declares `model_type` plus `also_model_types`; `native/cuda.zig`
selects through `cuda_families.serving()` with **own tags matched before aliases** — naive aliasing
rerouted `nemotron_h_omni` and broke its `--slide` refusals, so the ordering is pinned by an
assertion. Metal and HIP are deliberately *not* widened: neither can actually open this pack, and a
capability table that lies is worse than one that omits.

## Performance, measured on this box

- **34.5 tok/s serial, ~66 tok/s drafted** (24-prompt mean; 59.0 on the 300-token prose prompt),
  against Qwen3.6-35B-A3B's 66.3 serial / 113.0 drafted on the same binary.
- Resident **23.89 GiB** with fp8 KV; 3.91 GiB per 262,144-token lane; load ~26 s.
- Per-stage, per layer (`TF_FLASHNEXT_LAYER_TIME=1`, graphs off): `qkv` 0.21 ms, `mlp` 0.145,
  `ap` 0.088, `cmi` 0.074, `cai` 0.068, `attn` 0.026; `lm_head` 4.15 ms of the ~29 ms step.
- **5.15 GB read per decode step at 177 GB/s effective.** The box's measured achievable peak is
  244 GB/s (the BF16 `lm_head` GEMV hits it); nominal 273 is not reachable.

The gap to Qwen3.6 is **bytes, not kernels**: 334 hyper-connection tensors Qwen3.6 does not have
(0.68 GB/step), BF16 dense (2.6 vs its 1.9 GB) and a BF16 `lm_head` (1.02 vs 0.51 GB). Kernel-level
nsys puts our kernels at 85–100 % of achievable peak for the bytes they read; the small matrices
(hc mixes, routed experts, router) are **DRAM-efficiency bound** across 8–9 interleaved expert
streams, and six bit-exact experiments (warps, unit width, CTA width, tile shape, stage depth, block
count) all measured flat. Only shared-down moved: 117 → 130 GB/s, step 28.904 → 28.827 ms.

## Quantisation experiments — both refused, with cause

**Dense FP8 (200 projections → E4M3 + UE8M0 g32).** Built, verified, and not shipped. 1.26 GB
saved per step; 2.66 % weight rel-L2 per matrix — the format's real cost at a 3-bit mantissa with a
power-of-two block scale. The plumbing was proven correct afterwards: the kernel reproduces a
float64 reference of `code·2^(byte−127)` to 8e-8, three orders below the quantisation error. At the
logits it keeps top-1 12/12 at short horizon with Δlogit ≈ 11 % median — but free-running greedy
agreement over 200 tokens is only **0.221**, so the trade is real and unquantified without a
benchmark this box does not have. Speed would have been 45.4 serial / 74.8 drafted.

**FP8 `lm_head`.** Free but inert: +0.8 % (34.4 → 34.7 tok/s, decode 8.681 → 8.612 s), outputs
bit-identical — because `cuda_head_fp8.zig` uses per-row E4M3 plus an exact BF16 rescore of the
top-64, which is also why the arm cannot be used as a control for the dense path.

## What the engine cannot do yet

- **Window.** `prompt.max_tokens` is `weights.window`, a comptime **262144**
  (`zig/src/families/flashnext/cuda_prompt_wt.zig:53`), so `--context` above that is refused with
  `ContextOverWindow` (`cuda_lanes_load.zig:21`). Raising it to 1048576 built green and crashed in
  a launch (grid 192, block 256, 98 KB smem) — at 512k *and* at 262k — so it was reverted. 512k per
  lane is memory-feasible (3.91 GiB per 262k, 83.7 GiB free at 262k × 4); the constant and what it
  sizes are the blocker, not RAM.
- **Disk tier.** `--spill-gib 40` crashes this model on load with `CUDA_ERROR_ILLEGAL_ADDRESS`,
  reproduced with the flag alone at 262k × 4 and with the learn flags in either combination. The
  served unit therefore runs a RAM-only prompt cache: a cold 262k restore is a full prefill instead
  of a ~0.7 s disk read.
- **MTP** now loads from the pack's own `mtp.*` tensors; the earlier `MissingTensor` was the
  Flash-Next literal geometry in `cuda_mtp*`, fixed alongside the head count.
- The fidelity CLI path (`flashnext-fidelity-single`) dies with `CUDA_ERROR_ILLEGAL_ADDRESS` above
  ~40-token prompts even on the untouched BF16 pack, while the HTTP serve path handles 90-token
  prompts — the harness, not the engine. Any future A/B must not trust it.

## Next, in value order

1. The 512k/1M window: find what the comptime window sizes beyond a cap and make it geometry-true.
2. `--spill-gib` for this geometry — without it long-context restores are expensive.
3. A real quality benchmark (GSM8K or similar) before any dense-quantisation trade is reconsidered.
4. Small-matrix occupancy work is exhausted bit-exactly; further gains need new kernel variants that
   change accumulation order, i.e. a numerics decision.

Open decision for Relja: the pinned-source approval in `zig/tests/fixtures/pocket-serving-approved.tsv`
(`flashnext_batch.cu` `ad38e3c8…` → `f31e4c6e…`). Until that is signed off the test suite keeps
failing on the pinned hash, which is expected after a geometry fix.
