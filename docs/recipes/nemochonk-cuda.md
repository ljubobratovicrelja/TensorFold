# NemoChonk (Mistral 5 Nano 95B-A7B) on CUDA — Dynamic MoE Top-k & REAP Profiling

Target: `mistral_large5` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) on NVIDIA GB10 (`sm_121`).

## MoE geometry

From [config.zig](../../zig/src/families/nemochonk/config.zig):

- **Blocks:** 72 sublayers mapped into 40 blocks — 32 GDP, 8 DSA, **28 MoE** FFN blocks, and 4 dense FFN blocks (plus 1 optional MoE MTP draft head).
- **Routed experts per MoE layer:** **512** (MXFP4, `expert_hidden_dim = 4096`, `expert_latent_dim = 768`).
- **Shared experts per MoE layer:** **1** (always active).
- **Total routed experts:** `28 × 512 = 14,336` in the trunk (`29 × 512 = 14,848` including the MTP head).
- **Default routing:** top-10 (`num_experts_per_tok = 10`), sigmoid + score-space bias selection, renormalized to `routed_scale = 3.16`, followed by RMSNorm (`eps = 1e-5`) in `nemochonk_moe_combine_norm` before `up_proj` and wide-residual write.

## Runtime flags

Both flags are opt-in and only accepted by `mistral_large5` (other CUDA families refuse them in `cuda_refusal.zig`).

### `--moe-top-k <N|auto>`

Overrides the number of routed experts evaluated per token without reallocating scratch buffers (buffers stay sized for checkpoint `top_k = 10`).

- **Fixed `N` (`1..checkpoint top_k`, default `10`):**
  `nemochonk_route_sigmoid_topk` selects the top `N` experts and renormalizes their sigmoid scores so their weights sum to `routed_scale` (`3.16`).
  Applied to both trunk MoE layers and the MTP head.
- **`auto` (per-token, per-layer dynamic top-k):**
  Selects the top `k_max = 10` experts, then keeps the fewest experts (`k_min <= k <= k_max`) whose cumulative sigmoid score reaches `mass * total_top10_score`.
  - Dropped slots are written as `(-1, 0.0)`; kept slots are renormalized to `routed_scale`.
  - `nemochonk_moe_plan` skips `-1` entries so `mxfp4_w1` / `mxfp4_w2` never read weights or compute outputs for dropped experts.
  - `nemochonk_moe_combine_norm` skips `ws[k] == 0.0f` so uninitialized values in uncomputed slots cannot leak into the sum.
  - Works natively in mixed multi-lane batches with **no extra CUDA graph keys**.
  - Tunable without recompiling via environment variables:
    - `TF_NEMOCHONK_MOE_AUTO_MIN` (default: `3`, clamped to `1..top_k`)
    - `TF_NEMOCHONK_MOE_AUTO_MASS` (default: `0.60`, clamped to `0.05..1.0`)
  - Logs the live `k` histogram to stderr/journalctl at verify round 25, every 500 verify rounds, and on shutdown (`nemochonk moe auto-k (live|final): ...`).

### `--moe-profile <PATH>`

Disabled by default (no extra buffers allocated; uniform skipped branch in `nemochonk_moe_combine_norm`).

When enabled, accumulates per `(layer, expert)` on device (safe inside CUDA graphs):

- `hits` (`u64`): routing hit count
- `weight_sum` (`f64`): sum of renormalized gating weights (`top_wt`)
- `reap_sum` (`f64`): sum of `top_wt[k] * ||pair_out[r, k, :]||_2` (REAP gate-weighted activation norm in the `D = 768` latent space, before `up_proj`)
- `k_hist` (`u64[top_k]`) and `mean_k` (`f64`): distribution of chosen `k` per layer

The trunk MoE blocks are recorded as layers `0..27`; the MTP head is isolated as layer `28` (`"mtp": true`). Written as JSON on clean shutdown (`SIGTERM` / `deinit()`).

Example:

```bash
tensorfold-native serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --port 8005 \
  --kv-cache fp8 \
  --moe-top-k auto \
  --moe-profile "$HOME/.cache/tensorfold/moe-profile/nemochonk-nano-95b.json"
```

## Build note

Build the CUDA binary with embedded fatbins:

```bash
zig build native -Dnvcc=/usr/local/cuda/bin/nvcc
```

(Without `-Dnvcc=...`, `tensorfold-native` fails on NemoChonk startup with `BuiltWithoutKernels`.)

The startup warning about missing `libtfgrammar.so` is harmless for NemoChonk: CUDA grammar masks are not implemented for this family yet (`error.StructuresUnsupported`).

## Measured results (NVIDIA GB10, `sm_121`, `--kv-cache fp8`, MTP-3)

### Fixed `--moe-top-k 5`

- **Renormalization check (`--moe-profile` dump):** `avg_wt = 0.6320` on every layer including MTP (`3.16 / 5 = 0.6320` exact).
- **Single-lane spot checks:** 57.9–73.6 tok/s (bat-and-ball reasoning: 70.7 tok/s, `accepted=192/314`; RMSNorm vs LayerNorm: 57.9 tok/s, `accepted=221/455`; Python `merge_intervals`: 1,042 tok in 14.16s).
- **4-lane parallel (`reasoning_effort: "low"`, `max_tokens: 4096`):**

  | Lane | Prompt | Output | TTFT | Decode | tok/s | MTP accepted |
  |---:|---:|---:|---:|---:|---:|---:|
  | 0 | 57 | 4,096 | 0.159s | 142.39s | 28.8 | 1465 / 2980 (49.2%) |
  | 1 | 63 | 4,096 | 0.267s | 127.25s | 32.2 | 1794 / 3239 (55.4%) |
  | 2 | 65 | 4,096 | 0.377s | 139.72s | 29.3 | 1527 / 2911 (52.5%) |
  | 3 | 66 | 4,096 | 0.487s | 129.48s | 31.6 | 1745 / 3230 (54.0%) |

  Aggregate: `16,384` tokens in `142.55s` wall time → **114.93 tok/s** (avg **30.5 tok/s/lane**, **52.8%** MTP acceptance).

### Dynamic `--moe-top-k auto` (`k_min=3`, `k_max=10`, `mass=0.60`)

Live router histogram after 25 verify rounds (`62,356` trunk token-layer rows):

```
trunk mean=4.66 (62356 rows) k=3:7.9% k=4:30.0% k=5:50.9% k=6:11.1% k=7:0.1% | mtp mean=4.30 (112 rows)
```

Single-lane spot checks:

| Prompt | Output | Decode tok/s | MTP accepted |
|---|---:|---:|---:|
| Reasoning (bat & ball) | 201 tok | 71.2 | 131 / 204 (64.2%) |
| Factual (RMSNorm vs LayerNorm) | 326 tok | 56.8 | 181 / 388 (46.6%) |
| Code (`merge_intervals`) | 777 tok | 76.1 | 527 / 845 (62.4%) |

## Files changed

- `zig/kernels/cuda/nemochonk_mxfp4_moe.cu` — dynamic top-k + `k_hist` in `nemochonk_route_sigmoid_topk`, `-1` skip in `nemochonk_moe_plan`, `ws[k] == 0.0f` guard + optional REAP accumulation in `nemochonk_moe_combine_norm`.
- `zig/src/families/nemochonk/{kernels,state,forward,backend,native}.zig` — runtime `active_top_k`, auto parameters, profiling buffers, periodic `journalctl` logging, and JSON export on `deinit()`.
- `zig/src/core/engine_api.zig`, `zig/src/server/{cli,cli_gpu_flags}.zig`, `zig/src/native/{cuda_options,cuda_refusal}.zig` — `--moe-top-k <N|auto>` and `--moe-profile <PATH>` plumbing and non-NemoChonk refusals.
