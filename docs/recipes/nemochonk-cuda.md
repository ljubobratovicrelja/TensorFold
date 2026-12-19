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

## Stage profiling (`TF_NEMOCHONK_STAGE_TIMING=1`)

Setting `TF_NEMOCHONK_STAGE_TIMING=1` enables asynchronous CUDA-event stage timing (`StageTimer` in `state.zig` / `forward.zig`; runs eager mode outside CUDA graphs, zero overhead when off). Logs per-bucket breakdowns (`decode(<=16)`, `batch(17..64)`, `prefill(>64)`) to stderr/journalctl at verify round 10, every 50 rounds, and on shutdown.

## GDP NVFP4 with BF16 MSE alignment (`TF_NEMOCHONK_GDP_NVFP4=1`)

When `TF_NEMOCHONK_GDP_NVFP4=1` is set (takes precedence over `TF_NEMOCHONK_GDP_MXFP8=1`), the 32 GDP linear-attention projections (`w_in`, `wo`) are quantized from BF16 to NVFP4 at load with:

- Per-tensor `global_scale = max(|W|) / (6.0 * 448.0)` computed directly from the raw BF16 weights.
- Per-block (16-element) MSE scale alignment in `nemochonk_quant_nvfp4_bf16` over `{0.70, 0.76, 0.82, 0.88, 0.94, 1.00, 1.06, 1.12}` minimizing `∑(w_bf16 - dequant(w_nvfp4))²`.

### Measured A/B: GDP `MXFP8` vs `NVFP4 (MSE)` (GB10, `sm_121`, eager mode, `--moe-top-k auto`, `--kv-cache fp8`, MTP-3)

| Metric | GDP `MXFP8` | GDP `NVFP4 (MSE)` | Delta |
|---|---:|---:|---:|
| Weights VRAM | 53.92 GiB | **53.06 GiB** | **−0.86 GiB** |
| Decode `gdp_proj` (`≤16` rows) | 9.40 ms | **5.41 ms** | **−3.99 ms (−42.4%)** |
| Decode trunk total (`≤16` rows) | 35.58 ms | **31.04 ms** | **−4.54 ms (−12.8%)** |
| Batch `gdp_proj` (`17..64` rows) | 10.00 ms | **6.42 ms** | **−3.58 ms (−35.8%)** |
| Batch trunk total (`17..64` rows) | 54.64 ms | **51.81 ms** | **−2.83 ms (−5.2%)** |
| Prefill `gdp_proj` (`avg=1639`) | 109.68 ms | 111.87 ms | +2.19 ms (+2.0%) |
| `auto-k` trunk mean | 4.66–4.80 | 4.69 | No routing drift |

Other major decode stages (`≤16` rows, `NVFP4 (MSE)`): `moe_mxfp4=7.86ms (25.3%)`, `lm_head=4.11ms (13.2%)`, `moe_shared=4.06ms (13.1%)`, `embed_res=1.99ms (6.4%)`, `moe_latent=1.49ms (4.8%)`, `dense_ffn=1.47ms (4.7%)`, `dsa_proj=1.27ms (4.1%)`, `moe_route=1.27ms (4.1%)`, `gdp_kern=1.05ms (3.4%)`, `moe_combine=0.61ms (2.0%)`, `dsa_attn=0.47ms (1.5%)`, `mtp_call=0.79ms/call`.

In prefill (`avg=1639` rows): `moe_mxfp4=142.86ms (27.4%)`, `gdp_proj=111.87ms (21.5%)`, `gdp_kern=83.14ms (16.0%)`, `moe_shared=45.64ms (8.8%)`, `embed_res=44.55ms (8.5%)`, `dsa_attn=40.32ms (7.7%)`.

## Files changed

- `zig/kernels/cuda/nemochonk_mxfp4_moe.cu` — dynamic top-k + `k_hist` in `nemochonk_route_sigmoid_topk`, `-1` skip in `nemochonk_moe_plan`, `ws[k] == 0.0f` guard + optional REAP accumulation in `nemochonk_moe_combine_norm`.
- `zig/kernels/cuda/nemochonk_wide_res.cu` — optional per-block BF16 MSE scale alignment in `nemochonk_quant_nvfp4_bf16`.
- `zig/src/families/nemochonk/{kernels,state,forward,backend,native,weights}.zig` — runtime `active_top_k`, auto parameters, profiling buffers, periodic `journalctl` logging, JSON export on `deinit()`, `StageTimer` (`TF_NEMOCHONK_STAGE_TIMING=1`), and `TF_NEMOCHONK_GDP_NVFP4=1` with per-tensor `global_scale`.
- `zig/src/core/engine_api.zig`, `zig/src/server/{cli,cli_gpu_flags}.zig`, `zig/src/native/{cuda_options,cuda_refusal}.zig` — `--moe-top-k <N|auto>` and `--moe-profile <PATH>` plumbing and non-NemoChonk refusals.
