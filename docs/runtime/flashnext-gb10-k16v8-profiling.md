# FlashNext on GB10 (DGX Spark): `k16v8` Investigation & Performance Profile

This document records the live profiling, kernel analysis, reference engine comparison, and prioritized optimization plan for serving `qwen4-35b-nvfp4` (`Qwen4MoeForConditionalGeneration`, 40 layers: 30 GDN + 10 QSA full attention, 256 experts / 8 active, `head_dim=256`, MTP=1) on NVIDIA GB10 (`sm_121`, 128 GB unified LPDDR5X, ~273 GB/s).

---

## 1. Live Benchmark Results (`--kv-cache k16v8 --indexer-top-k 8192 --parallel 4`)

Measured against `tensorfold-native` on port `8005` with prompt cache bypassed (unique random prefixes) and `reasoning_effort=none`:

| Workload | Prompt Tokens | Completion | TTFT (Prefill) | Decode |
|---|---:|---:|---:|---:|
| 1-lane short | 99 | 128 | 0.122 s (810 tok/s) | **52.8 tok/s** |
| 2-lane concurrent | 99 / 100 | 128 × 2 | 0.101 s / 0.222 s | **44.8 + 42.5 tok/s (~85.7 tok/s agg)** |
| 1-lane ~3K prefill | 3,049 | 64 | 0.776 s (**3,929 tok/s**) | **48.2 tok/s** |
| 1-lane ~12K prefill | 12,049 | 64 | 3.585 s (**3,361 tok/s**) | **50.4 tok/s** |
| 1-lane ~24K prefill | 24,049 | 64 | 7.661 s (**3,139 tok/s**) | **43.5 tok/s** |

Two signals stand out immediately:
1. **Prefill slows from 3,929 → 3,139 tok/s** and **decode slows from 52.8 → 43.5 tok/s** once context crosses into the 8,192-key QSA selection window (`--indexer-top-k 8192`, 4× the model's native `indexer_budget=2048`).
2. **2-lane decode scales 1.62×** over 1-lane (52.8 → 85.7 tok/s) at 100 tokens, showing that 1-lane decode is not yet saturating GB10's 273 GB/s memory bus.

---

## 2. Per-Stage `--profile-log` Breakdown

Captured with `--profile-log` (and `TF_FLASHNEXT_WINDOW_GRAPH=0` for decode so per-layer CUDA events can be recorded outside graph capture):

### 1-Lane Decode (`rows=2` MTP verify, ~31.5 ms/step)

| Stage | 100-tok ctx | 16K-tok ctx | Share (16K) |
|---|---:|---:|---:|
| `qkv` (40 layers) | 8.83 ms | 8.57 ms | **27.2%** |
| `mlp` (40 layers MoE + shared) | 7.02 ms | 6.61 ms | **21.0%** |
| `conv_attn_in` + `conv_mlp_in` (40 layers HC) | 6.60 ms | 5.99 ms | **19.1%** |
| `head` (LM head + MTP) | 4.33 ms | 4.23 ms | **13.5%** |
| `attn_proj` (40 layers) | 3.77 ms | 3.76 ms | **11.9%** |
| `full_attn` (10 QSA layers, `k16v8`) | **0.34 ms** | **1.47 ms** | **4.7%** |
| `gdn_attn` (30 GDN layers) | 0.73 ms | 0.70 ms | **2.2%** |
| **Total** | **31.77 ms** | **31.47 ms** | **100%** |

### 16K Prefill Chunk (`rows=1536`, `pos=10767`, ~492 ms/chunk)

| Stage | Time | Share |
|---|---:|---:|
| `full_attn` (10 QSA layers, `k16v8`, top-k 8192) | **182.70 ms** | **37.1%** |
| `conv_attn_in` + `conv_mlp_in` (40 layers HC) | **114.03 ms** | **23.2%** |
| `mlp` (40 layers MoE + shared) | 98.51 ms | 20.0% |
| `gdn_attn` (30 GDN layers) | 39.48 ms | 8.0% |
| `qkv` (40 layers) | 38.98 ms | 7.9% |
| `attn_proj` (40 layers) | 17.34 ms | 3.5% |

---

## 3. `k16v8` Kernel Analysis & First Fix

In `zig/kernels/cuda/flashnext_attn.cu`, `k16v8` was originally routed through the `KV8` register-staging path (`raw_k[4]` + `raw_k2[4]`), causing every `bf16` key to round-trip through 32 registers per thread (`LDG.E.128` → registers → `STS.128` to shared memory) instead of using `cp.async`.

`nvcc --ptxas-options=-v -arch=sm_120a` resource usage:

| Kernel | Registers / thread | Max blocks / SM (128 thr) | Notes |
|---|---:|---:|---|
| `fn_attn_chunks_ahead` (`bf16` decode) | 73 | 6 (smem-limited) | Double-buffered `cp.async` (`NB=2`) |
| `fn_attn_chunks_kv8` / `k8v4` | 128 | 4 | Single-buffer (`ONE=true`) |
| `fn_attn_chunks_k16v8` (before) | **167** | **3** | 32 extra regs for `raw_k` + `raw_k2` |
| `fn_attn_chunks_k16v8` (**after**) | **128** | **4** | `bf16` keys staged directly via `cp.async` |
| `fn_attn_fused` (`bf16` prefill) | 121 | 4 | `cp.async` directly to smem |
| `fn_attn_fused_k16v8` (before) | **167** | **3** | `oo[8][4]` + `raw_v[4]` keeps regs > 128 |
| `fn_attn_fused_k16v8` (**after**) | **128** | **4** | `load_widen_v_k16` removes `raw_v[4]` live range (0 spills) |

### Implemented Fixes
1. **`flashnext_attn.cu` (decode & prefill `k16v8`):**
   - Replaced `raw_k[4]` + `raw_k2[4]` register staging for `K16` with `load_k16` using `qmm_frag::cp16z` directly into `tiles_kv` (`fn_attn_chunks_k16v8`: **167 → 128 regs**, 4 blocks/SM).
   - Added `load_widen_v_k16` for `FUSE && K16` so `raw_v[4]`/`raw_sv[4]` are not held live across `oo[8][4]` (`fn_attn_fused_k16v8`: **167 → 128 regs**, 0 spills, 4 blocks/SM).
2. **`cuda_batch_hc.zig` (HC decode fusion):**
   - Lowered `hc.fuses()` threshold from `n >= 64` to `n >= 1`, fusing `hcWriteback` + `hcNormalize` during decode (saving 80 kernel launches and 80 `s.h` global memory round-trips per step).
3. **`qmmf.zig` (HC prefill `prompt_k32` tile):**
   - Added `(w.n == 8192 and w.k == 256)` to `promptEligible()` so Qwen4-35B's 80 HC `up` projections use the 128×128 `prompt_k32` kernel on `sm_121` instead of falling back to 64×64.

### Post-Optimization Live Benchmark (`:8005`, `--kv-cache k16v8 --indexer-top-k 8192 --parallel 4`)

| Workload | Before | After | Delta |
|---|---:|---:|---:|
| 1-lane short (~100–112 tok) | 52.8 tok/s (TTFT 0.122 s) | **59.7 tok/s** (TTFT 0.103 s) | **+13.1% decode** |
| 2-lane concurrent | 44.8 + 42.5 tok/s (~85.7 agg) | **45.0 + 46.2 tok/s (~86.5 agg)** | +0.9% agg |
| ~4K prefill (3,957 tok) | 3,929 tok/s (48.2 dec) | **4,068 tok/s** (**49.4 dec**) | +3.5% prefill / +2.5% dec |
| Long context decode (19K / 39K tok) | 50.4 (12K) / 43.5 (24K) tok/s | **52.6 (19K) / 48.8 (39K) tok/s** | **+12.2% at long ctx** |

### Remaining `k16v8` Structural Bottlenecks
1. **Misaligned `KC` stride (`KS16 = 528` bytes) + `KC` read during V pass:** `528 = 4 × 128 + 16` is not 128-byte aligned, so odd slots straddle 5 cache lines instead of 4. Worse, `ev` (the V scale) lives at `KC + 516`, so `pass == 1` (V load) pulls an extra 128-byte cache line from `KC` just for 4 bytes of V scale.
2. **Single-buffered decode (`ONE=true`):** `g.kv8` forces `k16v8` onto single-buffer staging instead of double-buffered `cp.async` (`NB=2`).
3. **`fn_attn_fused_k16v8` register pressure (167 regs):** In prefill (`FUSE=true`), holding `oo[8][4]` (32 regs) + `raw_v[4]` (16 regs) + `raw_sv[4]` (4 regs) caps SM occupancy at 3 blocks/SM.

---

## 4. Reference Engine Comparison on GB10 (DGX Spark)

Matching hardware (NVIDIA GB10 / `sm_121`, 128 GB unified memory, ~273 GB/s) and model class (Qwen3.6 / Qwen4 35B-A3B NVFP4):

| Engine / Config (GB10, NVFP4) | 1-Lane Decode | Multi-Lane Aggregate | Notes |
|---|---:|---:|---|
| **vLLM** (NVFP4 + MTP=1, FlashInfer/CUTLASS `sm_121`) | ~48–53 tok/s | ~140+ tok/s (4 lanes) | Uses native `sm_121` FlashInfer `b12x` / CuTe-DSL MoE & dense FP4 kernels |
| **SGLang** (NVFP4 + DFlash2 / MTP) | ~49–62 tok/s (general), ~100–130 tok/s (math/code with high draft acceptance) | Scales with RadixAttention | High single-stream peaks depend heavily on DFlash2 acceptance on structured math/code |
| **TensorFold** (current, `k16v8`, MTP=1) | **52.8 tok/s** | **85.7 tok/s** (2 lanes) | Competitive with stock vLLM 1-lane, but ~60% of step time is spent in non-MoE dense/HC/head kernels |

### Key Conclusion from Reference Comparison
- **Without DFlash2 (MTP=1):** TensorFold (**59.7 tok/s** 1-lane, **134.0 tok/s** 4-lane) is faster than vLLM (48.1 tok/s) and within ~2 tok/s of SGLang (61.9 tok/s) on this exact `RadixArk/Qwen4-35B-A3B-NVFP4` checkpoint.
- **With DFlash2 (`qwen4-35b-dflash2`, `block_size=8`):** Side-by-side testing against `lmsysorg/sglang:qwen4` on this exact GB10 uncovered two bugs in TensorFold's DFlash2 path:
  1. `cuda_drafter2.zig` `measure()` timed a 2048-token cold re-fuse (`195.74 ms`) instead of steady-state incremental decode (`16.59 ms`), causing the depth planner to clip drafts (`68.4 → 80.3 tok/s` Math).
  2. `cuda_tap_ring.zig` defaulted to `TapSource.mean4` instead of `TapSource.readout` (`s.mixed`, matching SGLang's `attn_boundary.prepare` at `l + 1`), costing ~25% acceptance length.
  - After fixing both (plus CUDA-graphing `draft2` in `cuda_draft2_fwd.zig`), TensorFold matches or beats SGLang's acceptance length on every prompt (**115.8 tok/s** Math-think vs. SGLang **121.9 tok/s**; **100.3 tok/s** Math no-think vs. **110.5 tok/s**; **71.0 tok/s** Code vs. **83.1 tok/s**; **45.2 tok/s** Prose vs. **50.4 tok/s**), with per-round latency within ~3–5 ms (`51.4 ms` vs. `46.3–49.0 ms`).

---

## 5. Prioritized Next Steps

1. **Audit `qkv` + `attn_proj` dense projections (12.3 ms / 39.1% of decode):**
   - Inspect which GEMV/GEMM kernel and weight precision `qkv` and `attn_proj` dispatch for `rows=2` (and `rows=4..8` multi-lane) on `sm_121`.
   - At ~273 GB/s, 40 layers of `qkv` + `attn_proj` should be a fraction of 12.3 ms if weights are NVFP4/FP8 and the kernel saturates memory bandwidth at low batch (`rows=1..4`).
2. **Optimize Hyper-Connections `conv_attn_in` / `conv_mlp_in` (6.0 ms / 19.1% of decode; 114 ms / 23.2% of 16K prefill):**
   - Profile `flashnext_hc` kernels. Spending 114 ms/chunk in prefill (more than the entire MoE `mlp` at 98.5 ms) and 6 ms/step in decode indicates either excess memory traffic (unfused residual stream reads/writes) or low-occupancy launches across 40 layers.
3. **Optimize `head` (4.2 ms / 13.5% of decode):**
   - Check LM head + MTP head weight format and split-K GEMV occupancy on `sm_121` for `rows=2`.
4. **Optimize `k16v8` prefill (`full_attn`: 182.7 ms / 37.1% of 16K prefill):**
   - Move `k16v8`'s 4-byte V scale (`ev`) out of `KC` (into a compact per-position scale buffer or packed with `VC`) so `KC` is cleanly 512-byte (4 cache-line) aligned and V loads never touch `KC`.
   - Reduce `fn_attn_fused_k16v8` below 128 registers (e.g., stage V via `cp.async` or widen in-place without holding `raw_v[4]` live across `oo[8][4]`) to restore 4 blocks/SM occupancy during prefill.
   - Note operational lever: `--indexer-top-k 8192` quadruples QSA attention work over the model's native `indexer_budget=2048`; tuning this directly scales `full_attn` prefill cost.
