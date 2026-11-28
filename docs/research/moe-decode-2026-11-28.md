# MoE decode: the expert stage costs bytes, not kernel shape

Measured 2026-11-28 on `running` (GB10, 48 SMs, `az-fp4-local-top5`, NVFP4 `nvfp4_experts.cu`,
top-5 of 512 experts, dims 2560, width 640). Instrument: `zig/tests/cuda/nvfp4_experts_bench.zig`,
run as `tf-cuda-test nvfp4-experts-bench` (synthetic zero weights at the served layout, so only the
read pattern and the plan shape are timed; gate-up and down timed separately, 20 reps, best of three
shipped entries: classic, waves, half).

## Why this exists

Per-pass profiling (`--profile-log`) showed the routed-expert stage at 29–44 % of decode and
**linear in the pass's row count** — 0.176 ms/layer at 1 row up to 0.62 at 16. That looked like tile
padding, and a weight-major persistent megakernel was the proposed fix. The bench was built to size
that fix before writing it. It refuted the premise.

## Measurement

Cost per plan item, gate-up + down, at 7 rows unless noted:

| items | ms | up GB/s | down GB/s |
|---:|---:|---:|---:|
| 5 | 0.098 | 128 | 173 |
| 10 | 0.144 | 183 | 210 |
| 15 | 0.196 | 215 | 205 |
| 20 | 0.250 | 223 | 219 |
| 25 | 0.308 | 228 | 218 |
| 35 | 0.425 | 224 | 233 |
| 50 | 0.611 | 230 | 222 |

Row invariance: 5 items takes **0.098 / 0.099 / 0.101 ms at 1 / 7 / 16 rows**. The 16-row window an
item amortises costs nothing extra; the kernel is not padding-bound.

## Findings

1. **The kernel is already at the box's ceiling for any pass wider than ~20 items.** From 20 items up
   it sustains 225–230 GB/s against a measured GB10 ceiling of ~236 GB/s. A weight-major persistent
   kernel has ≤3 % to win there, so it was dropped for the served (MTP) path.
2. **The engine's growth with rows is bytes.** Each item reads one full expert matrix
   (2 × 640 × 2560 gate-up + 2560 × 640 down ≈ 2.77 MB); the number of items grows with the number of
   *distinct* experts a wider pass touches. Matching the two ends: a 1-row pass (5 items → 0.098 ms
   predicted) measures 0.176 ms for the whole mlp stage (the remainder is router + shared expert);
   a 7-row pass measures 0.382 ms, which is ~25–30 items — i.e. 5 picks per row landing almost
   disjointly across 512 experts.
3. **Only the narrow case has headroom.** At 5–15 items the grid is 100–300 warps on 48 SMs and
   bandwidth halves (128 GB/s). Recovering it is worth ~0.045 ms/layer ≈ 2.2 ms per 1-row pass (+6 %)
   and nothing at 7 rows.
4. **Deeper drafts cost linearly.** 16 rows = 0.61 ms/layer vs 0.38 at 7: expert traffic ≈ 3.3 GB per
   7-row MTP pass, ≈ 5.5 GB at 16 rows.

## Consequence for the roadmap

The MoE lever is **bytes, not kernel shape**: fewer distinct experts per pass (top-k, verify-row
selection), not a differently-shaped GEMM. A split-K / more-warps variant is only justifiable for
items ≤ 15, where acceptance is low and the stage is 6–8 % of the pass.

## Rerun

```
zig build compile-cuda-tests -Dnvcc=/usr/local/cuda/bin/nvcc
$(ls -t .zig-cache/o/*/tf-cuda-test | head -1) nvfp4-experts-bench
```
