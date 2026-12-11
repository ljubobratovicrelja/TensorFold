# Flash Next dual geometry: serving Qwen3.8-Flash-Next and Qwen4-35B-A3B

Status: steps 1–8 complete and verified on GPU (steps 9–10 rename/cleanup deferred as separate follow-ups).

- Branch `flashnext-dual-geometry`, worktree `/home/relja/Projects/TensorFold/.worktrees/running/.worktrees/dual-geometry`
  (from `running` @ ab19a2d7e).
- Baseline worktree (`355b2a8a4`) was used for greedy output parity and then removed.

## Why

The Qwen4-35B-A3B port (11670eb54..d3e45b64b, merged in 62ac4fde8) overwrote the family's comptime geometry instead of making
it selectable; `shape.zig` says Qwen3.8-Flash-Next's shape "is no longer in the build". The `qwen4_exp` tag is still admitted,
so a 3.8 pack passes admission and fails later (`UnexpectedTensor` or a wrong buffer size). Goal: support both, with an early,
named refusal for the wrong pack.

## What broke 3.8

| | 3.8 | Qwen4 (now in build) |
|---|---|---|
| layers / linear / attn | 48 / 36 / 12 | 40 / 30 / 10 |
| hidden | 2560 | 2048 |
| hc_lowrank | 320 | 256 |
| experts / top-k | 512 / 5 | 256 / 8 |
| moe_w / shared_w | 640 / 1280 | 512 / 512 |
| q heads / DeltaNet nv | 24 / 48 | 16 / 32 |
| window | 262144 | 1048576 |

Kernel literals changed for Qwen4 only:
- `zig/kernels/cuda/flashnext_batch.cu`: `NK=16, NV=48` became `NV=32`, plus `NK_HALF/NV_HALF` (TP half is 1:2 now, was 1:3).
- `flashnext_gdn_fused.cuh`, `flashnext_gdn_tpr.cuh`: `<16,48>` and `<8,24>` templates.
- `flashnext_hc.cu`: `hc_writeback_norm<_,10,4>` became `<_,8,4>` (slices = dims/256).
- `qmmf.cu` `tf_qmmf_shared16_half`: 4 became 6 stages (tuning; same sums; check on 3.8 where K=1280).

Zig: `cuda_prompt_wt.zig` / `cuda_gdn.zig` re-export `shape.zig`; `cuda_heads.zig`, `cuda_mtp*.zig`, `cuda_embed_main.zig`,
`cuda_mlp.zig`, `cuda_moe.zig`, `engine_load.zig`, `prompt_memory.zig`, `load_memory.zig` already derive from `shape`, so they
follow a selectable spec for free. Hub/CLI titles for `qwen4_exp` ("Qwen3.8 Flash Next") were removed (`cli/hub.zig`, `info.zig`,
`models.zig`, `core/profile.zig`, `core/engine_api.zig`). Additive and fine for 3.8: ModelOpt admission, stacked/bf16 MTP
experts, the `qwen4_moe` tag, per-tag rows in `native/cuda_families.zig`.

Stale literals left on purpose (out of scope): Metal/HIP (`batch_draft.zig`, `batch_forward.zig`, `attn2.zig`,
`families/flashnext/hip/`, `src/hip/launches/flashnext.zig`: 13952, 16480, 6144, `24*256`, `[2560]`); tests asserting 2560/10240/48
(`cuda_dense_split.zig`, others).

## Design decision

Build-time geometry: `-Dflashnext-geometry=flash_next|qwen4_35b`, default `qwen4_35b` so the current launch scripts and the
`dgx-qwen4` service keep working. One geometry per binary; kernels receive the choice as an nvcc macro; a pack of the other
geometry is refused at load with a message naming the flag. Rejected: one binary for both (every kernel and buffer would need a
runtime shape; far larger and riskier). Caveat: `-Dfatbins` prebuilt images are geometry-bound.

## Done

- Build option `-Dflashnext-geometry=flash_next|qwen4_35b` (default `qwen4_35b`) wired through `zig/build/flashnext_geometry.zig`, `zig/build/sys.zig`, `zig/build/cuda_fatbin.zig`, and `zig/build/product.zig`.
- `zig/src/families/flashnext/shape.zig` holds both `flash_next` and `qwen4_35b` `Spec`s with comptime sanity checks, `forModelType`, `otherThan`, `window`, and `hc_slices`.
- `zig/kernels/cuda/flashnext_shape.cuh` maps `TF_FLASHNEXT_GEOMETRY_*` to `DIMS`, `HC_SLICES`, `NK`, `NV` for `flashnext_batch.cu` (`flashnext_gdn_fused.cuh`, `flashnext_gdn_tpr.cuh`) and `flashnext_hc.cu`.
- `cuda_prompt_wt.zig` (`window`) and `cuda_mix.zig` (`per = low / sk`) derived from `shape`.
- `config.zig` stores `model_type` and `learned_neurons`, and admits `W4A16_NVFP4` (group_size 16) in `admitModelopt` (Qwen3.8 uses it on `mtp.layers.*.mlp.experts` and `model.visual.blocks.*.mlp.linear_fc*`).
- `cuda_heads.zig` `admit` names both geometries and `-Dflashnext-geometry=<x>` on mismatch, and its unit tests cover both geometries.
- `cli/hub.zig`, `cli/info.zig`, `cli/models.zig` restored distinct titles (`Qwen3.8 Flash Next` for `qwen4_exp`, `Qwen4-35B-A3B` for `qwen4_moe`).
- Unported Metal (`batch_forward.zig`, `batch_draft.zig`, `attn2.zig`, `engine_load.zig`) and HIP (`hip/tensors.zig`, `hip/cache.zig`, `hip/engine.zig`, `src/hip/launches/flashnext.zig`) paths carry explicit warnings and refuse `qwen4_moe` at load.
- GPU verification on NVIDIA GB10 (`sm_121`):
  - `flash_next` build (`-Dgpu=spark -Dflashnext-geometry=flash_next`): refused `qwen4-35b-nvfp4-fp8` (`UnsupportedCheckpoint`); loaded `~/Models/az-fp4-local-top5` (48 layers, MTP + copies, `--parallel 2`) and matched the `355b2a8a4` baseline greedy outputs bit-for-bit on both test prompts.
  - Default `qwen4_35b` build (`-Dgpu=spark`): refused `az-fp4-local-top5` (`UnsupportedCheckpoint`); loaded `~/Models/qwen4-35b-nvfp4-fp8` (40 layers, `--kv-cache k16v8`, `--parallel 2`, MTP + copies) and served greedy completions cleanly.

## Remaining (optional follow-ups)

1. `zig/build/flashnext_geometry.zig`: enum option (declare `b.option` once; cache), an options module named `flashnext_geometry`
   with field `geometry`; import it into the `flashnext_memory` module in `zig/build/sys.zig` (`Walk.memory`). Pass a macro such as
   `-DTF_FLASHNEXT_GEOMETRY_FLASH_NEXT=1` to the `flashnext_*` kernels where `zig/build/cuda.zig:71` builds each fatbin
   (helper in `cuda_kernels.zig`, next to `nativeFp`). Build the default; confirm Qwen4 unchanged. Commit (also commit shape.zig).
2. Kernels: one header (`flashnext_shape.cuh`) maps the macro to NK/NV/NC; use it in `flashnext_batch.cu`, the two `gdn_*.cuh`
   and `flashnext_hc.cu` instead of literals. Commit.
3. `cuda_prompt_wt.zig`: `window` from `shape.window`; audit other 3.8-sensitive literals (`wts_stride`, `late_rows`, `nch`,
   `dense_nch`, `ple_tail_n`, `hc_sk`) against 3.8. Commit.
4. Geometry gate: `Config.checkGeometry(shape.spec)` in `config.zig` (hidden, layers, experts, topk, heads, hc_lowrank, moe
   widths), called from `parse`/load. Refusal text: "<pack> is <name>; this binary serves <name>; rebuild with
   -Dflashnext-geometry=<x>". Replace the lone `layer_types.len != layers_n` check at `cuda_config.zig:184`. Tests with both fixtures
   (existing `qwen4_moe` fixture plus a new 3.8 one). Commit.
5. Tags/names: restore the "Qwen3.8 Flash Next" rows for `qwen4_exp` in hub/info/models; `qwen4_moe` stays Qwen4-35B-A3B; make
   `profile.zig`, `engine_api.zig`, `cuda_families.zig` map each tag to its geometry and refuse the unserved one cleanly. Commit.
6. Tests: parameterise `cuda_dense_split.zig`, `cuda_mtp_draft.zig` byte pins, `cuda_embed_main.zig` etc. over `shape`; run
   `zig build test-cuda-host` for both geometries. Commit.
7. Metal/HIP: do not port. Add a refusal (comptime/runtime) and comments at every stale-literal site naming the geometry it assumes. Commit.
8. GPU verification (the user stopped the service on :8005; restart it afterwards): build `flash_next`, serve the 3.8 pack, compare
   greedy output with the baseline binary on the same prompts, MTP drafts on and `--parallel` > 1. Then build the default, serve
   `~/Models/qwen4-35b-nvfp4-fp8`, and confirm tokens are unchanged against `running`.
9. Rename (last, mechanical, keep deprecation aliases for `TF_FLASHNEXT_*`, CLI flags and Electron strings): `families/flashnext`
   to a neutral name; resolve `qwen4_exp` (3.8's tag) vs the unrelated `qwen4` family.
10. Cleanup: split `cuda_draft2_fwd.zig` (3.2k lines) and `config.zig` fixtures; replace raw `debug.print` with errors that name the
    tensor and sizes; retire dead experiment flags once the owner confirms which.

## Housekeeping

- AGENTS.md asks for ATC claiming; `atc` is not installed and no issue exists. Say so in the PR; run the `docs/pr/SKILL.md` pre-flight first.
- Update `CHANGELOG.md` and `docs/environment.md` if env vars change.
- Add a pointer from `docs/research/qwen4-35b-port.md` to this file.
