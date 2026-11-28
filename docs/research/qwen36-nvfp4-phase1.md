# Qwen3.6-35B-A3B NVFP4 on the Spark — Phase 1 plan

Status: plan, agreed with Relja 2026-11-28. Branch `qwen36-nvfp4`, cut from `running`.
Phase 1 is a measurement, not an engine change: pull NVIDIA's NVFP4 export, serve it on
`:8006`, and answer one question with numbers — does a 35B total / 3B active hybrid-attention
model at ~20 GiB do the work the 100B-class Flash Next does at 77.5 GiB and 45-60 tok/s?

## Why this checkpoint and not the FP8 one

`Qwen/Qwen3.6-35B-A3B-FP8` (official, block-wise e4m3, 128x128 scales, 36 GB) is the higher-quality
artifact, but it is also roughly twice the bytes read per decoded token and would land near 70-80
tok/s with MTP — below the 100-120 tok/s single-lane target that motivated this. It is also a
format the `qwen3_5_moe` family does not admit (it reads MLX affine-4, EXL3 and ModelOpt NVFP4).
Adding block-wise FP8 is Phase 2 and is a quality play, not a speed one.

`nvidia/Qwen3.6-35B-A3B-NVFP4`, pinned to revision `1355db6a052410cfd62085d94b58866fd0f2c3c5`,
is a format the family already serves as downloaded, MTP layer included.

## Architecture, for the record

40 layers = 10 x (3 Gated DeltaNet + 1 gated attention); hidden 2048; 256 experts, 8 routed + 1
shared, expert width 512; attention 16 Q / 2 KV heads at head_dim 256; partial rotary 0.25;
`linear_num_key_heads` 16 / `linear_num_value_heads` 32 at 128; MTP 1 layer; 262,144 trained
positions, YaRN-extensible to 1,010,000.

Per-stream KV at bf16 is 20 KB/token (10 full-attention layers x 2 heads x 256 x 2 x 2 B), so
262,144 tokens is 5.2 GiB a stream; fp8 KV halves it to 10 KB/token.

## Expected numbers (from docs/recipes/qwen3.6-moe.md, DGX Spark GB10, sm_121)

| | code | chat |
| --- | ---: | ---: |
| serial (`--no-drafts`) | 66.6 | 66.2 |
| MTP, one stream | 124.7 | 111.8 |
| MTP, four streams aggregate | 240.3 | 236.2 |

Resident 20.3 GiB (20.9 with drafter), ~30 s load, cold prefill 5.4k tok/s at 2k and 4.1k at 65k.
These are the prior's numbers; Phase 1 replaces them with our own on this box.

## Steps

1. Disk: clear the worktree's `.zig-cache` (34 GB of today's builds; the binary in `zig-out` is
   untouched). 65 GB free before the download, ~44 GB after.
2. Pull the checkpoint at the pinned revision into `~/Models/qwen36-35b-nvfp4`.
3. Build the branch binary and serve `:8006` with MTP from the checkpoint's own layer:
   `--drafter <checkpoint>` (a directory whose config has no `dflash_config` drafts with its MTP
   layer), `--parallel 1` first, `--context 32768`, `--kv-cache fp8`.
4. Verify: `/health` 200, `/v1/models` names the model, one chat reply matches a `"draft": false`
   reply byte for byte (drafted replies must equal serial ones).
5. Speed: the three-prompt bench (code / prose / chat), 512 tokens, thinking low + budget 1024,
   median of 3, with MTP and with `--no-drafts` for the serial reference.
6. Accuracy: the 200-item MMLU-Pro / TriviaQA subset used for today's top-k work, matched seeds,
   so the result is directly comparable to Flash Next's 0.758 / 0.725 with reasoning on.
7. Agentic: the two historical bug-fix fixtures, thinking off, same harness as the PLE A/B.

## Decision criteria

- **Speed**: single-stream MTP must clear ~100 tok/s; below that the model has no case on this box.
- **Accuracy**: within a few points of Flash Next on the 200-item set, or the SWE-style fixtures
  pass at the same rate, for the trade to be worth a second service.
- **Memory**: it must leave enough RAM that a 4-stream, 262k configuration is admitted; at 20.3 GiB
  plus 5.2 GiB a stream, four streams is ~41 GiB and fine.

## Risks

- Resident memory on a 128 GB unified box: the model plus four 262k streams is comfortable, but
  1M streams at 22.2 GiB each are not — the long-context envelope stays a per-stream cost.
- The recipe's numbers were measured on this tree but not by this session; they are a prior, not a
  result. Step 4-6 replaces them.
- Serving both models at once (77.5 + 20.3 GiB plus caches) is tight; the two services are not
  meant to run together in Phase 1.

## Rollback

`dgx-flashnext` is stopped by Relja's hand. Phase 1 touches no service unit and no default flag;
deleting `~/Models/qwen36-35b-nvfp4` and the `qwen36-nvfp4` branch restores the prior state exactly.
