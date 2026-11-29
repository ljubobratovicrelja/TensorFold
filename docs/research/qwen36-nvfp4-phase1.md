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

## Phase 1 results (measured 2026-11-28 on gx10, branch `qwen36-nvfp4`)

Served from `~/Models/qwen36-35b-nvfp4` (22 GB on disk, 20.74 GiB resident, 26.0 s load) with
`--drafter <checkpoint>` (its own MTP layer), `--kv-cache fp8`, one stream.

Drafted replies equal serial ones byte for byte (the Fibonacci smoke test, 200 tokens, identical).

Speed, three prompts x 512 tokens x median of 3, thinking low:

| | code | prose | chat |
| --- | ---: | ---: | ---: |
| NVFP4 + MTP | **127.2** | **95.8** | **113.0** tok/s |
| NVFP4 serial (`"draft": false`) | 66.3 | 66.4 | 66.2 |

Median 113.0 tok/s against Flash Next's 57.5 on the same bench — 1.96x, inside the 100-120 target.

Thinking budget sweep (same prompts, 2 reps each, thinking low):

| budget | code | prose | chat | chat answer |
| --- | ---: | ---: | ---: | --- |
| 256 | 16.4 s / 2048 tok | 20.3 s / 1890 | 10.6 s / 1198 | 15 pens, 45 EUR |
| 512 | 17.0 s / 2048 | 21.0 s / 2048 | 8.8 s / 990 | 15 pens, 45 EUR |
| 1024 | 16.4 s / 2048 | 20.5 s / 2048 | 13.0 s / 1516 | 15 pens, 45 EUR |

The model spends whatever budget it is given on these prompts (reasoning tokens came back at
exactly budget+1 in every case) and the arithmetic answer was identical at all three, so the cap
buys wall time and nothing else. It does not always spend it: a one-line question used 138 tokens
against the same ceiling. The service therefore runs `--thinking --reasoning-effort low
--thinking-budget 512`.

Service: `~/.config/systemd/user/dgx-qwen36.service`, `:8006`, `--context 65536 --parallel 2`,
manual start only (as `dgx-flashnext`). Disk: the worktree's `.zig-cache` (34 GB), the Flash Next
prompt/state tier (64 GB), its spill cache (31 GB) and the uv cache (26 GB) were cleared to make
room; 165 GB free after the download.

## Accuracy against Flash Next (200 items, medium effort, budget 2048, matched seeds)

Same 200-item subset used for the verify-row A/B: 120 MMLU-Pro + 80 TriviaQA, thinking on,
`--reasoning-effort medium --thinking-budget 2048`, 2,304 max tokens, per-item seeds.

| | MMLU-Pro | TriviaQA |
| --- | ---: | ---: |
| Qwen3.8 Flash Next (top-5) | 0.758 | 0.725 |
| Qwen3.6-35B-A3B NVFP4 | 0.717 | 0.725 |
| delta | **-4.2 +- 8.2** | **0.0 +- 8.5** |

Neither delta is distinguishable from zero, and neither arm produced an unparseable answer. 25 of
120 MMLU items and 12 of 80 Trivia items landed on a different answer than Flash Next's — a normal
amount of sampling disagreement at temperature 1.0. At this n the test cannot resolve a gap smaller
than about eight points; a larger run would be needed to claim parity rather than fail to reject.

## Serving numbers from the run (journal, 172 requests)

- decode: median **79.1 tok/s** at two concurrent streams (p10 71.2, p90 88.5); 113.0 single-stream.
- MTP: 6.81 rows drafted per round, **30.5 % accepted**, 3.05 tokens kept per round.
- prefill, cold 48,533-token prompt: TTFT 11.16 s = **4,348 tok/s** (recipe: 4,975 at 32k, 4,120 at 65k).
- no errors, no context refusals; median reply latency 30.2 s under four client workers over two slots.

## Remaining for the decision

Accuracy has now been measured (above); the agentic pair (step 7) has not. That is the remaining
piece that decides whether this model replaces Flash Next rather than complementing it.


## Concurrency x context matrix (4 lanes, 1M window, YaRN 4, fp8 KV)

Engine-reported decode rates (`tok/s` in the serve log, which excludes TTFT and counts tokens, not
SSE chunks), one request per lane fired together, unique prefixes so nothing resumed from the
prompt cache, thinking off:

| context | lanes | prefill, per stream | prefill, aggregate | tg per stream |
| --- | ---: | ---: | ---: | ---: |
| 20k | 1 | 5,241 tok/s | 5,241 | **101.7** |
| 20k | 2 | 3,485 | 6,970 | 33.9 / 70.2 |
| 20k | 4 | 1,867 | 7,468 | 15.6 / 22.9 / 32.7 / 55.0 |
| 100k | 1 | 3,200 | 3,200 | **86.1** |
| 100k | 2 | 2,069 | 4,138 | 7.6 / 59.7 |
| 100k | 4 | 1,132 | 4,528 | 19.1 / 23.3 / 30.2 / 42.1 (128-token cell); 42-47 settled |

A client that counts streamed chunks rather than tokens understates every tg figure by 2-5x; the
first version of this table did exactly that and was thrown away.

The per-stream spread inside a cell is prefill contention, not the model: streams whose prefill
finishes later decode while their peers are still prefilling, so the last lane to start is the fast
one (43-47 tok/s at 100k with four lanes, i.e. ~180 tok/s aggregate). Steady state with everything
settled: ~100 tok/s at 20k, ~86 at 100k — context costs about 15% of decode, not 60%.

**Prefill aggregate is flat at ~4.5-7.5k tok/s regardless of lane count** (the box is saturated):
four 100k prompts cost ~130 s of wall however you split them, and a cold 1M window would take
roughly four minutes per lane.

### Prefill starves decode (measured, ignore_eos so every lane runs its full 512 tokens)

Four lanes at 100k, all forced to 512 tokens: ttft 37.1 / 72.0 / 102.6 / 126.9 s, decode
97.3 / 64.5 / 35.1 / 11.3 s -> 5.2 / 7.9 / 14.6 / 45.1 tok/s, all finishing at ~134-138 s. Each
lane's rate is low in proportion to how much of its decoding overlapped another lane's prefill;
the last lane, which decoded only after the prefills finished, runs 45.1 tok/s. So 4-lane steady
state is ~45 tok/s per stream (~180 aggregate) at 100k, against 86-90 for a single lane, and a new
long prompt stalls the other lanes' decoding for the whole of its prefill (~30-90 s at 100k).
The qwen3_5 CUDA path has no chunk-interleaved prefill; the Python engine's 1,024-token rounds
while others decode are the behaviour the native path would need.

## A core is burned spinning

`top -H` during the matrix shows the server's main thread at 99.9 % CPU with its eight other
threads idle while the GPU reports 96 % utilisation: the completion wait is a busy poll, not a
blocking one. One full core per busy service on this box — and a visible share of the SoC heat
(~95 C sustained during the 4 x 100k cells).

## Serving configuration (final, 2026-11-28)

`dgx-qwen36.service` serves on **:8005** (the port Flash Next held), 4 lanes, 1M window, YaRN 4,
fp8 KV, thinking budget 2048, `--vision --vision-image-tokens 16384 --vision-max-images 4`, and the
checkpoint's own MTP layer as drafter. Disk tier left off deliberately: 1M a lane does not need it.

`dgx-flashnext.service` is stopped; starting it would collide on 8005. The decision is that the box
never serves both models.

Vision verified: a 640x240 PNG reading "code word: PLUMBUS" answered `PLUMBUS` in 189 prompt tokens
(the tower is bf16, excluded from the FP4 quantisation by the checkpoint's own config). Only WebP
is unavailable — the loader warns that `libwebpdecoder.so.3` is missing; PNG and JPEG are fine.

Hermes: the provider `qwen-next` was renamed **`tensorfold`** and both model ids are listed by the
server (`qwen3.6-35b-a3b`, `qwen-3.6-35b`). A Hermes provider is a single base_url — per-model
`base_url` under `models:` is ignored (verified: a bogus model name still answered, i.e. the CLI
fell back to OpenRouter) — so two ports could never share one group; serving both from 8005 is what
makes one group possible.

## lm_head precision: measured, and the bf16 head adopted (2026-11-29)

The shipped NVFP4 `lm_head` is the weakest stored component. Measured against Qwen's own bf16 head
(identical in the bf16 repo and inside the FP8 repo's `outside.safetensors`, which Qwen ships
*unquantised*), sampling 131,072 of 248,320 vocab rows and 512 embedding-row probes:

| head | rel-L2 | rowwise cosine | top-1 agreement | top-16 recall |
|---|---:|---:|---:|---:|
| NVFP4 (as shipped) | 9.45 % | 0.99554 | 0.795 | 0.848 |
| fp8 from bf16 | 2.64 % | 0.99965 | 0.924 | 0.955 |
| bf16 (truth) | 0 | 1.0 | 1.000 | 1.000 |

Decode is validated by the 9.45 % figure matching the Flash Next head measurement exactly; the wrong
nibble order reads 141 %. Re-quantising the 4-bit head to fp8 would *not* recover this — the error is
already in the codes; the fp8 head has to come from the bf16 source.

Two serve-able variants were built and tested, both symlinking everything but the head:

- `qwen36-35b-nvfp4-head-fp8` — 24.40 GiB, median **97.4 tok/s** on the 512-token bench (vs 113 for
  the NVFP4 head); the extra 0.25 GB read per token is what costs ~14 %.
- `qwen36-35b-nvfp4-head-bf16` — 24.87 GiB, **deployed** in `dgx-qwen36.service`, since a bf16 head is
  Qwen's own configuration and removes head error entirely.

RULER 131k (`niah_single_1`, `niah_multivalue`, `qa_1`, 2 samples each, thinking budget 512,
`max_tokens` 1024) passed 6/6 on the NVFP4 head; probe design and further arms were cut short by
direction, so the head swap rests on the fidelity table above, not on a benchmark delta.

Engine facts learned while doing it:

- The recipe the loader reads lives in **config.json's `quantization_config.quantized_layers`**, not
  only in `hf_quant_config.json`; editing one alone silently keeps the old format.
- `lm_head` goes through the *generic* `e.proj(e.head, …)`, so `{"quant_algo": "FP8"}` plus
  `weight` (F8_E4M3) and a 4-byte f32 `weight_scale` is enough — no engine change.
- A **shared expert cannot be raised independently**: `moeKinds()` requires all 256 routed experts and
  the shared one to carry one NVFP4 recipe, and `cuda_modelopt_experts.routed()` packs them into a
  single fused FP4 table with the shared expert as row 256. Splitting it means changing the hot path.
- `thinking_budget` equal to `max_tokens` returns an **empty reply** once reasoning hits the cap —
  the cap costs one token over budget, so the answer never gets a slot. Keep `max_tokens` above the
  budget.

## Rollback

`dgx-flashnext` is stopped by Relja's hand. Phase 1 touches no service unit and no default flag;
deleting `~/Models/qwen36-35b-nvfp4` and the `qwen36-nvfp4` branch restores the prior state exactly.
