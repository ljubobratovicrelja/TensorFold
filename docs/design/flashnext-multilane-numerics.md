# Cross-lane numerics: what a lane width changes and what it does not

Status: LIVE — protocol plus the first measurement (two arms, four boots, 2026-11-22).

Batching a round changes the arithmetic: a quantized matmul over `S * block` packed rows is not the
same computation as one over `block`. ML4 showed this concretely in the head — at `S = 1` the rank
compares FP8 values that were rounded on the device, at `S > 1` it compares values rounded in
host code, and those disagree at the last bit. So the question this document answers is not "is the
batched path equal to the serial path at a fixed lane count" (it is, on the contract fixture, over
200 rounds at S = 1, 2 and 4) but "is a stream produced at one lane width the same stream the same
prompt would produce at another". Every losslessness claim in the tree so far is inside one lane
width. This is the first measurement across widths.

## Protocol

The comparison is one prompt, one seed, one sampling setting, one cached prompt state, at width 1
and width 2. Warm or cold is fixed: a warm-up request per prompt puts the prompt in the cache, that
request is excluded from every table, and all compared streams ran warm inside the same boot.

- Harness: `tools/dflash2/harness/lane_divergence.py` — an HTTP client, not `bench_concurrent.py`,
  which takes `min(levels, item count)` prompts from a `--prompts` file and therefore cannot run a
  16-item gate at level 2. Width 1 is one request alone; width 2 is a wave of identical requests
  fired together through a barrier, so both lanes are genuinely occupied and the round really is
  shared. Each stream's raw SSE chunks are saved, so the token stream is decoded from the run's own
  output, not from a recomputation, and the `done` line is matched by reply id.
- Requests: 8 prompts × (1 alone + 2 in a wave) × 3 reps = 48 streams per arm. Greedy
  (`temperature: 0`), `seed 1234`, `ignore_eos`, `max_tokens 64`, streaming with usage. Every stream
  ended `finish=length`, so the comparison covers the first 64 tokens of each stream and nothing
  beyond it.
- Shape: `--parallel 2 --context 32768 --kv-cache bf16` on my own server at :8099, drafter
  `dflash2-affine4`, head `head-fp8-rtn`, `TF_FLASHNEXT_ATTN_LANES=1`. bf16 caches because the
  shared round's lanes stage bf16 rows and `--kv-cache fp8` refuses every multi-lane round
  (`FlashNextKv8LanesUnsupported`, `cuda_glue.zig:341`/`:369`).
- Arms: the batched arm (`TF_FLASHNEXT_DRAFT_BATCH=1`, window rows default) and the control arm
  (`TF_FLASHNEXT_WINDOW_ROWS=1`, `TF_FLASHNEXT_DRAFT_BATCH=0` — one pass a lane). Each arm is one
  boot of the same pinned binary: `2fa0817a9b8cd1f51598cea5caf1edf7bd357bab12edabc2b03daeb6ded681b1`,
  a copy of the `ml-batch` build at `28be77a83`, unchanged across all four boots.
- Quiescence: `/v1/load` read `running: 0, waiting: 0` before the first request of each boot, with no
  foreign peers, and the boot log was kept so the round column could be read afterwards.

Width 4 is not measured. Two is the smallest width at which a shared round exists, and it is the
width at which the two arms can be told apart.

## Which arm actually ran

A null in the engine alone is a wiring alarm, so the arms were checked before the null was read.
From the timed boots (`TF_TAP_TIME=1 TF_DRAFT2_TIME=1 TF_FLASHNEXT_HOLD_COSTS=1`):

- Batched arm: 473 `draft2 batch: 2 blocks` lines in serving, and 516 rounds logged `held 2`. None of
  those rounds print a `verify window:` line, and all 1053 window lines belong to the 1053 `held 1`
  rounds — the window line is printed only inside the `n == 1 or cap <= 1` branch
  (`cuda_lanes_verify.zig:68`), so the held-2 rounds went through the shared pass. No `1 blocks` line
  appears: at width 1 the drafter falls through to the serial path, so width 1 in the batched arm *is*
  the serial path.
- Control arm: one `verify window:` line per lane — 2087 lines, exactly `1055 + 2 × 516`. Its ten
  `draft2 batch` lines are all from ML5's cost sweep (five at count 2, five at count 4), none from
  serving. The control arm really ran one pass a lane.
- Verify medians under the timing env (sync on, so these are not comparable to the record's round
  figures): `held 1` 41.3 ms against 41.4 ms; `held 2` 52.6 ms against 100.4 ms. The arms separate by
  verify time, which is what ML3 said they must.

## Measured divergence

Rep 1, stream 0 (the lone request) against rep 1, stream 1 (the first stream of the wave). Per
prompt, 64 tokens compared per stream. `accept` is the `done` line's `accepted/drafted` and the round
count; `tokens per round` is `accepted/rounds`.

| prompt | first diverging token | first diverging piece | accept w1 (per round) | accept w2 (per round) | delta |
|---|---|---|---|---|---|
| bash-line-count | none | 2 | 27/59 (0.75) | 36/157 (1.33) | +9 |
| filler-20k | none | 2 | 33/40 (1.10) | 44/116 (2.32) | +11 |
| fishing-village | none | 3 | 31/49 (0.97) | 39/157 (1.62) | +8 |
| heist-story | none | 3 | 22/78 (0.54) | 28/217 (0.80) | +6 |
| linear-equation | none | 2 | 30/65 (0.91) | 45/113 (2.50) | +15 |
| multiply-17-23 | none | 2 | 32/44 (1.03) | 47/104 (2.94) | +15 |
| sql-left-join | none | 2 | 31/47 (0.97) | 43/126 (2.15) | +12 |
| sum-1-250 | none | 2 | 35/49 (1.25) | 50/84 (3.85) | +15 |

The same table came out of the control arm, row for row, and the paired delta was +11.417
(sd 3.213, CI95 [10.498, 12.335], n = 48; t-interval, mean ± t·stdev/√n) in the batched arm against
+11.375 (sd 3.276, [10.438, 12.312]) in the control arm. Summaries for each arm: token streams equal across widths 48/48, `token_sha256` equal 48/48,
response text equal 48/48, and within a width 8/8 across reps — so the client itself is
reproducible and a divergence here is not measurement noise.

At the same lane count, batched against control (different boots, so this is a cross-arm check and a
cross-session comparison, not a paired pair): 8/8 streams identical and 8/8 segmentations identical.
One row differs across boots — `linear-equation` in the timed control run reads `29/64` at 34 rounds
instead of `30/65` at 33. That is the known shape: the stream reproduces, the counters do not, and a
single-bit disagreement shows up as a counter, not as a changed token.

## What can be claimed

- **Within one lane width**: per-stream identity holds. Same prompt, same seed, same greedy setting,
  same cached state, three reps, and the streams are bit-identical in both arms (8/8 within width 1,
  8/8 within the wave). The acceptance counters also reproduce per prompt across reps within a boot.
- **Across widths**: the token stream matched on all 48 comparisons in both arms. That is a measured
  null on this sample — 8 prompts, 64 tokens per stream, greedy — and not a property of the engine.
  The gate for a width change is the S = 1 identity plus a serial arm at the same S, and the live
  version of the second half is the cross-arm check above. Neither covers a longer generation or a
  wider ladder.
- **Piece boundaries are width-dependent, in both arms.** The first piece differs at piece 2 or 3 for
  every prompt. Pieces are per-round deliveries, and the accepted run per round differs between
  widths, so the same content arrives segmented differently. This is not a numerics result — it shows
  up in the control arm, where the arithmetic does not change.
- **Acceptance moved, and not because of batching.** +6 to +15 accepted tokens per stream, the same
  per-prompt set in both arms. The cause is the depth rule at two lanes: the planner prices a batched
  frame as one round, so a round at width 2 buys a deeper depth and accepts ~2.3 tokens instead of
  ~1.1. An untouched arm showing the identical movement is the attribution: batch-width numerics
  contributed nothing measurable here. The depth table itself is taken from the batched arm at the
  lane count in both arms, so both arms pay the same planner effect.

## What must be re-measured rather than assumed after batching

- **Acceptance rates are not comparable across lane widths**, and quoting one lane's acceptance as the
  arm's acceptance is wrong: the planner's table changes with lane count, and the change is bigger
  than any numerics effect measured here. Quote the width (`accepted/drafted at N lanes`) with the
  number.
- **Delivery granularity is not comparable across widths** either: piece boundaries move with the
  round's accepted length. A gate that compares piece-by-piece will report divergence at width 2 even
  when the engine is exactly right; compare token ids, not pieces, and say which one is being compared.
- **The 4-lane rung is unmeasured**, and the same question at width 4 could answer differently: a
  three-lane disagreement in the head top-k is already known from the contract fixture (the vendor's
  S = 3 case), so a wider ladder is where a numerics divergence is most likely to first appear.
- **The counters are not boot-reproducible**, so any acceptance claim needs a same-session paired
  run, not two boots compared against each other. The streams were identical across boots here, but
  that is a property of the greedy path on these prompts, not a general one.
- **Identity says nothing about cost.** These runs measure equality of output, not the round's shape;
  the cost side of the same arms is in the ML5 capture, and the two must be read together — an arm can
  be bit-identical and still be slower.

## Runs

`~/runs/dflash2/2026-11-22-ml6-cross-lane-numerics/` — `cmd.txt`, `notes.md`, `prompts.json`,
`run.sh`, `build.sha256`, `tree_binary_check.txt`, `cross_arm_width2.json`, and per arm
(`armA_batched`, `armB_control`, `armA_timed`, `armB_timed`) `gate.txt`, `shape.txt`, `boot.log`,
`quiescence_before.json`, `rows.jsonl`, `table.json`, `raw/` with the raw SSE chunks per stream.
