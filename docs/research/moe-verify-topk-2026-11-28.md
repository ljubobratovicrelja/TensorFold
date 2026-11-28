# Where the MTP pass's expert traffic goes: routing measured per row

Measured 2026-11-28 on `running` (GB10, `az-fp4-local-top5`, NVFP4 experts, top-5 of 512,
`--parallel 1`, MTP on). Instrument: `TF_FLASHNEXT_MOE_LOG=1` (cuda_moe_native.zig), which
copies each dispatch's picks back and prints `rows pairs slots picks d3 d4 d5 i3 i4 i5`;
up to 4,285 dispatches over two prompts, aggregated by pass width. Statistics only — the flag
syncs, so it is off by default and never used in service.

## The count

| rows | dispatches | distinct experts (5) | (4) | (3) | items | expert bytes/layer |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 157 | 4.97 | 3.98 | 2.99 | 4.97 | 13.8 MB |
| 2 | 720 | 9.59 | 7.63 | 5.76 | 9.59 | 26.6 MB |
| 3 | 432 | 12.82 | 10.33 | 7.72 | 12.82 | 35.5 MB |
| 4 | 288 | 16.40 | 13.50 | 10.16 | 16.40 | 45.4 MB |
| 5 | 432 | 19.99 | 16.31 | 12.43 | 19.99 | 55.4 MB |
| 7 | 576 | 23.79 | 19.08 | 15.07 | 23.79 | 65.9 MB |
| 8 | 96 | 18.43 | 15.02 | 11.11 | 18.43 | 51.0 MB |

Equation of the fit: `items ≈ 4.6 · rows + 0.4`. Every verify row brings **4.6 experts no earlier row
touched**, i.e. the five picks of a row are essentially disjoint from the rest of the pass. That is the
whole explanation of the linear-in-rows cost in the profile: bytes, one 2.77 MB expert matrix per item,
with no overlap to amortise. Items equal distinct experts here (no expert takes more than 16 pairs).

## What a narrower verify row would save

Row 0 keeps top-5 (it commits the emitted token); only rows 1..n-1 narrow. Weights are renormalised by
the router over the retained picks, so the gate still sums to one.

| policy | expert bytes | expert stage | a 7-row pass |
|---|---:|---:|---:|
| top-4 on verify rows | −13.6 % | −13.6 % | 23.8 → 20.6 items, ~0.38 → ~0.34 ms/layer |
| top-3 on verify rows | −27.4 % | −27.4 % | 23.8 → 17.3 items, ~0.38 → ~0.29 ms/layer |

At the pass level the expert stage is 25–37 % of decode, so the end-to-end ceiling is **≈4 % for top-4
and ≈5–8 % for top-3** — before any acceptance cost.

## Why this is an experiment, not a win

Verification compares the drafter's candidate against the target's distribution at that position. A
narrower expert set changes that distribution, so acceptance is being measured against a model the
checkpoint never produces. Row 0 is untouched, so a per-token check of emitted text cannot see the
difference; the effect has to be measured as (a) tokens accepted per pass and (b) the identity of the
accepted tokens against the top-5 path on a fixed corpus.

Implementation: `TF_FLASHNEXT_MOE_VERIFY_TOPK=3|4` (0 or unset = off) cuts the router's top-k for rows
1..n-1 inside `tf_route_topk`, the dropped ranks pointing at the skip id so no expert is read. With the
flag off the kernel's arguments and arithmetic are unchanged.

## Measured: the speed is real, the accuracy is not free

Profiler, one prompt, 128 tokens, gate-up + down per layer (`--profile-log`):

| rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mlp off (ms) | 0.176 | 0.204 | 0.222 | 0.252 | 0.272 | 0.316 | 0.360 | 0.357 |
| mlp top-3 (ms) | 0.175 | 0.187 | 0.196 | 0.219 | 0.240 | 0.254 | 0.284 | 0.285 |
| delta | −0.6 % | −8 % | −12 % | −13 % | −12 % | −20 % | −21 % | −20 % |

Whole pass 57.4 → 51.7 ms; mlp 0.524 → 0.407 ms/layer. Decode passes for 128 tokens: 186 (off) vs 187
(top-3) — **acceptance unchanged**.

Accuracy: 196 MMLU-Pro + 148 TriviaQA, two seeds, per-item seeds matched across arms, T=1.0/top_p .95/
top_k 20, thinking off, 32 tokens, `--parallel 1`.

| seed | set | top-5 | top-4 | top-3 |
|---|---|---:|---:|---:|
| 0 | MMLU-Pro | 0.577 | 0.536 (−4.1 ±4.7) | 0.505 (−7.1 ±5.4) |
| 0 | TriviaQA | 0.777 | 0.777 (0.0 ±5.0) | 0.703 (−7.4 ±6.0) |
| 1 | MMLU-Pro | 0.556 | 0.536 (−2.0 ±4.0) | 0.439 (−11.7 ±5.3) |
| 1 | TriviaQA | 0.757 | 0.730 (−2.7 ±5.3) | 0.689 (−6.8 ±5.5) |

Top-3 is a real loss: −7 to −12 points on both sets, both seeds, CIs excluding zero. Top-4 is a consistent
but individually insignificant 1–3 points. Both are rejected: ~4–10 % of a pass is not worth it, and the
reason is structural — accepted drafts emit tokens, so the verify rows' distribution is not a private
detail of the check.

Verdict: keep top-5 on every row. The flag stays as an off-by-default instrument for future routing work.

## With reasoning on, the cost disappears — and so does the gain

Same 200-item subset (120 MMLU-Pro + 80 TriviaQA, seed 0), `--thinking --reasoning-effort medium
--thinking-budget 2048`, 2,304 max tokens, one arm per server:

| arm | MMLU-Pro | delta | TriviaQA | delta | median reasoning tok | median latency |
|---|---:|---:|---:|---:|---:|---:|
| top-5 | 0.758 | — | 0.725 | — | 327 | 32 s |
| top-4 | 0.742 | −1.7 ±6.6 | 0.787 | +6.2 ±6.4 | 340 | 33 s |
| top-3 | 0.717 | −4.2 ±7.5 | 0.713 | −1.3 ±5.5 | 346 | 36 s |

Two conclusions. First, reasoning absorbs the perturbation: the −7 to −12 point loss measured with
thinking off is gone (both deltas inside their CIs). Second, the speed gain is gone with it, and turns
negative — thinking produces narrow passes (rows 1–2), where the expert saving is a few percent of an
already-small stage, while the perturbed rows add reasoning tokens (346 vs 327).

So the lever only moves in the regime we do not serve: narrowing verify rows helps speed only when
reasoning is off, and costs accuracy only when reasoning is off. In the thinking-on regime it is a wash
on both axes.


