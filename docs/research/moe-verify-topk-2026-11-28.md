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
