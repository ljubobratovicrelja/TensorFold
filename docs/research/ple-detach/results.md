# `--no-ple`: measured effect of detaching the n-gram (engram) table

Built on `running` (c2d1662d6, top-5/healed constants, MTP on), branch `ple-detach`.
Same binary, same flags, same checkpoint (`az-fp4-local-top5`); the only difference is `--no-ple`.
Sampling at the deployment defaults (T=1.0, top_p=0.95, top_k=20), thinking off, max 32 tokens,
per-item seed shared across arms; two seeds (0, 1) per arm. 196 MMLU-Pro questions
(14 categories × 14) + 148 TriviaQA no-context questions.

## Accuracy

| Set | attached | detached | delta (att.) | rel. |
|---|---:|---:|---:|---:|
| MMLU-Pro | 0.567 | 0.493 | **+7.4 pts** | +15% |
| TriviaQA | 0.767 | 0.642 | **+12.5 pts** | +20% |
| Both (344) | 0.653 | 0.557 | **+9.6 pts** | +17% |

Per-seed MMLU deltas: +7.1 (seed 0, 95% CI ±4.6) and +7.7 (seed 1, ±4.7).
Per-seed Trivia deltas: +12.8 (±6.3) and +12.2 (±6.8). Both seeds agree in sign and size.

Answer quality degrades in the way the literature predicts: unparseable MMLU answers (no A–J letter)
rose from 14/392 to 40/392 (3.6% → 10.2%), and replies lengthened (mean 2.55 → 3.55 words).

## Speed (decode tok/s, median of 3 reps × 3 sessions/arm)

| Prompt | sampling | attached | detached | delta |
|---|---|---:|---:|---:|
| fibonacci-raw | T=1.0 | 53.9 | 55.2 | +2.4% |
| chat | T=1.0 | 45.0 | 46.3 | +2.9% |
| fibonacci-raw | greedy | 59.1 | 61.6 | +4.2% |
| chat | greedy | 43.4 | 59.3 | +36.6% |

The first three cells are a consistent 2–4% gain (fewer table reads / less page-cache pressure).
The greedy chat cell is a real MTP-acceptance effect, not noise: repeated three times per arm,
attached sits at 43.3–43.6 tok/s with 2.13 tokens per chunk while detached sits at 59.3 with
~3.2 tokens per chunk. Drafts verify better against a target whose layer-1 block is additive-zero.
That is a throughput effect, not a correctness one (the target still verifies every draft).

Load time is unchanged within noise (66.5 s attached, 64.6 s detached).

## Reproduce

```
tensorfold-native serve az-fp4-local-top5 --context 16384 --parallel 4 --kv-cache fp8 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --thinking --prompt-cache-gib 0 [--no-ple]
python3 tools/bench_openai.py http://127.0.0.1:8099 qwen3.8-flash-next --tokens 64 --reps 3
```
Harness for the accuracy arms: `/home/relja/.hermes/cache/scratch/ple_ab.py`
(`prepare`, `run --seed N`, `compare --a A1 A2 --b B1 B2`).
