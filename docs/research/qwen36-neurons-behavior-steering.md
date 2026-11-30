# Qwen3.6-35B-A3B MoE steering toward "reason-from-tools, not from memory" — experiment record

Status: **stopped point, 2026-11-30**. This is where we leave the work. Read this, plus
[`qwen36-neurons-stage2.md`](qwen36-neurons-stage2.md) (device proof) and
[`qwen36-neurons-harness.md`](qwen36-neurons-harness.md) (overnight harness intent), to resume.

Branch `qwen36-neurons-stage2`. The capture engine work (stage 1) is committed and device-proven
(stage 2). This doc records the first **behavior** experiment against the capture, the interactive
UI built to read it, and the concrete next experiments agreed for whenever we return.

## 1. The goal, restated (agreed 2026-11-30)

The steering target is **not** "invoke a specific word" — single-word telepathy through activations is
not supported by this data and is the wrong frame. The real goal:

> **Suppress reliance on the model's internally-stored knowledge, and bias it to reason and to fetch
> facts from tools (RAG / function calls) instead of recalling from its internal experts.**

So the steering lever is a **behavior class**, applied in the mid/deep MoE routing, not a token. The
experiment shape that serves this is: structured prompt sets that force contrasting behaviors, then
measure where the activation footprint differs. That is what an overnight corpus is *for*.

## 2. What we built / proved this session

### The capture is real and device-proven (previous stage, held)
`cuda_neuron.zig` spools every emitted **accepted** token's 40-layer MoE fingerprint (9 picks + weights
+ shared_share + router_entropy + act_norm per layer) to JSONL, gated by `TENSORFOLD_NEURON_TRACE`
(off by default). Verified on the live engine: a `"Say hi."` request → 39 records, positions 14→52
contiguous gap-free, text concatenates to the reply. Twin engine-shutdown lesson: **always run the
serve under tmux (`tmux new-session -d -s …`); SIGKILL loses the flush — SIGTERM the actual engine PID
(`zig-out/…/tensorfold-native serve …8006…`) and wait for "shutting down: drained".**

### New: the Response-profile UI — `tools/neuron_ui/` (uncommitted until this task)
A self-contained static tool (index.html + app.js + styles.css + serve.py + README) that opens the
JSONL dataset and shows, per run: the per-token fingerprint (left heatmap ↔ right selectable text)
plus a **whole-response expert-usage histogram** that compares two "arms" (e.g. logic vs knowledge)
side by side per expert, with a layer selector, a per-layer arm-separation strip, and a **"norm
shared" checkbox** (the shared expert fires every token and otherwise dwarfs every routed bar ~30×;
scaling it by 8/256 to a routed expert's pick-rate is what makes the histogram legible).

Run it: `python3 tools/neuron_ui/serve.py --bind 0.0.0.0 --port 8777 --data <dataset.json>`.
Verified with headless Chromium + pixel checks (both arms render, norm-shared toggles 18px↔580px,
zero page errors, no overflow). The 8-run two-arm dataset is at
`~/.local/share/tensorfold/neuron-ui/dataset.json` (not in the repo — it's ~12 MB and regenerable).

### New: the first behavior experiment
**Two arms** (interleaved to cancel drift), same sampler (`--no-drafts`, top_k 20, temp 1.0, thinking
on, 2048 budget, max 4096): 4 pure-logic puzzles (coins / √2 / losing-clock / parity) vs 4 pure
**knowledge retrieval** questions (Atacama / Tordesillas / Paraguay capital / India monsoon).

- 8 runs, 6,462 tokens, 8 segments (logic at run indices 0,2,4,6; knowledge at 1,3,5,7).
- Output behavior already separates at the surface: logic prompted 2,387–3,860 reasoning chars with
  near-empty content; knowledge varied and sometimes produced content.

## 3. The three findings (rated*)

\* provisional on 4-vs-4 short runs, one temperature — the *shape* is the conclusion, not the names.

1. **Router entropy is effectively constant — not a confusion meter.** All 6,462 tokens sit in
   1.48–2.07 nats (ceiling 2.08 for 8 slots); no low-entropy "decision" or high-entropy "confused"
   tokens exist. The compact routing-dispersion idea for detecting epiphany/confusion is **not
   supported by this data.** (Confirmed at 6× the earlier sample.)

2. **The layer stack separates the arms, and it's mid-stack Gated DeltaNet that carries it.**
   Comparing each run's per-layer usage vector between arms, the most separated layers are
   **L17–L19 and L30** (inter-arm cosine 0.38–0.51); early layers (~0–10) barely separate. The
   attention layers (index %4==3) separate less than the gdn blocks. Layer naming is rooted in the
   architecture: `config.linear(i) = i%4 != 3` and Q/K/V/O projections are `!linear` ⇒ index `%4==3`
   is gated-attention (MHA), the other three are Gated DeltaNet — 10 groups, `gdn·0…attn·9`.

3. **The asymmetry is the steering signal (the optimistic result).** With a lenient consistency bar
   (an expert has higher usage-per-token than the other arm in ≥13 of 16 run pairs):
   - **Knowledge-heavy experts ≈ dozens, across ~30 layers, up into L38** — internal recall is broad
     and deep (e204, e108, e44, e139, e17, e132, e222, e235, e197, e255, …).
   - **Logic-heavy experts ≈ a handful, ~12 layers, mostly early-mid** (e232, e171, e162, e54, e111,
     e251, e30, e144, e70).
   ⇒ **Recall is diffuse and deep; reasoning is concentrated and shallow.** There is no single "logic
   expert" to boost. The lever is to **suppress/damp the diffuse deep knowledge-expert set** (or rout
   mid-stack tokens away from it), i.e. a *rebalancing*, not a spike.

## 4. What this implies for steering (agreed direction, to test later)

- A single-boost "magic expert" is the wrong shape. Instead: **measure and dampen the deep
  knowledge-expert mass** mid-stack.
- The "**are you sure? / doubt / self-reflection**" dialogue idea is a good fit: a doubt prompt should
  **reduce mid/deep recall-expert mass and raise early-mid reasoning mass** — a measurable signature,
  not a single spike. Design chains: ask a knowledge question → get an answer → follow up "but are you
  sure? check a tool / verify" and watch the activation footprint shift.
- Open-questions to research when we resume: MoE routing manipulation (router logit scaling / expert
  pruning to bias mid layers), expert-addition or LoRA-on-router approaches, and how tool-call/RAG
  conditioning changes the knowledge-heavy set. We must look at what others have done (this is an
  active field).

## 5. Where this leaves the roadmap

- **Done:** capture (stage 1, committed, gated-off) → device proof (stage 2) → behavior experiment +
  Response-profile UI (this session).
- **Next when we return** (in priority order):
  1. **Doubt-chain corpus** — the single best next probe: same knowledge questions, add self-doubt /
     tool-verification follow-ups; measure whether deep knowledge-expert mass *drops*. This directly
     tests the suppression hypothesis.
  2. **widen the capture toggle to full activations** (stage-3 "taps/" idea) — router routing is a
     weak substrate; the hidden-state magnitudes are where the steerable signal likely lives; the
     behavior-class signal was clearest in act_norm, not routing dispersion.
  3. **Overnight corpus run** with the "you-be-the-judge" annotation loop (the harness intent): more
     prompts per arm, forced-confusion items, then cloud-model annotation in parallel.
  4. **Steering attempt** once the doubt-chain shows a measurable signature: dampen / route mid-stack
     away from the knowledge-heavy set and measure behavior shift.

## 6. Reproducing / where the data lives

- Dataset: `~/.local/share/tensorfold/neuron-runs/dev.jsonl` (raw, one line/token) and
  `~/.local/share/tensorfold/neuron-ui/dataset.json` (normalized {runs, arms, prompts}, 8 runs).
- UI: `python3 tools/neuron_ui/serve.py --data ~/.local/share/tensorfold/neuron-ui/dataset.json`.
- To re-capture: build with `-Dgpu=spark -Dnvcc=… -Dneuron-trace`, serve under tmux with
  `TENSORFOLD_NEURON_TRACE=1 TENSORFOLD_NEURON_PATH=… --no-drafts` on a scratch port, fire the corpus,
  SIGTERM the engine PID, wait for drain.
- Cost note: each ~1k-token session is ~10 MB of JSONL; serializing full activations would blow disk —
  keep capture toggle-gated. A per-session file-publish fix for the position-collision defect also
  remains — currently `--parallel 1` reuses one lane and `cache.reset()`s it per prompt, so positions
  collide and the sink mixes prompts; the UI works around it by segmenting on position-reset.