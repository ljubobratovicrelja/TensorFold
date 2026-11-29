# Qwen3.6-35B-A3B neuron-activation telemetry — Stage 1 plan

Status: plan, agreed with Relja 2026-11-29. Branch `qwen36-neurons-stage1`, cut from `qwen36-nvfp4`.
Stages 2 and 3 are planned below but are **not** this branch's work; each is its own branch + PR, in
the `running`/deployment merge train.

## Goal

Capture, for every **emitted word** of the qwen36 engine, a compact telemetry record of which MoE
neurons fired and how hard, in a form that can be joined back to the emitted text and later annotated
by stronger (cloud) models for reasoning events — keywords, confusion, epiphany. The connection to
the emitted word must be exact: one record per accepted token, keyed to that token.

## Agreed decisions (2026-11-29)

- Baseline: serve with `--no-drafts` for measurement runs. Every emitted token is a clean,
  single-position core decode; acceptance is trivial (every row is emitted, no speculative rows).
- Capture scope: **compact routing fingerprint only** — per (layer, token): top-8 expert ids +
  routing weights, per-expert activation norm, shared-expert share, router entropy. Full raw
  activations stay a Stage-3 toggle, not the default.
- Sink: **file-per-session JSONL**, one line per emitted token, writable so annotation models can be
  pointed straight at it.
- Reasoning: capture the **full stream** including `reasoning_content` (thinking) tokens. Record a
  per-token `phase` field — `PRE_THINK` / `THINK` / `POST_THINK` — keyed on the actual guard-format
  positions, because a guard can split mid-piece and tokenization boundaries must not be re-guessed
  downstream. Classifying reasoning-vs-not is done at record time, deterministically; no separate
  annotation pass does it.

## Architecture (the decode path, read 2026-11-29)

Underlying files in `zig/src/families/qwen3_5/`:

- `cuda_routed.zig` — the MoE decode. `rows()` runs `e.moe.route` (router logits over all experts+1
  for each row), `e.moe.pick` (top-k expert picks `s.picks` + weights `s.wts` per row), the grouped
  expert up/down producing per-pair activations `s.act` (width `g.intermediate` = 512), then
  `e.moe.combine`. **The `Scratch` struct (lines 6-35) already holds every value we want** — but it is
  GPU scratch, overwritten every forward and freed. It never leaves the device and the server never
  sees it.
- `cuda_forward.zig` — the per-layer pass. `.moe` hands to `routedRows`; `e.taps`/`e.n_taps` is the
  existing hidden-state tap ring; `hooks`/`learn` are the training per-layer keeps.
- `cuda_native.zig` — the batcher. `forwardFn` (lines 492-528) verifies MTP windows of drafted
  candidate tokens; only the **accepted path** (`keepFn` → `cache.keep(path)`,
  `cuda_cache.zig:301`) becomes visible output. This is why "per forward per row" would include
  speculative rows that are never seen as text. With `--no-drafts` there is exactly one path and
  every row is emitted.

**The crux:** telemetry must be keyed to the absolute log position (as `cache.log` and the tap ring
already are), and — for MTP runs — filtered to the accepted path. Stage 1 fixes `--no-drafts`, so the
filter is trivial; the position keying is still built in so Stage 2 can relax it.

## Stage 1 scope (this branch)

1. **Spool the routing fingerprint per row**: in `cuda_routed.rows()`, after `pick` and after
   down/combine, write `s.picks`, `s.wts`, and a per-expert activation norm into a per-stream spool
   indexed by absolute position (mirroring the tap ring / `cache.log` keying), only when the capture
   flag is on.
2. **Emit one record per accepted token**: in `cuda_native.forwardFn`/`keepFn`, after `keep`, read
   the accepted rows' spooled data, join with token id + position + `phase`, detokenize, and emit a
   JSONL line containing: `position, token_id, phase, text, layer→(expert:topk picks, weights,
   act_norm, shared_share)` + **router entropy**.
3. **Flag-gated**: a build/env switch (parallel to `TENSORFOLD_CACHE_TRACE`), off by default so the
   production serve path and its throughput are untouched.
4. **Correctness gate**: run a session under capture and assert that the emitted-token set equals the
   visible reply token-for-token **exactly** (the acceptance-correctness gate). This proves the
   telemetry connects to the right words.
5. **Sink**: file-per-session JSONL, atomic writes (assemble in a temp file, `mv` at session end) so a
   crash cannot leave a half-written session that looks complete.

## Stage 1 acceptance (definition of done)

- A recorded session produces a JSONL whose `text` fields concatenate to exactly the model's visible
  reply (reasoning + content), and whose `phase` labels divide it at the think guards.
- Default serve (`--no-drafts`, no capture flag) is byte-identical in behaviour to before the change
  — the capture path is dormant.
- Evidence: a committed session JSONL in `evidence/` + the command that regenerated it, per
  coding-workflow §5.

## Stage 2 (planned, not this branch)

Activation **norms + router entropy/metrics** reduction kernels, sanity-checked against serial
`--no-drafts` (drafted runs differ from serial only in numerics, not in which tokens emit). Relax the
acceptance filter so MTP runs can be captured too, using the position-keyed spool + `cache.keep`
path.

## Stage 3 (planned, not this branch)

Optional **full-activation** capture toggle (the complete per-pair activation vectors) for short,
high-value recording sessions, plus the annotation-facing format so cloud models can flag confusion /
epiphany / keyword hits inside reasoning.

## Risks

- The GPU scratch is freed and reused every forward; the spool must be carved into the per-stream
  budget (like `tapBytes`, `cuda_engine.zig:342-360`) so it survives until `keep`. Budget it as a
  stage-1 sizing step before wiring the writes.
- The acceptance-correctness gate is the real proof the word↔activation map is exact; do not claim
  completion on a green build alone.
- Rebuild/restart of the served engine (`:8005`, `.worktrees/running`) drops in-flight requests and
  costs a full model reload. Stage 1 develops on this branch against a scratch/admission build; only
  deploy after explicit go, via the deployment worktree.