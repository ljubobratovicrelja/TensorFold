# Qwen3.6-35B-A3B neuron telemetry — overnight capture harness

Status: plan, agreed with Relja 2026-11-29 (his course-correction: this is not a running-variant
feature; it is an overnight measurement harness). Branches: `qwen36-neurons-stage2` carries the
compile-time gate + harness build; this doc is the operating plan. The production serve never compiles
capture in.

## The two design calls

### Disk budget: compact always-on, full only at judged events

- Compact routing fingerprint (stage 1's output): ~4 KB/token. 300k tokens/night ≈ 1.2 GB. This is the
  statistics substrate — captures streaming, always on, cheap.
- Full hidden-state taps + gate activations (a layer set, the steering-vector substrate): ~368 KB per
  token-event. Captured ONLY around events the judge flags live (a few per session). ~1 GB/night.
- Total ≈ 2–3 GB/night, comfortably inside 104 GB free. We never serialize full activations for every
  token — that is what would fill disk and is why the two-tier rule exists.

### Compile-time gate, default off

- Build option `-Dneuron-trace` (default off) gates the capture module + call sites so the production
  binary literally cannot capture. The env var `TENSORFOLD_NEURON_TRACE` remains as the runtime arm
  (build must opt in, then env arms it). Two switches, both off by default. Harness uses a build with
  `-Dneuron-trace`; `:8005` serves a build without it.

## Storage layout (per session)

```
runs/<ts>/<session-id>/
  session.jsonl    # compact fingerprint, one line per emitted token (stage 1 format)
  reply.txt        # detokenized visible reply (reasoning + content), for the judge
  events.json      # judge labels at (token_id, position, phase, event-class) — written live
  taps/            # full hidden-state + gate captures around judged events only
```

## Harness responsibilities

1. Organized prompt corpus (ordered, labeled): reasoning puzzles, multi-step math, code-debug,
   adversarial/impossible questions (to provoke confusion), sudden-insight puzzles (to provoke
   epiphany). Each with a stable id.
2. Drives the capture serve (scratch port, `--no-drafts`, lean context) one prompt at a time; writes
   the per-session layout above. Bounded total disk (a cap; oldest sessions pruned if exceeded).
3. Exposes each completed session's `reply.txt` for the judge (me) to label.
4. Pauses/traps on the judge's live event flag: when I flag an event, the harness expands capture to
   full taps + gate activations for the *current + surrounding* tokens, then resumes compact.

## Overnight operation (tonight)

- Launch harness build at end of session. It runs the corpus, captures, and streams sessions to me.
- I judge in parallel: read `reply.txt`, write `events.json` labels (confusion / epiphany / keyword
  hits / idea-transition) at token positions as the run goes.
- `:8005` untouched. Scratch instance torn down when the corpus finishes.

## Morning extraction (stage 4)

- Aggregate per-token fingerprints grouped by judge class (event vs baseline).
- Per event class: per-layer expert routing stats + activation norm deltas; for event tokens, the
  captured hidden-state/gate vectors.
- Output: candidate steering directions — routing biases (which experts to load for a keyword) and a
  hidden-state steering vector from the tap captures at the flagged layers.

## Risks

- Capture cost (per-layer DTO-H + sync) on the harness build is debug-grade by design — it is not the
  running variant; correctness of the word→activation map is what the run proves.
- Disk cap: enforce pruning; do not let a runaway session fill the box.
- Do not collide with `:8005`; scratch instance is ephemeral.