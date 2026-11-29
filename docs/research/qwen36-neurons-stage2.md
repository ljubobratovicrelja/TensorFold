# Qwen3.6-35B-A3B neuron-activation telemetry — Stage 2 plan

Status: plan, agreed with Relja 2026-11-29. Branch `qwen36-neurons-stage2`, cut from
`qwen36-neurons-stage1` (stage 1 committed `23f19c24e`, capture working and gated by
`TENSORFOLD_NEURON_TRACE`). This stage does **not** add engine code in the usual sense — it is a
device-validation run plus the evidence that proves the stage-1 path on a real GPU. Any fix it
surfaces becomes its own branch.

## End goal (the thing every stage must serve)

Capture, for every **emitted word** of qwen36, a compact record of which MoE neurons fired and how
hard, joined exactly to that word and its reasoning phase — in a file that stronger (cloud) models
can annotate for reasoning events (keywords, confusion, epiphany). Stage 1 built the capture; stage 2
makes it *proven on the device* and produces the first session to annotate.

## What stage 1 ships (recap)

`cuda_neuron.zig` + `cuda_neuron_test.zig`, gated by `TENSORFOLD_NEURON_TRACE` (off by default).
Spools the routed rows' fingerprint keyed by absolute log position on the decode path and emits one
JSONL record per **accepted** token, with PRE/THINK/POST phase and text. 25 host tests, all genuinely
run and passing. Logged defect at stage-1 review (keepFn warn printed `self.e.dir` instead of the sink
path) is fixed in the stage-1 commit.

## Why this stage is a validation run, not code

Two facts established during stage-2 design:

- **MTP capture needs no relaxation.** The qwen3_5 engine refuses `w.held != 0` outright
  (`cuda_native.zig:488`, `backend.zig:164`), and the lanes `drafted.verify`
  (`core/lanes/drafted.zig:236-263`) runs `held_on_target = false` — the only setting in the tree —
  so held drafts are resolved to host `tokens` *before* the capture sees the window. The window the
  capture reads always has `held = 0, tokens = [all drafted candidates]`. Therefore stage-1
  `accepted()` already emits MTP accepted rows correctly; a draft "relaxation" branch is unreachable
  on the served path and was correctly reverted rather than committed as dead capability.
- **The GPU-side norm reduction (the old "2a") is a sum-precision decision, deferred.** The repo
  contract requires a bit-preserving replacement to prove byte equality and a changed reduction order
  to carry an FP64 reference (`docs/recipes/SKILL.md`). A parallel sum-of-512 is not bit-identical to
  the serial host loop, and it does not remove the per-layer `stream.synchronize()` (still needed
  before the next layer overwrites the scratch) — it only shrinks the DTO-H volume. Whether the norm's
  last bits may change against an FP64 reference, or the host reduction stays, is a decision for
  Relja, not a worker.

So the stage-1 device path (DTO-H of picks/weights/act per MoE layer, the per-layer sync, the spool
write-back) is **compiled and type-checked but has never executed on a GPU**. That is the single
remaining unknown that can break the whole feature.

## Stage-2 scope (this branch): drive the device path on the real checkpoint

1. **Build the product binary** for this box with the stage-1 code in place
   (`zig build -Dgpu=spark -Dnvcc=...`), following the deployment worktree's build so the real on-GPU
   decode path is the one compiled. (The stage-1/.worktrees/running binary predates the change.)
2. **Serve it on a scratch port with `--no-drafts`** (the agreed measurement baseline), with
   `TENSORFOLD_NEURON_TRACE=1` and a session path set. Do NOT disturb the live `:8005` service's data
   path — use a separate admission/scratch instance.
3. **Fire the fixed recorded requests** (the Fibonacci smoke + one reasoning-heavy prompt with a known
   think boundary) and inspect the produced JSONL:
   - every emitted `text` field concatenates to exactly the visible reply (reasoning + content) —
     the acceptance-correctness gate, now checked against real decode;
   - the `phase` field divides the stream at the actual think guards;
   - one JSONL line per accepted token, position-keyed, no gaps and no duplicates;
   - the file publishes atomically at session end (`path.tmp` renamed to `path`).
4. **Measure the capture cost** — the per-layer DTO-H + stream synchronize per verify window — and
   record it (this is the number that decides whether capture is a debug-grade override or runnable on
   chosen production sessions).
5. **Checksum the code under test** so the device run is reproducible; record the command and result
   as evidence in this file, not just a hot bin.

## Acceptance (definition of done, on this branch)

- The device-run record shows the JSONL gate passing on a real checkpoint: a committed session file
  (or the exact command to regenerate one) whose `text` concatenation equals the visible reply and
  whose `phase` labels are right.
- The per-token JSONL is the artifact we point annotation models at — one line per emitted word, ready
  to be read as the "communication" stream.
- Capture cost is measured and stated.
- Stage-1 host tests remain green: `zig build test-qwen35-neuron-host`.

## Not in this branch (stage 3, planned)

Optional full-activation capture toggle and the annotation-facing format that lets cloud models flag
confusion / epiphany / keyword hits inside reasoning. Once stage 2 proves a captured session, stage 3
is the annotation pipeline.

## Risks

- The product build is a real GPU build (time; 104 GB free is enough; no second build tree). Serving a
  second instance costs the model's ~20.3 GiB resident plus a fresh load (~26 s) — budget it and tear
  it down.
- A wrong per-layer sync or spool write below stage-1 could only be caught by this run — that is
  exactly why the run is the branch's deliverable, not a nice-to-have.
- Restart/teardown discipline: do not collide with the live `:8005` data path; the scratch instance is
  ephemeral.