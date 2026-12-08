# Proposal: Semantic Backtrack Guard (Beyond Exact-Cycle `--loop-guard`)

Status: **Idea / Deferred** (high false-positive risk; shelved until simpler mitigations like `--thinking-budget` + `--thinking-budget-message` and `lm_head` precision are evaluated).

## Motivation

TensorFold's existing `--loop-guard` ([stream.zig](../../zig/src/core/lanes/stream.zig), [long_loop.zig](../../zig/src/core/lanes/long_loop.zig)) only detects **exact verbatim token cycles**:
- Short cycles: period 1–8 repeated verbatim for 256 tokens.
- Long cycles: period ≥ 9 repeated verbatim for ≥ 1,024 tokens.

Reasoning models like **Qwen4-35B-A3B** frequently get stuck in **paraphrased reconsideration loops** inside `<think>` — repeatedly noticing a valid next step and then talking themselves out of it (*"Let me reconsider..."*, *"Wait, actually..."*, *"Hold on, let me double check..."*, *"OK I'm going to stop deliberating..."*) with slight wording variations each pass. Because the tokens are not verbatim identical, `--loop-guard` never fires, and the only backstop is a global `--thinking-budget` cap.

## Proposed Mechanism

Add an optional, opt-in semantic/structural loop detector active only while `think_open == true`:

1. **Backtrack-marker density / streak counter:**
   - Maintain a sliding window (e.g., last 512–1,024 thinking tokens) counting occurrences of self-correction/pivot openers at paragraph or sentence boundaries (e.g., `"\n\nWait"`, `"\n\nActually"`, `"\n\nLet me reconsider"`, `"\n\nHold on"`, `"\n\nLet me double"`, `"\n\nBut wait"`).
   - If the count exceeds a threshold (e.g., ≥ 6 pivots inside a 1,024-token window without advancing to a new conclusion), trigger `startClose` (using `--thinking-budget-message` + `</think>`).
2. **Paragraph n-gram Jaccard / overlap detector (model- and language-agnostic):**
   - Split committed thinking tokens on `\n\n` (paragraph breaks) and keep a small ring buffer of the last $K$ (e.g. 8) paragraphs' token-trigram or 4-gram sets (or MinHash signatures).
   - If a newly completed paragraph has high n-gram overlap (e.g. Jaccard ≥ 0.65) with an earlier paragraph 2–6 paragraphs back — and this repeats across 2+ consecutive paragraphs — trigger the bridging close.
3. **Soft-close integration:**
   - Rather than hard-cutting mid-sentence, fire at the next paragraph/sentence boundary using the same `srv.think_close` (`--thinking-budget-message` + `</think>\n\n`) mechanism.

## Risks & Why It Is Deferred

- **False positives on legitimate hard reasoning:** Genuine debugging, math proofs, and code audits legitimately say *"Wait, let's check edge case B"* or revisit similar expressions across paragraphs. Triggering early on a valid self-correction silently degrades accuracy on the exact hard tasks where reasoning is needed most.
- **Language / phrasing brittleness:** Phrase lists are English-centric and model-specific; even n-gram overlap can misfire on repetitive structured reasoning (e.g., checking cases 1..10 of a table or enumerating files).
- **Speculative-decoding / determinism interaction:** Any detector operating inside `lanes/stream.zig` must remain deterministic across drafted vs. plain verification windows (like `loopCut` in `stream.zig`).
- **Better near-term leverage:** A fixed `--thinking-budget` (e.g., 2,048 tokens) combined with `--thinking-budget-message` (`Considering the limited time...`) + `min_p = 0.01` + `--reasoning-effort low` + higher-precision `lm_head` already caps worst-case spin time (~20 s) cleanly without risking opaque heuristic cutoffs.

## Open Questions (If Revisited Later)

- Should it only arm *after* a minimum thinking warm-up (e.g., 1,024 tokens) so short self-checks are never interrupted?
- Should it emit a metric/field in `tensorfold` response metadata (like `loop_period`) so false positives can be audited offline?
- Is paragraph-level MinHash overlap alone sufficient, avoiding any English phrase list?
