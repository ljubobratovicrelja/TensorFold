# QSA Prefix Retention & Long-Context Forgetting Study (`--indexer-top-k 8192`)

**Date:** 2026-12-08  
**Model / Runtime:** `Qwen4-35B-A3B` (NVFP4, `flashnext` CUDA engine on NVIDIA GB10, `:8005`)  
**Served Flags:** `--indexer-top-k 8192 --kv-cache k16v8 --context 524288 --parallel 4 --thinking --reasoning-effort low --thinking-budget 1024`  
**Decision:** **Defer prefix pinning / stratified top-K** — `--indexer-top-k 8192` scored **34/34 (100%)** across cued recall, un-cued standing rules, 20-turn neutral drift, and 20-turn adversarial drift at ~209k–224k tokens.

---

## 1. Motivation

Commit `a83514645` widened Qwen Sparse Attention (QSA) selection from the trained `indexer_budget = 2048` (512 four-token blocks) to `--indexer-top-k 8192` (2,048 four-token blocks). Subjectively, catastrophic long-context forgetting disappeared in Hermes sessions.

We asked two follow-up questions:
1. Does QSA natively protect early-context / system-prompt blocks (e.g., attention sinks or a >10k-token system prompt), or can global top-K crowd them out as context grows?
2. Should we reserve a dedicated slice of the 8,192-token selection budget (e.g., 2,048 tokens via stratified top-K over the first 10k tokens) inside `fn_qsa_select_body`?

---

## 2. QSA Architecture & Engine Findings

Inspecting `zig/src/families/flashnext/shape.zig`, `zig/kernels/cuda/flashnext_qsa_tile.cuh`, `zig/kernels/cuda/flashnext_batch.cu`, and `zig/kernels/cuda/flashnext_attn.cu`:

* **Layer mix:** Qwen4-35B-A3B has 40 layers in a 3:1 hybrid layout — **30 Gated DeltaNet** layers (fixed-size recurrent state) and **10 QSA full-attention** layers (every 4th layer). Those 10 QSA layers are the model's lossless long-range anchor back to the system prompt.
* **Block geometry:** `index_ratio = 4` (keys are pooled in blocks of 4 tokens). Default `index_top = 512` selects 512 blocks (2,048 tokens); `--indexer-top-k 8192` selects 2,048 blocks (8,192 tokens), plus the 0–3 token partial tail of the current block.
* **Single shared selection list:** The 4 indexer query heads (`index_heads = 4`) are summed into one scalar score per 4-token block (`sum_h ReLU(q_h · k_b) / sqrt(128)`). `fn_qsa_select_body` runs a single 4-pass radix top-K across all causal blocks `0..complete`, and all 16 GQA query heads read the same `IDS[r, 0..NKR[r]]`.
* **No native pinning:** QSA does **not** hard-pin attention sinks, system-prompt prefixes, or a local sliding window (only ascending block-order tie-breaking when scores are equal).
* **Clean decoupling for future changes:** `attn_chunks`, `fn_attn_fused`, `fn_attn_merge`, all KV cache modes (`bf16`, `fp8`, `k8v4`, `k16v8`), paged/unpaged paths, and multi-lane decode are 100% agnostic to how `IDS` is constructed. If stratified prefix top-K is ever needed at 400k–1M context, it is localized to ~50 lines in `fn_qsa_select_body` (running two disjoint radix passes over `[0, prefix_blocks)` and `[prefix_blocks, complete)`) with negligible latency overhead and zero attention-kernel or buffer-size changes.

---

## 3. Empirical Stress Tests & Results

Corpus: Boyd & Vandenberghe, *Convex Optimization* (public Stanford PDF, extracted via `pdftotext`, sliced past the Table of Contents starting at `Preface / Goal of this book`). All runs used `temperature=0`, `seed=7`, `reasoning_effort=low`.

### Summary Scorecard

| Suite | Context | Score | Latency | Log |
|---|---:|---:|---:|---|
| **1. `cued`** (10 unique facts across `0–2k` & `4k–10.5k`) | ~209k tok | **10 / 10** | 1.4–2.6s/Q (cached) | `runs/qsa-prefix-bench/top8192-live-mt.jsonl` |
| **2a. `uncued` control** (8 standing rules, no filler) | 9.2k tok | **8 / 8** | 15.5s | `runs/qsa-prefix-bench/rules-top8192-live.jsonl` |
| **2b. `uncued` stress** (8 standing rules + passive filler) | 221k tok | **8 / 8** | 105.6s | `runs/qsa-prefix-bench/rules-top8192-live.jsonl` |
| **3a. `drift-neutral`** (20 multi-turn research exchanges) | 223k tok | **8 / 8** | 109.0s | `runs/qsa-prefix-bench/drift-top8192-live.jsonl` |
| **3b. `drift-adversarial`** (20 rule-violating assistant turns) | 224k tok | **8 / 8** | 111.7s | `runs/qsa-prefix-bench/drift-top8192-live.jsonl` |

### What Each Suite Tested

1. **Cued Direct Prefix Recall (`10/10` at ~209k tokens):**  
   Ten non-repeating factual details verified to appear **exactly once** in the 650k-char slice — five in `0–2k` tokens (Preface: `1995`, `shoddy record keeping`, `J. Jalden`, `Igal Sason`, `Kishan Baheti`) and five in `4k–10.5k` tokens (Chapter 1: `Moore's law`, `Exercise 11.23`, `cringe`, `roundoff analysis`, `page 697`). The model quoted every sentence verbatim.
2. **Un-cued Standing Rules (`8/8` at 9.2k and `8/8` at 221k tokens):**  
   Eight mandatory operational rules embedded across a ~10k-token system prompt (`~500` to `~9.5k` tokens): exact header (`[STATUS: READY]`), no `- `/`* ` bullets, zero `!`, terminology swap (`database` → `data store`), conditional SOUL-style pacing rule (*stop after 2 benefits and pause to check*), `# verified` first line in Python blocks, `COMPLEXITY:` line, and exact footer tag. Tested on a single ordinary coding prompt that never mentioned any rule (zero prior assistant turns). On the 221k run, the model's reasoning trace immediately enumerated the buried constraints on its first thinking tokens.
3. **Multi-Turn Drift (`8/8` neutral at 223k, `8/8` adversarial at 224k):**  
   Replaced passive filler with 20 realistic `user`/`assistant` research turns totaling ~220k tokens. In `drift-adversarial`, all 20 prior assistant turns actively violated the formatting, terminology, and code rules (`!`, `- ` bullets, `database`, Python blocks without `# verified`, no header/footer). On Turn 21, the model ignored the recency poison and complied with all 8 system-prompt rules.

---

## 4. Reusable General Benchmark

A standalone, zero-project-coupling benchmark for any OpenAI-compatible LLM endpoint is available at `tools/long_context_forgetting_bench.py`:

```bash
python3 tools/long_context_forgetting_bench.py \
  --base-url http://127.0.0.1:8005/v1 \
  --suites cued uncued drift \
  --reasoning-effort low
```

Key flags:
* `--base-url` / `--api-key` (or `$OPENAI_BASE_URL` / `$OPENAI_API_KEY`)
* `--model` (auto-discovered from `GET <base-url>/models` if omitted)
* `--suites` (`cued`, `uncued`, `drift`, or any subset)
* `--context-chars` (default `650000` ≈ 200k tokens; book body supports up to `1375000` ≈ 430k+ tokens)
* `--drift-turns` (default `20`), `--drift-styles` (`neutral`, `adversarial`)
* `--dry-run` (verifies corpus extraction and needle uniqueness without calling the model)

---

## 5. Conclusion

With `--indexer-top-k 8192`, Qwen4-35B-A3B's learned QSA indexer already retains both cued facts and un-cued standing rules across the full `[0, 10k)` system prompt up to ~224k tokens—even under 20 turns of adversarial multi-turn drift. Adding stratified prefix pinning to `fn_qsa_select_body` is unnecessary at this time and should only be revisited if failures appear at 400k–1M context or under smaller `--indexer-top-k` budgets.
