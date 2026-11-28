# Per-layer embedding / n-gram lookup tables: terminology, published ablations, and what "detach" must mean

Desk research for the `--no-ple` flag on the native CUDA Flash Next engine.
Compiled 2026-11-28. No repo writes, no runs.

**Claim grades**

| tag | meaning |
|---|---|
| `[measured-in-paper]` | number or behaviour reported by the paper/blog that ran the experiment |
| `[stated-by-vendor]` | asserted by the model owner or an engine maintainer, not an experiment |
| `[measured-third-party]` | independent measurement, not peer-reviewed |
| `[inferred]` | my reasoning from source code or from adjacent measurements; no direct observation exists |

---

## 0. Bottom line

1. The thing in this checkpoint is **not per-layer**. Qwen3.8-Flash-Next has exactly **one** n-gram block, at
   `model.language_model.layers.1.ple.*` (0-based index 1 = "Layer 2" in Qwen's prose; `config.ple_layer_ids = [2]`
   is 1-based). Qwen3-Next has none — its `config.json` contains no `ple`/`ngram` keys at all (checked directly).
   "PLE" is Qwen's name for the *module family*; "engram" is DeepSeek's name for theirs.
2. The block is **not a lookup vector added to the residual**. It is a small attention-shaped fusion: the hashed
   lookup produces keys and values via two projections, the *hidden state* is the query, a per-branch scalar gate
   is computed from their normalized dot product, the gated value goes through a dilated short convolution, and
   the result is added to the residual stream. Same family as DeepSeek Engram and N-Grammer, not the same as
   Gemma's PLE.
3. **All three candidate detach semantics are numerically identical on this architecture**, and this is provable
   from the kernels, not just plausible: zero lookup vector → zero keys and values → gate `σ(0)=0.5` multiplying
   zero → convolution of zeros → `SiLU(0)=0` → `H + 0` bit-exactly. There is no bias anywhere in the block, and
   the norms are multiplicative (`1 + w`), so zero in is zero out. Skipping the sub-block and feeding zeros agree
   exactly. The literature's own ablation ("completely suppressing the sparse embedding output", Engram §6.3) is
   the same intervention. See §3 for the one condition that breaks the equivalence.
4. **What the literature can and cannot tell you about magnitude.** Nobody has published a PLE-detached evaluation
   of Qwen3.8-Flash-Next; Qwen's tech report contains **no** inference-time ablation of the table (I searched the
   full text). The closest measured numbers are Engram (factual knowledge retains 29–44%), DeepSeek-V4.1-Flash
   (PopQA −36.8), and AMD's zero-lookup arm on this exact model (MMLU-Pro −1.4 to −2.1 with thinking, −13.3 to
   −32.5 without). Expect large, task-shaped, non-uniform damage concentrated in long-tail factual recall and in
   non-thinking/formatting behaviour, with several aggregate thinking-mode scores nearly unchanged.

---

## 1. Terminology and lineage

Four different things are called "per-layer embedding" or "n-gram embedding" in this literature. They differ in
*what is looked up* (token id vs n-gram hash), *where it is injected* (input embedding vs one middle layer vs every
layer), and *how it is fused* (plain add vs gated add vs gated conv).

| model | name | key | granularity | what enters the residual stream |
|---|---|---|---|---|
| Gemma 3n / Gemma 4 E2B,E4B | Per-Layer Embedding (PLE) | token id | every layer ("used for specific layers") `[stated-by-vendor]` | a per-layer token embedding, projected to layer width; conceptually a second, layer-indexed embedding table. Qwen's blog cites this as the inspiration for their n-gram layer. |
| N-Grammer (Roy et al., 2022, arXiv 2207.06366) | latent n-gram layer | hash of a *discrete latent* n-gram (bigram), multiple hash heads | one layer, position ablated (start/mid/end) `[measured-in-paper]` | n-gram embedding concatenated with the token embedding, combined through a learned gate; placed at the start of the network is best (PP 14.79 vs 14.92 mid, 15.17 end). |
| DeepSeek Engram (Cheng et al., 2026, arXiv 2601.07372) | Engram / conditional memory | hashed 2..N-gram suffix, K=8 heads per order, J=24 vectors | 2 layers (2 and 6 in Engram-27B; 2 and 15 in V4.1-Flash) | `k = W_K^(m) e`, `v = W_V e`, gate `α = σ(RMSNorm(h)·RMSNorm(k)/√d)`, `Y = SiLU(Conv1D(RMSNorm(αv))) + αv`, added to **each** residual branch (mHC). `[measured-in-paper]` for the equations; V4.1 specifics from GateRQ §2. |
| Qwen3.8-Flash-Next / Qwen4-Exp | N-gram Embedding, stored under `ple.*` | hashed 2-gram and 3-gram, `heads_per_ngram = 8` → 16 heads | **one** layer (index 1) | same as Engram plus: query is the hidden state, gate uses a **signed square root** before the sigmoid, and a width-4, dilation-3 short conv is retained. `[measured-in-paper]` (GateRQ §2) + `[stated-by-vendor]` (blog, tech report §2.3) |
| SCONE (Yu et al., 2025, arXiv 2502.01637) | f-gram embedding layer | frequent f-grams, precomputed by a separate model | input embedding layer only | additive input embedding; no gate, no per-layer block. Useful as the "cheap" end of the design space. |
| COUNT (Magnusson et al., 2026, arXiv 2610.20456) | counted n-grams | n-gram → next-token counts on host | input layer | not a learned table at all: corpus frequencies weight the model's own unembeddings. Interesting because it is *swappable at inference* with no training. |

**Terminology warning for our codebase.** Three numbering conventions coexist and all three appear in vendor docs:

- `config.json`: `ple_layer_ids: [2]` — 1-based.
- HF safetensors index: `model.language_model.layers.1.ple.*` — 0-based, i.e. the second decoder layer.
- Qwen prose/HF card: "bigrams/trigrams at layer 2"; tech report figure: "N-gram Embedding Layer **Layer 2 only**".
- llama.cpp/dev notes: "the relevant PLE work is before layer 1" — 0-based again.

Our `cuda_ple.zig:19 layer = 1` and the `ple_layer_ids` containment check (`layer + 1`) already encode this
correctly. Any flag or report that keys on the literal string `layers.2.ple` is wrong for this checkpoint.

**Qwen3-Next is not in this lineage.** Its `config.json` (`Qwen/Qwen3-Next-80B-A3B-Instruct`) has no `ple`,
`ngram`, or lookup-table fields; the PLE/n-gram block is new in Qwen3.8-Flash-Next (and Qwen4-Exp). Qwen's own
framing is "inspired by Per-Layer Embedding in Gemma 3n and works such as DeepSeek Engram" `[stated-by-vendor]`.

### 1.1 Exact numeric form of the Qwen3.8 block

Verified against three independent implementations that agree: vLLM's `qwen4_exp/common/ops/ple.py` docstring and
`nvidia/ple_layer.py` forward, the GateRQ paper §2, and our own `qwen4_ple.cu`.

```
e_t          = concat_{h=0..15} E_h[ hash_h(x_{t-1}, x_t) ]      # 16 heads x 160 dims = 2560
k_t          = W_K e_t                                            # -> 4 * hidden (per Gated-Residual branch)
v_t          = W_V e_t                                            # -> hidden
d_t          = <RMSNorm(h_t), RMSNorm(k_t)> / sqrt(d)
g_t          = sigmoid( sign(d_t) * sqrt(max(|d_t|, 1e-6)) )       # signed-sqrt gate, Qwen-specific
u_t          = g_t * v_t
y_t          = SiLU( dil3_conv4( RMSNorm(u_t) ) ) + u_t
h_t          <- h_t + y_t                                          # plain additive residual
```

Properties that matter for detach:

- `W_K`, `W_V`, all three norms and the conv are **bias-free**; norms are `x * (1 + w)` (zero-centred). vLLM:
  `bias=False` on both `kv_proj` and `conv1d`; `Qwen4ExpPLEGroupedNorm` returns `normalized * (1 + weight)`.
- The conv is depthwise, `kernel=4`, `dilation=3`, so it reads a 9-row history of `u_t` (`conv_state_len =
  (4-1)*3`), i.e. it is not a per-token function.
- The whole block is one additive term. Nothing downstream reads `y_t` except the residual add. No other layer
  consumes the PLE output, and the MoE router sees only the post-add hidden state.
- Table geometry: 320,001,536 rows x 160 = 51.2B parameters, split into 128 prime-modulus shards; 16 heads of
  ~20M hashed n-grams; `[measured-in-paper]` / `[stated-by-vendor]` (Qwen card, Unsloth engram README, Delgon card).

---

## 2. What the literature says removing it does

### 2.1 Engram — the only paper that does the inference-time ablation properly

Engram §6.3, "Sensitivity Analysis": *"we evaluate the model by completely suppressing the sparse embedding output
during inference while keeping the backbone unchanged. Crucially, this post-hoc ablation induces a
training–inference inconsistency…"* `[measured-in-paper]`

- Factual knowledge: **29–44 % of original performance retained** (TriviaQA 29 %).
- Reading comprehension: **81–93 % retained** (C3 93 %).

The paper is explicit that this measures *this trained model's dependence*, not "the model trained without
Engram". That distinction is the single most important methodological point for our flag's documentation: a
detached run is a distribution-shift experiment, not an architecture comparison. Our counterpart of "trained
without" is Qwen's Table 7 (below), and the two must never be quoted interchangeably.

SemiAnalysis reproduced and extended it on DeepSeek-V4.1-Flash `[measured-third-party]`:

- "Suppressing Engram worsens token likelihood across all evaluated domains, especially encyclopedia text and
  several code corpora. Surprisingly, GSM8K accuracy stays within measured run-to-run variation."
- CRUXEval teacher-forced answer loss **0.2848 → 0.3093 bits/token**. Forcing the ablated model to reuse the
  original Engram-on expert choices made it **worse** (0.3375), i.e. rerouting partly compensates and the loss is
  not attributable to routing alone.
- Keeping Engram for prefill but not decode beats the reverse — evidence that the damage is at least partly
  mediated by what lands in the KV cache, not only by the local residual add.

The GateRQ paper (arXiv 2610.35985) states plainly: *"Zeroing them in DeepSeek-V4.1-Flash costs 36.8 points on
PopQA"*, against an FP8 baseline of 52.39 — i.e. **~70 % relative loss on long-tail entity questions**, with
"the answers stay well formed, but the facts are wrong" `[measured-in-paper]`.

### 2.2 Qwen3.8-Flash-Next specifically

**Qwen's tech report has no inference-time ablation of the n-gram layer.** What it has (§2.3, Table 7) is a
**training-time** ablation: a model trained from scratch without the module, under a fixed n-gram parameter budget
`[measured-in-paper]`:

| config | loss | MMLU | MMLU-Pro | MATH | GSM8K | BBH | MMMLU | EvalPlus | MultiPL-E | Avg |
|---|---|---|---|---|---|---|---|---|---|---|
| **w/o N-gram emb.** | 1.585 | 62.78 | 33.43 | 32.52 | 59.21 | 53.40 | 54.06 | 52.13 | 45.42 | **45.44** |
| 2nd layer (shipped) | 1.541 | 64.71 | 35.80 | 37.32 | 64.00 | 57.56 | 56.64 | 53.09 | 45.56 | **47.94** |

So *training* without the table costs **0.044 nats and 2.50 average benchmark points**, with the damage
concentrated in MATH (−4.80), GSM8K (−4.79), BBH (−4.16) — not in knowledge benchmarks, which is the opposite
pattern from Engram's post-hoc ablation. Two different interventions, two different signatures. Detaching a
trained checkpoint is the Engram pattern, so Engram's numbers are the right prior, not Qwen's.

The same section reports that under a *fixed total parameter budget* (n-gram slots traded against MoE experts)
n-gram embeddings show "no clear downstream improvement over the MoE-only baseline" (Table 8) — Qwen report this
against their own interest, and it tells you the table's value is partly redundant with a bigger backbone at fixed
capacity. It does **not** license the inference that detaching is cheap: Table 8 is a different model with a
different MoE size.

**AMD Quark, zero-lookup arm on this exact checkpoint** (vendor engineering blog, MI355X, TP=1, 5 repeats)
`[measured-third-party]`. Their zero-lookup arm *supplies zero vectors instead of skipping the block* — the exact
semantics we are choosing between:

| setting | BF16 table | zero lookup | Δ |
|---|---|---|---|
| MMLU-Pro, AWQ UINT4, thinking xhigh | 87.79 | 85.73 | −2.06 |
| MMLU-Pro, BF16 weights, thinking **off** | 85.75 | 72.47 | **−13.28** |
| MMLU-Pro, RTN, thinking off | — | — | **−17.43** |
| MMLU-Pro, AWQ, thinking off | — | — | **−32.54** |
| non-extractable answers, RTN non-thinking | 1.57 % | 19.54 % | +17.97 pp |

Plus `[measured-third-party]`: with thinking off, zero lookup "produces much shorter median responses"; with
xhigh thinking "median lengths stay much closer"; several xhigh scores "remain close without loading the n-gram
table". On coding (LiveCodeBench 131-problem subset, non-thinking) the ordering is different — the calibrated
per-token table U is *worse* than zero for some arms — which is a warning that small-benchmark deltas here are not
monotone in information.

That pair of rows is the most useful thing in this whole report for us: **the same ablation is nearly free on
headline reasoning scores and catastrophic on the same benchmark with thinking disabled.** A flag that reports one
number will be wrong about the model.

### 2.3 A pruned table is not a detached table

A community GGUF (`Cyronius/Qwen3.8-Flash-Next-131B-A6B-GGUF`) claims "n-gram table pruned… scores at parity with
the full 90 GB quant on tool-calling, GSM8K, and MMLU — 28 % smaller" `[stated-by-vendor]`, and
`DarkKitsune/…-PLE-50pct` prunes to 50 %. Both keep the block and the projections and lose rows, which is
collision inflation, not detach. Do not cite these as detach evidence; they are also unverified by anyone.

### 2.4 What has *not* been measured

- No published perplexity/KLD run of Qwen3.8-Flash-Next with the table removed. A survey of the community forks
  says exactly this: *"nobody has measured what disabling 51B of PLE parameters costs on the shipped model"*
  `[measured-third-party]` (i.e. measured absence of measurement).
- `cafe-llama.cpp` ships `--no-ngram`, documented in one line ("Disable Ngram if you don't have enough RAM/VRAM"),
  with "no perplexity run, benchmark table, or even a code comment weighing the trade-off" `[measured-third-party]`.
- Qwen's own card and blog never discuss running without the table, only offloading it.

---

## 3. The three detach semantics, and which one is the clean ablation

### (a) skip the lookup, add nothing (zero vector)
### (b) keep the block's norms/projections, feed zeros
### (c) drop the whole per-layer-embedding sub-block

**On this architecture (a) ≡ (b) ≡ (c), exactly, not approximately.** The proof, from the kernels we ship
(`qwen4_ple.cu:7-78`, corroborated by vLLM's `ple.py` docstring and `ple_layer.py`):

1. `e = 0` → `k = W_K·0 = 0`, `v = W_V·0 = 0` (both bias-free).
2. `RMSNorm(0) = 0 · rsqrt(0 + eps) = 0` (finite for `eps = 1e-6`; no `0/0`).
3. `d = 0` → signed sqrt `0` → `g = sigmoid(0) = 0.5`. The gate is *not* saturated and *not* undefined; it is
   simply multiplying a zero vector.
4. `u = 0`; conv over zeros (bias-free, tail zeroed at sequence creation) → `Silu(0) = 0`; `y = 0`.
5. `h ← h + 0`, bit-exact in BF16/FP16/FP32 (including signed zero).

So (b) is the *identity implementation* of (a), and (c) removes a term that is provably zero. Nothing else in the
layer reads `y`, `u`, or the gate — unlike, say, an architecture where the gate also scales a *residual* path, or
where the module emits a normalization statistic used downstream. That is the condition under which the
equivalence breaks; check it before porting this argument to another checkpoint.

Which one does the literature imply? **Engram §6.3's "completely suppressing the sparse embedding output" is (a),
implemented as if it were (c)** — and since Engram's block has the same bias-free multiplicative structure
(`Y = SiLU(Conv1D(RMSNorm(αv))) + αv`), all three coincide there too. GateRQ says "zeroing them", AMD says
"supplying zero vectors", llama.cpp's `--no-ngram` sets `ple_n_heads = 0`, skips the tensor with `TENSOR_SKIP`, and
never builds the PLE graph — i.e. (c) `[measured-third-party]`, traced through the fork's loader. Four
implementations, three spellings, one arithmetic.

**Recommendation for the flag.** Implement (c) — do not open the table, do not build the block — because it is the
only variant that actually frees memory, and because it is *bit-identical* to the other two here. Then verify with
(b): a single fidelity run where the table *is* loaded but fed zeros must reproduce the (c) logits bit-for-bit
across prefill, decode and a draft-verify row. If that test fails, the equivalence argument is wrong for our
kernels and the flag's documentation must be rewritten before it ships. This is the defensible version of
"detach": the ablation is of the *table*, and the block's absence is not a different computational graph in terms
of function — only in terms of what is allocated and launched.

One caveat from the sibling code map that I endorse: the conv history (`seq.tail`, 9 rows) is *stateful*. A stream
that ran the real table and is then switched to zeros will emit a nonzero `ple` for the first 9 rows. The flag
must be load-time only, never per-request, or (b) stops being equal to (a).

---

## 4. Hazards when the table is absent

| hazard | status | detail |
|---|---|---|
| Loader refuses to start without the tensor | `[measured-third-party]` | llama.cpp: "Without `--ple`, the quant goes back to its own table, **or fails to start if that file is gone**". Detach must be an explicit branch in the loader, not a missing-file fallback. Our CUDA path opens `Ngram` unconditionally at `cuda_prompt.zig:212`. |
| Shape/dtype assumptions downstream | `[measured-in-paper]` (code) | The projections and norms are checkpoint weights independent of the table and are still *required* (`cuda_prompt_load.zig:403-424`; vLLM rejects `hidden_size % group_size`). Detach must not make them optional if the block is kept. |
| `NaN` from the zero path | `[inferred]` | Safe **only** because `eps > 0` in every RMSNorm (`rms_norm_eps = 1e-6`). With `eps = 0`, `0 · rsqrt(0)` is `0 · inf = NaN`. Any reimplementation, reduced-precision kernel, or fused norm that drops the eps will produce NaN at the first token — the failure is silent in aggregate loss and catastrophic in output. |
| Gate saturation / dead gates | `[inferred]` | With zero rows the gate sits at exactly 0.5 and is inert (it multiplies zero). It does not saturate, drift, or poison the conv state — the conv state stays exactly zero. Under a *partial* table (pruned rows) the gate is the mechanism that decides how much of a collision-corrupted row survives, which is why GateRQ finds gate error negligible but value error decisive `[measured-in-paper]`. |
| Degenerate output at step 0 | `[measured-third-party]` | Real but moderate: AMD's zero-lookup arm shows no NaNs across 45 non-thinking coding runs and full benchmark suites; instead the failure mode is **behavioural** — shorter responses, far more unparseable answers (1.57 % → 19.54 %), and answers that are well-formed but factually wrong (GateRQ). Not a crash, a personality change. |
| Cache/state layout | `[inferred]` | vLLM allocates a short-conv Mamba cache slot for the PLE layer regardless of the table; dropping the block without dropping its cache slot wastes state, dropping the slot without guarding the kernels corrupts rollback. Our `cuda_mtp_ops.zig:291-293, 317-324` saves `seq.tail` and `ple_nrow` for MTP rollback — those must keep being written (zeros) or be guarded together. |
| Rank/Lane divergence | `[inferred]` | The PLE projections are replicated on every rank (no rank split in `cuda_prompt_load.zig:408-409`). A detach that is rank-asymmetric silently produces different logits per rank, which manifests as draft/target disagreement rather than as a crash. |

---

## 5. MTP / draft heads with the table detached

**No public measurement exists for a detached PLE on Qwen3.8's MTP head.** What does exist:

- `[stated-by-vendor]` "MTP draft heads do not use the PLE table themselves (they only see it through the target's
  hidden state), so `--spec-type draft-mtp` with a shared MTP head works as usual." (Delgon PLE card.) Our code
  agrees structurally: the head reads `fc_embedding`/`fc_hidden`, not layer 1 (`cuda_mtp_pieces.zig:35-47`), but
  *drafted verify rows do traverse layer 1* (`cuda_batch.zig` site 1), so the target logits they are compared
  against do change.
- `[measured-third-party]` Draft acceptance across table *precisions* is flat: 66.0 % (IQ4_NL), 64.8 % (Q8_0),
  65.2 % (BF16), all within CI. SGLang's cookbook reports MTP accept length 3.5–3.7 of 4 on non-thinking output.
  So the head tolerates table noise but has not been tested against table *removal*.
- `[measured-third-party]` The strongest adjacent evidence that acceptance is brittle to any shift in the target's
  hidden-state distribution: swapping Qwen3.8 GGUFs from a 3.0 to a 3.1 quant batch, with architecture/vocab
  metadata identical and the PLE table unchanged, dropped acceptance **~74 % → 56–66 %** and collapsed the MTP
  speedup from ~1.8× to ~1.1–1.3× (unsloth issue #17402). Pure decode throughput was identical — the entire loss
  sat in acceptance.

`[inferred]` Therefore: expect acceptance to fall, plausibly into the same 55–70 % band or lower, because the
detach changes exactly the quantity that issue isolates (the target's representation of the prompt), by far more
than a re-quantisation does. Consequences: no correctness change in the *output* (the target verifies every token),
only a throughput regression, plus one subtlety — the extra drafted tokens that now get rejected were computed with
the detached table, so rejection sampling stays valid but the accepted-prefix statistics shift. Recommend: measure
acceptance, not just tok/s, and report the MTP-on and MTP-off decode numbers side by side so the drafting loss is
not attributed to the detach.

---

## 6. Corrections to the brief's citations

- **"Meta 'n-gram embeddings' (Pradeep et al. 2023, 'Beyond Chinchilla-Optimal')" does not exist.** No paper by
  Pradeep on n-gram embeddings turned up in any search. *Beyond Chinchilla-Optimal* is **Sardana, Portes, Doubov,
  Frankle (arXiv 2401.00448, ICML 2024)**, and it is about inference cost in scaling laws — it contains no n-gram
  embeddings and no lookup tables. The real lineage the brief is reaching for is **N-Grammer, Roy et al. 2022
  (arXiv 2207.06366)** and **SCONE, Yu et al. 2025 (arXiv 2502.01637)**; both are cited above. I did not fabricate a
  substitute Pradeep reference.
- **Qwen3-Next has no PLE.** The block is new in Qwen3.8-Flash-Next/Qwen4-Exp; Qwen3-Next's config has no such
  fields. The blog states this lineage explicitly ("as Qwen3-Next played for Qwen3.5").
- **"Per-layer" is a misnomer for this checkpoint.** One layer, index 1.
- **There is no Qwen ablation of table removal at inference.** If a future doc claims one, it is citing AMD's blog
  or a community fork, not Qwen.

---

## 7. References

Primary

1. Qwen Team, *Qwen3.8-Flash-Next: A New Architecture, Towards Ultimate Cost-Efficiency*, blog, 2026-08-26 — https://qwen.ai/blog?id=qwen3.8-flash-next
2. Qwen Team, *On the Design of Qwen3.8-Next Architecture*, tech report, §2.3 + Tables 7–9 — https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf
3. `Qwen/Qwen3.8-Flash-Next` model card and `config.json` (`ple_layer_ids`, `ngram_size`, `heads_per_ngram`, `ple_embed_dim`, `ple_conv_kernel_size`) — https://huggingface.co/Qwen/Qwen3.8-Flash-Next
4. Cheng, Tian, Zeng et al., *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs* (Engram), arXiv 2601.07372 — §2.3–2.4, §6.2 (structural ablation), §6.3 (inference suppression), Fig. 5–6.
5. *Let the Gate Decide: Per-Lookup Precision for Quantized Conditional Memory in LLMs* (GateRQ), arXiv 2610.35985 — §2 (Engram and Qwen PLE equations and the two implementations' differences), §3.
6. Roy, Anil, Lai et al., *N-Grammer: Augmenting Transformers with latent n-grams*, arXiv 2207.06366 — Table 1 (gating ablation), §6 (layer position).
7. Yu, Cohen, Ghazi et al., *Scaling Embedding Layers in Language Models* (SCONE), arXiv 2502.01637.
8. Magnusson, Smith, Koh, *The COUNT*, arXiv 2610.20456.
9. Sardana, Portes, Doubov, Frankle, *Beyond Chinchilla-Optimal*, arXiv 2401.00448 — cited only to correct the brief.

Implementation / measurement (non-paper)

10. vLLM `vllm/models/qwen4_exp/common/ops/ple.py` (gate + convolve + hash docstring) and `nvidia/ple_layer.py` (forward, bias-free projections, `1 + w` norms).
11. AMD Quark, *Beyond Embedding Quantization: Quark UINT4 Qwen3.8-Flash-Next on Ryzen AI Halo* — zero-lookup arm, MMLU-Pro/BFCL/LiveCodeBench, thinking on/off.
12. SemiAnalysis, *Engrams Embedding Entendre* — reproduction of Engram suppression on DeepSeek-V4.1-Flash; CRUXEval bits/token; rerouting experiment.
13. Unsloth `engram/README.md`; Delgon `Qwen3.8-Flash-Next-PLE-GGUF` card (geometry, MTP-vs-table statement, acceptance-by-precision table).
14. llama.cpp dev note `docs/development/qwen3.8-flash-next-ple-ssd.md` ("relevant PLE work is before layer 1"); `cafe-llama.cpp --no-ngram` loader trace as reported by ai.satyajit.si, *Qwen3.8-Flash-Next: four changes and an honest report*.
15. unslothai/unsloth issue #17402 — MTP acceptance 74 % → 56–66 % under a target/head mismatch.
16. Local: `docs/research/ple-detach/codebase-map.md` §3.2–3.4 for the kernel-level identity proof and the list of consumption sites.
