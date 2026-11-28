# The PLE (n-gram / "engram") table in the native CUDA Flash Next engine — code map and detach point

Scope: branch `ple-detach`, HEAD `6b9de6951`. Read-only survey; nothing was built or run.
Every claim is tagged **[src]** with `file:line`, or **[inf]** where it is my inference.

Two engines exist in this family and they behave differently. Say which one you mean at all times:

| | Metal engine | CUDA engine (the one this task is about) |
|---|---|---|
| entry | `engine_load.zig:42 loadWith` | `cuda_lanes_load.zig:10 open` → `cuda_prompt.zig:140 initRank` |
| table owner | `replay.Model.ple` (`engine_load.zig:244-274`) | `prompt.Engine.ngram` (`cuda_prompt.zig:117, 212`) |
| table in VRAM/RAM budget | **yes** (`fsr_layout.zig:15-18`) | **no** (mmap only) |

---

## 1. Discovery, indexing, and where PLE bytes enter the memory budget

### 1.1 Names

The tensor names are built, never parsed from a single constant:

- `cuda_ple.zig:197-202 weightName` — `language_model.model.layers.{1}.ple.ple_embedding.ngram_embedding.shard_{N}.weight`
  (nested spelling: `...ngram_embedding.shards.{N}.weight`).
- `cuda_ple.zig:208-214 partNameFor` — prefix `language_model.model` **or** `model.language_model` (`modelopt` packs), suffix
  `weight|scales|biases`.
- `cuda_ple.zig:19` — `pub const layer: usize = 1` — the table lives on decoder layer **1** only.
- `index.zig:138-141 ngramSpelling` — picks `"shard_"` when a `...ngram_embedding.shard_0.weight` key exists, else oMLX's `"shards."`.
- Config geometry: `cuda_ple.zig:281-326 readSpec` reads `ple_layer_ids`, `ngram_size` (default 3), `heads_per_ngram` (8),
  `ngram_vocab_size_base` (20M), `make_ngram_vocab_size_divisible_by` (128), `split_ngram_parts` (128), `seed`,
  `ple_embed_dim`, `eos_token_id`, and refuses unless `ple_layer_ids` contains `layer + 1` (`cuda_ple.zig:291-305`). **[src]**
- Derived geometry: `Hash.init` (`cuda_ple.zig:35-77`) → `heads = (ngram-1)*per = 16`, `dh = ple_dim/heads = 160`,
  `width = heads*dh = 2560 = dims`; 128 per-head prime tables split over 128 shards (`cuda_ple.zig:52-69`).
  Row ids: `lastIds` (`cuda_ple.zig:120-153`). **[src]**
- `cuda_config.zig:56-58` (served `config.json` fields) and `:175-176` (`ple_layer_ids` must be exactly `[2]`) — the
  config rewrite/validation for packs. **[src]**

### 1.2 Index walking (CUDA)

`Ngram.init` (`cuda_ple.zig:355-428`) opens `model.safetensors.index.json` (`370-376`), gets `core.safetensors.index.weightMap`,
sniffs the format from the *first* shard name (`377-379`: `model.language_model…shard_0.weight` present ⇒ ModelOpt/FP8, else MLX 4-bit),
then loops `0..hash.shards` (`389-425`) resolving each shard's mapped file by non-nested then nested spelling (`391-396`), opening it
once per distinct path (`399-405`), and asserting `w.dim(0) == starts[shard+1]-starts[shard]` (`412-413`). **[src]**

The Metal engine has an additional host *admission* pass that the CUDA engine does not run: `index.zig:119-126` (`c.ple` requires
`conv1d`, `norm_conv`, `norm_key`, `norm_query`, `layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`, `key_proj`,
`value_proj` and every one of the 128 shard tensors), called from `index.zig:169-180`, driven by `load_admission.zig:27-49`.
`rg -l 'index.zig' zig/src/families/flashnext/cuda_*.zig` returns nothing. **[src]**

### 1.3 Memory accounting

CUDA — the table is **never** charged to any budget. It is `mmap`'d host memory read on demand:

- per-session bytes charge only the 9-row conv tail: `cuda_seq_bytes.zig:46` `… + wt.ple_tail_n * wt.wide * 2`; the buffer is
  `ple_tail_n(9) * wide(10240) * 2 = 184 KiB` per sequence (`cuda_prompt.zig:321`, `cuda_prompt_wt.zig:47`). **[src]**
- per-pass scratch is charged at chunk width: `cuda_batch_state.zig:476-483` (`ple_emb cap*dims*2`, `ple_xs cap*(dims/32)*4`,
  `ple_keys cap*wide*2`, `ple_vals cap*dims*2`, `ple_part 4*cap*dims*4`, `ple_gated cap*wide*2`, `ple_pss cap*streams*4`,
  `ple_nrow cap*wide*2`). `cap` is the engine's chunk (`cuda_prompt.zig:369-384 reserve`). **[src]**
- The PLE *projections* (`key_proj`, `value_proj`, 3 norms, `conv1d`) are ordinary device weights loaded per layer at
  `cuda_prompt_load.zig:403-424` (`with_ple = layer == ple_layer`, `:270`). **[src]**
- Two-rank split: `initRank(world, rank)` (`cuda_prompt.zig:140`) shards heads/experts/`lm_head`, but the PLE block is loaded
  through `projections.load(store, …, wide, dims)` **without** `world/rank` (`cuda_prompt_load.zig:408-409`) ⇒ replicated whole on
  every rank; the n-gram shards are likewise opened by each process. Both ranks therefore gather the same rows redundantly.
  `[src]` for the call shape; `[inf]` that no other rank-splitting exists (no `ple` reference in `cuda_rank_engine.zig`,
  `cuda_split_lane.zig`, `cuda_rank_memory.zig`, `cuda_lanes_bytes.zig`).

Metal/FSR — this is the only place PLE bytes are priced: `fsr_layout.zig:5-19` (`p.ple = plan.pleRows(prompt.PMAX*16,160,8,32)+…`,
`p.raw = plan.resident(inventory.raw, inventory.routed, inventory.ple, p.pool, p.ple)`), `engine_load.zig:83`, `fsr_runtime.zig:61`
(`storage.Ple.init`), `fsr_storage.zig:77-116`. Docs put the table at 29.8 GiB (`docs/recipes/qwen3.8-flash-next.md:448`). **[src]**

---

## 2. The load path, and what a plain single-stream CUDA serve does

`Engine.initRank` (`cuda_prompt.zig:140-220`) initialises `e.ngram` unconditionally at `cuda_prompt.zig:212`
(`e.ngram = try ple.Ngram.init(...)`), after `e.store.loaded()` (`:223`) and before `batch.Kernels.load` (`:214`). **[src]**

`Ngram.init` (`cuda_ple.zig:355-428`), in order:

1. `readSpec` — read `config.json` (`356`), build `Hash` (`357-368`).
2. read `model.safetensors.index.json`, `weightMap` (`370-376`).
3. format sniff (`377-379`) and, for ModelOpt packs only, I/O mode from `TF_FLASHNEXT_PLE_IO`
   (`380`; `cuda_ple_reader.zig:6-9` — `pread` is the Linux default, `mmap` elsewhere). **[src]**
4. `TF_FLASHNEXT_WARM_AHEAD` (`381`, default false).
5. table scale: `weight_scale` / `weight_scale_2` (`382-386`, `readScale` `240-254`).
6. per shard: open/mmap the shard file, `MADV_RANDOM` (`399-405`, `402`), take **slices of the mapping** — `g.w/g.s/g.b` for MLX
   (`421-423`), `ple_fp8.openShard` / `nvfp4_rows.Table` for the packed formats (`414-415`).
7. `ple_pool.Pool.create` (`426`) — parked host workers (`cuda_ple_pool.zig:1-4` → `host_pool.zig`).

**Resident vs mapped vs read-ahead**

- Mapped, never copied: `cuda_ple.zig:421-423` stores `w.bytes` (a slice of `core.safetensors.File`'s `mmap`). Nothing is uploaded
  to the device in the load path. **[src]**
- Mapped *and kept* after the rest of the checkpoint is dropped: `cuda_prompt_wt.zig:92-95 runtimePages` returns true for any shard
  containing `.ple_embedding.ngram_embedding.`, and `Shard.close` then skips `f.release` (`cuda_prompt_wt.zig:81-85`). The final
  page-cache sweep excludes those files: `cuda_prompt_wt.zig:98-100 dropPageCache` ← `cuda_lanes_load.zig:94`
  (`…(io, dir, e.ngram.files.items)`). **[src]**
- Optional whole-table read-ahead into page cache: `cuda_ple.zig:443-448 warm()` (needs `TF_FLASHNEXT_TABLE_WARM=1`), `warmMain`
  `456-464`, `advise` `467-476` (128 KiB `MADV_WILLNEED` windows), called at `cuda_lanes_load.zig:118`. **[src]**
- Optional per-token future-row hints: `cuda_ple_ahead.zig:4-19` (`reader.hint` for tokens `from..to`), gated by
  `TF_FLASHNEXT_WARM_AHEAD` and only for `nvfp4`/`fp8`. **[src]**

**Per-pass read**: `Ngram.rows` (`cuda_ple.zig:513-547`) hashes `tokens.len*16` row ids (`518-526`), then either
`cuda_ple_gather.zig:run` for the packed formats (`528-529`; sorts ids, dedupes, splits over the pool, memcpy's duplicates —
`cuda_ple_gather.zig:5-47`), or `fill` on the calling thread / a `Split` over the pool (`530-535`, `479-494`). Dequantisation is
`embed.dequant` (MLX affine 4-bit group 32), `tables8[t].gather` (FP8), `tables[t].gather` (NVFP4), or `readers[shard].read`
(`pread`, `cuda_ple_reader.zig:34+`). Then table scale (`536-543`) and `sumGroups` → `xs` (`544`). **[src]**

**On a plain single-stream CUDA serve**: the engine is the same object; every forward goes
`Engine.forward`/`Engine.round` (`cuda_prompt.zig:386, 421`) → `batch.Pass.chunk` (`cuda_batch.zig:488`). At the top of a chunk a
host `Gather` thread is spawned (`cuda_batch.zig:510-512`) to overlap the n-gram lookup with the token embedding and layer 0;
it is joined at layer 1 (`523-525`), its `emb`/`xs` uploaded (`527-531`), and `pleBlock` launched (`533`). So each pass costs one
host gather of `rows*16` rows + two uploads + four kernels, independent of stream count. **[src]**

---

## 3. Where the forward consumes the table

### 3.1 Call site (the single real one for serving)

`cuda_batch.zig:222-242 pleBlock`:

```
lane(s.ple_emb, s.ple_xs, lw.key, s.ple_keys, s.dummy, n, 1)      // 227  keys = emb @ key_proj
lane(s.ple_emb, s.ple_xs, lw.val, s.dummy, s.ple_part, n, 4)      // 228  vals  = emb @ value_proj (4 partials)
sumSlices(s.ple_part, s.ple_vals, …)                             // 229
tri.pleGate(ple_keys, ple_vals, s.h, lw.nk, lw.nq, ple_gated, ple_pss, eps, n, dims, streams)   // 230
tri.pleConv(ple_gated, ple_pss, lw.nc, seq.tail, lw.ple_cw, s.h, s.h, ple_nrow, eps, n, dims, streams, 4, 3) // 232
shiftWindow(seq.tail, ple_nrow, wide, n, ple_tail_n, wide)        // 234
```
Lane-per-stream variant: `241-242` (each lane's own tail). **[src]**

### 3.2 What the kernels do (`zig/kernels/cuda/qwen4_ple.cu`)

`qwen4_ple_gate` (`:7-46`): per stream `s`, RMS-normalise `KEYS` with `NK` and the hidden `H` with `NQ`; `dot/sqrt(D)`;
signed square root (`:34-35`); `gate = sigmoid`; `GATED = sigmoid(gate) * VALS` (`:39-40`); `PSS[s] = ||GATED||²` (`:44`).
`qwen4_ple_conv` (`:47-78`): 4 taps × dilation 3 over `TAIL` (the first `(4-1)*3 = 9` rows) then the RMS-normed `GATED`; `acc`;
`act = bsilu(acc)` (`:71`); **`ple = GATED + act`** (`:73`); **`HOUT = H + ple`** (`:75`); `NROW = GATED * rsqrt(PSS/D + eps) * NC` (`:76-77`).

So the PLE contribution is a **plain additive residual term on the hidden state, added before layer 1's writeback**
(`cuda_batch.zig:535-541` calls `hc.writebackNorm`/`writeback` right after `pleBlock`). There is no gate or norm applied to the
residual itself; the only nonlinearity is the internal SiLU and sigmoid. **[src]**

### 3.3 What must still run

The PLE owns real weights outside the table: `key_proj` (`wide`×`dims`, 4-bit), `value_proj` (`dims`×`dims`), `norm_key`,
`norm_query`, `norm_conv` (each `wide`), `conv1d` (`wide`×4) — all loaded at `cuda_prompt_load.zig:403-424`. A detached run either
runs them on zeros or skips them; nothing else in the layer depends on their output. **[src]** All of these are part of the
checkpoint proper (a few MiB), *not* the 29.8 GiB table.

### 3.4 Numerically clean detach

Feeding **zeros** is exactly neutral, and this is provable from the kernel:

- `KEYS = 0` ⇒ `kss = 0` ⇒ `kn = 0` ⇒ `dot = 0` ⇒ `gate = 0` ⇒ `mag = sqrt(1e-6)`; the sign ternary at `:35` yields `0`
  (neither `>0` nor `<0`), so `sg = sigmoid(0) = 0.5`.
- `VALS = 0` ⇒ `GATED = 0`, `PSS = 0` (finite: `rinv = 1/sqrt(eps)`, `eps = 1e-6`).
- Conv: the tail taps read `TAIL`, which is zeros on a fresh/cleared sequence (`cuda_prompt.zig:321-322`,
  `331-337 clearSeq`), and the own-row taps read the normed `GATED = 0` ⇒ `acc = 0` ⇒ `act = silu(0) = 0` ⇒ `ple = 0` ⇒
  `HOUT = H` bit-exactly, `NROW = 0`. **[src]** for the algebra; **[inf]** that no `-0.0`/NaN path exists (`0 * 1000` etc. stays
  signed zero, and `H + 0` is exact for BF16 including `-0`).

Caveat that a naive zero-feed gets wrong: the conv's **history** is the stream's `seq.tail`, and only the first 9 rows of a chunk
read it (`:59-68`). If a stream ever ran the real table and is then switched to zeros, those 9 rows would still emit a nonzero
`ple`. Both entry points zero the tail at creation (`cuda_prompt.zig:322`) and on reuse (`clearSeq`, `:336`), so a flag set at load
time — never toggled mid-session — is safe. **[src]** for the tail use; **[inf]** for the "never toggled" requirement.

Branch-skip instead of zero-feed gives the identical result (`H` untouched) but also skips writing `ple_nrow`, which is only
consumed by the tail shift (`cuda_batch.zig:234, 242`) and by MTP rollback save/restore (`cuda_mtp_ops.zig:291-293, 317-324`).
Skipping leaves that save/restore copying zeros — harmless. **[src]**

---

## 4. Existing flag infrastructure

### 4.1 Environment variables

One table, one validator. `zig/src/platform/environment.zig`:

- `:6-27` `Scope`, `Kind`, `Rule`; `:33` `pub const rules`.
- Flash Next rows: `:171-199` (29 settings today; `TF_FLASHNEXT_WARM_AHEAD` at `:187`, `TF_FLASHNEXT_TABLE_WARM` at `:188`).
- Parsing: `:215-256 parse` (blank handling `:217`, `first_digit` `:219`, `.flag` `:228`, `.word` `:241`, numeric bounds `:243-256`).
- Refusal by name: `:287-293 checked` logs `"{name}=\"{raw}\": expected {forms}"` then `error.InvalidEnvironment`; `:283-287 describe`
  builds the same text without logging.
- Readers: `:295 check`, `:318 read`, `:302 value`, `:335-345 checkScope`, `:385-427 refusal(allocator, env, Flags)`.
- Entry point: `env_validate.zig:5-8` (`startup()` = `checkScope(.flashnext, …)`), called as the **first statement** of
  `cuda_lanes_load.zig:11` and of `engine_load.zig:47`.

This is commit `dee2cf0d3 "flashnext: its settings read through platform/environment.zig, refused at startup by name"` **[src]**.

Tests that pin the table: `zig/src/platform/environment_flashnext_test.zig:36-43` asserts the exact shape
`[4]usize{ 20, 7, 1, 1 }` (20 switches, 7 integers, 1 real, 1 structured) for "all **29** settings", and `:57-63` exercises every
switch against junk. `environment_test.zig:39-93` covers shared/cuda/metal rows. **[src]**
Note two Flash Next settings bypass the table entirely — `TF_FLASHNEXT_PLE_IO` (`cuda_ple.zig:380`, raw `getenv`) and
`TF_FLASHNEXT_LOAD_THREADS` (`cuda_modelopt_threads.zig`, via `cuda_lanes_load.zig:24`) — so they are neither validated nor
refused by name. Do not copy that. **[src]**

### 4.2 CLI flags and `capabilities --json`

`zig/src/server/cli.zig` is the one table for parsing *and* for capabilities:

- `:12-23` `Flag { name, kind (value|store_true|append), choices, native, native_values, path }`.
- `:42-…` the table; precedents: `:87 { "--no-drafts", .kind = .store_true, .native = true }`;
  `:132 { "--ple-on-ssd", .kind = .store_true, .native = builtin.os.tag == .macos }` (refused on CUDA builds);
  `:39 cuda_build = builtin.os.tag == .linux`.
- `:170-…` `Args`; `:199 ple_on_ssd: bool = false`; parsing branch `:474` (`if (is(name,"--no-drafts")) out.no_drafts = true …`).
- `:547 .ple_on_ssd = args.ple_on_ssd` — flags become `api.Open` (`core/engine_api.zig:308`), the struct the engine opens with.
- `cli_capabilities.zig:40-53` emits every flag whose `.native` is true, with `values` when given — **no per-flag registration**,
  so a correctly declared flag surfaces automatically. `:76+` asserts the `env` list is a subset of the profile registry.
- Per-family threading: `native/cuda.zig:281-282` builds `F.Options` then `family_options.set(F, o, &opts, problem)`
  (`native/cuda_options.zig:6-47`: `if (@hasField(F.Options, "…")) opts.… = o.…;`). The family's option struct is
  `cuda_lanes.zig:63` (`vision, context, drafts, segments, slide, tp, rank, master, …, one_stream`).

So the chain to copy for a new serve flag is:
`cli.zig Flag` → `cli.zig Args` → `cli.zig parse` → `engine_api.zig Open` → `cli.zig` Open literal →
`cuda_options.zig set` → `cuda_lanes.zig Options` → `cuda_lanes_load.open` → `cuda_prompt.initRank`. **[src]**

---

## 5. Every PLE consumption site

| # | Site | Path | Notes |
|---|---|---|---|
| 1 | `cuda_batch.zig:510-535` → `pleBlock` `:222-242` | the shared/window pass used by **prompt (prefill) chunks, decode, parallel streams and draft-verify rows** | one site covers prompt, decode, batch and both ranks |
| 2 | `cuda_window_graph.zig:328-334 stageWindow` → same `chunk()` | graph-staged windows (`TF_FLASHNEXT_WINDOW_GRAPH`, default on, `cuda_window_graph.zig:19-22`) | gather happens during staging, `pleBlock` still runs inside `chunk` |
| 3 | `cuda_batch_train.zig:41` (`p.m.ngram.rows`) and `:66` (`p.pleBlock`) | Living Weights / `--slide` trainer | separate host-gather call, not the `Gather` thread |
| 4 | `cuda_rows.zig:130` → `cuda_prompt_step.zig:300-318 pleStep` | the **row path**, only reachable from the dev binary `flashnext-prompt` (`cuda_prompt_main.zig:42`, `cuda_launch.zig:36`) | calls `cuda_ple_check.embedding`, which re-reads `index.json` and re-opens shards **per token** (`cuda_ple_check.zig:28-93`) |
| 5 | `cuda_ple_check.zig:96-235 table` | `embed` self-check binary (`cuda_embed_main.zig:122`) | compares host dequant with `_ple_embed` |
| 6 | MTP / draft head | **no table site**: `cuda_mtp_pieces.zig:35-47, 100-116` reuse the names `ple_keys`/`ple_gated`/`ple_nrow` as scratch for the head's token embedding, norms and sums | the head reads `fc_embedding`/`fc_hidden`, not layer 1. Drafted *verify* rows do traverse layer 1 → site 1. Rollback saves `seq.tail` and `ple_nrow` (`cuda_mtp_ops.zig:291-293, 317-324`) |
| 7 | two-rank | no separate site: both ranks run site 1/2 with their own mmap and their own replicated projections (`cuda_prompt_load.zig:408-409`) | no collective anywhere in the PLE path |
| 8 | Metal engine (out of scope) | `engine_load.zig:244-274`, `fsr_storage.zig:77-116`, `ple_scale.zig`, `replay_buffers.zig:299` | different data structure (`m.ple.tables`, `starts`, `mult/sizes/offsets`) |

Kernel-level contract test for the two PLE kernels: `zig/tests/cuda/flashnext_hc_tests.zig:232-314` (`fn ngram`) — calls
`pleGate`/`pleConv` directly and recomputes the float64 reference, including `HOUT = H + ple`. It runs through `:383`. **[src]**

---

## 6. Recommended minimal edit set for `--no-ple` / `TF_FLASHNEXT_NO_PLE`

### 6.1 Which variant

**Recommended: (a′) skip the load, but make the table object neutral so the forward keeps its shape.**

- (a) *skip entirely* (no `Ngram`, no gather, no `pleBlock`): the purest, but `Ngram` is a **value type** threaded as
  `*const ple.Ngram` through `Model` (`cuda_batch_state.zig:551`), `Gather` (`:558`), `cuda_batch.zig:510`,
  `cuda_window_graph.zig:328`, `cuda_batch_train.zig:41`, `cuda_prompt.zig:229`, `cuda_lanes_load.zig:94,118`. Making it optional means
  ~8 touched sites plus 4 more guards on the `pleBlock` call site (`cuda_batch.zig:533`, `cuda_batch_train.zig:66`,
  `cuda_rows.zig:130`, `cuda_window_graph.zig:328`); any forgotten guard silently serves *with* the table.
- (b) *load and feed zeros*: costs the 29.8 GiB of page-cache traffic and start-up time — defeats the purpose, but proves zero drift.
- (a′) **skip the open, keep zero-filling `rows()`**: `Ngram.init` returns early with `detached = true`, no shards, no pool,
  `format = .mlx`, `shards = 0`, `files` empty; `rows()` zero-fills `out`/`xs` instead of gathering. Consumers are untouched, the
  forward computes the identity proven in §3.4, `deinit`/`warm`/`dropPageCache` become no-ops over empty lists, and the flag cannot
  be "forgotten" by a call path. This is ~5 lines inside `cuda_ple.zig` and **zero** lines in the five consumer files. **[inf]** —
  this is a design judgement, not a source fact.

### 6.2 Concrete edit list (variant a′)

| File | Change | ≈ lines |
|---|---|---|
| `zig/src/platform/environment.zig` | one row after `:188`: `.{ .name = "TF_FLASHNEXT_NO_PLE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" }` | +1 |
| `zig/src/platform/environment_flashnext_test.zig` | `:42` `{ 20, 7, 1, 1 }` → `{ 21, 7, 1, 1 }`; title `:36` "29 settings: 20 switches" → "30 settings: 21 switches" | 2 |
| `zig/src/server/cli.zig` | `Flag` `.{ .name = "--no-ple", .kind = .store_true, .native = cuda_build }`; `Args.no_ple: bool = false`; parse branch next to `:87`'s; `.no_ple = args.no_ple` next to `:547` | +4 |
| `zig/src/core/engine_api.zig` | `Open.no_ple: bool = false` beside `:308 ple_on_ssd` | +2 |
| `zig/src/native/cuda_options.zig` | `if (@hasField(F.Options, "no_ple")) opts.no_ple = o.no_ple;` | +1 |
| `zig/src/families/flashnext/cuda_lanes.zig:63` | `no_ple: bool = false` in `Options` | +1 |
| `zig/src/families/flashnext/cuda_lanes_load.zig` | pass `o.no_ple` into `initRank` (`:66`); the `:94`/`:118` calls become harmless but may be wrapped for clarity | +2–4 |
| `zig/src/families/flashnext/cuda_prompt.zig` | `initRank(…, no_ple: bool)`; `e.ngram = try ple.Ngram.init(gpa, io, e.model_dir, no_ple)` at `:212`; store `no_ple` on `Engine` | +4 |
| `zig/src/families/flashnext/cuda_ple.zig` | `detached: bool = false` field; early return in `init` before `readSpec`/index work; `rows()` zero-fill branch | +8–12 |

Total ≈ **25–30 lines across 9 files**, no consumer touched.

If you also want the kernels skipped (variant b/branch-skip), add guards at `cuda_batch.zig:523-535`, `cuda_batch_train.zig:64-67`,
`cuda_rows.zig:130`, `cuda_window_graph.zig:326-334` (≈ +8 lines) — and note the row path's `pleStep` still reads the table through
`cuda_ple_check.embedding` unless guarded too.

### 6.3 What breaks in each

**(a′) skip-and-neutral**
- `cuda_prompt_main` (`flashnext-prompt`, site 4) and `cuda_embed_main` (`embed`, site 5) still open the table directly
  (`cuda_ple_check.zig:28-93`); with the table deleted from the checkpoint they fail with `error.MissingTensor`; with the table present
  they run against the real rows while serve runs against zeros. Either guard them or accept the divergence in dev tools.
- `TF_FLASHNEXT_TABLE_WARM` and `TF_FLASHNEXT_WARM_AHEAD` become no-ops (empty `files`, `n=0`); `warmMain`/`warm` need no change
  because they iterate `0..hash.shards` (`cuda_ple.zig:458`) — but `warm()`'s log line would print "0.0 GiB read ahead", harmless.
- The `seq.history`/`e.eos` machinery keeps running (`cuda_prompt.zig:171, 306, 332`); keep reading `config.json` for `eos` so those
  four sites are untouched. **[src]** for the uses; **[inf]** that nothing else needs `eos`.
- Nothing in the memory budget changes: the table was never charged on CUDA (§1.3), so the flag's win is page-cache pressure and
  start-up, not the device budget. Say so in the docs, or someone will expect GiB to appear.
- No admission change is needed: the CUDA path never runs `index.admit` (§1.2), so a checkpoint *without* the table can be opened by
  skipping `Ngram.init`'s shard loop. Keep the shape checks that guard the projections (`cuda_prompt_load.zig:422-424`) — they read
  `ple.norm_*.weight`, which are still required.

**(a) skip entirely**
- The 5 consumer sites become `?Ngram` plumbing; `cuda_batch_train.zig` and the `Model`/`Gather` structs change type.
- Every future consumer must remember the flag; a miss is silent numerical divergence between prompt and decode paths — the exact
  failure mode this codebase avoids elsewhere by keeping one code path (`cuda_batch.zig:222-242` is shared by all serving shapes).

**(b) load and zero-feed**
- Nothing breaks numerically, and §3.4 is the proof, but the tail caveat applies if the flag is ever toggled per request.
- Start-up stays dominated by `warm()`/page cache; the 29.8 GiB still competes with the rest of the checkpoint for RAM, which on a
  128 GB box is the whole reason to detach. **[inf]**

### 6.4 Tests that would need updating or adding

- `zig/src/platform/environment_flashnext_test.zig:36-43` — hard count `[4]usize{20,7,1,1}`; **must** change with any new env row.
  Also `:127` "the scope refuses only its own settings" and the per-switch loop `:57-63` pick the new row up automatically. **[src]**
- `zig/src/server/cli_test.zig:27` style parse fixtures (`&.{ "m", "--no-thinking", …, "--no-drafts" }`) — a new canonical flag usually
  gets a line there; `cli_config_test.zig:95-96` if it should be settable from TOML. **[src]** for the pattern.
- `zig/src/families/flashnext/load_admission_test.zig:145-148` pins `cuda_lanes_load.open`'s first statement
  (`try @import("env_validate.zig").startup();`) and `:120-145` pins `admissionFirst(engine_load.zig)` — do not insert anything before
  those. **[src]**
- No existing test asserts end-to-end PLE numerics against a detached reference. The closest are
  `zig/src/families/flashnext/cuda_ple_nvfp4_test.zig`, `cuda_ple_fp8_test.zig`, `cuda_ple_pool_gather_test.zig` (host-table + gather
  units), `cuda_ple.zig:550-572` (hash golden: token 7 → 16 known ids, shard 1/local 427641), and the kernel contract
  `zig/tests/cuda/flashnext_hc_tests.zig:232-314`. **None of them exercise `detached`**; a new unit is needed:
  `Ngram{ .detached = true }` ⇒ `rows()` writes all zeros and never touches `files`, plus one fidelity run
  (`flashnext-fidelity-single`, `zig/tests/cuda/main.zig:371`) comparing `--no-ple` output against an independent model with the
  engram branch removed. **[src]** for each existing test; **[inf]** for the missing one.
- `zig/tests/flashnext_run.zig` (the Metal replay harness) has `ple` as a contig op (`:518` names list, `:370-393 m.ple` tables,
  `:612 m.pleIds`) — untouched by a CUDA-only flag. `docs/recipes/qwen3.8-flash-next.md:265` and `:287` already document that
  `--ple-on-ssd` is Metal/NVFP4-limited; a `--no-ple` doc paragraph belongs beside them.
