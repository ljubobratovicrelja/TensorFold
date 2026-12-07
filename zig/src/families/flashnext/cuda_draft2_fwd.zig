//! flashnext's DFlash2 drafter forward on CUDA: one block round from five tap rows.
//!
//! The checkpoint (`cuda_draft2.zig` parses it, `cuda_draft2_weights.zig` names its 81 tensors) is a
//! five-layer Qwen3 backbone over the target's residuals, a two-tap dynamic grouped convolution
//! around every attention and MLP, and a low-rank candidate selector over the target head's top-k.
//! A round is:
//!
//! 1. **fuse** the five taps of each of the *prefix's* positions — every position the target had
//!    already computed when it proposed the block — into one 2560-wide context row a position
//!    (`rms_norm(hidden_norm, bf16(taps @ fc^T))`, one `glm_fuse_dot` launch a chunk of rows and
//!    `tf_fxd2_rmsnorm` over its output, so the 65 MB weight is streamed once per chunk rather than
//!    once per row). It is a round's work and not a layer's: the fused rows are kept at their positions
//!    (`State.fused`) and every layer cross-attends to the same ones, which also lets a round read
//!    the rows the round before it fused — consecutive rounds share all but the positions the
//!    target accepted. The block's own rows never come from taps: `reference.py` hands the prefix's
//!    taps in as the cross-attention context and starts the block from the target's embedding table
//!    (`anchor`, then `block - 1` mask tokens).
//!    Fusing the block's own taps instead is the "leaky" variant of `tools/dflash2/analysis/tap_accept.py`,
//!    which shows the block the next seven positions' hidden states.
//! 2. **five layers**: input norm, attention conv, q/k/v of the block's rows, the prefix's own k/v,
//!    RoPE, block attention (bidirectional over the block, plus the whole prefix), output conv,
//!    then the MLP with its own conv. Both convs are `tf_q35d_dyn_conv` unchanged; the attention is
//!    `tf_fxd2_attn`, which is the Qwen3.5 drafter's loop with DFlash2's visibility.
//! 3. **head**: the target's `lm_head` over the whole 248,320-token vocabulary, top-16 a row, in
//!    two passes (`tf_fxd2_headtile` scores 1,024 entries of one row a CTA, `tf_fxd2_headmerge`
//!    merges the tiles' lists a row); no softcap and no output multiplier, as the reference's
//!    `transform_unary_logits` is an identity here.
//! 4. **select**: `hidden_projection`, the predecessor/successor lattice, and the serial greedy walk
//!    of `reference.py`'s `greedy_path` (`tf_fxd2_select`). The head's two tables are the round's,
//!    `[block - 1, topk]` each, and the selector reads row `t` for step `t`: one block walks all of
//!    the steps, because step `t` needs what step `t - 1` picked. Every codebook index is checked
//!    against the vocabulary on the device, and an index past it is `SelectorIndexOutOfVocab` on
//!    this side rather than a read past a 127 MB codebook.
//!
//! ## `TF_FLASHNEXT_ATTN_SPLIT`: the attention split over its context, on tensor cores
//!
//! Set to `1`, and *only* `1` — unset, empty or any other text is today's code path, byte for byte —
//! the round launches `tf_fxd2_attn_split` + `tf_fxd2_attn_split_merge`
//! (`kernels/cuda/draft2_attn_split.cu`, its own image) instead of `tf_fxd2_attn_tile`. Unsetting the
//! variable is the whole revert: no branch, buffer or launch of the new path survives it.
//!
//! Why: the attention is the round's one stage that is *not* at the DRAM wall. Measured on this box,
//! 14 reps, medians: the five blocks cost 3.737 ms of a 15.3 ms round (~0.675 ms a layer) against a
//! 0.221 ms floor (5 x 8.00 MiB of K/V = 41.9 MB at 190 GB/s) — 11 GB/s, 16.9x above the floor, while
//! mlp runs at 197 GB/s, the head GEMM at 234 and qkv at 151. `tf_fxd2_attn_tile` launches one CTA a
//! KV head — 8 CTAs of 1024 threads on a 48-SM part, so at most 8 SMs and one CTA each — and walks the
//! 2048 positions serially with a scalar `LDG.E.U16` dot and a `warp_sum` in the dependency chain at
//! every one (SASS: 30 scalar loads, no vector load, no tensor-core instruction). Its bytes are
//! already minimal (each CTA reads its KV head once), so the loss is parallelism plus that chain; the
//! `TF_FLASHNEXT_ATTN_LEGACY` variant, a warp-per-(row, head) CTA, is 19x slower for exactly that
//! reason — more CTAs without splitting positions multiplies redundant reads.
//!
//! The new pair is the repo's own answer to the same shape, ported from the Qwen3.5 decode attention
//! (`tf_q35_attn_partial8` + `attn_rows8` + `tf_q35_attn_merge`, `qwen35_kv8.cu` / `qwen35.cu`), and
//! it is also `tf_block_attention`'s `Fold` (`block_attention.cu`) — DFlash's block attention over a
//! 128-wide head, one warp a query head, the block's rows in the m16 tile. The logical key space
//! `[0, ctx_len + block)` — the context's ring rows, then the block's own keys — is cut into chunks,
//! one CTA a (chunk, KV head), and each CTA leaves a chunk's running (max, sum) and unnormalised fp32
//! output that the merge rescales and sums. `attnSplitPlan` cuts 416 logical keys a split: 5 chunks x
//! 8 KV heads = 40 CTAs at the served shape, one wave of the 48 SMs, which is the 5 splits FA3's
//! `num_splits_heuristic` picks for this geometry. Expected 3.74 -> 0.35-0.70 ms, 3.0-3.4 ms of the
//! round; the parent's A/B is the measurement. Read that A/B through `TF_DRAFT2_TIME`'s stage medians
//! and this doc's own warning (§5): the `attn_i` window also holds the prefix's k/v projection — the
//! engine projects the prefix once a layer — so the stage moves by less than the attention's own cost,
//! and `draft-check --repeat 15`'s medians, not one round's, are what to compare.
//!
//! **Not bit-identical to `tf_fxd2_attn_tile`, and not meant to be.** The chunked merge reassociates a
//! row's softmax sum and output sum (a running max a chunk instead of one for the whole context) and
//! the products are tensor-core fp32 accumulates rather than the per-lane scalar `fmaf` chain, so the
//! bf16 output rows differ in their low bits — and this drafter's selector amplifies sub-bf16 noise.
//! Compare *acceptance length per slot over many prompts*, not proposal identity: the repo's own record
//! (`docs/design/flashnext-dflash2-gb10-optimisation-plan.md` §5) is that a 1.7e-7 relative-L2 shift in
//! one fused row moved proposals on 7 of 16 reps while acceptance held, and that acceptance length is
//! the only honest gate for a precision change — proposal identity is the gate for a refactor, which
//! this is not. `tf_fxd2_attn_tile` and `tf_fxd2_attn` remain bit-identical to each other and to
//! themselves, and `TF_FLASHNEXT_ATTN_LEGACY` still selects between them.
//!
//! ## `TF_FLASHNEXT_HEAD_FP8`: the head ranked through a block-FP8 `lm_head`, rescored in bf16
//!
//! Set to `1`, and *only* `1` — unset, empty or any other text is today's code path, byte for byte —
//! and with the artifact's directory named by the caller (`TF_FLASHNEXT_HEAD_FP8_DIR`, or
//! `draft-check --head-fp8 DIR`), a round ranks its seven rows through a weight-only FP8 copy of the
//! target's head instead of the bf16 one: `Lane.matmulF32` over `zig/src/cuda/fp8.zig`'s 128x128
//! block layout, then `tf_fxd2_rank_tile` + `tf_fxd2_rank_merge` (`kernels/cuda/draft2_head_fp8.cu`)
//! reduce the row to its `head_kcov` = 64 best ids, `tf_fxd2_rescore` scores those 64 against the
//! exact bf16 rows `Target.head` holds, and `tf_fxd2_rescore_top` takes the top 16 of the 448 exact
//! logits. Unsetting the variable is the whole revert: the fp8 table is never loaded, the bf16
//! `headw` is tiled at open as it always was, and no branch, buffer or launch of the new path
//! survives it.
//!
//! Why: the head is 45% of a 15.3 ms round — 6.84 ms for 7 rows x [248,320, 2,560] — and the GEMM
//! inside it (`glm_mm16_16`, 3,880 CTAs) is already at the DRAM wall (~186 GB/s of this box's ~234);
//! the waste is the top-k behind it, 1.39 ms at 5 GB/s, because `tf_fxd2_topf32` + `tf_fxd2_headmerge`
//! hand one lane a CTA a serial merge of 512 candidates. Halving the bytes read (1.27 GB -> 636 MB +
//! 39.7 MB of scales) and doing the select a thread an element is expected to take the stage to
//! ~3.4 ms + ~0.1 ms; the parent's A/B is the measurement, and `TF_DRAFT2_TIME`'s medians are what to
//! read it through (`draft-check --repeat 15`, not one round).
//!
//! **The rescore is exact, the rank is not.** Measured on 6,160 real head-input rows from the fp8-body
//! drafter, held-out chunks 6-7 (`tools/dflash2/quantize/fit_head.py`): the fp8 rank alone keeps the
//! bf16 top-16 inside its top-64 for 1.0000 of rows, but its own top-16 is only recall 0.9683 — so it
//! may only *nominate*. `tf_fxd2_rescore` then recomputes each id's logit from the bf16 rows in fp32
//! over the same 2,560 products, ascending K, one accumulator, and the top-16 is taken from those.
//! That score is not bit-identical to the bf16 GEMM's logit for the same id (the tensor core's 16-wide
//! k step has its own reduction tree; the difference is <= 1 ulp, ~1e-7 relative), and it never needs
//! to be: it only reorders 64 candidates, and teacher-forced acceptance over 880 positions with this
//! exact form was bit-identical to the bf16 head's (ledger §11).
//!
//! What this module deliberately is not: it keeps one stream and one weight precision at a time —
//! the checkpoint as published, its weight-only fp8 build, or its 4-bit (`affine4`) build, chosen
//! at load and fixed for the life of the drafter — and no snapshots, lanes or trees; its geometry
//! is exactly the served checkpoint's — five taps, hidden 2560, vocab 248,320, block 8. Any other
//! shape is refused at `open`, before a round can read the wrong rows.
//!
//! The caller owns the two things the drafter does not ship: the target's embedding table and its
//! LM head (`Target`). It also owns collapsing flashnext's four hyper-connection streams into one
//! 2560-wide row a tap, and gathering those rows into the prefix span a round reads: a round takes a
//! contiguous `[ctx_len, n_taps * hidden]` bf16 device buffer and never looks at how it was made
//! (see `tap_source`, `Round.ctx`).

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const draft2 = @import("cuda_draft2.zig");
const contract = @import("cuda_draft2_weights.zig");
const tap_ring = @import("cuda_tap_ring.zig");
const stage_dump = @import("cuda_draft2_stages.zig");
const window_graph = @import("cuda_window_graph.zig");

const DraftKey = struct {
    fuse_segs: u16,
    kv_segs: u16,
    moving: u64,

    fn segCount(lo: u64, hi: u64, cov_lo: u64, cov_end: u64, window: usize) u16 {
        var p = fuseFrom(lo, hi, cov_lo, cov_end);
        var segs: u16 = 0;
        while (p < hi) {
            const n: usize = @intCast(@min(@as(u64, ctx_chunk), hi - p));
            const slot: usize = @intCast(p % window);
            const head = @min(n, window - slot);
            segs += if (n > head) 2 else 1;
            p += n;
        }
        return segs;
    }

    fn init(st: *const State, r: Round, window: usize) DraftKey {
        const lo: u64 = r.position - r.ctx_len;
        const vals = [_]u64{
            st.scratch.ptr,
            r.ctx,
            r.position,
            r.ctx_len,
            r.anchor,
            st.fused_lo,
            st.fused_end,
            st.kv_lo,
            st.kv_end,
        };
        return .{
            .fuse_segs = segCount(lo, r.position, st.fused_lo, st.fused_end, window),
            .kv_segs = segCount(lo, r.position, st.kv_lo, st.kv_end, window),
            .moving = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(&vals)),
        };
    }
};

/// The drafter's config, as `cuda_draft2.zig` parsed and validated it.
pub const Config = draft2.Draft;

/// The one drafter this module drives: five taps, hidden 2560, the target's 248,320-token
/// vocabulary, and a block of 8 (row 0 the anchor, 7 proposals). Compared against the parsed
/// config at `open` so a checkpoint trained on another target is refused, not misread.
pub const n_taps = 5;
pub const hidden = @import("cuda_prompt_wt.zig").dims;
pub const vocab = 248_320;
pub const block = 8;

/// The largest block `cuda_draft2.zig` admits, which is the size of the per-round id staging.
const max_block = draft2.max_block;

/// Which flashnext row stands in for "the completed layer output" a tap reads: one flip, in
/// `cuda_tap_ring.zig`. This module never branches on it — the caller collapses the four
/// hyper-connection streams before it hands the rows over — so `tapsFrom` is the only place the
/// choice is read, and it is read to name the pointer, not to change any arithmetic.
pub const tap_source = tap_ring.TapSource.default;

/// The pointer a stream's tap rows must come from, for the three sources of `TapSource`. Null when
/// a batch keeps none of that source: the caller then has no taps to offer and must not draft.
pub fn tapsFrom(src: tap_ring.Source) ?u64 {
    return src.ptr(tap_source);
}

/// Rows of the prefix the k/v staging is sized for: a chunk of the context is copied out of the
/// fused ring, projected, rotated and put into the ring `ctx_chunk` rows at a time, so a state costs
/// one chunk's scratch rather than one window's. Every step of it is per row, so a chunk boundary
/// changes no byte.
pub const ctx_chunk = 64;

/// The vocabulary head's tile: the entries of the target's vocabulary one CTA scores in the head's
/// first pass.
///
/// The head is the round's one bandwidth-bound stage — 248,320 rows of 2,560 bf16 is 1.27 GB read a
/// round — and one CTA a row is seven CTAs for the whole card, so the stage ran at whatever seven of
/// twenty SMs can keep in flight (93 ms, against 5-15 ms of the bytes at a full grid). Tiling the
/// vocabulary turns the scan into `tiles * rows` CTAs (1,701 at the served shape, 5 MiB of `lm_head`
/// each) and costs one partial top-k a tile that the second pass merges.
pub const head_tile = 8192;

/// The head's first pass's CTAs a row: the tiles that cover the vocabulary, the last one fewer
/// entries.
pub fn headTiles(c: Config) usize {
    return (c.vocab + head_tile - 1) / head_tile;
}

/// The candidates the quantised head ranks a row down to before it rescores them in bf16
/// (`TF_FLASHNEXT_HEAD_FP8=1`). 64 is the width the fidelity measurement was taken at: on 6,160 real
/// head-input rows the fp8 head's top-64 contained the bf16 head's top-16 for 1.0000 of them (its own
/// top-16 only for 0.9683), so it is the smallest width with no measured loss, and `rescore` re-scores
/// exactly `kcov` ids a row against the exact bf16 rows.
pub const head_kcov: usize = 64;

/// `tf_fxd2_rank_merge`'s slot count: the smallest power of two at least `tiles * kcov`, because the
/// merge is a bitonic sort and the kernel takes the padded width as an argument. 1,984 at the served
/// shape (31 tiles x 64), so 2,048 — 16 KiB of shared, the padding sorting last.
pub fn headSlots(c: Config) usize {
    var n: usize = 1;
    while (n < headTiles(c) * head_kcov) n <<= 1;
    return n;
}

/// The quantised head's per-round staging, byte for byte: the rank's spill, the surviving ids and
/// their exact scores. All three are 256-byte aligned by `placeHead`; `headStageBytes` is the total.
pub const HeadStage = struct {
    /// `[tiles, rows, kcov]` packed `{fp8 logit, id}` rank keys — `tf_fxd2_rank_tile`'s output and
    /// `tf_fxd2_rank_merge`'s input: a tile-major list of `kcov` a (tile, row).
    part: u64,
    /// `[rows, kcov]` u32: the row's surviving ids, descending by fp8 logit.
    ids: u64,
    /// `[rows, kcov]` f32: the same ids' exact bf16 logits, `tf_fxd2_rescore`'s output.
    resc: u64,
};

/// The staging's offsets; with `out`, the three tables' addresses from `base`. Sized for the widest
/// block a round can offer — `c.block - 1` rows, as `cand`/`unary` are — so a stage loaded once fits
/// a round of any size.
pub fn placeHead(c: Config, base: u64, out: ?*HeadStage) !usize {
    const R = c.block - 1;
    const sizes = .{
        .{ "part", try bytes(.{ headTiles(c), R, head_kcov, 8 }) },
        .{ "ids", try bytes(.{ R, head_kcov, 4 }) },
        .{ "resc", try bytes(.{ R, head_kcov, 4 }) },
    };
    var total: usize = 0;
    inline for (sizes) |s| {
        const at = (total + 255) & ~@as(usize, 255);
        total = try std.math.add(usize, at, s[1]);
        if (out) |b| @field(b, s[0]) = base + at;
    }
    return total;
}

/// The quantised head's staging, `placeHead(c, 0, null)`: 112 KiB at the served shape (111 KiB of rank
/// spill, 1.75 KiB each of ids and scores), against the 1.27 GB bf16 table the flag stops tiling.
pub fn headStageBytes(c: Config) !usize {
    return placeHead(c, 0, null);
}

/// The chunks the split attention cuts a row's context into at most — the stride of its `PM`, `PL` and
/// `PO` partials, and `NCH` in `kernels/cuda/draft2_attn_split.cu`, which a test pins against this
/// number and that one's text. Eight is past what a 48-SM part wants anyway: 8 chunks x 8 KV heads is
/// 64 CTAs, more than one wave.
pub const attn_split_max: usize = 8;

/// The logical keys one split streams — the context's ring rows plus the block's own `block` keys. 416
/// is the measured shape of a wave on this box rather than a round number: at the served geometry
/// (2,048-row window, 8 KV heads) it cuts 2,056 keys into 5 chunks, i.e. 40 CTAs of ~208 KB of K/V
/// each, which is one wave of the 48 SMs and the 5 splits FA3's `num_splits_heuristic` also picks.
/// Smaller chunks buy no more parallelism (the CTAs are already one a SM) and pay more partials; larger
/// ones leave SMs idle.
pub const attn_split_keys: usize = 416;

/// `tf_fxd2_attn_split`'s dynamic shared: two double-buffered tiles of 32 keys x 128 dims bf16, keys
/// then values (2 stages x 2 arrays x 32 x 16 uint4).
pub const attn_split_smem: u32 = 4 * 32 * 16 * 16;

/// One context's split: `nch` chunks of `ck` logical keys, `nch * ck >= keys`.
pub const Split = struct { nch: usize, ck: usize };

/// How a context of `keys` logical keys is cut: ceil(keys / attn_split_keys) chunks, clamped to
/// `attn_split_max`, with the chunk rounded up to a whole 32-key tile so a split is never a partial
/// tile — and the chunk count recomputed from it, which can only come out lower (a 2,056-key context
/// asks for 5 chunks of 412, gets 416, and stays 5).
pub fn attnSplitPlan(keys: usize) Split {
    if (keys == 0) return .{ .nch = 1, .ck = 32 };
    const want = @min(attn_split_max, @max(@as(usize, 1), (keys + attn_split_keys - 1) / attn_split_keys));
    const ck = (((keys + want - 1) / want) + 31) / 32 * 32;
    return .{ .nch = @min(attn_split_max, (keys + ck - 1) / ck), .ck = ck };
}

/// glm_mm16_16's dynamic shared: three stages of 16 rows of x and a 64-column weight tile.
fn m16Shared() u32 {
    return 3 * (16 * 128 + 8 * 32 * 8 * 4 + 128);
}

/// `glm_fuse_dot`'s dynamic shared: a K segment of the CTA's 64 weight columns, k-major, 66 halves
/// a row so a warp's 32 columns do not collide in one bank.
const fuse_dot_shared: u32 = 256 * 66 * 2;

/// One round's inputs: a block of `block` rows to draft, and the prefix it cross-attends to.
pub const Round = struct {
    /// `[ctx_len, n_taps * hidden]` bf16 on the device: the fused tap rows of the positions
    /// `position - ctx_len .. position - 1`, taps in the config's `target_layer_ids` order (a tap's
    /// row is the `hidden`-wide slice at `k * hidden`). That is the prefix — everything the target
    /// had already computed when it proposed the block — and it is what the layers' cross-attention
    /// reads; the block's own rows start from `Target.embed`. Collapsing flashnext's four streams
    /// into one row, and gathering the span out of a ring, is not this module's job.
    ctx: u64,
    /// Rows in `ctx`. Zero is a round with an empty prefix (a block at position 0), and `ctx` is then
    /// unread. At most the drafter's window: the keys land in a `window + 16` row ring.
    ctx_len: usize,
    /// The token at row 0: the target's last verified or sampled one.
    anchor: u32,
    /// The anchor's position. The block's rows sit at `position .. position + block`.
    position: u64,
};

/// A stream's drafter state: five layers' key and value rings, the prefix's fused rows, and the
/// block's scratch.
///
/// The k/v ring holds the prefix's projected keys and values, position-addressed and trusted only
/// across the span `[kv_lo, kv_end)`: a row is a function of its own position's fused row alone,
/// so a round projects only the positions the span does not cover and reuses the rest — which is
/// what makes a gap (a round whose prefix starts past the previous round's block) a refusal rather
/// than a stale read, and a rewind (`fusedReset`) a full re-projection.
///
/// The fused ring is the exception and carries by design: a fused row is a function of its own
/// position's taps and the same for every layer, so it outlives the round that paid for it
/// (`fusePrefix`). Its span is `[fused_lo, fused_end)`, and it is trusted no further than that: a
/// caller that re-uses positions must say so (`Draft.invalidate`).
///
/// One round at a time per state: the scratch is reused by the next round, and a round ends by
/// synchronising to read its proposals back.
pub const State = struct {
    /// `layers * 2 * ringRows * kvWidth` bf16: layer i's keys at `ringK(i)`, then its values.
    ring: cuda.DeviceBuffer,
    /// `window * hidden` bf16: the prefix's fused context rows, a position's at slot
    /// `position % window`. Sized by the window because that is the most positions a round reads.
    fused: cuda.DeviceBuffer,
    /// The block's rows and the head's candidates (`Bufs`).
    scratch: cuda.DeviceBuffer,
    /// The position after the last row written; 0 until the first round.
    end: u64 = 0,
    /// The first position `fused` does not hold, and the first one it does: the fused rows are
    /// `[fused_lo, fused_end)`, each at its own slot. A round fuses `fused_end .. hi` and reads
    /// what it needs of `lo .. fused_end`.
    fused_end: u64 = 0,
    fused_lo: u64 = 0,
    /// The positions whose projected keys and values the ring holds, for every layer:
    /// `[kv_lo, kv_end)`, each at its own slot. A round projects `reuseFrom(lo, hi, kv_lo, kv_end)
    /// .. hi` and then vouches for the whole prefix; `fusedReset` clears the span with the fusion's.
    kv_end: u64 = 0,
    kv_lo: u64 = 0,

    const Self = @This();

    pub fn deinit(s: *Self) void {
        s.ring.free();
        s.fused.free();
        s.scratch.free();
    }

    /// Forget the fused rows and the projected keys and values: both spans are empty, so the next
    /// round fuses and projects every position it reads, and no slot is trusted on the strength of
    /// an earlier round's write.
    pub fn fusedReset(s: *Self) void {
        s.fused_lo = 0;
        s.fused_end = 0;
        s.kv_lo = 0;
        s.kv_end = 0;
    }

    /// A caller's position drop: the stream's positions moved, so nothing this state holds at a
    /// position may be trusted — the fused span, the projected span and the block-end watermark all
    /// go. `draft`'s `DraftContextGap` guard is exactly this watermark, and it must move with the
    /// spans it guards: clearing `end` alone would leave rows fused for a stream's *other* tokens
    /// trusted at the same positions, and clearing the spans alone would refuse every round after a
    /// genuine skip with a gap the ring no longer has (`cuda_drafter2.zig`'s `round` calls this where
    /// it sees one).
    pub fn invalidate(s: *Self) void {
        s.end = 0;
        s.fusedReset();
    }
};

/// Where a round's rows are in `State.scratch`; every offset is 256-byte aligned.
pub const Bufs = struct {
    /// The context fuse's matmul output, `[ctx_stage, hidden]` bf16: `rows` fp32 accumulations
    /// rounded once, which is exactly the fp32 plane the fused kernel normed in place. The norm
    /// reads a chunk here and writes the ring, so a chunk that wraps still costs one weight pass.
    fus: u64,
    /// The block's token ids, u32: the anchor then `block - 1` mask tokens.
    ids: u64,
    /// The context chunk being read out of the fused ring, `[ctx_stage, hidden]` bf16 (`ctx_stage`
    /// is `ctx_chunk`).
    ctx: u64,
    /// The running hidden state and the post-attention row.
    h: u64,
    h2: u64,
    /// A sublayer's normed input, and the convolution's input-side output.
    x: u64,
    xin: u64,
    /// The dynamic-kernel projection's rows, `[block, 2 * conv_kernel * groups]` bf16.
    dyn: u64,
    /// The queries before and after their norm and rotation.
    qraw: u64,
    q: u64,
    /// The block's keys before rotation, and after it.
    kraw: u64,
    kb: u64,
    /// The block's values.
    vb: u64,
    /// A context chunk's keys before and after their norm and rotation, and its values: `ctx_stage`
    /// rows each, the prefix the layers cross-attend to before it goes into the ring.
    kcr: u64,
    kc: u64,
    vc: u64,
    /// The attention's output rows, and the sublayer output the output-side conv wraps.
    att: u64,
    o: u64,
    /// The MLP's gate, up and SwiGLU rows.
    gate: u64,
    up: u64,
    act: u64,
    /// The final norm's rows: the ones the head and the selector read (`block - 1` of them).
    hn: u64,
    /// The head's top-k: token ids (u32) and their fp32 logits, `[block - 1, topk]` each — one
    /// table for the round, which the selector reads by (step, lane) and by nothing else.
    cand: u64,
    unary: u64,
    /// The tensor-core head's fp32 logits, `[block - 1, vocab]`, the slice top-k reads: the matmul's
    /// whole-vocabulary output lands here before `tf_fxd2_topf32` trims it a row's tile.
    lg: u64,
    /// The proposals the selector walked, `[block - 1]` u32.
    prop: u64,
    /// The selector's one fault record (`Fault`), cleared before a round and written by the kernel
    /// only if a codebook index is at or past the vocabulary.
    err: u64,
    /// The affine4 arm's group sums: `[rows, k / 64]` fp32, for the widest input width any of the
    /// seven projections reads (`sumsWidth`) and a context chunk's rows at most. One buffer, reused
    /// projection by projection: a projection's sums are consumed by the decode queued after them on
    /// this stream, so nothing reads the previous projection's.
    sums: u64,
    /// The head's first pass's candidates, `[tiles, block - 1, topk]` of `Fxd2Cand` (`{f32 logit,
    /// u32 id}`): tile `t` of row `r` at `(t * rows + r) * topk`, so a tile CTA writes one
    /// contiguous list and the merge pass reads its row strided. Written whole before the second
    /// pass reads a slot, so it needs no clearing between rounds.
    part: u64,
    /// The split attention's per-chunk partials (`TF_FLASHNEXT_ATTN_SPLIT`): a running max and sum a
    /// (block row, head, chunk) and the chunk's unnormalised fp32 output, `[NCH, block * heads]` and
    /// `[NCH, block * heads, head_dim]` floats. `attn_split_max * block * heads * (8 + 512)` bytes at
    /// the served shape — 1,064,960 B, 1.02 MiB — and a round that never sets the flag reads none of it.
    attn_pm: u64,
    attn_pl: u64,
    attn_po: u64,
};

/// The widest block batch the forward takes at once: `S * block` rows must fit one `ctx_chunk`, the
/// row count every chunked launch is sized for, so eight blocks is the ceiling.
pub const max_batch: usize = 8;

/// `TF_FLASHNEXT_DRAFT_BATCH=1`: one `hold` call drafts its lanes as one batch. Read per call, so
/// one binary serves both arms of the A/B. Like the other lenient switches, only `1` turns it on.
pub fn batchFromEnv() bool {
    const v = std.c.getenv("TF_FLASHNEXT_DRAFT_BATCH") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// A round of `S` blocks: `place`'s layout `S` blocks deep, block-major. A row-wise stage — the fuse,
/// the block's embedding, the seven projections a layer, the silu-mul, the head's rank — writes
/// `S * block` rows in one launch, so its weight streams once for the whole batch instead of once a
/// block. A stage that is not row-wise gets block `b`'s slice through `view`: the dynamic convolutions
/// are causal inside their own launch's row range, the rotation is per row at its own position, the
/// block attention reads its own ring, and the selector's walk is serial in the step. Those stay one
/// launch a block.
pub const BatchBufs = struct {
    /// One fuse pass: `ctx_chunk` tap rows in, `ctx_chunk` fused rows out, in pass order. A pass takes
    /// whatever each block still needs up to the chunk, so the rows are not in block order.
    tap: u64,
    fus: u64,
    /// The batch's ids: each block's anchor then its `block - 1` masks.
    ids: u64,
    /// The per-block prefix staging, `ctx_chunk` rows each.
    ctx: u64,
    kcr: u64,
    kc: u64,
    vc: u64,
    h: u64,
    h2: u64,
    x: u64,
    xin: u64,
    dyn: u64,
    qraw: u64,
    q: u64,
    kraw: u64,
    kb: u64,
    vb: u64,
    att: u64,
    o: u64,
    gate: u64,
    up: u64,
    act: u64,
    hn: u64,
    cand: u64,
    unary: u64,
    prop: u64,
    /// One `Fault` record a block: the batch's blocks can fault independently.
    err: u64,
    sums: u64,
    part: u64,
    lg: u64,
    attn_pm: u64,
    attn_pl: u64,
    attn_po: u64,
    /// The quantised head's staging for `S * (block - 1)` rows: `placeHead` at the batch width.
    hpart: u64,
    hids: u64,
    hresc: u64,

    const Self = @This();

    /// Block `blk`'s slice, spelled as a one-block `Bufs`, so the block-scoped launches take exactly
    /// the argument lists they always took. The group sums are shared: one projection's sums are
    /// consumed by the decode queued after them on this stream.
    pub fn view(bb: *const Self, c: Config, blk: usize) Bufs {
        const B = c.block;
        const R = B - 1;
        const row = c.hidden * 2;
        const qrow = c.qWidth() * 2;
        const kvrow = c.kvWidth() * 2;
        const irow = c.intermediate * 2;
        return .{
            .fus = bb.fus,
            .ids = bb.ids + blk * B * 4,
            .ctx = bb.ctx + blk * ctx_chunk * row,
            .h = bb.h + blk * B * row,
            .h2 = bb.h2 + blk * B * row,
            .x = bb.x + blk * B * row,
            .xin = bb.xin + blk * B * row,
            .dyn = bb.dyn + blk * B * c.dynamic() * 2,
            .qraw = bb.qraw + blk * B * qrow,
            .q = bb.q + blk * B * qrow,
            .kraw = bb.kraw + blk * B * kvrow,
            .kb = bb.kb + blk * B * kvrow,
            .vb = bb.vb + blk * B * kvrow,
            .kcr = bb.kcr + blk * ctx_chunk * kvrow,
            .kc = bb.kc + blk * ctx_chunk * kvrow,
            .vc = bb.vc + blk * ctx_chunk * kvrow,
            .att = bb.att + blk * B * qrow,
            .o = bb.o + blk * B * row,
            .gate = bb.gate + blk * B * irow,
            .up = bb.up + blk * B * irow,
            .act = bb.act + blk * B * irow,
            .hn = bb.hn + blk * R * row,
            .cand = bb.cand + blk * R * c.topk * 4,
            .unary = bb.unary + blk * R * c.topk * 4,
            .prop = bb.prop + blk * R * 4,
            .err = bb.err + blk * 16,
            .sums = bb.sums,
            .part = bb.part + blk * R * c.topk * 8 * headTiles(c),
            .lg = bb.lg + blk * R * c.vocab * 4,
            .attn_pm = bb.attn_pm + blk * attn_split_max * B * c.heads * 4,
            .attn_pl = bb.attn_pl + blk * attn_split_max * B * c.heads * 4,
            .attn_po = bb.attn_po + blk * attn_split_max * B * c.heads * c.head_dim * 4,
        };
    }
};

/// The batch's layout, `S` blocks deep. Sizes are `place`'s with `block` replaced by `S * block`, the
/// head's tables by `S * (block - 1)`, and the per-block staging by `S * ctx_chunk`.
pub fn placeBatch(c: Config, base: u64, S: usize, out: ?*BatchBufs) !usize {
    const B = c.block;
    const R = B - 1;
    const dyn = c.dynamic();
    const rows = S * B;
    const hrows = S * R;
    const sizes = .{
        .{ "tap", try bytes(.{ ctx_chunk, c.n_taps, c.hidden, 2 }) },
        .{ "fus", try bytes(.{ ctx_chunk, c.hidden, 2 }) },
        .{ "ids", try bytes(.{ rows, 4 }) },
        .{ "ctx", try bytes(.{ S, ctx_chunk, c.hidden, 2 }) },
        .{ "h", try bytes(.{ rows, c.hidden, 2 }) },
        .{ "h2", try bytes(.{ rows, c.hidden, 2 }) },
        .{ "x", try bytes(.{ rows, c.hidden, 2 }) },
        .{ "xin", try bytes(.{ rows, c.hidden, 2 }) },
        .{ "dyn", try bytes(.{ rows, dyn, 2 }) },
        .{ "qraw", try bytes(.{ rows, c.qWidth(), 2 }) },
        .{ "q", try bytes(.{ rows, c.qWidth(), 2 }) },
        .{ "kraw", try bytes(.{ rows, c.kvWidth(), 2 }) },
        .{ "kb", try bytes(.{ rows, c.kvWidth(), 2 }) },
        .{ "vb", try bytes(.{ rows, c.kvWidth(), 2 }) },
        .{ "kcr", try bytes(.{ S, ctx_chunk, c.kvWidth(), 2 }) },
        .{ "kc", try bytes(.{ S, ctx_chunk, c.kvWidth(), 2 }) },
        .{ "vc", try bytes(.{ S, ctx_chunk, c.kvWidth(), 2 }) },
        .{ "att", try bytes(.{ rows, c.qWidth(), 2 }) },
        .{ "o", try bytes(.{ rows, c.hidden, 2 }) },
        .{ "gate", try bytes(.{ rows, c.intermediate, 2 }) },
        .{ "up", try bytes(.{ rows, c.intermediate, 2 }) },
        .{ "act", try bytes(.{ rows, c.intermediate, 2 }) },
        .{ "hn", try bytes(.{ hrows, c.hidden, 2 }) },
        .{ "cand", try bytes(.{ hrows, c.topk, 4 }) },
        .{ "unary", try bytes(.{ hrows, c.topk, 4 }) },
        .{ "prop", try bytes(.{ hrows, 4 }) },
        .{ "err", try bytes(.{ S, 4, 4 }) },
        .{ "sums", try bytes(.{ @max(rows, ctx_chunk), sumsWidth(c) / 64, 4 }) },
        .{ "part", try bytes(.{ headTiles(c), hrows, c.topk, 8 }) },
        .{ "lg", try bytes(.{ hrows, c.vocab, 4 }) },
        .{ "attn_pm", try bytes(.{ S, attn_split_max, B, c.heads, 4 }) },
        .{ "attn_pl", try bytes(.{ S, attn_split_max, B, c.heads, 4 }) },
        .{ "attn_po", try bytes(.{ S, attn_split_max, B, c.heads, c.head_dim, 4 }) },
        // the quantised head's staging at the batch width: `placeHead` sized for `hrows`
        .{ "hpart", try bytes(.{ headTiles(c), hrows, head_kcov, 8 }) },
        .{ "hids", try bytes(.{ hrows, head_kcov, 4 }) },
        .{ "hresc", try bytes(.{ hrows, head_kcov, 4 }) },
    };
    var total: usize = 0;
    inline for (sizes) |sz| {
        const at = (total + 255) & ~@as(usize, 255);
        total = try std.math.add(usize, at, sz[1]);
        if (out) |b| @field(b, sz[0]) = base + at;
    }
    return total;
}

/// The proposal `tf_fxd2_select` writes instead of a token when it refuses a codebook index: no
/// vocabulary holds this id, so a caller that only reads the proposals still cannot accept one.
pub const bad_proposal: u32 = 0xFFFF_FFFF;

/// `tf_fxd2_select`'s fault record, as the kernel writes `ERR`: `{ flag, kind, position, index }`.
/// `kind` names the codebook the rejected index was about to index; `position` is the block step
/// that hit it, which is the proposal slot (`position + 1` of the round's absolute positions) the
/// walk was filling.
pub const Fault = extern struct {
    flag: u32 = 0,
    kind: u32 = 0,
    position: u32 = 0,
    index: u32 = 0,

    /// The kernel's `FXD2_KIND_*`, spelled for a log line: which codebook the index was for.
    pub fn codebook(f: Fault) []const u8 {
        return switch (f.kind) {
            1 => "successor_codebook",
            2 => "predecessor_codebook",
            else => "codebook",
        };
    }
};

/// Where a round's internals go when a caller asks for them (`TF_FLASHNEXT_DRAFT_DEBUG`, written by
/// `cuda_draft2_check.zig`): two device spans the **caller owns and sizes**, which a round fills with
/// device-to-device copies on its own stream. Null — the default — and a round branches twice and
/// copies nothing, so a serving round pays nothing for the format existing.
///
/// The copies are the round's own bytes, not a second computation: `ctx` is `tf_fxd2_fuse`'s output
/// as the context attention reads it, and `layers` is the block hidden state the next sublayer reads.
/// That is what lets `tools/dflash2/analysis/draft_compare.py` put a finger on one stage instead of on the
/// mean advance.
pub const Debug = struct {
    /// `[ctx_rows, hidden]` bf16: the fused prefix rows of the round, `ctx_rows >= ctx_len`. Written
    /// from layer 0's pass over the prefix, out of the round's fused ring: the fusion is row-wise
    /// and a row's bytes are its position's, so every layer reads these same bytes.
    ctx: u64 = 0,
    /// Rows `ctx` holds: a round whose context outruns it is refused rather than allowed to write
    /// past the caller's buffer.
    ctx_rows: usize = 0,
    /// `[layers + 1, block, hidden]` bf16: the block's input rows at row 0, then its hidden after each
    /// of the `layers` layers.
    layers: u64 = 0,
};

/// The weight precision a round runs: the checkpoint as published, a weight-only fp8 build whose
/// seven decoder-linear groups a projection at a time carry e4m3 codes and fp32 block scales
/// (`cuda/fp8.zig`), or a 4-bit build whose same seven groups carry MLX affine-4 codes with a bf16
/// scale and bias a 64-value group (`cuda/qlinear.zig`'s `Affine4`). Selected by the caller —
/// `open`'s `want` — and resolved to the checkpoint's own contents when the caller says nothing
/// (`null`), which is also where a disagreement is refused.
pub const Precision = enum {
    bf16,
    fp8,
    /// 4-bit MLX affine codes, four a weight over a 64-value group: the arm the `affine4/` manifest
    /// names, and the only one whose tensors cannot say so themselves (the bf16 rows stay beside it).
    affine4,

    pub fn name(p: Precision) []const u8 {
        return switch (p) {
            .bf16 => "bf16",
            .fp8 => "fp8",
            .affine4 => "affine4",
        };
    }

    /// `--drafter-precision`'s spellings; null for anything else.
    pub fn parse(s: []const u8) ?Precision {
        inline for (.{ Precision.bf16, Precision.fp8, Precision.affine4 }) |p| if (std.mem.eql(u8, s, p.name())) return p;
        return null;
    }
};

/// One quantized projection on the device: `npad * k` e4m3 codes in `cuda/fp8.zig`'s fragment
/// order, then `npad * (k / 64)` fp32 scale tiles, both out of the weights' one arena.
pub const Q = struct {
    codes: u64,
    scales: u64,
    n: u32,
    k: u32,
    npad: u32,

    pub fn weight(q: Q) cuda.qmmf.Weight {
        return .{ .mode = .fp8g, .codes = q.codes, .scales = q.scales, .n = q.n, .k = q.k, .npad = q.npad };
    }
};

/// A projection the round multiplies by: bf16 rows as published, its block-FP8 packing, or its
/// 4-bit tiles (`cuda/qlinear.zig`'s `Affine4`: words, scales and biases, output rows padded to
/// 128). The union is the dispatch — a bf16 checkpoint binds every `bf16` field and reaches the
/// same kernels it always did, byte for byte.
pub const Lin = union(Precision) { bf16: u64, fp8: Q, affine4: cuda.qlinear.Affine4 };

/// The drafter's weights, one arena, bound by `cuda_draft2_weights.zig`'s names and shapes.
pub const Weights = struct {
    arena: cuda.DeviceBuffer,
    at: usize = 0,
    /// The tap fusion: `[hidden, n_taps * hidden]`.
    fc: u64,
    hidden_norm: u64,
    /// The final norm, before the head.
    norm: u64,
    /// The selector's rank projection, `[rank, hidden]`, and its two codebooks, `[vocab, rank]`.
    hidden_proj: u64,
    pred: u64,
    succ: u64,
    layers: []Layer,

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        w.arena.free();
        if (w.layers.len > 0) gpa.free(w.layers);
        w.* = undefined;
    }

    /// Reserve `len` bytes at the next 256-byte boundary and return the arena offset.
    fn book(w: *Weights, len: usize) !usize {
        const at = (w.at + 255) & ~@as(usize, 255);
        if (at + len > w.arena.len) return error.ArenaExhausted;
        w.at = at + len;
        return at;
    }

    fn take(w: *Weights, ck: *core.Checkpoint, name: []const u8, shape: []const usize) !u64 {
        const t = try ck.expect(name, .bf16, shape);
        const at = try w.book(t.bytes.len);
        try w.arena.upload(at, t.bytes);
        return w.arena.ptr + at;
    }

    /// A block-FP8 projection: `[n, k]` e4m3 codes and its `[blocks(n), blocks(k)]` scales, repacked
    /// on the host into the kernel's fragment and tile orders (`cuda/fp8.zig`), then booked like any
    /// other tensor. The checkpoint's names are the contract's; a build that spells them under
    /// `model.` is read too, because that is how an export writes them.
    fn takeFp8(w: *Weights, gpa: std.mem.Allocator, ck: *core.Checkpoint, name: []const u8, n: usize, k: usize) !Q {
        var p = try packFp8(gpa, ck, name, n, k);
        defer p.deinit(gpa);
        const cat = try w.book(p.codes.len);
        try w.arena.upload(cat, p.codes);
        const sat = try w.book(std.mem.sliceAsBytes(p.scales).len);
        try w.arena.upload(sat, std.mem.sliceAsBytes(p.scales));
        return .{
            .codes = w.arena.ptr + cat,
            .scales = w.arena.ptr + sat,
            .n = @intCast(n),
            .k = @intCast(k),
            .npad = @intCast(p.npad),
        };
    }
};

/// `name`'s tensor, or the same name under the `model.` prefix an export writes it with; `dtype`
/// null accepts any scale dtype (`core.quant.fp8.widen` converts f32/bf16/f16).
fn expectNamed(ck: *core.Checkpoint, name: []const u8, dtype: ?core.checkpoint.DType, shape: []const usize) !core.checkpoint.Tensor {
    var buf: [96]u8 = undefined;
    const full = if (ck.has(name))
        name
    else if (ck.has(try std.fmt.bufPrint(&buf, "model.{s}", .{name})))
        try std.fmt.bufPrint(&buf, "model.{s}", .{name})
    else {
        std.log.err("fp8 drafter has no tensor {s}", .{name});
        return error.MissingTensor;
    };
    const t = try ck.get(full);
    const dtype_ok = if (dtype) |d| t.dtype == d else t.dtype == .f32 or t.dtype == .bf16 or t.dtype == .f16;
    if (!dtype_ok or t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) {
        std.log.err("{s}: {t} {any}, expected {any} {any}", .{ full, t.dtype, t.shape[0..t.rank], dtype, shape });
        return error.UnexpectedTensor;
    }
    return t;
}

/// One tensor's block-FP8 form, host-side, as `cuda/qmmf.zig`'s `fp8g` kernel reads it: the codes
/// repacked by `cuda/fp8.zig` into `npad * k` bytes, and the scales widened to fp32 and rearranged
/// into `npad * k / group` tiles. The one packer both the body's projections (`takeFp8`) and the
/// head's table (`HeadFp8.load`) go through, so their byte layouts cannot drift apart.
const Packed = struct {
    codes: []u8,
    scales: []f32,
    npad: usize,

    fn deinit(p: *Packed, gpa: std.mem.Allocator) void {
        gpa.free(p.codes);
        gpa.free(p.scales);
    }
};

fn packFp8(gpa: std.mem.Allocator, ck: *core.Checkpoint, name: []const u8, n: usize, k: usize) !Packed {
    const codes = try expectNamed(ck, name, .f8_e4m3, &.{ n, k });
    var name_buf: [96]u8 = undefined;
    const scale_name = try std.fmt.bufPrint(&name_buf, "{s}_scale_inv", .{name});
    const scales = try expectNamed(ck, scale_name, null, &.{ (n + 127) / 128, (k + 127) / 128 });
    const npad = cuda.fp8.padded(n);
    const host = try gpa.alloc(u8, npad * k);
    errdefer gpa.free(host);
    cuda.fp8.packCodes(host, codes.bytes, n, k);
    const inv = try gpa.alloc(f32, scales.numel());
    defer gpa.free(inv);
    try core.quant.fp8.widen(scales, inv, false);
    const tiles = try gpa.alloc(f32, npad * (k / cuda.qmmf.group));
    errdefer gpa.free(tiles);
    cuda.fp8.packScales(tiles, inv, n, k);
    return .{ .codes = host, .scales = tiles, .npad = npad };
}

/// `packFp8` out of an artifact directory of its own. The exporter (`tools/dflash2/quantize/fit_head.py`)
/// writes one file, `head.fp8.safetensors`, beside its `manifest.json` — not the `model*.safetensors`
/// shards `openModel` looks for — so that name is opened when it exists, and a directory that *is* a
/// checkpoint (an artifact re-saved as one) falls back to `openModel`. A directory with neither is
/// `error.FileNotFound` from the checkpoint layer, not a silent bf16 fallback.
fn packFp8Artifact(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, n: usize, k: usize) !Packed {
    const file = "head.fp8.safetensors";
    const path = try std.fs.path.join(gpa, &.{ dir, file });
    defer gpa.free(path);
    var ck: core.Checkpoint = if (std.Io.Dir.cwd().access(io, path, .{})) |_| blk: {
        var c: core.Checkpoint = .{ .gpa = gpa, .io = io };
        c.add(dir, file) catch |e| {
            c.close();
            return e;
        };
        break :blk c;
    } else |_| try core.Checkpoint.openModel(gpa, io, dir);
    defer core.checkpoint.cache.close(&ck);
    return packFp8(gpa, &ck, name, n, k);
}

/// One layer's tensors, in `cuda_draft2_weights.layerTensor`'s order.
pub const Layer = struct {
    input_norm: u64,
    post_norm: u64,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    q_norm: u64,
    k_norm: u64,
    gate: Lin,
    up: Lin,
    down: Lin,
    /// The two-tap dynamic convolution's base kernel `[2, 2, hidden]` and its projection
    /// `[2 * 2 * groups, hidden]`, input side then output side.
    attn_base: u64,
    attn_conv: u64,
    mlp_base: u64,
    mlp_conv: u64,
};

pub const HeadA4 = struct {
    w: u64,
    s: u64,
    b: u64,
};

/// The target's two tensors the drafter reads but does not ship.
pub const Target = struct {
    /// The embedding table, `[vocab, hidden]` bf16, row-major: a round's `block` rows start from it.
    embed: u64,
    /// The LM head, `[vocab, hidden]` bf16, row-major: the drafter's head IS this one, and
    /// `tf_fxd2_headtile` reads it a row at a time. Note that the engine's resident head is the same
    /// tensor repacked into matrix-core tiles (`cuda/qmmf.zig`), which none of this module's kernels
    /// can address: a serving caller has to hand over rows, not tiles (see `cuda_draft2_check.zig`).
    ///
    /// It stays required under `TF_FLASHNEXT_HEAD_FP8=1`: the flag only moves the *rank* onto the
    /// quantised table, and the rescore reads these exact rows for the ids that rank nominated.
    head: u64,
    /// Optional group-32 affine4 LM head (`e.head_q` in `qmm.pack` layout), used when `head == 0`.
    head_a4: ?HeadA4 = null,
    /// The quantised head's directory — the artifact `tools/dflash2/quantize/fit_head.py` writes, a
    /// `head.fp8.safetensors` holding `lm_head.weight` (F8_E4M3) and its 128x128 `_scale_inv` — or
    /// null for the bf16 head. This names the path only; the arm is taken when
    /// `TF_FLASHNEXT_HEAD_FP8=1` is *also* set, and either one without the other is refused at `open`
    /// (`headFp8Choice`). `draft-check --head-fp8 DIR` passes the flag's value here.
    head_fp8: ?[]const u8 = null,
};

/// `TF_FLASHNEXT_HEAD_FP8=1`, and *only* `1`: any other text is off, so a typo or a stale `true`
/// takes the shipped path rather than an experiment's. An empty variable reads as unset too, so a
/// stray `export VAR=` in a shell cannot turn the arm on. Both this and the directory below are
/// lenient switches like `TF_FLASHNEXT_ATTN_SPLIT`, whose reader sits where the round is.
pub fn headFp8Flag() ?[]const u8 {
    const p = std.c.getenv("TF_FLASHNEXT_HEAD_FP8") orelse return null;
    const t = std.mem.span(p);
    return if (t.len == 0) null else t;
}

/// `TF_FLASHNEXT_HEAD_FP8_DIR`'s text, or null: where the serving engine's quantised head lives. Only
/// the path — whether the arm is taken is `headFp8Choice`'s, so a directory in the environment with
/// the flag unset is refused rather than ignored.
pub fn headFp8DirFromEnv() ?[]const u8 {
    const p = std.c.getenv("TF_FLASHNEXT_HEAD_FP8_DIR") orelse return null;
    const t = std.mem.span(p);
    return if (t.len == 0) null else t;
}

/// The quantised head a caller asked for, from the two things that can name one: `flag` is
/// `TF_FLASHNEXT_HEAD_FP8`'s text and `dir` the artifact's directory. Null is today's bf16 head.
///
/// A flag without a path, and a path without the flag, are both refused rather than resolved either
/// way: ranking through fp8 while the caller believed it was bf16 (or the reverse) is the one failure
/// mode a flag exists to prevent, and a silent substitution would hide it until the proposals moved.
pub fn headFp8Choice(flag: ?[]const u8, dir: ?[]const u8) !?[]const u8 {
    const on = if (flag) |p| std.mem.eql(u8, p, "1") else false;
    const path: ?[]const u8 = if (dir) |p| (if (p.len != 0) p else null) else null;
    if (on and path == null) return error.HeadFp8PathMissing;
    if (!on and path != null) return error.HeadFp8FlagUnset;
    return path;
}

/// A monotonic reading in nanoseconds: zig 0.17 dropped `std.time.Timer`, and a stage bill measured
/// in anything but wall-clock deltas around the launches is a guess.
fn nowNs(io: std.Io) u64 {
    const t = std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
    return @intCast(@max(0, t));
}

/// The kernels a round launches, by symbol.
///
/// `tf_fxd2_knorm` — the norm without a rotation, for a context whose keys were all rotated at
/// position 0 — is deliberately not among them: a round's prefix keys are rotated at the positions
/// they were captured at, so `tf_q35d_norm_rope` is the entry it resolves. The kernel stays in the
/// image because `kernels/cuda/qwen35_draft.cu`'s bytes are pinned by `dense_serving_test.zig`,
/// which is a reviewed-bytes gate rather than this module's to move. `tf_fxd2_head_topk` is in the
/// image and not resolved for the same reason: the round runs the head as the two passes below, and
/// the single-pass entry stays as the statement of the answer those passes reproduce.
const Fns = struct {
    fuse: cuda.Function,
    rmsnorm: cuda.Function,
    attn: cuda.Function,
    attn_tile: cuda.Function,
    head_tile: cuda.Function,
    head_merge: cuda.Function,
    topf32: cuda.Function,
    select: cuda.Function,
    silu_mul: cuda.Function,
    dyn_conv: cuda.Function,
    norm_rope: cuda.Function,
    ring_put: cuda.Function,
};

/// The split attention's two entries and the image they live in (`kernels/cuda/draft2_attn_split.cu`),
/// loaded only when `TF_FLASHNEXT_ATTN_SPLIT=1`: a round that does not set the variable never loads the
/// module, so the shipped path costs nothing for the flag existing.
const AttnSplit = struct {
    mod: cuda.Module,
    /// `tf_fxd2_attn_split`: one chunk of one KV head over tensor cores, into the (max, sum, output)
    /// partials.
    partial: cuda.Function,
    /// `tf_fxd2_attn_split_merge`: a line's chunks rescaled by their maxima, summed, divided once.
    merge: cuda.Function,

    fn load(d: *const cuda.Driver) !AttnSplit {
        var mod = try cuda.Module.load(d, cuda.kernels.draft2_attn_split);
        errdefer mod.unload();
        const partial = try mod.function("tf_fxd2_attn_split");
        const merge = try mod.function("tf_fxd2_attn_split_merge");
        try partial.allowDynamicShared(attn_split_smem);
        return .{ .mod = mod, .partial = partial, .merge = merge };
    }
};

/// The quantised head, loaded: a weight-only FP8 copy of the target's `lm_head` (636 MB of codes and
/// 39.7 MB of 128x128 scale tiles at the served shape), the four entries that rank and rescore a row
/// (`kernels/cuda/draft2_head_fp8.cu`), and the per-round staging they leave behind.
///
/// Loaded only when `TF_FLASHNEXT_HEAD_FP8=1` and a directory names the artifact — a drafter that
/// does not set the flag never opens it, never loads its image and never allocates its staging. The
/// bf16 `Target.head` stays the exact table the rescore reads: this struct is a *candidate* source,
/// so the 1.27 GB the flag saves in reads is not saved in residency (`headStageBytes` is ~112 KiB).
const HeadFp8 = struct {
    /// `draft2_head_fp8`'s image and the four entries in it, in launch order.
    mod: cuda.Module,
    /// `tf_fxd2_rank_tile`: a CTA's `kcov` best of its `head_tile`-wide slice, dynamic shared
    /// `head_tile * 8` (64 KiB at the served shape, so the attribute is required).
    rank_tile: cuda.Function,
    /// `tf_fxd2_rank_merge`: a row's `tiles * kcov` candidates down to its `kcov` ids, dynamic
    /// shared `headSlots(c) * 8` (16 KiB).
    rank_merge: cuda.Function,
    /// `tf_fxd2_rescore`: the exact bf16 dot for each surviving id.
    rescore: cuda.Function,
    /// `tf_fxd2_rescore_top`: the top `topk` of a row's `kcov` exact scores, dynamic shared
    /// `kcov * 8` (512 bytes, inside the default limit).
    rescore_top: cuda.Function,
    /// `cuda/fp8.zig`'s packed table: `npad * k` codes, then `npad * k / group` fp32 scale tiles.
    arena: cuda.DeviceBuffer,
    /// The view `Lane.matmulF32` reads: `fp8g`, `n = vocab`, `k = hidden`.
    w: cuda.qmmf.Weight,
    /// `part`, `ids`, `resc` (`HeadStage`), `headStageBytes(c)`.
    stage: cuda.DeviceBuffer,
    est: HeadStage,

    /// `dir`'s artifact, packed and uploaded, then the rank/rescore image. Every refusal here is one a
    /// load should not survive: the artifact's two tensors are checked by name, dtype and shape
    /// (`lm_head.weight` F8_E4M3 `[vocab, hidden]`, its `_scale_inv` `[ceil(vocab/128), ceil(hidden/128)]`)
    /// against the served geometry, so a table fitted for another vocabulary is refused rather than
    /// read at the wrong stride.
    fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, c: Config) !HeadFp8 {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var p = try packFp8Artifact(gpa, io, dir, "lm_head.weight", c.vocab, c.hidden);
        defer p.deinit(gpa);
        const codes_bytes = p.codes.len;
        const scale_bytes = std.mem.sliceAsBytes(p.scales).len;
        // one allocation for both: the codes are a multiple of 256 bytes at every vocabulary this
        // module admits (npad * k, and k is a multiple of 256), so the scale tiles keep the
        // alignment the lane kernel's vector loads want
        var h: HeadFp8 = .{
            .mod = undefined,   .rank_tile = undefined, .rank_merge = undefined,
            .rescore = undefined, .rescore_top = undefined, .arena = undefined,
            .w = undefined,     .stage = undefined,     .est = undefined,
        };
        h.arena = try cuda.DeviceBuffer.alloc(d, codes_bytes + scale_bytes);
        errdefer h.arena.free();
        try h.arena.upload(0, p.codes);
        try h.arena.upload(codes_bytes, std.mem.sliceAsBytes(p.scales));
        h.w = cuda.fp8.weight(h.arena.ptr, h.arena.ptr + codes_bytes, c.vocab, c.hidden);
        h.stage = try cuda.DeviceBuffer.alloc(d, try headStageBytes(c));
        errdefer h.stage.free();
        _ = try placeHead(c, h.stage.ptr, &h.est);
        h.mod = try cuda.Module.load(d, cuda.kernels.draft2_head_fp8);
        errdefer h.mod.unload();
        h.rank_tile = try h.mod.function("tf_fxd2_rank_tile");
        try h.rank_tile.allowDynamicShared(head_tile * 8);
        h.rank_merge = try h.mod.function("tf_fxd2_rank_merge");
        h.rescore = try h.mod.function("tf_fxd2_rescore");
        h.rescore_top = try h.mod.function("tf_fxd2_rescore_top");
        return h;
    }

    /// The bytes this arm asks the device for, the staging included: a load-time bill the caller can
    /// print before it pays it.
    fn bytes(c: Config) !usize {
        const codes = try std.math.mul(usize, cuda.fp8.padded(c.vocab), c.hidden);
        const groups = c.hidden / cuda.qmmf.group;
        const scales = try std.math.mul(usize, try std.math.mul(usize, cuda.fp8.padded(c.vocab), groups), 4);
        return codes + scales + try headStageBytes(c);
    }

    fn deinit(h: *HeadFp8) void {
        h.stage.free();
        h.arena.free();
        h.mod.unload();
    }
};

/// The drafter, loaded: its config, its weights, and its kernels.
pub const Draft = struct {
    /// Per-stage nanoseconds, kept only when `TF_DRAFT2_TIME` is set: a round that is five times the
    /// target's cost is a fusion bill or a projection bill, and guessing which one wastes a build.
    t_fuse: u64 = 0,
    t_kv: u64 = 0,
    t_layers: u64 = 0,
    t_tail: u64 = 0,
    t_rounds: u64 = 0,
    timing: bool = false,
    /// Keep `tf_fxd2_attn` (one warp CTA a (row, head), 32x the ring's bytes) instead of the tiled
    /// kernel. `TF_FLASHNEXT_ATTN_LEGACY=1`; the two are bit-identical, so this is only for A/B.
    attn_legacy: bool = false,
    /// The split-KV tensor-core attention, or null: `TF_FLASHNEXT_ATTN_SPLIT=1` loads it (see this
    /// file's header). Null is today's path — `attn` does not even branch on the module.
    attn_split: ?AttnSplit = null,
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    c: Config,
    w: Weights,
    target: Target,
    /// The drafter's own image (`qwen35_draft`) and the bf16 row kernels it borrows, whose
    /// `cuda`-side wrapper carries the projection and embedding-lookup launches.
    mod: cuda.Module,
    rows: cuda.qwen35_bf16_rows.Kernels,
    fns: Fns,
    /// The tensor-core head: glm_mm's bf16 kernels over the target's lm_head, tiled once at open
    /// (`headw`), so a round's head is one matmul into fp32 logits plus the slice top-k.
    mm: cuda.Module,
    m16: cuda.Function,
    tile16: cuda.Function,
    headw: cuda.DeviceBuffer,
    graph: window_graph.Cache(DraftKey) = .{},
    /// The quantised head (`TF_FLASHNEXT_HEAD_FP8=1`), or null: the shipped arm, where `headw` holds
    /// the tiled bf16 table and `headTopk` never branches on this field.
    hfp: ?HeadFp8 = null,
    /// Group-32 affine4 LM head shared with the target (`TF_FLASHNEXT_LMHEAD_AFFINE4`), no rescoring.
    ha4: ?HeadA4 = null,
    qmm_mod: ?cuda.Module = null,
    qmm_fn: ?cuda.Function = null,
    ha4_mod: ?cuda.Module = null,
    ha4_sums: ?cuda.Function = null,
    ha4_topbf16: ?cuda.Function = null,
    head_xs: ?cuda.DeviceBuffer = null,
    /// The batch round's buffers (`TF_FLASHNEXT_DRAFT_BATCH=1`), booked once at `max_batch` blocks so a
    /// batch of any width `S <= max_batch` addresses the same bytes. Null until the first batch.
    batch: ?BatchBufs = null,
    bbuf: ?cuda.DeviceBuffer = null,
    /// The quantised head's staging at the batch width, inside `bbuf`: `hfp.est` is sized for one
    /// block's rows, so a batch needs its own. Null when the head is not quantized.
    bhead: ?HeadStage = null,
    /// The weights' precision, resolved at load: `want` when the caller named one, else what the
    /// checkpoint's own tensors say. Every projection's dispatch reads this one enum.
    precision: Precision,
    /// What the caller asked for: null leaves it to the checkpoint (and still refuses a checkpoint
    /// whose declared precision and its tensors disagree).
    want: ?Precision = null,
    /// The lane matmul the fp8 arms' three groups run on (`cuda/qmmf.zig`), loaded only when the
    /// weights are fp8: a bf16 round never loads the module, and its rows never leave the kernels
    /// they have always used.
    lane: ?cuda.qmmf.Lane = null,
    /// The K-slice partials a reduce plans asks for (`Lane.partBytes`), sized once for the shapes a
    /// round's projections can take; null on the bf16 arm.
    qpart: ?cuda.DeviceBuffer = null,
    /// The affine-4 arm's four module images — qmm_group, qmm_prefill, lane_gemv, affine4_pack —
    /// owned here because `a4`'s functions are theirs: unloading one before the other is a dangling
    /// entry point. Null on the two arms that never tile a weight.
    a4mods: ?[4]cuda.Module = null,
    /// `Affine4Kernels.resolve` over `a4mods`: the packing entry that tiles a projection at load,
    /// and qmm_group's decode (the one entry a round's affine-4 projection takes).
    a4: ?cuda.qlinear.Affine4Kernels = null,
    /// `act_rows`' module, for `tf_group_sums_rows`: an affine-4 decode reads a row's 64-value group
    /// sums instead of re-summing every product, so each projection is one sums launch and one
    /// matmul. Null on the two arms whose kernels take the sums themselves.
    act: ?cuda.act_rows.ActRows = null,
    /// The context fuse's dot: `glm_fuse_dot`, one CTA per 64 output columns with every row of the
    /// chunk inside it, so a chunk of the prefix streams the whole 65 MB `fc` once for all its rows
    /// instead of once per row — with the per-row kernel's scalar K-order arithmetic unchanged.
    fuse_dot: cuda.Function,
    /// Where the next round's internals are copied, or null (`Debug`). Set by `trace`, off by default,
    /// and read only by the two copy sites a round has.
    dbg: ?Debug = null,
    /// The stage-by-stage capture (`cuda_draft2_stages.zig`), or null. Set by `stages`, off by
    /// default, and read at each stage boundary a round has: null is one branch a boundary and no
    /// copy, so a serving round pays nothing for the format existing.
    stg: ?*stage_dump.Collector = null,

    const Self = @This();

    /// Send the stage capture to `k`, or (null) stop. A collector synchronises the stream at every
    /// stage boundary, so this is a measurement harness's switch, never a serving one's.
    pub fn traceStages(s: *Self, k: ?*stage_dump.Collector) void {
        s.stg = k;
    }

    /// Send the next rounds' internals to `g`, or (null) stop. The spans are the caller's: this module
    /// never allocates, sizes or frees one, and a span too small for a round is `DebugCtxTooSmall`.
    pub fn trace(s: *Self, g: ?Debug) void {
        s.dbg = g;
    }

    /// Open `dir`'s drafter against `cfg` (the served target's own config) and `target`'s two
    /// tensors. Every refusal here is one a load should never survive: a shape this module's
    /// kernels do not fix, or a checkpoint that is not the served drafter's.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, stream: cuda.Stream, dir: []const u8, cfg: config.Config, target: Target, want: ?Precision) !*Self {
        if (target.embed == 0 or (target.head == 0 and target.head_a4 == null)) return error.TargetTensorsMissing;
        const c = try draft2.read(gpa, io, dir, cfg);
        if (c.n_taps != n_taps) return error.DraftTapCountUnsupported;
        if (c.hidden != hidden) return error.DraftHiddenUnsupported;
        if (c.vocab != vocab) return error.DraftVocabUnsupported;
        if (c.block != block) return error.DraftBlockUnsupported;
        // The kernels' fixed widths: a per-head rotation at 128, a top-k a warp holds, a rank the
        // selector's shared row is sized for, a ring the window cannot outrun.
        if (c.head_dim != 128 or c.topk > draft2.lp_top or c.rank > 256) return error.UnsupportedDraftConfig;
        if (c.hidden % 256 != 0 or c.hidden % 8 != 0 or c.intermediate % 8 != 0 or c.window > c.ringRows()) return error.UnsupportedDraftConfig;
        // The head's arm, resolved before anything is allocated: `TF_FLASHNEXT_HEAD_FP8=1` (and only
        // "1") with the artifact's directory, which is the caller's `Target.head_fp8`
        // (`draft-check --head-fp8`) or the serving engine's `TF_FLASHNEXT_HEAD_FP8_DIR`. Either one
        // without the other is refused here, by name, rather than resolved into a silent substitution.
        const hfp_dir = headFp8Choice(headFp8Flag(), target.head_fp8 orelse headFp8DirFromEnv()) catch |e| {
            std.log.err(
                "flashnext drafter: the quantised head needs TF_FLASHNEXT_HEAD_FP8=1 *and* a " ++
                    "directory (TF_FLASHNEXT_HEAD_FP8_DIR or --head-fp8); refusing {s}",
                .{@errorName(e)},
            );
            return e;
        };

        const s = try gpa.create(Self);
        errdefer gpa.destroy(s);
        s.* = .{ .gpa = gpa, .io = io, .d = d, .stream = stream, .c = c, .w = undefined, .target = target, .mod = undefined, .rows = undefined, .fns = undefined, .mm = undefined, .m16 = undefined, .tile16 = undefined, .headw = undefined, .precision = .bf16, .want = want, .fuse_dot = undefined };
        s.mod = try cuda.Module.load(d, cuda.kernels.qwen35_draft);
        errdefer s.mod.unload();
        s.rows = try cuda.qwen35_bf16_rows.Kernels.load(d);
        errdefer s.rows.unload();
        // flashnext's own entries, then the two this file's Qwen3.5 drafter already had (the
        // convolution and the rows' norm-plus-rotation); the plain projections and the embedding
        // lookup are `rows`, whose module carries its own launches.
        s.fns = .{
            .fuse = try s.mod.function("tf_fxd2_fuse"),
            .rmsnorm = try s.mod.function("tf_fxd2_rmsnorm"),
            .attn = try s.mod.function("tf_fxd2_attn"),
            .attn_tile = try s.mod.function("tf_fxd2_attn_tile"),
            .head_tile = try s.mod.function("tf_fxd2_headtile"),
            .head_merge = try s.mod.function("tf_fxd2_headmerge"),
            .topf32 = try s.mod.function("tf_fxd2_topf32"),
            .select = try s.mod.function("tf_fxd2_select"),
            .silu_mul = try s.mod.function("tf_fxd2_silu_mul"),
            .dyn_conv = try s.mod.function("tf_q35d_dyn_conv"),
            .norm_rope = try s.mod.function("tf_q35d_norm_rope"),
            .ring_put = try s.mod.function("tf_q35d_ring_put"),
        };
        // the tensor-core head: glm_mm's bf16 row kernels and the one-time tiling of lm_head into
        // their column-tile layout (glm_mm_tile16). The tiled bytes equal the source's — the tiling
        // is a permutation — so the target's own row-major head stays for the check path.
        s.mm = try cuda.Module.load(d, cuda.kernels.glm_mm);
        errdefer s.mm.unload();
        s.m16 = try s.mm.function("glm_mm16_16");
        try s.m16.allowDynamicShared(m16Shared());
        s.fuse_dot = try s.mm.function("glm_fuse_dot");
        s.tile16 = try s.mm.function("glm_mm_tile16");
        // With the quantised head the bf16 table is not tiled at all: the rank reads the fp8 table and
        // the rescore reads the caller's own rows, so nothing in the new arm addresses `headw`. Its
        // booking is then zero bytes (a `DeviceBuffer` of length 0 holds address 0 and `free` is a
        // no-op), which is also what keeps the 1.27 GB off the device when the caller chose fp8.
        const skip_bf16_head = hfp_dir != null or target.head_a4 != null;
        s.headw = try cuda.DeviceBuffer.alloc(d, if (!skip_bf16_head) s.c.vocab * s.c.hidden * 2 else 0);
        errdefer s.headw.free();
        if (!skip_bf16_head) {
            var targs: cuda.Args = .{};
            targs.add(s.target.head);
            targs.add(s.headw.ptr);
            targs.add(@as(c_int, @intCast(s.c.vocab)));
            targs.add(@as(c_int, @intCast(s.c.hidden)));
            // one CTA a 32-row by 64-column output tile of the repacked table
            const tiles = (s.c.vocab / 8) * (s.c.hidden / 64) * 32 / 256;
            try cuda.launch.launch(s.tile16, .{
                .grid = .{ .x = @intCast(tiles), .y = 1, .z = 1 },
                .block = .{ .x = 256 },
            }, s.stream, &targs);
        }
        if (target.head_a4) |ha4| {
            if (!cuda.kernels.available) return error.BuiltWithoutKernels;
            s.ha4 = ha4;
            var qm = try cuda.Module.load(d, cuda.kernels.qmm);
            errdefer qm.unload();
            const qfn = try qm.function("_ZN6tf_qmm10qmm_kernelILi32ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKfPKjS3_S3_PvPfiiiiiii");
            try qfn.allowDynamicShared(9472);
            var hm = try cuda.Module.load(d, cuda.kernels.draft2_head_fp8);
            errdefer hm.unload();
            const hsums = try hm.function("tf_fxd2_group32_sums");
            const htop = try hm.function("tf_fxd2_topbf16");
            const hxs = try cuda.DeviceBuffer.alloc(d, max_batch * (s.c.block - 1) * (s.c.hidden / 32) * 4);
            s.qmm_mod = qm;
            s.qmm_fn = qfn;
            s.ha4_mod = hm;
            s.ha4_sums = hsums;
            s.ha4_topbf16 = htop;
            s.head_xs = hxs;
        }
        s.w = try loadWeights(gpa, io, s, dir);
        errdefer s.w.deinit(gpa);
        if (std.c.getenv("TF_DRAFT2_TIME")) |p| {
            const v = std.mem.span(p);
            s.timing = v.len != 0 and !std.mem.eql(u8, v, "0");
        }
        if (std.c.getenv("TF_FLASHNEXT_ATTN_LEGACY")) |p| {
            const v = std.mem.span(p);
            s.attn_legacy = v.len != 0 and !std.mem.eql(u8, v, "0");
        }
        // The split attention is opt-in by exact text: "1" and nothing else, so a typo, an empty
        // variable or a stale "true" takes the shipped path rather than an experiment's.
        if (std.c.getenv("TF_FLASHNEXT_ATTN_SPLIT")) |p| {
            if (std.mem.eql(u8, std.mem.span(p), "1")) s.attn_split = try AttnSplit.load(d);
        }
        // The quantised head last, because it needs the lane matmul `loadWeights` resolves for the
        // body (loaded here instead when the body is bf16) and its own booking for that matmul's
        // K-slice spill — the weights' arena is closed by the first unbooked forward, so the head's
        // staging cannot live in it.
        if (hfp_dir) |hdir| {
            // evaluated at error time, so it covers the lane whether `loadWeights` resolved it or the
            // next line does: an open that fails here leaves a live module otherwise
            errdefer if (s.lane) |*l| l.unload();
            if (s.lane == null) s.lane = try cuda.qmmf.Lane.load(d, (try d.currentCapability()) / 10);
            try s.bookHeadPart();
            s.hfp = try HeadFp8.load(gpa, io, d, hdir, s.c);
            errdefer if (s.hfp) |*hh| hh.deinit();
        }
        return s;
    }

    pub fn deinit(s: *Self) void {
        s.graph.clear(s.gpa);
        s.w.deinit(s.gpa);
        if (s.hfp) |*h| h.deinit();
        if (s.head_xs) |*b| b.free();
        if (s.ha4_mod) |*m| m.unload();
        if (s.qmm_mod) |*m| m.unload();
        if (s.qpart) |*b| b.free();
        if (s.lane) |*l| l.unload();
        // the kernels' own device state (a non-GB10 split's partials) first, then the modules their
        // entry points live in: a module unloaded under a live kernel is a stale handle, not a leak
        if (s.a4) |*a| a.deinit();
        if (s.act) |*a| a.unload();
        if (s.a4mods) |*mods| for (mods) |*m| m.unload();
        if (s.attn_split) |*a| a.mod.unload();
        s.headw.free();
        s.rows.unload();
        s.mod.unload();
        s.mm.unload();
        s.gpa.destroy(s);
    }

    /// The lane matmul's K-slice spill for the *head*'s shape: `qpartBytes` sizes the body's seven
    /// projections, and the head is an eighth shape (7 rows x [248,320, 2,560]) the body never asks
    /// for. Grown only when the plan needs it — on this box's `m = 7` the plan is `sk = 1` and the
    /// answer is 0 bytes — and never shrunk, because the body's own plan already owns `qpart`.
    fn bookHeadPart(s: *Self) !void {
        const lane = if (s.lane) |*l| l else return;
        const head = cuda.fp8.weight(0, 0, s.c.vocab, s.c.hidden);
        const need = @max(qpartBytes(s.c, lane), lane.partBytes(s.c.block - 1, head));
        if (need == 0 or (if (s.qpart) |b| b.len >= need else false)) return;
        const fresh = try cuda.DeviceBuffer.alloc(s.d, need);
        if (s.qpart) |*b| b.free();
        s.qpart = fresh;
    }

    /// The affine-4 arm's kernels, loaded once at `loadWeights` when the checkpoint's weights are
    /// 4-bit: the four images `Affine4Kernels.resolve` needs, the entries resolved from them, and
    /// the activation rows a projection sums its input with. The other two arms load none of it,
    /// exactly as they never load the lane matmul.
    ///
    /// GB10 is `capability == 121`, which is the flag that keeps the decode on its persistent
    /// per-CTA form (`lane_gemv`) rather than the split-K one; every other SM the images cover takes
    /// the split.
    fn loadAffine4(s: *Self) !void {
        // the same gate the families that serve affine4 put on their module list: a build without
        // these images is refused by name, not by a driver failure on an empty blob
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const images = [_][]const u8{ cuda.kernels.qmm_group, cuda.kernels.qmm_prefill, cuda.kernels.lane_gemv, cuda.kernels.affine4_pack };
        var mods: [4]cuda.Module = undefined;
        var loaded: usize = 0;
        errdefer for (mods[0..loaded]) |*m| m.unload();
        for (images, 0..) |img, i| {
            mods[i] = try cuda.Module.load(s.d, img);
            loaded += 1;
        }
        var dev: cuda.abi.Device = 0;
        try s.d.check(s.d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var sms: c_int = 0;
        try s.d.check(s.d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        const cap = try s.d.currentCapability();
        var a4 = try cuda.qlinear.Affine4Kernels.resolve(s.d, mods[0], mods[1], mods[2], mods[3], @intCast(@max(sms, 1)), cap == 121);
        errdefer a4.deinit();
        var act = try cuda.act_rows.ActRows.load(s.d);
        errdefer act.unload();
        s.a4mods = mods;
        s.a4 = a4;
        s.act = act;
    }

    /// A new stream's state: its rings and scratch, the k/v ring and the scratch zeroed so a stray
    /// read sees a key of 0.
    ///
    /// The fused ring is *not* zeroed: nothing reads a slot outside `[fused_lo, fused_end)`, so a
    /// slot no round has written is unreachable rather than a key of the last stream's, and a state's
    /// first round fills the span it reads before it reads it.
    pub fn create(s: *Self) !State {
        var st: State = .{ .ring = try cuda.DeviceBuffer.alloc(s.d, s.c.ringBytes()), .fused = undefined, .scratch = undefined };
        errdefer st.ring.free();
        st.fused = try cuda.DeviceBuffer.alloc(s.d, fusedBytes(s.c));
        errdefer st.fused.free();
        st.scratch = try cuda.DeviceBuffer.alloc(s.d, try scratchBytes(s.c));
        errdefer st.scratch.free();
        try st.ring.fill8(0, s.stream.handle);
        try st.scratch.fill8(0, s.stream.handle);
        try s.stream.synchronize();
        return st;
    }

    /// The bytes a stream's state takes, before it is created: its k/v ring, the fused prefix and
    /// one block's scratch.
    pub fn stateBytes(c: Config) !usize {
        return std.math.add(usize, try std.math.add(usize, c.ringBytes(), fusedBytes(c)), try scratchBytes(c));
    }

    /// The fused ring's bytes: a window of positions, `hidden` bf16 each — one row a position, and a
    /// round never reads more positions than the window holds.
    pub fn fusedBytes(c: Config) usize {
        return c.window * c.hidden * 2;
    }

    /// Forget the fused prefix: the next round fuses every position it needs.
    ///
    /// The caller owns this because it owns the positions. A round already refuses the cache to a
    /// prefix that starts before the fused span or ends inside it — a first round, one whose prefix
    /// grew, a rewind — so what is left is the case the span cannot see: a stream whose *same*
    /// positions now mean different tokens (a pooled state handed to another stream, a restored
    /// prompt, an anchor resampled under a block the last round fused). The rule is: wherever a
    /// caller drops a stream's positions — `cuda_drafter2.zig`'s `State.reset` and its open path
    /// before a first round, and its `round` when a round stands past the last block's end, i.e. the
    /// stream skipped positions the drafter never fused — it drops the fusion here too, and the
    /// block-end watermark with it (`State.invalidate`), or the ring would never carry anything.
    pub fn invalidate(s: *Self, st: *State) void {
        _ = s;
        st.invalidate();
    }

    /// The batch's buffers, booked once at `max_batch` blocks so any narrower batch addresses the same
    /// bytes. The first batch pays the allocation; `qpart` grows to the head's batched shape, which is
    /// the only buffer here the body already owns.
    fn ensureBatch(s: *Self) !void {
        if (s.batch != null) return;
        const buf = try cuda.DeviceBuffer.alloc(s.d, try placeBatch(s.c, 0, max_batch, null));
        var bb: BatchBufs = undefined;
        _ = try placeBatch(s.c, buf.ptr, max_batch, &bb);
        s.bbuf = buf;
        s.batch = bb;
        if (s.hfp != null) s.bhead = .{ .part = bb.hpart, .ids = bb.hids, .resc = bb.hresc };
        if (s.lane) |lane| if (s.hfp) |h| {
            const need = lane.partBytes(max_batch * (s.c.block - 1), h.w);
            if (need > 0 and need > (if (s.qpart) |b| b.len else 0)) {
                const fresh = try cuda.DeviceBuffer.alloc(s.d, need);
                if (s.qpart) |*b| b.free();
                s.qpart = fresh;
            }
        };
    }

    /// A round of `S` blocks at once (`TF_FLASHNEXT_DRAFT_BATCH=1`): the same kernels `draft` runs, over
    /// `S * block` rows for the stages that are row-wise — the fuse, the embedding lookup, the seven
    /// projections a layer, the silu-mul, the head's rank — and one launch a block for the stages that
    /// are not, because they are causal inside their own row range (the convolutions), per row at their
    /// own position (the rotation), per block over their own ring (the attention), or serial in the step
    /// (the selector's walk).
    ///
    /// Every block keeps its own `State`: its own rings, its own fused rows, its own trusted span. The
    /// batch changes how a launch is addressed, not what it reads. The row-wise kernels are bit-identical
    /// a row at a time (`denseBatch`'s bytes are `dense`'s, the tensor-core head one CTA a tile-row pair),
    /// so a block batched with others proposes the same ids as the same block alone on the same fixture
    /// rows — gate 3 of this card measures that, because per-block attention and a per-block selector make
    /// identity a measurement rather than an argument.
    ///
    /// Ends with the stream synchronised, as `draft` does: the proposals are read back to the host.
    pub fn draftBatch(s: *Self, states: []const *State, rounds: []const Round, outs: []const []u32) !void {
        const c = s.c;
        const B = c.block;
        const S = states.len;
        if (S == 0) return error.DraftNoLanes;
        if (S > max_batch) return error.DraftRoundTooWide;
        if (S == 1) return s.draft(states[0], rounds[0], outs[0]);
        const R = S * B; // the batch's rows
        const HR = S * (B - 1); // the head's rows: each block's rows 1..B-1, in block order

        for (rounds, outs, 0..) |r, o, i| {
            if (o.len != B - 1) return error.BadProposalCount;
            if (r.ctx_len > c.window) return error.ContextPastWindow;
            if (r.ctx_len > 0 and r.ctx == 0) return error.ContextRowsMissing;
            if (@as(u64, r.ctx_len) > r.position) return error.ContextPastPosition;
            if (r.anchor >= c.vocab) return error.AnchorPastVocab;
            if (r.position > @as(u64, std.math.maxInt(i64)) -| B) return error.PositionOutOfRange;
            // per block, as in `draft`: a round that jumped is a hole this round did not write
            if (states[i].end != 0 and r.position > states[i].end) return error.DraftContextGap;
        }

        try s.ensureBatch();
        const bb = s.batch.?;
        const base = s.bbuf.?.ptr;

        // the batch's ids: each block's anchor then its masks, one upload
        var ids: [max_batch * max_block]u32 = @splat(0);
        for (rounds, 0..) |r, i| {
            ids[i * B] = r.anchor;
            for (ids[i * B + 1 .. (i + 1) * B]) |*id| id.* = c.mask;
        }
        try s.bbuf.?.upload(@intCast(bb.ids - base), std.mem.sliceAsBytes(ids[0..R]));
        // every block's fault record cleared before any kernel is queued, as `draft` does
        var zeros: [max_batch * 16]u8 = @splat(0);
        try s.bbuf.?.upload(@intCast(bb.err - base), zeros[0 .. S * 16]);

        // ---- the fuse: one pass of `ctx_chunk` rows, taking whatever each block still needs -------
        const k = c.n_taps * c.hidden;
        const H = c.hidden;
        var blk: [max_batch]struct { lo: u64, hi: u64, p: u64 } = undefined;
        for (rounds, 0..) |r, i| {
            const lo: u64 = r.position - r.ctx_len;
            blk[i] = .{ .lo = lo, .hi = r.position, .p = fuseFrom(lo, r.position, states[i].fused_lo, states[i].fused_end) };
        }
        const t0 = nowNs(s.io);
        var t_fuse: u64 = 0;
        var run: [max_batch]struct { first: u64, n: usize } = undefined;
        while (true) {
            var total: usize = 0;
            for (0..S) |i| {
                run[i] = .{ .first = blk[i].p, .n = 0 };
                if (blk[i].p >= blk[i].hi) continue;
                const n: usize = @intCast(@min(@as(u64, ctx_chunk - total), blk[i].hi - blk[i].p));
                run[i] = .{ .first = blk[i].p, .n = n };
                total += n;
            }
            if (total == 0) break;
            var at: usize = 0;
            for (0..S) |i| {
                if (run[i].n == 0) continue;
                try copyOut(s, bb.tap + at * k * 2, run[i].n * k * 2, rounds[i].ctx + (run[i].first - blk[i].lo) * k * 2);
                at += run[i].n;
            }
            try fuseGemm(s, bb.tap, bb.fus, total);
            var src: usize = 0;
            for (0..S) |i| {
                if (run[i].n == 0) continue;
                const slot: usize = @intCast(run[i].first % c.window);
                const head = @min(run[i].n, c.window - slot);
                const fused = states[i].fused.ptr;
                try rmsnorm(s, bb.fus + src * H * 2, s.w.hidden_norm, fused + slot * H * 2, head);
                if (run[i].n > head) try rmsnorm(s, bb.fus + (src + head) * H * 2, s.w.hidden_norm, fused, run[i].n - head);
                src += run[i].n;
            }
            for (0..S) |i| blk[i].p += run[i].n;
        }
        for (rounds, 0..) |r, i| {
            const lo: u64 = r.position - r.ctx_len;
            states[i].fused_lo = lo;
            states[i].fused_end = r.position;
        }
        if (s.timing) {
            try s.stream.synchronize();
            t_fuse = nowNs(s.io) - t0;
        }

        // ---- the block rows: one embedding lookup for the batch, then the layers ------------------
        try embed(s, bb.ids, bb.h, R);
        const tL0 = if (s.timing) blkstart(s) else 0;
        for (s.w.layers, 0..) |l, i| {
            const dyn = c.dynamic();
            const qw = c.qWidth();
            const kvw = c.kvWidth();
            try rmsnorm(s, bb.h, l.input_norm, bb.x, R);
            try dense(s, bb.x, l.attn_conv, bb.dyn, dyn, H, R);
            for (0..S) |b| { const v = bb.view(c, b); try dynConv(s, v.x, v.dyn, l.attn_base, 0, v.xin, 0); }
            try projBatch(s, bb.xin, l.q, bb.qraw, qw, H, R, bb.sums);
            try projBatch(s, bb.xin, l.k, bb.kraw, kvw, H, R, bb.sums);
            try projBatch(s, bb.xin, l.v, bb.vb, kvw, H, R, bb.sums);
            for (0..S) |b| {
                const v = bb.view(c, b);
                const pos: c_longlong = @intCast(rounds[b].position);
                const lo: c_longlong = @intCast(rounds[b].position - rounds[b].ctx_len);
                try normRope(s, v.qraw, l.q_norm, v.q, qw, c.heads, pos, B);
                try normRope(s, v.kraw, l.k_norm, v.kb, kvw, c.kv_heads, pos, B);
                try s.prefix(states[b], &v, l, i, rounds[b]);
                try attn(s, states[b], i, &v, lo, rounds[b].ctx_len, B);
            }
            try projBatch(s, bb.att, l.o, bb.o, H, qw, R, bb.sums);
            for (0..S) |b| { const v = bb.view(c, b); try dynConv(s, v.o, v.dyn, l.attn_base, v.h, v.h2, 1); }
            try rmsnorm(s, bb.h2, l.post_norm, bb.x, R);
            try dense(s, bb.x, l.mlp_conv, bb.dyn, dyn, H, R);
            for (0..S) |b| { const v = bb.view(c, b); try dynConv(s, v.x, v.dyn, l.mlp_base, 0, v.xin, 0); }
            try projBatch(s, bb.xin, l.gate, bb.gate, c.intermediate, H, R, bb.sums);
            try projBatch(s, bb.xin, l.up, bb.up, c.intermediate, H, R, bb.sums);
            try siluMul(s, bb.gate, bb.up, bb.act, R * c.intermediate);
            try projBatch(s, bb.act, l.down, bb.o, H, c.intermediate, R, bb.sums);
            for (0..S) |b| { const v = bb.view(c, b); try dynConv(s, v.o, v.dyn, l.mlp_base, v.h2, v.h, 1); }
        }

        // ---- head, selector, read-back -------------------------------------------------------------
        const tH0 = if (s.timing) blkstart(s) else 0;
        for (0..S) |b| {
            const v = bb.view(c, b);
            try rmsnorm(s, v.h + H * 2, s.w.norm, v.hn, B - 1);
        }
        try headTopk(s, bb.hn, HR, bb.part, bb.cand, bb.unary, bb.lg, s.bhead);
        const tS0 = if (s.timing) blkstart(s) else 0;
        for (0..S) |b| {
            const v = bb.view(c, b);
            try select(s, v.hn, B - 1, v.cand, v.unary, v.err, rounds[b].anchor, v.prop);
        }
        var held: [max_batch * (max_block - 1)]u32 = @splat(0);
        var faults: [max_batch]Fault = @splat(.{});
        try s.stream.synchronize();
        try s.bbuf.?.download(@intCast(bb.prop - base), std.mem.sliceAsBytes(held[0..HR]));
        try s.bbuf.?.download(@intCast(bb.err - base), std.mem.asBytes(&faults)[0 .. S * 16]);
        if (s.timing) {
            const ms = struct {
                fn f(v: u64) f64 {
                    return @as(f64, @floatFromInt(v)) / 1e6;
                }
            }.f;
            const t1 = nowNs(s.io);
            std.log.info("draft2 batch: {d} blocks, {d:.1} ms = fuse {d:.1} + layers {d:.1} + head {d:.1} + select {d:.1}", .{
                S, ms(t1 - t0), ms(t_fuse), ms(tH0 - tL0), ms(tS0 - tH0), ms(t1 - tS0),
            });
        }
        for (0..S) |b| {
            const rows = B - 1;
            if (faults[b].flag != 0) {
                std.log.err("draft2 select: {s}[{d}] at block step {d} (position {d}) is past the {d}-token *** refusing the batch", .{
                    faults[b].codebook(), faults[b].index, faults[b].position, rounds[b].position + 1 + @as(u64, faults[b].position), c.vocab,
                });
                return error.SelectorIndexOutOfVocab;
            }
            if (std.mem.indexOfScalar(u32, held[b * rows .. b * rows + rows], bad_proposal) != null) return error.SelectorIndexOutOfVocab;
            @memcpy(outs[b], held[b * rows .. b * rows + rows]);
            // the same bookkeeping `draft` does, per block: the round's kernels have landed
            states[b].end = rounds[b].position + B;
            states[b].kv_lo = rounds[b].position - rounds[b].ctx_len;
            states[b].kv_end = rounds[b].position;
        }
    }

    /// A timing boundary: the point the queue has actually reached, so a batch's stages separate the
    /// way `draft`'s do. Costs a sync only when `TF_DRAFT2_TIME` is set.
    fn blkstart(s: *Self) u64 {
        if (!s.timing) return 0;
        s.stream.synchronize() catch return 0;
        return nowNs(s.io);
    }

    /// One layer's keys and values: the keys' `ringRows * kvWidth` rows, then the values'.
    fn layerStride(c: Config) usize {
        return 2 * c.ringRows() * c.kvWidth() * 2;
    }

    /// Layer `i`'s keys in the ring, and its values (the keys' row block, then the values').
    fn ringK(s: *Self, st: *State, i: usize) u64 {
        return st.ring.ptr + i * layerStride(s.c);
    }

    fn ringV(s: *Self, st: *State, i: usize) u64 {
        return s.ringK(st, i) + s.c.ringRows() * s.c.kvWidth() * 2;
    }

    /// One draft round: the prefix's tap rows, the anchor, and the position it sits at.
    ///
    /// `out` takes `block - 1` proposals: the selector's greedy path over the block's first
    /// `block - 1` rows, i.e. the tokens for positions `position + 1 .. position + block - 1`
    /// (row `t`'s hidden proposes the token at `position + t + 1`, and row 0's predecessor is the
    /// anchor — `reference.py`'s `prev = cat([anchor, cand[:, :-1]])`).
    ///
    /// Ends with the stream synchronised: the proposals are read back to the host, and the next
    /// round's host-side writes to the id staging or the context span are then ordered after this
    /// round's kernels.
    ///
    /// Refuses the round with `error.SelectorIndexOutOfVocab` — and logs the index, the step and the
    /// codebook — if `tf_fxd2_select` found a codebook index at or past the vocabulary. That is a
    /// layout fault, not a token the drafter got wrong, and the alternative to refusing is reading
    /// somewhere past a 127 MB codebook (it read 511 GB past one before the guard existed).
    pub fn draft(s: *Self, st: *State, r: Round, out: []u32) !void {
        const c = s.c;
        const B = c.block;
        const rows = B - 1;
        if (out.len != rows) return error.BadProposalCount;
        if (r.ctx_len > c.window) return error.ContextPastWindow;
        if (r.ctx_len > 0 and r.ctx == 0) return error.ContextRowsMissing;
        // the prefix ends at the anchor, so a block at position 0 has none
        if (@as(u64, r.ctx_len) > r.position) return error.ContextPastPosition;
        if (r.anchor >= c.vocab) return error.AnchorPastVocab;
        if (r.position > @as(u64, std.math.maxInt(i64)) -| B) return error.PositionOutOfRange;
        // Rounds may overlap (a verify accepts fewer rows than it was offered, and the accepted
        // prefix's rows are the target's own), but the ring the keys land in must stay a
        // contiguous span: a gap would leave older rows under the positions the block reads.
        if (st.end != 0 and r.position > st.end) return error.DraftContextGap;

        var b: Bufs = undefined;
        _ = try place(c, st.scratch.ptr, &b);
        var ids: [max_block]u32 = @splat(0);
        ids[0] = r.anchor;
        for (ids[1..B]) |*id| id.* = c.mask;
        try st.scratch.upload(@intCast(b.ids - st.scratch.ptr), std.mem.sliceAsBytes(ids[0..B]));
        // The selector's fault record is cleared here, before any kernel of the round is queued: a
        // record left by an earlier round would refuse a round that never faulted, and a copy
        // issued after the round's kernels would not be ordered against them on this stream.
        const clear: Fault = .{};
        try st.scratch.upload(@intCast(b.err - st.scratch.ptr), std.mem.asBytes(&clear));

        const can_graph = s.stg == null and s.dbg == null and !s.timing and s.hfp == null and window_graph.enabled();
        if (can_graph) {
            const key = DraftKey.init(st, r, c.window);
            const Pass = struct {
                s: *Self,
                st: *State,
                b: *const Bufs,
                r: Round,
                B: usize,
                rows: usize,
                pub fn run(p: @This()) !void {
                    try p.s.fusePrefix(p.st, p.b, p.r);
                    try embed(p.s, p.b.ids, p.b.h, p.B);
                    for (p.s.w.layers, 0..) |l, i| try p.s.layer(p.st, p.b, l, i, p.r);
                    try rmsnorm(p.s, p.b.h + p.s.c.hidden * 2, p.s.w.norm, p.b.hn, p.rows);
                    try headTopk(p.s, p.b.hn, p.rows, p.b.part, p.b.cand, p.b.unary, p.b.lg, null);
                    try select(p.s, p.b.hn, p.rows, p.b.cand, p.b.unary, p.b.err, p.r.anchor, p.b.prop);
                }
            };
            try s.graph.run(s.gpa, s.stream, key, Pass{ .s = s, .st = st, .b = &b, .r = r, .B = B, .rows = rows });
            st.fused_lo = r.position - r.ctx_len;
            st.fused_end = r.position;
        } else {
            // the five layers' shared cross-attention context, fused once for the round and kept: every
            // layer reads the same rows, and the rows the last round fused are still good
            if (s.stg) |k| k.start();
            try s.fusePrefix(st, &b, r);
            try embed(s, b.ids, b.h, B);
            // the round's one shared stage: the prefix's five taps fused per position, plus the block's
            // embedding lookup. Its rows are a window wide, so it records a clock and no tensor — the
            // check summarises the fused ring itself.
            try stageMark(s, "fc_ctx");
            var rt = nowNs(s.io);
            // the block's input rows: the anchor's embedding and the seven masks, before any layer
            try stageNamed(s, "embed", &.{.{ .ptr = b.h, .cols = c.hidden }}, B, c.hidden, .bf16);
            // the block's input rows (the anchor's embedding and the masks), then one row block a layer:
            // a reader of the dump then sees the state each sublayer was handed, not just the last one
            const row_bytes = B * c.hidden * 2;
            if (s.dbg) |g| if (g.layers != 0) try copyOut(s, g.layers, row_bytes, b.h);
            const rt0 = rt;
            for (s.w.layers, 0..) |l, i| {
                try s.layer(st, &b, l, i, r);
                if (s.dbg) |g| if (g.layers != 0) try copyOut(s, g.layers + (i + 1) * row_bytes, row_bytes, b.h);
                // the row block the next layer was handed: the same bytes `conv_mlp_out_i` holds, read a
                // second time where the following layer's input sits
                try stageLayer(s, i, "block_hidden_{d}", &.{.{ .ptr = b.h, .cols = c.hidden }}, B, c.hidden, .bf16);
            }
            // The head and the selector read the block's rows 1..7, not 0..6: row r sits at position
            // p+r and proposes the token at p+r, so row 0 only re-predicts the anchor. `reference.py`'s
            // `propose` heads `hidden[:, -block+1:]` for the same reason; starting at row 0 lags every
            // proposal by one slot, which reads as chance agreement rather than as an error.
            var tL: u64 = 0;
            var tH: u64 = 0;
            var tS: u64 = 0;
            if (s.timing) {
                try s.stream.synchronize();
                tL = nowNs(s.io);
                s.t_layers += tL - rt;
                rt = tL;
            }
            try rmsnorm(s, b.h + c.hidden * 2, s.w.norm, b.hn, rows);
            try stageNamed(s, "final_norm_block", &.{.{ .ptr = b.hn, .cols = c.hidden }}, rows, c.hidden, .bf16);
            try headTopk(s, b.hn, rows, b.part, b.cand, b.unary, b.lg, null);
            // the head's two tables: the top-16 ids one row, and their fp32 logits. Ids first, because
            // that entry carries the head's clock; the values are read back from the same landing.
            try stageNamed(s, "logits_top16_ids", &.{.{ .ptr = b.cand, .cols = c.topk }}, rows, c.topk, .u32);
            try stageNamed(s, "logits_top16_vals", &.{.{ .ptr = b.unary, .cols = c.topk }}, rows, c.topk, .f32);
            // the head's whole-vocabulary logits, all 248,320 a row: the GEMM apart from the top-k
            try stageNamed(s, "logits_full", &.{.{ .ptr = b.lg, .cols = c.vocab }}, rows, c.vocab, .f32);
            if (s.timing) {
                try s.stream.synchronize();
                tH = nowNs(s.io);
            }
            try select(s, b.hn, rows, b.cand, b.unary, b.err, r.anchor, b.prop);
            try stageNamed(s, "proposals", &.{.{ .ptr = b.prop, .cols = 1 }}, rows, 1, .u32);
            if (s.timing) {
                try s.stream.synchronize();
                tS = nowNs(s.io);
            }
            // the proposals are read back on the host, so the round's kernels must have landed first:
            // a blocking DtoH copy does not order itself after work queued on a non-blocking stream
            if (s.timing) {
                const t1 = nowNs(s.io);
                s.t_tail += t1 - rt;
                s.t_rounds += 1;
            }
            if (s.timing) {
                std.log.info("draft2 stages: layers {d:.1} ms, head {d:.1} ms, select {d:.1} ms ({d} ctx rows, {d} rows)", .{
                    @as(f64, @floatFromInt(tL - rt0)) / 1e6,
                    @as(f64, @floatFromInt(tH - tL)) / 1e6,
                    @as(f64, @floatFromInt(tS - tH)) / 1e6,
                    r.ctx_len,
                    rows,
                });
            }
            if (s.timing and s.t_rounds >= 16) {
                const ms = struct {
                    fn f(v: u64) f64 {
                        return @as(f64, @floatFromInt(v)) / 1e6;
                    }
                }.f;
                const n = @as(f64, @floatFromInt(s.t_rounds));
                std.log.info("draft2 time: {d:.1} ms/round = layers {d:.1} (fuse {d:.1}, kv {d:.1}) + tail {d:.1} | ctx {d} rows, block {d}", .{
                    ms(s.t_layers + s.t_tail) / n, ms(s.t_layers) / n, ms(s.t_fuse) / n, ms(s.t_kv) / n, ms(s.t_tail) / n, r.ctx_len, rows,
                });
                s.t_fuse = 0;
                s.t_kv = 0;
                s.t_layers = 0;
                s.t_tail = 0;
                s.t_rounds = 0;
            }
        }
        var held: [max_block - 1]u32 = @splat(0);
        var fault: Fault = .{};
        try s.stream.synchronize();
        try st.scratch.download(@intCast(b.prop - st.scratch.ptr), std.mem.sliceAsBytes(held[0..rows]));
        try st.scratch.download(@intCast(b.err - st.scratch.ptr), std.mem.asBytes(&fault));
        // A codebook index the selector refused outranks the proposals: a round is all of its
        // positions or none, and an index at or past the vocabulary is a layout fault, not a token
        // the drafter got wrong. Both codebooks are `[vocab, rank]`, so nothing legitimate produces
        // one — see `tf_fxd2_select`'s guard.
        if (fault.flag != 0) {
            std.log.err("draft2 select: {s}[{d}] at block step {d} (position {d}) is past the {d}-token vocabulary; refusing the round", .{
                fault.codebook(), fault.index, fault.position, r.position + 1 + @as(u64, fault.position), c.vocab,
            });
            return error.SelectorIndexOutOfVocab;
        }
        if (std.mem.indexOfScalar(u32, held[0..rows], bad_proposal) != null) return error.SelectorIndexOutOfVocab;
        @memcpy(out, held[0..rows]);
        st.end = r.position + B;
        // every layer's ring now holds the prefix's keys and values at their own positions; the
        // next round reuses them across [kv_lo, kv_end) and projects only what the span does not
        // cover. Set here, after the round's kernels landed, so a failed round vouches for nothing.
        st.kv_lo = r.position - r.ctx_len;
        st.kv_end = r.position;
    }

    /// One layer of the block: input norm and conv, q/k/v of the block's rows plus the prefix's own,
    /// the block attention, the output conv, then the MLP with its own conv (`reference.py`'s
    /// `DraftLayer.forward`, step for step).
    fn layer(s: *Self, st: *State, b: *const Bufs, l: Layer, i: usize, r: Round) !void {
        const c = s.c;
        const B = c.block;
        const H = c.hidden;
        const qw = c.qWidth();
        const kvw = c.kvWidth();
        const dyn = c.dynamic();
        const pos: c_longlong = @intCast(r.position);
        // the context ends one position before the anchor's own row: row 0 of the block is the anchor,
        // embedded and rotated at `position`, and duplicating that position in the keys phases every
        // context key one step late.
        const lo: c_longlong = @intCast(r.position - r.ctx_len);
        // attention: norm, prepare, project, rotate, attend, finish
        try rmsnorm(s, b.h, l.input_norm, b.x, B);
        try dense(s, b.x, l.attn_conv, b.dyn, dyn, H, B);
        try dynConv(s, b.x, b.dyn, l.attn_base, 0, b.xin, 0);
        try stageLayer(s, i, "conv_attn_in_{d}", &.{.{ .ptr = b.xin, .cols = H }}, B, H, .bf16);
        // the block's attention projections: one launch each for all B rows, so a weight row streams
        // once a layer instead of once a row (`denseBatch`'s bytes are `dense`'s, bit for bit)
        try projBatch(s, b.xin, l.q, b.qraw, qw, H, B, b.sums);
        try projBatch(s, b.xin, l.k, b.kraw, kvw, H, B, b.sums);
        try projBatch(s, b.xin, l.v, b.vb, kvw, H, B, b.sums);
        // q, k and v side by side, before the per-head norm and the rotation: the projections the
        // block's attention is built out of
        try stageLayer(s, i, "qkv_{d}", &.{ .{ .ptr = b.qraw, .cols = qw }, .{ .ptr = b.kraw, .cols = kvw }, .{ .ptr = b.vb, .cols = kvw } }, B, qw + 2 * kvw, .bf16);
        try normRope(s, b.qraw, l.q_norm, b.q, qw, c.heads, pos, B);
        try normRope(s, b.kraw, l.k_norm, b.kb, kvw, c.kv_heads, pos, B);
        // the prefix's keys and values, into this layer's ring at the positions they were captured at
        try s.prefix(st, b, l, i, r);
        try attn(s, st, i, b, lo, r.ctx_len, B);
        // `attn_i`'s clock covers this layer's prefix k/v projection as well as the attention: the
        // engine projects the prefix once a layer, and the two cannot be separated without a second
        // copy of the ring. The tensor is the attention's own output.
        try stageLayer(s, i, "attn_{d}", &.{.{ .ptr = b.att, .cols = qw }}, B, qw, .bf16);
        try projBatch(s, b.att, l.o, b.o, H, qw, B, b.sums);
        // the output projection's own rows: `attn_i` is the attention before `o_proj`
        try stageLayer(s, i, "attn_proj_{d}", &.{.{ .ptr = b.o, .cols = H }}, B, H, .bf16);
        try dynConv(s, b.o, b.dyn, l.attn_base, b.h, b.h2, 1);
        try stageLayer(s, i, "conv_attn_out_{d}", &.{.{ .ptr = b.h2, .cols = H }}, B, H, .bf16);
        // mlp: norm, prepare, gate/up/silu, down, finish
        try rmsnorm(s, b.h2, l.post_norm, b.x, B);
        try dense(s, b.x, l.mlp_conv, b.dyn, dyn, H, B);
        try dynConv(s, b.x, b.dyn, l.mlp_base, 0, b.xin, 0);
        try stageLayer(s, i, "conv_mlp_in_{d}", &.{.{ .ptr = b.xin, .cols = H }}, B, H, .bf16);
        try projBatch(s, b.xin, l.gate, b.gate, c.intermediate, H, B, b.sums);
        try projBatch(s, b.xin, l.up, b.up, c.intermediate, H, B, b.sums);
        try siluMul(s, b.gate, b.up, b.act, B * c.intermediate);
        try projBatch(s, b.act, l.down, b.o, H, c.intermediate, B, b.sums);
        try stageLayer(s, i, "mlp_{d}", &.{.{ .ptr = b.o, .cols = H }}, B, H, .bf16);
        try dynConv(s, b.o, b.dyn, l.mlp_base, b.h2, b.h, 1);
        try stageLayer(s, i, "conv_mlp_out_{d}", &.{.{ .ptr = b.h, .cols = H }}, B, H, .bf16);
    }

    /// The layer's cross-attention context: the prefix's fused tap rows, `ctx_chunk` rows at a time,
    /// out of the round's fused ring, through the k/v projections and the per-head norm and rotation
    /// at each row's **own** position, into this layer's ring at those positions.
    ///
    /// Chunking is exact rather than approximate: the projections are row-wise, and the
    /// norm-plus-rotation is per head per row, so a chunk boundary changes no byte of the result — it
    /// only bounds the scratch a state needs to `ctx_chunk` rows instead of one window's.
    /// `reference.py` rotates the context keys at the positions they were captured at
    /// (`ctx_positions`), not at zero: giving every prefix key the same rotation destroys the q/k
    /// geometry the taps were trained against.
    ///
    /// The fusion itself is not here: it is `fusePrefix`'s, once a round, because its output does not
    /// depend on the layer and fusing per layer would pay for it five times over.
    fn prefix(s: *Self, st: *State, b: *const Bufs, l: Layer, i: usize, r: Round) !void {
        const c = s.c;
        const H = c.hidden;
        const kvw = c.kvWidth();
        const lo: u64 = r.position - r.ctx_len;
        const hi: u64 = r.position;
        // the first position the ring does not hold for every layer: a row's keys and values are a
        // function of its own position's fused row alone, so the span [kv_lo, kv_end) a previous
        // round projected is reused under the fused ring's own rule (`reuseFrom`)
        const from: u64 = reuseFrom(lo, hi, st.kv_lo, st.kv_end);
        var done: usize = 0;
        var t = nowNs(s.io);
        while (done < r.ctx_len) {
            const n = @min(ctx_chunk, r.ctx_len - done);
            const at: u64 = lo + @as(u64, @intCast(done));
            // a chunk entirely before `from` is already in the ring at its positions: nothing to
            // project, and only layer 0's debug dump still wants its fused bytes
            const stale: bool = at + n <= from;
            if (!stale) try copyFused(s, st, at, n, b.ctx);
            if (i == 0) {
                if (s.dbg) |g| {
                    if (g.ctx != 0) {
                        if (g.ctx_rows < done + n) return error.DebugCtxTooSmall;
                        // the dump holds the whole prefix the round read, covered rows included
                        if (stale) try copyFused(s, st, at, n, b.ctx);
                        try copyOut(s, g.ctx + done * H * 2, n * H * 2, b.ctx);
                    }
                }
            }
            if (!stale) {
                try projRows(s, b.ctx, l.k, b.kcr, kvw, H, n, b.sums);
                try projRows(s, b.ctx, l.v, b.vc, kvw, H, n, b.sums);
                try normRope(s, b.kcr, l.k_norm, b.kc, kvw, c.kv_heads, @intCast(at), n);
                try ringPut(s, b.kc, b.vc, s.ringK(st, i), s.ringV(st, i), kvw, @intCast(at), n);
            }
            if (s.timing) {
                const t1 = nowNs(s.io);
                s.t_kv += t1 - t;
                t = t1;
            }
            done += n;
        }
    }

    /// The prefix's fused rows for this round: `tf_fxd2_fuse` over the positions the ring does not
    /// already hold, `ctx_chunk` rows a launch, each into its own position's slot.
    ///
    /// The kernel reads all 65 MB of `fc` a row, so fusing inside the layer loop streamed `fc` five
    /// times over one prefix for one answer; fusing once a round is five times less, and fusing only
    /// the positions the last round did not is the rest — the target accepts a few positions a round,
    /// so consecutive prefixes share all but those. Nothing here depends on a layer, and a position's
    /// tap rows are the same bytes every time they are fused, so reading a row an earlier round wrote
    /// is the same result as fusing it again.
    ///
    /// The ring is `window` slots and a prefix is at most a window long (`draft` refuses
    /// `ContextPastWindow`), so a span cannot alias its own slots, and a row a round still needs is
    /// overwritten only by a position a window ahead of it — which a prefix that short cannot fuse.
    fn fusePrefix(s: *Self, st: *State, b: *const Bufs, r: Round) !void {
        const c = s.c;
        const H = c.hidden;
        const k = c.n_taps * H;
        const lo: u64 = r.position - r.ctx_len;
        const hi: u64 = r.position;
        var p: u64 = fuseFrom(lo, hi, st.fused_lo, st.fused_end);
        var t = nowNs(s.io);
        while (p < hi) {
            const n: usize = @intCast(@min(@as(u64, ctx_chunk), hi - p));
            const src = r.ctx + (p - lo) * k * 2;
            // the destination wraps at most once a chunk, because the ring is a window wide and a
            // chunk is `ctx_chunk`: two launches over one chunk are the same bytes as one, the
            // kernel being strictly row-wise
            const slot: usize = @intCast(p % c.window);
            const head = @min(n, c.window - slot);
            // the chunk's matmul, once, then the norm into the ring — which may wrap inside the
            // chunk, so the norm runs twice over one chunk's staged output rather than the weight
            // being streamed twice
            try fuseGemm(s, src, b.fus, n);
            try rmsnorm(s, b.fus, s.w.hidden_norm, st.fused.ptr + slot * H * 2, head);
            if (n > head) try rmsnorm(s, b.fus + head * H * 2, s.w.hidden_norm, st.fused.ptr, n - head);
            if (s.timing) {
                const t1 = nowNs(s.io);
                s.t_fuse += t1 - t;
                t = t1;
            }
            p += n;
        }
        // the span this round can vouch for: everything it read, fused now or by the round that did
        // it at the same position
        st.fused_lo = lo;
        st.fused_end = hi;
    }
};

// -----------------------------------------------------------------------------------------------
// The round's launches. Every argument list is the .cu source's, in order; a pointer is a device
// address, a count an `int` and a scale an `f32`.
// -----------------------------------------------------------------------------------------------

fn launch(s: *Draft, f: cuda.Function, grid: [3]u32, threads: u32, shared: u32, args: anytype) !void {
    var a: cuda.Args = .{};
    inline for (args) |value| a.add(value);
    try cuda.launch.launch(f, .{ .grid = .{ .x = grid[0], .y = grid[1], .z = grid[2] }, .block = .{ .x = threads }, .shared = shared }, s.stream, &a);
}

fn ci(x: usize) c_int {
    return @intCast(x);
}

/// One device-to-device copy on the round's own stream: queued, not waited on, so the round's single
/// synchronisation covers it too. `dst` is a borrowed span the module does not own — a caller's debug
/// buffer, or a staging row block in the round's own scratch.
fn copyOut(s: *Draft, dst: u64, len: usize, src: u64) !void {
    if (len == 0) return;
    // a borrowed view of the destination: `copyFrom` writes rows, it does not own them
    const view: cuda.memory.DeviceBuffer = .{ .d = s.d, .ptr = dst, .len = len, .borrowed = true };
    try view.copyFrom(0, src, len, s.stream.handle);
}

/// One stage of the round, named as it stands: no collector, no work (`cuda_draft2_stages.zig`).
fn stageNamed(s: *Draft, name: []const u8, parts: []const stage_dump.Part, rows: usize, cols: usize, dtype: stage_dump.Dtype) !void {
    const k = s.stg orelse return;
    try k.take(name, parts, rows, cols, dtype);
}

/// A stage with a clock and no tensor: the fusion, whose rows are not a block's.
fn stageMark(s: *Draft, name: []const u8) !void {
    const k = s.stg orelse return;
    try k.mark(name);
}

/// A layer's stage, `fmt` filled with the layer index (`conv_attn_in_{d}`).
fn stageLayer(s: *Draft, i: usize, comptime fmt: []const u8, parts: []const stage_dump.Part, rows: usize, cols: usize, dtype: stage_dump.Dtype) !void {
    const k = s.stg orelse return;
    var nb: [stage_dump.name_max]u8 = undefined;
    const name = try std.fmt.bufPrint(&nb, fmt, .{i});
    try k.take(name, parts, rows, cols, dtype);
}

/// The fused rows of positions `[at, at + n)` out of the round's fused ring, into `dst` in position
/// order: at most two copies, because the ring wraps once a window and a chunk is `ctx_chunk` rows.
///
/// This is the whole of what a layer reads of the fusion, and the bytes are the fusion's own — a
/// row's slot holds the row `fusePrefix` wrote for that position, never a partial or a neighbouring
/// one, so a chunk read from here is what fusing the chunk would have produced.
fn copyFused(s: *Draft, st: *State, at: u64, n: usize, dst: u64) !void {
    const row = s.c.hidden * 2;
    const first: usize = @intCast(at % s.c.window);
    const head = @min(n, s.c.window - first);
    try copyOut(s, dst, head * row, st.fused.ptr + first * row);
    if (n > head) try copyOut(s, dst + head * row, (n - head) * row, st.fused.ptr);
}

/// The position a round's fusion starts at, `[p, hi)`, given the prefix it needs and the span the
/// ring holds: the first position the ring does not hold, when the prefix still covers what the
/// ring does hold, and the prefix's own first position when it does not.
///
/// The two cases the ring's span cannot cover, and why they are a miss rather than a reuse:
/// a prefix that starts *before* `fused_lo` needs rows no round fused (a first round, a prefix that
/// grew past its window), and a prefix that ends at or before `fused_end` is a round the target
/// rewound — its rows may have been re-derived from different tokens, and the anchor is one of
/// them. Both fuse the whole prefix, which is always correct, at the cost of the round's saving.
fn fuseFrom(lo: u64, hi: u64, fused_lo: u64, fused_end: u64) u64 {
    return if (lo >= fused_lo and hi > fused_end) @max(lo, fused_end) else lo;
}

/// Where a round's k/v projection starts: the fused ring's rule over the span of positions the
/// ring already holds for every layer. A row's keys and values are a function of its own
/// position's fused row alone, so covered rows are the same bytes a re-projection would produce,
/// and the two cases `fuseFrom` refuses — a prefix that starts before the covered span, and one
/// that ends inside it (a rewind) — refuse here too.
fn reuseFrom(lo: u64, hi: u64, kv_lo: u64, kv_end: u64) u64 {
    return fuseFrom(lo, hi, kv_lo, kv_end);
}

/// `glm_fuse_dot(X, ldx, W, OUT, M, H, K)`: `[rows, K] x [K, hidden]^T` into bf16 `rows x hidden`,
/// grid `hidden / 64` — one CTA a 64-column tile, every row of the chunk inside it.
///
/// `taps` is the first of `rows` contiguous `n_taps * hidden` rows: the prefix's rows from an
/// arbitrary position, since `fusePrefix` fuses only the ones the ring is missing. `rows` is a chunk
/// of the context, so it may not outrun the scratch's `ctx_chunk`; one launch reads all of `fc`
/// exactly once, whatever `rows` is.
///
/// The arithmetic contract is the fused kernel's, split at the module boundary the reference has:
/// a scalar `fmaf` walk over K in order (`glm_fuse_dot`'s inner loop is the old row kernel's, with
/// the weight's reuse fixed rather than its order reassociated), rounded once to bf16 — `rbf` of the
/// accumulator — then `rmsnorm` over those bf16 values with `hidden_norm`, in `block_sum_serial`'s
/// order. Every stage of it is the old kernel's arithmetic, bit for bit.
fn fuseGemm(s: *Draft, taps: u64, tmp: u64, rows: usize) !void {
    if (rows == 0) return;
    if (rows > ctx_chunk) return error.ChunkPastScratch;
    const c = s.c;
    const k = c.n_taps * c.hidden;
    try launch(s, s.fuse_dot, .{ @intCast(c.hidden / 64), 1, 1 }, 256, fuse_dot_shared, .{
        taps, @as(c_longlong, ci(k)), s.w.fc, tmp, ci(rows), ci(c.hidden), ci(k),
    });
}

/// tf_fxd2_rmsnorm(X, W, OUT, H, eps): grid (rows), 256 threads.
fn rmsnorm(s: *Draft, x: u64, w: u64, out: u64, rows: usize) !void {
    try launch(s, s.fns.rmsnorm, .{ @intCast(rows), 1, 1 }, 256, 0, .{ x, w, out, ci(s.c.hidden), s.c.eps });
}

/// tf_q35d_norm_rope(X, W, OUT, heads, stride, pos0, eps, theta): grid (rows * heads), one warp a head.
fn normRope(s: *Draft, x: u64, w: u64, out: u64, stride: usize, heads: usize, pos0: c_longlong, rows: usize) !void {
    try launch(s, s.fns.norm_rope, .{ @intCast(rows * heads), 1, 1 }, 32, 0, .{ x, w, out, ci(heads), ci(stride), pos0, s.c.eps, s.c.theta });
}

/// tf_q35d_ring_put(K, V, RK, RV, width, pos0, W): grid (rows), 256 threads.
fn ringPut(s: *Draft, k: u64, v: u64, rk: u64, rv: u64, width: usize, pos0: c_longlong, rows: usize) !void {
    try launch(s, s.fns.ring_put, .{ @intCast(rows), 1, 1 }, 256, 0, .{ k, v, rk, rv, ci(width), pos0, ci(s.c.ringRows()) });
}

/// tf_q35d_dyn_conv(X, DYN, BASE, RES, OUT, D, group, branch): grid (rows), 256 threads.
fn dynConv(s: *Draft, x: u64, dyn_w: u64, base: u64, res: u64, out: u64, branch: usize) !void {
    try launch(s, s.fns.dyn_conv, .{ @intCast(s.c.block), 1, 1 }, 256, 0, .{ x, dyn_w, base, res, out, ci(s.c.hidden), ci(s.c.group), ci(branch) });
}

/// tf_fxd2_attn(Q, KB, VB, RK, RV, rows, heads, kv_heads, W, begin, pos0, window, ctx, OUT):
/// grid (rows, heads), one warp a (row, head).
///
/// The ring half of the kernel scans `[max(begin, pos0 + m - window + 1), pos0 + ctx)` for block row
/// `m`, so a round hands it `pos0 = begin = ` the context's first position and `ctx = ctx_len`: the
/// kernel then reads the prefix's ring rows and nothing else. (Its per-row window still lets a context
/// of a full window through: `pos0 + m - window + 1 <= pos0` for every block row `m < window`.)
///
/// Three kernels answer for one shape: `TF_FLASHNEXT_ATTN_SPLIT=1` takes the split-KV tensor-core
/// pair (`attnSplit`), else the tiled kernel below, else — under `TF_FLASHNEXT_ATTN_LEGACY` — the
/// one-warp-a-(row, head) entry. The first is not bit-identical to the other two by construction (this
/// file's header); the other two are bit-identical to each other.
fn attn(s: *Draft, st: *State, i: usize, b: *const Bufs, pos0: c_longlong, ctx_len: usize, rows: usize) !void {
    const c = s.c;
    // The tiled kernel needs one warp per (row, head) in a KV group — 32 warps, 1024 threads — and a
    // warp per (row, head) is exactly what a KV group holds. The split pair makes the same assumption
    // from the other side: a warp a query head, the block's rows in its m16 tile.
    const warps = rows * (c.heads / c.kv_heads);
    if (s.attn_split) |*sp| {
        if (warps == 32) return attnSplit(s, sp, st, i, b, pos0, ctx_len, rows);
    }
    if (!s.attn_legacy and warps == 32) {
        return launch(s, s.fns.attn_tile, .{ @intCast(c.kv_heads), 1, 1 }, 1024, 2 * 64 * 128 * 2, .{
            b.q,      b.kb,         b.vb,           s.ringK(st, i),   s.ringV(st, i),
            ci(rows), ci(c.heads),  ci(c.kv_heads), ci(c.ringRows()), pos0,
            pos0,     ci(c.window), ci(ctx_len),    b.att,
        });
    }
    try launch(s, s.fns.attn, .{ @intCast(rows), @intCast(c.heads), 1 }, 32, 0, .{
        b.q,      b.kb,         b.vb,           s.ringK(st, i),   s.ringV(st, i),
        ci(rows), ci(c.heads),  ci(c.kv_heads), ci(c.ringRows()), pos0,
        pos0,     ci(c.window), ci(ctx_len),    b.att,
    });
}

/// The split-KV tensor-core attention: `tf_fxd2_attn_split` over the context's chunks into the round's
/// partials, then `tf_fxd2_attn_split_merge` into the same bf16 row block `tf_fxd2_attn_tile` writes.
///
/// The key space is the logical one — the context's `ctx_len` ring rows, then the block's own `rows`
/// keys — so a chunk may straddle the two, which is why the kernel takes both rings and both block
/// buffers. `attnSplitPlan` picks the chunk count; the first launch is grid (chunks, kv_heads) with one
/// warp a query head, the second is one warp a (row, head) line.
fn attnSplit(s: *Draft, sp: *const AttnSplit, st: *State, i: usize, b: *const Bufs, pos0: c_longlong, ctx_len: usize, rows: usize) !void {
    const c = s.c;
    const plan = attnSplitPlan(ctx_len + rows);
    try launch(s, sp.partial, .{ @intCast(plan.nch), @intCast(c.kv_heads), 1 }, @intCast(32 * (c.heads / c.kv_heads)), attn_split_smem, .{
        b.q,      b.kb,          b.vb,           s.ringK(st, i),   s.ringV(st, i),
        ci(rows), ci(c.heads),   ci(c.kv_heads), ci(c.ringRows()), pos0,
        pos0,     ci(c.window),  ci(ctx_len),    ci(plan.ck),      b.attn_pm,
        b.attn_pl, b.attn_po,
    });
    const lines = rows * c.heads;
    try launch(s, sp.merge, .{ @intCast((lines + 3) / 4), 1, 1 }, 128, 0, .{
        b.attn_pm, b.attn_pl, b.attn_po, b.att, ci(rows), ci(c.heads), ci(plan.nch),
    });
}

/// `Y[r, j] = X[r, :] @ W[j, :]`, bf16 in and out with fp32 sums in a fixed order
/// (`qwen35_bf16_rows.cu`'s `tf_q35_dense_bf16`: grid (n, rows), 256 threads).
///
/// One CTA an output element, so the weight row a column streams once a row. For the block's own
/// projections that is the whole of a layer's DRAM traffic times the block: `denseBatch` is the same
/// dot with the block's rows in one CTA, and the same bytes out.
fn dense(s: *Draft, x: u64, w: u64, out: u64, n: usize, k: usize, rows: usize) !void {
    return s.rows.denseRows(s.stream, x, w, out, rows, n, k);
}

/// `Y[r, j] = X[r, :] @ W[j, :]` for the block's `rows` at once (`qwen35_bf16_rows.cu`'s
/// `tf_q35_dense_bf16_batch`: grid (n, 1), 256 threads, no shared memory).
///
/// Bit-identical to `dense` for every (row, j), so the kernels after it — the per-head norm and
/// rotation, the silu-mul, the dynamic convolution — read exactly the bytes they read before.
fn denseBatch(s: *Draft, x: u64, w: u64, out: u64, n: usize, k: usize, rows: usize) !void {
    if (rows <= 16) return s.rows.denseBatch(s.stream, x, w, out, rows, n, k);
    return s.rows.denseRows(s.stream, x, w, out, rows, n, k);
}

/// A block-FP8 projection for `rows` rows: the lane matmul over its codes and scale tiles, K sliced
/// as `qmmf.splitK` says for the shape and reduced when the plan asks (`Lane.matmul`).
///
/// The output is bf16 exactly as `dense`'s is — the kernel accumulates fp32 and rounds once a row —
/// so every stage after a projection reads the buffer it always read, at the width it always had.
fn projQ(s: *Draft, x: u64, q: Q, out: u64, rows: usize) !void {
    const lane = s.lane orelse return error.DrafterPrecisionMismatch;
    const w = q.weight();
    const part: u64 = if (s.qpart) |b| b.ptr else 0;
    if (lane.partBytes(rows, w) > (if (s.qpart) |b| b.len else 0)) return error.DrafterPartTooSmall;
    try lane.matmul(s.stream, x, w.k, rows, w, out, part);
}

/// An affine-4 projection for `rows` rows: the input's 64-value group sums (`tf_group_sums_rows`)
/// into the shared scratch, then qmm_group's tile over the packed words (`cuda.qlinear`'s
/// `Linear.decode`), which is the same arithmetic gemma4's assistant runs its whole projection set
/// through.
///
/// The decode's own kernels tile sixteen rows, so a prefix chunk of `ctx_chunk` (64) rows is
/// projected sixteen at a time: the sums of the whole chunk are computed once (a row's groups are a
/// function of that row), and each tile reads its own sixteen rows of them — the layout
/// `tf_group_sums_rows` writes is `[row, k / 64]`, so tile `t`'s sums start at
/// `t * 16 * (k / 64)` floats. Chunking is exact, as it is for `dense`: every row of the output is
/// the row's own dot, rounded once to bf16.
fn projA4(s: *Draft, x: u64, q: cuda.qlinear.Affine4, sums: u64, out: u64, rows: usize) !void {
    if (rows == 0) return;
    const a4 = if (s.a4) |*a| a else return error.DrafterPrecisionMismatch;
    const act = s.act orelse return error.DrafterPrecisionMismatch;
    try act.groupSums(s.stream, x, q.k, sums, rows, q.k);
    const lin: cuda.qlinear.Linear = .{ .affine4 = a4 };
    var at: usize = 0;
    while (at < rows) : (at += cuda.qlinear.Affine4Kernels.max_rows) {
        const n = @min(cuda.qlinear.Affine4Kernels.max_rows, rows - at);
        try lin.decode(s.stream, cuda.qlinear.Weight{ .affine4 = q }, .{
            .x = x + at * q.k * 2,
            .sums = sums + at * (q.k / 64) * 4,
        }, out + at * q.n * 2, n);
    }
}

/// One of the seven quantized groups' projections, over the block's rows at once: bf16 takes the row
/// batch kernel, unchanged; fp8 takes the lane matmul; affine4 takes the group sums and qmm_group's
/// tile. `sums` is the round's group-sums scratch, read only by the affine4 arm.
fn projBatch(s: *Draft, x: u64, l: Lin, out: u64, n: usize, k: usize, rows: usize, sums: u64) !void {
    switch (l) {
        .bf16 => |w| try denseBatch(s, x, w, out, n, k, rows),
        .fp8 => |q| try projQ(s, x, q, out, rows),
        .affine4 => |q| try projA4(s, x, q, sums, out, rows),
    }
}

/// The same for the prefix's chunked rows, whose bf16 kernel is the per-row `dense`.
fn projRows(s: *Draft, x: u64, l: Lin, out: u64, n: usize, k: usize, rows: usize, sums: u64) !void {
    switch (l) {
        .bf16 => |w| try dense(s, x, w, out, n, k, rows),
        .fp8 => |q| try projQ(s, x, q, out, rows),
        .affine4 => |q| try projA4(s, x, q, sums, out, rows),
    }
}

/// tf_fxd2_silu_mul(GATE, UP, OUT, n): one thread an element.
fn siluMul(s: *Draft, gate: u64, up: u64, out: u64, n: usize) !void {
    try launch(s, s.fns.silu_mul, .{ @intCast((n + 255) / 256), 1, 1 }, 256, 0, .{ gate, up, out, ci(n) });
}

/// `out[r] = table[ids[r]]`, a bit copy a row (`tf_q35_embed_bf16`: grid (rows), 256 threads).
fn embed(s: *Draft, ids: u64, out: u64, rows: usize) !void {
    return s.rows.embedRows(s.stream, ids, s.target.embed, out, rows, s.c.hidden, 0);
}

/// The head, two passes: `tf_fxd2_headtile(X, HEAD, PARTIAL, H, V, topk, rows, tile)` on grid
/// (tiles) — one CTA a tile, looping the block's rows so the tile's weights stream once — then
/// `tf_fxd2_headmerge(PARTIAL, IDS, VAL, tiles, rows, topk)` on grid (rows);
/// 256 threads each, `part` between them a `[tiles, rows, topk]` table of candidates.
///
/// The split is occupancy, not arithmetic: the scan reads 1.27 GB of `lm_head` a round, and one CTA
/// a row is seven CTAs of the card's twenty SMs, which measured 93 ms against a 5-15 ms band. The
/// tiles are `head_tile` entries each, so `tiles` CTAs stream the head once at a grid the card can
/// fill; a CTA's list covers a 1,024-entry slice, which is enough headroom over `topk` that
/// the merge pass sees every entry that could be in the row's top-k.
///
/// What the passes must reproduce is the single-pass form's answer (`tf_fxd2_head_topk`): the head's
/// fp32 logits, the top `topk` a row descending, ids and values as `[rows, topk]` tables the
/// selector walks by step. A logit that ties across a tile boundary orders by which list the merge
/// read first, which is the same caveat `fxd2_insert` already carries for threads.
fn headTopk(s: *Draft, x: u64, rows: usize, part: u64, ids: u64, val: u64, lg: u64, stage: ?HeadStage) !void {
    const c = s.c;
    // `cand` and `unary` are booked for the block's first `block - 1` rows and no more: a row past
    // that writes past the scratch, and a caller that scored eight rows would be as wrong as one
    // that scored none. `part` is booked for `rows` the same way. A batch's `rows` can be `S *
    // (block - 1)`: the tensor-core block is BM = 16, so `lg` keeps one row a `rows`-wide table and
    // the grid's y dimension carries the row groups — a CTA's arithmetic is unchanged, so a batched
    // row's logits are bit-identical to the same row alone.
    if (rows == 0 or rows > max_batch * (c.block - 1)) return error.BadProposalCount;
    // `TF_FLASHNEXT_HEAD_FP8=1` (and a directory, refused at `open` otherwise): rank through the
    // quantised table and rescore the survivors in bf16. Null — the shipped arm — falls straight
    // through to the two passes below, which never see this field.
    if (s.hfp) |*h| return headRankFp8(s, h, x, rows, stage orelse h.est, ids, val, lg);
    if (s.ha4) |ha4| {
        const tiles = headTiles(c);
        const threads: u32 = 256;
        const hxs = s.head_xs.?;
        try launch(s, s.ha4_sums.?, .{ @intCast(rows), @intCast(c.hidden / 32), 1 }, 32, 0, .{
            x, hxs.ptr, ci(rows), ci(c.hidden),
        });
        const rows_t = (rows + 15) / 16;
        const cols_t = (c.vocab + 63) / 64;
        const sweep = @max(@as(usize, 1), @min(rows_t, (12 << 20) / (16 * c.hidden * 2)));
        const npad = (c.vocab + 127) / 128 * 128;
        try launch(s, s.qmm_fn.?, .{ @intCast(rows_t * cols_t), 1, 1 }, 128, 9472, .{
            x, hxs.ptr, ha4.w, ha4.s, ha4.b, lg, @as(u64, 0),
            ci(rows), ci(c.vocab), ci(c.hidden), @as(c_int, 1), ci(npad), ci(c.hidden), ci(sweep),
        });
        const slice_shared: usize = (threads + threads / 32) * c.topk * 8;
        try launch(s, s.ha4_topbf16.?, .{ @intCast(tiles), 1, 1 }, threads, @intCast(slice_shared), .{
            lg, part, ci(c.vocab), ci(c.topk), ci(rows), ci(head_tile),
        });
        const merge_shared = @as(usize, threads) * c.topk * 8;
        try launch(s, s.fns.head_merge, .{ @intCast(rows), 1, 1 }, threads, @intCast(merge_shared), .{
            part, ids, val, ci(tiles), ci(rows), ci(c.topk),
        });
        return;
    }
    const tiles = headTiles(c);
    const threads: u32 = 256;
    // the dot on glm_mm's tensor cores: [rows, H] x [V, H]^T into fp32 logits — one BM=16 block
    // (rows <= 7 fit it) streaming the tiled head once — then the slice top-k over those logits
    // and the merge, which is exactly the two thirds the old fused tile pass split into
    // TF_FLASHNEXT_HEAD_SPLIT=1: the head's three launches timed apart, because the whole stage is
    // 30% of a served round and "the head is the GEMM" has to be a measurement, not a reading.
    const split = std.c.getenv("TF_FLASHNEXT_HEAD_SPLIT") != null;
    var t_gemm: i128 = 0;
    var t_topk: i128 = 0;
    if (split) try s.stream.synchronize();
    var t0: i128 = if (split) nowNs(s.io) else 0;
    try launch(s, s.m16, .{ @intCast((c.vocab + 63) / 64), @intCast((rows + 15) / 16), 1 }, 128, m16Shared(), .{
        x,                      @as(c_longlong, @intCast(c.hidden)), s.headw.ptr, @as(u64, 0), lg, @as(u64, 0),
        @as(c_int, 1),          @as(c_int, @intCast(rows)),          @as(c_int, @intCast(c.vocab)),
        @as(c_int, @intCast(c.hidden)), @as(c_int, 1),
    });
    if (split) {
        try s.stream.synchronize();
        const t1 = nowNs(s.io);
        t_gemm = t1 - t0;
        t0 = t1;
    }
    // one candidate list a thread plus one a warp: `tf_fxd2_topf32` publishes every thread's list
    const slice_shared: usize = (threads + threads / 32) * c.topk * 8;
    try dumpHead(s, x, lg, rows);
    if (split) {
        try s.stream.synchronize();
        t0 = nowNs(s.io);
    }
    try launch(s, s.fns.topf32, .{ @intCast(tiles), 1, 1 }, threads, @intCast(slice_shared), .{
        lg, part, ci(c.vocab), ci(c.topk), ci(rows), ci(head_tile),
    });
    if (split) {
        try s.stream.synchronize();
        const t1 = nowNs(s.io);
        t_topk = t1 - t0;
        t0 = t1;
    }
    const merge_shared = @as(usize, threads) * c.topk * 8;
    try launch(s, s.fns.head_merge, .{ @intCast(rows), 1, 1 }, threads, @intCast(merge_shared), .{
        part, ids, val, ci(tiles), ci(rows), ci(c.topk),
    });
    if (split) {
        try s.stream.synchronize();
        const t1 = nowNs(s.io);
        std.log.info("headsplit: gemm {d:.3} ms, topk {d:.3} ms, merge {d:.3} ms, bytes {d:.1} MB", .{
            @as(f64, @floatFromInt(t_gemm)) / 1e6,
            @as(f64, @floatFromInt(t_topk)) / 1e6,
            @as(f64, @floatFromInt(t1 - t0)) / 1e6,
            @as(f64, @floatFromInt(c.vocab * c.hidden * 2)) / 1e6,
        });
    }
}

/// The head on `TF_FLASHNEXT_HEAD_FP8=1`, in five launches:
///
/// 1. `Lane.matmulF32` (`qmmf`'s `fp8g`): `[rows, H]` bf16 activations x the 128x128-block FP8 table
///    into `[rows, vocab]` fp32 logits — 636 MB of codes and 39.7 MB of scale tiles read a round,
///    against the bf16 table's 1.27 GB, over the same 3,880 output tiles. Needs no `part` at m = 7
///    (`bookHeadPart` grows it if a plan ever does).
/// 2. `tf_fxd2_rank_tile(X, PART, V, kcov, rows, tile)`, grid (tiles, rows): a CTA's `kcov` best of
///    its `head_tile`-wide slice.
/// 3. `tf_fxd2_rank_merge(PART, IDS, tiles, rows, kcov, slots)`, grid (rows): the row's `kcov` ids.
/// 4. `tf_fxd2_rescore(IDS, X, HEAD, OUT, n, kcov, K)`: the exact bf16 logit of each survivor, from
///    the caller's own row-major head. This is the launch that makes the arm lossless: the fp8 table
///    only nominates, these 448 logits rank (see this file's header, and ledger §11).
/// 5. `tf_fxd2_rescore_top(RESC, IDS, ID, VAL, kcov, topk)`, grid (rows): the top `topk`, descending.
///
/// `ids` and `val` are the round's `[rows, topk]` tables — the selector's own, unchanged — and `lg`
/// is the same `[rows, vocab]` fp32 staging the shipped path writes, so a traced round and
/// `TF_FLASHNEXT_LG_DUMP` mean the same thing on both arms (the dump then holds the *fp8* logits,
/// which is what makes the rank's table inspectable apart from the rescore).
fn headRankFp8(s: *Draft, h: *HeadFp8, x: u64, rows: usize, stage: HeadStage, ids: u64, val: u64, lg: u64) !void {
    const c = s.c;
    const tiles = headTiles(c);
    const lane = if (s.lane) |*l| l else return error.DrafterPrecisionMismatch;
    const part = if (s.qpart) |b| b.ptr else @as(u64, 0);
    if (lane.partBytes(rows, h.w) > (if (s.qpart) |b| b.len else 0)) return error.DrafterPartTooSmall;
    // 1. the rank's GEMM, over the quantised table
    try lane.matmulF32(s.stream, x, c.hidden, rows, h.w, lg, part);
    // 2. one candidate list a tile
    try launch(s, h.rank_tile, .{ @intCast(tiles), @intCast(rows), 1 }, 256, @intCast(head_tile * 8), .{
        lg, stage.part, ci(c.vocab), ci(head_kcov), ci(rows), ci(head_tile),
    });
    // 3. the row's list, of the tiles' lists
    try launch(s, h.rank_merge, .{ @intCast(rows), 1, 1 }, 256, @intCast(headSlots(c) * 8), .{
        stage.part, stage.ids, ci(tiles), ci(rows), ci(head_kcov), ci(headSlots(c)),
    });
    // 4. the exact scores: one thread an (id, row), ascending K, one fp32 accumulator
    const n = rows * head_kcov;
    try launch(s, h.rescore, .{ @intCast((n + 127) / 128), 1, 1 }, 128, 0, .{
        stage.ids, x, s.target.head, stage.resc, ci(n), ci(head_kcov), ci(c.hidden),
    });
    // 5. the top `topk` of them, into the selector's tables
    try launch(s, h.rescore_top, .{ @intCast(rows), 1, 1 }, 32, @intCast(head_kcov * 8), .{
        stage.resc, stage.ids, ids, val, ci(head_kcov), ci(c.topk),
    });
    try dumpHead(s, x, lg, rows);
    try dumpFp8Head(s, h, rows, stage, ids, val);
}

/// `TF_FLASHNEXT_HEAD_DUMP=<dir>`: what the fp8 head hands the selector (`ids`, `val`) and what it
/// rescored (`h.est.ids`, `h.est.resc`), so a served round's head output can be checked against an
/// exact bf16 dot of the same `head_in.bf16` rows. Overwrites every round; pair it with `LG_DUMP`.
fn dumpFp8Head(s: *Draft, h: *HeadFp8, rows: usize, stage: HeadStage, ids: u64, val: u64) !void {
    const c = s.c;
    const p = std.c.getenv("TF_FLASHNEXT_HEAD_DUMP") orelse return;
    try s.stream.synchronize();
    const dir = std.mem.span(p);
    var nb: [512]u8 = undefined;
    const nk = rows * c.topk;
    const nb_ids = try s.gpa.alloc(u8, nk * 4);
    defer s.gpa.free(nb_ids);
    try cuda.memory.download(s.d, ids, nb_ids);
    try std.Io.Dir.cwd().writeFile(s.io, .{
        .sub_path = try std.fmt.bufPrint(&nb, "{s}/ids.u32", .{dir}),
        .data = nb_ids,
    });
    const nb_val = try s.gpa.alloc(u8, nk * 4);
    defer s.gpa.free(nb_val);
    try cuda.memory.download(s.d, val, nb_val);
    try std.Io.Dir.cwd().writeFile(s.io, .{
        .sub_path = try std.fmt.bufPrint(&nb, "{s}/val.f32", .{dir}),
        .data = nb_val,
    });
    const nc = rows * head_kcov;
    const rb = try s.gpa.alloc(u8, nc * 4);
    defer s.gpa.free(rb);
    try cuda.memory.download(s.d, stage.ids, rb);
    try std.Io.Dir.cwd().writeFile(s.io, .{
        .sub_path = try std.fmt.bufPrint(&nb, "{s}/rank_ids.u32", .{dir}),
        .data = rb,
    });
    const sb = try s.gpa.alloc(u8, nc * 4);
    defer s.gpa.free(sb);
    try cuda.memory.download(s.d, h.est.resc, sb);
    try std.Io.Dir.cwd().writeFile(s.io, .{
        .sub_path = try std.fmt.bufPrint(&nb, "{s}/resc.f32", .{dir}),
        .data = sb,
    });
}

/// `TF_FLASHNEXT_LG_DUMP=<dir>`: the head's input rows and its fp32 logits for row 0, so the GEMM and
/// the top-k can be checked apart from each other, on either arm (the fp8 arm's logits are its own
/// table's, which is what makes the rank inspectable apart from the rescore). Off unless set.
fn dumpHead(s: *Draft, x: u64, lg: u64, rows: usize) !void {
    const c = s.c;
    if (std.c.getenv("TF_FLASHNEXT_LG_DUMP")) |p| {
        try s.stream.synchronize();
        const dir = std.mem.span(p);
        var nb1: [512]u8 = undefined;
        var nb2: [512]u8 = undefined;
        const hb = try s.gpa.alloc(u8, rows * c.hidden * 2);
        defer s.gpa.free(hb);
        try cuda.memory.download(s.d, x, hb);
        const in_path = try std.fmt.bufPrint(&nb1, "{s}/head_in.bf16", .{dir});
        try std.Io.Dir.cwd().writeFile(s.io, .{ .sub_path = in_path, .data = hb });
        const lb = try s.gpa.alloc(u8, c.vocab * 4);
        defer s.gpa.free(lb);
        try cuda.memory.download(s.d, lg, lb);
        const lg_path = try std.fmt.bufPrint(&nb2, "{s}/logits_r0.f32", .{dir});
        try std.Io.Dir.cwd().writeFile(s.io, .{ .sub_path = lg_path, .data = lb });
    }
}

/// tf_fxd2_select(X, WPROJ, PRED, SUCC, CAND, UNARY, OUT, ERR, H, rank, topk, rows, vocab, anchor):
/// grid (1), 256 threads.
///
/// One block for the whole round, not one a row: the walk is serial in the step, so a block a row
/// would have to be told the previous blocks' choices, and the only thing a second block adds is a
/// second copy of the work. `rows` is the number of steps (the head's rows), which the kernel takes
/// as an argument because the launch geometry no longer says it.
fn select(s: *Draft, x: u64, rows: usize, ids: u64, val: u64, err: u64, anchor: u32, out: u64) !void {
    const c = s.c;
    // exactly the rows `cand`, `unary`, `prop` and `hn` are booked for (`place`'s `block - 1`): the
    // walk reads every one of them, and one more row is a read past the head's table
    if (rows != c.block - 1) return error.BadProposalCount;
    // A/B: TF_FLASHNEXT_NO_SELECTOR removes the path selector (per-slot argmax), leaving every
    // other stage of the round identical. Read per call so one binary serves both arms.
    const no_sel: c_int = if (std.c.getenv("TF_FLASHNEXT_NO_SELECTOR") != null) 1 else 0;
    try launch(s, s.fns.select, .{ 1, 1, 1 }, 256, 0, .{
        x,      s.w.hidden_proj, s.w.pred, s.w.succ, ids, val, out, err,
        ci(c.hidden), ci(c.rank), ci(c.topk), ci(rows), ci(c.vocab), @as(c_int, @intCast(anchor)), no_sel,
    });
}

// -----------------------------------------------------------------------------------------------
// Weights and the block's layout
// -----------------------------------------------------------------------------------------------

fn loadWeights(gpa: std.mem.Allocator, io: std.Io, s: *Draft, dir: []const u8) !Weights {
    const c = s.c;
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer core.checkpoint.cache.close(&ck);
    // The precision, resolved before a byte is booked: the caller's word if it gave one, else what
    // the checkpoint's own contents say — and a checkpoint whose halves disagree is refused here
    // rather than half-read (`DrafterPrecisionMismatch`), because a bf16 GEMM over e4m3 codes is a
    // round of noise that looks like a weak drafter.
    //
    // The affine4 arm is named by `affine4/manifest.json` and by nothing else: a 4-bit export keeps
    // the drafter's bf16 rows beside its tiles, so the tensors' own dtypes cannot tell it from the
    // as-published arm, and inferring it from anything softer (a missing `*_scale_inv`, a file next
    // to a tensor) is how a half-written export would be read as a whole one.
    const manifest = try readManifest(gpa, io, dir);
    defer if (manifest) |m| m.deinit();
    const scales_present = ck.has("layers.0.mlp.down_proj.weight_scale_inv") or
        ck.has("model.layers.0.mlp.down_proj.weight_scale_inv");
    if (manifest != null and scales_present) {
        std.log.err("drafter {s}: affine4/manifest.json beside fp8 `weight_scale_inv` tensors — two quantizations, one checkpoint", .{dir});
        return error.DrafterPrecisionMismatch;
    }
    // What the checkpoint holds, then what the config claims, then what the caller asked for: the
    // caller wins, an unstated config defers to the checkpoint, and any two of them disagreeing is
    // a refusal rather than a guess.
    const actual: Precision = if (manifest != null) .affine4 else if (scales_present) .fp8 else .bf16;
    const declared: ?Precision = if (s.c.declared) |d| switch (d) {
        .bf16 => .bf16,
        .fp8 => .fp8,
        .affine4 => .affine4,
    } else null;
    if (declared) |d| if (d != actual) {
        std.log.err("drafter {s}: config.json declares {s} weights, but its contents are {s}", .{ dir, d.name(), actual.name() });
        return error.DrafterPrecisionMismatch;
    };
    const p = s.want orelse declared orelse actual;
    if (p != actual) {
        std.log.err("drafter {s}: --drafter-precision {s}, but its contents are {s}", .{ dir, p.name(), actual.name() });
        return error.DrafterPrecisionMismatch;
    }
    s.precision = p;
    switch (p) {
        .bf16 => {},
        .fp8 => {
            s.lane = try cuda.qmmf.Lane.load(s.d, (try s.d.currentCapability()) / 10);
            if (s.lane) |*lane| {
                const part = qpartBytes(c, lane);
                if (part > 0) s.qpart = try cuda.DeviceBuffer.alloc(s.d, part);
            }
        },
        .affine4 => try s.loadAffine4(),
    }
    const arena_bytes = switch (p) {
        .bf16 => contract.bytes(c),
        // plus the 256-byte alignment of each of the extra scale/image bookings
        .fp8 => contract.fp8Bytes(c) + (64 << 10),
        .affine4 => contract.affine4Bytes(c) + (64 << 10),
    };
    // The manifest's tensor table, hoisted out of the layer loop: `readManifest` admitted nothing
    // but an object, and the arm is only affine4 when there is one.
    const doc: ?std.json.ObjectMap = if (manifest) |m| switch (m.value) {
        .object => |o| o,
        else => null,
    } else null;
    var w: Weights = .{ .arena = try cuda.DeviceBuffer.alloc(s.d, arena_bytes), .fc = 0, .hidden_norm = 0, .norm = 0, .hidden_proj = 0, .pred = 0, .succ = 0, .layers = &.{} };
    errdefer w.arena.free();
    w.layers = try gpa.alloc(Layer, c.layers);
    errdefer gpa.free(w.layers);

    // the six tensors outside the layers, in the contract's own order
    var want: [contract.max_tensors]contract.Tensor = undefined;
    var shape: [contract.max_tensors][4]usize = undefined;
    const top = contract.expected(c, &want, &shape);
    if (top != contract.top_count) return error.UnexpectedTensor;
    var at: [contract.top_count]u64 = undefined;
    for (0..top) |i| at[i] = try w.take(&ck, want[i].name, want[i].shape);
    w.fc, w.hidden_norm, w.norm = .{ at[0], at[1], at[2] };
    w.hidden_proj, w.pred, w.succ = .{ at[3], at[4], at[5] };

    var name_buf: [64]u8 = undefined;
    var shape_buf: [4]usize = undefined;
    for (w.layers, 0..) |*l, i| {
        var t: [contract.per_layer]u64 = @splat(0);
        // the seven quantized groups: one dispatch a projection, in the contract's own order
        var lin: [7]Lin = undefined;
        for (0..contract.per_layer) |k| {
            const e = try contract.layerTensor(c, i, k, &name_buf, &shape_buf);
            if (contract.quantized(k)) {
                lin[quantizedAt(k).?] = switch (p) {
                    .bf16 => .{ .bf16 = try w.take(&ck, e.name, e.shape) },
                    .fp8 => .{ .fp8 = try w.takeFp8(gpa, &ck, e.name, e.shape[0], e.shape[1]) },
                    .affine4 => .{ .affine4 = try takeAffine4(s, &w, &ck, dir, doc orelse return error.Affine4Manifest, e.name, e.shape) },
                };
                continue;
            }
            t[k] = try w.take(&ck, e.name, e.shape);
        }
        l.* = .{
            .input_norm = t[0],
            .post_norm = t[1],
            .q = lin[0],
            .k = lin[1],
            .v = lin[2],
            .o = lin[3],
            .q_norm = t[6],
            .k_norm = t[7],
            .gate = lin[4],
            .up = lin[5],
            .down = lin[6],
            .attn_base = t[11],
            .attn_conv = t[12],
            .mlp_base = t[13],
            .mlp_conv = t[14],
        };
    }
    // The contract is a closed set: a tensor the drafter does not name is a checkpoint this loader
    // does not understand, which is worse to half-read than to refuse.
    if (ck.unused() != 0) return error.UnexpectedTensor;
    return w;
}

/// `<dir>/affine4/manifest.json`, parsed, or null when the file is absent: the marker that makes a
/// checkpoint's seven quantized groups affine-4, and the table that says which tensors it tiles and
/// at what shape.
///
/// `format` and `group` are checked here rather than per tensor: a manifest of another format, or
/// of a group this engine's kernels do not tile (64 values a scale), is refused once, by name,
/// instead of tiling 35 tensors into a layout nothing reads.
fn readManifest(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !?std.json.Parsed(std.json.Value) {
    const path = try std.fs.path.join(gpa, &.{ dir, "affine4", "manifest.json" });
    defer gpa.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20)) catch |e| {
        if (e == error.FileNotFound) return null;
        return e;
    };
    defer gpa.free(text);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    errdefer parsed.deinit();
    const o = switch (parsed.value) {
        .object => |o| o,
        else => {
            std.log.err("affine4 drafter: {s}: a manifest, not a JSON value", .{path});
            return error.Affine4Manifest;
        },
    };
    const format = o.get("format") orelse {
        std.log.err("affine4 drafter: {s}: no `format`", .{path});
        return error.Affine4Manifest;
    };
    if (format != .string or !std.mem.eql(u8, format.string, "affine4")) {
        std.log.err("affine4 drafter: {s}: `format` is not \"affine4\"", .{path});
        return error.Affine4Manifest;
    }
    const group = o.get("group") orelse {
        std.log.err("affine4 drafter: {s}: no `group`", .{path});
        return error.Affine4Manifest;
    };
    if (group != .integer or group.integer != 64) {
        std.log.err("affine4 drafter: {s}: `group` is not 64", .{path});
        return error.Affine4Manifest;
    }
    return parsed;
}

/// One tensor as the manifest states it: the shapes of its three raw arrays and the name they are
/// written under (the checkpoint's own, or the same under the `model.` prefix an export adds).
const Entry = struct { name: []const u8, n: usize, k: usize };

/// `name`'s manifest entry, matched as the checkpoint names it or with the `model.` prefix an export
/// writes it with (`expectNamed`'s rule for the fp8 arm); null when the manifest does not name it.
fn manifestEntry(doc: std.json.ObjectMap, name: []const u8) ?Entry {
    const list = doc.get("tensors") orelse return null;
    if (list != .array) return null;
    var buf: [128]u8 = undefined;
    const prefixed: ?[]const u8 = std.fmt.bufPrint(&buf, "model.{s}", .{name}) catch null;
    for (list.array.items) |item| {
        if (item != .object) continue;
        const nv = item.object.get("name") orelse continue;
        if (nv != .string) continue;
        if (!std.mem.eql(u8, nv.string, name) and !(prefixed != null and std.mem.eql(u8, nv.string, prefixed.?))) continue;
        const n = item.object.get("n") orelse return null;
        const k = item.object.get("k") orelse return null;
        if (n != .integer or k != .integer or n.integer <= 0 or k.integer <= 0) return null;
        return .{ .name = nv.string, .n = @intCast(n.integer), .k = @intCast(k.integer) };
    }
    return null;
}

/// `<dir>/affine4/<name><suffix>`, whole, refused unless it is exactly `len` bytes: a file of
/// another length is an export this loader would read past the end of, or short of.
fn readTensorFile(s: *Draft, dir: []const u8, name: []const u8, suffix: []const u8, len: usize) ![]u8 {
    const path = try std.fmt.allocPrint(s.gpa, "{s}/affine4/{s}{s}", .{ dir, name, suffix });
    defer s.gpa.free(path);
    // `.limited(len)` refuses a file of exactly `len` bytes (the reader is asked for one more), so the
    // cap is one past the expected size and the exact-length check below is the real guard: a file
    // this loader would read short of ends here, and one it would read past the end comes back len+1.
    const raw = std.Io.Dir.cwd().readFileAlloc(s.io, path, s.gpa, .limited(len + 1)) catch |e| {
        std.log.err("affine4 drafter: {s}: {s} (want {d} bytes)", .{ path, @errorName(e), len });
        return e;
    };
    if (raw.len != len) {
        std.log.err("affine4 drafter: {s}: {d} bytes, want {d}", .{ path, raw.len, len });
        s.gpa.free(raw);
        return error.Affine4FileSize;
    }
    return raw;
}

/// One 4-bit projection: the three raw little-endian arrays the exporter writes beside the
/// checkpoint (`<name>.words.u32` in MLX order — eight nibbles a word, the low nibble the lowest
/// input — then `<name>.scale.bf16` and `<name>.bias.bf16`, `n x k/64` row-major each), staged on
/// the device and tiled there into `qlinear.Affine4`'s layout by `Affine4Kernels.pack`.
///
/// Only the tiles are booked in the weights' arena: the raw arrays are dead the moment `pack` lands,
/// so they are allocations of their own, freed after the stream synchronises on that launch. That
/// synchronise is the load's, not a round's — the tensors a round launches read nothing of them.
///
/// The manifest is the only source of the shapes, and it is checked against the contract's: a
/// manifest naming another `n` or `k` than the checkpoint's own tensor is refused, so a stale
/// `affine4/` directory cannot tile a projection at a width the round will not read.
///
/// The checkpoint's own bf16 rows for this projection stay in the folder — a 4-bit export keeps them
/// for its own re-quantization — so they are marked `skip`ped rather than read: `loadWeights`'
/// leftovers check must keep meaning "a tensor this loader did not understand".
fn takeAffine4(s: *Draft, w: *Weights, ck: *core.Checkpoint, dir: []const u8, doc: std.json.ObjectMap, name: []const u8, shape: []const usize) !cuda.qlinear.Affine4 {
    if (shape.len != 2) return error.UnexpectedTensor;
    try ck.skip(name);
    const e = manifestEntry(doc, name) orelse {
        std.log.err("affine4 drafter: {s}: affine4/manifest.json does not name it", .{name});
        return error.Affine4Manifest;
    };
    if (e.n != shape[0] or e.k != shape[1]) {
        std.log.err("affine4 drafter: {s}: manifest [{d}, {d}], the contract [{d}, {d}]", .{ name, e.n, e.k, shape[0], shape[1] });
        return error.Affine4Manifest;
    }
    // the tiles' own arithmetic: four bits a weight is `k / 8` words a row, a scale the 64-value group
    if (e.k % 64 != 0) {
        std.log.err("affine4 drafter: {s}: k = {d} is not a whole number of 64-value groups", .{ name, e.k });
        return error.Affine4Manifest;
    }
    const l = cuda.qlinear.Affine4.layout(e.n, e.k);
    const words = try readTensorFile(s, dir, e.name, ".words.u32", e.n * e.k / 2);
    defer s.gpa.free(words);
    const scales = try readTensorFile(s, dir, e.name, ".scale.bf16", e.n * (e.k / 64) * 2);
    defer s.gpa.free(scales);
    const biases = try readTensorFile(s, dir, e.name, ".bias.bf16", e.n * (e.k / 64) * 2);
    defer s.gpa.free(biases);
    var raw_w = try cuda.DeviceBuffer.fromHost(s.d, words);
    defer raw_w.free();
    var raw_s = try cuda.DeviceBuffer.fromHost(s.d, scales);
    defer raw_s.free();
    var raw_b = try cuda.DeviceBuffer.fromHost(s.d, biases);
    defer raw_b.free();
    const q: cuda.qlinear.Affine4 = .{
        .w = w.arena.ptr + try w.book(l.words),
        .s = w.arena.ptr + try w.book(l.scales),
        .b = w.arena.ptr + try w.book(l.scales),
        .n = e.n,
        .k = e.k,
        .npad = l.npad,
    };
    if (s.a4) |*a| try a.pack(s.stream, raw_w.ptr, raw_s.ptr, raw_b.ptr, q) else return error.DrafterPrecisionMismatch;
    // the raw arrays are freed on return: `pack` reads them on this stream, so the load waits for it
    try s.stream.synchronize();
    return q;
}

/// A quantized tensor's slot in the seven-layer `lin` array: q, k, v, o, gate, up, down.
fn quantizedAt(k: usize) ?usize {
    return switch (k) {
        2 => 0,
        3 => 1,
        4 => 2,
        5 => 3,
        8 => 4,
        9 => 5,
        10 => 6,
        else => null,
    };
}

/// The widest K-slice partial span a quantized projection can need at the rows a round uses: the
/// block's rows and a context chunk's, over the shapes this config's layers carry.
fn qpartBytes(c: Config, lane: *const cuda.qmmf.Lane) usize {
    const H = c.hidden;
    const shapes = [_][2]usize{
        .{ c.qWidth(), H }, .{ c.kvWidth(), H }, .{ c.kvWidth(), H },
        .{ H, c.qWidth() },  .{ c.intermediate, H }, .{ c.intermediate, H },
        .{ H, c.intermediate },
    };
    var most: usize = 0;
    for (shapes) |s| for ([2]usize{ c.block, ctx_chunk }) |rows| {
        const w = cuda.fp8.weight(0, 0, s[0], s[1]);
        most = @max(most, lane.partBytes(rows, w));
    };
    return most;
}

fn bytes(factors: anytype) !usize {
    var value: usize = 1;
    inline for (factors) |factor| value = try std.math.mul(usize, value, factor);
    return value;
}

/// The widest input any of the seven quantized projections reads: q/k/v, gate and up are `hidden`
/// wide, o is `qWidth`, down is `intermediate`. A projection's 64-group sums are `k / 64` fp32 a
/// row, so this is what one sums buffer must hold a row of — whichever of the seven runs.
fn sumsWidth(c: Config) usize {
    return @max(c.hidden, @max(c.qWidth(), c.intermediate));
}

/// The split attention's partials, byte for byte: `attn_split_max` slots a line, a running max and a
/// running sum, and an `head_dim`-wide fp32 output a slot. Every one is 256-byte aligned already (a
/// line of 256 slots is 8 and 512 floats), so `place` pads nothing around them.
fn attentionPartials(c: Config) usize {
    const lines = c.block * c.heads;
    return 2 * attn_split_max * lines * 4 + attn_split_max * lines * c.head_dim * 4;
}

/// The block's scratch, byte for byte: every row the round writes, 256-byte aligned.
fn scratchBytes(c: Config) !usize {
    return place(c, 0, null);
}

/// The scratch's offsets; with `out`, the rows' addresses from `base`.
pub fn place(c: Config, base: u64, out: ?*Bufs) !usize {
    const B = c.block;
    const R = B - 1;
    const dyn = c.dynamic();
    // the context staging: one chunk of the prefix, which is never narrower than the block
    const S = @max(B, ctx_chunk);
    const sizes = .{
        .{ "fus", try bytes(.{ S, c.hidden, 2 }) },
        .{ "ids", try bytes(.{ B, 4 }) },
        .{ "ctx", try bytes(.{ S, c.hidden, 2 }) },
        .{ "h", try bytes(.{ B, c.hidden, 2 }) },
        .{ "h2", try bytes(.{ B, c.hidden, 2 }) },
        .{ "x", try bytes(.{ B, c.hidden, 2 }) },
        .{ "xin", try bytes(.{ B, c.hidden, 2 }) },
        .{ "dyn", try bytes(.{ B, dyn, 2 }) },
        .{ "qraw", try bytes(.{ B, c.qWidth(), 2 }) },
        .{ "q", try bytes(.{ B, c.qWidth(), 2 }) },
        .{ "kraw", try bytes(.{ B, c.kvWidth(), 2 }) },
        .{ "kb", try bytes(.{ B, c.kvWidth(), 2 }) },
        .{ "vb", try bytes(.{ B, c.kvWidth(), 2 }) },
        .{ "kcr", try bytes(.{ S, c.kvWidth(), 2 }) },
        .{ "kc", try bytes(.{ S, c.kvWidth(), 2 }) },
        .{ "vc", try bytes(.{ S, c.kvWidth(), 2 }) },
        .{ "att", try bytes(.{ B, c.qWidth(), 2 }) },
        .{ "o", try bytes(.{ B, c.hidden, 2 }) },
        .{ "gate", try bytes(.{ B, c.intermediate, 2 }) },
        .{ "up", try bytes(.{ B, c.intermediate, 2 }) },
        .{ "act", try bytes(.{ B, c.intermediate, 2 }) },
        .{ "hn", try bytes(.{ R, c.hidden, 2 }) },
        // one `[rows, topk]` table a tensor, the shape `tf_fxd2_select` walks step by step
        .{ "cand", try bytes(.{ R, c.topk, 4 }) },
        .{ "unary", try bytes(.{ R, c.topk, 4 }) },
        .{ "prop", try bytes(.{ R, 4 }) },
        // `Fault`: flag, kind, position, index
        .{ "err", try bytes(.{ 4, 4 }) },
        // the affine4 arm's 64-value group sums, one row of `k / 64` fp32 a row of input, sized for
        // the widest input any of the seven projections reads and reused a projection at a time
        .{ "sums", try bytes(.{ S, sumsWidth(c) / 64, 4 }) },
        // the head's first pass: one `topk` list a tile a row, `{f32 logit, u32 id}` together, in
        // `tf_fxd2_headtile`'s tile-major order
        .{ "part", try bytes(.{ headTiles(c), R, c.topk, 8 }) },
        // the tensor-core head's logits, `[R, vocab]` fp32, read by the slice top-k; the tiled path
        // splits the dot and the slice into two kernels, so the whole-vocabulary output needs a home
        .{ "lg", try bytes(.{ R, c.vocab, 4 }) },
        // the split attention's partials, a (line, chunk) slot each; `attn_split_max` is the kernel's
        // own NCH, so the padding between a line's slots is the same on both sides
        .{ "attn_pm", try bytes(.{ attn_split_max, c.block, c.heads, 4 }) },
        .{ "attn_pl", try bytes(.{ attn_split_max, c.block, c.heads, 4 }) },
        .{ "attn_po", try bytes(.{ attn_split_max, c.block, c.heads, c.head_dim, 4 }) },
    };
    var total: usize = 0;
    inline for (sizes) |s| {
        const at = (total + 255) & ~@as(usize, 255);
        total = try std.math.add(usize, at, s[1]);
        if (out) |b| @field(b, s[0]) = base + at;
    }
    return total;
}

// -----------------------------------------------------------------------------------------------
// Tests: the shapes this module fixes, and the scratch a round takes. Nothing here touches a device.
// -----------------------------------------------------------------------------------------------

/// A flashnext-shaped target, as `cuda_draft2.zig`'s own tests spell one.
fn testTarget() config.Config {
    var c: config.Config = undefined;
    c.hidden = hidden;
    c.vocab = vocab;
    c.layers = 48;
    c.heads = 24;
    c.kv_heads = 2;
    c.value_heads = 2;
    c.eps = 1e-6;
    return c;
}

const served_json =
    \\{"architectures":["DFlash2DraftModel"],"hidden_size":2560,"intermediate_size":7680,
    \\ "num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
    \\ "vocab_size":248320,"rms_norm_eps":1e-06,"max_position_embeddings":262144,
    \\ "sliding_window":2048,"use_sliding_window":true,"layer_types":["sliding_attention",
    \\ "sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
    \\ "rope_parameters":{"rope_theta":10000,"rope_type":"default"},
    \\ "dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,
    \\ "mask_token_id":248077,"selector_rank":256,"selector_top_k":16,
    \\ "target_layer_ids":[5,15,25,35,45]}}
;

test "the served drafter is exactly the shape this module's kernels fix" {
    const c = try draft2.parse(std.testing.allocator, served_json, testTarget());
    // The constants above are not a guess: the checkpoint parses to them, and `open` refuses any
    // other value before a round reads a row.
    try std.testing.expectEqual(n_taps, c.n_taps);
    try std.testing.expectEqual(hidden, c.hidden);
    try std.testing.expectEqual(vocab, c.vocab);
    try std.testing.expectEqual(block, c.block);
    // a round offers the block's first seven rows: seven proposals for positions 1..7
    try std.testing.expectEqual(@as(usize, 7), c.block - 1);
    // and the kernel-side widths `open` also checks: a 128-wide head, a warp's top-k, the shared row.
    try std.testing.expectEqual(@as(usize, 128), c.head_dim);
    try std.testing.expectEqual(@as(usize, 16), c.topk);
    try std.testing.expectEqual(@as(usize, 256), c.rank);
    try std.testing.expect(c.topk <= 32 and c.rank <= 256);
}

test "the block's seven projections are one launch each, at the widths and input widths they were" {
    // `layer` hands `denseBatch` the same buffers, widths and `B` rows the seven `dense` calls took, so
    // nothing about `Bufs` or `place` moves with this: what is pinned here is the shape of the seven
    // swaps — the weight's row count and the input width each projection is asked for.
    const c = try draft2.parse(std.testing.allocator, served_json, testTarget());
    const B = c.block;
    const kern = cuda.qwen35_bf16_rows;
    // q, k, v, o, gate, up, down: n (the weight's rows) and k (the input width), as `layer` passes them
    const proj = [_][2]usize{
        .{ c.qWidth(), c.hidden },
        .{ c.kvWidth(), c.hidden },
        .{ c.kvWidth(), c.hidden },
        .{ c.hidden, c.qWidth() },
        .{ c.intermediate, c.hidden },
        .{ c.intermediate, c.hidden },
        .{ c.hidden, c.intermediate },
    };
    try std.testing.expectEqual(@as(usize, 7), proj.len);
    // the served block is one launch a projection: the kernel takes up to 16 rows
    try std.testing.expect(B <= kern.batch_rows);
    for (proj) |p| {
        const n = p[0];
        const k = p[1];
        // `denseBatch`'s two refusals: a width its int argument cannot carry, and an input width that
        // is not whole uint4 words (the loop reads k / 8 of them, as the per-element kernel does)
        try std.testing.expect(n > 0 and n <= std.math.maxInt(i32));
        try std.testing.expectEqual(@as(usize, 0), k % 8);
    }
    // the seven widths at the served shape: 4096 q/o, 1024 k/v, 7680 gate/up, 2560 down's rows
    try std.testing.expectEqual(@as(usize, 4096), c.qWidth());
    try std.testing.expectEqual(@as(usize, 1024), c.kvWidth());
    try std.testing.expectEqual(@as(usize, 7680), c.intermediate);
}

test "a round's scratch is one block plus one context chunk, 256-byte aligned, and measured the same twice" {
    const c = try draft2.parse(std.testing.allocator, served_json, testTarget());
    const total = try scratchBytes(c);
    try std.testing.expectEqual(total, try place(c, 0, null));
    try std.testing.expect(total < 16 << 20);
    var b: Bufs = undefined;
    _ = try place(c, 4096, &b);
    // every row starts on a 256-byte boundary inside the buffer
    inline for (@typeInfo(Bufs).@"struct".field_names) |name| {
        const at = @field(b, name) - 4096;
        try std.testing.expect(at % 256 == 0);
        try std.testing.expect(at < total);
    }
    // The prefix's staging is `ctx_chunk` rows, not one window's: that is what keeps a state's
    // scratch independent of how long the prefix a caller hands over is.
    try std.testing.expectEqual(@as(u64, ctx_chunk * c.hidden * 2), b.h - b.ctx);
    try std.testing.expectEqual(@as(u64, ctx_chunk * c.kvWidth() * 2), b.kc - b.kcr);
    // The head's candidates and their logits are one `[rows, topk]` table a tensor — 7 * 16 * 4
    // bytes, padded to the next 256-byte row — and the selector walks those two tables and nothing
    // else. A per-row base on top of the step (`CAND + blockIdx * topk + t * topk + lane`) walks off
    // the ids and into `unary`, which is the 511 GB codebook read the selector now refuses.
    try std.testing.expectEqual(@as(u64, 512), b.unary - b.cand);
    try std.testing.expectEqual(@as(u64, 512), b.prop - b.unary);
    try std.testing.expectEqual(@as(u64, 256), b.err - b.prop);
    // The head's first pass leaves `[tiles, rows, topk]` candidates behind — 31 tiles of 8,192 a row
    // at the served shape, 27 KiB — and the second pass reads exactly that and nothing else. It is
    // the round's only table sized by the tile count, so its bytes move with `head_tile` alone.
    try std.testing.expectEqual(@as(u64, 256), b.part - b.err);
    try std.testing.expectEqual(headTiles(c) * (c.block - 1) * c.topk * 8 + (c.block - 1) * c.vocab * 4 + attentionPartials(c), total - @as(usize, @intCast(b.part - 4096)));
    try std.testing.expectEqual(@as(usize, 31), headTiles(c));
    // The split attention's partials trail the head's: a max and a sum a (line, chunk) — `[NCH, line]`
    // fp32 each — and the chunk's unnormalised output, `[NCH, line, head_dim]` fp32. At the served
    // shape 8 chunks x 256 lines: 8 KiB each of PM and PL, 1 MiB of PO.
    try std.testing.expectEqual(@as(u64, 0), b.attn_pm - b.lg - (c.block - 1) * c.vocab * 4);
    try std.testing.expectEqual(@as(u64, 8192), b.attn_pl - b.attn_pm);
    try std.testing.expectEqual(@as(u64, 8 * 256 * 128 * 4), b.attn_po - b.attn_pl);
    try std.testing.expectEqual(@as(usize, 8 * 256 * 128 * 4), total - @as(usize, @intCast(b.attn_po - 4096)));
    // the head's shared plane is inside the default 48 KiB a dynamic launch may ask for
    try std.testing.expect(c.hidden * 2 + 256 * c.topk * 8 <= 48 * 1024);
    // the ring is what a stream costs besides: the window, a block, a tile of slack
    try std.testing.expectEqual(@as(usize, 5 * 2 * 2064 * 1024 * 2), c.ringBytes());
    // and the fused prefix is a window of `hidden`-wide rows, 10 MiB a stream: the most positions a
    // round reads, one row each, whichever of them this round has to fuse
    try std.testing.expectEqual(@as(usize, 2048 * 2560 * 2), Draft.fusedBytes(c));
    try std.testing.expectEqual(c.ringBytes() + Draft.fusedBytes(c) + total, try Draft.stateBytes(c));
}

test "a round fuses only the positions the round before it did not" {
    // A stream whose last round fused [0, 101): a round at position 107 over a 110-row prefix needs
    // [0, 108) and fuses the seven positions the target advanced — the 101 rows it already holds are
    // the same bytes, because a fused row is a function of its own position's taps alone.
    try std.testing.expectEqual(@as(u64, 101), fuseFrom(0, 108, 0, 101));
    // the same round twice: positions [0, 101) end where the fused span does, so nothing is trusted
    // (the anchor may have been resampled) and the whole prefix is fused again
    try std.testing.expectEqual(@as(u64, 0), fuseFrom(0, 101, 0, 101));
    // a first round, and a state whose fused span was dropped (`Draft.invalidate`): nothing to read
    try std.testing.expectEqual(@as(u64, 0), fuseFrom(0, 108, 0, 0));
    // a prefix that grew past the fused span's start needs rows no round fused: a window sliding
    // forward is the normal case, so a prefix reaching back behind it is a full fusion
    try std.testing.expectEqual(@as(u64, 900), fuseFrom(900, 1100, 950, 1000));
    // and the window sliding forward reuses everything it can: [1000, 1100) needs fusing, [901, 1000)
    // is what the last round left
    try std.testing.expectEqual(@as(u64, 1000), fuseFrom(901, 1100, 700, 1000));
}

test "a round projects only the k/v positions the round before it did not" {
    // The fused ring's rule, applied to the k/v span: a row's keys and values are a function of
    // its own position's fused row alone, so covered positions are the same bytes a
    // re-projection would produce and only the positions the target advanced are projected.
    try std.testing.expectEqual(@as(u64, 101), reuseFrom(0, 108, 0, 101));
    // the same round twice (an overlap or a rewind): project the whole prefix again
    try std.testing.expectEqual(@as(u64, 0), reuseFrom(0, 101, 0, 101));
    // a first round, and a state whose spans were dropped (`Draft.invalidate`)
    try std.testing.expectEqual(@as(u64, 0), reuseFrom(0, 108, 0, 0));
    // a prefix that grew back past the covered span's start: a full projection
    try std.testing.expectEqual(@as(u64, 900), reuseFrom(900, 1100, 950, 1000));
    // the window sliding forward reuses everything it can
    try std.testing.expectEqual(@as(u64, 1000), reuseFrom(901, 1100, 700, 1000));
}

test "fusedReset drops the k/v span with the fusion" {
    var st: State = .{ .ring = undefined, .fused = undefined, .scratch = undefined, .kv_lo = 7, .kv_end = 99, .fused_lo = 3, .fused_end = 77 };
    st.fusedReset();
    try std.testing.expectEqual(@as(u64, 0), st.kv_lo);
    try std.testing.expectEqual(@as(u64, 0), st.kv_end);
    try std.testing.expectEqual(@as(u64, 0), st.fused_lo);
    try std.testing.expectEqual(@as(u64, 0), st.fused_end);
}

test "a position drop takes the block-end watermark with the spans" {
    // `Draft.invalidate` is a caller's position drop, and it is `State.invalidate`'s: the spans go
    // and the watermark `draft`'s `DraftContextGap` guard reads goes with them, or a genuine skip
    // would re-fuse its whole prefix and still be refused by a stale end.
    var st: State = .{ .ring = undefined, .fused = undefined, .scratch = undefined, .end = 1032, .kv_lo = 7, .kv_end = 99, .fused_lo = 3, .fused_end = 77 };
    st.invalidate();
    try std.testing.expectEqual(@as(u64, 0), st.end);
    try std.testing.expectEqual(@as(u64, 0), st.kv_lo);
    try std.testing.expectEqual(@as(u64, 0), st.kv_end);
    try std.testing.expectEqual(@as(u64, 0), st.fused_lo);
    try std.testing.expectEqual(@as(u64, 0), st.fused_end);
    // and the next round fuses and projects from its own first position, not from a span it kept
    try std.testing.expectEqual(@as(u64, 900), fuseFrom(900, 1100, st.fused_lo, st.fused_end));
    try std.testing.expectEqual(@as(u64, 900), reuseFrom(900, 1100, st.kv_lo, st.kv_end));
}

test "the tap source is one constant, read once" {
    try std.testing.expectEqual(tap_ring.TapSource.default, tap_source);
    const src: tap_ring.Source = .{ .readout = 0x1000, .normed = 0x2000, .streams = 0x3000, .stride = 12800 };
    // The default is `mean4`, so the row a stream must offer is its four raw streams (which this
    // module's caller collapses); the read-out and normed rows stay reachable through the override.
    try std.testing.expectEqual(@as(?u64, 0x3000), tapsFrom(src));
    try std.testing.expectEqual(@as(?u64, 0x1000), src.ptr(.readout).?);
    try std.testing.expectEqual(@as(?u64, 0x2000), src.ptr(.normed).?);
    try std.testing.expect(tapsFrom(.{}) == null);
}

test "the split attention's plan is one wave at the served shape and never a partial tile" {
    // 2,056 logical keys — a full 2,048-row window plus the block's own 8 — cut 416 a chunk: 5, which
    // is 40 CTAs at 8 KV heads, one wave of the 48-SM part, and the count FA3's splits heuristic gives
    // for this geometry. The chunk is a whole number of 32-key tiles, so no CTA folds a partial one.
    const served = attnSplitPlan(2048 + block);
    try std.testing.expectEqual(@as(usize, 5), served.nch);
    try std.testing.expectEqual(@as(usize, 416), served.ck);
    try std.testing.expectEqual(@as(usize, 0), served.ck % 32);
    try std.testing.expect(served.nch * served.ck >= 2048 + block);
    // a shorter context still gets a whole tile, and a short one is a single chunk: the split must not
    // invent CTAs that read nothing
    const short = attnSplitPlan(300);
    try std.testing.expectEqual(@as(usize, 1), short.nch);
    try std.testing.expectEqual(@as(usize, 320), short.ck);
    // an empty prefix (a block at position 0) is the block's own keys alone
    const bare = attnSplitPlan(0 + block);
    try std.testing.expectEqual(@as(usize, 1), bare.nch);
    try std.testing.expectEqual(@as(usize, 32), bare.ck);
    try std.testing.expectEqual(@as(usize, 1), attnSplitPlan(0).nch);
    // and no context can ask for more chunks than the partials hold: the clamp is part of the plan,
    // not an assumption the launcher makes
    const huge = attnSplitPlan(64 * 1024);
    try std.testing.expectEqual(attn_split_max, huge.nch);
    try std.testing.expect(huge.nch * huge.ck >= 64 * 1024);
    // a chunk never shrinks below a tile, so `ck % 32 == 0` holds for every plan
    var k: usize = 1;
    while (k <= 40_000) : (k += 977) {
        const p = attnSplitPlan(k);
        try std.testing.expectEqual(@as(usize, 0), p.ck % 32);
        try std.testing.expect(p.nch >= 1 and p.nch <= attn_split_max);
        try std.testing.expect(p.nch * p.ck >= k);
    }
}

test "the split attention's partial stride is the kernel's own NCH" {
    // `PM`/`PL`/`PO` are indexed `line * NCH + chunk` on both sides of the launch, and NCH is written
    // into the kernel source: this is the one place the two can disagree, and a disagreement reads
    // one line's partials as another's. Cheap to check here rather than in a proposal diff.
    const src = @embedFile("kernel_draft2_attn_split");
    var buf: [48]u8 = undefined;
    const want = try std.fmt.bufPrint(&buf, "constexpr int NCH = {d};", .{attn_split_max});
    try std.testing.expect(std.mem.indexOf(u8, src, want) != null);
    // and the two entries the launcher resolves are the ones the file defines
    try std.testing.expect(std.mem.indexOf(u8, src, "tf_fxd2_attn_split(") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "tf_fxd2_attn_split_merge(") != null);
}

test "the quantised head is taken only for TF_FLASHNEXT_HEAD_FP8=1 *and* a directory, never for one of them" {
    // the shipped path: neither, and the head stays bf16
    try std.testing.expect((try headFp8Choice(null, null)) == null);
    // a stale/typo'd flag is off, exactly as TF_FLASHNEXT_ATTN_SPLIT is: "true", "0", "" and "yes"
    // are all the shipped path
    for ([_][]const u8{ "true", "0", "yes", "", " 1" }) |text| {
        try std.testing.expect((try headFp8Choice(text, null)) == null);
        try std.testing.expectError(error.HeadFp8FlagUnset, headFp8Choice(text, "/tmp/headfit/full1/rtn"));
    }
    // the one accepted form, and an empty directory is no directory
    try std.testing.expectEqualStrings("/tmp/headfit/full1/rtn", (try headFp8Choice("1", "/tmp/headfit/full1/rtn")).?);
    try std.testing.expectError(error.HeadFp8PathMissing, headFp8Choice("1", null));
    try std.testing.expectError(error.HeadFp8PathMissing, headFp8Choice("1", ""));
    // a path with the flag unset is refused, not read: the serving engine exporting the directory
    // into a shell that forgot the flag must not silently rank through fp8
    try std.testing.expectError(error.HeadFp8FlagUnset, headFp8Choice(null, "/tmp/headfit/full1/rtn"));
}

test "the quantised head's staging is 112 KiB at the served shape, and every table is 256-byte aligned" {
    const c = try draft2.parse(std.testing.allocator, served_json, testTarget());
    const total = try headStageBytes(c);
    try std.testing.expectEqual(total, try placeHead(c, 0, null));
    var b: HeadStage = undefined;
    _ = try placeHead(c, 4096, &b);
    inline for (@typeInfo(HeadStage).@"struct".field_names) |name| {
        const at = @field(b, name) - 4096;
        try std.testing.expect(at % 256 == 0);
        try std.testing.expect(at < total);
    }
    // 31 tiles (248,320 / 8,192) x 7 rows x 64 candidates x 8 bytes of packed {logit, id}, then the
    // ids and the exact scores, 7 x 64 x 4 each
    try std.testing.expectEqual(@as(usize, 31), headTiles(c));
    try std.testing.expectEqual(@as(u64, 31 * 7 * 64 * 8), b.ids - b.part);
    try std.testing.expectEqual(@as(u64, 7 * 64 * 4), b.resc - b.ids);
    try std.testing.expectEqual(@as(u64, 31 * 7 * 64 * 8 + 2 * 7 * 64 * 4), @as(u64, @intCast(total)));
    try std.testing.expect(total <= 128 << 10);
    // the merge's padded width: the smallest power of two at least tiles * kcov, and it is what the
    // kernel's bitonic sort needs — 2,048 at the served shape, 16 KiB of shared
    try std.testing.expectEqual(@as(usize, 2048), headSlots(c));
    try std.testing.expectEqual(@as(usize, 0), headSlots(c) & (headSlots(c) - 1));
    try std.testing.expect(headSlots(c) >= headTiles(c) * head_kcov);
    try std.testing.expectEqual(@as(usize, 0), head_kcov & (head_kcov - 1));
    try std.testing.expectEqual(@as(usize, 0), head_tile & (head_tile - 1));
    // the rank's shared plane is 64 KiB — past the default 48 KiB a dynamic launch may ask for, which
    // is why `HeadFp8.load` sets the attribute; the other two are inside it
    try std.testing.expect(head_tile * 8 > 48 * 1024);
    try std.testing.expect(headSlots(c) * 8 <= 48 * 1024);
    try std.testing.expect(head_kcov * 8 <= 48 * 1024);
    // and the whole arm's device bill: 636 MB of codes, 39.7 MB of scale tiles, 112 KiB of staging
    const arm = try HeadFp8.bytes(c);
    try std.testing.expectEqual(@as(usize, vocab * hidden), arm - 39_731_200 - total);
    try std.testing.expect(arm < (700 << 20));
}

test "the quantised head's four entries are the ones the file defines" {
    // The names `HeadFp8.load` resolves, and the widths it launches: a rename in the source is a
    // driver-level "entry not found" at load, which is late — this is the cheap place to catch it.
    const src = @embedFile("kernel_draft2_head_fp8");
    for ([_][]const u8{
        "tf_fxd2_rank_tile(",
        "tf_fxd2_rank_merge(",
        "tf_fxd2_rescore(",
        "tf_fxd2_rescore_top(",
    }) |name| try std.testing.expect(std.mem.indexOf(u8, src, name) != null);
    // the rescore is one thread an id with an ascending-K fma chain — the property the exactness
    // comment in that file rests on, and the one thing a "simplification" to a strided or tree sum
    // would quietly break
    try std.testing.expect(std.mem.indexOf(u8, src, "for (int k = 0; k < K; ++k) s = fmaf(") != null);
    // and the rank path passes only the fp8 table and the caller's bf16 rows: no second copy of the
    // head is read, which is what keeps the arm's residency at 675 MB on top of the one it replaced
    try std.testing.expect(std.mem.indexOf(u8, src, "HEAD + (size_t)id") != null);
}

test {
    _ = @import("cuda_draft2_fwd_test.zig");
}
