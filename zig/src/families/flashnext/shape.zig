//! The served geometry: the family's comptime numbers, in one file that imports only the build's choice.
//!
//! One geometry a binary. The family's kernels, buffers and memory floor are sized from comptime numbers, so a
//! build serves exactly one checkpoint shape, picked at build time with `-Dflashnext-geometry=<name>`
//! (`zig/build/flashnext_geometry.zig`, which also hands the CUDA kernels the same choice as a macro):
//!
//!   - `qwen4_35b` (default): Qwen4-35B-A3B — hidden 2,048, 40 layers (10 full attention), 256 experts with 8
//!     routed and 1 shared, hc_lowrank 256, 32 DeltaNet value heads.
//!   - `flash_next`: Qwen3.8-Flash-Next — hidden 2,560, 48 layers (12 full attention), 512 experts with 5
//!     routed and the shared one (1,280 wide in the healed pack), hc_lowrank 320, 48 value heads.
//!
//! A checkpoint of the other shape is refused at load, by name, before any weight is read (`admit`, and
//! `config.zig`'s `Config.checkGeometry`): without that gate it would fail later as an anonymous
//! `UnexpectedTensor`, or size a buffer for the wrong row.
//!
//! Why this file is its own module member: the shader-free memory floor (`prompt_memory.zig`, through
//! `load_memory.zig`) is built as the `flashnext_memory` module, which has no CUDA import, so it cannot reach a
//! loader file; but it must not restate the geometry either, or the floor stops tracking the shape the engine
//! serves. A file belongs to one module, so this one lives in `flashnext_memory` (re-exported by `load_memory.zig`)
//! and the loaders read it back through `@import("flashnext_memory").shape`.
//!
//! Adding a geometry: add a `Spec` below, a tag to `Choice` here and in `zig/build/flashnext_geometry.zig`, and the
//! kernel macros that file names. Nothing else restates a number.

const build = @import("flashnext_geometry");

/// The geometries this source tree can be built for. Mirrors `zig/build/flashnext_geometry.zig`'s enum.
pub const Choice = enum { flash_next, qwen4_35b };

/// The geometry this binary serves.
pub const served: Choice = @field(Choice, @tagName(build.geometry));

/// Every number a geometry decides. Fields without a default differ between the two checkpoints; the ones with a
/// default are shared by both today and are still part of the spec so a third geometry may change them.
pub const Spec = struct {
    /// What a human calls it: refusal messages and logs.
    name: []const u8,
    /// The `config.json` `model_type` tags that carry this geometry (the first is canonical).
    model_types: []const []const u8,
    /// `-Dflashnext-geometry=` value that builds it.
    build_name: []const u8,

    layers_n: usize,
    /// Every fourth layer is full attention (`full_attention_interval`), the rest are the DeltaNet's.
    linear_n: usize,
    attn_n: usize,
    dims: usize,
    /// The hyper-connection's streams (`hc_count`): the row the layer reads and writes is `streams * dims` wide.
    streams: usize = 4,
    /// The hyper-connection's low rank (`hc_lowrank`): the mix's bottleneck, not a head width.
    low: usize,
    vocab: usize = 248320,

    experts_n: usize,
    /// The router's picks a row (`num_experts_per_tok`).
    topk: usize,
    moe_w: usize,
    /// The shared expert's width. Its own constant, not `moe_w`: a learned pocket (`tensorfold_learned_neurons`,
    /// `cuda_config.zig`) widens the shared expert alone, and the checkpoint's two sizes being equal is a coincidence.
    shared_w: usize,

    q_heads: usize,
    kv_heads: usize = 2,
    head_dim: usize = 256,
    /// RoPE's rotated half: `partial_rotary_factor` 0.25 of a head is this many pairs.
    half: usize = 32,
    index_heads: usize = 4,
    index_dim: usize = 128,
    /// The block indexer (QSA): keys pooled in blocks of `index_ratio`. A row past `index_top` complete blocks reads
    /// its `index_top` best. That width is a serving choice (`--indexer-top-k`, in tokens), not a checkpoint
    /// constant: a checkpoint that leaves `indexer_budget` out gets `index_top`, and every buffer is sized for
    /// `index_top_max`, the widest a build serves (2,048 blocks, 8,192 tokens).
    index_ratio: usize = 4,
    index_top: usize = 512,
    index_top_max: usize = 2048,

    /// The DeltaNet's key heads, value heads and both head dims (`linear_*`), and its depthwise conv's taps.
    nk: usize = 16,
    nv: usize,
    dk: usize = 128,
    dv: usize = 128,
    taps: usize = 4,

    /// The model's context window (config `max_position_embeddings`).
    window: usize,
};

pub const flash_next: Spec = .{
    .name = "Qwen3.8-Flash-Next",
    .model_types = &.{"qwen4_exp"},
    .build_name = "flash_next",
    .layers_n = 48,
    .linear_n = 36,
    .attn_n = 12,
    .dims = 2560,
    .low = 320,
    .experts_n = 512,
    .topk = 5,
    .moe_w = 640,
    // NVIDIA's pack ships 640; the healed top-5 pack ships 1,280 (the original 640 rows plus 640 healed ones)
    .shared_w = 1280,
    .q_heads = 24,
    .nv = 48,
    .window = 262_144,
};

pub const qwen4_35b: Spec = .{
    .name = "Qwen4-35B-A3B",
    .model_types = &.{ "qwen4_moe", "qwen4_moe_text" },
    .build_name = "qwen4_35b",
    .layers_n = 40,
    .linear_n = 30,
    .attn_n = 10,
    .dims = 2048,
    .low = 256,
    .experts_n = 256,
    .topk = 8,
    .moe_w = 512,
    .shared_w = 512,
    .q_heads = 16,
    .nv = 32,
    .window = 1_048_576,
};

/// The spec of the geometry this binary serves.
pub const spec: Spec = switch (served) {
    .flash_next => flash_next,
    .qwen4_35b => qwen4_35b,
};

/// The other geometry this tree knows: what a refusal points at.
pub fn otherThan(choice: Choice) Spec {
    return switch (choice) {
        .flash_next => qwen4_35b,
        .qwen4_35b => flash_next,
    };
}

/// The spec a `model_type` tag belongs to, or null for a tag no geometry here carries.
pub fn forModelType(tag: []const u8) ?Spec {
    inline for ([_]Spec{ flash_next, qwen4_35b }) |s| {
        for (s.model_types) |t| if (eql(t, tag)) return s;
    }
    return null;
}

fn eql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| if (x != y) return false;
    return true;
}

pub const layers_n: usize = spec.layers_n;
pub const linear_n: usize = spec.linear_n;
pub const attn_n: usize = spec.attn_n;
pub const dims: usize = spec.dims;
pub const streams: usize = spec.streams;
pub const wide: usize = streams * dims;
pub const low: usize = spec.low;
pub const eps: f32 = 1e-6;
pub const vocab: usize = spec.vocab;

pub const experts_n: usize = spec.experts_n;
pub const topk: usize = spec.topk;
/// The MoE pass's slots: the router's picks, then the shared expert.
pub const slots: usize = topk + 1;
pub const moe_w: usize = spec.moe_w;
pub const shared_w: usize = spec.shared_w;

pub const q_heads: usize = spec.q_heads;
pub const kv_heads: usize = spec.kv_heads;
pub const head_dim: usize = spec.head_dim;
pub const half: usize = spec.half;
pub const index_heads: usize = spec.index_heads;
pub const index_dim: usize = spec.index_dim;
pub const index_ratio: usize = spec.index_ratio;
pub const index_top: usize = spec.index_top;
pub const index_top_max: usize = spec.index_top_max;
/// An attention projection row: each query head's q and gate, k and v of each KV head, then the whole indexer.
pub const proj_n: usize = (2 * q_heads + 2 * kv_heads) * head_dim + (index_heads + 1) * index_dim;
/// An attention row's value width: one query head's head_dim apiece (the out projection's K).
pub const out_k: usize = q_heads * head_dim;

pub const nk: usize = spec.nk;
pub const nv: usize = spec.nv;
pub const dk: usize = spec.dk;
pub const dv: usize = spec.dv;
pub const taps: usize = spec.taps;
/// The conv channels: q and k of every key head, v of every value head.
pub const conv_dim: usize = 2 * nk * dk + nv * dv;
/// A DeltaNet projection row: the conv channels, then z, b and a.
pub const proj_width: usize = conv_dim + nv * dv + 2 * nv;
/// A DeltaNet output row, the out projection's input (an attention row's `q * head_dim` is the same width at
/// Qwen4-35B-A3B; Qwen3.8-Flash-Next's DeltaNet row is the wider `nv * dv`).
pub const value_dim: usize = nv * dv;
/// The model's window (config `max_position_embeddings`).
pub const window: usize = spec.window;

/// The hyper-connection kernels' column slices: one per 256 columns of `dims` (`hc_writeback_norm<_, NC, _>`).
pub const hc_slices: usize = dims / 256;

comptime {
    // a Spec that breaks a relation a kernel or buffer relies on fails the build, not a launch
    if (dims % 256 != 0) @compileError("flashnext shape: dims must be a multiple of 256 (the HC kernels' column slice)");
    if (nv % nk != 0) @compileError("flashnext shape: value heads must be a multiple of key heads");
    if (q_heads % kv_heads != 0) @compileError("flashnext shape: query heads must be a multiple of KV heads");
    if (linear_n + attn_n != layers_n) @compileError("flashnext shape: linear and attention layers must sum to layers_n");
    if (topk > experts_n) @compileError("flashnext shape: top-k exceeds the expert count");
}
