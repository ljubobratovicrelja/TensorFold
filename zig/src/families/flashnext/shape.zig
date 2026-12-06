//! The served geometry: the family's comptime numbers, in one file that imports nothing.
//!
//! One geometry a binary: this box serves one model a process, so the shape here is Qwen4-35B-A3B's — hidden
//! 2,048, 40 layers (10 of them full attention), 256 experts with 8 routed and 1 shared, hc_lowrank 256. Its
//! predecessor Qwen3.8-Flash-Next's shape is no longer in the build (`cuda_prompt_wt.zig` and `cuda_gdn.zig` hold
//! the numbers under the names their callers already read, re-exported from here, so a constant has one definition).
//!
//! Why not leave them in `cuda_prompt_wt.zig`: the shader-free memory floor (`prompt_memory.zig`, through
//! `load_memory.zig`) is built as the `flashnext_memory` module, which has no CUDA import, so it cannot reach a
//! loader file; but it must not restate the geometry either, or the floor stops tracking the shape the engine
//! serves. A file belongs to one module, so this one lives in `flashnext_memory` (re-exported by `load_memory.zig`)
//! and the loaders read it back through `@import("flashnext_memory").shape`.

pub const layers_n: usize = 40;
/// Every fourth layer is full attention (`full_attention_interval`), the rest are the DeltaNet's.
pub const linear_n: usize = 30;
pub const attn_n: usize = 10;
pub const dims: usize = 2048;
/// The hyper-connection's streams (`hc_count`): the row the layer reads and writes is `streams * dims` wide.
pub const streams: usize = 4;
pub const wide: usize = streams * dims;
/// The hyper-connection's low rank (`hc_lowrank`): the mix's bottleneck, not a head width.
pub const low: usize = 256;
pub const eps: f32 = 1e-6;
pub const vocab: usize = 248320;

pub const experts_n: usize = 256;
/// The router's picks a row (`num_experts_per_tok`).
pub const topk: usize = 8;
/// The MoE pass's slots: the router's picks, then the shared expert.
pub const slots: usize = topk + 1;
pub const moe_w: usize = 512;
/// The shared expert's width. Its own constant, not `moe_w`: a learned pocket (`tensorfold_learned_neurons`,
/// `cuda_config.zig`) widens the shared expert alone, and the checkpoint's two sizes being equal is a coincidence.
pub const shared_w: usize = 512;

pub const q_heads: usize = 16;
pub const kv_heads: usize = 2;
pub const head_dim: usize = 256;
/// RoPE's rotated half: `partial_rotary_factor` 0.25 of a head is this many pairs.
pub const half: usize = 32;
pub const index_heads: usize = 4;
pub const index_dim: usize = 128;
/// The block indexer (QSA): keys pooled in blocks of 4. A row past `index_top` complete blocks reads its
/// `index_top` best. That width is a serving choice (`--indexer-top-k`, in tokens), not a checkpoint constant:
/// a checkpoint that leaves `indexer_budget` out gets `index_top`, and every buffer is sized for
/// `index_top_max`, the widest a build serves (2,048 blocks, 8,192 tokens).
pub const index_ratio: usize = 4;
pub const index_top: usize = 512;
pub const index_top_max: usize = 2048;
/// An attention projection row: each query head's q and gate, k and v of each KV head, then the whole indexer.
pub const proj_n: usize = (2 * q_heads + 2 * kv_heads) * head_dim + (index_heads + 1) * index_dim;
/// An attention row's value width: one query head's head_dim apiece (the out projection's K).
pub const out_k: usize = q_heads * head_dim;

/// The DeltaNet's key heads, value heads and both head dims (`linear_*`), and its depthwise conv's taps.
pub const nk: usize = 16;
pub const nv: usize = 32;
pub const dk: usize = 128;
pub const dv: usize = 128;
pub const taps: usize = 4;
/// The conv channels: q and k of every key head, v of every value head.
pub const conv_dim: usize = 2 * nk * dk + nv * dv;
/// A DeltaNet projection row: the conv channels, then z, b and a.
pub const proj_width: usize = conv_dim + nv * dv + 2 * nv;
/// A DeltaNet output row, the out projection's input (an attention row's `q * head_dim` is the same width:
/// `out_k`).
pub const value_dim: usize = nv * dv;
