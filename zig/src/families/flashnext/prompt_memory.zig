//! The prompt allocation sizes, shared by construction and preflight without a device.
const std = @import("std");
const shape = @import("shape.zig");

pub const trained = 262144;
pub const D = shape.dims;
pub const WIDE = shape.wide;
pub const PLE_TAIL = 9;
pub const PMAX = 8192;
/// A DeltaNet conv state row: the taps' overlap, `taps - 1` rows of the layer's bf16 channels.
pub const CS_ROW = (shape.taps - 1) * WIDE * 2;
const R = PMAX;
/// The hyper-connection's read-out rows a layer keeps: the mix's low rank then the block's inject streams
/// (cuda_prompt_wt.zig's `loadHc`: `n = low + streams`).
const Down = shape.low + shape.streams;
pub const sizes = .{
    .ids = R * 4,
    .pids = R * 16 * 4,
    .h = .{ R * WIDE * 2, R * WIDE * 2 },
    // one 32-group sum a 256-column block, a stream's whole row
    .ssp = R * (D / 256) * shape.streams * 4,
    .normed = R * WIDE * 2,
    .dn = R * Down * 2,
    .hact = R * shape.low * 2,
    .inj_a = R * shape.streams * 2,
    .inj_m = R * shape.streams * 2,
    .up = R * WIDE * 2,
    .mixed = R * D * 2,
    // a DeltaNet projection row, the widest one any layer reads
    .p = R * shape.proj_width * 2,
    // the DeltaNet's output row, i.e. an attention row's value width (`shape.out_k`)
    .gout = R * shape.value_dim * 2,
    .branch = R * D * 2,
    .cso = CS_ROW,
    .q = R * shape.out_k * 2,
    .kout = R * shape.kv_heads * shape.head_dim * 2,
    .iq = R * shape.index_heads * shape.index_dim * 2,
    .po = 64,
    .pm = 64,
    .aout = R * shape.out_k * 2,
    .pos = R * 4,
    .pos3 = R * 12,
    .nk = R * 4,
    .zeros = R * 4,
    .kvmeta = 16,
    // one score a block past the budget's window, and the block's offset beside it
    .lg = R * (shape.index_top_max + 1) * 4,
    .pick = R * shape.topk * 4,
    .wts = R * shape.topk * 4,
    .cnt = shape.index_top_max * 4,
    .off = (shape.index_top_max + 1) * 4,
    .cur = shape.index_top_max * 4,
    .row_of = R * shape.topk * 4,
    .xs = R * shape.topk * D * 2,
    .g = R * shape.topk * shape.moe_w * 2,
    .u = R * shape.topk * shape.moe_w * 2,
    .a = R * shape.topk * shape.moe_w * 2,
    .ds = R * shape.topk * D * 2,
    .sg = R * shape.moe_w * 2,
    .su = R * shape.moe_w * 2,
    .sa = R * shape.moe_w * 2,
    // the router's picks and the shared expert's output on the end
    .ydown = R * shape.slots * D * 2,
    .emb = R * D * 2,
    // keys and values of one position, a KV head apiece: a stream's row beside its embedding
    .kvp = R * (WIDE + D) * 2,
    .gated = R * WIDE * 2,
    .hout = R * WIDE * 2,
    .cin = (PLE_TAIL + R) * WIDE * 2,
    .rows = 16,
    // the read-out's eight unreduced K slices (cuda_prompt_wt.zig's `out_sk`)
    .part = 8 * R * Down * 4,
    .qn = R * shape.nk * shape.dk * 4,
    .kn = R * shape.nk * shape.dk * 4,
    .v = R * shape.value_dim * 4,
    .gg = R * shape.nv * 4,
    .beta = R * shape.nv * 4,
    .ys = R * shape.value_dim * 4,
    .mids = R * 4,
    .n_add = 16,
};

pub fn bytes() u64 {
    var total: u64 = 0;
    inline for (@typeInfo(@TypeOf(sizes)).@"struct".field_names) |name| {
        const size = @field(sizes, name);
        if (comptime std.mem.eql(u8, name, "h")) {
            inline for (size) |n| total += @max(n, 64);
        } else total += @max(size, 64);
    }
    return total;
}
