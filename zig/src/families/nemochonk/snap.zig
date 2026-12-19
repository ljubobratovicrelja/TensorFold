//! NemoChonk prompt prefix snapshots: trunk DSA KV+indexer, GDP recurrent+conv, and optional MTP KV+hidden.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const st = @import("state.zig");

const Allocator = std.mem.Allocator;
const Driver = cuda.Driver;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;

pub const Saved = struct {
    at: u32,
    has_mtp: bool,
    kv8: bool = false,
    buf: DeviceBuffer,
};

/// Exact byte size of a NemoChonk prefix snapshot at `at` prompt tokens.
pub fn bytes(c: *const cfg.Config, at: usize, has_mtp: bool, kv8: bool) u64 {
    if (at == 0) return 0;
    const kv_elem: u64 = if (kv8) 1 else 2;
    const kv_row = 2 * c.head_dim * kv_elem + c.dsa_idx_dim * 2;
    const trunk_kv = @as(u64, c.n_dsa) * at * kv_row;
    const gdp_ssm = @as(u64, c.n_gdp) * c.gdp_v_heads * c.gdp_v_dim * c.gdp_qk_dim * 4;
    const gdp_conv = @as(u64, c.n_gdp) * (c.gdp_conv_kernel - 1) * c.gdpConvDim() * 2;
    const mtp = if (has_mtp) @as(u64, c.dim) * 2 + @as(u64, at - 1) * kv_row else 0;
    return trunk_kv + gdp_ssm + gdp_conv + mtp;
}

fn transfer(d: *const Driver, s: Stream, sl: *const st.Slot, c: *const cfg.Config, buf_ptr: u64, at: usize, has_mtp: bool, to_buf: bool) !void {
    const kv_elem: usize = if (sl.kv8) 1 else 2;
    const kv_len = at * c.head_dim * kv_elem;
    const idx_len = at * c.dsa_idx_dim * 2;
    var off: usize = 0;

    const copy = struct {
        fn run(drv: *const Driver, strm: Stream, slot_ptr: u64, snap_ptr: u64, len: usize, save_dir: bool) !void {
            if (len == 0) return;
            const src = if (save_dir) slot_ptr else snap_ptr;
            const dst = if (save_dir) snap_ptr else slot_ptr;
            try drv.check(drv.api.cuMemcpyDtoDAsync_v2(dst, src, len, strm.handle), "nemochonk snap copy");
        }
    }.run;

    for (0..c.n_dsa) |layer| {
        try copy(d, s, sl.kCacheLayer(layer, c.head_dim), buf_ptr + off, kv_len, to_buf);
        off += kv_len;
        try copy(d, s, sl.vCacheLayer(layer, c.head_dim), buf_ptr + off, kv_len, to_buf);
        off += kv_len;
        try copy(d, s, sl.idxCacheLayer(layer, c.dsa_idx_dim), buf_ptr + off, idx_len, to_buf);
        off += idx_len;
    }

    try copy(d, s, sl.gdp_ssm.ptr, buf_ptr + off, sl.gdp_ssm.len, to_buf);
    off += sl.gdp_ssm.len;
    try copy(d, s, sl.gdp_conv.ptr, buf_ptr + off, sl.gdp_conv.len, to_buf);
    off += sl.gdp_conv.len;

    if (has_mtp) {
        const h_bytes = c.dim * 2;
        try copy(d, s, sl.last_hidden.ptr, buf_ptr + off, h_bytes, to_buf);
        off += h_bytes;
        if (at > 1) {
            const mtp_kv = (at - 1) * c.head_dim * kv_elem;
            const mtp_idx = (at - 1) * c.dsa_idx_dim * 2;
            try copy(d, s, sl.kCacheLayer(c.n_dsa, c.head_dim), buf_ptr + off, mtp_kv, to_buf);
            off += mtp_kv;
            try copy(d, s, sl.vCacheLayer(c.n_dsa, c.head_dim), buf_ptr + off, mtp_kv, to_buf);
            off += mtp_kv;
            try copy(d, s, sl.idxCacheLayer(c.n_dsa, c.dsa_idx_dim), buf_ptr + off, mtp_idx, to_buf);
            off += mtp_idx;
        }
    }
    std.debug.assert(off == bytes(c, at, has_mtp, sl.kv8));
}

pub fn save(gpa: Allocator, d: *const Driver, s: Stream, sl: *const st.Slot, c: *const cfg.Config, at: usize, has_mtp: bool) !*Saved {
    if (at == 0 or at > sl.context) return error.InvalidSnapPosition;
    const total = bytes(c, at, has_mtp, sl.kv8);
    var buf = try DeviceBuffer.alloc(d, @intCast(total));
    errdefer buf.free();
    try transfer(d, s, sl, c, buf.ptr, at, has_mtp, true);
    const saved = try gpa.create(Saved);
    saved.* = .{ .at = @intCast(at), .has_mtp = has_mtp, .kv8 = sl.kv8, .buf = buf };
    return saved;
}

pub fn blank(gpa: Allocator, d: *const Driver, c: *const cfg.Config, at: usize, has_mtp: bool, kv8: bool) !*Saved {
    if (at == 0) return error.InvalidSnapPosition;
    const total = bytes(c, at, has_mtp, kv8);
    var buf = try DeviceBuffer.alloc(d, @intCast(total));
    errdefer buf.free();
    const saved = try gpa.create(Saved);
    saved.* = .{ .at = @intCast(at), .has_mtp = has_mtp, .kv8 = kv8, .buf = buf };
    return saved;
}

pub fn restore(d: *const Driver, s: Stream, sl: *const st.Slot, c: *const cfg.Config, saved: *const Saved) !void {
    if (saved.at == 0 or saved.at >= sl.context or saved.kv8 != sl.kv8) return error.InvalidSnapPosition;
    try transfer(d, s, sl, c, saved.buf.ptr, saved.at, saved.has_mtp, false);
}

pub fn drop(gpa: Allocator, s: Stream, saved: *Saved) void {
    s.synchronize() catch {};
    saved.buf.free();
    gpa.destroy(saved);
}

test "nemochonk snapshot bytes match exact DSA KV + GDP state + MTP layout" {
    const t = std.testing;
    var c = try cfg.parse(t.allocator, cfg.nano_fixture);
    defer c.deinit(t.allocator);
    try t.expectEqual(@as(u64, 0), bytes(&c, 0, true, false));
    // At 16384 tokens: 8*16384*1280 + 32*(24*64*128*4 + 3*16896*2) + 3072*2 + 16383*1280
    const b16k = bytes(&c, 16384, true, false);
    const expected: u64 = 8 * 16384 * 1280 + 32 * (24 * 64 * 128 * 4 + 3 * 16896 * 2) + 3072 * 2 + 16383 * 1280;
    try t.expectEqual(expected, b16k);
    // Without MTP: drops hidden + 1 KV layer
    try t.expectEqual(expected - (3072 * 2 + 16383 * 1280), bytes(&c, 16384, false, false));
}
