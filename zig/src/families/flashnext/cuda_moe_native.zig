//! The MoE pass's native experts: NVFP4 or block-FP8 pairs (whole experts a rank at --tp), shared on rank 0, rank sum.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const mixed = @import("cuda_mixed_experts.zig");
const nvfp4_tile = @import("cuda_nvfp4_tile.zig");
const zs = @import("cuda_zero_slice.zig");
const shared = @import("cuda_batch_side.zig");
const exchange = @import("cuda_moe_exchange.zig");
const Kernels = @import("cuda_batch_kernels.zig").Kernels;

const dims = wt.dims;
const experts_n = wt.experts_n;
const slots = wt.slots;

/// TF_FLASHNEXT_MOE_LOG=1: one stderr line a MoE dispatch — the pass's pairs, and the distinct experts and
/// plan items at top-5, top-4 and top-3 of each row (what a narrower verify row would read). Statistics only:
/// it copies the picks to the host and syncs, so it costs time and is off by default.
var moe_log_on: ?bool = null;

fn moeLogWanted() bool {
    if (moe_log_on) |v| return v;
    const on = if (std.c.getenv("TF_FLASHNEXT_MOE_LOG")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    moe_log_on = on;
    return on;
}

fn moeLog(d: *const cuda.Driver, picks: u64, pairs: usize) void {
    if (pairs == 0 or pairs > 128) return;
    var buf: [128]i32 = undefined;
    cuda.memory.download(d, picks, std.mem.sliceAsBytes(buf[0..pairs])) catch return;
    // set 0 is each row's first 3 picks, set 1 its first 4, set 2 its first 5 (the served width)
    var counts: [3][experts_n + 1]u16 = @splat(@splat(0));
    for (buf[0..pairs], 0..) |e_raw, i| {
        if (e_raw < 0 or e_raw >= experts_n) continue; // the shared slot's id (the skip) is no routed expert
        const e: usize = @intCast(e_raw);
        const rank = i % slots; // the router's picks are per row, most likely first
        for (0..3) |t| if (rank <= t + 2) {
            counts[t][e] += 1;
        };
    }
    var items = [3]usize{ 0, 0, 0 };
    var distinct = [3]usize{ 0, 0, 0 };
    for (0..3) |t| for (counts[t][0..experts_n]) |c| if (c > 0) {
        distinct[t] += 1;
        items[t] += (c + 15) / 16;
    };
    std.debug.print("MOELOG rows={d} pairs={d} slots={d} picks={any} d3={d} d4={d} d5={d} i3={d} i4={d} i5={d}\n", .{ pairs / slots, pairs, slots, buf[0..@min(pairs, 16)], distinct[0], distinct[1], distinct[2], items[0], items[1], items[2] });
}

/// moeBlockKeep's native layer: each routed pair's fp32 row into y [pairs, dims], the shared slot's on rank 0.
pub fn run(self: anytype, native: *const mixed.Owned, n: usize, pairs: usize, plan: cuda.grouped.Plan) !void {
    const s = self.s;
    const owned = &native.experts;
    // the rank's experts and one skip id past them (the shared slot at world 1; every other rank's pick at --tp)
    const e = owned.count + 1;
    const skip: i32 = @intCast(owned.count);
    const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
    const y_bytes = exchange.clearedRows(native.world, n) * slots * dims * 4;
    if (moeLogWanted()) moeLog(self.stream.d, picks, pairs);
    if (zs.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
    const side = try shared.fork(self, native, n);
    switch (owned.format) {
        .nvfp4 => {
            const pt = nvfp4_tile.size(self.k, n);
            try self.k.router.route(self.stream, picks, pairs, e, pt, plan);
            const items = cuda.grouped.maxItems(pairs, e, pt);
            try nvfp4_tile.run(self.k, pt, self.stream, .up, .{ .x = s.mixed, .stride = dims, .slots = slots }, owned.view(), plan, s.moe_act, items, skip);
            try nvfp4_tile.run(self.k, pt, self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items, skip);
        },
        .fp8g => try fp8(self.k, self.stream, s.picks, s.mixed, owned.view(), plan, pairs, n, s.y, s.moe_act),
        else => return error.UnsupportedQuantization,
    }
    if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
    if (native.world != 1) {
        const collective = self.m.collective orelse return error.TensorParallelUnavailable;
        if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
        try collective.sum(self.stream, s.y, pairs * dims);
    }
}

/// `picks` as this rank's expert ids into `out`: its own experts from 0, every other id (and the shared slot) `count`.
fn ownPicks(self: anytype, picks: u64, out: u64, pairs: usize, first: usize, count: usize) !u64 {
    var a: cuda.Args = .{};
    a.add(picks);
    a.add(out);
    for ([_]usize{ pairs, first, count }) |v| a.add(@as(i32, @intCast(v)));
    try cuda.launch.launch(self.k.ep_picks, .{ .grid = .{ .x = @intCast((pairs + 255) / 256) }, .block = .{ .x = 256 } }, self.stream, &a);
    return out;
}

/// Block-FP8 pairs (W8A16) at NVFP4's decode/prompt tile: `act` bf16, `out` fp32; the shared slot is skipped.
pub fn fp8(k: *const Kernels, stream: cuda.Stream, picks: u64, x: u64, layer: cuda.experts.Layer, plan: cuda.grouped.Plan, pairs: usize, n: usize, out: u64, act: u64) !void {
    if (layer.format != .fp8g) return error.UnsupportedQuantization;
    const e = experts_n + 1;
    const prompt = nvfp4_tile.size(k, n) != 16;
    const tile: usize = if (prompt) cuda.experts.promptTile(.fp8g) else 16;
    try k.router.route(stream, picks, pairs, e, tile, plan);
    const items = cuda.grouped.maxItems(pairs, e, tile);
    try k.fp8.run(stream, .up, .{ .x = x, .stride = layer.dims, .slots = slots }, layer, plan, prompt, act, items, experts_n);
    try k.fp8.run(stream, .down_f32, .{ .x = act, .stride = layer.width }, layer, plan, prompt, out, items, experts_n);
}
