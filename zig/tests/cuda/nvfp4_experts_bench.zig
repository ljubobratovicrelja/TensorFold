//! NVFP4 routed experts at Flash Next's decode shape: GB/s by (distinct experts x rows), classic / waves / half.
//!
//! Synthetic weights: zeros of the served layout, so only the read pattern and the plan shape are measured.
//! Bytes = items x one expert's matrix pair (gate-up 2 x 640 x 2560, down 2560 x 640, NVFP4), the kernel's read.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const Gpu = check.Gpu;

const ex_ = cuda.experts;
const fx4 = ex_.Nvfp4Experts;
const Plan = cuda.grouped.Plan;

const dims = 2560;
const width = 640;
const slots = 5;
const experts = 512;
const up_words = (width / 32) * (dims / 32) * 2 * 144; // [NI/32][D/32][2][144] per expert
const down_words = (dims / 32) * (width / 32) * 1 * 144;

const Config = struct { nd: usize, rows: usize };

const configs = [_]Config{
    .{ .nd = 5, .rows = 1 },   .{ .nd = 5, .rows = 7 },   .{ .nd = 5, .rows = 16 },
    .{ .nd = 10, .rows = 7 },  .{ .nd = 15, .rows = 7 },  .{ .nd = 20, .rows = 7 },
    .{ .nd = 25, .rows = 7 },  .{ .nd = 35, .rows = 7 },  .{ .nd = 50, .rows = 7 },
    .{ .nd = 50, .rows = 16 },
};

const Variant = enum(usize) { classic = 0, waves = 1, half = 2 };
const reps = 20;

/// The plan of `cfg`: pairs round-robin over `nd` experts, items of 16 pairs; returns (items, pairs).
fn buildPlan(cfg: Config, members: []i32, items: []i32, counts: []i32) !usize {
    const pairs = cfg.rows * slots;
    // members grouped by expert, preserving each expert's pair list
    var at: usize = 0;
    var it: usize = 0;
    for (0..cfg.nd) |e| {
        var first = at;
        var n: usize = 0;
        for (0..pairs) |p| if (p % cfg.nd == e) {
            members[at + n] = @intCast(p); // the pair's own id: its token row is p / slots
            n += 1;
        };
        if (n == 0) continue;
        at += n;
        var off: usize = 0;
        while (off < n) : (off += 16) {
            const cnt = @min(16, n - off);
            items[3 * it] = @intCast(e);
            items[3 * it + 1] = @intCast(first);
            items[3 * it + 2] = @intCast(cnt);
            it += 1;
            first += cnt;
        }
    }
    counts[0] = @intCast(it);
    return it;
}

pub fn run(gpu: Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    const sms: usize = @intCast(try gpu.ctx.attribute(.multiprocessor_count));
    var ex = try fx4.load(gpu.d, sms);
    defer ex.unload();
    std.debug.print("device: {d} SMs, warps {d}, resident up/down/half {d}/{d}/{d} warps\n", .{ sms, ex.warps, ex.resident[0], ex.resident[1], ex.resident[6] });

    var up = try cuda.DeviceBuffer.alloc(gpu.d, experts * up_words * 4);
    defer up.free();
    var down = try cuda.DeviceBuffer.alloc(gpu.d, experts * down_words * 4);
    defer down.free();
    var us = try cuda.DeviceBuffer.alloc(gpu.d, experts * 2 * 4);
    defer us.free();
    var ds = try cuda.DeviceBuffer.alloc(gpu.d, experts * 4);
    defer ds.free();
    var x = try cuda.DeviceBuffer.alloc(gpu.d, 64 * dims * 2);
    defer x.free();
    var act = try cuda.DeviceBuffer.alloc(gpu.d, 512 * width * 2);
    defer act.free();
    var y = try cuda.DeviceBuffer.alloc(gpu.d, 512 * dims * 4);
    defer y.free();
    for ([_]cuda.DeviceBuffer{ up, down, us, ds, x, act, y }) |b|
        try s.d.check(s.d.api.cuMemsetD8Async(b.ptr, 0, b.len, s.handle), "cuMemsetD8Async");

    const members = try a.alloc(i32, 4096);
    defer a.free(members);
    const items = try a.alloc(i32, 3 * 4096);
    defer a.free(items);
    const counts = try a.alloc(i32, 1);
    defer a.free(counts);
    var di = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(items));
    defer di.free();
    var dc = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(counts));
    defer dc.free();
    var dm = try cuda.DeviceBuffer.alloc(gpu.d, 4096 * 4);
    defer dm.free();
    const plan: Plan = .{ .members = dm.ptr, .items = di.ptr, .counts = dc.ptr, .rank = 0, .hist = 0 };
    const layer: ex_.Layer = .{ .format = .nvfp4, .up = up.ptr, .down = down.ptr, .up_scale = us.ptr, .down_scale = ds.ptr, .width = width, .dims = dims, .experts = experts };
    const rows: ex_.Rows = .{ .x = x.ptr, .stride = dims, .slots = slots };

    var t0 = try cuda.Event.init(gpu.d, true);
    defer t0.deinit();
    var t1 = try cuda.Event.init(gpu.d, true);
    defer t1.deinit();

    std.debug.print("{s:>5} {s:>5} {s:>6} {s:>9} {s:>10} {s:>9} {s:>10} {s:>9}   ({s})\n", .{ "nd", "rows", "items", "up GB/s", "up ms", "dn GB/s", "dn ms", "best", "variant" });
    var best_total: f64 = 0;
    var best_cfg: Config = configs[0];
    var best_var: Variant = .classic;
    for (configs) |cfg| {
        const it = try buildPlan(cfg, members, items, counts);
        try dm.upload(0, std.mem.sliceAsBytes(members[0 .. cfg.rows * slots]));
        try di.upload(0, std.mem.sliceAsBytes(items[0 .. 3 * it]));
        try dc.upload(0, std.mem.sliceAsBytes(counts[0..1]));
        const up_bytes: f64 = @floatFromInt(it * up_words * 4);
        const dn_bytes: f64 = @floatFromInt(it * down_words * 4);
        var best: struct { ms: f64, which: Variant, up: f64, dn: f64 } = .{ .ms = std.math.floatMax(f64), .which = .classic, .up = 0, .dn = 0 };
        for ([_]Variant{ .classic, .waves, .half }) |v| {
            if (v == .half and (2 * it * (width / 32) > ex.resident[6] * ex.warps)) continue;
            var up_ms: f64 = 0;
            var dn_ms: f64 = 0;
            for (0..2) |round| {
                try t0.record(s);
                for (0..reps) |_| {
                    try call(&ex, v, .up, s, rows, layer, plan, act.ptr, it, @intCast(cfg.nd));
                    try call(&ex, v, .down_f32, s, rows, layer, plan, y.ptr, it, @intCast(cfg.nd));
                }
                try t1.record(s);
                try t1.synchronize();
                if (round == 1) {
                    const total = @as(f64, try cuda.Event.elapsedMs(t0, t1)) / reps;
                    // split: time each half
                    try t0.record(s);
                    for (0..reps) |_| try call(&ex, v, .up, s, rows, layer, plan, act.ptr, it, @intCast(cfg.nd));
                    try t1.record(s);
                    try t1.synchronize();
                    up_ms = @as(f64, try cuda.Event.elapsedMs(t0, t1)) / reps;
                    dn_ms = total - up_ms;
                }
            }
            if (up_ms + dn_ms < best.ms) best = .{ .ms = up_ms + dn_ms, .which = v, .up = up_ms, .dn = dn_ms };
        }
        const ms = best.ms;
        std.debug.print("{d:>5} {d:>5} {d:>6} {d:>9.0} {d:>10.3} {d:>9.0} {d:>10.3} {d:>9.3}   ({s})\n", .{
            cfg.nd, cfg.rows, it, up_bytes / (best.up * 1e-3) / 1e9, best.up, dn_bytes / (best.dn * 1e-3) / 1e9, best.dn, ms, @tagName(best.which),
        });
        if (ms > best_total) {
            best_total = ms;
            best_cfg = cfg;
            best_var = best.which;
        }
    }
    std.debug.print("worst case: {d} experts x {d} rows at {s} = {d:.3} ms\n", .{ best_cfg.nd, best_cfg.rows, @tagName(best_var), best_total });
    check.pass("nvfp4-experts-bench: degenerate weights read at Flash Next's decode shapes", .{});
}

fn call(e: *const fx4, v: Variant, epi: ex_.Epi, s: cuda.Stream, r: ex_.Rows, l: ex_.Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
    switch (v) {
        .classic => return e.run(s, epi, r, l, p, out, items, skip),
        .waves => return cuda.experts_waves.entry(e, if (epi == .up) 4 else 5, s, r, l, p, out, items, skip),
        .half => return cuda.experts_waves.entry(e, 6, s, r, l, p, out, items, skip),
    }
}
