//! NemoChonk's Pixtral vision tower on CUDA against the torch reference dump, with stage dumps when features differ.
const std = @import("std");
const cuda = @import("cuda");
const nemochonk = @import("nemochonk");
const check = @import("check.zig");
const Gpu = check.Gpu;
const Grid = nemochonk.vision.Grid;

fn readF32(gpu: Gpu, dir: []const u8, name: []const u8) ![]f32 {
    const path = try std.fs.path.join(gpu.gpa, &.{ dir, name });
    defer gpu.gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(gpu.io, path, gpu.gpa, .limited(1 << 30));
    defer gpu.gpa.free(bytes);
    const out = try gpu.gpa.alloc(f32, bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(out), bytes[0 .. out.len * 4]);
    return out;
}

/// Root-mean-square of `want - got` over the rms of `want`, and the largest difference over that rms.
fn errors(want: []const f32, got: []const f32) [2]f64 {
    var d2: f64 = 0;
    var w2: f64 = 0;
    var most: f64 = 0;
    for (want, got) |w, g| {
        const d: f64 = @as(f64, g) - w;
        d2 += d * d;
        w2 += @as(f64, w) * w;
        most = @max(most, @abs(d));
    }
    const rms = @sqrt(w2 / @as(f64, @floatFromInt(want.len)));
    return .{ @sqrt(d2 / @as(f64, @floatFromInt(want.len))) / rms, most / rms };
}

/// Widen bf16 device rows to f32 as the reference stores them.
fn widen(gpu: Gpu, raw: []const u16) ![]f32 {
    const got = try gpu.gpa.alloc(f32, raw.len);
    for (got, raw) |*g, r| g.* = @bitCast(@as(u32, r) << 16);
    return got;
}

fn gridOf(gpu: Gpu, a: std.mem.Allocator, dir: []const u8) !Grid {
    const path = try std.fs.path.join(a, &.{ dir, "grid.json" });
    const text = try std.Io.Dir.cwd().readFileAlloc(gpu.io, path, a, .limited(1 << 20));
    const parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{});
    const obj = parsed.value.object;
    const g = obj.get("grid") orelse return error.BadGridJson;
    if (g != .array or g.array.items.len != 2) return error.BadGridJson;
    const h = g.array.items[0];
    const w = g.array.items[1];
    if (h != .integer or w != .integer or h.integer <= 0 or w.integer <= 0) return error.BadGridJson;
    return .{ .h = @intCast(h.integer), .w = @intCast(w.integer) };
}

fn rejected(t: *nemochonk.vision.Tower, pixels: []const f32, grids: []const Grid, out: u64) bool {
    t.encode(pixels, grids, out) catch return true;
    return false;
}

/// Localise a features failure: compare embed, every layer's residual and merged against the dump.
fn dumpStages(gpu: Gpu, a: std.mem.Allocator, t: *nemochonk.vision.Tower, model_case: []const u8, patches: []const f32, grid: Grid, out: u64, vc: nemochonk.config.VisionConfig) !void {
    const embed = readF32(gpu, model_case, "embed.f32") catch return;
    defer a.free(embed);
    const all = readF32(gpu, model_case, "all.f32") catch return;
    defer a.free(all);
    const merged = readF32(gpu, model_case, "merged.f32") catch return;
    defer a.free(merged);
    const n = embed.len / vc.hidden;
    if (n == 0 or n != @as(usize, grid.h) * grid.w) return;
    const layers = 30;
    const tokens = merged.len / (4 * vc.hidden);
    if (all.len < layers * n * vc.hidden or tokens != n / 4) return;
    const bytes: usize = @intCast(nemochonk.vision.stageBytes(vc, n));
    var st = try cuda.DeviceBuffer.alloc(gpu.d, bytes);
    defer st.free();
    try t.encodeStages(patches, &.{grid}, out, st.ptr);
    const raw = try a.alloc(u16, bytes / 2);
    defer a.free(raw);
    try st.download(0, std.mem.sliceAsBytes(raw));
    const got = try widen(gpu, raw);
    defer a.free(got);
    const e0 = errors(embed, got[0..embed.len]);
    std.debug.print("STAGE nemochonk-vision embed: rms {d:.4}, largest {d:.3}\n", .{ e0[0], e0[1] });
    for (0..layers) |l| {
        const off = (1 + l) * n * vc.hidden;
        const want = all[l * n * vc.hidden ..][0 .. n * vc.hidden];
        const e = errors(want, got[off..][0 .. n * vc.hidden]);
        std.debug.print("STAGE nemochonk-vision block {d}: rms {d:.4}, largest {d:.3}\n", .{ l, e[0], e[1] });
    }
    const moff = (1 + layers) * n * vc.hidden;
    const em = errors(merged[0 .. tokens * 4 * vc.hidden], got[moff..][0 .. tokens * 4 * vc.hidden]);
    std.debug.print("STAGE nemochonk-vision merged: rms {d:.4}, largest {d:.3}\n", .{ em[0], em[1] });
}

pub fn run(gpu: Gpu, model: []const u8, case: []const u8, bf16_case: []const u8, image: []const u8) !void {
    _ = image; // preprocessing parity is a later unit; this command checks the tower on the dumped patches
    const a = gpu.gpa;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const grid = try gridOf(gpu, arena.allocator(), case);
    const patches = try readF32(gpu, case, "patches_merge.f32");
    defer a.free(patches);
    const want = try readF32(gpu, case, "features.f32");
    defer a.free(want);
    const own = try readF32(gpu, bf16_case, "features.f32"); // torch's bf16 tower: its own distance from float32
    defer a.free(own);
    const bound = errors(want, own);
    try check.expect(patches.len == @as(usize, grid.h) * grid.w * 588, "nemochonk-vision: patches_merge.f32 rows against the grid", .{});

    var cfg = try nemochonk.config.load(gpu.gpa, gpu.io, model);
    defer cfg.deinit(gpu.gpa);
    const vc = cfg.vision orelse return error.NoVision;

    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var t = try nemochonk.vision.Tower.load(a, gpu.io, gpu.d, s, model, vc);
    defer t.deinit();
    const tokens = @as(usize, grid.h) * grid.w / 4;
    var out = try cuda.DeviceBuffer.alloc(gpu.d, tokens * vc.text_hidden * 2);
    defer out.free();

    // refusals: an odd grid and a short pixels buffer both fail before any launch
    try check.expect(rejected(t, patches, &.{.{ .h = grid.h + 1, .w = grid.w }}, out.ptr), "nemochonk-vision: an odd grid is refused", .{});
    try check.expect(rejected(t, patches[0 .. patches.len - 1], &.{grid}, out.ptr), "nemochonk-vision: a pixels length mismatch is refused", .{});

    try t.encode(patches, &.{grid}, out.ptr);
    const raw = try a.alloc(u16, tokens * vc.text_hidden);
    defer a.free(raw);
    try out.download(0, std.mem.sliceAsBytes(raw));
    const got = try widen(gpu, raw);
    defer a.free(got);
    const fe = errors(want, got);
    std.debug.print("RESULT nemochonk-vision features grid {d}x{d} ({d} tokens): rms difference {d:.4} of their rms ({d:.3}x the torch bf16 run's {d:.4}), largest {d:.3}\n", .{ grid.h, grid.w, tokens, fe[0], fe[0] / bound[0], bound[0], fe[1] });
    if (!(fe[0] <= 1.1 * bound[0])) {
        dumpStages(gpu, a, t, case, patches, grid, out.ptr, vc) catch |e| std.debug.print("STAGE dump unavailable: {t}\n", .{e});
        try check.expect(false, "nemochonk-vision: features as close to float32 as the torch tower's bf16 run", .{});
    }
    check.pass("nemochonk-vision: the Pixtral tower's features as near float32 as torch's bf16 run", .{});
}
