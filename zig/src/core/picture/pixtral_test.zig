//! Tests for pixtral.zig: geometry, budget refusals, area resize and the mistral-common golden patches.
const std = @import("std");
const picture = @import("picture.zig");
const pixtral = @import("pixtral.zig");

test "pixtral: geometry matches mistral-common rounding and patch grid" {
    const cases = [_]struct { w: u32, h: u32, want: pixtral.Grid }{
        .{ .w = 640, .h = 480, .want = .{ .w_tok = 23, .h_tok = 18 } },
        .{ .w = 4000, .h = 3000, .want = .{ .w_tok = 55, .h_tok = 42 } },
        .{ .w = 100, .h = 70, .want = .{ .w_tok = 4, .h_tok = 3 } },
        .{ .w = 64, .h = 64, .want = .{ .w_tok = 3, .h_tok = 3 } },
        .{ .w = 1540, .h = 1540, .want = .{ .w_tok = 55, .h_tok = 55 } },
        .{ .w = 1540, .h = 10, .want = .{ .w_tok = 55, .h_tok = 1 } },
        .{ .w = 3080, .h = 10, .want = .{ .w_tok = 55, .h_tok = 1 } },
    };
    for (cases) |k| {
        const g = try pixtral.geometry(k.w, k.h, .{});
        try std.testing.expectEqual(k.want, g);
        try std.testing.expect(g.w_tok * g.h_tok <= pixtral.max_tokens);
    }
    const wide = try pixtral.geometry(4000, 3000, .{});
    try std.testing.expectEqual(@as(u32, 1540), wide.w_tok * 28);
    try std.testing.expectEqual(@as(u32, 1176), wide.h_tok * 28);
    // A natural grid past 55 x 55 tokens is refused.
    try std.testing.expectError(error.ImageTooSmall, pixtral.geometry(1600, 1600, .{ .image_size = 1600 }));
}

test "pixtral: prepareRgb refuses an over-budget grid or zero budget" {
    const a = std.testing.allocator;
    const px = try a.alloc(u8, 100 * 70 * 3);
    defer a.free(px);
    @memset(px, 0);
    const img: picture.Rgb = .{ .width = 100, .height = 70, .pixels = px };
    const g = try pixtral.geometry(100, 70, .{});
    const natural = g.w_tok * g.h_tok;
    try std.testing.expectEqual(@as(u32, 12), natural);
    try std.testing.expectError(error.ImageTooSmall, pixtral.prepareRgb(a, img, 0, .{}, 0));
    try std.testing.expectError(error.ImageTooSmall, pixtral.prepareRgb(a, img, 0, .{}, natural - 1));
    const ok = try pixtral.prepareRgb(a, img, 0, .{}, natural);
    defer a.free(ok.pixels);
    try std.testing.expectEqual(@as(u32, 12), ok.tokens);
}

test "pixtral: INTER_AREA resize integrates areas on axis ramps" {
    const a = std.testing.allocator;
    // 1 x 5 ramp [0..4] resized to 1 x 2: [0.8, 3.2].
    var ramp_px: [5 * 3]u8 = undefined;
    for (0..5) |x| for (0..3) |c| {
        ramp_px[x * 3 + c] = @intCast(x);
    };
    const ramp = try pixtral.resizeArea(a, .{ .width = 5, .height = 1, .pixels = &ramp_px }, 2, 1);
    defer a.free(ramp);
    const ramp_want = [_]f32{ 0.8, 3.2 };
    for (ramp_want, 0..) |want, x| for (0..3) |c| {
        try std.testing.expect(@abs(ramp[x * 3 + c] - want) < 1e-5);
    };
    // 2 x 2 [[0,1],[2,3]] resized to 3 x 3 has rows [0,0.5,1], [1,1.5,2], [2,2.5,3].
    var square_px: [2 * 2 * 3]u8 = undefined;
    const vals = [_]u8{ 0, 1, 2, 3 };
    for (0..2) |y| for (0..2) |x| for (0..3) |c| {
        square_px[(y * 2 + x) * 3 + c] = vals[y * 2 + x];
    };
    const square = try pixtral.resizeArea(a, .{ .width = 2, .height = 2, .pixels = &square_px }, 3, 3);
    defer a.free(square);
    const square_want = [_]f32{ 0, 0.5, 1, 1, 1.5, 2, 2, 2.5, 3 };
    for (square_want, 0..) |want, i| for (0..3) |c| {
        try std.testing.expect(@abs(square[i * 3 + c] - want) < 1e-5);
    };
}

test "pixtral: golden 100x70 fixture matches mistral-common patches" {
    const a = std.testing.allocator;
    const bytes: []const u8 = @embedFile("fixtures/pixtral_100x70.png");
    const golden: []const u8 = @embedFile("fixtures/pixtral_100x70_merge.f32");
    const p = try pixtral.prepare(std.testing.io, a, bytes, .{}, 4096);
    defer a.free(p.pixels);
    try std.testing.expectEqual(@as(u32, 12), p.tokens);
    try std.testing.expectEqual(@as(u32, 6), p.gh);
    try std.testing.expectEqual(@as(u32, 8), p.gw);
    try std.testing.expectEqual(golden.len / 4, p.pixels.len);
    var sum_sq: f64 = 0;
    var ref_sq: f64 = 0;
    var worst: f64 = 0;
    for (p.pixels, 0..) |v, i| {
        const want: f32 = @bitCast(std.mem.readInt(u32, golden[i * 4 ..][0..4], .little));
        const d: f64 = @floatCast(v - want);
        sum_sq += d * d;
        const r: f64 = @floatCast(want);
        ref_sq += r * r;
        worst = @max(worst, @abs(d));
    }
    const n: f64 = @floatFromInt(p.pixels.len);
    const rms = @sqrt(sum_sq / n);
    const ref_rms = @sqrt(ref_sq / n);
    const rel = rms / ref_rms;
    std.debug.print("pixtral golden rms {d:.8} ref {d:.8} rel {d:.8} max {d:.8}\n", .{ rms, ref_rms, rel, worst });
    try std.testing.expect(rel < 1e-4);
    const hash = picture.identity.withGrid(picture.identity.ofBytes(0x51e7, bytes), .{ 6, 8 });
    try std.testing.expectEqual(hash, p.hash);
}
