//! Experts a checkpoint stores stacked in BF16 as the family's packed affine-4 planes, quantized at load.
//!
//! The main body's routed experts are per expert NVFP4 or block FP8 planes, read by dtype (`cuda_modelopt_experts.zig`).
//! A head that carries `mlp.experts.gate_up_proj` and `mlp.experts.down_proj` instead states its experts as one BF16
//! stack per matrix, with no `.weight` suffix and no scale planes: Qwen4's MTP layer does. The expert kernels read one
//! layout, so the stack is quantized here, in the same group-32 affine-4 codes the packed tables hold, and drafted
//! against: a draft the verifier rejects costs a round, never a token.
//!
//! Host only (no device call), so the reading and the quantization are testable without a GPU; `cuda_prompt_load.zig`
//! packs the planes it returns.

const std = @import("std");
const affine = @import("cuda_draft_affine.zig");

/// How the head's BF16 expert stack reaches the expert kernels (TF_FLASHNEXT_MTP_EXPERTS).
pub const Route = enum {
    /// Quantized here at load into the packed group-32 affine-4 tables (the shipped default).
    affine4,
    /// Packed as BF16 rows by the bf16 experts' repack: no quantize, the checkpoint's own numbers.
    bf16,

    /// The switch's text: the startup check (env_validate.zig) refused every other value already.
    pub fn of(raw: ?[]const u8) Route {
        return parse(raw) catch .affine4;
    }

    pub fn parse(raw: ?[]const u8) !Route {
        const text = std.mem.trim(u8, raw orelse return .affine4, " \t\r\n");
        if (text.len == 0) return .affine4;
        return std.meta.stringToEnum(Route, text) orelse error.UnknownMtpExpertsRoute;
    }

    /// The route in force for this process: unset, blank or unreadable is `.affine4`, never a silent `.bf16`.
    pub fn current() Route {
        return of(@import("sys").getenv(env));
    }
};

pub const env: [:0]const u8 = "TF_FLASHNEXT_MTP_EXPERTS";

test "the route switch reads only its two words, and an unset switch is affine4" {
    const t = std.testing;
    try t.expectEqual(Route.affine4, Route.parse(null));
    try t.expectEqual(Route.affine4, Route.parse(""));
    try t.expectEqual(Route.affine4, Route.parse(" \t"));
    try t.expectEqual(Route.affine4, Route.parse("affine4"));
    try t.expectEqual(Route.bf16, Route.parse("bf16\n"));
    try t.expectError(error.UnknownMtpExpertsRoute, Route.parse("bf16x"));
    try t.expectError(error.UnknownMtpExpertsRoute, Route.parse("BF16"));
    // an unparsed switch keeps the shipped default rather than promoting the experimental arm
    try t.expectEqual(Route.affine4, Route.of("nonsense"));
}

/// One matrix set's host planes: per matrix `n * k / 2` bytes of codes (nibbles, k a row) and `n * k / 16` bytes of
/// BF16 scales and of biases (one a 32 inputs, as `faceOf` reads a checkpoint's).
pub const Set = struct {
    n: usize,
    k: usize,
    count: usize,
    words: []u8,
    scales: []u8,
    biases: []u8,

    /// `count` matrices of n outputs from k inputs: codes and both tables, one matrix after another.
    pub fn init(a: std.mem.Allocator, count: usize, n: usize, k: usize) !Set {
        if (count == 0 or n == 0 or k == 0 or n % 32 != 0 or k % 32 != 0) return error.UnexpectedTensor;
        const per = try std.math.mul(usize, n, k);
        const words = try a.alloc(u8, count * per / 2);
        errdefer a.free(words);
        const scales = try a.alloc(u8, count * per / 16);
        errdefer a.free(scales);
        return .{ .n = n, .k = k, .count = count, .words = words, .scales = scales, .biases = try a.alloc(u8, scales.len) };
    }

    pub fn deinit(s: *Set, a: std.mem.Allocator) void {
        a.free(s.biases);
        a.free(s.scales);
        a.free(s.words);
    }

    /// Matrix `x`'s three planes.
    pub fn at(s: *const Set, x: usize) struct { words: []u8, scales: []u8, biases: []u8 } {
        const per = s.n * s.k;
        return .{
            .words = s.words[x * per / 2 ..][0 .. per / 2],
            .scales = s.scales[x * per / 16 ..][0 .. per / 16],
            .biases = s.biases[x * per / 16 ..][0 .. per / 16],
        };
    }
};

/// How a checkpoint lays a set's BF16 rows out, one matrix block a matrix.
pub const Layout = union(enum) {
    /// `[count][n][k]`: each matrix's own rows (HF's `experts.down_proj`).
    stacked: []const u8,
    /// `[count][2 n][k]`: matrix x's first n rows then its second (HF's fused `experts.gate_up_proj`, whose second
    /// half is SwiGLU's up where the first is its gate).
    fused: []const u8,

    /// The rows of matrix `x`: its own, or one half of its fused block.
    pub fn rows(l: Layout, x: usize, n: usize, k: usize, second: bool) ![]const u8 {
        const per = try std.math.mul(usize, n, k);
        return switch (l) {
            .stacked => |bytes| blk: {
                const at = try std.math.mul(usize, x, per);
                if ((at + per) * 2 > bytes.len) return error.UnexpectedTensor;
                break :blk bytes[at * 2 ..][0 .. per * 2];
            },
            .fused => |bytes| blk: {
                const at = (try std.math.mul(usize, x, 2 * per)) + (if (second) per else 0);
                if ((at + per) * 2 > bytes.len) return error.UnexpectedTensor;
                break :blk bytes[at * 2 ..][0 .. per * 2];
            },
        };
    }

    /// The matrices `l` holds at n by k, from its own bytes: a truncated block holds fewer than it claims.
    pub fn count(l: Layout, n: usize, k: usize) usize {
        const matrices: usize = switch (l) {
            .stacked => 1,
            .fused => 2,
        };
        const per = n * k * matrices;
        return (switch (l) {
            .stacked => |b| b.len,
            .fused => |b| b.len,
        }) / (per * 2);
    }
};

/// `layout`'s matrices as group-32 affine-4 planes, `second` picking the fused layout's other half.
pub fn read(a: std.mem.Allocator, layout: Layout, n: usize, k: usize, count: usize, second: bool) !Set {
    var set = try Set.init(a, count, n, k);
    errdefer set.deinit(a);
    for (0..count) |x| {
        const rows = try layout.rows(x, n, k, second);
        const p = set.at(x);
        for (0..n) |r| try affine.row(rows[r * k * 2 ..][0 .. k * 2], p.words[r * k / 2 ..][0 .. k / 2], p.scales[r * k / 16 ..][0 .. k / 16], p.biases[r * k / 16 ..][0 .. k / 16]);
    }
    return set;
}

test "a stacked set is each matrix's own rows through the family's group-32 quantizer" {
    const a = std.testing.allocator;
    const count = 2;
    const n = 32; // whole 32-row groups, as the packed tables hold
    const k = 64;
    var rows: [count * n * k]u16 = undefined;
    for (&rows, 0..) |*r, i| r.* = affine.bf16(@as(f32, @floatFromInt(@rem(@as(i32, @intCast(i)), 61) - 30)) * 0.25);
    const bytes = std.mem.sliceAsBytes(&rows);
    var set = try read(a, .{ .stacked = bytes }, n, k, count, false);
    defer set.deinit(a);
    var words: [k / 2]u8 = undefined;
    var scales: [k / 16]u8 = undefined;
    var biases: [k / 16]u8 = undefined;
    for (0..count) |x| {
        const p = set.at(x);
        try std.testing.expectEqual(@as(usize, n * k / 2), p.words.len);
        try std.testing.expectEqual(@as(usize, n * k / 16), p.scales.len);
        for (0..n) |r| {
            try affine.row(bytes[(x * n * k + r * k) * 2 ..][0 .. k * 2], &words, &scales, &biases);
            try std.testing.expectEqualSlices(u8, &words, p.words[r * k / 2 ..][0 .. k / 2]);
            try std.testing.expectEqualSlices(u8, &scales, p.scales[r * k / 16 ..][0 .. k / 16]);
            try std.testing.expectEqualSlices(u8, &biases, p.biases[r * k / 16 ..][0 .. k / 16]);
        }
    }
}

test "a fused block's halves are its row ranges, and each half quantizes as its own matrix" {
    const a = std.testing.allocator;
    const count = 2;
    const n = 32; // whole 32-row groups, as the packed tables hold
    const k = 32;
    // expert 1's up half starts at (1 * 2 n + n) rows
    var rows: [count * 2 * n * k]u16 = undefined;
    for (&rows, 0..) |*r, i| r.* = affine.bf16(@as(f32, @floatFromInt(@rem(@as(i32, @intCast(i)), 47))) / 8.0);
    const bytes = std.mem.sliceAsBytes(&rows);
    const gate = try (Layout{ .fused = bytes }).rows(1, n, k, false);
    const up = try (Layout{ .fused = bytes }).rows(1, n, k, true);
    try std.testing.expectEqual((1 * 2 * n) * k * 2, @intFromPtr(gate.ptr) - @intFromPtr(bytes.ptr));
    try std.testing.expectEqual(((1 * 2 + 1) * n) * k * 2, @intFromPtr(up.ptr) - @intFromPtr(bytes.ptr));
    try std.testing.expectEqual(@as(usize, count), (Layout{ .fused = bytes }).count(n, k));
    var set = try read(a, .{ .fused = bytes }, n, k, count, true);
    defer set.deinit(a);
    var words: [k / 2]u8 = undefined;
    var scales: [k / 16]u8 = undefined;
    var biases: [k / 16]u8 = undefined;
    const p = set.at(1);
    try affine.row(up[0 .. k * 2], &words, &scales, &biases);
    try std.testing.expectEqualSlices(u8, &words, p.words[0 .. k / 2]);
    // a block too short for the matrix it claims to hold is refused, not read past
    try std.testing.expectError(error.UnexpectedTensor, (Layout{ .stacked = bytes[0 .. n * k * 2 + 1] }).rows(1, n, k, false));
    try std.testing.expectError(error.UnexpectedTensor, Set.init(a, 1, n, k + 8)); // k % 32 != 0
}
