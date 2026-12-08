//! `TF_FLASHNEXT_LMHEAD_AFFINE4=<dir>`: the target's output head ranked through a group-32 affine-4
//! copy of `lm_head` and rescored with exact bf16 rows (`kernels/cuda/flashnext_head_fp8.cu`).
//!
//! Stage 1 runs the affine-4 GEMV directly into the caller's `[rows, vocab]` bf16 output buffer.
//! Stage 2 nominates the top `kcov = 64` ids per row from those bf16 logits, gathers their exact
//! bf16 rows from the engine's resident tiled `lm_head` (`pass.m.head.w.ptr`), computes exact fp32
//! dot products in ascending K order, and patches the rescored bf16 logits back into `out`.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const fp8_head = @import("cuda_head_fp8.zig");

pub const kcov: usize = fp8_head.kcov;
pub const tile: usize = fp8_head.tile;
pub const rows_max: usize = fp8_head.rows_max;

pub fn tilesOf(vocab: usize) usize {
    return fp8_head.tilesOf(vocab);
}

pub fn slots(vocab: usize) usize {
    return fp8_head.slots(vocab);
}

pub fn dirFromEnv() ?[]const u8 {
    const p = std.c.getenv("TF_FLASHNEXT_LMHEAD_AFFINE4") orelse return null;
    return fp8_head.choice(std.mem.span(p));
}

/// Per-chunk staging for the bf16 rank + exact rescore pass (no f32 full-vocab logits buffer).
pub const Stage = struct {
    /// `[tiles, rows, kcov]` packed `{logit, id}` rank keys, tile-major.
    part: u64,
    /// `[rows, kcov]` u32: each row's surviving ids, descending by affine-4 logit.
    ids: u64,
    /// `[rows, kcov]` f32: those ids' exact bf16 logits.
    resc: u64,
    /// `[rows * kcov, k]` bf16: the gathered exact bf16 rows.
    gath: u64,
};

pub fn placeStage(vocab: usize, k: usize, base: u64, out: ?*Stage) !usize {
    const sizes = .{
        .{ "part", try std.math.mul(usize, try std.math.mul(usize, try std.math.mul(usize, tilesOf(vocab), rows_max), kcov), 8) },
        .{ "ids", rows_max * kcov * 4 },
        .{ "resc", rows_max * kcov * 4 },
        .{ "gath", try std.math.mul(usize, try std.math.mul(usize, try std.math.mul(usize, rows_max, kcov), k), 2) },
    };
    var total: usize = 0;
    inline for (sizes) |s| {
        const at = (total + 255) & ~@as(usize, 255);
        total = try std.math.add(usize, at, s[1]);
        if (out) |b| @field(b, s[0]) = base + at;
    }
    return total;
}

pub fn stageBytes(vocab: usize, k: usize) !usize {
    return placeStage(vocab, k, 0, null);
}

pub const Head = struct {
    gpa: std.mem.Allocator,
    q: wt.Q4,
    mod: cuda.Module,
    rank_tile_bf16: cuda.Function,
    rank_merge: cuda.Function,
    gather: cuda.Function,
    rescore: cuda.Function,
    patch_bf16: cuda.Function,
    stage: cuda.DeviceBuffer,
    est: Stage,
    vocab: usize,
    k: usize,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *cuda.Driver, dir: []const u8, vocab: usize, k: usize) !*Head {
        if (vocab == 0 or k == 0 or k % 64 != 0 or vocab % 64 != 0) return error.HeadA4Shape;
        const w_path = try std.fs.path.join(gpa, &.{ dir, "words.u32" });
        defer gpa.free(w_path);
        const s_path = try std.fs.path.join(gpa, &.{ dir, "scales.bf16" });
        defer gpa.free(s_path);
        const b_path = try std.fs.path.join(gpa, &.{ dir, "biases.bf16" });
        defer gpa.free(b_path);
        const w_bytes = vocab * (k / 8) * 4;
        const g_bytes = vocab * (k / 32) * 2;
        const hw = try std.Io.Dir.cwd().readFileAlloc(io, w_path, gpa, .limited(w_bytes + 1));
        defer gpa.free(hw);
        const hs = try std.Io.Dir.cwd().readFileAlloc(io, s_path, gpa, .limited(g_bytes + 1));
        defer gpa.free(hs);
        const hb = try std.Io.Dir.cwd().readFileAlloc(io, b_path, gpa, .limited(g_bytes + 1));
        defer gpa.free(hb);
        if (hw.len != w_bytes or hs.len != g_bytes or hb.len != g_bytes) return error.UnexpectedTensor;

        const h = try gpa.create(Head);
        errdefer gpa.destroy(h);
        h.* = .{
            .gpa = gpa,
            .q = undefined,
            .mod = undefined,
            .rank_tile_bf16 = undefined,
            .rank_merge = undefined,
            .gather = undefined,
            .rescore = undefined,
            .patch_bf16 = undefined,
            .stage = undefined,
            .est = undefined,
            .vocab = vocab,
            .k = k,
        };
        h.q = try wt.uploadQ4(gpa, d, hw, hs, hb, vocab, k / 8);
        errdefer h.q.free();
        h.stage = try cuda.DeviceBuffer.alloc(d, try stageBytes(vocab, k));
        errdefer h.stage.free();
        _ = try placeStage(vocab, k, h.stage.ptr, &h.est);
        h.mod = try cuda.Module.load(d, cuda.kernels.flashnext_head_fp8);
        errdefer h.mod.unload();
        h.rank_tile_bf16 = try h.mod.function("tf_fxlh_rank_tile_bf16");
        try h.rank_tile_bf16.allowDynamicShared(tile * 8);
        h.rank_merge = try h.mod.function("tf_fxlh_rank_merge");
        try h.rank_merge.allowDynamicShared(@intCast(slots(vocab) * 8));
        h.gather = try h.mod.function("tf_fxlh_gather");
        h.rescore = try h.mod.function("tf_fxlh_rescore");
        h.patch_bf16 = try h.mod.function("tf_fxlh_patch_bf16");
        std.log.info("flashnext: lm_head affine4 armed from {s}: {d} MiB codes, {d} MiB staging; top-{d} rescored in bf16", .{
            dir,
            w_bytes >> 20,
            try stageBytes(vocab, k) >> 20,
            kcov,
        });
        return h;
    }

    pub fn deinit(h: *Head) void {
        h.stage.free();
        h.q.free();
        h.mod.unload();
        h.gpa.destroy(h);
    }

    /// Affine-4 GEMV over all `n` rows into `out` (bf16), then chunked top-`kcov` exact bf16 rescore.
    pub fn project(h: *Head, pass: anytype, out: u64, n: usize) !void {
        if (n == 0) return error.HeadA4RowsUnsupported;
        _ = try pass.lane(pass.s.mixed, pass.s.xsm, h.q, out, pass.s.dummy, n, 1);
        var row0: usize = 0;
        while (row0 < n) {
            const rows = @min(rows_max, n - row0);
            try h.rescoreChunk(pass, pass.s.mixed + row0 * h.k * 2, out + row0 * h.vocab * 2, rows);
            row0 += rows;
        }
    }

    fn rescoreChunk(h: *Head, pass: anytype, mixed: u64, out: u64, n: usize) !void {
        const stream = pass.stream;
        const tiles = tilesOf(h.vocab);
        try launch(stream, h.rank_tile_bf16, .{ tiles, n, 1 }, 256, tile * 8, .{
            out, h.est.part, ci(h.vocab), ci(kcov), ci(n), ci(tile),
        });
        try launch(stream, h.rank_merge, .{ n, 1, 1 }, 256, @intCast(slots(h.vocab) * 8), .{
            h.est.part, h.est.ids, ci(tiles), ci(n), ci(kcov), ci(slots(h.vocab)),
        });
        const cands = n * kcov;
        try launch(stream, h.gather, .{ cands, 1, 1 }, 128, 0, .{
            pass.m.head.w.ptr, h.est.ids, h.est.gath, ci(n), ci(kcov), ci(h.k),
        });
        try launch(stream, h.rescore, .{ (cands + 127) / 128, 1, 1 }, 128, 0, .{
            h.est.gath, mixed, h.est.resc, ci(cands), ci(kcov), ci(h.k),
        });
        try launch(stream, h.patch_bf16, .{ n, 1, 1 }, 128, 0, .{
            out, h.est.ids, h.est.resc, ci(h.vocab), ci(kcov), ci(n),
        });
    }
};

fn ci(x: usize) c_int {
    return @intCast(x);
}

fn launch(stream: cuda.Stream, f: cuda.Function, grid: [3]usize, threads: u32, shared: u32, args: anytype) !void {
    var a: cuda.Args = .{};
    inline for (args) |v| a.add(v);
    try cuda.launch.launch(f, .{
        .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) },
        .block = .{ .x = threads },
        .shared = shared,
    }, stream, &a);
}

test "affine4 head staging fits without a full-vocab fp32 buffer" {
    const t = std.testing;
    const total = try stageBytes(248_320, 2_048);
    // part (~0.5 MB) + ids/resc (~16 KB) + gath (~8.4 MB) ~= 8.9 MB
    try t.expect(total > 8 * (1 << 20) and total < 12 * (1 << 20));
    var st: Stage = undefined;
    _ = try placeStage(248_320, 2_048, 0x1000, &st);
    try t.expectEqual(@as(u64, 0x1000), st.part);
    try t.expect(st.ids > st.part and st.resc > st.ids and st.gath > st.resc);
}
