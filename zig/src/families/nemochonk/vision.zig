//! NemoChonk's Pixtral vision tower + patch_merge projector (CUDA SM 12.1): merge-order f32 patches -> bf16 features.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg = @import("config.zig");

const Allocator = std.mem.Allocator;
const DeviceBuffer = cuda.DeviceBuffer;
const vit = cuda.vit;

/// The vision geometry the SM 12.1 kernels run (params.json's vision_encoder checks it too).
const layers = 30;

/// One image's patch grid dimensions (rows, columns), both even.
pub const Grid = struct { h: u32, w: u32 };

const LayerW = struct { attn_norm: u64, ffn_norm: u64, qkv: u64, wo: u64, w13: u64, w2: u64 };

const WeightLayout = struct {
    patch_w: u64,
    ln_pre: u64,
    layers: [layers]LayerW,
    pre_mm_norm: u64,
    merging: u64,
    w_in: u64,
    w_out: u64,
    cos: u64,
    sin: u64,
    total: u64,
};

const Buffers = struct {
    px32: u64, // f32 [max_patches, patch_in]
    px16: u64, // bf16 [max_patches, patch_k]
    x: u64, // bf16 [max_patches, hidden]: the residual
    xn: u64, // bf16 [max_patches, hidden]: normed rows, a Linear's output, or the reuse slot
    qkv: u64, // bf16 [max_patches, 3*hidden]
    att: u64, // bf16 [max_patches, hidden]: attention output
    o: u64, // bf16 [max_patches, hidden]: a Linear's output before the residual add
    wide: u64, // bf16 [max_patches, 2*intermediate]: fused w1|w3 output
    act: u64, // bf16 [max_patches, intermediate]: SwiGLU output
    merged: u64, // bf16 [max_tokens, 4*hidden]
    e: u64, // bf16 [max_tokens, text_hidden]
};

const Scratch = struct { b: Buffers, total: u64 };

const Fns = struct {
    splice: cuda.Function,
    patch_cast: cuda.Function,
    rope: cuda.Function,
    merge: cuda.Function,
    rmsnorm: cuda.Function,
    add_bf16: cuda.Function,
};

pub const Tower = struct {
    gpa: Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    c: cfg.VisionConfig,
    mod: cuda.Module,
    wmod: cuda.Module,
    f: Fns,
    vk: vit.Kernels,
    att: vit.Attention,
    g: vit.Gemms,
    act_rows: cuda.act_rows.ActRows,
    weights: DeviceBuffer,
    scratch: DeviceBuffer,
    wl: WeightLayout,
    b: Buffers,

    /// 110 * 110: one image at the image_size limit.
    pub const max_patches: usize = 12100;

    pub fn load(gpa: Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, dir: []const u8, c: cfg.VisionConfig) !*Tower {
        if (c.hidden != 2048 or c.heads != 16 or c.layers != layers or c.intermediate != 6144 or
            c.patch != 14 or c.merge != 2 or c.image_size != 1540 or c.text_hidden != 3072 or c.eps != 1e-5)
            return error.UnsupportedVisionGeometry;
        const t = try gpa.create(Tower);
        errdefer gpa.destroy(t);
        var mod = try cuda.Module.load(d, cuda.kernels.nemochonk_vision);
        errdefer mod.unload();
        var wmod = try cuda.Module.load(d, cuda.kernels.nemochonk_wide_res);
        errdefer wmod.unload();
        var vk = try vit.Kernels.load(d);
        errdefer vk.unload();
        var att = try vit.Attention.load(d);
        errdefer att.unload();
        var g = try vit.Gemms.init(gpa, d);
        errdefer g.deinit();
        var act_rows = try cuda.act_rows.ActRows.load(d);
        errdefer act_rows.unload();
        const f: Fns = .{
            .splice = try mod.function("nemochonk_vision_splice"),
            .patch_cast = try mod.function("nemochonk_vision_patch_cast"),
            .rope = try mod.function("nemochonk_vision_rope"),
            .merge = try mod.function("nemochonk_vision_merge"),
            .rmsnorm = try wmod.function("nemochonk_rmsnorm"),
            .add_bf16 = try wmod.function("nemochonk_add_bf16"),
        };
        var weights = try DeviceBuffer.alloc(d, weightBytes(c));
        errdefer weights.free();
        errdefer s.synchronize() catch {};
        try weights.fill8(0, s.handle);
        try s.synchronize();
        const wl = weightLayout(c, weights.ptr);
        try loadWeights(gpa, io, d, s, dir, c, wl);
        try s.synchronize();
        var scratch = try DeviceBuffer.alloc(d, scratchBytes(c, max_patches));
        errdefer scratch.free();
        const sl = scratchLayout(c, scratch.ptr, max_patches);
        t.* = .{
            .gpa = gpa,
            .d = d,
            .s = s,
            .c = c,
            .mod = mod,
            .wmod = wmod,
            .f = f,
            .vk = vk,
            .att = att,
            .g = g,
            .act_rows = act_rows,
            .weights = weights,
            .scratch = scratch,
            .wl = wl,
            .b = sl.b,
        };
        return t;
    }

    pub fn deinit(t: *Tower) void {
        t.scratch.free();
        t.weights.free();
        t.act_rows.unload();
        t.g.deinit();
        t.att.unload();
        t.vk.unload();
        t.wmod.unload();
        t.mod.unload();
        t.gpa.destroy(t);
    }

    /// Patches (merge-block order, f32) of one or more images -> merged bf16 features [sum(gh*gw/4), 3072] at `out`.
    pub fn encode(t: *Tower, pixels: []const f32, grids: []const Grid, out: u64) !void {
        return t.encodeImpl(pixels, grids, out, null);
    }

    /// Debug: the same run, copying the embed, each layer's residual and the merged rows to `stages` (one image).
    pub fn encodeStages(t: *Tower, pixels: []const f32, grids: []const Grid, out: u64, stages: u64) !void {
        if (grids.len != 1) return error.BadImageGrid;
        return t.encodeImpl(pixels, grids, out, stages);
    }

    fn encodeImpl(t: *Tower, pixels: []const f32, grids: []const Grid, out: u64, stages: ?u64) !void {
        const c = t.c;
        const hidden = c.hidden;
        const inter = c.intermediate;
        const out_hidden = c.text_hidden;
        const side = c.sidePatches();
        const patch_in = 3 * c.patch * c.patch;
        if (grids.len == 0) return error.BadImageGrid;
        var total_rows: usize = 0;
        for (grids) |g| {
            const h: usize = g.h;
            const w: usize = g.w;
            if (h == 0 or w == 0 or h % 2 != 0 or w % 2 != 0 or h > side or w > side) return error.BadImageGrid;
            const n = h * w;
            if (n > max_patches) return error.BadImageGrid;
            total_rows += n;
        }
        if (pixels.len != total_rows * patch_in) return error.BadImagePatches;
        const patch_k = aligned8(patch_in);
        const b = t.b;
        const wl = t.wl;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.headDim())));
        var row_off: usize = 0;
        var out_row: usize = 0;
        // host patch rows must stay alive until the stream's copies land
        errdefer t.s.synchronize() catch {};
        for (grids) |g| {
            const n = @as(usize, g.h) * g.w;
            const tokens = n / 4;
            const px = pixels[row_off * patch_in ..][0 .. n * patch_in];
            try cuda.copy_source.enqueue(t.d, b.px32, std.mem.sliceAsBytes(px), t.s);
            try t.patchCast(n, patch_in, patch_k);
            try t.g.run(t.s, b.px16, wl.patch_w, b.xn, n, hidden, patch_k, .bf16);
            try t.rmsNorm(b.xn, wl.ln_pre, b.x, n, hidden, c.eps);
            if (stages) |st| try t.stageCopy(st, b.x, n * hidden * 2);
            for (0..layers) |l| {
                const lw = wl.layers[l];
                try t.rmsNorm(b.x, lw.attn_norm, b.xn, n, hidden, c.eps);
                try t.g.run(t.s, b.xn, lw.qkv, b.qkv, n, 3 * hidden, hidden, .bf16);
                try t.rope(b.qkv, wl.cos, wl.sin, n, c.heads, c.headDim(), g.w, side);
                try t.att.full(t.s, b.qkv, b.att, n, c.heads, c.headDim(), scale);
                try t.g.run(t.s, b.att, lw.wo, b.o, n, hidden, hidden, .bf16);
                try t.addBf16(b.x, b.o, b.x, n * hidden);
                try t.rmsNorm(b.x, lw.ffn_norm, b.xn, n, hidden, c.eps);
                try t.g.run(t.s, b.xn, lw.w13, b.wide, n, 2 * inter, hidden, .bf16);
                try t.act_rows.swiglu(t.s, b.wide, 2 * inter, b.wide + inter * 2, 2 * inter, b.act, null, n, inter);
                try t.g.run(t.s, b.act, lw.w2, b.o, n, hidden, inter, .bf16);
                try t.addBf16(b.x, b.o, b.x, n * hidden);
                if (stages) |st| try t.stageCopy(st + @as(u64, (1 + l) * n * hidden * 2), b.x, n * hidden * 2);
            }
            // projector: RMSNorm, merge rows channel-major, merging layer, adapter with tanh GELU
            try t.rmsNorm(b.x, wl.pre_mm_norm, b.xn, n, hidden, c.eps);
            try t.merge(b.xn, b.merged, tokens, hidden);
            if (stages) |st| try t.stageCopy(st + @as(u64, (1 + layers) * n * hidden * 2), b.merged, tokens * 4 * hidden * 2);
            try t.g.run(t.s, b.merged, wl.merging, b.xn, tokens, hidden, 4 * hidden, .bf16);
            try t.g.run(t.s, b.xn, wl.w_in, b.e, tokens, out_hidden, hidden, .bf16);
            try t.vk.pointwise(t.s, b.e, null, b.e, tokens * out_hidden, .gelu_tanh);
            try t.g.run(t.s, b.e, wl.w_out, out + @as(u64, out_row * out_hidden * 2), tokens, out_hidden, out_hidden, .bf16);
            row_off += n;
            out_row += tokens;
        }
        try t.s.synchronize();
    }

    /// bf16 row override into the trunk's wide residual streams: src[r] >= 0 copies row src[r] to all streams.
    pub fn splice(t: *Tower, s: cuda.Stream, features: u64, src: u64, streams: u64, rows: usize, hidden: usize, n_res: usize) !void {
        if (rows == 0 or hidden == 0 or n_res == 0) return;
        var a: cuda.Args = .{};
        a.add(features);
        a.add(src);
        a.add(streams);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(hidden)));
        a.add(@as(i32, @intCast(n_res)));
        const gx = @as(u32, @intCast((hidden + 255) / 256));
        try cuda.launch.launch(t.f.splice, .{ .grid = .{ .x = gx, .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    fn stageCopy(t: *Tower, dst: u64, src: u64, n: usize) !void {
        if (n == 0) return;
        try t.d.check(t.d.api.cuMemcpyDtoDAsync_v2(dst, src, n, t.s.handle), "vision stage copy");
    }

    fn patchCast(t: *Tower, rows: usize, in_cols: usize, out_cols: usize) !void {
        const total = rows * out_cols;
        var a: cuda.Args = .{};
        a.add(t.b.px32);
        a.add(t.b.px16);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(in_cols)));
        a.add(@as(i32, @intCast(out_cols)));
        try cuda.launch.launch(t.f.patch_cast, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, t.s, &a);
    }

    fn rmsNorm(t: *Tower, x: u64, w: u64, o: u64, rows: usize, hidden: usize, eps: f32) !void {
        var a: cuda.Args = .{};
        a.add(x);
        a.add(w);
        a.add(o);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(hidden)));
        a.add(eps);
        try cuda.launch.launch(t.f.rmsnorm, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, t.s, &a);
    }

    fn addBf16(t: *Tower, x: u64, y: u64, o: u64, numel: usize) !void {
        var a: cuda.Args = .{};
        a.add(x);
        a.add(y);
        a.add(o);
        a.add(@as(i64, @intCast(numel)));
        try cuda.launch.launch(t.f.add_bf16, .{ .grid = .{ .x = @intCast((numel + 255) / 256) }, .block = .{ .x = 256 } }, t.s, &a);
    }

    fn rope(t: *Tower, qkv: u64, cos_t: u64, sin_t: u64, rows: usize, heads: usize, dim: usize, gw: u32, side: usize) !void {
        var a: cuda.Args = .{};
        a.add(qkv);
        a.add(cos_t);
        a.add(sin_t);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(heads)));
        a.add(@as(i32, @intCast(dim)));
        a.add(@as(i32, @intCast(gw)));
        a.add(@as(i32, @intCast(side)));
        try cuda.launch.launch(t.f.rope, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(2 * heads) }, .block = .{ .x = 64 } }, t.s, &a);
    }

    fn merge(t: *Tower, x: u64, merged: u64, tokens: usize, hidden: usize) !void {
        var a: cuda.Args = .{};
        a.add(x);
        a.add(merged);
        a.add(@as(i32, @intCast(tokens)));
        a.add(@as(i32, @intCast(hidden)));
        try cuda.launch.launch(t.f.merge, .{ .grid = .{ .x = @intCast(tokens) }, .block = .{ .x = 256 } }, t.s, &a);
    }
};

/// Debug stage bytes for one `patches`-row image: embed, each layer's residual, then the merged rows.
pub fn stageBytes(c: cfg.VisionConfig, patches: usize) u64 {
    const tokens = patches / 4;
    return @as(u64, (1 + layers) * patches * c.hidden + tokens * 4 * c.hidden) * 2;
}

/// The device bytes the tower's weights take: bf16 tensors (wq|wk|wv and w1|w3 fused) and the RoPE tables.
pub fn weightBytes(c: cfg.VisionConfig) u64 {
    return weightLayout(c, 0).total;
}

/// The scratch one tower call needs for an image of up to `max_patches` patches.
pub fn scratchBytes(c: cfg.VisionConfig, max_patches: usize) u64 {
    return scratchLayout(c, 0, max_patches).total;
}

fn aligned256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

fn aligned8(n: usize) usize {
    return (n + 7) & ~@as(usize, 7);
}

fn bump(at: *usize, base: u64, size: usize) u64 {
    const off = aligned256(at.*);
    at.* = off + size;
    return base + off;
}

fn weightLayout(c: cfg.VisionConfig, base: u64) WeightLayout {
    const hidden = c.hidden;
    const inter = c.intermediate;
    const text = c.text_hidden;
    const patch_k = aligned8(3 * c.patch * c.patch);
    const side = c.sidePatches();
    const pairs = c.headDim() / 2;
    var at: usize = 0;
    var l: WeightLayout = undefined;
    l.patch_w = bump(&at, base, hidden * patch_k * 2);
    l.ln_pre = bump(&at, base, hidden * 2);
    for (&l.layers) |*lw| {
        lw.* = .{
            .attn_norm = bump(&at, base, hidden * 2),
            .qkv = bump(&at, base, 3 * hidden * hidden * 2),
            .wo = bump(&at, base, hidden * hidden * 2),
            .ffn_norm = bump(&at, base, hidden * 2),
            .w13 = bump(&at, base, 2 * inter * hidden * 2),
            .w2 = bump(&at, base, hidden * inter * 2),
        };
    }
    l.pre_mm_norm = bump(&at, base, hidden * 2);
    l.merging = bump(&at, base, hidden * 4 * hidden * 2);
    l.w_in = bump(&at, base, text * hidden * 2);
    l.w_out = bump(&at, base, text * text * 2);
    l.cos = bump(&at, base, side * side * pairs * 4);
    l.sin = bump(&at, base, side * side * pairs * 4);
    l.total = aligned256(at);
    return l;
}

fn scratchLayout(c: cfg.VisionConfig, base: u64, max_patches: usize) Scratch {
    const hidden = c.hidden;
    const inter = c.intermediate;
    const text = c.text_hidden;
    const patch_in = 3 * c.patch * c.patch;
    const patch_k = aligned8(patch_in);
    const tokens = max_patches / 4;
    var at: usize = 0;
    var b: Buffers = undefined;
    b.px32 = bump(&at, base, max_patches * patch_in * 4);
    b.px16 = bump(&at, base, max_patches * patch_k * 2);
    b.x = bump(&at, base, max_patches * hidden * 2);
    b.xn = bump(&at, base, max_patches * hidden * 2);
    b.qkv = bump(&at, base, max_patches * 3 * hidden * 2);
    b.att = bump(&at, base, max_patches * hidden * 2);
    b.o = bump(&at, base, max_patches * hidden * 2);
    b.wide = bump(&at, base, max_patches * 2 * inter * 2);
    b.act = bump(&at, base, max_patches * inter * 2);
    b.merged = bump(&at, base, tokens * 4 * hidden * 2);
    b.e = bump(&at, base, tokens * text * 2);
    return .{ .b = b, .total = aligned256(at) };
}

fn fillRopeTable(c: cfg.VisionConfig, cos_t: []f32, sin_t: []f32) void {
    const pairs = c.headDim() / 2;
    const half = pairs / 2;
    const side = c.sidePatches();
    var inv: [64]f32 = undefined;
    const dimf: f32 = @floatFromInt(c.headDim());
    for (&inv, 0..) |*f, j| {
        const e: f32 = @as(f32, @floatFromInt(2 * j)) / dimf;
        f.* = 1.0 / std.math.pow(f32, c.rope_theta, e);
    }
    for (0..side) |row| for (0..side) |col| {
        const cell = (row * side + col) * pairs;
        for (0..pairs) |p| {
            const pos: f32 = @floatFromInt(if (p < half) row else col);
            const freq = if (p < half) inv[2 * p] else inv[2 * (p - half) + 1];
            const ang = pos * freq;
            cos_t[cell + p] = @cos(ang);
            sin_t[cell + p] = @sin(ang);
        }
    };
}

fn loadWeights(gpa: Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, dir: []const u8, c: cfg.VisionConfig, wl: WeightLayout) !void {
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer {
        s.synchronize() catch {};
        ck.close();
    }
    const hidden = c.hidden;
    const inter = c.intermediate;
    const text = c.text_hidden;
    const patch_in = 3 * c.patch * c.patch;
    const patch_k = aligned8(patch_in);
    const htodSync = struct {
        fn f(dd: *const cuda.Driver, dst: u64, bytes: []const u8) !void {
            if (bytes.len == 0) return;
            try dd.check(dd.api.cuMemcpyHtoD_v2(dst, bytes.ptr, bytes.len), "htod vision weight");
        }
    }.f;
    // patch conv [hidden, 3, 14, 14] -> [hidden, 592], the last 4 columns zero so K is a multiple of 8
    {
        const t = try ck.expect("vision_encoder.patch_conv.weight", .bf16, &.{ hidden, 3, c.patch, c.patch });
        const host = try gpa.alloc(u16, hidden * patch_k);
        defer gpa.free(host);
        @memset(host, 0);
        for (0..hidden) |r| {
            const src_row = t.bytes[r * patch_in * 2 ..][0 .. patch_in * 2];
            const dst_row = std.mem.sliceAsBytes(host[r * patch_k ..][0..patch_in]);
            @memcpy(dst_row, src_row);
        }
        try htodSync(d, wl.patch_w, std.mem.sliceAsBytes(host));
    }
    try d.check(d.api.cuMemcpyHtoDAsync_v2(wl.ln_pre, (try ck.expect("vision_encoder.ln_pre.weight", .bf16, &.{hidden})).bytes.ptr, hidden * 2, s.handle), "htod ln_pre");
    const get = struct {
        fn f(ckpt: *core.checkpoint.Checkpoint, dd: *const cuda.Driver, ss: cuda.Stream, dst: u64, name: []const u8, dims: []const usize) !void {
            const t = try ckpt.expect(name, .bf16, dims);
            try dd.check(dd.api.cuMemcpyHtoDAsync_v2(dst, t.bytes.ptr, t.bytes.len, ss.handle), "htod vision weight");
        }
    }.f;
    for (0..layers) |i| {
        var nb: [256]u8 = undefined;
        const p = struct {
            fn name(buf: []u8, layer: usize, rel: []const u8) ![]const u8 {
                return std.fmt.bufPrint(buf, "vision_encoder.transformer.layers.{d}.{s}", .{ layer, rel });
            }
        }.name;
        const lw = wl.layers[i];
        try get(&ck, d, s, lw.attn_norm, try p(&nb, i, "attention_norm.weight"), &.{hidden});
        try get(&ck, d, s, lw.qkv, try p(&nb, i, "attention.wq.weight"), &.{ hidden, hidden });
        try get(&ck, d, s, lw.qkv + hidden * hidden * 2, try p(&nb, i, "attention.wk.weight"), &.{ hidden, hidden });
        try get(&ck, d, s, lw.qkv + 2 * hidden * hidden * 2, try p(&nb, i, "attention.wv.weight"), &.{ hidden, hidden });
        try get(&ck, d, s, lw.wo, try p(&nb, i, "attention.wo.weight"), &.{ hidden, hidden });
        try get(&ck, d, s, lw.ffn_norm, try p(&nb, i, "ffn_norm.weight"), &.{hidden});
        try get(&ck, d, s, lw.w13, try p(&nb, i, "feed_forward.w1.weight"), &.{ inter, hidden });
        try get(&ck, d, s, lw.w13 + inter * hidden * 2, try p(&nb, i, "feed_forward.w3.weight"), &.{ inter, hidden });
        try get(&ck, d, s, lw.w2, try p(&nb, i, "feed_forward.w2.weight"), &.{ hidden, inter });
    }
    try get(&ck, d, s, wl.pre_mm_norm, "pre_mm_projector_norm.weight", &.{hidden});
    try get(&ck, d, s, wl.merging, "patch_merger.merging_layer.weight", &.{ hidden, 4 * hidden });
    try get(&ck, d, s, wl.w_in, "vision_language_adapter.w_in.weight", &.{ text, hidden });
    try get(&ck, d, s, wl.w_out, "vision_language_adapter.w_out.weight", &.{ text, text });
    // the 2D rotary tables over the 110 x 110 patch grid
    {
        const pairs = c.headDim() / 2;
        const cells = c.sidePatches() * c.sidePatches();
        const cos_h = try gpa.alloc(f32, cells * pairs);
        defer gpa.free(cos_h);
        const sin_h = try gpa.alloc(f32, cells * pairs);
        defer gpa.free(sin_h);
        fillRopeTable(c, cos_h, sin_h);
        try htodSync(d, wl.cos, std.mem.sliceAsBytes(cos_h));
        try htodSync(d, wl.sin, std.mem.sliceAsBytes(sin_h));
    }
    try s.synchronize();
}

test "vision weight layout: 3.1 GiB of tower weights above 256-byte alignment" {
    const c = cfg.VisionConfig{};
    const l = weightLayout(c, 0);
    try std.testing.expectEqual(weightBytes(c), l.total);
    try std.testing.expect(l.total > 3_000_000_000 and l.total < 3_400_000_000);
    try std.testing.expectEqual(@as(u64, 0), l.patch_w);
    try std.testing.expect(l.ln_pre % 256 == 0 and l.layers[1].qkv % 256 == 0 and l.layers[29].w2 % 256 == 0);
    try std.testing.expect(l.sin % 256 == 0 and l.total % 256 == 0);
}

test "vision rope table: row and column frequencies follow the reference's assignment" {
    const c = cfg.VisionConfig{};
    const pairs = c.headDim() / 2;
    const cells = c.sidePatches() * c.sidePatches();
    const cos_h = try std.testing.allocator.alloc(f32, cells * pairs);
    defer std.testing.allocator.free(cos_h);
    const sin_h = try std.testing.allocator.alloc(f32, cells * pairs);
    defer std.testing.allocator.free(sin_h);
    fillRopeTable(c, cos_h, sin_h);
    // pair 0 depends on the row only (freq 1), pair 32 on the column only (freq theta^(-1/128))
    const row: usize = 7;
    const col: usize = 9;
    const at = (row * 110 + col) * pairs;
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 7.0)), cos_h[at], 1e-6);
    const f1: f32 = 1.0 / std.math.pow(f32, 10000.0, @as(f32, 2.0) / 128.0);
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 9.0) * f1), cos_h[at + 32], 1e-5);
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 7.0)), sin_h[at], 1e-6);
}
