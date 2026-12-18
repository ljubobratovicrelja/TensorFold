//! NemoChonk SM 12.1 CUDA kernel handles and typed launch wrappers (reuses qmmf.Lane, dense_rows, sample).
const std = @import("std");
const cuda = @import("cuda");

const Driver = cuda.Driver;
const Module = cuda.Module;
const Function = cuda.Function;
const Stream = cuda.Stream;
const launch = cuda.launch;

pub const Kernels = struct {
    lane: cuda.qmmf.Lane,
    dense: cuda.dense_rows.DenseRows,
    sample_mod: Module,
    draws: cuda.sample.Draws,

    wr_mod: Module,
    embed_wide: Function,
    embed_single: Function,
    wide_read_norm: Function,
    wide_write: Function,
    clamped_relu2: Function,
    rmsnorm: Function,
    rmsnorm_add: Function,
    add_bf16: Function,
    concat2_bf16: Function,
    f32_to_bf16: Function,
    argmax_f32: Function,

    moe_mod: Module,
    route_topk: Function,
    mxfp4_w1_relu2: Function,
    mxfp4_w2: Function,
    moe_combine_norm: Function,

    gdp_mod: Module,
    gdp_conv1d: Function,
    gdp_recurrence: Function,
    gdp_onorm_gate: Function,

    dsa_mod: Module,
    layernorm: Function,
    kv_idx_write: Function,
    dsa_scores: Function,
    dsa_topk: Function,
    mqa_split: Function,
    mqa_merge: Function,

    pub fn load(ctx: *const cuda.Context) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const cap = try ctx.d.currentCapability();
        if (cap != 121) return error.UnsupportedNemoChonkSm;

        var lane = try cuda.qmmf.Lane.load(ctx.d, cap / 10);
        errdefer lane.unload();
        try lane.loadPrompt(ctx.d);

        var dense = try cuda.dense_rows.DenseRows.load(ctx.d);
        errdefer dense.unload();

        var sample_mod = try Module.load(ctx.d, cuda.kernels.sample);
        errdefer sample_mod.unload();
        const draws = try cuda.sample.Draws.resolve(sample_mod);

        var wr_mod = try Module.load(ctx.d, cuda.kernels.nemochonk_wide_res);
        errdefer wr_mod.unload();
        var moe_mod = try Module.load(ctx.d, cuda.kernels.nemochonk_mxfp4_moe);
        errdefer moe_mod.unload();
        var gdp_mod = try Module.load(ctx.d, cuda.kernels.nemochonk_gdp);
        errdefer gdp_mod.unload();
        var dsa_mod = try Module.load(ctx.d, cuda.kernels.nemochonk_dsa);
        errdefer dsa_mod.unload();

        return .{
            .lane = lane,
            .dense = dense,
            .sample_mod = sample_mod,
            .draws = draws,
            .wr_mod = wr_mod,
            .embed_wide = try wr_mod.function("nemochonk_embed_wide"),
            .embed_single = try wr_mod.function("nemochonk_embed_single"),
            .wide_read_norm = try wr_mod.function("nemochonk_wide_read_norm"),
            .wide_write = try wr_mod.function("nemochonk_wide_write"),
            .clamped_relu2 = try wr_mod.function("nemochonk_clamped_relu2"),
            .rmsnorm = try wr_mod.function("nemochonk_rmsnorm"),
            .rmsnorm_add = try wr_mod.function("nemochonk_rmsnorm_add"),
            .add_bf16 = try wr_mod.function("nemochonk_add_bf16"),
            .concat2_bf16 = try wr_mod.function("nemochonk_concat2_bf16"),
            .f32_to_bf16 = try wr_mod.function("nemochonk_f32_to_bf16"),
            .argmax_f32 = try wr_mod.function("nemochonk_argmax_f32"),
            .moe_mod = moe_mod,
            .route_topk = try moe_mod.function("nemochonk_route_sigmoid_topk"),
            .mxfp4_w1_relu2 = try moe_mod.function("nemochonk_mxfp4_w1_relu2"),
            .mxfp4_w2 = try moe_mod.function("nemochonk_mxfp4_w2"),
            .moe_combine_norm = try moe_mod.function("nemochonk_moe_combine_norm"),
            .gdp_mod = gdp_mod,
            .gdp_conv1d = try gdp_mod.function("nemochonk_gdp_conv1d_silu"),
            .gdp_recurrence = try gdp_mod.function("nemochonk_gdp_recurrence"),
            .gdp_onorm_gate = try gdp_mod.function("nemochonk_gdp_onorm_gate"),
            .dsa_mod = dsa_mod,
            .layernorm = try dsa_mod.function("nemochonk_layernorm"),
            .kv_idx_write = try dsa_mod.function("nemochonk_kv_idx_write"),
            .dsa_scores = try dsa_mod.function("nemochonk_dsa_indexer_scores"),
            .dsa_topk = try dsa_mod.function("nemochonk_dsa_topk"),
            .mqa_split = try dsa_mod.function("nemochonk_sparse_mqa_split"),
            .mqa_merge = try dsa_mod.function("nemochonk_sparse_mqa_merge"),
        };
    }

    pub fn deinit(k: *Kernels) void {
        k.dsa_mod.unload();
        k.gdp_mod.unload();
        k.moe_mod.unload();
        k.wr_mod.unload();
        k.sample_mod.unload();
        k.dense.unload();
        k.lane.unload();
    }

    fn i32v(x: usize) i32 {
        return @intCast(x);
    }
    fn u32v(x: usize) u32 {
        return @intCast(x);
    }

    pub fn embedWide(k: *const Kernels, s: Stream, ids: u64, w: u64, streams: u64, r: usize, h: usize, n_s: usize) !void {
        var a: launch.Args = .{};
        inline for (.{ ids, w, streams, i32v(r), i32v(h), i32v(n_s) }) |v| a.add(v);
        try launch.launch(k.embed_wide, .{ .grid = .{ .x = u32v((h + 255) / 256), .y = u32v(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn embedSingle(k: *const Kernels, s: Stream, ids: u64, w: u64, out: u64, r: usize, h: usize) !void {
        var a: launch.Args = .{};
        inline for (.{ ids, w, out, i32v(r), i32v(h) }) |v| a.add(v);
        try launch.launch(k.embed_single, .{ .grid = .{ .x = u32v((h + 255) / 256), .y = u32v(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn wideReadNorm(k: *const Kernels, s: Stream, streams: u64, rlog: u64, nw: u64, out: u64, r: usize, h: usize, n_s: usize, eps: f32) !void {
        var a: launch.Args = .{};
        inline for (.{ streams, rlog, nw, out, i32v(r), i32v(h), i32v(n_s), eps }) |v| a.add(v);
        try launch.launch(k.wide_read_norm, .{ .grid = .{ .x = u32v(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn wideWrite(k: *const Kernels, s: Stream, streams: u64, upd: u64, extra: u64, wlog: u64, retlog: u64, r: usize, h: usize, n_s: usize, max_forget: f32) !void {
        var a: launch.Args = .{};
        inline for (.{ streams, upd, extra, wlog, retlog, i32v(r), i32v(h), i32v(n_s), max_forget }) |v| a.add(v);
        try launch.launch(k.wide_write, .{ .grid = .{ .x = u32v((h + 255) / 256), .y = u32v(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn clampedRelu2(k: *const Kernels, s: Stream, x: u64, out: u64, numel: usize, clamp: f32) !void {
        var a: launch.Args = .{};
        inline for (.{ x, out, @as(i64, @intCast(numel)), clamp, 1.0 / clamp }) |v| a.add(v);
        try launch.launch(k.clamped_relu2, .{ .grid = .{ .x = u32v((numel + 255) / 256) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn rmsNorm(k: *const Kernels, s: Stream, x: u64, w: u64, out: u64, r: usize, h: usize, eps: f32) !void {
        var a: launch.Args = .{};
        inline for (.{ x, w, out, i32v(r), i32v(h), eps }) |v| a.add(v);
        try launch.launch(k.rmsnorm, .{ .grid = .{ .x = u32v(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn rmsNormAdd(k: *const Kernels, s: Stream, x: u64, res: u64, w: u64, out: u64, r: usize, h: usize, eps: f32) !void {
        var a: launch.Args = .{};
        inline for (.{ x, res, w, out, i32v(r), i32v(h), eps }) |v| a.add(v);
        try launch.launch(k.rmsnorm_add, .{ .grid = .{ .x = u32v(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn addBf16(k: *const Kernels, s: Stream, a_ptr: u64, b_ptr: u64, out: u64, numel: usize) !void {
        var a: launch.Args = .{};
        inline for (.{ a_ptr, b_ptr, out, @as(i64, @intCast(numel)) }) |v| a.add(v);
        try launch.launch(k.add_bf16, .{ .grid = .{ .x = u32v((numel + 255) / 256) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn concat2Bf16(k: *const Kernels, s: Stream, a_ptr: u64, b_ptr: u64, out: u64, r: usize, h: usize) !void {
        var a: launch.Args = .{};
        inline for (.{ a_ptr, b_ptr, out, i32v(r), i32v(h) }) |v| a.add(v);
        try launch.launch(k.concat2_bf16, .{ .grid = .{ .x = u32v((h + 255) / 256), .y = u32v(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn f32ToBf16(k: *const Kernels, s: Stream, src: u64, dst: u64, numel: usize) !void {
        var a: launch.Args = .{};
        inline for (.{ src, dst, @as(i64, @intCast(numel)) }) |v| a.add(v);
        try launch.launch(k.f32_to_bf16, .{ .grid = .{ .x = u32v((numel + 255) / 256) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn argmaxF32(k: *const Kernels, s: Stream, logits: u64, out_ids: u64, r: usize, v: usize) !void {
        var a: launch.Args = .{};
        inline for (.{ logits, out_ids, i32v(r), i32v(v) }) |val| a.add(val);
        try launch.launch(k.argmax_f32, .{ .grid = .{ .x = u32v(r) }, .block = .{ .x = 1024 } }, s, &a);
    }

    pub fn routeTopk(k: *const Kernels, s: Stream, logits: u64, bias: u64, idx: u64, wt: u64, r: usize, e: usize, topk: usize, scale: f32) !void {
        var a: launch.Args = .{};
        inline for (.{ logits, bias, idx, wt, i32v(r), i32v(e), i32v(topk), scale }) |v| a.add(v);
        try launch.launch(k.route_topk, .{ .grid = .{ .x = u32v(r) }, .block = .{ .x = 32 } }, s, &a);
    }

    pub fn mxfp4W1Relu2(k: *const Kernels, s: Stream, x: u64, idx: u64, w_c: u64, w_s: u64, inter: u64, r: usize, topk: usize, n: usize, k_dim: usize, clamp: f32) !void {
        var a: launch.Args = .{};
        inline for (.{ x, idx, w_c, w_s, inter, i32v(r), i32v(topk), i32v(n), i32v(k_dim), clamp, 1.0 / clamp }) |v| a.add(v);
        try launch.launch(k.mxfp4_w1_relu2, .{ .grid = .{ .x = u32v((n + 15) / 16), .y = u32v(r * topk) }, .block = .{ .x = 128 }, .shared = u32v(k_dim * 4) }, s, &a);
    }

    pub fn mxfp4W2(k: *const Kernels, s: Stream, inter: u64, idx: u64, w_c: u64, w_s: u64, pair_out: u64, r: usize, topk: usize, n: usize, k_dim: usize) !void {
        var a: launch.Args = .{};
        inline for (.{ inter, idx, w_c, w_s, pair_out, i32v(r), i32v(topk), i32v(n), i32v(k_dim) }) |v| a.add(v);
        try launch.launch(k.mxfp4_w2, .{ .grid = .{ .x = u32v((n + 3) / 4), .y = u32v(r * topk) }, .block = .{ .x = 128 }, .shared = u32v(k_dim * 4) }, s, &a);
    }

    pub fn moeCombineNorm(k: *const Kernels, s: Stream, pair_out: u64, wt: u64, nw: u64, out: u64, r: usize, topk: usize, d: usize, eps: f32) !void {
        var a: launch.Args = .{};
        inline for (.{ pair_out, wt, nw, out, i32v(r), i32v(topk), i32v(d), eps }) |v| a.add(v);
        try launch.launch(k.moe_combine_norm, .{ .grid = .{ .x = u32v(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn gdpConv1d(k: *const Kernels, s: Stream, in_b: u64, w: u64, st: u64, out_b: u64, snap: u64, snap_stride: usize, r: usize, d: usize) !void {
        var a: launch.Args = .{};
        inline for (.{ in_b, w, st, out_b, snap, @as(i64, @intCast(snap_stride)), i32v(r), i32v(d) }) |v| a.add(v);
        try launch.launch(k.gdp_conv1d, .{ .grid = .{ .x = u32v((d + 255) / 256) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn gdpRecurrence(k: *const Kernels, s: Stream, q: u64, kk: u64, vv: u64, dec: u64, bet: u64, alog: u64, dtb: u64, st: u64, out: u64, snap: u64, snap_stride: usize, r: usize, nh: usize, hh: usize) !void {
        var a: launch.Args = .{};
        inline for (.{ q, kk, vv, dec, bet, alog, dtb, st, out, snap, @as(i64, @intCast(snap_stride)), i32v(r), i32v(nh), i32v(hh) }) |v| a.add(v);
        try launch.launch(k.gdp_recurrence, .{ .grid = .{ .x = u32v(nh) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn gdpOnormGate(k: *const Kernels, s: Stream, x: u64, gate: u64, w: u64, out: u64, r: usize, nh: usize, dv: usize, eps: f32) !void {
        var a: launch.Args = .{};
        inline for (.{ x, gate, w, out, i32v(r), i32v(nh), i32v(dv), eps }) |v| a.add(v);
        try launch.launch(k.gdp_onorm_gate, .{ .grid = .{ .x = u32v(nh), .y = u32v(r) }, .block = .{ .x = u32v(dv) } }, s, &a);
    }

    pub fn layerNorm(k: *const Kernels, s: Stream, x: u64, w: u64, b: u64, out: u64, r: usize, d: usize, eps: f32) !void {
        var a: launch.Args = .{};
        inline for (.{ x, w, b, out, i32v(r), i32v(d), eps }) |v| a.add(v);
        try launch.launch(k.layernorm, .{ .grid = .{ .x = u32v(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn kvIdxWrite(k: *const Kernels, s: Stream, kk: u64, vv: u64, ik: u64, kc: u64, vc: u64, ic: u64, r: usize, pos0: usize, d_kv: usize, d_idx: usize) !void {
        var a: launch.Args = .{};
        inline for (.{ kk, vv, ik, kc, vc, ic, i32v(r), i32v(pos0), i32v(d_kv), i32v(d_idx) }) |v| a.add(v);
        try launch.launch(k.kv_idx_write, .{ .grid = .{ .x = u32v((d_kv + 255) / 256), .y = u32v(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn dsaScores(k: *const Kernels, s: Stream, qi: u64, wi: u64, ic: u64, sc: u64, r: usize, pos0: usize, h_idx: usize, max_l: usize) !void {
        var a: launch.Args = .{};
        inline for (.{ qi, wi, ic, sc, i32v(r), i32v(pos0), i32v(h_idx), i32v(max_l) }) |v| a.add(v);
        try launch.launch(k.dsa_scores, .{ .grid = .{ .x = u32v((max_l + 3) / 4), .y = u32v(r) }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn dsaTopk(k: *const Kernels, s: Stream, sc: u64, tk: u64, r: usize, pos0: usize, topk: usize, max_l: usize) !void {
        var a: launch.Args = .{};
        inline for (.{ sc, tk, i32v(r), i32v(pos0), i32v(topk), i32v(max_l) }) |v| a.add(v);
        try launch.launch(k.dsa_topk, .{ .grid = .{ .x = u32v(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn sparseMqa(k: *const Kernels, s: Stream, q: u64, kc: u64, vc: u64, tk: u64, po: u64, pml: u64, out: u64, r: usize, pos0: usize, nh: usize, topk: usize, n_splits: usize) !void {
        var a: launch.Args = .{};
        inline for (.{ q, kc, vc, tk, po, pml, i32v(r), i32v(pos0), i32v(nh), i32v(topk), i32v(n_splits) }) |v| a.add(v);
        try launch.launch(k.mqa_split, .{ .grid = .{ .x = u32v(nh), .y = u32v(r), .z = u32v(n_splits) }, .block = .{ .x = 128 } }, s, &a);
        var b: launch.Args = .{};
        inline for (.{ po, pml, out, i32v(r), i32v(nh), i32v(n_splits) }) |v| b.add(v);
        try launch.launch(k.mqa_merge, .{ .grid = .{ .x = u32v(nh), .y = u32v(r) }, .block = .{ .x = 256 } }, s, &b);
    }
};
