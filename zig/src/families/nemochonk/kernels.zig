//! NemoChonk SM 12.1 CUDA kernel handles: wide res, split-DV GDP, TC DSA, TC MXFP4 MoE, GPU packers, head rescore.
const std = @import("std");
const cuda = @import("cuda");

const Driver = cuda.Driver;
const Context = cuda.Context;
const Module = cuda.Module;
const Function = cuda.Function;
const Stream = cuda.Stream;
const launch = cuda.launch;

pub const max_lanes: usize = 16;
pub const head_kcov: usize = 64;
pub const head_tile: usize = 8192;
pub const moe_prefill_smem: u32 = 4 * (4 * 1024 + 4 * 34 * 16); // 25,088 bytes

pub const GdpLane = extern struct {
    conv_state: u64 = 0,
    conv_snap: u64 = 0,
    ssm_state: u64 = 0,
    ssm_snap: u64 = 0,
    row0: i32 = 0,
    rows: i32 = 0,
};

pub const GdpLanes = extern struct {
    l: [max_lanes]GdpLane = @splat(.{}),
    n: i32 = 0,
};

pub const DsaLane = extern struct {
    k_cache: u64 = 0,
    v_cache: u64 = 0,
    idx_cache: u64 = 0,
    pos0: i32 = 0,
    row0: i32 = 0,
    rows: i32 = 0,
};

pub const DsaLanes = extern struct {
    l: [max_lanes]DsaLane = @splat(.{}),
    pos_buf: u64 = 0,
    n: i32 = 0,
    pos_offset: i32 = 0,
};

pub const Kernels = struct {
    mod_wide: Module,
    mod_gdp: Module,
    mod_dsa: Module,
    mod_moe: Module,
    mod_head: Module,
    mod_sample: Module,

    lane: cuda.qmmf.Lane,
    draws: cuda.sample.Draws,
    sms: usize,

    // Wide residual, norms, MTP helpers, GPU linear packers
    fn_embed_wide: Function,
    fn_embed_single: Function,
    fn_wide_read_norm: Function,
    fn_wide_write: Function,
    fn_clamped_relu2: Function,
    fn_rmsnorm: Function,
    fn_rmsnorm_add: Function,
    fn_add_bf16: Function,
    fn_concat2_bf16: Function,
    fn_f32_to_bf16: Function,
    fn_argmax_part_f32: Function,
    fn_argmax_merge_f32: Function,
    fn_pack_bf16: Function,
    fn_quant_mxfp8_bf16: Function,
    fn_pack_mxfp8: Function,
    fn_quant_nvfp4_bf16: Function,
    fn_pack_nvfp4: Function,

    // Split-DV multi-lane GDP
    fn_gdp_front_lanes: Function,
    fn_gdp_shift_conv_lanes: Function,
    fn_gdp_recurrence_lanes: Function,
    fn_gdp_onorm_gate: Function,

    // Tensor Core multi-lane DSA
    fn_layernorm: Function,
    fn_kv_idx_write_lanes: Function,
    fn_kv_idx_write_lanes_fp8: Function,
    fn_dsa_indexer_tc: Function,
    fn_dsa_indexer_lanes: Function,
    fn_dsa_topk_lanes: Function,
    fn_dsa_mqa_tc_lanes: Function,
    fn_dsa_mqa_tc_lanes_fp8: Function,
    fn_sparse_mqa_merge: Function,

    // Grouped Tensor Core MXFP4 MoE
    fn_route_topk: Function,
    fn_moe_pack_mxfp4: Function,
    fn_moe_plan: Function,
    fn_mxfp4_w1_dec: Function,
    fn_mxfp4_w2_dec: Function,
    fn_mxfp4_w1_pre: Function,
    fn_mxfp4_w2_pre: Function,
    fn_moe_combine_norm: Function,

    // Two-tier lm_head top-64 exact BF16 rescore (reused from flashnext_head_fp8)
    fn_head_rank_tile: Function,
    fn_head_rank_merge: Function,
    fn_head_gather: Function,
    fn_head_rescore: Function,
    fn_head_patch: Function,

    pub fn load(ctx: *const Context) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const cap = try ctx.d.currentCapability();
        if (cap != 121) return error.UnsupportedNemoChonkSm;

        const d = ctx.d;
        var mod_wide = try Module.load(d, cuda.kernels.nemochonk_wide_res);
        errdefer mod_wide.unload();
        var mod_gdp = try Module.load(d, cuda.kernels.nemochonk_gdp);
        errdefer mod_gdp.unload();
        var mod_dsa = try Module.load(d, cuda.kernels.nemochonk_dsa);
        errdefer mod_dsa.unload();
        var mod_moe = try Module.load(d, cuda.kernels.nemochonk_mxfp4_moe);
        errdefer mod_moe.unload();
        var mod_head = try Module.load(d, cuda.kernels.flashnext_head_fp8);
        errdefer mod_head.unload();
        var mod_sample = try Module.load(d, cuda.kernels.sample);
        errdefer mod_sample.unload();

        var lane = try cuda.qmmf.Lane.load(d, cap / 10);
        errdefer lane.unload();
        try lane.loadPrompt(d);
        const sms: usize = if (lane.prompt_sms > 0) lane.prompt_sms else 48;

        const draws = try cuda.sample.Draws.resolve(mod_sample);

        const fn_head_rank_tile = try mod_head.function("tf_fxlh_rank_tile");
        try fn_head_rank_tile.allowDynamicShared(@intCast(head_tile * 8));
        const fn_head_rank_merge = try mod_head.function("tf_fxlh_rank_merge");
        try fn_head_rank_merge.allowDynamicShared(4096 * 8);

        return .{
            .mod_wide = mod_wide,
            .mod_gdp = mod_gdp,
            .mod_dsa = mod_dsa,
            .mod_moe = mod_moe,
            .mod_head = mod_head,
            .mod_sample = mod_sample,
            .lane = lane,
            .draws = draws,
            .sms = sms,
            .fn_embed_wide = try mod_wide.function("nemochonk_embed_wide"),
            .fn_embed_single = try mod_wide.function("nemochonk_embed_single"),
            .fn_wide_read_norm = try mod_wide.function("nemochonk_wide_read_norm"),
            .fn_wide_write = try mod_wide.function("nemochonk_wide_write"),
            .fn_clamped_relu2 = try mod_wide.function("nemochonk_clamped_relu2"),
            .fn_rmsnorm = try mod_wide.function("nemochonk_rmsnorm"),
            .fn_rmsnorm_add = try mod_wide.function("nemochonk_rmsnorm_add"),
            .fn_add_bf16 = try mod_wide.function("nemochonk_add_bf16"),
            .fn_concat2_bf16 = try mod_wide.function("nemochonk_concat2_bf16"),
            .fn_f32_to_bf16 = try mod_wide.function("nemochonk_f32_to_bf16"),
            .fn_argmax_part_f32 = try mod_wide.function("nemochonk_argmax_part_f32"),
            .fn_argmax_merge_f32 = try mod_wide.function("nemochonk_argmax_merge_f32"),
            .fn_pack_bf16 = try mod_wide.function("nemochonk_pack_bf16"),
            .fn_quant_mxfp8_bf16 = try mod_wide.function("nemochonk_quant_mxfp8_bf16"),
            .fn_pack_mxfp8 = try mod_wide.function("nemochonk_pack_mxfp8"),
            .fn_quant_nvfp4_bf16 = try mod_wide.function("nemochonk_quant_nvfp4_bf16"),
            .fn_pack_nvfp4 = try mod_wide.function("nemochonk_pack_nvfp4"),
            .fn_gdp_front_lanes = try mod_gdp.function("nemochonk_gdp_front_lanes"),
            .fn_gdp_shift_conv_lanes = try mod_gdp.function("nemochonk_gdp_shift_conv_lanes"),
            .fn_gdp_recurrence_lanes = try mod_gdp.function("nemochonk_gdp_recurrence_lanes"),
            .fn_gdp_onorm_gate = try mod_gdp.function("nemochonk_gdp_onorm_gate"),
            .fn_layernorm = try mod_dsa.function("nemochonk_layernorm"),
            .fn_kv_idx_write_lanes = try mod_dsa.function("nemochonk_kv_idx_write_lanes"),
            .fn_kv_idx_write_lanes_fp8 = try mod_dsa.function("nemochonk_kv_idx_write_lanes_fp8"),
            .fn_dsa_indexer_tc = try mod_dsa.function("nemochonk_dsa_indexer_tc"),
            .fn_dsa_indexer_lanes = try mod_dsa.function("nemochonk_dsa_indexer_lanes"),
            .fn_dsa_topk_lanes = try mod_dsa.function("nemochonk_dsa_topk_lanes"),
            .fn_dsa_mqa_tc_lanes = try mod_dsa.function("nemochonk_dsa_mqa_tc_lanes"),
            .fn_dsa_mqa_tc_lanes_fp8 = try mod_dsa.function("nemochonk_dsa_mqa_tc_lanes_fp8"),
            .fn_sparse_mqa_merge = try mod_dsa.function("nemochonk_sparse_mqa_merge"),
            .fn_route_topk = try mod_moe.function("nemochonk_route_sigmoid_topk"),
            .fn_moe_pack_mxfp4 = try mod_moe.function("nemochonk_moe_pack_mxfp4"),
            .fn_moe_plan = try mod_moe.function("nemochonk_moe_plan"),
            .fn_mxfp4_w1_dec = try mod_moe.function("nemochonk_mxfp4_w1_decode"),
            .fn_mxfp4_w2_dec = try mod_moe.function("nemochonk_mxfp4_w2_decode"),
            .fn_mxfp4_w1_pre = try mod_moe.function("nemochonk_mxfp4_w1_prefill"),
            .fn_mxfp4_w2_pre = try mod_moe.function("nemochonk_mxfp4_w2_prefill"),
            .fn_moe_combine_norm = try mod_moe.function("nemochonk_moe_combine_norm"),
            .fn_head_rank_tile = fn_head_rank_tile,
            .fn_head_rank_merge = fn_head_rank_merge,
            .fn_head_gather = try mod_head.function("tf_fxlh_gather"),
            .fn_head_rescore = try mod_head.function("tf_fxlh_rescore"),
            .fn_head_patch = try mod_head.function("tf_fxlh_patch"),
        };
    }

    pub fn deinit(k: *Kernels) void {
        k.lane.unload();
        k.mod_sample.unload();
        k.mod_head.unload();
        k.mod_moe.unload();
        k.mod_dsa.unload();
        k.mod_gdp.unload();
        k.mod_wide.unload();
    }

    fn cdiv(a: usize, b: usize) u32 {
        return @intCast((a + b - 1) / b);
    }

    // ---- GPU weight packers ----

    pub fn packBf16(k: *const Kernels, s: Stream, src: u64, dst: u64, n: usize, cols: usize) !void {
        const npad = cuda.mxfp8.padded(n);
        var a: launch.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(cols)));
        try launch.launch(k.fn_pack_bf16, .{ .grid = .{ .x = cdiv(npad * cols, 256) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn quantMxfp8Bf16(k: *const Kernels, s: Stream, src: u64, qscale: u64, raw_codes: u64, raw_scales: u64, n: usize, cols: usize) !void {
        const total_g = n * (cols / 32);
        var a: launch.Args = .{};
        a.add(src);
        a.add(qscale);
        a.add(raw_codes);
        a.add(raw_scales);
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(cols)));
        try launch.launch(k.fn_quant_mxfp8_bf16, .{ .grid = .{ .x = cdiv(total_g, 8) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn packMxfp8(k: *const Kernels, s: Stream, raw_codes: u64, raw_scales: u64, dst_codes: u64, dst_scales: u64, n: usize, cols: usize) !void {
        const npad = cuda.mxfp8.padded(n);
        var a: launch.Args = .{};
        a.add(raw_codes);
        a.add(raw_scales);
        a.add(dst_codes);
        a.add(dst_scales);
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(cols)));
        try launch.launch(k.fn_pack_mxfp8, .{ .grid = .{ .x = cdiv(npad * cols, 256) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn quantNvfp4Bf16(k: *const Kernels, s: Stream, src: u64, raw_codes: u64, raw_scales: u64, global_scale: f32, n: usize, cols: usize, mse_align: bool) !void {
        const total_g = n * (cols / 16);
        var a: launch.Args = .{};
        a.add(src);
        a.add(raw_codes);
        a.add(raw_scales);
        a.add(global_scale);
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(cols)));
        a.add(@as(i32, if (mse_align) 1 else 0));
        try launch.launch(k.fn_quant_nvfp4_bf16, .{ .grid = .{ .x = cdiv(total_g, 16) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn packNvfp4(k: *const Kernels, s: Stream, raw_codes: u64, raw_scales: u64, dst_words: u64, dst_scales: u64, n: usize, cols: usize) !void {
        const npad = cuda.nvfp4.padded(n);
        const total_w = (npad / 64) * (cols / 64) * 512;
        var a: launch.Args = .{};
        a.add(raw_codes);
        a.add(raw_scales);
        a.add(dst_words);
        a.add(dst_scales);
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(cols)));
        try launch.launch(k.fn_pack_nvfp4, .{ .grid = .{ .x = cdiv(total_w, 256) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn packMoeMxfp4(k: *const Kernels, s: Stream, codes: u64, scales: u64, dst: u64, e_cnt: usize, n: usize, cols: usize) !void {
        var a: launch.Args = .{};
        a.add(codes);
        a.add(scales);
        a.add(dst);
        a.add(@as(i32, @intCast(e_cnt)));
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(cols)));
        try launch.launch(k.fn_moe_pack_mxfp4, .{ .grid = .{ .x = @intCast(cols / 32), .y = @intCast(n / 32), .z = @intCast(e_cnt) }, .block = .{ .x = 32 } }, s, &a);
    }

    // ---- Wide residual & helpers ----

    pub fn embedWide(k: *const Kernels, s: Stream, ids: u64, emb: u64, streams: u64, r: usize, h: usize, n_res: usize) !void {
        var a: launch.Args = .{};
        a.add(ids);
        a.add(emb);
        a.add(streams);
        a.add(@as(i32, @intCast(r)));
        a.add(@as(i32, @intCast(h)));
        a.add(@as(i32, @intCast(n_res)));
        try launch.launch(k.fn_embed_wide, .{ .grid = .{ .x = cdiv(h, 256), .y = @intCast(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn embedSingle(k: *const Kernels, s: Stream, ids: u64, emb: u64, out: u64, r: usize, h: usize) !void {
        var a: launch.Args = .{};
        a.add(ids);
        a.add(emb);
        a.add(out);
        a.add(@as(i32, @intCast(r)));
        a.add(@as(i32, @intCast(h)));
        try launch.launch(k.fn_embed_single, .{ .grid = .{ .x = cdiv(h, 256), .y = @intCast(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn wideReadNorm(k: *const Kernels, s: Stream, streams: u64, read_l: u64, norm_w: u64, out: u64, r: usize, h: usize, n_res: usize, eps: f32) !void {
        var a: launch.Args = .{};
        a.add(streams);
        a.add(read_l);
        a.add(norm_w);
        a.add(out);
        a.add(@as(i32, @intCast(r)));
        a.add(@as(i32, @intCast(h)));
        a.add(@as(i32, @intCast(n_res)));
        a.add(eps);
        try launch.launch(k.fn_wide_read_norm, .{ .grid = .{ .x = @intCast(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn wideWrite(k: *const Kernels, s: Stream, streams: u64, upd: u64, extra: u64, wl: u64, rl: u64, r: usize, h: usize, n_res: usize, max_forget: f32) !void {
        var a: launch.Args = .{};
        a.add(streams);
        a.add(upd);
        a.add(extra);
        a.add(wl);
        a.add(rl);
        a.add(@as(i32, @intCast(r)));
        a.add(@as(i32, @intCast(h)));
        a.add(@as(i32, @intCast(n_res)));
        a.add(max_forget);
        try launch.launch(k.fn_wide_write, .{ .grid = .{ .x = cdiv(h, 256), .y = @intCast(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn clampedRelu2(k: *const Kernels, s: Stream, x: u64, out: u64, numel: usize, clamp: f32) !void {
        var a: launch.Args = .{};
        a.add(x);
        a.add(out);
        a.add(@as(i64, @intCast(numel)));
        a.add(clamp);
        a.add(@as(f32, 1.0 / clamp));
        try launch.launch(k.fn_clamped_relu2, .{ .grid = .{ .x = cdiv(numel, 256) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn rmsNorm(k: *const Kernels, s: Stream, x: u64, w: u64, out: u64, r: usize, h: usize, eps: f32) !void {
        var a: launch.Args = .{};
        a.add(x);
        a.add(w);
        a.add(out);
        a.add(@as(i32, @intCast(r)));
        a.add(@as(i32, @intCast(h)));
        a.add(eps);
        try launch.launch(k.fn_rmsnorm, .{ .grid = .{ .x = @intCast(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn rmsNormAdd(k: *const Kernels, s: Stream, x: u64, res: u64, w: u64, out: u64, r: usize, h: usize, eps: f32) !void {
        var a: launch.Args = .{};
        a.add(x);
        a.add(res);
        a.add(w);
        a.add(out);
        a.add(@as(i32, @intCast(r)));
        a.add(@as(i32, @intCast(h)));
        a.add(eps);
        try launch.launch(k.fn_rmsnorm_add, .{ .grid = .{ .x = @intCast(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn addBf16(k: *const Kernels, s: Stream, a_p: u64, b_p: u64, out: u64, numel: usize) !void {
        var a: launch.Args = .{};
        a.add(a_p);
        a.add(b_p);
        a.add(out);
        a.add(@as(i64, @intCast(numel)));
        try launch.launch(k.fn_add_bf16, .{ .grid = .{ .x = cdiv(numel, 256) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn concat2Bf16(k: *const Kernels, s: Stream, a_p: u64, b_p: u64, out: u64, r: usize, h: usize) !void {
        var a: launch.Args = .{};
        a.add(a_p);
        a.add(b_p);
        a.add(out);
        a.add(@as(i32, @intCast(r)));
        a.add(@as(i32, @intCast(h)));
        try launch.launch(k.fn_concat2_bf16, .{ .grid = .{ .x = cdiv(h, 256), .y = @intCast(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn f32ToBf16(k: *const Kernels, s: Stream, src: u64, dst: u64, numel: usize) !void {
        var a: launch.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(@as(i64, @intCast(numel)));
        try launch.launch(k.fn_f32_to_bf16, .{ .grid = .{ .x = cdiv(numel, 256) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// 32-CTA parallel argmax (+ optional single-pass softmax prob when out_probs != 0).
    pub fn argmaxF32(k: *const Kernels, s: Stream, logits: u64, part_buf: u64, out_ids: u64, out_probs: u64, r: usize, v: usize) !void {
        const part_val = part_buf;
        const part_idx = part_buf + r * 32 * 4;
        const part_sum: u64 = if (out_probs != 0) part_idx + r * 32 * 4 else 0;
        var a: launch.Args = .{};
        a.add(logits);
        a.add(part_val);
        a.add(part_idx);
        a.add(part_sum);
        a.add(@as(i32, @intCast(r)));
        a.add(@as(i32, @intCast(v)));
        try launch.launch(k.fn_argmax_part_f32, .{ .grid = .{ .x = 32, .y = @intCast(r) }, .block = .{ .x = 256 } }, s, &a);

        var b: launch.Args = .{};
        b.add(part_val);
        b.add(part_idx);
        b.add(part_sum);
        b.add(out_ids);
        b.add(out_probs);
        b.add(@as(i32, @intCast(r)));
        try launch.launch(k.fn_argmax_merge_f32, .{ .grid = .{ .x = @intCast(r) }, .block = .{ .x = 32 } }, s, &b);
    }

    // ---- GDP ----

    pub fn gdpFrontLanes(k: *const Kernels, s: Stream, proj: u64, conv_w: u64, a_log: u64, dt_bias: u64, qn: u64, kn: u64, vn: u64, ab: u64, n_heads: usize, h_hh: usize, pw: usize, max_rows: usize, gl: GdpLanes) !void {
        var a: launch.Args = .{};
        a.add(proj);
        a.add(conv_w);
        a.add(a_log);
        a.add(dt_bias);
        a.add(qn);
        a.add(kn);
        a.add(vn);
        a.add(ab);
        a.add(@as(i32, @intCast(n_heads)));
        a.add(@as(i32, @intCast(h_hh)));
        a.add(@as(i32, @intCast(pw)));
        a.add(gl);
        try launch.launch(k.fn_gdp_front_lanes, .{ .grid = .{ .x = @intCast(n_heads), .y = @intCast(max_rows), .z = @intCast(gl.n) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn gdpShiftConvLanes(k: *const Kernels, s: Stream, proj: u64, conv_dim: usize, pw: usize, snap_stride: usize, gl: GdpLanes) !void {
        var a: launch.Args = .{};
        a.add(proj);
        a.add(@as(i32, @intCast(conv_dim)));
        a.add(@as(i32, @intCast(pw)));
        a.add(@as(i64, @intCast(snap_stride)));
        a.add(gl);
        try launch.launch(k.fn_gdp_shift_conv_lanes, .{ .grid = .{ .x = cdiv(conv_dim, 256), .y = @intCast(gl.n) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn gdpRecurrenceLanes(k: *const Kernels, s: Stream, qn: u64, kn: u64, vn: u64, ab: u64, out: u64, n_heads: usize, h_hh: usize, snap_stride: usize, gl: GdpLanes) !void {
        var a: launch.Args = .{};
        a.add(qn);
        a.add(kn);
        a.add(vn);
        a.add(ab);
        a.add(out);
        a.add(@as(i32, @intCast(n_heads)));
        a.add(@as(i32, @intCast(h_hh)));
        a.add(@as(i64, @intCast(snap_stride)));
        a.add(gl);
        try launch.launch(k.fn_gdp_recurrence_lanes, .{ .grid = .{ .x = @intCast(n_heads), .y = 4, .z = @intCast(gl.n) }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn gdpOnormGate(k: *const Kernels, s: Stream, x: u64, proj: u64, w: u64, out: u64, r: usize, n_heads: usize, gate_off: usize, pw: usize, eps: f32) !void {
        var a: launch.Args = .{};
        a.add(x);
        a.add(proj);
        a.add(w);
        a.add(out);
        a.add(@as(i32, @intCast(r)));
        a.add(@as(i32, @intCast(n_heads)));
        a.add(@as(i32, @intCast(gate_off)));
        a.add(@as(i32, @intCast(pw)));
        a.add(eps);
        try launch.launch(k.fn_gdp_onorm_gate, .{ .grid = .{ .x = @intCast(n_heads), .y = @intCast(r) }, .block = .{ .x = 64 } }, s, &a);
    }

    // ---- DSA ----

    pub fn layerNorm(k: *const Kernels, s: Stream, x: u64, w: u64, b: u64, out: u64, r: usize, d: usize, x_stride: usize, eps: f32) !void {
        var a: launch.Args = .{};
        a.add(x);
        a.add(w);
        a.add(b);
        a.add(out);
        a.add(@as(i32, @intCast(r)));
        a.add(@as(i32, @intCast(d)));
        a.add(@as(i32, @intCast(x_stride)));
        a.add(eps);
        try launch.launch(k.fn_layernorm, .{ .grid = .{ .x = @intCast(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn kvIdxWriteLanes(k: *const Kernels, s: Stream, qkv: u64, idx_k: u64, q_dim: usize, qkv_stride: usize, d_kv: usize, d_idx: usize, max_rows: usize, dl: DsaLanes, kv8: bool) !void {
        var a: launch.Args = .{};
        a.add(qkv);
        a.add(idx_k);
        a.add(@as(i32, @intCast(q_dim)));
        a.add(@as(i32, @intCast(qkv_stride)));
        a.add(@as(i32, @intCast(d_kv)));
        a.add(@as(i32, @intCast(d_idx)));
        a.add(dl);
        const f = if (kv8) k.fn_kv_idx_write_lanes_fp8 else k.fn_kv_idx_write_lanes;
        try launch.launch(f, .{ .grid = .{ .x = cdiv(@max(d_kv, d_idx), 256), .y = @intCast(max_rows), .z = @intCast(dl.n) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn dsaIndexerTc(k: *const Kernels, s: Stream, q_idx: u64, w_buf: u64, w_off: usize, w_stride: usize, idx_c: u64, scores: u64, r: usize, pos0: usize, h_idx: usize, max_len: usize) !void {
        var a: launch.Args = .{};
        a.add(q_idx);
        a.add(w_buf);
        a.add(@as(i32, @intCast(w_off)));
        a.add(@as(i32, @intCast(w_stride)));
        a.add(idx_c);
        a.add(scores);
        a.add(@as(i32, @intCast(r)));
        a.add(@as(i32, @intCast(pos0)));
        a.add(@as(i32, @intCast(h_idx)));
        a.add(@as(i32, @intCast(max_len)));
        try launch.launch(k.fn_dsa_indexer_tc, .{ .grid = .{ .x = cdiv(max_len, 64), .y = cdiv(r, 16) }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn dsaIndexerLanes(k: *const Kernels, s: Stream, q_idx: u64, w_buf: u64, w_off: usize, w_stride: usize, scores: u64, h_idx: usize, max_len: usize, max_rows: usize, dl: DsaLanes) !void {
        _ = max_rows;
        var a: launch.Args = .{};
        a.add(q_idx);
        a.add(w_buf);
        a.add(@as(i32, @intCast(w_off)));
        a.add(@as(i32, @intCast(w_stride)));
        a.add(scores);
        a.add(@as(i32, @intCast(h_idx)));
        a.add(@as(i32, @intCast(max_len)));
        a.add(dl);
        try launch.launch(k.fn_dsa_indexer_lanes, .{ .grid = .{ .x = cdiv(max_len, 4), .y = @intCast(dl.n), .z = 1 }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn dsaTopkLanes(k: *const Kernels, s: Stream, scores: u64, topk_idx: u64, topk: usize, max_len: usize, max_rows: usize, dl: DsaLanes) !void {
        var a: launch.Args = .{};
        a.add(scores);
        a.add(topk_idx);
        a.add(@as(i32, @intCast(topk)));
        a.add(@as(i32, @intCast(max_len)));
        a.add(dl);
        try launch.launch(k.fn_dsa_topk_lanes, .{ .grid = .{ .x = @intCast(max_rows), .y = @intCast(dl.n) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn dsaMqaTcLanes(k: *const Kernels, s: Stream, q_buf: u64, q_stride: usize, topk_idx: u64, part_o: u64, part_ml: u64, out_bf16: u64, total_rows: usize, max_rows: usize, n_heads: usize, topk: usize, n_splits: usize, dl: DsaLanes, kv8: bool) !void {
        var a: launch.Args = .{};
        a.add(q_buf);
        a.add(@as(i32, @intCast(q_stride)));
        a.add(topk_idx);
        a.add(part_o);
        a.add(part_ml);
        a.add(out_bf16);
        a.add(@as(i32, @intCast(n_heads)));
        a.add(@as(i32, @intCast(topk)));
        a.add(@as(i32, @intCast(n_splits)));
        a.add(dl);
        const f = if (kv8) k.fn_dsa_mqa_tc_lanes_fp8 else k.fn_dsa_mqa_tc_lanes;
        try launch.launch(f, .{ .grid = .{ .x = @intCast(max_rows), .y = @intCast(n_splits), .z = @intCast(dl.n) }, .block = .{ .x = 128 } }, s, &a);
        if (n_splits > 1) {
            var b: launch.Args = .{};
            b.add(part_o);
            b.add(part_ml);
            b.add(out_bf16);
            b.add(@as(i32, @intCast(total_rows)));
            b.add(@as(i32, @intCast(n_heads)));
            b.add(@as(i32, @intCast(n_splits)));
            try launch.launch(k.fn_sparse_mqa_merge, .{ .grid = .{ .x = @intCast(n_heads), .y = @intCast(total_rows) }, .block = .{ .x = 256 } }, s, &b);
        }
    }

    // ---- Grouped TC MXFP4 MoE ----

    pub fn routeTopk(
        k: *const Kernels,
        s: Stream,
        logits: u64,
        bias: u64,
        idx: u64,
        wt: u64,
        r: usize,
        e: usize,
        topk: usize,
        scale: f32,
        auto_k_min: i32,
        auto_mass_thresh: f32,
        layer_idx: usize,
        k_hist: u64,
    ) !void {
        var a: launch.Args = .{};
        a.add(logits);
        a.add(bias);
        a.add(idx);
        a.add(wt);
        a.add(@as(i32, @intCast(r)));
        a.add(@as(i32, @intCast(e)));
        a.add(@as(i32, @intCast(topk)));
        a.add(scale);
        a.add(auto_k_min);
        a.add(auto_mass_thresh);
        a.add(@as(i32, @intCast(layer_idx)));
        a.add(k_hist);
        try launch.launch(k.fn_route_topk, .{ .grid = .{ .x = @intCast(r) }, .block = .{ .x = 32 } }, s, &a);
    }

    pub fn moePlan(k: *const Kernels, s: Stream, picks: u64, pairs: usize, e_cnt: usize, tile: usize, members: u64, items: u64, counts: u64) !void {
        var a: launch.Args = .{};
        a.add(picks);
        a.add(@as(i32, @intCast(pairs)));
        a.add(@as(i32, @intCast(e_cnt)));
        a.add(@as(i32, @intCast(tile)));
        a.add(members);
        a.add(items);
        a.add(counts);
        try launch.launch(k.fn_moe_plan, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, s, &a);
    }

    pub fn mxfp4W1(k: *const Kernels, s: Stream, x: u64, w_packed: u64, items: u64, counts: u64, members: u64, out: u64, r: usize, topk: usize, n: usize, cols: usize, clamp: f32) !void {
        const use_pre = r > 512;
        var a: launch.Args = .{};
        a.add(x);
        a.add(@as(i32, @intCast(cols)));
        a.add(@as(i32, @intCast(topk)));
        a.add(w_packed);
        a.add(@as(i32, @intCast(cols / 32)));
        a.add(@as(i32, @intCast(n / 32)));
        a.add(items);
        a.add(counts);
        a.add(members);
        a.add(out);
        a.add(@as(i32, @intCast(n)));
        a.add(clamp);
        a.add(@as(f32, 1.0 / clamp));
        if (use_pre) {
            try launch.launch(k.fn_mxfp4_w1_pre, .{ .grid = .{ .x = @intCast(k.sms * 2) }, .block = .{ .x = 128 }, .shared = moe_prefill_smem }, s, &a);
        } else {
            try launch.launch(k.fn_mxfp4_w1_dec, .{ .grid = .{ .x = @intCast(k.sms * 4) }, .block = .{ .x = 128 } }, s, &a);
        }
    }

    pub fn mxfp4W2(k: *const Kernels, s: Stream, inter: u64, w_packed: u64, items: u64, counts: u64, members: u64, out: u64, r: usize, n: usize, cols: usize) !void {
        const use_pre = r > 512;
        var a: launch.Args = .{};
        a.add(inter);
        a.add(@as(i32, @intCast(cols)));
        a.add(@as(i32, 0));
        a.add(w_packed);
        a.add(@as(i32, @intCast(cols / 32)));
        a.add(@as(i32, @intCast(n / 32)));
        a.add(items);
        a.add(counts);
        a.add(members);
        a.add(out);
        a.add(@as(i32, @intCast(n)));
        if (use_pre) {
            try launch.launch(k.fn_mxfp4_w2_pre, .{ .grid = .{ .x = @intCast(k.sms * 2) }, .block = .{ .x = 128 }, .shared = moe_prefill_smem }, s, &a);
        } else {
            try launch.launch(k.fn_mxfp4_w2_dec, .{ .grid = .{ .x = @intCast(k.sms * 4) }, .block = .{ .x = 128 } }, s, &a);
        }
    }

    pub fn moeCombineNorm(
        k: *const Kernels,
        s: Stream,
        pair_out: u64,
        wt: u64,
        nw: u64,
        out: u64,
        r: usize,
        topk: usize,
        d: usize,
        eps: f32,
        top_idx: u64,
        e: usize,
        layer_idx: usize,
        hit_cnt: u64,
        wt_sum: u64,
        reap_sum: u64,
    ) !void {
        var a: launch.Args = .{};
        a.add(pair_out);
        a.add(wt);
        a.add(nw);
        a.add(out);
        a.add(@as(i32, @intCast(r)));
        a.add(@as(i32, @intCast(topk)));
        a.add(@as(i32, @intCast(d)));
        a.add(eps);
        a.add(top_idx);
        a.add(@as(i32, @intCast(e)));
        a.add(@as(i32, @intCast(layer_idx)));
        a.add(hit_cnt);
        a.add(wt_sum);
        a.add(reap_sum);
        try launch.launch(k.fn_moe_combine_norm, .{ .grid = .{ .x = @intCast(r) }, .block = .{ .x = 256 } }, s, &a);
    }

    // ---- Two-tier lm_head exact BF16 rescore ----

    pub fn headRescore(k: *const Kernels, s: Stream, tiled_bf16: u64, x_bf16: u64, logits_f32: u64, part: u64, ids: u64, gath: u64, resc: u64, rows: usize, vocab: usize, dim: usize) !void {
        const tiles = (vocab + head_tile - 1) / head_tile;
        var slots: usize = 1;
        while (slots < tiles * head_kcov) slots <<= 1;

        var a1: launch.Args = .{};
        a1.add(logits_f32);
        a1.add(part);
        a1.add(@as(i32, @intCast(vocab)));
        a1.add(@as(i32, @intCast(head_kcov)));
        a1.add(@as(i32, @intCast(rows)));
        a1.add(@as(i32, @intCast(head_tile)));
        try launch.launch(k.fn_head_rank_tile, .{ .grid = .{ .x = @intCast(tiles), .y = @intCast(rows) }, .block = .{ .x = 256 }, .shared = @intCast(head_tile * 8) }, s, &a1);

        var a2: launch.Args = .{};
        a2.add(part);
        a2.add(ids);
        a2.add(@as(i32, @intCast(tiles)));
        a2.add(@as(i32, @intCast(rows)));
        a2.add(@as(i32, @intCast(head_kcov)));
        a2.add(@as(i32, @intCast(slots)));
        try launch.launch(k.fn_head_rank_merge, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 }, .shared = @intCast(slots * 8) }, s, &a2);

        const n_cand = rows * head_kcov;
        var a3: launch.Args = .{};
        a3.add(tiled_bf16);
        a3.add(ids);
        a3.add(gath);
        a3.add(@as(i32, @intCast(rows)));
        a3.add(@as(i32, @intCast(head_kcov)));
        a3.add(@as(i32, @intCast(dim)));
        try launch.launch(k.fn_head_gather, .{ .grid = .{ .x = @intCast(n_cand) }, .block = .{ .x = 128 } }, s, &a3);

        var a4: launch.Args = .{};
        a4.add(gath);
        a4.add(x_bf16);
        a4.add(resc);
        a4.add(@as(i32, @intCast(n_cand)));
        a4.add(@as(i32, @intCast(head_kcov)));
        a4.add(@as(i32, @intCast(dim)));
        try launch.launch(k.fn_head_rescore, .{ .grid = .{ .x = cdiv(n_cand, 128) }, .block = .{ .x = 128 } }, s, &a4);

        var a5: launch.Args = .{};
        a5.add(logits_f32);
        a5.add(ids);
        a5.add(resc);
        a5.add(@as(i32, @intCast(vocab)));
        a5.add(@as(i32, @intCast(head_kcov)));
        a5.add(@as(i32, @intCast(rows)));
        try launch.launch(k.fn_head_patch, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 128 } }, s, &a5);
    }
};
