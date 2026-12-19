//! NemoChonk per-stream KV/indexer/GDP state slots, speculative rollback backups, and shared forward scratch.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const kern = @import("kernels.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const Stream = cuda.Stream;

pub const prompt_rows: usize = 2048;
pub const dsa_sub_rows: usize = 128; // sub-chunk DSA indexer/MQA so score buffer stays small at 512k
pub const decode_rows: usize = 16; // max rows per single stream window
pub const decode_batch_rows: usize = 64; // max combined rows across all active parallel lanes in verify()
pub const mqa_splits: usize = 8;
pub const max_snap: usize = 5; // per-step GDP snapshots for zero-replay rollback up to 6-token verify windows

pub const StageId = enum(u8) {
    embed_res,
    gdp_proj,
    gdp_kern,
    dsa_proj,
    dsa_attn,
    dense_ffn,
    moe_route,
    moe_latent_proj,
    moe_routed_mxfp4,
    moe_combine,
    moe_shared,
    lm_head,
    mtp,
};

pub const n_stages = 13;
pub const n_buckets = 3; // 0: decode (<=16 rows), 1: batch (17..64 rows), 2: prefill (>64 rows)
pub const max_stage_events = 512;

/// Optional CUDA-event per-stage profiler (enabled only when TF_NEMOCHONK_STAGE_TIMING=1).
/// Records consecutive GPU events asynchronously and syncs once at pass end.
pub const StageTimer = struct {
    events: [max_stage_events + 1]cuda.Event,
    tags: [max_stage_events]u8 = @splat(0),
    count: usize = 0,
    active: bool = false,
    ms: [n_buckets][n_stages]f64 = @splat(@splat(0.0)),
    passes: [n_buckets]u64 = @splat(0),
    rows_sum: [n_buckets]u64 = @splat(0),
    mtp_ms: [n_buckets]f64 = @splat(0.0),
    mtp_calls: [n_buckets]u64 = @splat(0),

    pub fn init(d: *const cuda.Driver) !StageTimer {
        var st_t: StageTimer = undefined;
        st_t.count = 0;
        st_t.active = false;
        st_t.ms = @splat(@splat(0.0));
        st_t.passes = @splat(0);
        st_t.rows_sum = @splat(0);
        st_t.mtp_ms = @splat(0.0);
        st_t.mtp_calls = @splat(0);
        var built: usize = 0;
        errdefer for (st_t.events[0..built]) |*ev| ev.deinit();
        for (&st_t.events) |*ev| {
            ev.* = try cuda.Event.init(d, true);
            built += 1;
        }
        return st_t;
    }

    pub fn deinit(t: *StageTimer) void {
        for (&t.events) |*ev| ev.deinit();
    }

    pub fn bucket(rows: usize) usize {
        if (rows <= 16) return 0;
        if (rows <= 64) return 1;
        return 2;
    }

    pub fn begin(t: *StageTimer, s: Stream) void {
        t.count = 0;
        t.active = true;
        t.events[0].record(s) catch {
            t.active = false;
        };
    }

    pub fn mark(t: *StageTimer, s: Stream, id: StageId) void {
        if (!t.active or t.count >= max_stage_events) return;
        t.tags[t.count] = @intFromEnum(id);
        t.events[t.count + 1].record(s) catch {
            t.active = false;
            return;
        };
        t.count += 1;
    }

    pub fn finish(t: *StageTimer, rows: usize, is_mtp: bool) void {
        if (!t.active or t.count == 0) {
            t.active = false;
            return;
        }
        t.active = false;
        t.events[t.count].synchronize() catch return;
        const b = bucket(rows);
        if (is_mtp) {
            const dt = cuda.Event.elapsedMs(t.events[0], t.events[t.count]) catch return;
            t.mtp_ms[b] += @floatCast(dt);
            t.mtp_calls[b] += 1;
            return;
        }
        t.passes[b] += 1;
        t.rows_sum[b] += rows;
        for (0..t.count) |i| {
            const dt = cuda.Event.elapsedMs(t.events[i], t.events[i + 1]) catch continue;
            t.ms[b][t.tags[i]] += @floatCast(dt);
        }
    }

    pub fn log(t: *const StageTimer, gpa: std.mem.Allocator, tag: []const u8) void {
        const bnames = [_][]const u8{ "decode(<=16)", "batch(17..64)", "prefill(>64)" };
        const snames = [_][]const u8{
            "embed_res", "gdp_proj", "gdp_kern", "dsa_proj", "dsa_attn",
            "dense_ffn", "moe_route", "moe_latent", "moe_mxfp4", "moe_combine",
            "moe_shared", "lm_head", "mtp",
        };
        for (0..n_buckets) |b| {
            if (t.passes[b] == 0 and t.mtp_calls[b] == 0) continue;
            var aw: std.Io.Writer.Allocating = .init(gpa);
            defer aw.deinit();
            const w = &aw.writer;
            const p = @as(f64, @floatFromInt(@max(t.passes[b], 1)));
            var tot: f64 = 0.0;
            for (0..n_stages) |si| tot += t.ms[b][si];
            const tot_p = tot / p;
            const avg_r = @as(f64, @floatFromInt(t.rows_sum[b])) / p;
            w.print("nemochonk stage-timing ({s}) {s}: passes={d} avg_rows={d:.1} trunk={d:.2}ms", .{ tag, bnames[b], t.passes[b], avg_r, tot_p }) catch continue;
            if (tot > 0.0) {
                for (0..n_stages) |si| {
                    if (t.ms[b][si] <= 0.0) continue;
                    const ms_p = t.ms[b][si] / p;
                    const pct = 100.0 * t.ms[b][si] / tot;
                    w.print(" | {s}={d:.2}ms({d:.1}%)", .{ snames[si], ms_p, pct }) catch continue;
                }
            }
            if (t.mtp_calls[b] > 0) {
                w.print(" | mtp_call={d:.2}ms(n={d})", .{ t.mtp_ms[b] / @as(f64, @floatFromInt(t.mtp_calls[b])), t.mtp_calls[b] }) catch continue;
            }
            std.log.info("{s}", .{aw.written()});
        }
    }
};

/// One active sequence's caches: 8 DSA + 1 optional MTP KV/indexer caches, 32 GDP recurrent & conv states.
pub const Slot = struct {
    k_cache: DeviceBuffer, // [n_kv_layers, context, 256] BF16
    v_cache: DeviceBuffer, // [n_kv_layers, context, 256] BF16
    idx_cache: DeviceBuffer, // [n_kv_layers, context, 128] BF16
    gdp_ssm: DeviceBuffer, // [n_gdp, 24, 64, 128] FP32
    gdp_conv: DeviceBuffer, // [n_gdp, 3, 16896] BF16
    gdp_ssm_snap: DeviceBuffer, // [max_snap, n_gdp, 24, 64, 128] FP32 per-step snapshots
    gdp_conv_snap: DeviceBuffer, // [max_snap, n_gdp, 3, 16896] BF16 per-step snapshots
    gdp_ssm_bak: DeviceBuffer,
    gdp_conv_bak: DeviceBuffer,
    last_hidden: DeviceBuffer, // [1, dim] BF16
    last_logits: DeviceBuffer, // [1, vocab] FP32
    rule: DeviceBuffer, // cuda.sample.Rule
    n_kv_layers: usize,
    context: usize,
    kv8: bool = false,
    n_gdp: usize,
    gdp_ssm_layer_bytes: usize,
    gdp_conv_layer_bytes: usize,

    pub fn bytesPerSlot(c: *const cfg.Config, context: usize, has_mtp: bool, kv8: bool) u64 {
        const n_kv = c.n_dsa + @as(usize, if (has_mtp) 1 else 0);
        const kv_elem: u64 = if (kv8) 1 else 2;
        const kv_b = @as(u64, n_kv) * context * (2 * c.head_dim * kv_elem + c.dsa_idx_dim * 2);
        const ssm_b = @as(u64, c.n_gdp) * c.gdp_v_heads * c.gdp_v_dim * c.gdp_qk_dim * 4;
        const conv_b = @as(u64, c.n_gdp) * (c.gdp_conv_kernel - 1) * c.gdpConvDim() * 2;
        return kv_b + (2 + max_snap) * (ssm_b + conv_b) + c.dim * 2 + c.vocab_size * 4 + @sizeOf(cuda.sample.Rule);
    }

    pub fn init(d: *const cuda.Driver, c: *const cfg.Config, context: usize, has_mtp: bool, kv8: bool) !Slot {
        const n_kv = c.n_dsa + @as(usize, if (has_mtp) 1 else 0);
        const kv_elem: usize = if (kv8) 1 else 2;
        const kv_layer_b = context * c.head_dim * kv_elem;
        const idx_layer_b = context * c.dsa_idx_dim * 2;
        const ssm_layer_b = c.gdp_v_heads * c.gdp_v_dim * c.gdp_qk_dim * 4;
        const conv_layer_b = (c.gdp_conv_kernel - 1) * c.gdpConvDim() * 2;

        var k_c = try DeviceBuffer.alloc(d, n_kv * kv_layer_b);
        errdefer k_c.free();
        var v_c = try DeviceBuffer.alloc(d, n_kv * kv_layer_b);
        errdefer v_c.free();
        var i_c = try DeviceBuffer.alloc(d, n_kv * idx_layer_b);
        errdefer i_c.free();
        var ssm = try DeviceBuffer.alloc(d, c.n_gdp * ssm_layer_b);
        errdefer ssm.free();
        var conv = try DeviceBuffer.alloc(d, c.n_gdp * conv_layer_b);
        errdefer conv.free();
        var ssm_snap = try DeviceBuffer.alloc(d, max_snap * c.n_gdp * ssm_layer_b);
        errdefer ssm_snap.free();
        var conv_snap = try DeviceBuffer.alloc(d, max_snap * c.n_gdp * conv_layer_b);
        errdefer conv_snap.free();
        var ssm_bak = try DeviceBuffer.alloc(d, c.n_gdp * ssm_layer_b);
        errdefer ssm_bak.free();
        var conv_bak = try DeviceBuffer.alloc(d, c.n_gdp * conv_layer_b);
        errdefer conv_bak.free();
        var last_h = try DeviceBuffer.alloc(d, c.dim * 2);
        errdefer last_h.free();
        var last_l = try DeviceBuffer.alloc(d, c.vocab_size * 4);
        errdefer last_l.free();
        var rule = try DeviceBuffer.alloc(d, @sizeOf(cuda.sample.Rule));
        errdefer rule.free();

        return .{
            .k_cache = k_c,
            .v_cache = v_c,
            .idx_cache = i_c,
            .gdp_ssm = ssm,
            .gdp_conv = conv,
            .gdp_ssm_snap = ssm_snap,
            .gdp_conv_snap = conv_snap,
            .gdp_ssm_bak = ssm_bak,
            .gdp_conv_bak = conv_bak,
            .last_hidden = last_h,
            .last_logits = last_l,
            .rule = rule,
            .n_kv_layers = n_kv,
            .context = context,
            .kv8 = kv8,
            .n_gdp = c.n_gdp,
            .gdp_ssm_layer_bytes = ssm_layer_b,
            .gdp_conv_layer_bytes = conv_layer_b,
        };
    }

    pub fn deinit(sl: *Slot) void {
        sl.rule.free();
        sl.last_logits.free();
        sl.last_hidden.free();
        sl.gdp_conv_bak.free();
        sl.gdp_ssm_bak.free();
        sl.gdp_conv_snap.free();
        sl.gdp_ssm_snap.free();
        sl.gdp_conv.free();
        sl.gdp_ssm.free();
        sl.idx_cache.free();
        sl.v_cache.free();
        sl.k_cache.free();
    }

    pub fn reset(sl: *const Slot, d: *const cuda.Driver, s: Stream) !void {
        try d.check(d.api.cuMemsetD8Async(sl.gdp_ssm.ptr, 0, sl.gdp_ssm.len, s.handle), "zero gdp_ssm");
        try d.check(d.api.cuMemsetD8Async(sl.gdp_conv.ptr, 0, sl.gdp_conv.len, s.handle), "zero gdp_conv");
    }

    pub fn backupGdp(sl: *const Slot, d: *const cuda.Driver, s: Stream) !void {
        try d.check(d.api.cuMemcpyDtoDAsync_v2(sl.gdp_ssm_bak.ptr, sl.gdp_ssm.ptr, sl.gdp_ssm.len, s.handle), "backup gdp_ssm");
        try d.check(d.api.cuMemcpyDtoDAsync_v2(sl.gdp_conv_bak.ptr, sl.gdp_conv.ptr, sl.gdp_conv.len, s.handle), "backup gdp_conv");
    }

    pub fn restoreGdp(sl: *const Slot, d: *const cuda.Driver, s: Stream) !void {
        try d.check(d.api.cuMemcpyDtoDAsync_v2(sl.gdp_ssm.ptr, sl.gdp_ssm_bak.ptr, sl.gdp_ssm.len, s.handle), "restore gdp_ssm");
        try d.check(d.api.cuMemcpyDtoDAsync_v2(sl.gdp_conv.ptr, sl.gdp_conv_bak.ptr, sl.gdp_conv.len, s.handle), "restore gdp_conv");
    }

    pub fn restoreGdpSnap(sl: *const Slot, d: *const cuda.Driver, s: Stream, step: usize) !void {
        const ssm_src = sl.gdp_ssm_snap.ptr + step * sl.gdp_ssm.len;
        const conv_src = sl.gdp_conv_snap.ptr + step * sl.gdp_conv.len;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(sl.gdp_ssm.ptr, ssm_src, sl.gdp_ssm.len, s.handle), "restore gdp_ssm snap");
        try d.check(d.api.cuMemcpyDtoDAsync_v2(sl.gdp_conv.ptr, conv_src, sl.gdp_conv.len, s.handle), "restore gdp_conv snap");
    }

    pub fn kCacheLayer(sl: *const Slot, layer: usize, head_dim: usize) u64 {
        const elem: usize = if (sl.kv8) 1 else 2;
        return sl.k_cache.ptr + layer * sl.context * head_dim * elem;
    }
    pub fn vCacheLayer(sl: *const Slot, layer: usize, head_dim: usize) u64 {
        const elem: usize = if (sl.kv8) 1 else 2;
        return sl.v_cache.ptr + layer * sl.context * head_dim * elem;
    }
    pub fn idxCacheLayer(sl: *const Slot, layer: usize, idx_dim: usize) u64 {
        return sl.idx_cache.ptr + layer * sl.context * idx_dim * 2;
    }
    pub fn gdpSsmLayer(sl: *const Slot, layer: usize) u64 {
        return sl.gdp_ssm.ptr + layer * sl.gdp_ssm_layer_bytes;
    }
    pub fn gdpSsmSnapLayer(sl: *const Slot, layer: usize) u64 {
        return sl.gdp_ssm_snap.ptr + layer * sl.gdp_ssm_layer_bytes;
    }
    pub fn gdpConvLayer(sl: *const Slot, layer: usize) u64 {
        return sl.gdp_conv.ptr + layer * sl.gdp_conv_layer_bytes;
    }
    pub fn gdpConvSnapLayer(sl: *const Slot, layer: usize) u64 {
        return sl.gdp_conv_snap.ptr + layer * sl.gdp_conv_layer_bytes;
    }
    pub fn gdpSsmSnapStrideElems(sl: *const Slot) usize {
        return sl.gdp_ssm.len / 4;
    }
    pub fn gdpConvSnapStrideElems(sl: *const Slot) usize {
        return sl.gdp_conv.len / 2;
    }
};

/// Shared forward scratch allocated once per Backend.
pub const Scratch = struct {
    max_rows: usize,
    score_len: usize,
    ids: DeviceBuffer,
    streams: DeviceBuffer, // [R, S, dim] BF16
    normed: DeviceBuffer, // [R, dim] BF16
    shortcut_normed: DeviceBuffer, // [R, dim] BF16
    mixer_out: DeviceBuffer, // [R, dim] BF16
    ffn_inter: DeviceBuffer, // [R, hidden_dim] BF16
    ffn_out: DeviceBuffer, // [R, dim] BF16
    routed_out: DeviceBuffer, // [R, dim] BF16

    // Fused GDP buffers
    gdp_proj: DeviceBuffer, // [R, gdp_pw] BF16
    gdp_qn: DeviceBuffer, // [R, n_heads, 128] FP32
    gdp_kn: DeviceBuffer, // [R, n_heads, H_hh, 128] FP32
    gdp_vn: DeviceBuffer, // [R, n_heads, H_hh, 64] FP32
    gdp_ab: DeviceBuffer, // [R, n_heads, 4] FP32
    gdp_o: DeviceBuffer, // [R, gate_dim] BF16
    gdp_onorm: DeviceBuffer, // [R, gate_dim] BF16

    // Fused DSA buffers
    dsa_qkv: DeviceBuffer, // [R, q_dim + 2*head_dim] BF16
    dsa_idx_kw: DeviceBuffer, // [R, idx_dim + idx_heads] BF16
    dsa_idx_k: DeviceBuffer, // [R, idx_dim] BF16
    dsa_idx_q_in: DeviceBuffer, // [R, dim] BF16
    dsa_idx_q: DeviceBuffer, // [R, idx_heads * idx_dim] BF16
    dsa_scores: DeviceBuffer, // [dsa_sub_rows, score_len] FP32 (grows lazily)
    dsa_topk: DeviceBuffer, // [dsa_sub_rows, dsa_topk] i32
    mqa_part_out: DeviceBuffer, // [decode_batch_rows, n_heads, mqa_splits, head_dim] FP32
    mqa_part_ml: DeviceBuffer, // [decode_batch_rows, n_heads, mqa_splits, 2] FP32
    dsa_attn_out: DeviceBuffer, // [R, q_dim] BF16

    // Grouped TC MoE buffers
    router_logits: DeviceBuffer, // [R, E] FP32
    top_idx: DeviceBuffer, // [R, top_k] i32
    top_wt: DeviceBuffer, // [R, top_k] FP32
    moe_members: DeviceBuffer, // [R * top_k] i32
    moe_items: DeviceBuffer, // [(R * top_k + E) * 3] i32
    moe_counts: DeviceBuffer, // [2] i32
    latent_in: DeviceBuffer, // [R, latent] BF16
    moe_inter: DeviceBuffer, // [R * top_k, expert_hidden] BF16
    moe_pair_out: DeviceBuffer, // [R * top_k, latent] FP32
    latent_out: DeviceBuffer, // [R, latent] BF16

    // MTP + output + two-tier head rescore + qmmf split-K + sampling
    mtp_e: DeviceBuffer,
    mtp_h: DeviceBuffer,
    mtp_cat: DeviceBuffer,
    mtp_res: DeviceBuffer,
    logits_f32: DeviceBuffer, // [decode_batch_rows, vocab] FP32
    logits_bf16: DeviceBuffer, // [decode_batch_rows, vocab] BF16
    head_part: DeviceBuffer, // [tiles, decode_batch_rows, kcov] u64
    head_ids: DeviceBuffer, // [decode_batch_rows, kcov] u32
    head_resc: DeviceBuffer, // [decode_batch_rows, kcov] f32
    head_gath: DeviceBuffer, // [decode_batch_rows * kcov, dim] BF16
    qmmf_part: DeviceBuffer, // split-K scratch for qmmf.Lane
    draw_scratch: DeviceBuffer, // sliced sample.Draws scratch
    argmax_part: DeviceBuffer, // [decode_batch_rows * 32 * 12] B for 32-CTA parallel argmax+prob
    dsa_pos_dev: DeviceBuffer, // [3 * max_lanes] i32 device pos0 tables for CUDA graphs

    // Runtime MoE overrides (zero = disabled / use checkpoint default)
    active_top_k: usize = 0,
    moe_auto_k_min: i32 = 0,
    moe_auto_mass: f32 = 0.0,
    moe_prof_k_hist: u64 = 0,
    moe_prof_hits: u64 = 0,
    moe_prof_wt: u64 = 0,
    moe_prof_reap: u64 = 0,
    stage_timer: ?*StageTimer = null,

    pub fn gdpProjWidth(c: *const cfg.Config) usize {
        return c.gdpConvDim() + c.gdpGateDim() + c.gdp_v_heads + c.gdp_v_heads * c.gdp_householder;
    }

    pub fn init(d: *const cuda.Driver, c: *const cfg.Config, context: usize) !Scratch {
        const r = prompt_rows;
        const dr = decode_batch_rows;
        const init_sc = @min(context, @max(c.dsa_topk * 2, 4096));
        const q_dim = c.n_heads * c.head_dim;
        const kv_dim = c.n_kv_heads * c.head_dim;
        const idx_q_dim = c.dsa_idx_heads * c.dsa_idx_dim;
        const gdp_pw = gdpProjWidth(c);
        const tiles = (c.vocab_size + kern.head_tile - 1) / kern.head_tile;

        // Split-K only fires for m < 256 (m >= 256 uses fused in-block reduction).
        const max_sk_n = @max(c.hidden_dim, @max(c.dim, @max(q_dim + 2 * kv_dim, c.expert_hidden_dim * c.num_shared_experts)));
        const qmmf_part_b: usize = @as(usize, 8) * @as(usize, @min(r, 256)) * max_sk_n * 4;

        var sc: Scratch = undefined;
        sc.max_rows = r;
        sc.score_len = init_sc;
        sc.active_top_k = c.top_k;
        sc.moe_auto_k_min = 0;
        sc.moe_auto_mass = 0.0;
        sc.moe_prof_k_hist = 0;
        sc.moe_prof_hits = 0;
        sc.moe_prof_wt = 0;
        sc.moe_prof_reap = 0;
        sc.stage_timer = null;
        sc.ids = try DeviceBuffer.alloc(d, r * 4);
        errdefer sc.ids.free();
        sc.streams = try DeviceBuffer.alloc(d, r * c.num_residuals * c.dim * 2);
        errdefer sc.streams.free();
        sc.normed = try DeviceBuffer.alloc(d, r * c.dim * 2);
        errdefer sc.normed.free();
        sc.shortcut_normed = try DeviceBuffer.alloc(d, r * c.dim * 2);
        errdefer sc.shortcut_normed.free();
        sc.mixer_out = try DeviceBuffer.alloc(d, r * c.dim * 2);
        errdefer sc.mixer_out.free();
        sc.ffn_inter = try DeviceBuffer.alloc(d, r * @max(c.hidden_dim, c.expert_hidden_dim * c.num_shared_experts) * 2);
        errdefer sc.ffn_inter.free();
        sc.ffn_out = try DeviceBuffer.alloc(d, r * c.dim * 2);
        errdefer sc.ffn_out.free();
        sc.routed_out = try DeviceBuffer.alloc(d, r * c.dim * 2);
        errdefer sc.routed_out.free();

        sc.gdp_proj = try DeviceBuffer.alloc(d, r * gdp_pw * 2);
        errdefer sc.gdp_proj.free();
        sc.gdp_qn = try DeviceBuffer.alloc(d, r * c.gdpQDim() * 4);
        errdefer sc.gdp_qn.free();
        sc.gdp_kn = try DeviceBuffer.alloc(d, r * c.gdpKDim() * 4);
        errdefer sc.gdp_kn.free();
        sc.gdp_vn = try DeviceBuffer.alloc(d, r * c.gdpVDim() * 4);
        errdefer sc.gdp_vn.free();
        sc.gdp_ab = try DeviceBuffer.alloc(d, r * c.gdp_v_heads * 4 * 4);
        errdefer sc.gdp_ab.free();
        sc.gdp_o = try DeviceBuffer.alloc(d, r * c.gdpGateDim() * 2);
        errdefer sc.gdp_o.free();
        sc.gdp_onorm = try DeviceBuffer.alloc(d, r * c.gdpGateDim() * 2);
        errdefer sc.gdp_onorm.free();

        sc.dsa_qkv = try DeviceBuffer.alloc(d, r * (q_dim + 2 * kv_dim) * 2);
        errdefer sc.dsa_qkv.free();
        sc.dsa_idx_kw = try DeviceBuffer.alloc(d, r * (c.dsa_idx_dim + c.dsa_idx_heads) * 2);
        errdefer sc.dsa_idx_kw.free();
        sc.dsa_idx_k = try DeviceBuffer.alloc(d, r * c.dsa_idx_dim * 2);
        errdefer sc.dsa_idx_k.free();
        sc.dsa_idx_q_in = try DeviceBuffer.alloc(d, r * c.dim * 2);
        errdefer sc.dsa_idx_q_in.free();
        sc.dsa_idx_q = try DeviceBuffer.alloc(d, r * idx_q_dim * 2);
        errdefer sc.dsa_idx_q.free();
        sc.dsa_scores = try DeviceBuffer.alloc(d, dsa_sub_rows * init_sc * 4);
        errdefer sc.dsa_scores.free();
        sc.dsa_topk = try DeviceBuffer.alloc(d, dsa_sub_rows * c.dsa_topk * 4);
        errdefer sc.dsa_topk.free();
        sc.mqa_part_out = try DeviceBuffer.alloc(d, dr * c.n_heads * mqa_splits * c.head_dim * 4);
        errdefer sc.mqa_part_out.free();
        sc.mqa_part_ml = try DeviceBuffer.alloc(d, dr * c.n_heads * mqa_splits * 2 * 4);
        errdefer sc.mqa_part_ml.free();
        sc.dsa_attn_out = try DeviceBuffer.alloc(d, r * q_dim * 2);
        errdefer sc.dsa_attn_out.free();

        sc.router_logits = try DeviceBuffer.alloc(d, r * c.num_experts * 4);
        errdefer sc.router_logits.free();
        sc.top_idx = try DeviceBuffer.alloc(d, r * c.top_k * 4);
        errdefer sc.top_idx.free();
        sc.top_wt = try DeviceBuffer.alloc(d, r * c.top_k * 4);
        errdefer sc.top_wt.free();
        sc.moe_members = try DeviceBuffer.alloc(d, r * c.top_k * 4);
        errdefer sc.moe_members.free();
        sc.moe_items = try DeviceBuffer.alloc(d, (r * c.top_k + c.num_experts) * 3 * 4);
        errdefer sc.moe_items.free();
        sc.moe_counts = try DeviceBuffer.alloc(d, 8);
        errdefer sc.moe_counts.free();
        sc.latent_in = try DeviceBuffer.alloc(d, r * c.expert_latent_dim * 2);
        errdefer sc.latent_in.free();
        sc.moe_inter = try DeviceBuffer.alloc(d, r * c.top_k * c.expert_hidden_dim * 2);
        errdefer sc.moe_inter.free();
        sc.moe_pair_out = try DeviceBuffer.alloc(d, r * c.top_k * c.expert_latent_dim * 4);
        errdefer sc.moe_pair_out.free();
        sc.latent_out = try DeviceBuffer.alloc(d, r * c.expert_latent_dim * 2);
        errdefer sc.latent_out.free();

        sc.mtp_e = try DeviceBuffer.alloc(d, r * c.dim * 2);
        errdefer sc.mtp_e.free();
        sc.mtp_h = try DeviceBuffer.alloc(d, r * c.dim * 2);
        errdefer sc.mtp_h.free();
        sc.mtp_cat = try DeviceBuffer.alloc(d, r * 2 * c.dim * 2);
        errdefer sc.mtp_cat.free();
        sc.mtp_res = try DeviceBuffer.alloc(d, r * c.dim * 2);
        errdefer sc.mtp_res.free();
        sc.logits_f32 = try DeviceBuffer.alloc(d, dr * c.vocab_size * 4);
        errdefer sc.logits_f32.free();
        sc.logits_bf16 = try DeviceBuffer.alloc(d, dr * c.vocab_size * 2);
        errdefer sc.logits_bf16.free();
        sc.head_part = try DeviceBuffer.alloc(d, tiles * dr * kern.head_kcov * 8);
        errdefer sc.head_part.free();
        sc.head_ids = try DeviceBuffer.alloc(d, dr * kern.head_kcov * 4);
        errdefer sc.head_ids.free();
        sc.head_resc = try DeviceBuffer.alloc(d, dr * kern.head_kcov * 4);
        errdefer sc.head_resc.free();
        sc.head_gath = try DeviceBuffer.alloc(d, dr * kern.head_kcov * c.dim * 2);
        errdefer sc.head_gath.free();
        sc.qmmf_part = try DeviceBuffer.alloc(d, qmmf_part_b);
        errdefer sc.qmmf_part.free();
        sc.draw_scratch = try DeviceBuffer.alloc(d, dr * cuda.sample.Draws.row_scratch);
        errdefer sc.draw_scratch.free();
        sc.argmax_part = try DeviceBuffer.alloc(d, dr * 32 * 12);
        errdefer sc.argmax_part.free();
        sc.dsa_pos_dev = try DeviceBuffer.alloc(d, 3 * kern.max_lanes * 4);
        errdefer sc.dsa_pos_dev.free();
        return sc;
    }

    pub fn ensureScoreLen(sc: *Scratch, d: *const cuda.Driver, need: usize) !void {
        if (need <= sc.score_len) return;
        const new_len = @max(need, sc.score_len * 2);
        const nb = try DeviceBuffer.alloc(d, dsa_sub_rows * new_len * 4);
        sc.dsa_scores.free();
        sc.dsa_scores = nb;
        sc.score_len = new_len;
    }

    pub fn deinit(sc: *Scratch) void {
        sc.dsa_pos_dev.free();
        sc.argmax_part.free();
        sc.draw_scratch.free();
        sc.qmmf_part.free();
        sc.head_gath.free();
        sc.head_resc.free();
        sc.head_ids.free();
        sc.head_part.free();
        sc.logits_bf16.free();
        sc.logits_f32.free();
        sc.mtp_res.free();
        sc.mtp_cat.free();
        sc.mtp_h.free();
        sc.mtp_e.free();
        sc.latent_out.free();
        sc.moe_pair_out.free();
        sc.moe_inter.free();
        sc.latent_in.free();
        sc.moe_counts.free();
        sc.moe_items.free();
        sc.moe_members.free();
        sc.top_wt.free();
        sc.top_idx.free();
        sc.router_logits.free();
        sc.dsa_attn_out.free();
        sc.mqa_part_ml.free();
        sc.mqa_part_out.free();
        sc.dsa_topk.free();
        sc.dsa_scores.free();
        sc.dsa_idx_q.free();
        sc.dsa_idx_q_in.free();
        sc.dsa_idx_k.free();
        sc.dsa_idx_kw.free();
        sc.dsa_qkv.free();
        sc.gdp_onorm.free();
        sc.gdp_o.free();
        sc.gdp_ab.free();
        sc.gdp_vn.free();
        sc.gdp_kn.free();
        sc.gdp_qn.free();
        sc.gdp_proj.free();
        sc.routed_out.free();
        sc.ffn_out.free();
        sc.ffn_inter.free();
        sc.mixer_out.free();
        sc.shortcut_normed.free();
        sc.normed.free();
        sc.streams.free();
        sc.ids.free();
    }
};
