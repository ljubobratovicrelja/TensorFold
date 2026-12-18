//! NemoChonk per-stream KV/indexer/GDP state slots, speculative rollback backups, and shared forward scratch.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");

const Allocator = std.mem.Allocator;
const DeviceBuffer = cuda.DeviceBuffer;
const Stream = cuda.Stream;

pub const prompt_rows: usize = 256;
pub const decode_rows: usize = 16;
pub const mqa_splits: usize = 8;
pub const max_snap: usize = 4; // per-step GDP snapshots for zero-replay rollback up to 5-token verify windows

/// One active sequence's caches: 8 DSA + 1 optional MTP KV/indexer caches, 32 GDP recurrent & conv states.
pub const Slot = struct {
    k_cache: DeviceBuffer, // [n_kv_layers, context, 256] BF16
    v_cache: DeviceBuffer, // [n_kv_layers, context, 256] BF16
    idx_cache: DeviceBuffer, // [n_kv_layers, context, 128] BF16
    gdp_ssm: DeviceBuffer, // [n_gdp, 24, 64, 128] FP32
    gdp_conv: DeviceBuffer, // [n_gdp, 3, 16896] BF16
    gdp_ssm_snap: DeviceBuffer, // [max_snap, n_gdp, 24, 64, 128] FP32 per-step snapshots
    gdp_conv_snap: DeviceBuffer, // [max_snap, n_gdp, 3, 16896] BF16 per-step snapshots
    gdp_ssm_bak: DeviceBuffer, // fallback backup if window > max_snap + 1
    gdp_conv_bak: DeviceBuffer,
    last_hidden: DeviceBuffer, // [1, dim] BF16 (last committed trunk hidden state for MTP)
    last_logits: DeviceBuffer, // [1, vocab] FP32 (first draw after prefill)
    rule: DeviceBuffer, // cuda.sample.Rule
    n_kv_layers: usize,
    context: usize,
    n_gdp: usize,
    gdp_ssm_layer_bytes: usize,
    gdp_conv_layer_bytes: usize,

    pub fn bytesPerSlot(c: *const cfg.Config, context: usize, has_mtp: bool) u64 {
        const n_kv = c.n_dsa + @as(usize, if (has_mtp) 1 else 0);
        const kv_b = @as(u64, n_kv) * context * (2 * c.head_dim + c.dsa_idx_dim) * 2;
        const ssm_b = @as(u64, c.n_gdp) * c.gdp_v_heads * c.gdp_v_dim * c.gdp_qk_dim * 4;
        const conv_b = @as(u64, c.n_gdp) * (c.gdp_conv_kernel - 1) * c.gdpConvDim() * 2;
        return kv_b + (2 + max_snap) * (ssm_b + conv_b) + c.dim * 2 + c.vocab_size * 4 + @sizeOf(cuda.sample.Rule);
    }

    pub fn init(d: *const cuda.Driver, c: *const cfg.Config, context: usize, has_mtp: bool) !Slot {
        const n_kv = c.n_dsa + @as(usize, if (has_mtp) 1 else 0);
        const kv_layer_b = context * c.head_dim * 2;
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

    pub fn kCacheLayer(sl: *const Slot, layer: usize, head_dim: usize) u64 {
        return sl.k_cache.ptr + layer * sl.context * head_dim * 2;
    }
    pub fn vCacheLayer(sl: *const Slot, layer: usize, head_dim: usize) u64 {
        return sl.v_cache.ptr + layer * sl.context * head_dim * 2;
    }
    pub fn idxCacheLayer(sl: *const Slot, layer: usize, idx_dim: usize) u64 {
        return sl.idx_cache.ptr + layer * sl.context * idx_dim * 2;
    }
    pub fn restoreGdpSnap(sl: *const Slot, d: *const cuda.Driver, s: Stream, step: usize) !void {
        const ssm_src = sl.gdp_ssm_snap.ptr + step * sl.gdp_ssm.len;
        const conv_src = sl.gdp_conv_snap.ptr + step * sl.gdp_conv.len;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(sl.gdp_ssm.ptr, ssm_src, sl.gdp_ssm.len, s.handle), "restore gdp_ssm snap");
        try d.check(d.api.cuMemcpyDtoDAsync_v2(sl.gdp_conv.ptr, conv_src, sl.gdp_conv.len, s.handle), "restore gdp_conv snap");
    }

    pub fn gdpSsmLayer(sl: *const Slot, layer: usize) u64 {
        return sl.gdp_ssm.ptr + layer * sl.gdp_ssm_layer_bytes;
    }
    pub fn gdpSsmSnapLayer(sl: *const Slot, layer: usize) u64 {
        return sl.gdp_ssm_snap.ptr + layer * sl.gdp_ssm_layer_bytes;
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
    pub fn gdpConvLayer(sl: *const Slot, layer: usize) u64 {
        return sl.gdp_conv.ptr + layer * sl.gdp_conv_layer_bytes;
    }
};

/// Shared activation & kernel scratch sized for up to `max_rows` (prompt_rows = 256).
pub const Scratch = struct {
    max_rows: usize,
    context: usize,
    ids: DeviceBuffer, // [max_rows] u32
    streams: DeviceBuffer, // [max_rows, 3, dim] BF16
    normed: DeviceBuffer, // [max_rows, dim] BF16
    shortcut_normed: DeviceBuffer, // [max_rows, dim] BF16
    mixer_out: DeviceBuffer, // [max_rows, dim] BF16
    ffn_out: DeviceBuffer, // [max_rows, dim] BF16
    routed_out: DeviceBuffer, // [max_rows, dim] BF16

    // GDP scratch
    gdp_q: DeviceBuffer, // [max_rows, 3072] BF16
    gdp_k: DeviceBuffer, // [max_rows, 9216] BF16
    gdp_v: DeviceBuffer, // [max_rows, 4608] BF16
    gdp_q_c: DeviceBuffer, // post-conv Q
    gdp_k_c: DeviceBuffer, // post-conv K
    gdp_v_c: DeviceBuffer, // post-conv V
    gdp_gate: DeviceBuffer, // [max_rows, 1536] BF16
    gdp_decay: DeviceBuffer, // [max_rows, 24] BF16
    gdp_beta: DeviceBuffer, // [max_rows, 72] BF16
    gdp_o: DeviceBuffer, // [max_rows, 1536] BF16
    gdp_onorm: DeviceBuffer, // [max_rows, 1536] BF16

    // DSA scratch
    dsa_q: DeviceBuffer, // [max_rows, 4096] BF16
    dsa_k: DeviceBuffer, // [max_rows, 256] BF16
    dsa_v: DeviceBuffer, // [max_rows, 256] BF16
    dsa_attn_out: DeviceBuffer, // [max_rows, 4096] BF16
    dsa_idx_q_in: DeviceBuffer, // [max_rows, 3072] BF16
    dsa_idx_q: DeviceBuffer, // [max_rows, 512] BF16
    dsa_idx_k_raw: DeviceBuffer, // [max_rows, 128] BF16
    dsa_idx_k: DeviceBuffer, // [max_rows, 128] BF16
    dsa_idx_w: DeviceBuffer, // [max_rows, 4] BF16
    dsa_scores: DeviceBuffer, // [max_rows, context] FP32
    dsa_topk: DeviceBuffer, // [max_rows, topk] int32
    mqa_part_out: DeviceBuffer, // [max_rows, 16, mqa_splits, 256] FP32
    mqa_part_ml: DeviceBuffer, // [max_rows, 16, mqa_splits, 2] FP32

    // Dense FFN / MoE scratch
    ffn_inter: DeviceBuffer, // [max_rows, max(hidden_dim, shared_inter)] BF16
    router_logits: DeviceBuffer, // [max_rows, num_experts] FP32
    top_idx: DeviceBuffer, // [max_rows, top_k] int32
    top_wt: DeviceBuffer, // [max_rows, top_k] FP32
    latent_in: DeviceBuffer, // [max_rows, latent] BF16
    moe_inter: DeviceBuffer, // [max_rows * top_k, expert_hidden] BF16
    moe_pair_out: DeviceBuffer, // [max_rows * top_k, latent] FP32
    latent_out: DeviceBuffer, // [max_rows, latent] BF16

    // MTP + LM head + qmmf split-K partials
    mtp_e: DeviceBuffer, // [max_rows, dim] BF16
    mtp_h: DeviceBuffer, // [max_rows, dim] BF16
    mtp_cat: DeviceBuffer, // [max_rows, 2*dim] BF16
    mtp_res: DeviceBuffer, // [max_rows, dim] BF16
    logits_f32: DeviceBuffer, // [decode_rows, vocab] FP32
    logits_bf16: DeviceBuffer, // [decode_rows, vocab] BF16 (when sampling)
    out_ids: DeviceBuffer, // [decode_rows] u32
    qmmf_part: DeviceBuffer, // split-K scratch for qmmf.Lane

    pub fn init(d: *const cuda.Driver, c: *const cfg.Config, context: usize) !Scratch {
        const mr = prompt_rows;
        const dr = decode_rows;
        const max_inter = @max(c.hidden_dim, c.expert_hidden_dim * c.num_shared_experts);
        const max_proj_n = @max(max_inter, @max(c.gdpKDim(), c.n_heads * c.head_dim));
        const vocab_part = @as(usize, cuda.qmmf.splitK(c.vocab_size, c.dim)) * dr * c.vocab_size * 4;
        const proj_part = 8 * mr * max_proj_n * 4;
        // Cap indexer scores buffer at min(context, 65536) * mr or dynamically grow if context > 65536.
        const sc_ctx = @min(context, 65536);

        return .{
            .max_rows = mr,
            .context = sc_ctx,
            .ids = try DeviceBuffer.alloc(d, mr * 4),
            .streams = try DeviceBuffer.alloc(d, mr * c.num_residuals * c.dim * 2),
            .normed = try DeviceBuffer.alloc(d, mr * c.dim * 2),
            .shortcut_normed = try DeviceBuffer.alloc(d, mr * c.dim * 2),
            .mixer_out = try DeviceBuffer.alloc(d, mr * c.dim * 2),
            .ffn_out = try DeviceBuffer.alloc(d, mr * c.dim * 2),
            .routed_out = try DeviceBuffer.alloc(d, mr * c.dim * 2),
            .gdp_q = try DeviceBuffer.alloc(d, mr * c.gdpQDim() * 2),
            .gdp_k = try DeviceBuffer.alloc(d, mr * c.gdpKDim() * 2),
            .gdp_v = try DeviceBuffer.alloc(d, mr * c.gdpVDim() * 2),
            .gdp_q_c = try DeviceBuffer.alloc(d, mr * c.gdpQDim() * 2),
            .gdp_k_c = try DeviceBuffer.alloc(d, mr * c.gdpKDim() * 2),
            .gdp_v_c = try DeviceBuffer.alloc(d, mr * c.gdpVDim() * 2),
            .gdp_gate = try DeviceBuffer.alloc(d, mr * c.gdpGateDim() * 2),
            .gdp_decay = try DeviceBuffer.alloc(d, mr * c.gdp_v_heads * 2),
            .gdp_beta = try DeviceBuffer.alloc(d, mr * c.gdp_v_heads * c.gdp_householder * 2),
            .gdp_o = try DeviceBuffer.alloc(d, mr * c.gdpGateDim() * 2),
            .gdp_onorm = try DeviceBuffer.alloc(d, mr * c.gdpGateDim() * 2),
            .dsa_q = try DeviceBuffer.alloc(d, mr * c.n_heads * c.head_dim * 2),
            .dsa_k = try DeviceBuffer.alloc(d, mr * c.head_dim * 2),
            .dsa_v = try DeviceBuffer.alloc(d, mr * c.head_dim * 2),
            .dsa_attn_out = try DeviceBuffer.alloc(d, mr * c.n_heads * c.head_dim * 2),
            .dsa_idx_q_in = try DeviceBuffer.alloc(d, mr * c.dim * 2),
            .dsa_idx_q = try DeviceBuffer.alloc(d, mr * c.dsa_idx_heads * c.dsa_idx_dim * 2),
            .dsa_idx_k_raw = try DeviceBuffer.alloc(d, mr * c.dsa_idx_dim * 2),
            .dsa_idx_k = try DeviceBuffer.alloc(d, mr * c.dsa_idx_dim * 2),
            .dsa_idx_w = try DeviceBuffer.alloc(d, mr * c.dsa_idx_heads * 2),
            .dsa_scores = try DeviceBuffer.alloc(d, mr * sc_ctx * 4),
            .dsa_topk = try DeviceBuffer.alloc(d, mr * c.dsa_topk * 4),
            .mqa_part_out = try DeviceBuffer.alloc(d, mr * c.n_heads * mqa_splits * c.head_dim * 4),
            .mqa_part_ml = try DeviceBuffer.alloc(d, mr * c.n_heads * mqa_splits * 2 * 4),
            .ffn_inter = try DeviceBuffer.alloc(d, mr * max_inter * 2),
            .router_logits = try DeviceBuffer.alloc(d, mr * c.num_experts * 4),
            .top_idx = try DeviceBuffer.alloc(d, mr * c.top_k * 4),
            .top_wt = try DeviceBuffer.alloc(d, mr * c.top_k * 4),
            .latent_in = try DeviceBuffer.alloc(d, mr * c.expert_latent_dim * 2),
            .moe_inter = try DeviceBuffer.alloc(d, mr * c.top_k * c.expert_hidden_dim * 2),
            .moe_pair_out = try DeviceBuffer.alloc(d, mr * c.top_k * c.expert_latent_dim * 4),
            .latent_out = try DeviceBuffer.alloc(d, mr * c.expert_latent_dim * 2),
            .mtp_e = try DeviceBuffer.alloc(d, mr * c.dim * 2),
            .mtp_h = try DeviceBuffer.alloc(d, mr * c.dim * 2),
            .mtp_cat = try DeviceBuffer.alloc(d, mr * 2 * c.dim * 2),
            .mtp_res = try DeviceBuffer.alloc(d, mr * c.dim * 2),
            .logits_f32 = try DeviceBuffer.alloc(d, dr * c.vocab_size * 4),
            .logits_bf16 = try DeviceBuffer.alloc(d, dr * c.vocab_size * 2),
            .out_ids = try DeviceBuffer.alloc(d, dr * 4),
            .qmmf_part = try DeviceBuffer.alloc(d, @max(proj_part, vocab_part)),
        };
    }

    pub fn ensureScoreLen(sc: *Scratch, d: *const cuda.Driver, need_ctx: usize) !void {
        if (need_ctx <= sc.context) return;
        const next_ctx = @max(need_ctx, sc.context * 2);
        const fresh = try DeviceBuffer.alloc(d, sc.max_rows * next_ctx * 4);
        sc.dsa_scores.free();
        sc.dsa_scores = fresh;
        sc.context = next_ctx;
    }

    pub fn deinit(sc: *Scratch) void {
        const bufs = [_]*DeviceBuffer{
            &sc.ids,          &sc.streams,        &sc.normed,        &sc.shortcut_normed,
            &sc.mixer_out,    &sc.ffn_out,        &sc.routed_out,    &sc.gdp_q,
            &sc.gdp_k,        &sc.gdp_v,          &sc.gdp_q_c,       &sc.gdp_k_c,
            &sc.gdp_v_c,      &sc.gdp_gate,       &sc.gdp_decay,     &sc.gdp_beta,
            &sc.gdp_o,        &sc.gdp_onorm,      &sc.dsa_q,         &sc.dsa_k,
            &sc.dsa_v,        &sc.dsa_attn_out,   &sc.dsa_idx_q_in,  &sc.dsa_idx_q,
            &sc.dsa_idx_k_raw, &sc.dsa_idx_k,     &sc.dsa_idx_w,     &sc.dsa_scores,
            &sc.dsa_topk,     &sc.mqa_part_out,   &sc.mqa_part_ml,   &sc.ffn_inter,
            &sc.router_logits, &sc.top_idx,       &sc.top_wt,        &sc.latent_in,
            &sc.moe_inter,    &sc.moe_pair_out,   &sc.latent_out,    &sc.mtp_e,
            &sc.mtp_h,        &sc.mtp_cat,        &sc.mtp_res,       &sc.logits_f32,
            &sc.logits_bf16,  &sc.out_ids,        &sc.qmmf_part,
        };
        for (bufs) |b| b.free();
    }
};
