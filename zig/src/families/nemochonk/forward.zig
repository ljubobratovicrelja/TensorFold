//! NemoChonk CUDA forward pass: unified single-lane prefill & multi-lane batched decode trunk + MTP head.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const st = @import("state.zig");
const vision = @import("vision_offer.zig");

const Driver = cuda.Driver;
const Stream = cuda.Stream;

/// Image rows of a prompt pass: features [rows, dim] bf16 and per-row feature index (-1: text).
pub const ImageRows = struct { features: u64 = 0, src: u64 = 0, tower: ?*vision.Tower = null };

pub const BatchLane = struct {
    slot: *const st.Slot,
    pos0: usize,
    row0: usize,
    rows: usize,
    snap: bool = false,
};

/// Optional static DSA graph overrides (when pos_buf != 0, reads per-lane pos0 from device memory for CUDA graphs).
pub const DsaGraphCfg = struct {
    pos_buf: u64 = 0,
    pos_offset: usize = 0,
    score_bucket: usize = 0, // 0 => dense only; >0 => sparse with fixed max_len=score_bucket
    n_splits: usize = 0, // 0 => auto; >0 => fixed split count
};

fn matmul(k: *const kern.Kernels, s: Stream, x: u64, m: usize, w: cuda.qmmf.Weight, y: u64, part: u64) !void {
    try k.lane.matmul(s, x, w.k, m, w, y, part);
}

fn matmulF32(k: *const kern.Kernels, s: Stream, x: u64, m: usize, w: cuda.qmmf.Weight, y: u64, part: u64) !void {
    try k.lane.matmulF32(s, x, w.k, m, w, y, part);
}

/// Project exact-rescored verify logits [rows, vocab] FP32 from BF16 hidden states `x`.
pub fn projectVerifyHead(k: *const kern.Kernels, s: Stream, w: *const wts.Weights, sc: *const st.Scratch, x: u64, rows: usize, logits_dst: u64) !void {
    if (w.output_mxfp8) |om| {
        try matmulF32(k, s, x, rows, om, logits_dst, sc.qmmf_part.ptr);
        try k.headRescore(s, w.output.codes, x, logits_dst, sc.head_part.ptr, sc.head_ids.ptr, sc.head_gath.ptr, sc.head_resc.ptr, rows, w.config.vocab_size, w.config.dim);
    } else {
        try matmulF32(k, s, x, rows, w.output, logits_dst, sc.qmmf_part.ptr);
    }
}

/// Project fast MTP draft logits [rows, vocab] FP32 (NVFP4 -> MXFP8 -> BF16 fallback; trunk verifies exact).
pub fn projectDraftHead(k: *const kern.Kernels, s: Stream, w: *const wts.Weights, sc: *const st.Scratch, x: u64, rows: usize, logits_dst: u64) !void {
    const head = w.output_nvfp4 orelse w.output_mxfp8 orelse w.output;
    try matmulF32(k, s, x, rows, head, logits_dst, sc.qmmf_part.ptr);
}

fn runGdpBatch(k: *const kern.Kernels, s: Stream, c: *const cfg.Config, g: *const wts.GdpWeights, batch: []const BatchLane, sc: *const st.Scratch, gdp_idx: usize, total_rows: usize) !void {
    const part = sc.qmmf_part.ptr;
    const pw = st.Scratch.gdpProjWidth(c);
    try matmul(k, s, sc.normed.ptr, total_rows, g.w_in, sc.gdp_proj.ptr, part);
    if (sc.stage_timer) |tm| tm.mark(s, .gdp_proj);

    var gl: kern.GdpLanes = .{ .n = @intCast(batch.len) };
    var max_rows: usize = 0;
    for (batch, 0..) |bl, i| {
        max_rows = @max(max_rows, bl.rows);
        gl.l[i] = .{
            .conv_state = bl.slot.gdpConvLayer(gdp_idx),
            .conv_snap = if (bl.snap) bl.slot.gdpConvSnapLayer(gdp_idx) else 0,
            .ssm_state = bl.slot.gdpSsmLayer(gdp_idx),
            .ssm_snap = if (bl.snap) bl.slot.gdpSsmSnapLayer(gdp_idx) else 0,
            .row0 = @intCast(bl.row0),
            .rows = @intCast(bl.rows),
        };
    }

    const conv_dim = c.gdpConvDim();
    const conv_snap_stride = batch[0].slot.gdpConvSnapStrideElems();
    const ssm_snap_stride = batch[0].slot.gdpSsmSnapStrideElems();
    try k.gdpFrontLanes(s, sc.gdp_proj.ptr, g.conv_w, g.a_log, g.dt_bias, sc.gdp_qn.ptr, sc.gdp_kn.ptr, sc.gdp_vn.ptr, sc.gdp_ab.ptr, c.gdp_v_heads, c.gdp_householder, pw, max_rows, gl);
    try k.gdpShiftConvLanes(s, sc.gdp_proj.ptr, conv_dim, pw, conv_snap_stride, gl);
    try k.gdpRecurrenceLanes(s, sc.gdp_qn.ptr, sc.gdp_kn.ptr, sc.gdp_vn.ptr, sc.gdp_ab.ptr, sc.gdp_o.ptr, c.gdp_v_heads, c.gdp_householder, ssm_snap_stride, gl);
    try k.gdpOnormGate(s, sc.gdp_o.ptr, sc.gdp_proj.ptr, g.o_norm, sc.gdp_onorm.ptr, total_rows, c.gdp_v_heads, conv_dim, pw, c.norm_eps);
    if (sc.stage_timer) |tm| tm.mark(s, .gdp_kern);
    try matmul(k, s, sc.gdp_onorm.ptr, total_rows, g.wo, sc.mixer_out.ptr, part);
    if (sc.stage_timer) |tm| tm.mark(s, .gdp_proj);
}

fn runDsaBatch(d: *const Driver, k: *const kern.Kernels, s: Stream, c: *const cfg.Config, dsa: *const wts.DsaWeights, batch: []const BatchLane, sc: *st.Scratch, kv_idx: usize, total_rows: usize, gcfg: DsaGraphCfg) !void {
    const part = sc.qmmf_part.ptr;
    const x = sc.normed.ptr;
    const q_dim = c.n_heads * c.head_dim;
    const qkv_stride = q_dim + 2 * c.head_dim;
    const idx_kw_stride = c.dsa_idx_dim + c.dsa_idx_heads;

    try matmul(k, s, x, total_rows, dsa.wqkv, sc.dsa_qkv.ptr, part);
    try matmul(k, s, x, total_rows, dsa.idx_wkw, sc.dsa_idx_kw.ptr, part);
    if (sc.stage_timer) |tm| tm.mark(s, .dsa_proj);
    try k.layerNorm(s, sc.dsa_idx_kw.ptr, dsa.idx_k_norm_w, dsa.idx_k_norm_b, sc.dsa_idx_k.ptr, total_rows, c.dsa_idx_dim, idx_kw_stride, c.dsa_norm_eps);

    var dl: kern.DsaLanes = .{ .pos_buf = gcfg.pos_buf, .n = @intCast(batch.len), .pos_offset = @intCast(gcfg.pos_offset) };
    var max_rows: usize = 0;
    var max_pos: usize = 0;
    for (batch, 0..) |bl, i| {
        max_rows = @max(max_rows, bl.rows);
        max_pos = @max(max_pos, bl.pos0 + bl.rows);
        dl.l[i] = .{
            .k_cache = bl.slot.kCacheLayer(kv_idx, c.head_dim),
            .v_cache = bl.slot.vCacheLayer(kv_idx, c.head_dim),
            .idx_cache = bl.slot.idxCacheLayer(kv_idx, c.dsa_idx_dim),
            .pos0 = @intCast(bl.pos0),
            .row0 = @intCast(bl.row0),
            .rows = @intCast(bl.rows),
        };
    }
    const kv8 = batch[0].slot.kv8;
    try k.kvIdxWriteLanes(s, sc.dsa_qkv.ptr, sc.dsa_idx_k.ptr, q_dim, qkv_stride, c.head_dim, c.dsa_idx_dim, max_rows, dl, kv8);

    const graph_mode = gcfg.pos_buf != 0;
    const any_sparse = if (graph_mode) (gcfg.score_bucket > 0) else (max_pos > c.dsa_topk);
    const eff_max_pos = if (graph_mode and any_sparse) gcfg.score_bucket else max_pos;
    if (any_sparse) {
        if (!graph_mode) try sc.ensureScoreLen(d, eff_max_pos);
        try k.layerNorm(s, x, dsa.idx_q_norm_w, dsa.idx_q_norm_b, sc.dsa_idx_q_in.ptr, total_rows, c.dim, c.dim, c.dsa_norm_eps);
        try matmul(k, s, sc.dsa_idx_q_in.ptr, total_rows, dsa.idx_wq_b, sc.dsa_idx_q.ptr, part);
    }

    if (!graph_mode and total_rows > st.dsa_sub_rows) {
        for (batch) |bl| {
            const kc = bl.slot.kCacheLayer(kv_idx, c.head_dim);
            const vc = bl.slot.vCacheLayer(kv_idx, c.head_dim);
            const ic = bl.slot.idxCacheLayer(kv_idx, c.dsa_idx_dim);
            var sub_off: usize = 0;
            while (sub_off < bl.rows) {
                const sub_n = @min(st.dsa_sub_rows, bl.rows - sub_off);
                const sub_row = bl.row0 + sub_off;
                const sub_pos0 = bl.pos0 + sub_off;
                const sub_max = sub_pos0 + sub_n;
                var sub_dl: kern.DsaLanes = .{ .n = 1 };
                sub_dl.l[0] = .{ .k_cache = kc, .v_cache = vc, .idx_cache = ic, .pos0 = @intCast(sub_pos0), .row0 = 0, .rows = @intCast(sub_n) };

                var topk_ptr: u64 = 0;
                if (sub_max > c.dsa_topk) {
                    const q_idx_sub = sc.dsa_idx_q.ptr + sub_row * c.dsa_idx_heads * c.dsa_idx_dim * 2;
                    const w_sub = sc.dsa_idx_kw.ptr + sub_row * idx_kw_stride * 2;
                    if (sub_n >= 8) {
                        try k.dsaIndexerTc(s, q_idx_sub, w_sub, c.dsa_idx_dim, idx_kw_stride, ic, sc.dsa_scores.ptr, sub_n, sub_pos0, c.dsa_idx_heads, sub_max);
                    } else {
                        try k.dsaIndexerLanes(s, q_idx_sub, w_sub, c.dsa_idx_dim, idx_kw_stride, sc.dsa_scores.ptr, c.dsa_idx_heads, sub_max, sub_n, sub_dl);
                    }
                    try k.dsaTopkLanes(s, sc.dsa_scores.ptr, sc.dsa_topk.ptr, c.dsa_topk, sub_max, sub_n, sub_dl);
                    topk_ptr = sc.dsa_topk.ptr;
                }
                const q_sub = sc.dsa_qkv.ptr + sub_row * qkv_stride * 2;
                const o_sub = sc.dsa_attn_out.ptr + sub_row * q_dim * 2;
                const n_splits: usize = if (sub_n <= 16 and sub_max > 128) st.mqa_splits else 1;
                try k.dsaMqaTcLanes(s, q_sub, qkv_stride, topk_ptr, sc.mqa_part_out.ptr, sc.mqa_part_ml.ptr, o_sub, sub_n, sub_n, c.n_heads, c.dsa_topk, n_splits, sub_dl, kv8);
                sub_off += sub_n;
            }
        }
    } else {
        var topk_ptr: u64 = 0;
        if (any_sparse) {
            if (!graph_mode and batch.len == 1 and total_rows >= 8) {
                try k.dsaIndexerTc(s, sc.dsa_idx_q.ptr, sc.dsa_idx_kw.ptr, c.dsa_idx_dim, idx_kw_stride, dl.l[0].idx_cache, sc.dsa_scores.ptr, total_rows, batch[0].pos0, c.dsa_idx_heads, eff_max_pos);
            } else {
                try k.dsaIndexerLanes(s, sc.dsa_idx_q.ptr, sc.dsa_idx_kw.ptr, c.dsa_idx_dim, idx_kw_stride, sc.dsa_scores.ptr, c.dsa_idx_heads, eff_max_pos, max_rows, dl);
            }
            try k.dsaTopkLanes(s, sc.dsa_scores.ptr, sc.dsa_topk.ptr, c.dsa_topk, eff_max_pos, max_rows, dl);
            topk_ptr = sc.dsa_topk.ptr;
        }
        const n_splits: usize = if (gcfg.n_splits > 0) gcfg.n_splits else if (total_rows <= 16 and eff_max_pos > 128) st.mqa_splits else 1;
        try k.dsaMqaTcLanes(s, sc.dsa_qkv.ptr, qkv_stride, topk_ptr, sc.mqa_part_out.ptr, sc.mqa_part_ml.ptr, sc.dsa_attn_out.ptr, total_rows, max_rows, c.n_heads, c.dsa_topk, n_splits, dl, kv8);
    }

    if (sc.stage_timer) |tm| tm.mark(s, .dsa_attn);
    try matmul(k, s, sc.dsa_attn_out.ptr, total_rows, dsa.wo, sc.mixer_out.ptr, part);
    if (sc.stage_timer) |tm| tm.mark(s, .dsa_proj);
}

fn runMoe(k: *const kern.Kernels, s: Stream, c: *const cfg.Config, moe: *const wts.MoeFfn, sc: *const st.Scratch, r: usize, moe_idx: usize) !void {
    const part = sc.qmmf_part.ptr;
    const routed_in = sc.shortcut_normed.ptr;
    const shared_in = sc.normed.ptr;
    const top_k = if (sc.active_top_k > 0) sc.active_top_k else c.top_k;

    try matmulF32(k, s, routed_in, r, moe.gate, sc.router_logits.ptr, part);
    try k.routeTopk(s, sc.router_logits.ptr, moe.router_biases, sc.top_idx.ptr, sc.top_wt.ptr, r, c.num_experts, top_k, c.routed_scale, sc.moe_auto_k_min, sc.moe_auto_mass, moe_idx, sc.moe_prof_k_hist);
    try k.moePlan(s, sc.top_idx.ptr, r * top_k, c.num_experts, if (r > 512) 64 else 16, sc.moe_members.ptr, sc.moe_items.ptr, sc.moe_counts.ptr);
    if (sc.stage_timer) |tm| tm.mark(s, .moe_route);

    try matmul(k, s, routed_in, r, moe.down_proj, sc.latent_in.ptr, part);
    if (sc.stage_timer) |tm| tm.mark(s, .moe_latent_proj);
    try k.mxfp4W1(s, sc.latent_in.ptr, moe.w1_packed, sc.moe_items.ptr, sc.moe_counts.ptr, sc.moe_members.ptr, sc.moe_inter.ptr, r, top_k, c.expert_hidden_dim, c.expert_latent_dim, c.clamp_scale);
    try k.mxfp4W2(s, sc.moe_inter.ptr, moe.w2_packed, sc.moe_items.ptr, sc.moe_counts.ptr, sc.moe_members.ptr, sc.moe_pair_out.ptr, r, c.expert_latent_dim, c.expert_hidden_dim);
    if (sc.stage_timer) |tm| tm.mark(s, .moe_routed_mxfp4);
    try k.moeCombineNorm(s, sc.moe_pair_out.ptr, sc.top_wt.ptr, moe.routed_norm, sc.latent_out.ptr, r, top_k, c.expert_latent_dim, c.norm_eps, sc.top_idx.ptr, c.num_experts, moe_idx, sc.moe_prof_hits, sc.moe_prof_wt, sc.moe_prof_reap);
    if (sc.stage_timer) |tm| tm.mark(s, .moe_combine);
    try matmul(k, s, sc.latent_out.ptr, r, moe.up_proj, sc.routed_out.ptr, part);
    if (sc.stage_timer) |tm| tm.mark(s, .moe_latent_proj);

    const sh_inter = c.expert_hidden_dim * c.num_shared_experts;
    try matmul(k, s, shared_in, r, moe.shared_w1, sc.ffn_inter.ptr, part);
    try k.clampedRelu2(s, sc.ffn_inter.ptr, sc.ffn_inter.ptr, r * sh_inter, c.clamp_scale);
    try matmul(k, s, sc.ffn_inter.ptr, r, moe.shared_w2, sc.ffn_out.ptr, part);
    if (sc.stage_timer) |tm| tm.mark(s, .moe_shared);
}

/// Run the NemoChonk trunk over `batch` lanes whose token IDs are already in `ids_dev [total_rows]`.
/// Writes final normed hidden states to `sc.normed [total_rows, dim]`; optionally projects logits and copies hidden.
pub fn runTrunkBatchDev(
    d: *const Driver,
    s: Stream,
    w: *const wts.Weights,
    k: *const kern.Kernels,
    batch: []const BatchLane,
    sc: *st.Scratch,
    ids_dev: u64,
    total_rows: usize,
    logits_rows: usize,
    logits_dst: u64,
    hidden_dst: u64,
    gcfg: DsaGraphCfg,
    img: ImageRows,
) !void {
    const c = &w.config;
    if (total_rows == 0 or total_rows > sc.max_rows or batch.len == 0 or batch.len > kern.max_lanes) return error.BadBatchSize;

    if (sc.stage_timer) |tm| tm.begin(s);
    try k.embedWide(s, ids_dev, w.tok_embeddings, sc.streams.ptr, total_rows, c.dim, c.num_residuals);
    if (img.src != 0) try img.tower.?.splice(s, img.features, img.src, sc.streams.ptr, total_rows, c.dim, c.num_residuals);
    if (sc.stage_timer) |tm| tm.mark(s, .embed_res);

    var moe_idx: usize = 0;
    for (w.blocks) |*b| {
        if (b.ffn == .moe) {
            try k.wideReadNorm(s, sc.streams.ptr, b.ffn.moe.shortcut_read_logit, b.ffn.moe.shortcut_pre_norm, sc.shortcut_normed.ptr, total_rows, c.dim, c.num_residuals, c.norm_eps);
        }
        try k.wideReadNorm(s, sc.streams.ptr, b.attn_conn.read_logit, b.attn_norm, sc.normed.ptr, total_rows, c.dim, c.num_residuals, c.norm_eps);
        if (sc.stage_timer) |tm| tm.mark(s, .embed_res);
        switch (b.mixer) {
            .gdp => |*g| try runGdpBatch(k, s, c, g, batch, sc, b.spec.mixer_slot, total_rows),
            .dsa => |*dsa| try runDsaBatch(d, k, s, c, dsa, batch, sc, b.spec.mixer_slot, total_rows, gcfg),
        }
        try k.wideWrite(s, sc.streams.ptr, sc.mixer_out.ptr, 0, b.attn_conn.write_logit, b.attn_conn.ret_logit, total_rows, c.dim, c.num_residuals, c.max_forget);
        if (sc.stage_timer) |tm| tm.mark(s, .embed_res);

        if (b.ffn_conn) |fc| {
            try k.wideReadNorm(s, sc.streams.ptr, fc.read_logit, b.ffn_norm, sc.normed.ptr, total_rows, c.dim, c.num_residuals, c.norm_eps);
            if (sc.stage_timer) |tm| tm.mark(s, .embed_res);
            switch (b.ffn) {
                .dense => |*df| {
                    try matmul(k, s, sc.normed.ptr, total_rows, df.w1, sc.ffn_inter.ptr, sc.qmmf_part.ptr);
                    try k.clampedRelu2(s, sc.ffn_inter.ptr, sc.ffn_inter.ptr, total_rows * c.hidden_dim, c.clamp_scale);
                    try matmul(k, s, sc.ffn_inter.ptr, total_rows, df.w2, sc.ffn_out.ptr, sc.qmmf_part.ptr);
                    if (sc.stage_timer) |tm| tm.mark(s, .dense_ffn);
                    try k.wideWrite(s, sc.streams.ptr, sc.ffn_out.ptr, 0, fc.write_logit, fc.ret_logit, total_rows, c.dim, c.num_residuals, c.max_forget);
                    if (sc.stage_timer) |tm| tm.mark(s, .embed_res);
                },
                .moe => |*moe| {
                    try runMoe(k, s, c, moe, sc, total_rows, moe_idx);
                    moe_idx += 1;
                    try k.wideWrite(s, sc.streams.ptr, sc.ffn_out.ptr, sc.routed_out.ptr, fc.write_logit, fc.ret_logit, total_rows, c.dim, c.num_residuals, c.max_forget);
                    if (sc.stage_timer) |tm| tm.mark(s, .embed_res);
                },
                .none => {},
            }
        }
    }

    try k.wideReadNorm(s, sc.streams.ptr, w.wide_readout_logit, w.final_norm, sc.normed.ptr, total_rows, c.dim, c.num_residuals, c.norm_eps);
    if (sc.stage_timer) |tm| tm.mark(s, .embed_res);

    if (hidden_dst != 0) {
        const h_rows = if (logits_rows > 0) logits_rows else 1;
        const h_ptr = sc.normed.ptr + (total_rows - h_rows) * c.dim * 2;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(hidden_dst, h_ptr, h_rows * c.dim * 2, s.handle), "copy trunk hidden");
    }
    if (logits_rows > 0 and logits_dst != 0) {
        const start_row = total_rows - logits_rows;
        const h_ptr = sc.normed.ptr + start_row * c.dim * 2;
        try projectVerifyHead(k, s, w, sc, h_ptr, logits_rows, logits_dst);
        if (sc.stage_timer) |tm| tm.mark(s, .lm_head);
    }
    if (sc.stage_timer) |tm| tm.finish(total_rows, false);
}

/// Convenience single-lane trunk entry point (prefill, queue, fallback rollback).
pub fn runTrunk(
    d: *const Driver,
    s: Stream,
    w: *const wts.Weights,
    k: *const kern.Kernels,
    slot: *const st.Slot,
    sc: *st.Scratch,
    tokens: []const u32,
    pos0: usize,
    logits_rows: usize,
    logits_dst: u64,
    hidden_dst: u64,
    snap_gdp: bool,
    img: ImageRows,
) !void {
    try d.check(d.api.cuMemcpyHtoDAsync_v2(sc.ids.ptr, tokens.ptr, tokens.len * 4, s.handle), "upload ids");
    const b = [_]BatchLane{.{ .slot = slot, .pos0 = pos0, .row0 = 0, .rows = tokens.len, .snap = snap_gdp }};
    try runTrunkBatchDev(d, s, w, k, &b, sc, sc.ids.ptr, tokens.len, logits_rows, logits_dst, hidden_dst, .{}, img);
}

/// Run the 1-layer NemoChonk MTP head across `batch` lanes with device IDs `ids_dev` and `hidden_in [total_rows, dim]`.
/// When `hidden_out == 0 and logits_dst == 0`, stops after updating MTP DSA KV/indexer caches (absorb-only).
pub fn runMtpBatchDev(
    d: *const Driver,
    s: Stream,
    w: *const wts.Weights,
    k: *const kern.Kernels,
    batch: []const BatchLane,
    sc: *st.Scratch,
    ids_dev: u64,
    hidden_in: u64,
    total_rows: usize,
    hidden_out: u64,
    logits_dst: u64,
    gcfg: DsaGraphCfg,
) !void {
    const mtp = &(w.mtp orelse return error.NoDraftHead);
    const c = &w.config;
    if (total_rows == 0 or total_rows > sc.max_rows or batch.len == 0 or batch.len > kern.max_lanes) return error.BadBatchSize;

    const mtp_timer = sc.stage_timer;
    if (mtp_timer) |tm| tm.begin(s);
    defer if (mtp_timer) |tm| tm.finish(total_rows, true);
    try k.embedSingle(s, ids_dev, w.tok_embeddings, sc.mtp_e.ptr, total_rows, c.dim);
    try k.rmsNorm(s, sc.mtp_e.ptr, mtp.norm_e, sc.mtp_e.ptr, total_rows, c.dim, c.norm_eps);
    try k.rmsNorm(s, hidden_in, mtp.norm_h, sc.mtp_h.ptr, total_rows, c.dim, c.norm_eps);
    try k.concat2Bf16(s, sc.mtp_e.ptr, sc.mtp_h.ptr, sc.mtp_cat.ptr, total_rows, c.dim);
    try matmul(k, s, sc.mtp_cat.ptr, total_rows, mtp.linear, sc.mtp_res.ptr, sc.qmmf_part.ptr);

    try k.rmsNorm(s, sc.mtp_res.ptr, mtp.moe.shortcut_pre_norm, sc.shortcut_normed.ptr, total_rows, c.dim, c.norm_eps);
    try k.rmsNorm(s, sc.mtp_res.ptr, mtp.attn_norm, sc.normed.ptr, total_rows, c.dim, c.norm_eps);
    try runDsaBatch(d, k, s, c, &mtp.dsa, batch, sc, c.n_dsa, total_rows, gcfg);
    if (hidden_out == 0 and logits_dst == 0) return;

    try k.rmsNormAdd(s, sc.mixer_out.ptr, sc.mtp_res.ptr, mtp.ffn_norm, sc.normed.ptr, total_rows, c.dim, c.norm_eps);
    try runMoe(k, s, c, &mtp.moe, sc, total_rows, c.n_moe);
    try k.addBf16(s, sc.ffn_out.ptr, sc.routed_out.ptr, sc.ffn_out.ptr, total_rows * c.dim);
    const dst_h = if (hidden_out != 0) hidden_out else sc.mtp_res.ptr;
    try k.rmsNormAdd(s, sc.ffn_out.ptr, sc.mtp_res.ptr, mtp.norm, dst_h, total_rows, c.dim, c.norm_eps);

    if (logits_dst != 0) {
        if (batch.len == 1) {
            const last_h = dst_h + (total_rows - 1) * c.dim * 2;
            try projectDraftHead(k, s, w, sc, last_h, 1, logits_dst);
        } else if (total_rows == batch.len) {
            try projectDraftHead(k, s, w, sc, dst_h, batch.len, logits_dst);
        } else {
            // Gather each lane's last row into sc.mtp_h [batch.len, dim], then project in one batched GEMM.
            const row_b = c.dim * 2;
            for (batch, 0..) |bl, i| {
                const src_h = dst_h + (bl.row0 + bl.rows - 1) * row_b;
                try d.check(d.api.cuMemcpyDtoDAsync_v2(sc.mtp_h.ptr + i * row_b, src_h, row_b, s.handle), "gather mtp last h");
            }
            try projectDraftHead(k, s, w, sc, sc.mtp_h.ptr, batch.len, logits_dst);
        }
    }
}

/// Convenience single-lane MTP entry point (prefill absorb & bridge).
pub fn runMtp(
    d: *const Driver,
    s: Stream,
    w: *const wts.Weights,
    k: *const kern.Kernels,
    slot: *const st.Slot,
    sc: *st.Scratch,
    tokens: []const u32,
    hidden_in: u64,
    pos0: usize,
    hidden_out: u64,
    logits_dst: u64,
) !void {
    try d.check(d.api.cuMemcpyHtoDAsync_v2(sc.ids.ptr, tokens.ptr, tokens.len * 4, s.handle), "upload mtp ids");
    const b = [_]BatchLane{.{ .slot = slot, .pos0 = pos0, .row0 = 0, .rows = tokens.len }};
    try runMtpBatchDev(d, s, w, k, &b, sc, sc.ids.ptr, hidden_in, tokens.len, hidden_out, logits_dst, .{});
}
