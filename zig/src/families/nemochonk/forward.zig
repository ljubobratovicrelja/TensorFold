//! NemoChonk (Mistral Large 5) CUDA forward pass: 40-block hybrid GDP/DSA + Latent Shortcut MoE trunk & MTP head.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const st = @import("state.zig");

const Driver = cuda.Driver;
const Stream = cuda.Stream;

fn matmul(k: *const kern.Kernels, s: Stream, x: u64, m: usize, w: cuda.qmmf.Weight, y: u64, part: u64) !void {
    try k.lane.matmul(s, x, w.k, m, w, y, part);
}

fn matmulF32(k: *const kern.Kernels, s: Stream, x: u64, m: usize, w: cuda.qmmf.Weight, y: u64, part: u64) !void {
    try k.lane.matmulF32(s, x, w.k, m, w, y, part);
}

fn runGdp(k: *const kern.Kernels, s: Stream, c: *const cfg.Config, g: *const wts.GdpWeights, slot: *const st.Slot, sc: *const st.Scratch, gdp_idx: usize, r: usize, snap: bool) !void {
    const part = sc.qmmf_part.ptr;
    const x = sc.normed.ptr;
    try matmul(k, s, x, r, g.wq, sc.gdp_q.ptr, part);
    try matmul(k, s, x, r, g.wk, sc.gdp_k.ptr, part);
    try matmul(k, s, x, r, g.wv, sc.gdp_v.ptr, part);
    try matmul(k, s, x, r, g.wo_gate, sc.gdp_gate.ptr, part);
    try matmul(k, s, x, r, g.w_decay, sc.gdp_decay.ptr, part);
    try matmul(k, s, x, r, g.w_beta, sc.gdp_beta.ptr, part);

    const conv_base = slot.gdpConvLayer(gdp_idx);
    const dq = c.gdpQDim();
    const dk = c.gdpKDim();
    const dv = c.gdpVDim();
    const cs_q = conv_base;
    const cs_k = conv_base + (c.gdp_conv_kernel - 1) * dq * 2;
    const cs_v = cs_k + (c.gdp_conv_kernel - 1) * dk * 2;
    const csnap_base: u64 = if (snap) slot.gdpConvSnapLayer(gdp_idx) else 0;
    const csnap_q: u64 = if (snap) csnap_base else 0;
    const csnap_k: u64 = if (snap) csnap_base + (c.gdp_conv_kernel - 1) * dq * 2 else 0;
    const csnap_v: u64 = if (snap) csnap_k + (c.gdp_conv_kernel - 1) * dk * 2 else 0;
    const csnap_stride = slot.gdpConvSnapStrideElems();
    try k.gdpConv1d(s, sc.gdp_q.ptr, g.q_conv1d, cs_q, sc.gdp_q_c.ptr, csnap_q, csnap_stride, r, dq);
    try k.gdpConv1d(s, sc.gdp_k.ptr, g.k_conv1d, cs_k, sc.gdp_k_c.ptr, csnap_k, csnap_stride, r, dk);
    try k.gdpConv1d(s, sc.gdp_v.ptr, g.v_conv1d, cs_v, sc.gdp_v_c.ptr, csnap_v, csnap_stride, r, dv);

    const ssm = slot.gdpSsmLayer(gdp_idx);
    const ssnap: u64 = if (snap) slot.gdpSsmSnapLayer(gdp_idx) else 0;
    try k.gdpRecurrence(s, sc.gdp_q_c.ptr, sc.gdp_k_c.ptr, sc.gdp_v_c.ptr, sc.gdp_decay.ptr, sc.gdp_beta.ptr, g.a_log, g.dt_bias, ssm, sc.gdp_o.ptr, ssnap, slot.gdpSsmSnapStrideElems(), r, c.gdp_v_heads, c.gdp_householder);
    try k.gdpOnormGate(s, sc.gdp_o.ptr, sc.gdp_gate.ptr, g.o_norm, sc.gdp_onorm.ptr, r, c.gdp_v_heads, c.gdp_v_dim, c.norm_eps);
    try matmul(k, s, sc.gdp_onorm.ptr, r, g.wo, sc.mixer_out.ptr, part);
}

fn runDsa(d: *const Driver, k: *const kern.Kernels, s: Stream, c: *const cfg.Config, dsa: *const wts.DsaWeights, slot: *const st.Slot, sc: *st.Scratch, kv_idx: usize, r: usize, pos0: usize) !void {
    const part = sc.qmmf_part.ptr;
    const x = sc.normed.ptr;
    try matmul(k, s, x, r, dsa.wq, sc.dsa_q.ptr, part);
    try matmul(k, s, x, r, dsa.wk, sc.dsa_k.ptr, part);
    try matmul(k, s, x, r, dsa.wv, sc.dsa_v.ptr, part);

    // Indexer K: always compute and store into idx_cache so long contexts have full history.
    try matmul(k, s, x, r, dsa.idx_wk, sc.dsa_idx_k_raw.ptr, part);
    try k.layerNorm(s, sc.dsa_idx_k_raw.ptr, dsa.idx_k_norm_w, dsa.idx_k_norm_b, sc.dsa_idx_k.ptr, r, c.dsa_idx_dim, c.dsa_norm_eps);

    const kc = slot.kCacheLayer(kv_idx, c.head_dim);
    const vc = slot.vCacheLayer(kv_idx, c.head_dim);
    const ic = slot.idxCacheLayer(kv_idx, c.dsa_idx_dim);
    try k.kvIdxWrite(s, sc.dsa_k.ptr, sc.dsa_v.ptr, sc.dsa_idx_k.ptr, kc, vc, ic, r, pos0, c.head_dim, c.dsa_idx_dim);

    const max_pos = pos0 + r;
    var topk_ptr: u64 = 0;
    if (max_pos > c.dsa_topk) {
        try sc.ensureScoreLen(d, max_pos);
        try k.layerNorm(s, x, dsa.idx_q_norm_w, dsa.idx_q_norm_b, sc.dsa_idx_q_in.ptr, r, c.dim, c.dsa_norm_eps);
        try matmul(k, s, sc.dsa_idx_q_in.ptr, r, dsa.idx_wq_b, sc.dsa_idx_q.ptr, part);
        try matmul(k, s, x, r, dsa.idx_w_proj, sc.dsa_idx_w.ptr, part);
        try k.dsaScores(s, sc.dsa_idx_q.ptr, sc.dsa_idx_w.ptr, ic, sc.dsa_scores.ptr, r, pos0, c.dsa_idx_heads, max_pos);
        try k.dsaTopk(s, sc.dsa_scores.ptr, sc.dsa_topk.ptr, r, pos0, c.dsa_topk, max_pos);
        topk_ptr = sc.dsa_topk.ptr;
    }

    const n_splits: usize = if (r <= 8 and max_pos > 128) st.mqa_splits else 1;
    try k.sparseMqa(s, sc.dsa_q.ptr, kc, vc, topk_ptr, sc.mqa_part_out.ptr, sc.mqa_part_ml.ptr, sc.dsa_attn_out.ptr, r, pos0, c.n_heads, c.dsa_topk, n_splits);
    try matmul(k, s, sc.dsa_attn_out.ptr, r, dsa.wo, sc.mixer_out.ptr, part);
}

fn runMoe(k: *const kern.Kernels, s: Stream, c: *const cfg.Config, moe: *const wts.MoeFfn, sc: *const st.Scratch, r: usize) !void {
    const part = sc.qmmf_part.ptr;
    const routed_in = sc.shortcut_normed.ptr;
    const shared_in = sc.normed.ptr;

    // 1. Router logits (FP32) + sigmoid + score-bias top-k selection.
    try k.dense.rows(s, routed_in, c.dim, moe.gate_bf16, sc.router_logits.ptr, c.num_experts, r, c.num_experts, c.dim);
    try k.routeTopk(s, sc.router_logits.ptr, moe.router_biases, sc.top_idx.ptr, sc.top_wt.ptr, r, c.num_experts, c.top_k, c.routed_scale);

    // 2. Latent down-projection -> MXFP4 routed experts (w1+clamped_relu2 -> w2) -> combine+norm -> up-projection.
    try matmul(k, s, routed_in, r, moe.down_proj, sc.latent_in.ptr, part);
    try k.mxfp4W1Relu2(s, sc.latent_in.ptr, sc.top_idx.ptr, moe.w1_codes, moe.w1_scales, sc.moe_inter.ptr, r, c.top_k, c.expert_hidden_dim, c.expert_latent_dim, c.clamp_scale);
    try k.mxfp4W2(s, sc.moe_inter.ptr, sc.top_idx.ptr, moe.w2_codes, moe.w2_scales, sc.moe_pair_out.ptr, r, c.top_k, c.expert_latent_dim, c.expert_hidden_dim);
    try k.moeCombineNorm(s, sc.moe_pair_out.ptr, sc.top_wt.ptr, moe.routed_norm, sc.latent_out.ptr, r, c.top_k, c.expert_latent_dim, c.norm_eps);
    try matmul(k, s, sc.latent_out.ptr, r, moe.up_proj, sc.routed_out.ptr, part);

    // 3. Shared expert (non-gated clamped ReLU^2).
    const sh_inter = c.expert_hidden_dim * c.num_shared_experts;
    try matmul(k, s, shared_in, r, moe.shared_w1, sc.ffn_inter.ptr, part);
    try k.clampedRelu2(s, sc.ffn_inter.ptr, sc.ffn_inter.ptr, r * sh_inter, c.clamp_scale);
    try matmul(k, s, sc.ffn_inter.ptr, r, moe.shared_w2, sc.ffn_out.ptr, part);
}

/// Run the NemoChonk trunk on tokens[0..r] at pos0; optionally compute FP32 logits and save trunk hidden states.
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
) !void {
    const c = &w.config;
    const r = tokens.len;
    if (r == 0 or r > sc.max_rows) return error.BadBatchSize;

    try d.check(d.api.cuMemcpyHtoDAsync_v2(sc.ids.ptr, tokens.ptr, r * 4, s.handle), "upload ids");
    try k.embedWide(s, sc.ids.ptr, w.tok_embeddings, sc.streams.ptr, r, c.dim, c.num_residuals);

    for (w.blocks) |*b| {
        // Shortcut MoE reads from the pre-mixer wide residual BEFORE the mixer updates it!
        if (b.ffn == .moe) {
            try k.wideReadNorm(s, sc.streams.ptr, b.ffn.moe.shortcut_read_logit, b.ffn.moe.shortcut_pre_norm, sc.shortcut_normed.ptr, r, c.dim, c.num_residuals, c.norm_eps);
        }

        // Mixer pre-norm read & execution.
        try k.wideReadNorm(s, sc.streams.ptr, b.attn_conn.read_logit, b.attn_norm, sc.normed.ptr, r, c.dim, c.num_residuals, c.norm_eps);
        switch (b.mixer) {
            .gdp => |*g| try runGdp(k, s, c, g, slot, sc, b.spec.mixer_slot, r, snap_gdp),
            .dsa => |*dsa| try runDsa(d, k, s, c, dsa, slot, sc, b.spec.mixer_slot, r, pos0),
        }

        // Write mixer output into wide residual streams.
        try k.wideWrite(s, sc.streams.ptr, sc.mixer_out.ptr, 0, b.attn_conn.write_logit, b.attn_conn.ret_logit, r, c.dim, c.num_residuals, c.max_forget);

        // Optional FFN (dense or Latent Shortcut MoE).
        if (b.ffn_conn) |fc| {
            try k.wideReadNorm(s, sc.streams.ptr, fc.read_logit, b.ffn_norm, sc.normed.ptr, r, c.dim, c.num_residuals, c.norm_eps);
            switch (b.ffn) {
                .dense => |*df| {
                    try matmul(k, s, sc.normed.ptr, r, df.w1, sc.ffn_inter.ptr, sc.qmmf_part.ptr);
                    try k.clampedRelu2(s, sc.ffn_inter.ptr, sc.ffn_inter.ptr, r * c.hidden_dim, c.clamp_scale);
                    try matmul(k, s, sc.ffn_inter.ptr, r, df.w2, sc.ffn_out.ptr, sc.qmmf_part.ptr);
                    try k.wideWrite(s, sc.streams.ptr, sc.ffn_out.ptr, 0, fc.write_logit, fc.ret_logit, r, c.dim, c.num_residuals, c.max_forget);
                },
                .moe => |*moe| {
                    try runMoe(k, s, c, moe, sc, r);
                    try k.wideWrite(s, sc.streams.ptr, sc.ffn_out.ptr, sc.routed_out.ptr, fc.write_logit, fc.ret_logit, r, c.dim, c.num_residuals, c.max_forget);
                },
                .none => {},
            }
        }
    }

    // Final readout + RMSNorm -> sc.normed [r, dim].
    try k.wideReadNorm(s, sc.streams.ptr, w.wide_readout_logit, w.final_norm, sc.normed.ptr, r, c.dim, c.num_residuals, c.norm_eps);

    if (hidden_dst != 0) {
        const h_rows = if (logits_rows > 0) logits_rows else 1;
        const h_ptr = sc.normed.ptr + (r - h_rows) * c.dim * 2;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(hidden_dst, h_ptr, h_rows * c.dim * 2, s.handle), "copy trunk hidden");
    }
    if (logits_rows > 0 and logits_dst != 0) {
        const start_row = r - logits_rows;
        const h_ptr = sc.normed.ptr + start_row * c.dim * 2;
        try matmulF32(k, s, h_ptr, logits_rows, w.output, logits_dst, sc.qmmf_part.ptr);
    }
}

/// Run the 1-layer NemoChonk MTP head on tokens[0..r] + hidden_in at pos0, writing hidden_out and optional logits.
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
    const mtp = &(w.mtp orelse return error.NoDraftHead);
    const c = &w.config;
    const r = tokens.len;
    if (r == 0 or r > sc.max_rows) return error.BadBatchSize;

    try d.check(d.api.cuMemcpyHtoDAsync_v2(sc.ids.ptr, tokens.ptr, r * 4, s.handle), "upload mtp ids");
    try k.embedSingle(s, sc.ids.ptr, w.tok_embeddings, sc.mtp_e.ptr, r, c.dim);
    try k.rmsNorm(s, sc.mtp_e.ptr, mtp.norm_e, sc.mtp_e.ptr, r, c.dim, c.norm_eps);
    try k.rmsNorm(s, hidden_in, mtp.norm_h, sc.mtp_h.ptr, r, c.dim, c.norm_eps);
    try k.concat2Bf16(s, sc.mtp_e.ptr, sc.mtp_h.ptr, sc.mtp_cat.ptr, r, c.dim);
    try matmul(k, s, sc.mtp_cat.ptr, r, mtp.linear, sc.mtp_res.ptr, sc.qmmf_part.ptr);

    // Single-stream DSA + Latent Shortcut MoE (shortcut reads pre-attn residual!).
    try k.rmsNorm(s, sc.mtp_res.ptr, mtp.moe.shortcut_pre_norm, sc.shortcut_normed.ptr, r, c.dim, c.norm_eps);
    try k.rmsNorm(s, sc.mtp_res.ptr, mtp.attn_norm, sc.normed.ptr, r, c.dim, c.norm_eps);
    try runDsa(d, k, s, c, &mtp.dsa, slot, sc, c.n_dsa, r, pos0);
    if (hidden_out == 0 and logits_dst == 0) return;
    try k.rmsNormAdd(s, sc.mixer_out.ptr, sc.mtp_res.ptr, mtp.ffn_norm, sc.normed.ptr, r, c.dim, c.norm_eps);

    try runMoe(k, s, c, &mtp.moe, sc, r);
    try k.addBf16(s, sc.ffn_out.ptr, sc.routed_out.ptr, sc.ffn_out.ptr, r * c.dim);
    const dst_h = if (hidden_out != 0) hidden_out else sc.mtp_res.ptr;
    try k.rmsNormAdd(s, sc.ffn_out.ptr, sc.mtp_res.ptr, mtp.norm, dst_h, r, c.dim, c.norm_eps);

    if (logits_dst != 0) {
        const last_h = dst_h + (r - 1) * c.dim * 2;
        try matmulF32(k, s, last_h, 1, w.output, logits_dst, sc.qmmf_part.ptr);
    }
}
