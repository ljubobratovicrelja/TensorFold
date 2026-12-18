//! NemoChonk (Mistral Large 5) CUDA weight loader: MXFP4 experts, MXFP8 qscale_weight projections, BF16 GDP/norms, MTP.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg = @import("config.zig");

const Allocator = std.mem.Allocator;
const DeviceBuffer = cuda.DeviceBuffer;
const QWeight = cuda.qmmf.Weight;

pub const WideConn = struct {
    read_logit: u64,
    write_logit: u64,
    ret_logit: u64,
};

pub const GdpWeights = struct {
    wq: QWeight,
    wk: QWeight,
    wv: QWeight,
    wo_gate: QWeight,
    w_decay: QWeight,
    w_beta: QWeight,
    wo: QWeight,
    q_conv1d: u64,
    k_conv1d: u64,
    v_conv1d: u64,
    a_log: u64,
    dt_bias: u64,
    o_norm: u64,
};

pub const DsaWeights = struct {
    wq: QWeight,
    wk: QWeight,
    wv: QWeight,
    wo: QWeight,
    idx_q_norm_w: u64,
    idx_q_norm_b: u64,
    idx_wq_b: QWeight,
    idx_wk: QWeight,
    idx_w_proj: QWeight,
    idx_k_norm_w: u64,
    idx_k_norm_b: u64,
};

pub const DenseFfn = struct {
    w1: QWeight,
    w2: QWeight,
};

pub const MoeFfn = struct {
    shortcut_read_logit: u64, // 0 on MTP (single residual stream)
    shortcut_pre_norm: u64,
    gate_bf16: u64, // raw BF16 [E, dim] for dense_rows FP32 logits
    router_biases: u64, // FP32 [E]
    down_proj: QWeight, // [latent, dim]
    up_proj: QWeight, // [dim, latent]
    routed_norm: u64, // BF16 [latent]
    w1_codes: u64, // [E, inter, latent/2] U8
    w1_scales: u64, // [E, inter, latent/32] U8
    w2_codes: u64, // [E, latent, inter/2] U8
    w2_scales: u64, // [E, latent, inter/32] U8
    shared_w1: QWeight,
    shared_w2: QWeight,
};

pub const BlockWeights = struct {
    spec: cfg.BlockSpec,
    attn_norm: u64,
    attn_conn: WideConn,
    mixer: union(enum) { gdp: GdpWeights, dsa: DsaWeights },
    ffn_norm: u64 = 0,
    ffn_conn: ?WideConn = null,
    ffn: union(enum) { none: void, dense: DenseFfn, moe: MoeFfn } = .none,
};

pub const MtpWeights = struct {
    norm_e: u64,
    norm_h: u64,
    linear: QWeight, // [dim, 2*dim]
    attn_norm: u64,
    dsa: DsaWeights,
    ffn_norm: u64,
    moe: MoeFfn,
    norm: u64,
};

pub const Weights = struct {
    gpa: Allocator,
    config: cfg.Config,
    tok_embeddings: u64 = 0,
    output: QWeight = undefined,
    wide_readout_logit: u64 = 0,
    final_norm: u64 = 0,
    blocks: []BlockWeights = &.{},
    mtp: ?MtpWeights = null,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    total_bytes: u64 = 0,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        if (w.blocks.len > 0) w.gpa.free(w.blocks);
        w.config.deinit(w.gpa);
        w.* = undefined;
    }

    fn alloc(w: *Weights, d: *const cuda.Driver, bytes: usize) !DeviceBuffer {
        const b = try DeviceBuffer.alloc(d, @max(bytes, 256));
        errdefer {
            var x = b;
            x.free();
        }
        try w.buffers.append(w.gpa, b);
        w.total_bytes += b.len;
        return b;
    }

    fn upload(w: *Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        const b = try DeviceBuffer.fromHost(d, bytes);
        errdefer {
            var x = b;
            x.free();
        }
        try w.buffers.append(w.gpa, b);
        w.total_bytes += b.len;
        return b.ptr;
    }
};

/// Convert BF16 bits to float32.
fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Convert float32 to E4M3 FP8 byte (RTNE, saturating at +-448.0).
fn f32ToE4m3(x: f32) u8 {
    if (std.math.isNan(x)) return 0x7F;
    const sign: u8 = if (std.math.signbit(x)) 0x80 else 0;
    const a = @abs(x);
    if (a >= 448.0) return sign | 0x7E;
    if (a < 0.0009765625) return sign; // < 2^-10 (half of min subnormal 2^-9)
    // Subnormal E4M3: exp_bits = 0, value = m * 2^-9 (m in 1..7)
    if (a < 0.015625) { // < 2^-6
        const scaled = a * 512.0; // a / 2^-9
        const floor_f = @floor(scaled);
        const frac = scaled - floor_f;
        var m: u32 = @intFromFloat(floor_f);
        if (frac > 0.5 or (frac == 0.5 and (m & 1) == 1)) m += 1;
        if (m >= 8) return sign | 0x08; // rounds up to smallest normal (exp=1, m=0)
        return sign | @as(u8, @intCast(m));
    }
    // Normal E4M3: bias = 7, value = (1 + m/8) * 2^(e - 7)
    const bits: u32 = @bitCast(a);
    const f_exp: i32 = @as(i32, @intCast((bits >> 23) & 0xFF)) - 127;
    const f_mant: u32 = bits & 0x7FFFFF;
    const top3: u32 = f_mant >> 20;
    const rem: u32 = f_mant & 0xFFFFF;
    var m: u32 = top3;
    if (rem > 0x80000 or (rem == 0x80000 and (m & 1) == 1)) m += 1;
    var e: i32 = f_exp + 7;
    if (m >= 8) {
        m = 0;
        e += 1;
    }
    if (e >= 15 and m >= 7) return sign | 0x7E; // 448.0 max finite (0x7F is NaN)
    if (e > 15) return sign | 0x7E;
    return sign | @as(u8, @intCast((@as(u32, @intCast(e)) << 3) | m));
}

/// Convert power-of-two FP32 scale to UE8M0 byte exponent.
fn f32ScaleToUe8m0(scale: f32) u8 {
    const bits: u32 = @bitCast(scale);
    return @intCast((bits >> 23) & 0xFF);
}

const Loader = struct {
    gpa: Allocator,
    d: *const cuda.Driver,
    ck: *core.checkpoint.Checkpoint,
    w: *Weights,

    fn uploadTensor(l: *Loader, name: []const u8, dtype: core.checkpoint.DType, shape: []const usize) !u64 {
        const t = try l.ck.expect(name, dtype, shape);
        return l.w.upload(l.d, t.bytes);
    }

    fn uploadFmt(l: *Loader, comptime fmt: []const u8, args: anytype, dtype: core.checkpoint.DType, shape: []const usize) !u64 {
        var buf: [192]u8 = undefined;
        return l.uploadTensor(try std.fmt.bufPrint(&buf, fmt, args), dtype, shape);
    }

    /// Load a BF16 [n, k] projection into qmmf: if `<prefix>.qscale_weight` exists, quantize losslessly to MXFP8.
    fn loadLinear(l: *Loader, comptime fmt: []const u8, args: anytype, n: usize, k: usize) !QWeight {
        var wbuf: [192]u8 = undefined;
        var sbuf: [192]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&wbuf, fmt, args);
        const wname = try std.fmt.bufPrint(&sbuf, "{s}.weight", .{prefix});
        const wt = try l.ck.expect(wname, .bf16, &.{ n, k });

        var qname_buf: [192]u8 = undefined;
        const qname = try std.fmt.bufPrint(&qname_buf, "{s}.qscale_weight", .{prefix});
        if (l.ck.has(qname)) {
            const st = try l.ck.expect(qname, .f32, &.{ n, k / 32 });
            return l.packMxfp8FromBf16(wt.bytes, st.bytes, n, k);
        }
        return l.packBf16(wt.bytes, n, k);
    }

    fn packBf16(l: *Loader, raw_bytes: []const u8, n: usize, k: usize) !QWeight {
        const npad = cuda.mxfp8.padded(n);
        const tiles = try l.gpa.alloc(u16, npad * k);
        defer l.gpa.free(tiles);
        const src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw_bytes));
        cuda.qmmf.packBf16(tiles, src, n, k);
        const dev = try l.w.upload(l.d, std.mem.sliceAsBytes(tiles));
        return cuda.modelopt.bf16Weight(dev, n, k);
    }

    fn packMxfp8FromBf16(l: *Loader, bf16_bytes: []const u8, scale_bytes: []const u8, n: usize, k: usize) !QWeight {
        const kg = k / 32;
        const codes = try l.gpa.alloc(u8, n * k);
        defer l.gpa.free(codes);
        const scales = try l.gpa.alloc(u8, n * kg);
        defer l.gpa.free(scales);

        const src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, bf16_bytes));
        const sc: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, scale_bytes));

        for (0..n) |row| {
            for (0..kg) |g| {
                const s = sc[row * kg + g];
                scales[row * kg + g] = f32ScaleToUe8m0(s);
                const inv_s: f32 = if (s != 0.0) 1.0 / s else 0.0;
                const base = row * k + g * 32;
                for (0..32) |j| {
                    codes[base + j] = f32ToE4m3(bf16ToF32(src[base + j]) * inv_s);
                }
            }
        }
        const npad = cuda.mxfp8.padded(n);
        const pc = try l.gpa.alloc(u8, npad * k);
        defer l.gpa.free(pc);
        cuda.mxfp8.packCodes(pc, codes, n, k);
        const ps = try l.gpa.alloc(u8, npad * kg);
        defer l.gpa.free(ps);
        cuda.mxfp8.packScales(ps, scales, n, k);
        const dc = try l.w.upload(l.d, pc);
        const ds = try l.w.upload(l.d, ps);
        return cuda.mxfp8.weight(dc, ds, n, k);
    }

    fn loadWideConn(l: *Loader, sub: usize, kind: []const u8) !WideConn {
        const s = l.w.config.num_residuals;
        return .{
            .read_logit = try l.uploadFmt("layers.{d}.{s}_connection.reader.read_logit", .{ sub, kind }, .bf16, &.{s}),
            .write_logit = try l.uploadFmt("layers.{d}.{s}_connection.writer.write_logit", .{ sub, kind }, .bf16, &.{s}),
            .ret_logit = try l.uploadFmt("layers.{d}.{s}_connection.writer.discount.retention_logit", .{ sub, kind }, .bf16, &.{s}),
        };
    }

    fn loadGdp(l: *Loader, sub: usize) !GdpWeights {
        const c = &l.w.config;
        return .{
            .wq = try l.loadLinear("layers.{d}.attention.wq", .{sub}, c.gdpQDim(), c.dim),
            .wk = try l.loadLinear("layers.{d}.attention.wk", .{sub}, c.gdpKDim(), c.dim),
            .wv = try l.loadLinear("layers.{d}.attention.wv", .{sub}, c.gdpVDim(), c.dim),
            .wo_gate = try l.loadLinear("layers.{d}.attention.wo_gate", .{sub}, c.gdpGateDim(), c.dim),
            .w_decay = try l.loadLinear("layers.{d}.attention.w_decay", .{sub}, c.gdp_v_heads, c.dim),
            .w_beta = try l.loadLinear("layers.{d}.attention.w_beta", .{sub}, c.gdp_v_heads * c.gdp_householder, c.dim),
            .wo = try l.loadLinear("layers.{d}.attention.wo", .{sub}, c.dim, c.gdpGateDim()),
            .q_conv1d = try l.uploadFmt("layers.{d}.attention.q_conv1d.weight", .{sub}, .bf16, &.{ c.gdpQDim(), c.gdp_conv_kernel }),
            .k_conv1d = try l.uploadFmt("layers.{d}.attention.k_conv1d.weight", .{sub}, .bf16, &.{ c.gdpKDim(), c.gdp_conv_kernel }),
            .v_conv1d = try l.uploadFmt("layers.{d}.attention.v_conv1d.weight", .{sub}, .bf16, &.{ c.gdpVDim(), c.gdp_conv_kernel }),
            .a_log = try l.uploadFmt("layers.{d}.attention.decay.A_log", .{sub}, .bf16, &.{c.gdp_v_heads}),
            .dt_bias = try l.uploadFmt("layers.{d}.attention.decay.dt_bias", .{sub}, .bf16, &.{c.gdp_v_heads}),
            .o_norm = try l.uploadFmt("layers.{d}.attention.o_norm.weight", .{sub}, .bf16, &.{c.gdpGateDim()}),
        };
    }

    fn loadDsa(l: *Loader, prefix: []const u8) !DsaWeights {
        const c = &l.w.config;
        const q_dim = c.n_heads * c.head_dim;
        const kv_dim = c.n_kv_heads * c.head_dim;
        const idx_q_dim = c.dsa_idx_heads * c.dsa_idx_dim;
        return .{
            .wq = try l.loadLinear("{s}.attention.wq", .{prefix}, q_dim, c.dim),
            .wk = try l.loadLinear("{s}.attention.wk", .{prefix}, kv_dim, c.dim),
            .wv = try l.loadLinear("{s}.attention.wv", .{prefix}, kv_dim, c.dim),
            .wo = try l.loadLinear("{s}.attention.wo", .{prefix}, c.dim, q_dim),
            .idx_q_norm_w = try l.uploadFmt("{s}.attention.indexer.q_input_norm.weight", .{prefix}, .bf16, &.{c.dim}),
            .idx_q_norm_b = try l.uploadFmt("{s}.attention.indexer.q_input_norm.bias", .{prefix}, .bf16, &.{c.dim}),
            .idx_wq_b = try l.loadLinear("{s}.attention.indexer.wq_b", .{prefix}, idx_q_dim, c.dim),
            .idx_wk = try l.loadLinear("{s}.attention.indexer.wk", .{prefix}, c.dsa_idx_dim, c.dim),
            .idx_w_proj = try l.loadLinear("{s}.attention.indexer.weights_proj", .{prefix}, c.dsa_idx_heads, c.dim),
            .idx_k_norm_w = try l.uploadFmt("{s}.attention.indexer.k_norm.weight", .{prefix}, .bf16, &.{c.dsa_idx_dim}),
            .idx_k_norm_b = try l.uploadFmt("{s}.attention.indexer.k_norm.bias", .{prefix}, .bf16, &.{c.dsa_idx_dim}),
        };
    }

    fn loadMoe(l: *Loader, prefix: []const u8, has_wide_shortcut: bool) !MoeFfn {
        const c = &l.w.config;
        const e_cnt = c.num_experts;
        const inter = c.expert_hidden_dim;
        const lat = c.expert_latent_dim;
        const w1_c_sz = inter * (lat / 2);
        const w1_s_sz = inter * (lat / 32);
        const w2_c_sz = lat * (inter / 2);
        const w2_s_sz = lat * (inter / 32);

        const w1_c_buf = try l.w.alloc(l.d, e_cnt * w1_c_sz);
        const w1_s_buf = try l.w.alloc(l.d, e_cnt * w1_s_sz);
        const w2_c_buf = try l.w.alloc(l.d, e_cnt * w2_c_sz);
        const w2_s_buf = try l.w.alloc(l.d, e_cnt * w2_s_sz);

        var st = try cuda.Stream.init(l.d, false);
        defer st.deinit();
        var nb: [192]u8 = undefined;
        for (0..e_cnt) |e| {
            const t1c = try l.ck.expect(try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w1.weight", .{ prefix, e }), .u8, &.{ inter, lat / 2 });
            try l.d.check(l.d.api.cuMemcpyHtoDAsync_v2(w1_c_buf.ptr + e * w1_c_sz, t1c.bytes.ptr, t1c.bytes.len, st.handle), "upload w1.weight");
            const t1s = try l.ck.expect(try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w1.weight_scale", .{ prefix, e }), .u8, &.{ inter, lat / 32 });
            try l.d.check(l.d.api.cuMemcpyHtoDAsync_v2(w1_s_buf.ptr + e * w1_s_sz, t1s.bytes.ptr, t1s.bytes.len, st.handle), "upload w1.weight_scale");
            const t2c = try l.ck.expect(try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w2.weight", .{ prefix, e }), .u8, &.{ lat, inter / 2 });
            try l.d.check(l.d.api.cuMemcpyHtoDAsync_v2(w2_c_buf.ptr + e * w2_c_sz, t2c.bytes.ptr, t2c.bytes.len, st.handle), "upload w2.weight");
            const t2s = try l.ck.expect(try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w2.weight_scale", .{ prefix, e }), .u8, &.{ lat, inter / 32 });
            try l.d.check(l.d.api.cuMemcpyHtoDAsync_v2(w2_s_buf.ptr + e * w2_s_sz, t2s.bytes.ptr, t2s.bytes.len, st.handle), "upload w2.weight_scale");
        }
        try st.synchronize();

        return .{
            .shortcut_read_logit = if (has_wide_shortcut)
                try l.uploadFmt("{s}.shortcut_moe_reader.read_logit", .{prefix}, .bf16, &.{c.num_residuals})
            else
                0,
            .shortcut_pre_norm = try l.uploadFmt("{s}.shortcut_moe_pre_norm.weight", .{prefix}, .bf16, &.{c.dim}),
            .gate_bf16 = try l.uploadFmt("{s}.gate.weight", .{prefix}, .bf16, &.{ e_cnt, c.dim }),
            .router_biases = try l.uploadFmt("{s}.router_biases", .{prefix}, .f32, &.{e_cnt}),
            .down_proj = try l.loadLinear("{s}.routed_expert_down_proj", .{prefix}, lat, c.dim),
            .up_proj = try l.loadLinear("{s}.routed_expert_up_proj", .{prefix}, c.dim, lat),
            .routed_norm = try l.uploadFmt("{s}.routed_expert_norm.weight", .{prefix}, .bf16, &.{lat}),
            .w1_codes = w1_c_buf.ptr,
            .w1_scales = w1_s_buf.ptr,
            .w2_codes = w2_c_buf.ptr,
            .w2_scales = w2_s_buf.ptr,
            .shared_w1 = try l.loadLinear("{s}.shared_experts.w1", .{prefix}, inter * c.num_shared_experts, c.dim),
            .shared_w2 = try l.loadLinear("{s}.shared_experts.w2", .{prefix}, c.dim, inter * c.num_shared_experts),
        };
    }
};

pub fn load(gpa: Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, load_mtp: bool) !Weights {
    var config = try cfg.load(gpa, io, dir);
    errdefer config.deinit(gpa);

    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();

    var w: Weights = .{ .gpa = gpa, .config = config };
    errdefer w.deinit();

    var l: Loader = .{ .gpa = gpa, .d = d, .ck = &ck, .w = &w };

    w.tok_embeddings = try l.uploadTensor("tok_embeddings.weight", .bf16, &.{ config.vocab_size, config.dim });
    w.output = try l.loadLinear("output", .{}, config.vocab_size, config.dim);
    w.wide_readout_logit = try l.uploadTensor("wide_residual_readout.read_logit", .bf16, &.{config.num_residuals});
    w.final_norm = try l.uploadTensor("norm.weight", .bf16, &.{config.dim});

    w.blocks = try gpa.alloc(BlockWeights, config.blocks.len);
    for (config.blocks, w.blocks) |spec, *bw| {
        var pbuf: [64]u8 = undefined;
        const m_pfx = try std.fmt.bufPrint(&pbuf, "layers.{d}", .{spec.mixer_sublayer});
        bw.* = .{
            .spec = spec,
            .attn_norm = try l.uploadFmt("{s}.attention_norm.weight", .{m_pfx}, .bf16, &.{config.dim}),
            .attn_conn = try l.loadWideConn(spec.mixer_sublayer, "attention"),
            .mixer = switch (spec.mixer) {
                .gdp => .{ .gdp = try l.loadGdp(spec.mixer_sublayer) },
                .dsa => .{ .dsa = try l.loadDsa(m_pfx) },
            },
        };
        if (spec.ffn_sublayer) |fsub| {
            // In Megatron shortcut-MoE checkpoints, MoE weights share the mixer's layer index; dense FFNs use fsub.
            const key_sub = if (spec.ffn == .moe) spec.mixer_sublayer else fsub;
            var fbuf: [64]u8 = undefined;
            const f_pfx = try std.fmt.bufPrint(&fbuf, "layers.{d}", .{key_sub});
            bw.ffn_norm = try l.uploadFmt("{s}.ffn_norm.weight", .{f_pfx}, .bf16, &.{config.dim});
            bw.ffn_conn = try l.loadWideConn(key_sub, "ffn");
            bw.ffn = switch (spec.ffn) {
                .dense => .{ .dense = .{
                    .w1 = try l.loadLinear("{s}.ffn.ffn.w1", .{f_pfx}, config.hidden_dim, config.dim),
                    .w2 = try l.loadLinear("{s}.ffn.ffn.w2", .{f_pfx}, config.dim, config.hidden_dim),
                } },
                .moe => .{ .moe = try l.loadMoe(f_pfx, true) },
                .none => .none,
            };
        }
    }

    if (load_mtp and config.has_mtp and ck.has("mtp_linear.weight")) {
        w.mtp = .{
            .norm_e = try l.uploadTensor("mtp_norm_e.weight", .bf16, &.{config.dim}),
            .norm_h = try l.uploadTensor("mtp_norm_h.weight", .bf16, &.{config.dim}),
            .linear = try l.loadLinear("mtp_linear", .{}, config.dim, 2 * config.dim),
            .attn_norm = try l.uploadTensor("mtp_layers.0.attention_norm.weight", .bf16, &.{config.dim}),
            .dsa = try l.loadDsa("mtp_layers.0"),
            .ffn_norm = try l.uploadTensor("mtp_layers.0.ffn_norm.weight", .bf16, &.{config.dim}),
            .moe = try l.loadMoe("mtp_layers.0", false),
            .norm = try l.uploadTensor("mtp_norm.weight", .bf16, &.{config.dim}),
        };
    }

    std.log.info("nemochonk: loaded {d} blocks ({d} GDP, {d} DSA, {d} MoE, {d} dense){s} — {d:.2} GiB on GPU", .{
        config.blocks.len,
        config.n_gdp,
        config.n_dsa,
        config.n_moe,
        config.n_dense,
        if (w.mtp != null) " + MTP" else "",
        @as(f64, @floatFromInt(w.total_bytes)) / (1 << 30),
    });
    return w;
}

test "f32ToE4m3 matches exact finite E4M3 boundaries and subnormals" {
    const t = std.testing;
    try t.expectEqual(@as(u8, 0x00), f32ToE4m3(0.0));
    try t.expectEqual(@as(u8, 0x38), f32ToE4m3(1.0)); // exp=7 (0111), m=0 -> 0x38
    try t.expectEqual(@as(u8, 0xB8), f32ToE4m3(-1.0));
    try t.expectEqual(@as(u8, 0x7E), f32ToE4m3(500.0)); // saturates at 448.0
    try t.expectEqual(@as(u8, 0xFE), f32ToE4m3(-500.0));
    try t.expectEqual(@as(u8, 127), f32ScaleToUe8m0(1.0));
    try t.expectEqual(@as(u8, 128), f32ScaleToUe8m0(2.0));
}
