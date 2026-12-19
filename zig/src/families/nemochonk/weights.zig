//! NemoChonk CUDA weight loader: GPU-packed TC MXFP4 experts, fused GDP/DSA, two-tier lm_head, optional MXFP8 GDP.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const kern = @import("kernels.zig");

const Allocator = std.mem.Allocator;
const DeviceBuffer = cuda.DeviceBuffer;
const QWeight = cuda.qmmf.Weight;

pub const WideConn = struct {
    read_logit: u64,
    write_logit: u64,
    ret_logit: u64,
};

pub const GdpWeights = struct {
    w_in: QWeight, // fused [q|k|v|gate|decay|beta, dim] = [18528, 3072]
    wo: QWeight, // [dim, gate_dim]
    conv_w: u64, // fused [conv_dim, 4] BF16 (q_conv1d | k_conv1d | v_conv1d)
    a_log: u64,
    dt_bias: u64,
    o_norm: u64,
};

pub const DsaWeights = struct {
    wqkv: QWeight, // fused [q_dim + 2*head_dim, dim] MXFP8
    wo: QWeight,
    idx_q_norm_w: u64,
    idx_q_norm_b: u64,
    idx_wq_b: QWeight,
    idx_wkw: QWeight, // fused [dsa_idx_dim + dsa_idx_heads, dim] BF16
    idx_k_norm_w: u64,
    idx_k_norm_b: u64,
};

pub const DenseFfn = struct {
    w1: QWeight,
    w2: QWeight,
};

pub const MoeFfn = struct {
    shortcut_read_logit: u64,
    shortcut_pre_norm: u64,
    gate: QWeight, // BF16 [E, dim] packed for qmmf Tensor Core FP32 router logits
    router_biases: u64, // FP32 [E]
    down_proj: QWeight,
    up_proj: QWeight,
    routed_norm: u64,
    w1_packed: u64, // [E, inter/32, latent/32, 34] uint4 (TC packed MXFP4)
    w2_packed: u64, // [E, latent/32, inter/32, 34] uint4 (TC packed MXFP4)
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
    linear: QWeight,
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
    output_mxfp8: ?QWeight = null, // fast verify rank (rescored exactly with output BF16)
    output_nvfp4: ?QWeight = null, // fast MTP draft head (1.98ms)
    gdp_mxfp8: bool = false,
    gdp_nvfp4: bool = false,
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

fn envBool(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const s = std.mem.span(raw);
    return s.len > 0 and !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "false") and !std.ascii.eqlIgnoreCase(s, "off");
}

const Stage = struct {
    d: *const cuda.Driver,
    raw: DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 },
    aux: DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 },
    tmp_c: DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 },
    tmp_s: DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 },

    fn ensure(self: *Stage, buf: *DeviceBuffer, need: usize) !u64 {
        if (buf.len >= need and buf.ptr != 0) return buf.ptr;
        if (buf.ptr != 0) buf.free();
        buf.* = try DeviceBuffer.alloc(self.d, @max(need, 256));
        return buf.ptr;
    }

    fn deinit(self: *Stage) void {
        if (self.tmp_s.ptr != 0) self.tmp_s.free();
        if (self.tmp_c.ptr != 0) self.tmp_c.free();
        if (self.aux.ptr != 0) self.aux.free();
        if (self.raw.ptr != 0) self.raw.free();
    }
};

const Loader = struct {
    gpa: Allocator,
    d: *const cuda.Driver,
    k: *const kern.Kernels,
    s: cuda.Stream,
    ck: *core.checkpoint.Checkpoint,
    w: *Weights,
    st: Stage,
    gdp_mxfp8: bool,
    gdp_nvfp4: bool,

    fn htod(l: *Loader, dst: u64, bytes: []const u8) !void {
        try l.d.check(l.d.api.cuMemcpyHtoDAsync_v2(dst, bytes.ptr, bytes.len, l.s.handle), "htod weight");
    }

    fn uploadTensor(l: *Loader, name: []const u8, dtype: core.checkpoint.DType, shape: []const usize) !u64 {
        const t = try l.ck.expect(name, dtype, shape);
        return l.w.upload(l.d, t.bytes);
    }

    fn uploadFmt(l: *Loader, comptime fmt: []const u8, args: anytype, dtype: core.checkpoint.DType, shape: []const usize) !u64 {
        var buf: [192]u8 = undefined;
        return l.uploadTensor(try std.fmt.bufPrint(&buf, fmt, args), dtype, shape);
    }

    fn packBf16Gpu(l: *Loader, raw_dev: u64, n: usize, cols: usize) !QWeight {
        const npad = cuda.mxfp8.padded(n);
        const dst = try l.w.alloc(l.d, npad * cols * 2);
        try l.k.packBf16(l.s, raw_dev, dst.ptr, n, cols);
        try l.s.synchronize();
        return cuda.modelopt.bf16Weight(dst.ptr, n, cols);
    }

    fn packMxfp8Gpu(l: *Loader, raw_dev: u64, qscale_dev: u64, n: usize, cols: usize) !QWeight {
        const npad = cuda.mxfp8.padded(n);
        const raw_c = try l.st.ensure(&l.st.tmp_c, n * cols);
        const raw_s = try l.st.ensure(&l.st.tmp_s, n * (cols / 32));
        try l.k.quantMxfp8Bf16(l.s, raw_dev, qscale_dev, raw_c, raw_s, n, cols);
        const dc = try l.w.alloc(l.d, npad * cols);
        const ds = try l.w.alloc(l.d, npad * (cols / 32));
        try l.k.packMxfp8(l.s, raw_c, raw_s, dc.ptr, ds.ptr, n, cols);
        try l.s.synchronize();
        return cuda.mxfp8.weight(dc.ptr, ds.ptr, n, cols);
    }

    fn maxAbsBf16(bytes: []const u8) f32 {
        var amax: f32 = 0.0;
        var i: usize = 0;
        while (i + 1 < bytes.len) : (i += 2) {
            const raw: u16 = @as(u16, bytes[i]) | (@as(u16, bytes[i + 1]) << 8);
            const f: f32 = @bitCast(@as(u32, raw & 0x7FFF) << 16);
            if (f > amax and std.math.isFinite(f)) amax = f;
        }
        return amax;
    }

    fn packNvfp4Gpu(l: *Loader, raw_dev: u64, n: usize, cols: usize, max_abs: f32, mse_align: bool) !QWeight {
        const npad = cuda.nvfp4.padded(n);
        const gs: f32 = if (max_abs > 0.0) @max(max_abs / (6.0 * 448.0), 1e-12) else (1.0 / 1024.0);
        const raw_c = try l.st.ensure(&l.st.tmp_c, n * (cols / 2));
        const raw_s = try l.st.ensure(&l.st.tmp_s, n * (cols / 16));
        try l.k.quantNvfp4Bf16(l.s, raw_dev, raw_c, raw_s, gs, n, cols, mse_align);
        const dw = try l.w.alloc(l.d, (npad / 64) * (cols / 64) * 512 * 4);
        const ds = try l.w.alloc(l.d, npad * (cols / 16));
        try l.k.packNvfp4(l.s, raw_c, raw_s, dw.ptr, ds.ptr, n, cols);
        try l.s.synchronize();
        return cuda.nvfp4.weight(dw.ptr, ds.ptr, gs, n, cols);
    }

    fn loadLinearOpt(l: *Loader, prefix: []const u8, n: usize, cols: usize, force_mxfp8: bool, force_nvfp4: bool) !QWeight {
        var sbuf: [192]u8 = undefined;
        const wname = try std.fmt.bufPrint(&sbuf, "{s}.weight", .{prefix});
        const wt = try l.ck.expect(wname, .bf16, &.{ n, cols });
        const raw_dev = try l.st.ensure(&l.st.raw, wt.bytes.len);
        try l.htod(raw_dev, wt.bytes);
        if (force_nvfp4) return l.packNvfp4Gpu(raw_dev, n, cols, maxAbsBf16(wt.bytes), true);

        var qbuf: [192]u8 = undefined;
        const qname = try std.fmt.bufPrint(&qbuf, "{s}.qscale_weight", .{prefix});
        if (l.ck.has(qname)) {
            const qs = try l.ck.expect(qname, .f32, &.{ n, cols / 32 });
            const qs_dev = try l.st.ensure(&l.st.aux, qs.bytes.len);
            try l.htod(qs_dev, qs.bytes);
            return l.packMxfp8Gpu(raw_dev, qs_dev, n, cols);
        }
        if (force_mxfp8) return l.packMxfp8Gpu(raw_dev, 0, n, cols);
        return l.packBf16Gpu(raw_dev, n, cols);
    }

    fn loadLinear(l: *Loader, comptime fmt: []const u8, args: anytype, n: usize, cols: usize) !QWeight {
        var buf: [192]u8 = undefined;
        return l.loadLinearOpt(try std.fmt.bufPrint(&buf, fmt, args), n, cols, false, false);
    }

    /// Fuse multiple row-major [n_i, cols] projections into one [sum(n_i), cols] QWeight on GPU.
    fn loadFused(l: *Loader, prefixes: []const []const u8, ns: []const usize, cols: usize, force_mxfp8: bool, force_nvfp4: bool) !QWeight {
        var total_n: usize = 0;
        for (ns) |ni| total_n += ni;
        const raw_dev = try l.st.ensure(&l.st.raw, total_n * cols * 2);

        var all_qscale = !force_nvfp4;
        var qbuf: [192]u8 = undefined;
        for (prefixes) |p| {
            const qn = try std.fmt.bufPrint(&qbuf, "{s}.qscale_weight", .{p});
            if (!l.ck.has(qn)) {
                all_qscale = false;
                break;
            }
        }
        const qs_dev: u64 = if (all_qscale) try l.st.ensure(&l.st.aux, total_n * (cols / 32) * 4) else 0;

        var row_off: usize = 0;
        var max_abs: f32 = 0.0;
        var wbuf: [192]u8 = undefined;
        for (prefixes, ns) |p, ni| {
            const wn = try std.fmt.bufPrint(&wbuf, "{s}.weight", .{p});
            const wt = try l.ck.expect(wn, .bf16, &.{ ni, cols });
            try l.htod(raw_dev + row_off * cols * 2, wt.bytes);
            if (force_nvfp4) max_abs = @max(max_abs, maxAbsBf16(wt.bytes));
            if (all_qscale) {
                const qn = try std.fmt.bufPrint(&qbuf, "{s}.qscale_weight", .{p});
                const qs = try l.ck.expect(qn, .f32, &.{ ni, cols / 32 });
                try l.htod(qs_dev + row_off * (cols / 32) * 4, qs.bytes);
            }
            row_off += ni;
        }
        if (force_nvfp4) return l.packNvfp4Gpu(raw_dev, total_n, cols, max_abs, true);
        if (all_qscale) return l.packMxfp8Gpu(raw_dev, qs_dev, total_n, cols);
        if (force_mxfp8) return l.packMxfp8Gpu(raw_dev, 0, total_n, cols);
        return l.packBf16Gpu(raw_dev, total_n, cols);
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
        var b0: [96]u8 = undefined;
        var b1: [96]u8 = undefined;
        var b2: [96]u8 = undefined;
        var b3: [96]u8 = undefined;
        var b4: [96]u8 = undefined;
        var b5: [96]u8 = undefined;
        var bo: [96]u8 = undefined;
        const pfxs = [_][]const u8{
            try std.fmt.bufPrint(&b0, "layers.{d}.attention.wq", .{sub}),
            try std.fmt.bufPrint(&b1, "layers.{d}.attention.wk", .{sub}),
            try std.fmt.bufPrint(&b2, "layers.{d}.attention.wv", .{sub}),
            try std.fmt.bufPrint(&b3, "layers.{d}.attention.wo_gate", .{sub}),
            try std.fmt.bufPrint(&b4, "layers.{d}.attention.w_decay", .{sub}),
            try std.fmt.bufPrint(&b5, "layers.{d}.attention.w_beta", .{sub}),
        };
        const ns = [_]usize{
            c.gdpQDim(),
            c.gdpKDim(),
            c.gdpVDim(),
            c.gdpGateDim(),
            c.gdp_v_heads,
            c.gdp_v_heads * c.gdp_householder,
        };
        const w_in = try l.loadFused(&pfxs, &ns, c.dim, l.gdp_mxfp8, l.gdp_nvfp4);
        const wo = try l.loadLinearOpt(try std.fmt.bufPrint(&bo, "layers.{d}.attention.wo", .{sub}), c.dim, c.gdpGateDim(), l.gdp_mxfp8, l.gdp_nvfp4);

        // Fuse q_conv1d | k_conv1d | v_conv1d into contiguous [conv_dim, 4] BF16.
        const conv_buf = try l.w.alloc(l.d, c.gdpConvDim() * c.gdp_conv_kernel * 2);
        var cb: [96]u8 = undefined;
        const qc = try l.ck.expect(try std.fmt.bufPrint(&cb, "layers.{d}.attention.q_conv1d.weight", .{sub}), .bf16, &.{ c.gdpQDim(), c.gdp_conv_kernel });
        const kc = try l.ck.expect(try std.fmt.bufPrint(&cb, "layers.{d}.attention.k_conv1d.weight", .{sub}), .bf16, &.{ c.gdpKDim(), c.gdp_conv_kernel });
        const vc = try l.ck.expect(try std.fmt.bufPrint(&cb, "layers.{d}.attention.v_conv1d.weight", .{sub}), .bf16, &.{ c.gdpVDim(), c.gdp_conv_kernel });
        try l.htod(conv_buf.ptr, qc.bytes);
        try l.htod(conv_buf.ptr + qc.bytes.len, kc.bytes);
        try l.htod(conv_buf.ptr + qc.bytes.len + kc.bytes.len, vc.bytes);
        try l.s.synchronize();

        return .{
            .w_in = w_in,
            .wo = wo,
            .conv_w = conv_buf.ptr,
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
        var b0: [128]u8 = undefined;
        var b1: [128]u8 = undefined;
        var b2: [128]u8 = undefined;
        const qkv_pfxs = [_][]const u8{
            try std.fmt.bufPrint(&b0, "{s}.attention.wq", .{prefix}),
            try std.fmt.bufPrint(&b1, "{s}.attention.wk", .{prefix}),
            try std.fmt.bufPrint(&b2, "{s}.attention.wv", .{prefix}),
        };
        const qkv_ns = [_]usize{ q_dim, kv_dim, kv_dim };
        const wqkv = try l.loadFused(&qkv_pfxs, &qkv_ns, c.dim, false, false);

        var bi0: [128]u8 = undefined;
        var bi1: [128]u8 = undefined;
        const idx_pfxs = [_][]const u8{
            try std.fmt.bufPrint(&bi0, "{s}.attention.indexer.wk", .{prefix}),
            try std.fmt.bufPrint(&bi1, "{s}.attention.indexer.weights_proj", .{prefix}),
        };
        const idx_ns = [_]usize{ c.dsa_idx_dim, c.dsa_idx_heads };
        const idx_wkw = try l.loadFused(&idx_pfxs, &idx_ns, c.dim, false, false);

        return .{
            .wqkv = wqkv,
            .wo = try l.loadLinear("{s}.attention.wo", .{prefix}, c.dim, q_dim),
            .idx_q_norm_w = try l.uploadFmt("{s}.attention.indexer.q_input_norm.weight", .{prefix}, .bf16, &.{c.dim}),
            .idx_q_norm_b = try l.uploadFmt("{s}.attention.indexer.q_input_norm.bias", .{prefix}, .bf16, &.{c.dim}),
            .idx_wq_b = try l.loadLinear("{s}.attention.indexer.wq_b", .{prefix}, idx_q_dim, c.dim),
            .idx_wkw = idx_wkw,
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

        const w1_packed_bytes = e_cnt * (inter / 32) * (lat / 32) * 34 * 16;
        const w2_packed_bytes = e_cnt * (lat / 32) * (inter / 32) * 34 * 16;
        const w1_p = try l.w.alloc(l.d, w1_packed_bytes);
        const w2_p = try l.w.alloc(l.d, w2_packed_bytes);

        // Stage raw W1 codes+scales on GPU and pack losslessly into TC MXFP4 blocks.
        const st_c1 = try l.st.ensure(&l.st.raw, e_cnt * w1_c_sz);
        const st_s1 = try l.st.ensure(&l.st.aux, e_cnt * w1_s_sz);
        var nb: [192]u8 = undefined;
        for (0..e_cnt) |e| {
            const t1c = try l.ck.expect(try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w1.weight", .{ prefix, e }), .u8, &.{ inter, lat / 2 });
            try l.htod(st_c1 + e * w1_c_sz, t1c.bytes);
            const t1s = try l.ck.expect(try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w1.weight_scale", .{ prefix, e }), .u8, &.{ inter, lat / 32 });
            try l.htod(st_s1 + e * w1_s_sz, t1s.bytes);
        }
        try l.k.packMoeMxfp4(l.s, st_c1, st_s1, w1_p.ptr, e_cnt, inter, lat);

        // Stage raw W2 codes+scales on GPU and pack losslessly into TC MXFP4 blocks.
        const st_c2 = try l.st.ensure(&l.st.raw, e_cnt * w2_c_sz);
        const st_s2 = try l.st.ensure(&l.st.aux, e_cnt * w2_s_sz);
        for (0..e_cnt) |e| {
            const t2c = try l.ck.expect(try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w2.weight", .{ prefix, e }), .u8, &.{ lat, inter / 2 });
            try l.htod(st_c2 + e * w2_c_sz, t2c.bytes);
            const t2s = try l.ck.expect(try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w2.weight_scale", .{ prefix, e }), .u8, &.{ lat, inter / 32 });
            try l.htod(st_s2 + e * w2_s_sz, t2s.bytes);
        }
        try l.k.packMoeMxfp4(l.s, st_c2, st_s2, w2_p.ptr, e_cnt, lat, inter);
        try l.s.synchronize();

        return .{
            .shortcut_read_logit = if (has_wide_shortcut)
                try l.uploadFmt("{s}.shortcut_moe_reader.read_logit", .{prefix}, .bf16, &.{c.num_residuals})
            else
                0,
            .shortcut_pre_norm = try l.uploadFmt("{s}.shortcut_moe_pre_norm.weight", .{prefix}, .bf16, &.{c.dim}),
            .gate = try l.loadLinear("{s}.gate", .{prefix}, e_cnt, c.dim),
            .router_biases = try l.uploadFmt("{s}.router_biases", .{prefix}, .f32, &.{e_cnt}),
            .down_proj = try l.loadLinear("{s}.routed_expert_down_proj", .{prefix}, lat, c.dim),
            .up_proj = try l.loadLinear("{s}.routed_expert_up_proj", .{prefix}, c.dim, lat),
            .routed_norm = try l.uploadFmt("{s}.routed_expert_norm.weight", .{prefix}, .bf16, &.{lat}),
            .w1_packed = w1_p.ptr,
            .w2_packed = w2_p.ptr,
            .shared_w1 = try l.loadLinear("{s}.shared_experts.w1", .{prefix}, inter * c.num_shared_experts, c.dim),
            .shared_w2 = try l.loadLinear("{s}.shared_experts.w2", .{prefix}, c.dim, inter * c.num_shared_experts),
        };
    }
};

pub fn load(gpa: Allocator, io: std.Io, d: *const cuda.Driver, k: *const kern.Kernels, s: cuda.Stream, dir: []const u8, load_mtp: bool) !Weights {
    var config = try cfg.load(gpa, io, dir);
    errdefer config.deinit(gpa);

    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();

    const gdp_nvfp4 = envBool("TF_NEMOCHONK_GDP_NVFP4");
    const gdp_mxfp8 = !gdp_nvfp4 and envBool("TF_NEMOCHONK_GDP_MXFP8");
    const disable_fast_head = envBool("TF_NEMOCHONK_EXACT_BF16_HEAD");

    var w: Weights = .{ .gpa = gpa, .config = config, .gdp_mxfp8 = gdp_mxfp8, .gdp_nvfp4 = gdp_nvfp4 };
    errdefer w.deinit();

    var l: Loader = .{
        .gpa = gpa,
        .d = d,
        .k = k,
        .s = s,
        .ck = &ck,
        .w = &w,
        .st = .{ .d = d },
        .gdp_mxfp8 = gdp_mxfp8,
        .gdp_nvfp4 = gdp_nvfp4,
    };
    defer l.st.deinit();

    w.tok_embeddings = try l.uploadTensor("tok_embeddings.weight", .bf16, &.{ config.vocab_size, config.dim });
    // Load output head + build two-tier MXFP8 verify ranker and NVFP4 MTP draft head on GPU.
    {
        const out_t = try ck.expect("output.weight", .bf16, &.{ config.vocab_size, config.dim });
        const raw_dev = try l.st.ensure(&l.st.raw, out_t.bytes.len);
        try l.htod(raw_dev, out_t.bytes);
        w.output = try l.packBf16Gpu(raw_dev, config.vocab_size, config.dim);
        if (!disable_fast_head and config.vocab_size >= 16384) {
            w.output_mxfp8 = try l.packMxfp8Gpu(raw_dev, 0, config.vocab_size, config.dim);
            if (load_mtp and config.has_mtp) {
                w.output_nvfp4 = try l.packNvfp4Gpu(raw_dev, config.vocab_size, config.dim, 0.0, false);
            }
        }
    }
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

    if (load_mtp and config.has_mtp) {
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

    std.log.info("nemochonk: loaded {d} blocks ({d} GDP{s}, {d} DSA, {d} MoE, {d} dense){s}{s} in {d:.2} GiB", .{
        w.blocks.len,
        config.n_gdp,
        if (gdp_nvfp4) " nvfp4(mse)" else if (gdp_mxfp8) " mxfp8" else " bf16",
        config.n_dsa,
        config.n_moe,
        config.n_dense,
        if (w.mtp != null) " + MTP" else "",
        if (w.output_mxfp8 != null) " + fast-head" else "",
        @as(f64, @floatFromInt(w.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
    });
    return w;
}
