//! NemoChonk (Mistral Large 5) params.json parser, 72-sublayer -> 40-block mapper, and geometry checks.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const MixerKind = enum { gdp, dsa };
pub const FfnKind = enum { none, dense, moe };

pub const BlockSpec = struct {
    block_idx: usize,
    mixer_sublayer: usize,
    ffn_sublayer: ?usize,
    mixer: MixerKind,
    ffn: FfnKind,
    /// Index among GDP layers (0..n_gdp-1) or DSA layers (0..n_dsa-1).
    mixer_slot: usize,
};

pub const Config = struct {
    dim: usize = 3072,
    n_sublayers: usize = 72,
    head_dim: usize = 256,
    hidden_dim: usize = 12288,
    n_heads: usize = 16,
    n_kv_heads: usize = 1,
    norm_eps: f32 = 1e-5,
    vocab_size: usize = 262144,
    max_position_embeddings: usize = 1048576,
    clamp_scale: f32 = 16.0,

    // Wide residual (3 streams)
    num_residuals: usize = 3,
    max_forget: f32 = 0.1,

    // GDP linear attention
    gdp_qk_heads: usize = 24,
    gdp_v_heads: usize = 24,
    gdp_qk_dim: usize = 128,
    gdp_v_dim: usize = 64,
    gdp_conv_kernel: usize = 4,
    gdp_householder: usize = 3,

    // DSA sparse attention
    dsa_topk: usize = 2048,
    dsa_idx_heads: usize = 4,
    dsa_idx_dim: usize = 128,
    dsa_norm_eps: f32 = 1e-6,

    // Latent shortcut MoE (MXFP4 routed experts)
    num_experts: usize = 512,
    top_k: usize = 10,
    routed_scale: f32 = 3.16,
    expert_hidden_dim: usize = 4096,
    expert_latent_dim: usize = 768,
    num_shared_experts: usize = 1,

    // MTP speculative head
    has_mtp: bool = false,
    mtp_depth: usize = 3,
    mtp_is_moe: bool = true,
    mtp_shortcut_moe: bool = true,

    // Vision tower declared in params.json (refused until implemented)
    has_vision: bool = false,

    // Parsed block structure
    blocks: []BlockSpec = &.{},
    n_gdp: usize = 0,
    n_dsa: usize = 0,
    n_moe: usize = 0,
    n_dense: usize = 0,

    pub fn deinit(c: *Config, gpa: Allocator) void {
        if (c.blocks.len > 0) gpa.free(c.blocks);
        c.blocks = &.{};
    }

    pub fn gdpQDim(c: *const Config) usize {
        return c.gdp_qk_heads * c.gdp_qk_dim;
    }
    pub fn gdpKDim(c: *const Config) usize {
        return c.gdp_qk_heads * c.gdp_householder * c.gdp_qk_dim;
    }
    pub fn gdpVDim(c: *const Config) usize {
        return c.gdp_v_heads * c.gdp_householder * c.gdp_v_dim;
    }
    pub fn gdpGateDim(c: *const Config) usize {
        return c.gdp_v_heads * c.gdp_v_dim;
    }
    pub fn gdpConvDim(c: *const Config) usize {
        return c.gdpQDim() + c.gdpKDim() + c.gdpVDim();
    }
};

fn intField(obj: std.json.ObjectMap, key: []const u8) !usize {
    const v = obj.get(key) orelse return error.UnsupportedNemoChonkConfig;
    if (v != .integer or v.integer <= 0) return error.UnsupportedNemoChonkConfig;
    return @intCast(v.integer);
}

fn floatField(obj: std.json.ObjectMap, key: []const u8, fallback: f32) f32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => fallback,
    };
}

pub fn load(gpa: Allocator, io: std.Io, dir: []const u8) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "params.json" });
    defer gpa.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(4 << 20)) catch return error.MissingParamsJson;
    defer gpa.free(bytes);
    return parse(gpa, bytes);
}

pub fn parse(gpa: Allocator, bytes: []const u8) !Config {
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.UnsupportedNemoChonkConfig;
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnsupportedNemoChonkConfig;
    const root = parsed.value.object;

    var c: Config = .{};
    c.dim = try intField(root, "dim");
    c.n_sublayers = try intField(root, "n_layers");
    c.head_dim = try intField(root, "head_dim");
    c.hidden_dim = try intField(root, "hidden_dim");
    c.n_heads = try intField(root, "n_heads");
    c.n_kv_heads = try intField(root, "n_kv_heads");
    c.vocab_size = try intField(root, "vocab_size");
    c.max_position_embeddings = intField(root, "max_position_embeddings") catch 1048576;
    c.norm_eps = floatField(root, "norm_eps", 1e-5);
    c.clamp_scale = floatField(root, "squared_relu_tanh_clamp_scale", 16.0);

    // Validate GDP
    const gdp_v = root.get("gdp") orelse return error.UnsupportedNemoChonkConfig;
    if (gdp_v != .object) return error.UnsupportedNemoChonkConfig;
    const gdp = gdp_v.object;
    c.gdp_qk_heads = try intField(gdp, "n_qk_heads");
    c.gdp_v_heads = try intField(gdp, "n_v_heads");
    c.gdp_qk_dim = try intField(gdp, "qk_head_dim");
    c.gdp_v_dim = try intField(gdp, "v_head_dim");
    c.gdp_conv_kernel = try intField(gdp, "conv_kernel_size");
    c.gdp_householder = try intField(gdp, "num_householder");

    // Validate DSA
    const dsa_v = root.get("dsa") orelse return error.UnsupportedNemoChonkConfig;
    if (dsa_v != .object) return error.UnsupportedNemoChonkConfig;
    const dsa = dsa_v.object;
    c.dsa_topk = try intField(dsa, "topk");
    c.dsa_idx_heads = try intField(dsa, "n_heads");
    c.dsa_idx_dim = try intField(dsa, "head_dim");
    c.dsa_norm_eps = floatField(dsa, "norm_eps", 1e-6);

    // Validate MoE
    const moe_v = root.get("moe") orelse return error.UnsupportedNemoChonkConfig;
    if (moe_v != .object) return error.UnsupportedNemoChonkConfig;
    const moe = moe_v.object;
    c.num_experts = try intField(moe, "num_experts");
    c.top_k = try intField(moe, "num_experts_per_tok");
    c.routed_scale = floatField(moe, "routed_scale", 3.16);
    c.expert_hidden_dim = try intField(moe, "expert_hidden_dim");
    c.expert_latent_dim = try intField(moe, "expert_latent_dim");
    c.num_shared_experts = intField(moe, "num_shared_experts") catch 1;

    // Validate wide residual
    if (root.get("residual")) |res_v| if (res_v == .object) {
        if (res_v.object.get("wide_residual")) |wr_v| if (wr_v == .object) {
            c.num_residuals = intField(wr_v.object, "num_residuals") catch 3;
            if (wr_v.object.get("retention")) |ret_v| if (ret_v == .object) {
                c.max_forget = floatField(ret_v.object, "max_forget", 0.1);
            };
        };
    };

    // MTP
    if (root.get("mtp")) |mtp_v| if (mtp_v == .object) {
        c.has_mtp = true;
        c.mtp_depth = intField(mtp_v.object, "depth") catch 3;
        if (mtp_v.object.get("is_moe")) |im| if (im == .bool) {
            c.mtp_is_moe = im.bool;
        };
        if (mtp_v.object.get("shortcut_moe")) |sm| if (sm == .bool) {
            c.mtp_shortcut_moe = sm.bool;
        };
    };

    c.has_vision = root.get("vision_encoder") != null and root.get("vision_encoder").? == .object;

    // Geometry invariants required by our SM 12.1 kernels.
    if (c.dim % 64 != 0 or c.head_dim != 256 or c.n_kv_heads != 1) return error.UnsupportedNemoChonkGeometry;
    if (c.gdp_qk_dim != 128 or c.gdp_v_dim != 64 or c.gdp_conv_kernel != 4) return error.UnsupportedNemoChonkGeometry;
    if (c.gdp_qk_heads != c.gdp_v_heads) return error.UnsupportedNemoChonkGeometry;
    if (c.dsa_idx_dim != 128 or c.dsa_idx_heads != 4) return error.UnsupportedNemoChonkGeometry;
    if (c.expert_latent_dim % 64 != 0 or c.expert_hidden_dim % 64 != 0) return error.UnsupportedNemoChonkGeometry;
    if (c.num_experts > 1024 or c.top_k > 32) return error.UnsupportedNemoChonkGeometry;

    // Parse hybrid_layer_pattern.
    const pat_v = root.get("hybrid_layer_pattern") orelse return error.UnsupportedNemoChonkConfig;
    if (pat_v != .string or pat_v.string.len != c.n_sublayers) return error.UnsupportedNemoChonkConfig;
    var blocks: std.ArrayList(BlockSpec) = .empty;
    errdefer blocks.deinit(gpa);
    for (pat_v.string, 0..) |ch, idx| {
        switch (ch) {
            'M', '*' => {
                const is_gdp = ch == 'M';
                const slot = if (is_gdp) c.n_gdp else c.n_dsa;
                if (is_gdp) c.n_gdp += 1 else c.n_dsa += 1;
                try blocks.append(gpa, .{
                    .block_idx = blocks.items.len,
                    .mixer_sublayer = idx,
                    .ffn_sublayer = null,
                    .mixer = if (is_gdp) .gdp else .dsa,
                    .ffn = .none,
                    .mixer_slot = slot,
                });
            },
            '-', 'E' => {
                if (blocks.items.len == 0 or blocks.items[blocks.items.len - 1].ffn != .none)
                    return error.UnsupportedNemoChonkConfig;
                const is_moe = ch == 'E';
                if (is_moe) c.n_moe += 1 else c.n_dense += 1;
                blocks.items[blocks.items.len - 1].ffn_sublayer = idx;
                blocks.items[blocks.items.len - 1].ffn = if (is_moe) .moe else .dense;
            },
            else => return error.UnsupportedNemoChonkConfig,
        }
    }
    c.blocks = try blocks.toOwnedSlice(gpa);
    return c;
}

pub const nano_fixture =
    \\{
    \\  "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
    \\  "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
    \\  "max_position_embeddings": 1048576, "squared_relu_tanh_clamp_scale": 16.0,
    \\  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    \\  "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6},
    \\  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
    \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "expert_latent_dim": 768, "num_shared_experts": 1},
    \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    \\  "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true}
    \\}
;

test "nemochonk nano params.json parses 72 sublayers into 40 blocks (32 GDP, 8 DSA, 28 MoE, 4 dense)" {
    const t = std.testing;
    var c = try parse(t.allocator, nano_fixture);
    defer c.deinit(t.allocator);
    try t.expectEqual(@as(usize, 40), c.blocks.len);
    try t.expectEqual(@as(usize, 32), c.n_gdp);
    try t.expectEqual(@as(usize, 8), c.n_dsa);
    try t.expectEqual(@as(usize, 28), c.n_moe);
    try t.expectEqual(@as(usize, 4), c.n_dense);
    try t.expectEqual(@as(usize, 5), c.blocks[3].mixer_sublayer);
    try t.expectEqual(@as(?usize, 6), c.blocks[3].ffn_sublayer);
    try t.expectEqual(MixerKind.dsa, c.blocks[3].mixer);
    try t.expectEqual(FfnKind.moe, c.blocks[3].ffn);
    try t.expectEqual(@as(usize, 16896), c.gdpConvDim());
    try t.expect(c.has_mtp);
}
