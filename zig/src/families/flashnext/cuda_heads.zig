//! A layer's head geometry: its DeltaNet key and value heads, attention query and KV heads, and the widths they set.

const std = @import("std");
const gdn = @import("cuda_gdn.zig");
const wt = @import("cuda_prompt_wt.zig");
const config = @import("config.zig");
const shape = @import("flashnext_memory").shape;

/// Whether `--kv-cache k8v4` (asymmetric fp8 keys + packed int4 values) is active for the served engine.
pub var kv4v_active: bool = false;
/// Whether `--kv-cache k16v8` (asymmetric bf16 keys + fp8 values) is active for the served engine.
pub var kv16k_active: bool = false;

pub const Heads = struct {
    nk: u32,
    nv: u32,
    q: u32,
    kv: u32,

    /// The checkpoint's whole layer: what one rank holds today, and the MTP head always. The served
    /// geometry's own counts (shape.zig), so a build serves exactly one shape.
    pub const full: Heads = .{
        .nk = @intCast(gdn.nk),
        .nv = @intCast(gdn.nv),
        .q = @intCast(wt.q_heads),
        .kv = @intCast(wt.kv_heads),
    };
    /// One rank's half under the head split: key, value and query heads halved (2:1 kept of value to key), one KV
    /// head and the queries that go with it.
    pub const half: Heads = .{
        .nk = full.nk / 2,
        .nv = full.nv / 2,
        .q = full.q / 2,
        .kv = full.kv / 2,
    };

    pub fn eql(a: Heads, b: Heads) bool {
        return a.nk == b.nk and a.nv == b.nv and a.q == b.q and a.kv == b.kv;
    }

    /// The DeltaNet conv channels: q and k of every key head, v of every value head.
    pub fn convDim(h: Heads) usize {
        return 2 * h.nk * gdn.dk + h.nv * gdn.dv;
    }

    /// A DeltaNet projection row: the conv channels, then z, b and a.
    pub fn projWidth(h: Heads) usize {
        return h.convDim() + h.nv * gdn.dv + 2 * h.nv;
    }

    /// A DeltaNet output row, the out projection's input (an attention row's q * head_dim is the same width).
    pub fn valueDim(h: Heads) usize {
        return h.nv * gdn.dv;
    }

    /// An attention projection row: each query head's q and gate, k and v of each KV head, then the whole indexer.
    pub fn projN(h: Heads) usize {
        return (2 * h.q + 2 * h.kv) * wt.head_dim + wt.index_heads * wt.index_dim + wt.index_dim;
    }

    /// Bytes of one position's keys (or values) in the bf16 attention cache.
    pub fn kvRow(h: Heads) usize {
        return h.kv * wt.head_dim * 2;
    }

    /// Bytes of one position's key rows in the fp8/k8v4/k16v8 cache: e4m3 codes (or bf16 in k16v8) + 16-byte scale trailer.
    pub fn kv8KeyRow(h: Heads) usize {
        return h.kv * ((if (kv16k_active) wt.head_dim * 2 else wt.head_dim) + 16);
    }

    /// Bytes of one position's value rows in the fp8/k8v4 cache: head_dim e4m3 codes, or head_dim/2 packed int4 codes.
    pub fn kv8ValueRow(h: Heads) usize {
        return h.kv * if (kv4v_active) (wt.head_dim / 2) else wt.head_dim;
    }

    /// One position's keys at the cache's precision: an fp8 key row carries its two scales beside the codes.
    pub fn keyRowOf(h: Heads, kv8: bool) usize {
        return if (kv8) kv8KeyRow(h) else kvRow(h);
    }

    /// One position's values at the cache's precision: an fp8 value row is codes only (its scale rides its key row).
    pub fn valueRowOf(h: Heads, kv8: bool) usize {
        return if (kv8) kv8ValueRow(h) else kvRow(h);
    }

    /// What each of `world` ranks computes of a layer the head split cuts: the whole layer at one rank, half at two.
    pub fn split(world: usize) error{UnevenHeadSplit}!Heads {
        return switch (world) {
            1 => .full,
            2 => .half,
            else => error.UnevenHeadSplit,
        };
    }
};

comptime {
    const f = Heads.full;
    std.debug.assert(f.nk == gdn.nk and f.nv == gdn.nv and f.q == wt.q_heads and f.kv == wt.kv_heads);
    std.debug.assert(f.convDim() == gdn.conv_dim and f.projWidth() == gdn.proj_width and f.valueDim() == gdn.value_dim);
    std.debug.assert(f.projN() == wt.proj_n and f.kvRow() == wt.kv_heads * wt.head_dim * 2);
    std.debug.assert(f.valueDim() == wt.out_k); // a DeltaNet row and an attention row are the same width
    // A half keeps the whole layer's ratios: value heads a key head, queries a KV head, and a query head's
    // head_dim the value width (which is what lets one projection shape serve both operators).
    for ([_]Heads{ f, Heads.half }) |h| std.debug.assert(h.q * wt.head_dim == h.valueDim() and
        h.nv * f.nk == f.nv * h.nk and h.q * f.kv == f.q * h.kv);
    // the split has a half only while every head count halves
    std.debug.assert(f.nk % 2 == 0 and f.nv % 2 == 0 and f.q % 2 == 0 and f.kv % 2 == 0);
}

/// One parsed field that is not the geometry this build serves: the config's name for it, the value it holds and
/// the value the kernels and buffers are sized with.
pub const Wrong = struct { name: []const u8, got: usize, want: usize };

/// The first parsed field that is not this build's geometry, or null. `rms_norm_eps` is the one float the kernels
/// take, so it reports its name with no counts. `indexer_budget` is not a shape: it is a serving choice, so any
/// multiple of the ratio up to the build's ceiling is admitted here and the width is resolved at open.
pub fn geometryMismatch(c: *const config.Config) ?Wrong {
    if (c.index_budget == 0 or c.index_budget % wt.index_ratio != 0 or c.index_budget / wt.index_ratio > wt.index_top_max)
        return .{ .name = "indexer_budget", .got = c.index_budget, .want = wt.index_top * wt.index_ratio };
    const wants = [_]Wrong{
        .{ .name = "hidden_size", .got = c.hidden, .want = wt.dims },
        .{ .name = "num_hidden_layers", .got = c.layers, .want = wt.layers_n },
        .{ .name = "vocab_size", .got = c.vocab, .want = wt.vocab },
        .{ .name = "num_attention_heads", .got = c.heads, .want = wt.q_heads },
        .{ .name = "num_key_value_heads", .got = c.kv_heads, .want = wt.kv_heads },
        .{ .name = "head_dim", .got = c.head_dim, .want = wt.head_dim },
        .{ .name = "num_experts", .got = c.experts, .want = wt.experts_n },
        .{ .name = "num_experts_per_tok", .got = c.topk, .want = wt.slots - 1 },
        .{ .name = "moe_intermediate_size", .got = c.expert_width, .want = wt.moe_w },
        .{ .name = "shared_expert_intermediate_size", .got = c.shared_width, .want = wt.shared_w + c.learned_neurons },
        .{ .name = "hc_count", .got = c.hc_count, .want = wt.streams },
        .{ .name = "hc_lowrank", .got = c.hc_lowrank, .want = wt.low },
        .{ .name = "linear_num_key_heads", .got = c.key_heads, .want = gdn.nk },
        .{ .name = "linear_num_value_heads", .got = c.value_heads, .want = gdn.nv },
        .{ .name = "linear_key_head_dim", .got = c.key_dim, .want = gdn.dk },
        .{ .name = "linear_value_head_dim", .got = c.value_dim, .want = gdn.dv },
        .{ .name = "linear_conv_kernel_dim", .got = c.conv, .want = gdn.taps },
        .{ .name = "indexer_n_heads", .got = c.index_heads, .want = wt.index_heads },
        .{ .name = "indexer_head_dim", .got = c.index_dim, .want = wt.index_dim },
        .{ .name = "indexer_compress_ratio", .got = c.index_ratio, .want = wt.index_ratio },
    };
    for (wants) |w| if (w.got != w.want) return w;
    if (c.eps != wt.eps) return .{ .name = "rms_norm_eps", .got = 0, .want = 0 };
    return null;
}

/// The parsed `config.json` against the comptime geometry: a checkpoint of another shape refuses here, at open,
/// naming the field — the counts below are what every buffer and launch is sized with, so one let through would
/// mis-run instead of declining.
pub fn admit(c: *const config.Config) !void {
    if (geometryMismatch(c)) |bad| {
        if (shape.forModelType(c.model_type)) |pack| {
            if (!std.mem.eql(u8, pack.build_name, shape.spec.build_name)) {
                std.log.err(
                    "flashnext: checkpoint is {s} ({s} = {d}); this binary serves {s} ({s} = {d}); rebuild with -Dflashnext-geometry={s}",
                    .{ pack.name, bad.name, bad.got, shape.spec.name, bad.name, bad.want, pack.build_name },
                );
                return error.UnsupportedCheckpoint;
            }
        }
        if (std.mem.eql(u8, bad.name, "rms_norm_eps")) {
            std.log.err("flashnext: the checkpoint's rms_norm_eps is {d}; this build serves {d}", .{ c.eps, wt.eps });
        } else if (std.mem.eql(u8, bad.name, "indexer_budget")) {
            std.log.err("flashnext: the checkpoint's indexer_budget is {d}; this build serves a multiple of {d} tokens up to {d} (--indexer-top-k)", .{ bad.got, wt.index_ratio, wt.index_top_max * wt.index_ratio });
        } else {
            std.log.err("flashnext: the checkpoint's {s} is {d}; this build serves {d}", .{ bad.name, bad.got, bad.want });
        }
        return error.UnsupportedCheckpoint;
    }
    if (shape.forModelType(c.model_type)) |pack| {
        if (!std.mem.eql(u8, pack.build_name, shape.spec.build_name)) {
            std.log.err(
                "flashnext: checkpoint model_type {s} belongs to {s}, but this binary serves {s}; rebuild with -Dflashnext-geometry={s}",
                .{ c.model_type, pack.name, shape.spec.name, pack.build_name },
            );
            return error.UnsupportedCheckpoint;
        }
    }
}

/// Published layer roles: groups of three DeltaNet layers and a full-attention one.
fn layerTypesFor(comptime groups: usize) []const u8 {
    @setEvalBranchQuota(8192);
    var s: []const u8 = "";
    for (0..groups) |_| s = s ++ "\"linear_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\", ";
    return s[0 .. s.len - 2];
}

/// Qwen4-35B-A3B's published text config, as the staged checkpoint carries it: the fields this reader reads.
const qwen4_35b_config = "{\"architectures\": [\"Qwen4MoeForConditionalGeneration\"], \"model_type\": \"qwen4_moe\", " ++
    "\"quantization\": { \"bits\": 4, \"group_size\": 64, \"mode\": \"affine\" }, \"tie_word_embeddings\": false, " ++
    "\"text_config\": { \"model_type\": \"qwen4_moe_text\", " ++
    "\"hidden_size\": 2048, \"num_attention_heads\": 16, \"num_key_value_heads\": 2, \"head_dim\": 256, " ++
    "\"num_hidden_layers\": 40, \"vocab_size\": 248320, \"rms_norm_eps\": 1e-06, " ++
    "\"linear_num_key_heads\": 16, \"linear_key_head_dim\": 128, \"linear_num_value_heads\": 32, " ++
    "\"linear_value_head_dim\": 128, \"linear_conv_kernel_dim\": 4, " ++
    "\"num_experts\": 256, \"num_experts_per_tok\": 8, \"moe_intermediate_size\": 512, " ++
    "\"shared_expert_intermediate_size\": 512, \"hc_count\": 4, \"hc_lowrank\": 256, " ++
    "\"indexer_n_heads\": 4, \"indexer_kv_heads\": 1, \"indexer_head_dim\": 128, \"indexer_budget\": 2048, " ++
    "\"indexer_compress_ratio\": 4, \"ple_embed_dim\": 2048, \"ple_conv_kernel_size\": 4, " ++
    "\"ngram_size\": 3, \"heads_per_ngram\": 8, \"ngram_vocab_size_base\": 10000000, " ++
    "\"make_ngram_vocab_size_divisible_by\": 512, \"split_ngram_parts\": 128, " ++
    "\"eos_token_id\": 248044, " ++
    "\"rope_parameters\": { \"mrope_interleaved\": true, \"mrope_section\": [11, 11, 10], " ++
    "\"partial_rotary_factor\": 0.25, \"rope_theta\": 10000000, \"rope_type\": \"default\" }, " ++
    "\"mtp\": { \"hybrid\": true, \"layer_types\": [\"full_attention\"], " ++
    "\"mtp_use_hidden_state_from_layer\": null, \"num_hidden_layers\": 1, \"rope_theta\": 10000000 }, " ++
    "\"layer_types\": [" ++ layerTypesFor(10) ++ "] } }";

/// Qwen3.8-Flash-Next's published text config, as the healed top-5 checkpoint carries it.
const flash_next_config = "{\"architectures\": [\"Qwen4ExpForConditionalGeneration\"], \"model_type\": \"qwen4_exp\", " ++
    "\"quantization\": { \"bits\": 4, \"group_size\": 32, \"mode\": \"affine\" }, \"tie_word_embeddings\": false, " ++
    "\"text_config\": { \"model_type\": \"qwen4_exp_text\", " ++
    "\"hidden_size\": 2560, \"num_attention_heads\": 24, \"num_key_value_heads\": 2, \"head_dim\": 256, " ++
    "\"num_hidden_layers\": 48, \"vocab_size\": 248320, \"rms_norm_eps\": 1e-06, " ++
    "\"linear_num_key_heads\": 16, \"linear_key_head_dim\": 128, \"linear_num_value_heads\": 48, " ++
    "\"linear_value_head_dim\": 128, \"linear_conv_kernel_dim\": 4, " ++
    "\"num_experts\": 512, \"num_experts_per_tok\": 5, \"moe_intermediate_size\": 640, " ++
    "\"shared_expert_intermediate_size\": 1280, \"hc_count\": 4, \"hc_lowrank\": 320, " ++
    "\"indexer_n_heads\": 4, \"indexer_kv_heads\": 1, \"indexer_head_dim\": 128, \"indexer_budget\": 2048, " ++
    "\"indexer_compress_ratio\": 4, \"ple_embed_dim\": 2560, \"ple_conv_kernel_size\": 4, " ++
    "\"ngram_size\": 3, \"heads_per_ngram\": 8, \"ngram_vocab_size_base\": 10000000, " ++
    "\"make_ngram_vocab_size_divisible_by\": 512, \"split_ngram_parts\": 128, " ++
    "\"eos_token_id\": 248044, " ++
    "\"rope_parameters\": { \"mrope_interleaved\": true, \"mrope_section\": [11, 11, 10], " ++
    "\"partial_rotary_factor\": 0.25, \"rope_theta\": 10000000, \"rope_type\": \"default\" }, " ++
    "\"mtp\": { \"hybrid\": true, \"layer_types\": [\"full_attention\"], " ++
    "\"mtp_use_hidden_state_from_layer\": null, \"num_hidden_layers\": 1, \"rope_theta\": 10000000 }, " ++
    "\"layer_types\": [" ++ layerTypesFor(12) ++ "] } }";

const served_config = switch (shape.served) {
    .qwen4_35b => qwen4_35b_config,
    .flash_next => flash_next_config,
};

const other_config = switch (shape.served) {
    .qwen4_35b => flash_next_config,
    .flash_next => qwen4_35b_config,
};

test "the served geometry's config is admitted, and the other geometry is refused by name" {
    var c = try config.parse(std.testing.allocator, served_config);
    defer c.deinit();
    try std.testing.expect(geometryMismatch(&c) == null);
    // the other geometry's checkpoint reaches the same refusal a real one would: hidden_size is named, nothing runs
    var d = try config.parse(std.testing.allocator, other_config);
    defer d.deinit();
    const bad = geometryMismatch(&d) orelse return error.UnexpectedlyAdmitted;
    try std.testing.expectEqualStrings("hidden_size", bad.name);
    try std.testing.expectEqual(shape.otherThan(shape.served).dims, bad.got);
    try std.testing.expectEqual(wt.dims, bad.want);
}

test "the full heads' widths are the checkpoint constants they replace" {
    const f = Heads.full;
    try std.testing.expectEqual(gdn.conv_dim, f.convDim());
    try std.testing.expectEqual(gdn.proj_width, f.projWidth());
    try std.testing.expectEqual(gdn.value_dim, f.valueDim());
    try std.testing.expectEqual(wt.proj_n, f.projN());
    try std.testing.expectEqual(wt.out_k, f.q * wt.head_dim);
    try std.testing.expectEqual(@as(usize, wt.kv_heads * wt.head_dim * 2), f.kvRow());
    try std.testing.expectEqual(@as(usize, 1024), f.kvRow());
}

test "half the heads: halves conv, DeltaNet, and attention head widths from the served geometry" {
    const h = Heads.half;
    try std.testing.expectEqual(gdn.conv_dim / 2, h.convDim());
    try std.testing.expectEqual(gdn.proj_width / 2, h.projWidth());
    try std.testing.expectEqual(gdn.value_dim / 2, h.valueDim());
    try std.testing.expectEqual((2 * (wt.q_heads / 2) + 2 * (wt.kv_heads / 2)) * wt.head_dim + (wt.index_heads + 1) * wt.index_dim, h.projN());
    try std.testing.expectEqual(@as(usize, 512), h.kvRow());
    try std.testing.expectEqual(h.q / h.kv, Heads.full.q / Heads.full.kv);
}

test "the indexer budget is a serving width: 4096 is admitted, a non-divisible or over-ceiling one is refused" {
    const six = try std.mem.replaceOwned(u8, std.testing.allocator, served_config, "\"indexer_budget\": 2048", "\"indexer_budget\": 4096");
    defer std.testing.allocator.free(six);
    var a = try config.parse(std.testing.allocator, six);
    defer a.deinit();
    try std.testing.expect(geometryMismatch(&a) == null);

    const odd = try std.mem.replaceOwned(u8, std.testing.allocator, served_config, "\"indexer_budget\": 2048", "\"indexer_budget\": 4102");
    defer std.testing.allocator.free(odd);
    // the reader itself refuses a budget the compress ratio does not divide
    try std.testing.expectError(error.InvalidFlashShape, config.parse(std.testing.allocator, odd));

    const wide = try std.mem.replaceOwned(u8, std.testing.allocator, served_config, "\"indexer_budget\": 2048", "\"indexer_budget\": 8196");
    defer std.testing.allocator.free(wide);
    var c = try config.parse(std.testing.allocator, wide);
    defer c.deinit();
    try std.testing.expectEqualStrings("indexer_budget", (geometryMismatch(&c) orelse return error.UnexpectedlyAdmitted).name);
}

test "the QSA width resolves from tokens: 4096 doubles the blocks, the default is unchanged" {
    const six = try wt.Qsa.fromBudget(4096);
    try std.testing.expectEqual(@as(usize, 1024), six.top);
    try std.testing.expectEqual(@as(usize, 4100), six.idw);
    try std.testing.expectEqual(@as(usize, 9), six.chunks);
    const served = try wt.Qsa.fromBudget(2048);
    try std.testing.expectEqual(wt.Qsa.default.top, served.top);
    try std.testing.expectEqual(wt.Qsa.default.idw, served.idw);
    try std.testing.expectEqual(wt.Qsa.default.chunks, served.chunks);
    try std.testing.expectError(error.IndexerTopKBudget, wt.Qsa.fromBudget(4098));
    try std.testing.expectError(error.IndexerTopKOutOfRange, wt.Qsa.fromBudget(8196));
}

test "one rank holds the whole layer, each of two half of it, and no other world splits" {
    try std.testing.expect((try Heads.split(1)).eql(.full));
    try std.testing.expect((try Heads.split(2)).eql(.half));
    for ([_]usize{ 0, 3, 4 }) |w| try std.testing.expectError(error.UnevenHeadSplit, Heads.split(w));
    try std.testing.expect(!Heads.half.eql(.full));
}
