//! FlashNext text dimensions and quantization declarations are checked before weight or cache allocation.
const std = @import("std");
const affine = @import("spec.zig");
const rope_config = @import("rope_config");

pub const Kind = enum { linear_attention, sparse_attention };
pub const Gate = enum { sigmoid, silu };
/// How a checkpoint quantises its matrices: MLX's affine words and tables (this engine's own format), or
/// NVIDIA ModelOpt's mixed precision — MXFP8 dense projections, NVFP4 routed experts, an FP8 n-gram table —
/// whose readers pick a tensor by its own dtype, never by an affine width.
pub const Method = enum { affine, modelopt };
pub const max_layers = 512;
pub const Mtp = struct { layers: usize = 0, kinds: [16]Kind = @splat(.sparse_attention), hybrid: bool = false, dedicated_embeddings: bool = false, source_layer: ?usize = null, rope_theta: f64 = 10_000_000 };

pub const Config = struct {
    parsed: std.json.Parsed(std.json.Value),
    text: std.json.ObjectMap,
    quant: std.json.ObjectMap,
    model_type: []const u8,
    hidden: usize,
    vocab: usize,
    layers: usize,
    kinds: [max_layers]Kind = undefined,
    eps: f32,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f64,
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    conv: usize,
    gate: Gate,
    experts: usize,
    topk: usize,
    expert_width: usize,
    shared_width: usize,
    learned_neurons: usize = 0,
    hc_count: usize,
    hc_lowrank: usize,
    index_heads: usize,
    index_kv_heads: usize,
    index_dim: usize,
    index_budget: usize,
    index_ratio: usize,
    ple: [max_layers]bool = @splat(false),
    ple_count: usize = 0,
    ple_dim: usize,
    ple_conv: usize,
    ngram: usize,
    ngram_heads: usize,
    ngram_vocab: usize,
    ngram_divisor: usize,
    ngram_shards: usize,
    seed: u64,
    mtp: Mtp,
    mrope_interleaved: bool,
    mrope_section: [3]usize,
    eos: [16]u32 = @splat(0),
    eos_count: usize = 0,
    /// Which reader owns the checkpoint's quantised tensors (`Method`). `declared` answers the affine
    /// widths of an affine pack; a ModelOpt pack's matrices are chosen by dtype by their own readers.
    method: Method = .affine,
    /// The affine width a pack declares. For ModelOpt this is the width its MXFP8 dense projections store —
    /// 8-bit codes in groups of 32 — the only modelopt format an affine `Spec` can carry; NVFP4 experts
    /// (group 16) and FP8 n-gram rows are not affine, and `declared` reports null for them.
    global_affine: affine.Spec,
    /// A widths.Widths set by a tensor reader; widths.quantization reads it, so this file imports no core.
    widths: ?*const anyopaque = null,

    pub fn deinit(c: *Config) void {
        c.parsed.deinit();
        c.* = undefined;
    }

    pub fn read(gpa: std.mem.Allocator, io: std.Io, directory: []const u8) !Config {
        const path = try std.fs.path.join(gpa, &.{ directory, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
        defer gpa.free(bytes);
        return parse(gpa, bytes);
    }

    pub fn wide(c: *const Config) !usize {
        return std.math.mul(usize, c.hidden, c.hc_count);
    }

    pub fn keyWidth(c: *const Config) !usize {
        return std.math.mul(usize, c.key_heads, c.key_dim);
    }

    pub fn valueWidth(c: *const Config) !usize {
        return std.math.mul(usize, c.value_heads, c.value_dim);
    }

    pub fn convWidth(c: *const Config) !usize {
        return std.math.add(usize, try std.math.mul(usize, 2, try c.keyWidth()), try c.valueWidth());
    }

    pub fn ngramHeadCount(c: *const Config) !usize {
        return std.math.mul(usize, c.ngram - 1, c.ngram_heads);
    }

    pub fn kind(c: *const Config, i: usize) !Kind {
        if (i >= c.layers) return error.LayerOutOfBounds;
        return c.kinds[i];
    }

    /// The config's own width for `path`, keys spelled by `canonical` (core/quant/keys.zig): this file imports no core.
    pub fn declared(c: *const Config, path: []const u8, canonical: *const fn ([]const u8) []const u8) !?affine.Spec {
        const wanted = canonical(path);
        if (c.method == .modelopt) return c.modeloptWidth(wanted, canonical);
        var found = false;
        var answer: ?affine.Spec = c.global_affine;
        var it = c.quant.iterator();
        while (it.next()) |item| {
            if (!std.mem.eql(u8, canonical(item.key_ptr.*), wanted)) continue;
            const candidate: ?affine.Spec = switch (item.value_ptr.*) {
                .bool => |enabled| if (enabled) c.global_affine else null,
                .object => |value| if (value.count() == 0) null else try spec(value, 4),
                else => return error.InvalidAffineOverride,
            };
            if (found and !same(answer, candidate)) return error.ConflictingAffineAlias;
            answer = candidate;
            found = true;
        }
        return answer;
    }

    /// A ModelOpt pack's affine widths. A projection its `quantized_layers` bills as MXFP8 stores 8-bit codes
    /// in groups of 32 — this engine's existing 8-bit group-32 spec. NVFP4 routed experts (group 16), the FP8
    /// n-gram table and the BF16 projections a ModelOpt pack leaves unlisted have no affine width: their
    /// readers pick a tensor by its own dtype (`cuda_projection_load.zig`, `cuda_modelopt_experts.zig`,
    /// `cuda_ple.zig`), so they answer null here.
    fn modeloptWidth(c: *const Config, wanted: []const u8, canonical: *const fn ([]const u8) []const u8) !?affine.Spec {
        const entries = switch (c.quant.get("quantized_layers") orelse return null) {
            .object => |o| o,
            else => return null,
        };
        var it = entries.iterator();
        while (it.next()) |item| {
            if (!std.mem.eql(u8, canonical(item.key_ptr.*), wanted)) continue;
            const value = item.value_ptr.*;
            if (value != .object) return error.InvalidModeloptEntry;
            const algo = value.object.get("quant_algo") orelse return error.InvalidModeloptEntry;
            if (algo != .string) return error.InvalidModeloptEntry;
            if (std.mem.eql(u8, algo.string, "MXFP8")) return try affine.Spec.init(8, 32);
            return null;
        }
        return null;
    }
};

fn same(a: ?affine.Spec, b: ?affine.Spec) bool {
    if (a == null or b == null) return a == null and b == null;
    return a.?.bits == b.?.bits and a.?.group == b.?.group;
}

fn object(v: std.json.Value) !std.json.ObjectMap {
    return if (v == .object) v.object else error.InvalidFlashConfig;
}

fn integer(v: std.json.Value) !usize {
    if (v != .integer or v.integer < 0) return error.InvalidFlashInteger;
    return std.math.cast(usize, v.integer) orelse error.InvalidFlashInteger;
}

fn required(o: std.json.ObjectMap, name: []const u8) !usize {
    const value = try integer(o.get(name) orelse return error.MissingFlashField);
    if (value == 0) return error.InvalidFlashInteger;
    return value;
}

fn optional(o: std.json.ObjectMap, name: []const u8, default: usize) !usize {
    return if (o.get(name)) |v| try integer(v) else default;
}

fn number(v: std.json.Value) !f64 {
    const value: f64 = switch (v) {
        .integer => |x| @floatFromInt(x),
        .float => |x| x,
        else => return error.InvalidFlashNumber,
    };
    if (!std.math.isFinite(value)) return error.InvalidFlashNumber;
    return value;
}

fn boolean(o: std.json.ObjectMap, name: []const u8, fallback: bool) !bool {
    const v = o.get(name) orelse return fallback;
    return if (v == .bool) v.bool else error.InvalidFlashFlag;
}

fn mtpConfig(text: std.json.ObjectMap) !Mtp {
    const o = if (text.get("mtp")) |v| if (v == .null) std.json.ObjectMap.empty else try object(v) else std.json.ObjectMap.empty;
    var m = Mtp{
        .layers = try optional(o, "num_hidden_layers", try optional(text, "mtp_num_hidden_layers", 0)),
        .hybrid = try boolean(o, "hybrid", false),
        .dedicated_embeddings = try boolean(text, "mtp_use_dedicated_embeddings", false),
        .rope_theta = try number(o.get("rope_theta") orelse .{ .float = 10_000_000 }),
    };
    if (m.layers > m.kinds.len or m.rope_theta <= 0) return error.InvalidFlashMtp;
    if (o.get("mtp_use_hidden_state_from_layer")) |v| {
        if (v != .null) m.source_layer = try integer(v);
    }
    if (m.layers > 0) {
        const types = o.get("layer_types") orelse return error.InvalidFlashMtp;
        if (types != .array or types.array.items.len != m.layers) return error.InvalidFlashMtp;
        for (types.array.items, 0..) |v, i| {
            if (v != .string) return error.InvalidFlashMtp;
            m.kinds[i] = if (std.mem.eql(u8, v.string, "linear_attention")) .linear_attention else if (std.mem.eql(u8, v.string, "full_attention") or std.mem.eql(u8, v.string, "sparse_attention")) .sparse_attention else return error.InvalidFlashMtp;
        }
    }
    return m;
}

fn spec(o: std.json.ObjectMap, default_bits: ?usize) !affine.Spec {
    const bits = if (o.get("bits")) |v| try integer(v) else default_bits orelse return error.MissingAffineBits;
    if (o.get("mode")) |v| if (v != .null and (v != .string or (v.string.len > 0 and !std.mem.eql(u8, v.string, "affine")))) return error.UnsupportedAffineMode;
    return affine.Spec.init(bits, try optional(o, "group_size", 64));
}

fn quantBlock(root: std.json.ObjectMap, text: std.json.ObjectMap) !std.json.ObjectMap {
    for ([_]std.json.ObjectMap{ root, text }) |source| for ([_][]const u8{ "quantization", "quantization_config" }) |key| {
        if (source.get(key)) |v| if (v == .object and v.object.count() > 0) return v.object;
    };
    return error.MissingAffineConfig;
}

/// The method a quant block declares: MLX affine (`mlx`, `affine`, or no `quant_method` at all), or NVIDIA
/// ModelOpt's mixed precision (`modelopt`). Every other spelling stays refused exactly as it was.
fn quantMethod(quant: std.json.ObjectMap) !Method {
    const v = quant.get("quant_method") orelse return .affine;
    if (v == .null) return .affine;
    if (v != .string) return error.UnsupportedAffineMode;
    if (std.mem.eql(u8, v.string, "mlx") or std.mem.eql(u8, v.string, "affine")) return .affine;
    if (std.mem.eql(u8, v.string, "modelopt")) return .modelopt;
    return error.UnsupportedAffineMode;
}

/// The ModelOpt layouts the CUDA glue reads: MIXED_PRECISION with an MXFP8 (8-bit group 32) or unlisted BF16
/// dense projection, NVFP4 (4-bit group 16) routed experts and an FP8 n-gram table. A declared KV-cache
/// quantisation is refused here as it is in `cuda_config.zig`: the native engine has no fp8 KV-cache reader
/// for a checkpoint laid out this way, so accepting the rest of the pack would serve wrong keys.
fn admitModelopt(quant: std.json.ObjectMap) !void {
    const algo = quant.get("quant_algo") orelse return error.MissingModeloptAlgo;
    if (algo != .string or !std.mem.eql(u8, algo.string, "MIXED_PRECISION")) return error.UnsupportedModeloptLayout;
    if (quant.get("kv_cache_quant_algo")) |kv| if (kv != .null) return error.UnsupportedKvCacheQuant;
    const entries = switch (quant.get("quantized_layers") orelse return) {
        .object => |o| o,
        else => return error.InvalidModeloptEntry,
    };
    var it = entries.iterator();
    while (it.next()) |item| {
        const value = item.value_ptr.*;
        if (value != .object) return error.InvalidModeloptEntry;
        const declared_algo = value.object.get("quant_algo") orelse return error.InvalidModeloptEntry;
        if (declared_algo != .string) return error.InvalidModeloptEntry;
        if (std.mem.eql(u8, declared_algo.string, "MXFP8")) {
            if (try optional(value.object, "group_size", 32) != 32) return error.UnsupportedModeloptLayout;
        } else if (std.mem.eql(u8, declared_algo.string, "NVFP4") or std.mem.eql(u8, declared_algo.string, "W4A16_NVFP4")) {
            if (try optional(value.object, "group_size", 16) != 16) return error.UnsupportedModeloptLayout;
        } else if (!std.mem.eql(u8, declared_algo.string, "FP8")) return error.UnsupportedModeloptLayout;
    }
}

/// The `model_type` families this reader takes: Qwen3.8 Flash Next, and Qwen4 MoE, which repeats its operators at a
/// smaller geometry. The text tower publishes its root's tag with a `_text` suffix, so either spelling names the family.
const families = [_][]const u8{ "qwen4_exp", "qwen4_moe" };

fn isFamily(name: []const u8) bool {
    for (families) |f| if (std.mem.eql(u8, f, name)) return true;
    return false;
}

/// Refuses a config whose `model_type` is another family's, and returns its canonical family tag.
/// A root and a text tower naming two families are refused too: the geometry is read from one and the tag from the other, and no checkpoint publishes that pair.
fn admitFamily(root: ?std.json.Value, text: ?std.json.Value) ![]const u8 {
    var seen: ?[]const u8 = null;
    for ([_]?std.json.Value{ root, text }) |tag| {
        const v = tag orelse continue;
        if (v != .string) return error.NotFlashNext;
        const name = if (std.mem.endsWith(u8, v.string, "_text")) v.string[0 .. v.string.len - "_text".len] else v.string;
        if (!isFamily(name)) return error.NotFlashNext;
        if (seen) |before| if (!std.mem.eql(u8, before, name)) return error.NotFlashNext;
        seen = name;
    }
    return seen orelse error.MissingFlashField;
}

pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    errdefer parsed.deinit();
    const root = try object(parsed.value);
    const text = if (root.get("text_config")) |v| if (v == .object and v.object.count() > 0) v.object else root else root;
    const model_type = try admitFamily(root.get("model_type"), text.get("model_type"));
    const quant = try quantBlock(root, text);
    const method = try quantMethod(quant);
    if (method == .modelopt) try admitModelopt(quant);
    const rope = (rope_config.params(text) catch return error.InvalidFlashConfig) orelse std.json.ObjectMap.empty;
    // `--context` sets Metal's YaRN factor, never the config
    if (rope_config.scaled(text, rope)) |key| {
        std.log.warn("Flash Next config.json: {s} asks for scaled RoPE (YaRN); this reader runs plain RoPE", .{key});
        return error.UnsupportedFlashRope;
    }
    const hidden = try required(text, "hidden_size");
    const heads = try required(text, "num_attention_heads");
    const head_dim = if (text.get("head_dim")) |v| if (v == .null or (v == .integer and v.integer == 0)) hidden / heads else try integer(v) else hidden / heads;
    const partial = try number(rope_config.pick(rope, text, "partial_rotary_factor", .both) orelse .{ .float = 0.25 });
    if (partial < 0 or partial > 1 or head_dim == 0) return error.UnsupportedFlashRope;
    const gate: std.json.Value = text.get("output_gate_type") orelse .{ .string = "sigmoid" };
    if (gate != .string) return error.UnsupportedFlashGate;
    var c = Config{
        .parsed = parsed,
        .text = text,
        .quant = quant,
        .model_type = model_type,
        .hidden = hidden,
        .heads = heads,
        .vocab = try required(text, "vocab_size"),
        .layers = try required(text, "num_hidden_layers"),
        .eps = @floatCast(try number(text.get("rms_norm_eps") orelse return error.MissingFlashField)),
        .kv_heads = try required(text, "num_key_value_heads"),
        .head_dim = head_dim,
        .rotary_dim = @intFromFloat(@as(f64, @floatFromInt(head_dim)) * partial),
        .rope_theta = try number(rope_config.pick(rope, text, "rope_theta", .params) orelse .{ .float = 10_000_000 }),
        .key_heads = try required(text, "linear_num_key_heads"),
        .value_heads = try required(text, "linear_num_value_heads"),
        .key_dim = try required(text, "linear_key_head_dim"),
        .value_dim = try required(text, "linear_value_head_dim"),
        .conv = try required(text, "linear_conv_kernel_dim"),
        .gate = std.meta.stringToEnum(Gate, gate.string) orelse return error.UnsupportedFlashGate,
        .experts = try required(text, "num_experts"),
        .topk = try required(text, "num_experts_per_tok"),
        .expert_width = try required(text, "moe_intermediate_size"),
        .shared_width = try required(text, "shared_expert_intermediate_size"),
        .learned_neurons = try optional(text, "tensorfold_learned_neurons", 0),
        .hc_count = try optional(text, "hc_count", 4),
        .hc_lowrank = try optional(text, "hc_lowrank", 320),
        .index_heads = try optional(text, "indexer_n_heads", 4),
        .index_kv_heads = try optional(text, "indexer_kv_heads", 1),
        .index_dim = try optional(text, "indexer_head_dim", 128),
        .index_budget = try optional(text, "indexer_budget", 2048),
        .index_ratio = try optional(text, "indexer_compress_ratio", 4),
        .ple_dim = try optional(text, "ple_embed_dim", hidden),
        .ple_conv = try optional(text, "ple_conv_kernel_size", 4),
        .ngram = try optional(text, "ngram_size", 3),
        .ngram_heads = try optional(text, "heads_per_ngram", 8),
        .ngram_vocab = try optional(text, "ngram_vocab_size_base", 20_000_000),
        .ngram_divisor = try optional(text, "make_ngram_vocab_size_divisible_by", 128),
        .ngram_shards = try optional(text, "split_ngram_parts", 128),
        .seed = try optional(text, "seed", 1234),
        .mtp = try mtpConfig(text),
        .mrope_interleaved = try boolean(rope, "mrope_interleaved", true),
        .mrope_section = .{ 11, 11, 10 },
        .method = method,
        // a ModelOpt pack's dense projections are MXFP8 (8-bit codes, groups of 32) or BF16; the width an
        // affine `Spec` can carry is MXFP8's, and `declared` answers null for everything but a listed MXFP8
        .global_affine = switch (method) {
            .affine => try spec(quant, null),
            .modelopt => try affine.Spec.init(8, 32),
        },
    };
    if (c.layers > max_layers or c.heads % c.kv_heads != 0 or c.value_heads % c.key_heads != 0 or c.topk > c.experts) return error.InvalidFlashShape;
    if (c.conv < 2 or c.hc_count == 0 or c.hc_lowrank == 0 or c.index_ratio == 0 or c.index_heads == 0 or c.index_kv_heads == 0 or c.index_heads % c.index_kv_heads != 0 or c.index_dim == 0 or c.index_budget == 0 or c.index_budget % c.index_ratio != 0) return error.InvalidFlashShape;
    if (c.mtp.source_layer) |i| if (i >= c.layers) return error.InvalidFlashMtp;
    if (rope.get("mrope_section")) |v| {
        if (v != .array or v.array.items.len != 3) return error.UnsupportedFlashRope;
        for (v.array.items, 0..) |section, i| c.mrope_section[i] = try integer(section);
    }
    const sections = try std.math.add(usize, try std.math.add(usize, c.mrope_section[0], c.mrope_section[1]), c.mrope_section[2]);
    if (c.rotary_dim > 0 and try std.math.mul(usize, sections, 2) != c.rotary_dim and rope.get("mrope_section") != null) return error.UnsupportedFlashRope;
    if (c.eps <= 0 or !std.math.isFinite(c.eps) or c.rope_theta <= 0 or c.rotary_dim % 2 != 0 or c.rotary_dim > c.head_dim or c.rotary_dim > c.index_dim) return error.UnsupportedFlashRope;
    if (c.ngram < 2 or c.ngram_heads == 0 or c.ngram_vocab == 0 or c.ngram_divisor == 0 or c.ngram_shards == 0 or c.ple_conv < 2) return error.InvalidFlashNgram;
    const table_heads = try c.ngramHeadCount();
    if (c.ple_dim == 0 or c.ple_dim % table_heads != 0) return error.InvalidFlashNgram;
    _ = try c.wide();
    _ = try c.convWidth();
    const kinds = text.get("layer_types") orelse return error.MissingFlashField;
    if (kinds != .array or kinds.array.items.len != c.layers) return error.InvalidFlashLayers;
    for (kinds.array.items, 0..) |v, i| {
        if (v != .string) return error.InvalidFlashLayers;
        c.kinds[i] = if (std.mem.eql(u8, v.string, "linear_attention")) .linear_attention else if (std.mem.eql(u8, v.string, "sparse_attention") or std.mem.eql(u8, v.string, "full_attention")) .sparse_attention else return error.InvalidFlashLayers;
    }
    if (text.get("ple_layer_ids")) |v| if (v != .null) {
        if (v != .array) return error.InvalidFlashNgram;
        for (v.array.items) |item| {
            const index = try integer(item);
            if (index == 0 or index > c.layers) return error.InvalidFlashNgram;
            if (!c.ple[index - 1]) c.ple_count += 1;
            c.ple[index - 1] = true;
        }
    };
    if (root.get("eos_token_id") orelse text.get("eos_token_id")) |v| if (v != .null) {
        const ids = if (v == .array) v.array.items else &.{v};
        if (ids.len > c.eos.len) return error.InvalidFlashEos;
        for (ids) |id| {
            const value = try integer(id);
            if (value >= c.vocab or value > std.math.maxInt(u32)) return error.InvalidFlashEos;
            c.eos[c.eos_count] = @intCast(value);
            c.eos_count += 1;
        }
    };
    return c;
}

/// The served PLE reference is eos, 16 prime table sizes with offsets, and 3 hash multipliers.
pub const PleRef = struct { eos: i64, multipliers: [3]i64, sizes: [16]i64, offsets: [16]i64 };

const mask64: u64 = (1 << 64) - 1;
const golden: u64 = 0x9E3779B97F4A7C15;
const mix1: u64 = 0xBF58476D1CE4E5B9;
const mix2: u64 = 0x94D049BB133111EB;
const prime_gap: u64 = 10007;

fn splitmix64(value: u64) u64 {
    var v = value +% golden;
    v = (v ^ (v >> 30)) *% mix1;
    v = (v ^ (v >> 27)) *% mix2;
    return v ^ (v >> 31);
}

fn isPrime(value: u64) bool {
    if (value < 2) return false;
    if (value % 2 == 0) return value == 2;
    var divisor: u64 = 3;
    while (divisor * divisor <= value) : (divisor += 2) {
        if (value % divisor == 0) return false;
    }
    return true;
}

fn nthPrimeAfter(start: u64, count: u64) u64 {
    var prime = start;
    var left = count;
    while (left > 0) {
        prime += 1;
        while (!isPrime(prime)) prime += 1;
        left -= 1;
    }
    return prime;
}

/// PLE reference derived from the config: 16 prime table sizes with offsets, and the seed-splitmix multipliers.
pub fn pleRef(c: *const Config) !PleRef {
    const heads = try c.ngramHeadCount();
    if (heads != 16 or c.ngram != 3) return error.UnsupportedFlashPleRef; // the engine's arrays are 16 and 3
    var sizes: [16]i64 = undefined;
    var offsets: [16]i64 = undefined;
    var total: u64 = 0;
    for (0..16) |head| {
        const size = nthPrimeAfter(c.ngram_vocab - 1, head + 1);
        sizes[head] = @intCast(size);
        offsets[head] = @intCast(total);
        total += size;
    }
    const half = @max(1, ((@as(u64, 1) << 63) - 1) / @max(c.vocab, 1) / 2);
    var multipliers: [3]i64 = undefined;
    for (0..3) |i| {
        multipliers[i] = @intCast(2 * (splitmix64(c.seed +% golden *% (i + 1)) % half) + 1);
    }
    // the PLE layer's eos is the text config's eos_token_id (model_layers.py), not the root generation one
    const eos: i64 = blk: {
        const v = c.text.get("eos_token_id") orelse break :blk 0;
        if (v == .array) {
            if (v.array.items.len == 0) break :blk 0;
            break :blk @intCast(try integer(v.array.items[0]));
        }
        if (v == .integer) break :blk @intCast(try integer(v));
        break :blk 0;
    };
    return .{ .eos = eos, .multipliers = multipliers, .sizes = sizes, .offsets = offsets };
}

/// Qwen/Qwen4-35B-A3B as its served oQ4e pack declares it: the tags, the geometry and the affine block that matter
/// to this reader; the fields the reader ignores (vision tower, generation, tokenizer) are elided.
const qwen4_moe =
    \\{
    \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
    \\  "model_type": "qwen4_moe",
    \\  "quantization": { "bits": 4, "group_size": 64, "mode": "affine" },
    \\  "vision_config": { "model_type": "qwen4_moe_vision", "depth": 27, "hidden_size": 1152, "patch_size": 16 },
    \\  "tie_word_embeddings": false,
    \\  "text_config": {
    \\    "model_type": "qwen4_moe_text",
    \\    "hidden_size": 2048,
    \\    "num_attention_heads": 16,
    \\    "num_key_value_heads": 2,
    \\    "head_dim": 256,
    \\    "num_hidden_layers": 40,
    \\    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention"],
    \\    "vocab_size": 248320,
    \\    "max_position_embeddings": 1048576,
    \\    "rms_norm_eps": 1e-06,
    \\    "linear_num_key_heads": 16,
    \\    "linear_key_head_dim": 128,
    \\    "linear_num_value_heads": 32,
    \\    "linear_value_head_dim": 128,
    \\    "linear_conv_kernel_dim": 4,
    \\    "num_experts": 256,
    \\    "num_experts_per_tok": 8,
    \\    "moe_intermediate_size": 512,
    \\    "shared_expert_intermediate_size": 512,
    \\    "hc_count": 4,
    \\    "hc_lowrank": 256,
    \\    "indexer_n_heads": 4,
    \\    "indexer_kv_heads": 1,
    \\    "indexer_head_dim": 128,
    \\    "indexer_budget": 2048,
    \\    "indexer_compress_ratio": 4,
    \\    "ple_embed_dim": 2048,
    \\    "ple_conv_kernel_size": 4,
    \\    "ple_layer_ids": [2],
    \\    "ngram_size": 3,
    \\    "heads_per_ngram": 8,
    \\    "ngram_vocab_size_base": 10000000,
    \\    "make_ngram_vocab_size_divisible_by": 512,
    \\    "split_ngram_parts": 128,
    \\    "output_gate_type": "sigmoid",
    \\    "eos_token_id": 248044,
    \\    "rope_parameters": { "mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default" },
    \\    "mtp": { "hybrid": true, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1, "rope_theta": 10000000 }
    \\  }
    \\}
;

test "Qwen4 MoE is this family: the served oQ4e geometry is admitted" {
    var c = try parse(std.testing.allocator, qwen4_moe);
    defer c.deinit();
    try std.testing.expectEqual(@as(usize, 2048), c.hidden);
    try std.testing.expectEqual(@as(usize, 40), c.layers);
    try std.testing.expectEqual(@as(usize, 8192), try c.wide());
    try std.testing.expectEqual(@as(usize, 8192), try c.convWidth()); // 2 x 16 x 128 keys, 32 x 128 values
    try std.testing.expectEqual(@as(usize, 256), c.experts);
    try std.testing.expectEqual(@as(usize, 8), c.topk);
    try std.testing.expectEqual(@as(usize, 256), c.hc_lowrank);
    try std.testing.expectEqual(@as(usize, 1), c.ple_count);
    try std.testing.expect(c.ple[1]);
    try std.testing.expectEqual(@as(usize, 10_000_000), c.ngram_vocab);
    try std.testing.expectEqual(@as(usize, 128), c.ngram_shards);
    try std.testing.expectEqual(@as(usize, 1), c.mtp.layers);
    try std.testing.expectEqual(Kind.sparse_attention, c.mtp.kinds[0]);
    try std.testing.expectEqualSlices(u32, &.{248044}, c.eos[0..c.eos_count]);
    try std.testing.expectEqual(@as(u8, 4), c.global_affine.bits);
    try std.testing.expectEqual(@as(usize, 64), c.global_affine.group);
}

test "Qwen3.8 Flash Next keeps its admission: the pinned config is still this family" {
    var c = try parse(std.testing.allocator, @embedFile("fixtures/config.json"));
    defer c.deinit();
    try std.testing.expectEqual(@as(usize, 2560), c.hidden);
    try std.testing.expectEqual(@as(usize, 48), c.layers);
    try std.testing.expectEqual(@as(usize, 1), c.mtp.layers);
    try std.testing.expectEqual(@as(u8, 6), c.global_affine.bits);
    try std.testing.expectEqual(@as(usize, 32), c.global_affine.group);
}

/// The affine block `qwen4_moe` declares, and the ModelOpt block its CUDA readers accept in its place.
const q4_affine = "\"quantization\": { \"bits\": 4, \"group_size\": 64, \"mode\": \"affine\" },";
const q4_modelopt = "\"quantization_config\": { \"quant_method\": \"modelopt\", \"quant_algo\": \"MIXED_PRECISION\", \"quantized_layers\": { " ++
    "\"model.language_model.layers.0.mlp.experts\": { \"quant_algo\": \"NVFP4\", \"group_size\": 16 }, " ++
    "\"model.language_model.layers.0.linear_attn.in_proj_qkv\": { \"quant_algo\": \"MXFP8\", \"group_size\": 32 }, " ++
    "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding\": { \"quant_algo\": \"FP8\" } } },";

/// The Qwen4 fixture with its quant block swapped: `extra` is spliced in after the pack's `quant_algo`, so a test
/// can add a key (a KV-cache declaration) without copying the block.
fn modeloptFixture(a: std.mem.Allocator, extra: []const u8) ![]u8 {
    const swapped = try std.mem.replaceOwned(u8, a, qwen4_moe, q4_affine, q4_modelopt);
    errdefer a.free(swapped);
    if (extra.len == 0) return swapped;
    const needle = try std.fmt.allocPrint(a, "\"quant_algo\": \"MIXED_PRECISION\",{s}", .{extra});
    defer a.free(needle);
    defer a.free(swapped);
    return std.mem.replaceOwned(u8, a, swapped, "\"quant_algo\": \"MIXED_PRECISION\",", needle);
}

/// core/quant/keys.zig's spellings, restated for this module's tests (config.zig imports no core).
fn canon(key: []const u8) []const u8 {
    var k = key;
    for ([_][]const u8{ "model.language_model.", "language_model.model.", "language_model.", "model." }) |prefix| {
        if (std.mem.startsWith(u8, k, prefix)) {
            k = k[prefix.len..];
            break;
        }
    }
    return k;
}

test "a ModelOpt MIXED_PRECISION pack reads: MXFP8 dense, NVFP4 experts and an FP8 n-gram are admitted" {
    const bytes = try modeloptFixture(std.testing.allocator, "");
    defer std.testing.allocator.free(bytes);
    var c = try parse(std.testing.allocator, bytes);
    defer c.deinit();
    try std.testing.expectEqual(Method.modelopt, c.method);
    // the same geometry the affine fixture reads: switching the quant method changes no shape
    try std.testing.expectEqual(@as(usize, 2048), c.hidden);
    try std.testing.expectEqual(@as(usize, 40), c.layers);
    try std.testing.expectEqual(@as(usize, 256), c.experts);
    try std.testing.expectEqual(@as(usize, 1), c.ple_count);
    // MXFP8 is the existing 8-bit group-32 width; the pack's global affine face is that width
    try std.testing.expectEqual(@as(u8, 8), c.global_affine.bits);
    try std.testing.expectEqual(@as(usize, 32), c.global_affine.group);
    const dense = (try c.declared("language_model.model.layers.0.linear_attn.in_proj_qkv", canon)).?;
    try std.testing.expectEqual(@as(u8, 8), dense.bits);
    try std.testing.expectEqual(@as(usize, 32), dense.group);
    // NVFP4 experts, the FP8 n-gram table and the BF16 projections the pack leaves unlisted have no
    // affine width: the expert, n-gram and projection readers take them by dtype
    try std.testing.expect((try c.declared("language_model.model.layers.0.mlp.experts", canon)) == null);
    try std.testing.expect((try c.declared("language_model.model.layers.1.ple.ple_embedding.ngram_embedding", canon)) == null);
    try std.testing.expect((try c.declared("language_model.model.layers.0.mlp.shared_expert.gate_proj", canon)) == null);
}

test "a ModelOpt pack that declares an FP8 kv cache is still refused, and an explicit null is admitted" {
    const with_kv = try modeloptFixture(std.testing.allocator, " \"kv_cache_quant_algo\": \"FP8\",");
    defer std.testing.allocator.free(with_kv);
    try std.testing.expectError(error.UnsupportedKvCacheQuant, parse(std.testing.allocator, with_kv));
    const null_kv = try modeloptFixture(std.testing.allocator, " \"kv_cache_quant_algo\": null,");
    defer std.testing.allocator.free(null_kv);
    var c = try parse(std.testing.allocator, null_kv);
    c.deinit();
}

test "a ModelOpt block of another layout, or another quant method, is refused" {
    const not_mixed = try std.mem.replaceOwned(u8, std.testing.allocator, q4_modelopt, "\"quant_algo\": \"MIXED_PRECISION\"", "\"quant_algo\": \"FP8\"");
    defer std.testing.allocator.free(not_mixed);
    const mixed = try std.mem.replaceOwned(u8, std.testing.allocator, qwen4_moe, q4_affine, not_mixed);
    defer std.testing.allocator.free(mixed);
    try std.testing.expectError(error.UnsupportedModeloptLayout, parse(std.testing.allocator, mixed));
    const mxfp8_g64 = try modeloptFixture(std.testing.allocator, "");
    defer std.testing.allocator.free(mxfp8_g64);
    const widened = try std.mem.replaceOwned(u8, std.testing.allocator, mxfp8_g64, "\"MXFP8\", \"group_size\": 32", "\"MXFP8\", \"group_size\": 64");
    defer std.testing.allocator.free(widened);
    try std.testing.expectError(error.UnsupportedModeloptLayout, parse(std.testing.allocator, widened));
    const other_method = try std.mem.replaceOwned(u8, std.testing.allocator, q4_modelopt, "\"quant_method\": \"modelopt\"", "\"quant_method\": \"bitsandbytes\"");
    defer std.testing.allocator.free(other_method);
    const bitsandbytes = try std.mem.replaceOwned(u8, std.testing.allocator, qwen4_moe, q4_affine, other_method);
    defer std.testing.allocator.free(bitsandbytes);
    try std.testing.expectError(error.UnsupportedAffineMode, parse(std.testing.allocator, bitsandbytes));
}

test "another family's tag, and a root and text that disagree, are refused" {
    // the tag decides the operators, so a tag outside the set is refused before any geometry is read
    for ([_][]const u8{
        \\{"model_type": "qwen3_5_moe", "text_config": {"model_type": "qwen3_5_moe_text"}}
        ,
        \\{"model_type": "qwen3_5_moe_text"}
        ,
        // a root and a text tower of two families would read one family's geometry under the other's tag
        \\{"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_exp_text"}}
        ,
        \\{"model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_moe"}}
        ,
        \\{"model_type": 4}
        ,
    }) |text| try std.testing.expectError(error.NotFlashNext, parse(std.testing.allocator, text));
    // a config with no tag at all keeps its own error
    try std.testing.expectError(error.MissingFlashField, parse(std.testing.allocator, "{}"));
}
