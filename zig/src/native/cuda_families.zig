//! The CUDA families: the registry the host opens from, and the capability entries each model_type lists.
const std = @import("std");
const api = @import("engine_api");
const nemotron = @import("nemotron");
const flashnext = @import("flashnext");
const lfm2 = @import("lfm2.zig");
const glm = @import("glm_cuda");
const minimax = @import("minimax_m3_cuda");
const qwen35 = @import("qwen35");
const kolibri1 = @import("kolibri1");
const gemma4 = @import("gemma4_cuda");
const spark25 = @import("spark25");
const dory = @import("dory");
const nemochonk = @import("nemochonk");
const qwen3 = @import("qwen3_cuda");
const cuda_alias = @import("cuda_alias.zig");

/// CUDA families provide metadata, open their lane backend and explain their refusals.
pub const registry = .{ nemotron.native, nemotron.omni, glm.native, minimax.native, qwen35.native, qwen35.native_moe, flashnext.native, kolibri1.native, gemma4.native, gemma4.native31, spark25.native, dory.native, nemochonk.native, @import("dots_mocr_cuda").native, @import("lfm2_moe_cuda").native };
/// Whether a registered family declares `tag` as its own `model_type`: that family's row, never another's alias.
pub fn owned(tag: []const u8) bool {
    inline for (registry) |F| if (std.mem.eql(u8, F.model_type, tag)) return true;
    return false;
}

/// The registered family that opens `model_type`, as `native/cuda.zig` resolves it: a family's own `model_type`
/// first — an alias never takes another family's checkpoint (Bolt's `nemotron_h_omni` is Nemotron's own row) — and
/// only then the `also_model_types` declared beside one, which is how Flash Next's `qwen4_moe` reaches it.
pub fn serving(model_type: []const u8) ?usize {
    inline for (registry, 0..) |F, i| if (std.mem.eql(u8, model_type, F.model_type)) return i;
    inline for (registry, 0..) |F, i| if (cuda_alias.reads(F, model_type)) return i;
    return null;
}

pub const families: []const api.Family = blk: {
    // one row per tag a family reads: its own first, then an `also_model_types` tag no family owns, so a tag the
    // host opens is a tag `capabilities` and `hub`'s `pull`/`models` list — Flash Next's `qwen4_moe` with them.
    const tagged = count: {
        var n: usize = 0;
        for (registry) |F| {
            n += 1;
            for (cuda_alias.aliases(F)) |tag| n += @intFromBool(!owned(tag));
        }
        break :count n;
    };
    var out: [tagged + 5]api.Family = undefined;
    var at: usize = 0;
    for (registry) |F| {
        const decision: []const []const u8 = if (@hasDecl(F, "decision_formats")) F.decision_formats else &.{};
        out[at] = .{ .model_type = F.model_type, .formats = F.formats, .decision_formats = decision };
        at += 1;
        for (cuda_alias.aliases(F)) |tag| {
            if (owned(tag)) continue; // that tag is its own family's row
            out[at] = .{ .model_type = tag, .formats = F.formats, .decision_formats = decision };
            at += 1;
        }
    }
    out[at] = lfm2.family;
    out[at + 1] = .{ .model_type = "fish_omni", .formats = &.{"fp8-block128"} };
    out[at + 2] = .{ .model_type = "qwen4", .formats = @import("qwen4").family.native_host.formats };
    out[at + 3] = .{ .model_type = "qwen4_text", .formats = @import("qwen4").family.native_host.formats };
    out[at + 4] = .{ .model_type = qwen3.native.model_type, .formats = qwen3.native.formats };
    const final = out;
    break :blk &final;
};

/// The capability row a tag lists, or null: `hub`'s `pull`/`models` resolve a checkpoint through this list.
fn listed(model_type: []const u8) ?api.Family {
    for (families) |f| if (std.mem.eql(u8, f.model_type, model_type)) return f;
    return null;
}

test "every registered family and d1's decision engine are listed for capabilities" {
    var tagged: usize = 0;
    inline for (registry) |F| {
        tagged += 1;
        const extra = comptime cuda_alias.aliases(F);
        inline for (0..extra.len) |i| tagged += @intFromBool(!owned(extra[i]));
    }
    try std.testing.expectEqual(tagged + 5, families.len);
    try std.testing.expectEqualStrings("nemotron_h", families[0].model_type);
    // every tag a family reads is its own row, and the five engines outside the registry keep theirs
    for ([_][]const u8{ "nemotron_h", "nemotron_h_omni", "lfm2_moe", "lfm2_vl", "qwen4", "qwen4_text", "qwen3", "qwen4_exp", "qwen4_moe" }) |tag|
        try std.testing.expect(listed(tag) != null);
}

/// `native/cuda.zig`'s open: the family `serving` picks opens the checkpoint under its own canonical tag.
fn dispatched(model_type: []const u8) ?[]const u8 {
    const serves = serving(model_type) orelse return null;
    inline for (registry, 0..) |F, i| if (i == serves) return F.model_type;
    return null;
}

test "a qwen4_moe checkpoint reaches Flash Next through the dispatch; qwen4_exp still does; another family's tag does not" {
    const t = std.testing;
    // Qwen4-35B-A3B's tag opens Flash Next's family, and Qwen3.8-Flash-Next's own still opens it
    try t.expectEqualStrings("qwen4_exp", dispatched("qwen4_moe") orelse return error.NoFamilyServesQwen4Moe);
    try t.expectEqualStrings("qwen4_exp", dispatched("qwen4_exp") orelse return error.NoFamilyServesQwen4Exp);
    // another family's tag is not this family's, root spelling or text tower
    try t.expect(!cuda_alias.reads(flashnext.native, "qwen3_5_moe"));
    try t.expect(!cuda_alias.reads(flashnext.native, "qwen3_5_moe_text"));
    // and an alias never takes a tag another family declares: Bolt's omni tag stays Nemotron's own row
    try t.expectEqualStrings("nemotron_h_omni", dispatched("nemotron_h_omni") orelse return error.NoFamilyServesOmni);
    // the read is exact, not by prefix: no other qwen4_* name is Flash Next's (Qwen4's dense `qwen4` is its own)
    for ([_][]const u8{ "qwen4", "qwen4_text", "qwen4_ex", "qwen4_mo", "qwen4_exp2", "qwen4_moe_text", "qwen4_moe_vision" }) |tag|
        if (dispatched(tag)) |served| try t.expect(!std.mem.eql(u8, served, "qwen4_exp"));
    // and both tags are listed for capabilities, with the family's formats
    var exp = false;
    var moe = false;
    for (families) |f| {
        if (std.mem.eql(u8, f.model_type, "qwen4_exp")) exp = std.mem.eql(u8, f.formats[0], "mlx-q4g32");
        if (std.mem.eql(u8, f.model_type, "qwen4_moe")) moe = std.mem.eql(u8, f.formats[0], "mlx-q4g32");
    }
    try t.expect(exp and moe);
}

test "dots.mocr serves its publisher's BF16 weights on CUDA through the dense engine" {
    for (families) |f| if (std.mem.eql(u8, f.model_type, "dots_ocr")) {
        try std.testing.expectEqual(@as(usize, 1), f.formats.len);
        return std.testing.expectEqualStrings("bf16", f.formats[0]);
    };
    return error.NoDotsFamily;
}

test "GLM capabilities: CUDA offers the EXL3 format its loader accepts" {
    const config_json = "{\"quantization_config\":{\"quant_method\":\"exl3\",\"bits\":4,\"codebook\":\"mcg\"}}";
    var why: @import("core").modelopt.Why = .{};
    try std.testing.expect(glm.exl3.isExl3(std.testing.allocator, config_json));
    try glm.exl3.admit(std.testing.allocator, config_json, &why);
    for (families) |family| if (std.mem.eql(u8, family.model_type, "glm5_next")) {
        for (family.formats) |format| if (std.mem.eql(u8, format, "exl3")) return;
    };
    return error.NoExl3Format;
}

test "capability audit: CUDA Qwen3.5 lists BF16 under decisions only, the MoE entry and the others none" {
    for (families) |f| {
        for (f.formats) |format| try std.testing.expect(!std.mem.eql(u8, format, "bf16") or !std.mem.startsWith(u8, f.model_type, "qwen3_5"));
        if (std.mem.eql(u8, f.model_type, "qwen3_5")) {
            try std.testing.expectEqual(@as(usize, 1), f.decision_formats.len);
            try std.testing.expectEqualStrings("bf16", f.decision_formats[0]);
        } else try std.testing.expectEqual(@as(usize, 0), f.decision_formats.len);
    }
}
