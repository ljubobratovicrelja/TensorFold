//! Unit tests and JSON fixtures for `config.zig`.
const std = @import("std");
const config = @import("config.zig");
const parse = config.parse;
const Method = config.Method;
const Kind = config.Kind;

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
    try std.testing.expectEqualStrings("qwen4_moe", c.model_type);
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
    try std.testing.expectEqualStrings("qwen4_exp", c.model_type);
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
    "\"mtp.layers.0.mlp.experts\": { \"quant_algo\": \"W4A16_NVFP4\", \"group_size\": 16 }, " ++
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

test "a ModelOpt MIXED_PRECISION pack reads: MXFP8 dense, NVFP4/W4A16_NVFP4 experts and an FP8 n-gram are admitted" {
    const bytes = try modeloptFixture(std.testing.allocator, "");
    defer std.testing.allocator.free(bytes);
    var c = try parse(std.testing.allocator, bytes);
    defer c.deinit();
    try std.testing.expectEqual(Method.modelopt, c.method);
    try std.testing.expectEqual(@as(usize, 2048), c.hidden);
    try std.testing.expectEqual(@as(usize, 40), c.layers);
    try std.testing.expectEqual(@as(usize, 256), c.experts);
    try std.testing.expectEqual(@as(usize, 1), c.ple_count);
    try std.testing.expectEqual(@as(u8, 8), c.global_affine.bits);
    try std.testing.expectEqual(@as(usize, 32), c.global_affine.group);
    const dense = (try c.declared("language_model.model.layers.0.linear_attn.in_proj_qkv", canon)).?;
    try std.testing.expectEqual(@as(u8, 8), dense.bits);
    try std.testing.expectEqual(@as(usize, 32), dense.group);
    try std.testing.expect((try c.declared("language_model.model.layers.0.mlp.experts", canon)) == null);
    try std.testing.expect((try c.declared("mtp.layers.0.mlp.experts", canon)) == null);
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
