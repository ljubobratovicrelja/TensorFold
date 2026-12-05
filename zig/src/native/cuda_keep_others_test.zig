//! TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS reaches every CUDA family whose host prompt cache cuda.zig builds, and no other.
const std = @import("std");
const api = @import("engine_api");
const alias = @import("cuda_alias.zig");
const cuda_families = @import("cuda_families.zig");
const registry = cuda_families.registry;
const serving = cuda_families.serving;

test "keep others: the registry row names exactly the CUDA families with a host prompt cache" {
    const t = std.testing;
    const row = api.profile.entry(.TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS);
    // the tags a family with a host prompt cache is opened under, by the rule `native/cuda.zig` dispatches on: its own
    // `model_type`, then an `also_model_types` alias no other family owns — a family served under two tags (Flash
    // Next's qwen4_exp and qwen4_moe) is named once per tag
    var served: [2 * registry.len][]const u8 = undefined;
    var count: usize = 0;
    inline for (registry, 0..) |F, i| {
        const keeps = comptime @hasDecl(F, "snap_save");
        try t.expectEqual(keeps, row.applies(F.model_type, "cuda"));
        if (keeps) {
            served[count] = F.model_type;
            count += 1;
        }
        const extra = comptime alias.aliases(F);
        inline for (0..extra.len) |j| {
            if (comptime serving(extra[j]) == i) {
                try t.expectEqual(keeps, row.applies(extra[j], "cuda"));
                if (keeps) {
                    served[count] = extra[j];
                    count += 1;
                }
            }
        }
    }
    try t.expectEqual(row.families.len, count);
    for (row.families) |named| {
        var found = false;
        for (served[0..count]) |tag| found = found or std.mem.eql(u8, tag, named);
        try t.expect(found);
    }
    try t.expectEqual(api.profile.Class.identical, row.class);
    for ([_][]const u8{ "metal", "hip", "xpu" }) |backend| try std.testing.expect(!row.applies("glm5_next", backend));
}
