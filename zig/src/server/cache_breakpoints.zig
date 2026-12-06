//! Explicit prompt-cache breakpoints from Anthropic `cache_control` and OpenAI-compatible requests.
const std = @import("std");
const json = @import("json");
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// Maximum explicit breakpoints honored per request (matches Anthropic's 4-breakpoint limit).
pub const max_breakpoints: usize = 4;

/// Whether `v` is an object carrying a valid `cache_control` marker (`{"type": "ephemeral"}`).
pub fn hasCacheControl(v: Value) bool {
    if (v != .object) return false;
    const cc = v.get("cache_control") orelse return false;
    if (cc != .object) return false;
    const kind = cc.get("type") orelse return false;
    return kind == .string and std.mem.eql(u8, kind.string, "ephemeral");
}

/// Whether any block in a message's `content` array (or the message object itself) carries `cache_control`.
pub fn messageHasCacheControl(msg: Value) bool {
    if (hasCacheControl(msg)) return true;
    if (msg != .object) return false;
    const content = msg.get("content") orelse return false;
    if (content != .array) return false;
    for (content.array) |part| if (hasCacheControl(part)) return true;
    return false;
}

/// Whether any item in an array (e.g. `tools` or `system` blocks) carries `cache_control`.
pub fn arrayHasCacheControl(arr: ?Value) bool {
    const v = arr orelse return false;
    if (v != .array) return false;
    for (v.array) |item| if (hasCacheControl(item)) return true;
    return false;
}

/// Collect sorted, deduplicated 0-based message indices (at most `max_breakpoints`) marked for caching
/// from `body` (`cache_breakpoints`, `tools[].cache_control`, and `messages[i]` / `messages[i].content[j]`).
pub fn collectMessageIndices(a: Allocator, body: Value, message_count: usize) Allocator.Error![]u32 {
    if (message_count == 0 or body != .object) return a.alloc(u32, 0);
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);

    // 1. Explicit integer array `cache_breakpoints` (from Anthropic translation or OpenAI extra_body).
    if (body.get("cache_breakpoints")) |bps| if (bps == .array) {
        for (bps.array) |item| {
            const idx = item.int64() orelse continue;
            if (idx >= 0 and @as(usize, @intCast(idx)) < message_count) {
                try appendUnique(&out, a, @intCast(idx));
            }
        }
    };

    // 2. OpenAI-compatible `cache_control` on `tools[]` marks the leading system/tools boundary (index 0).
    if (arrayHasCacheControl(body.get("tools"))) {
        try appendUnique(&out, a, 0);
    }

    // 3. OpenAI-compatible `cache_control` on `messages[i]` or `messages[i].content[j]`.
    if (body.get("messages")) |msgs| if (msgs == .array) {
        const limit = @min(msgs.array.len, message_count);
        for (msgs.array[0..limit], 0..) |m, i| {
            if (messageHasCacheControl(m)) try appendUnique(&out, a, @intCast(i));
        }
    };

    std.mem.sort(u32, out.items, {}, std.sort.asc(u32));
    if (out.items.len > max_breakpoints) {
        // Keep the earliest (static system/tools) and the most recent breakpoints when over the cap.
        const keep_tail = max_breakpoints - 1;
        const start = out.items.len - keep_tail;
        std.mem.copyForwards(u32, out.items[1..max_breakpoints], out.items[start..]);
        out.shrinkRetainingCapacity(max_breakpoints);
    }
    return out.toOwnedSlice(a);
}

fn appendUnique(list: *std.ArrayList(u32), a: Allocator, val: u32) Allocator.Error!void {
    if (std.mem.indexOfScalar(u32, list.items, val) == null) try list.append(a, val);
}

test "collectMessageIndices: parses OpenAI cache_control on tools, messages, and content blocks" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = (try json.parse(a,
        \\{
        \\  "tools": [{"type": "function", "function": {"name": "read"}, "cache_control": {"type": "ephemeral"}}],
        \\  "messages": [
        \\    {"role": "system", "content": "sys"},
        \\    {"role": "user", "content": [{"type": "text", "text": "ctx", "cache_control": {"type": "ephemeral"}}]},
        \\    {"role": "assistant", "content": "ok"},
        \\    {"role": "user", "content": "next", "cache_control": {"type": "ephemeral"}}
        \\  ]
        \\}
    )).ok;
    const idxs = try collectMessageIndices(a, body, 4);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 3 }, idxs);
}

test "collectMessageIndices: caps at 4 keeping first and latest breakpoints" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = (try json.parse(a,
        \\{"cache_breakpoints": [0, 1, 2, 3, 4, 5]}
    )).ok;
    const idxs = try collectMessageIndices(a, body, 6);
    try std.testing.expectEqualSlices(u32, &.{ 0, 3, 4, 5 }, idxs);
}
