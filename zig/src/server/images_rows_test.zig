//! Row-marker grid expansion of an image placeholder (Mistral 5's [IMG] rows with [IMG_BREAK] and [IMG_END]).
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const images = @import("images.zig");
const image_key = @import("image_key.zig");
const expand = images.expand;
const MarkText = images.MarkText;
const Cx = errors.Cx;

const GridShape = struct { gh: u32 = 6, gw: u32 = 6, tokens: u32 = 9, cols: u32 = 3 };
const gridMessage = "[{\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"data:,%FF%D8%FFa\"}}]}]";

fn gridPrepare(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, _: u32) anyerror!api.PreparedImage {
    const s: *const GridShape = @ptrCast(@alignCast(ctx));
    return .{ .pixels = try a.alloc(f32, 0), .gh = s.gh, .gw = s.gw, .tokens = s.tokens, .cols = s.cols, .hash = bytes[3] };
}

test "mistral vision: image rows expand with break and end markers, history and cache key included" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var shape: GridShape = .{};
    const v: api.Vision = .{ .ctx = &shape, .prepare = gridPrepare, .image_token = 10, .rows = .{ .break_token = 12, .end_token = 13 }, .image_tokens = 64, .max_images = 4 };
    const msgs = switch (try json.parseText(a, gridMessage)) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    const x = (try expand(v, null, MarkText.text(), &cx, msgs, &[_]u32{ 1, 10, 2 }, 2)).?;
    try std.testing.expectEqualSlices(u32, &.{ 1, 10, 10, 10, 12, 10, 10, 10, 12, 10, 10, 10, 13, 2 }, x.ids);
    try std.testing.expect(x.history_len == 13 and x.images.len == 1 and x.cache_key.len == 14);
    try std.testing.expect(x.images[0].at == 1 and x.images[0].tokens == 9 and x.images[0].gh == 6 and x.images[0].gw == 6);
    try std.testing.expect(x.cache_key[0] == 1 and x.cache_key[1] == image_key.row('a', 0) and x.cache_key[3] == image_key.row('a', 2));
    try std.testing.expect(x.cache_key[4] == 12 and x.cache_key[5] == image_key.row('a', 3) and x.cache_key[8] == 12);
    try std.testing.expect(x.cache_key[9] == image_key.row('a', 6) and x.cache_key[12] == 13 and x.cache_key[13] == 2);
}

test "mistral vision: a row-layout image with bad columns or grid is a server failure" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    const msgs = switch (try json.parseText(a, gridMessage)) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    var cases = [_]struct { shape: GridShape, want: []const u8 }{
        .{ .shape = .{ .cols = 0 }, .want = "image 1: the image family set no token columns for its row layout" },
        .{ .shape = .{ .cols = 2 }, .want = "image 1: the image's 9 tokens do not fill rows of 2 columns" },
        .{ .shape = .{ .gw = 4 }, .want = "image 1: the image family wrote 9 tokens for a 6x4 patch grid" },
    };
    for (&cases) |*c| {
        cx = .{ .a = a };
        const v: api.Vision = .{ .ctx = &c.shape, .prepare = gridPrepare, .image_token = 10, .rows = .{ .break_token = 12, .end_token = 13 }, .image_tokens = 64, .max_images = 4 };
        try std.testing.expectError(error.Refused, expand(v, null, MarkText.text(), &cx, msgs, &[_]u32{ 1, 10, 2 }, 0));
        try std.testing.expectEqual(errors.Kind.server, cx.kind);
        try std.testing.expectEqualStrings(c.want, cx.message);
    }
}
