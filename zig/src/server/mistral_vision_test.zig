//! Prompt ids against mistral-common 2.0.0rc1's v15 encoder with the real tekken.json (TF_NEMOCHONK_MODEL=dir).
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const images = @import("images.zig");
const MistralText = @import("mistral_text.zig").MistralText;

const grid: struct { gh: u32, gw: u32, tokens: u32, cols: u32 } = .{ .gh = 6, .gw = 8, .tokens = 12, .cols = 4 };

fn gridPrepare(_: *anyopaque, a: std.mem.Allocator, _: []const u8, _: u32) anyerror!api.PreparedImage {
    return .{ .pixels = try a.alloc(f32, 0), .gh = grid.gh, .gw = grid.gw, .tokens = grid.tokens, .cols = grid.cols, .hash = 7 };
}

fn rendered(text: @import("model_text.zig").Text, a: std.mem.Allocator, msgs: json.Value) ![]u32 {
    var problem: []const u8 = "";
    const r = text.render(a, msgs, .{ .enable_thinking = true, .images = true }, &problem) catch return error.TestUnexpectedResult;
    return r.encode(text, a, &problem) catch return error.TestUnexpectedResult;
}

const text_only = [_]u32{ 1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 4420, 4 };
const image_only = [_]u32{ 1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 10, 10, 10, 10, 12, 10, 10, 10, 10, 12, 10, 10, 10, 10, 13, 4 };
const text_image = [_]u32{ 1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 10, 10, 10, 10, 12, 10, 10, 10, 10, 12, 10, 10, 10, 10, 13, 4420, 4 };

test "mistral vision: real-tokenizer prompt ids match mistral-common's v15 encoder (needs TF_NEMOCHONK_MODEL)" {
    const a = std.testing.allocator;
    const raw = std.c.getenv("TF_NEMOCHONK_MODEL") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const mt = try MistralText.load(a, std.testing.io, dir);
    defer mt.deinit();
    const text = mt.text();
    const plain = (try json.parseText(aa, "[{\"role\":\"user\",\"content\":\"hi\"}]")).ok;
    try std.testing.expectEqualSlices(u32, &text_only, try rendered(text, aa, plain));
    var dummy: u8 = 0;
    const v: api.Vision = .{ .ctx = &dummy, .prepare = gridPrepare, .image_token = 10, .markers = &.{ 10, 12, 13 }, .rows = .{ .break_token = 12, .end_token = 13 }, .image_tokens = 4096, .max_images = 4 };
    const url = "data:image/png;base64,iVBORw0KGgo=";
    const cases = [_]struct { []const u8, []const u32 }{
        .{ try std.fmt.allocPrint(aa, "[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}}]}}]", .{url}), &image_only },
        .{ try std.fmt.allocPrint(aa, "[{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"hi\"}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}}]}}]", .{url}), &text_image },
        .{ try std.fmt.allocPrint(aa, "[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}},{{\"type\":\"text\",\"text\":\"hi\"}}]}}]", .{url}), &text_image },
    };
    for (cases) |case| {
        const msgs_text = case[0];
        const want = case[1];
        const msgs = (try json.parseText(aa, msgs_text)).ok;
        const ids = try rendered(text, aa, msgs);
        var cx: errors.Cx = .{ .a = aa };
        const x = (try images.expand(v, null, text, &cx, msgs, ids, 0)).?;
        try std.testing.expectEqualSlices(u32, want, x.ids);
        try std.testing.expectEqual(@as(u32, 14), x.images[0].at);
        try std.testing.expectEqual(@as(u32, 12), x.images[0].tokens);
    }
}
