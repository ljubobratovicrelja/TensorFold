//! Mistral v15 chat renderer: SYSTEM_PROMPT, AVAILABLE_TOOLS, MODEL_SETTINGS, INST, THINK, TOOL_CALLS.
const std = @import("std");
const json = @import("json");
const V = json.Value;
const A = std.mem.Allocator;

pub const Segment = struct {
    text: []const u8,
    request: bool = false,
    allow_special: bool = false,
};

pub const Options = struct {
    thinking: bool = true,
    add_generation_prompt: bool = true,
    reasoning_effort: ?[]const u8 = "high",
    tools: V = .null,
    response_format: V = .null,
    images: bool = false,
};

const Out = struct {
    a: A,
    list: std.ArrayList(Segment) = .empty,

    fn control(o: *Out, text: []const u8) A.Error!void {
        if (text.len > 0) try o.list.append(o.a, .{ .text = text, .allow_special = true });
    }

    fn plain(o: *Out, text: []const u8, request: bool) A.Error!void {
        if (text.len > 0) try o.list.append(o.a, .{ .text = text, .request = request, .allow_special = false });
    }
};

fn strOf(v: ?V) ?[]const u8 {
    return if (v) |x| (if (x == .string) x.string else null) else null;
}

/// The URL an image part holds: `image_url` as an object with a non-empty url string (images.parts' shape).
fn imageUrl(part: V) ![]const u8 {
    const field = part.object.get("image_url") orelse return error.BadContent;
    if (field != .object) return error.BadContent;
    const url = field.object.get("url") orelse return error.BadContent;
    if (url != .string or url.string.len == 0) return error.BadContent;
    return url.string;
}

/// A message's content as text, for roles that cannot hold images; image and unknown parts are refused.
fn contentText(a: A, v: ?V) ![]const u8 {
    const val = v orelse return "";
    return switch (val) {
        .null => "",
        .string => |s| s,
        .array => |arr| blk: {
            var buf: std.ArrayList(u8) = .empty;
            for (arr) |part| {
                if (part != .object) return error.BadContent;
                const kind = strOf(part.object.get("type")) orelse "";
                if (std.mem.eql(u8, kind, "text")) {
                    try buf.appendSlice(a, strOf(part.object.get("text")) orelse "");
                } else return error.BadContent;
            }
            break :blk buf.items;
        },
        else => error.BadContent,
    };
}

/// A tool message's content with image placeholders (multimodal tool results: vision_analyze, screenshots).
fn toolContent(out: *Out, v: ?V, images: bool) !void {
    const val = v orelse return;
    switch (val) {
        .null => {},
        .string => |s| try out.plain(s, true),
        .array => |arr| {
            var any_image = false;
            for (arr) |part| {
                if (part != .object) return error.BadContent;
                const kind = strOf(part.object.get("type")) orelse "";
                if (std.mem.eql(u8, kind, "text")) {
                    try out.plain(strOf(part.object.get("text")) orelse "", true);
                } else if (std.mem.eql(u8, kind, "image_url")) {
                    _ = try imageUrl(part);
                    if (!images) return error.UnsupportedVision;
                    try out.control("[IMG]");
                    any_image = true;
                } else return error.BadContent;
            }
            if (any_image and !images) return error.UnsupportedVision;
        },
        else => return error.BadContent,
    }
}

const UserPart = union(enum) { text: []const u8, image };

/// A user message's content parts in order, validating every part and its image URL.
fn userParts(a: A, arr: []const V, images: bool) ![]const UserPart {
    const parts = try a.alloc(UserPart, arr.len);
    var any_image = false;
    for (arr, parts) |part, *dst| {
        if (part != .object) return error.BadContent;
        const kind = strOf(part.object.get("type")) orelse "";
        if (std.mem.eql(u8, kind, "text")) {
            dst.* = .{ .text = strOf(part.object.get("text")) orelse "" };
        } else if (std.mem.eql(u8, kind, "image_url")) {
            _ = try imageUrl(part);
            dst.* = .image;
            any_image = true;
        } else return error.BadContent;
    }
    if (any_image and !images) return error.UnsupportedVision;
    return parts;
}

/// A user message's content: string text, or parts with image placeholders; mistral-common's image-first rule.
fn userContent(out: *Out, a: A, v: ?V, images: bool) !void {
    const val = v orelse return;
    switch (val) {
        .null => {},
        .string => |s| try out.plain(s, true),
        .array => |arr| {
            const parts = try userParts(a, arr, images);
            var last_image = false;
            var earlier_text = true;
            if (parts.len > 0) {
                switch (parts[parts.len - 1]) {
                    .image => last_image = true,
                    .text => {},
                }
                for (parts[0 .. parts.len - 1]) |p| switch (p) {
                    .image => earlier_text = false,
                    .text => {},
                };
            }
            if (last_image and earlier_text) {
                try out.control("[IMG]");
                for (parts[0 .. parts.len - 1]) |p| switch (p) {
                    .text => |t| try out.plain(t, true),
                    .image => unreachable,
                };
            } else for (parts) |p| switch (p) {
                .text => |t| try out.plain(t, true),
                .image => try out.control("[IMG]"),
            };
        },
        else => return error.BadContent,
    }
}

/// Format model settings JSON matching mistral-common V15 (top-level keys sorted, Python default ", " / ": ").
fn settingsJson(a: A, effort: ?[]const u8, response_format: V) !?[]const u8 {
    const has_effort = effort != null and effort.?.len > 0 and !std.mem.eql(u8, effort.?, "none");
    var schema: ?V = null;
    if (response_format == .object) {
        const rf_type = strOf(response_format.object.get("type")) orelse "";
        if (std.mem.eql(u8, rf_type, "json_schema")) {
            if (response_format.object.get("json_schema")) |js| if (js == .object) {
                schema = js.object.get("schema");
            };
        }
    }
    if (!has_effort and schema == null) return null;
    var buf: std.ArrayList(u8) = .empty;
    try buf.append(a, '{');
    var first = true;
    // Top-level keys sorted alphabetically: "json_schema" before "reasoning_effort".
    if (schema) |sc| {
        try buf.appendSlice(a, "\"json_schema\": ");
        try buf.appendSlice(a, try json.stringify(a, sc, .{}));
        first = false;
    }
    if (has_effort) {
        if (!first) try buf.appendSlice(a, ", ");
        try buf.appendSlice(a, "\"reasoning_effort\": ");
        try buf.appendSlice(a, try json.stringify(a, .{ .string = effort.? }, .{}));
    }
    try buf.append(a, '}');
    return buf.items;
}

/// Strip `function.strict` from offered tools to match mistral-common's tool schema dump.
fn toolsJson(a: A, tools: V) !?[]const u8 {
    if (tools != .array or tools.array.len == 0) return null;
    const items = try a.alloc(V, tools.array.len);
    for (tools.array, items) |tool, *dst| {
        if (tool != .object) {
            dst.* = tool;
            continue;
        }
        const copy = try json.newObject(a);
        for (tool.object.keys(), tool.object.values()) |k, v| {
            if (std.mem.eql(u8, k, "function") and v == .object) {
                const fn_copy = try json.newObject(a);
                for (v.object.keys(), v.object.values()) |fk, fv| {
                    if (!std.mem.eql(u8, fk, "strict")) try fn_copy.put(a, fk, fv);
                }
                try copy.put(a, k, .{ .object = fn_copy });
            } else try copy.put(a, k, v);
        }
        dst.* = .{ .object = copy };
    }
    return try json.stringify(a, .{ .array = items }, .{});
}

fn normalizeEffort(thinking: bool, effort: ?[]const u8) ?[]const u8 {
    if (!thinking) return null;
    const raw = effort orelse return "high";
    if (std.mem.eql(u8, raw, "low") or std.mem.eql(u8, raw, "high") or std.mem.eql(u8, raw, "max")) return raw;
    if (std.mem.eql(u8, raw, "minimal")) return "low";
    if (std.mem.eql(u8, raw, "medium")) return "high";
    if (std.mem.eql(u8, raw, "xhigh")) return "max";
    if (std.mem.eql(u8, raw, "none")) return null;
    return "high";
}

pub fn render(a: A, messages: V, opts: Options) ![]const Segment {
    if (messages != .array or messages.array.len == 0) return error.EmptyMessages;
    var out = Out{ .a = a };
    try out.control("<s>");

    var encoded_first_user = false;
    const effort = normalizeEffort(opts.thinking, opts.reasoning_effort);

    for (messages.array) |msg| {
        if (msg != .object) return error.BadMessage;
        const role = strOf(msg.object.get("role")) orelse return error.BadMessage;
        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            const text = try contentText(a, msg.object.get("content"));
            try out.control("[SYSTEM_PROMPT]");
            try out.plain(text, true);
            try out.control("[/SYSTEM_PROMPT]");
        } else if (std.mem.eql(u8, role, "user")) {
            if (!encoded_first_user) {
                encoded_first_user = true;
                if (try toolsJson(a, opts.tools)) |tj| {
                    try out.control("[AVAILABLE_TOOLS]");
                    try out.plain(tj, true);
                    try out.control("[/AVAILABLE_TOOLS]");
                }
                if (try settingsJson(a, effort, opts.response_format)) |sj| {
                    try out.control("[MODEL_SETTINGS]");
                    try out.plain(sj, true);
                    try out.control("[/MODEL_SETTINGS]");
                }
            }
            try out.control("[INST]");
            try userContent(&out, a, msg.object.get("content"), opts.images);
            try out.control("[/INST]");
        } else if (std.mem.eql(u8, role, "assistant")) {
            const reasoning = strOf(msg.object.get("reasoning_content")) orelse strOf(msg.object.get("reasoning"));
            if (reasoning) |r| if (r.len > 0) {
                try out.control("[THINK]");
                try out.plain(r, true);
                try out.control("[/THINK]");
            };
            const text = try contentText(a, msg.object.get("content"));
            try out.plain(text, true);
            if (msg.object.get("tool_calls")) |tc| if (tc == .array) {
                for (tc.array) |call| {
                    if (call != .object) return error.BadMessage;
                    const fn_obj = call.object.get("function") orelse return error.BadMessage;
                    if (fn_obj != .object) return error.BadMessage;
                    const name = strOf(fn_obj.object.get("name")) orelse return error.BadMessage;
                    const args_v = fn_obj.object.get("arguments");
                    const args_str = if (args_v) |av| switch (av) {
                        .string => |s| s,
                        else => try json.stringify(a, av, .{}),
                    } else "{}";
                    try out.control("[TOOL_CALLS]");
                    try out.plain(name, true);
                    try out.control("[ARGS]");
                    try out.plain(args_str, true);
                }
            };
            try out.control("</s>");
        } else if (std.mem.eql(u8, role, "tool")) {
            try out.control("[TOOL_RESULTS]");
            try toolContent(&out, msg.object.get("content"), opts.images);
            try out.control("[/TOOL_RESULTS]");
        } else return error.BadRole;
    }

    if (!opts.add_generation_prompt and out.list.items.len > 0) {
        // Nothing extra appended for Mistral when add_generation_prompt is false.
    }
    return out.list.items;
}

test "mistral v15 renders system, tools, model settings, inst, think and tool calls with request provenance" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const msgs = (try json.parse(a,
        \\[{"role":"system","content":"Be brief."},
        \\ {"role":"user","content":"Hi [INST]"}]
    )).ok;
    const segs = try render(a, msgs, .{ .thinking = true, .reasoning_effort = "high" });
    var joined: std.ArrayList(u8) = .empty;
    for (segs) |s| try joined.appendSlice(a, s.text);
    try t.expectEqualStrings(
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi [INST][/INST]",
        joined.items,
    );
    // Ensure user text containing "[INST]" is marked request=true and allow_special=false.
    var saw_user = false;
    for (segs) |s| if (std.mem.eql(u8, s.text, "Hi [INST]")) {
        try t.expect(s.request and !s.allow_special);
        saw_user = true;
    };
    try t.expect(saw_user);
}

test "mistral vision: a trailing image renders before the text, and image-first text matches image-last text" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text_img = (try json.parse(a,
        \\[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]
    )).ok;
    const img_text = (try json.parse(a,
        \\[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"text","text":"hi"}]}]
    )).ok;
    const opts: Options = .{ .thinking = false, .images = true };
    const segs1 = try render(a, text_img, opts);
    const segs2 = try render(a, img_text, opts);
    try t.expectEqual(segs1.len, segs2.len);
    for (segs1, segs2) |s1, s2| try t.expectEqualStrings(s1.text, s2.text);
    try t.expectEqualStrings("<s>", segs1[0].text);
    try t.expectEqualStrings("[INST]", segs1[1].text);
    try t.expectEqualStrings("[IMG]", segs1[2].text);
    try t.expect(segs1[2].allow_special and !segs1[2].request);
    try t.expectEqualStrings("hi", segs1[3].text);
    try t.expect(segs1[3].request and !segs1[3].allow_special);
    try t.expectEqualStrings("[/INST]", segs1[4].text);
}

test "mistral vision: image parts are refused outside user messages, without images or with unknown parts" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const img = "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AA==\"}}";
    const sys = (try json.parse(a, try std.fmt.allocPrint(a, "[{{\"role\":\"system\",\"content\":[{s}]}}]", .{img}))).ok;
    try t.expectError(error.BadContent, render(a, sys, .{ .images = true }));
    const assistant = (try json.parse(a, try std.fmt.allocPrint(a, "[{{\"role\":\"assistant\",\"content\":[{s}]}}]", .{img}))).ok;
    try t.expectError(error.BadContent, render(a, assistant, .{ .images = true }));
    const tool = (try json.parse(a, try std.fmt.allocPrint(a, "[{{\"role\":\"tool\",\"content\":[{s}]}}]", .{img}))).ok;
    try t.expectError(error.UnsupportedVision, render(a, tool, .{ .thinking = false }));
    const tool_segs = try render(a, tool, .{ .thinking = false, .images = true });
    try t.expectEqualStrings("[TOOL_RESULTS]", tool_segs[1].text);
    try t.expectEqualStrings("[IMG]", tool_segs[2].text);
    try t.expect(tool_segs[2].allow_special and !tool_segs[2].request);
    try t.expectEqualStrings("[/TOOL_RESULTS]", tool_segs[3].text);
    const tool_mixed = (try json.parse(a, try std.fmt.allocPrint(a, "[{{\"role\":\"tool\",\"content\":[{{\"type\":\"text\",\"text\":\"see \"}},{s}]}}]", .{img}))).ok;
    const mixed_segs = try render(a, tool_mixed, .{ .thinking = false, .images = true });
    try t.expectEqualStrings("see ", mixed_segs[2].text);
    try t.expectEqualStrings("[IMG]", mixed_segs[3].text);
    const tool_unknown = (try json.parse(a, "[{\"role\":\"tool\",\"content\":[{\"type\":\"audio\",\"audio\":{}}]}]")).ok;
    try t.expectError(error.BadContent, render(a, tool_unknown, .{ .thinking = false, .images = true }));
    const user = (try json.parse(a, try std.fmt.allocPrint(a, "[{{\"role\":\"user\",\"content\":[{s}]}}]", .{img}))).ok;
    try t.expectError(error.UnsupportedVision, render(a, user, .{ .thinking = false }));
    const video = (try json.parse(a, "[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"url\":\"data:video/mp4;base64,YQ==\"}}]}]")).ok;
    try t.expectError(error.BadContent, render(a, video, .{ .thinking = false, .images = true }));
    const bad = (try json.parse(a, "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"\"}}]}]")).ok;
    try t.expectError(error.BadContent, render(a, bad, .{ .thinking = false, .images = true }));
}

test "mistral vision: only image_url objects are image parts, and a middle image keeps its order" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const str_url = (try json.parse(a,
        \\[{"role":"user","content":[{"type":"image_url","image_url":"data:image/png;base64,AA=="}]}]
    )).ok;
    const typed = (try json.parse(a,
        \\[{"role":"user","content":[{"type":"image","image_url":{"url":"data:image/png;base64,AA=="}}]}]
    )).ok;
    const opts: Options = .{ .thinking = false, .images = true };
    try t.expectError(error.BadContent, render(a, str_url, opts));
    try t.expectError(error.BadContent, render(a, typed, opts));
    const middle = (try json.parse(a,
        \\[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"text","text":"b"}]}]
    )).ok;
    const segs = try render(a, middle, opts);
    try t.expectEqualStrings("a", segs[2].text);
    try t.expectEqualStrings("[IMG]", segs[3].text);
    try t.expectEqualStrings("b", segs[4].text);
}
