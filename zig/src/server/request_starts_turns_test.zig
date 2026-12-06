//! Six actual chat preparations keep each history end, even when turns are closer than the default chunk minimum.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const fixture = @import("control_tokens_fixture.zig");
const HfText = @import("hf_text.zig").HfText;
const Server = @import("server.zig").Server;
const chat = @import("chat.zig");
const openai = @import("openai.zig");
const pc = api.prompt_cache;
const a = std.testing.allocator;
const t = std.testing;

const Fake = struct {
    at: u32 = 0,
    sum: u64 = 0,
    saves: usize = 0,
    minimum: u32,
    const Saved = struct { at: u32, sum: u64 };
    fn engine(f: *@This()) api.Engine {
        return .{ .ctx = f, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(ptr: *anyopaque) api.Info {
        const f: *@This() = @ptrCast(@alignCast(ptr));
        var out: api.Info = .{ .context_window = 32768, .prefill_step = 4096, .prompt_cache = true };
        if (@hasField(api.Info, "prefill_min_chunk")) out.prefill_min_chunk = f.minimum;
        return out;
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return @sizeOf(Saved);
    }
    fn save(ptr: *anyopaque, _: ?*anyopaque, at: u32) !pc.Saved {
        const f: *@This() = @ptrCast(@alignCast(ptr));
        try t.expectEqual(at, f.at);
        const s = try a.create(Saved);
        s.* = .{ .at = at, .sum = f.sum };
        f.saves += 1;
        return s;
    }
    fn restore(ptr: *anyopaque, _: ?*anyopaque, saved: pc.Saved) !void {
        const f: *@This() = @ptrCast(@alignCast(ptr));
        const s: *Saved = @ptrCast(@alignCast(saved));
        f.at = s.at;
        f.sum = s.sum;
    }
    fn drop(_: *anyopaque, saved: pc.Saved) void {
        a.destroy(@as(*Saved, @ptrCast(@alignCast(saved))));
    }
    fn snapshots(f: *@This()) pc.Snapshots {
        return .{ .ptr = f, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } };
    }
};
const Never = struct {
    pub fn check(_: @This()) bool {
        return false;
    }
};
fn fresh(ids: []const u32) u64 {
    var sum: u64 = 0;
    for (ids) |id| sum = sum *% 31 +% id;
    return sum;
}
fn message(alloc: std.mem.Allocator, role: []const u8, content: []const u8) !json.Value {
    const out = try json.newObject(alloc);
    try out.put(alloc, "role", .{ .string = role });
    try out.put(alloc, "content", .{ .string = content });
    return .{ .object = out };
}

test "turn starts: native metadata reaches six chat histories and a one-slot kept store" {
    for ([_]u32{ 256, 1 }) |minimum| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const alloc = arena.allocator();
        var files = try fixture.Fixture.init(alloc, 0);
        defer files.deinit();
        var problem: []const u8 = "";
        const hf = try HfText.load(alloc, t.io, files.path, null, alloc, &problem);
        defer hf.deinit();
        var f: Fake = .{ .minimum = minimum };
        const srv = try Server.init(alloc, t.io, f.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false }, null);
        defer srv.deinit();
        var store = pc.Store.init(a, f.snapshots(), .{ .planned = true, .grid = 4096, .min_prompt = 0 }, @sizeOf(Fake.Saved));
        defer store.deinit();
        store.most = 1;
        var messages: std.ArrayList(json.Value) = .empty;
        const document = try alloc.alloc(u8, 1450);
        @memset(document, 'x');
        try messages.append(alloc, try message(alloc, "user", document));
        var previous: u32 = 0;
        var first: u32 = 0;
        for (0..6) |turn| {
            const body = try json.newObject(alloc);
            try body.put(alloc, "messages", .{ .array = messages.items });
            try body.put(alloc, "max_tokens", try json.intValue(alloc, 1));
            var cx: errors.Cx = .{ .a = alloc };
            const input = try openai.chatInput(srv, &cx, .{ .object = body });
            const prepared = try chat.prepare(srv, &cx, input, Never{});
            defer srv.release(prepared.preparing, prepared.request);
            const r = prepared.request;
            if (turn == 0) first = r.history_len;
            if (turn > 0) try t.expect(r.history_len > previous and r.history_len - first < 256);
            const plan = try store.beginUser(alloc, r.prompt, r.history_len, r.rewind_len, r.user_end, r.shared_prefixes, r.chunks, null, r.decode_spans);
            try t.expectEqual(if (turn == 0) 0 else if (minimum == 1) previous else first, plan.from);
            const wanted = if (minimum == 1) r.history_len else first;
            if (minimum == 1 or turn == 0) try t.expectEqualSlices(u32, &.{wanted}, plan.marks);
            if (plan.from == 0) {
                f.at = 0;
                f.sum = 0;
            }
            while (f.at < r.prompt.len) {
                f.sum = f.sum *% 31 +% r.prompt[f.at];
                f.at += 1;
                if (std.mem.indexOfScalar(u32, plan.marks, f.at) != null) try t.expect(store.keep(r.prompt, f.at, null, r.chunks, r.decode_spans));
            }
            try t.expectEqual(fresh(r.prompt), f.sum);
            try t.expectEqual(@as(usize, 1), store.entries.items.len);
            try t.expectEqual(wanted, store.entries.items[0].at);
            try t.expect(store.held <= store.budget);
            previous = r.history_len;
            try messages.append(alloc, try message(alloc, "assistant", "Fixed reply."));
            try messages.append(alloc, try message(alloc, "user", "Next question?"));
        }
        try t.expectEqual(@as(usize, if (minimum == 1) 6 else 1), f.saves);
    }
}

// A minimal reasoning wrapper exercises production Jinja/tokenization without a checkpoint or borrowed template.
const reasoning_template =
    "{% for m in messages %}<|im_start|>{{ m.role }}\n" ++
    "{% if m.role == 'assistant' %}<think>\n{{ m.reasoning_content | default('') }}\n</think>\n\n{% endif %}" ++
    "{{ m.content }}<|im_end|>\n{% endfor %}" ++
    "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}";

test "turn starts: dropped reasoning shares the user end but not the reply endpoint" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    var files = try fixture.Fixture.init(alloc, 0);
    defer files.deinit();
    try files.tmp.dir.writeFile(t.io, .{ .sub_path = "chat_template.jinja", .data = reasoning_template });
    var problem: []const u8 = "";
    const hf = try HfText.load(alloc, t.io, files.path, null, alloc, &problem);
    defer hf.deinit();
    var f: Fake = .{ .minimum = 1 };
    const srv = try Server.init(alloc, t.io, f.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    const user = try message(alloc, "user", "A long document and its question.");
    var initial = [_]json.Value{user};
    var cx: errors.Cx = .{ .a = alloc };
    const prompt = @import("prompt.zig");
    const before = try prompt.prepare(srv, &cx, .{ .messages = .{ .array = &initial }, .fields = .null }, true, null);
    try t.expectEqual(before.history_len, before.user_end);
    try t.expect(before.history_len > 0 and before.history_len < before.ids.len);
    var endpoints: [2][]const u32 = undefined;
    for ([_]bool{ false, true }, 0..) |kept, i| {
        const reply = try message(alloc, "assistant", "Fixed reply.");
        if (kept) try reply.object.put(alloc, "reasoning_content", .{ .string = "Retained reasoning." });
        var messages = [_]json.Value{ user, reply, try message(alloc, "user", "Next question?") };
        const later = try prompt.prepare(srv, &cx, .{ .messages = .{ .array = &messages }, .fields = .null }, true, null);
        try t.expectEqualSlices(u32, before.ids[0..before.history_len], later.ids[0..before.history_len]);
        endpoints[i] = later.ids;
    }
    const same = std.mem.indexOfDiff(u32, endpoints[0], endpoints[1]).?;
    try t.expect(same >= before.history_len and same < endpoints[1].len);
}

test "cache_control breakpoints: shared workspace checkpoint survives and resumes branched subagent" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    var files = try fixture.Fixture.init(alloc, 0);
    defer files.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(alloc, t.io, files.path, null, alloc, &problem);
    defer hf.deinit();
    var f: Fake = .{ .minimum = 1 };
    const srv = try Server.init(alloc, t.io, f.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false }, null);
    defer srv.deinit();
    var store = pc.Store.init(a, f.snapshots(), .{ .planned = false, .min_prompt = 0 }, 8 * @sizeOf(Fake.Saved));
    defer store.deinit();

    // Turn 1: system + workspace context (marked cache_control) + assistant + user turn 1
    const cc = try json.newObject(alloc);
    try cc.put(alloc, "type", .{ .string = "ephemeral" });
    const ws_msg = try json.newObject(alloc);
    try ws_msg.put(alloc, "role", .{ .string = "user" });
    try ws_msg.put(alloc, "content", .{ .string = "workspace repo context and memory block" });
    try ws_msg.put(alloc, "cache_control", .{ .object = cc });

    var msgs1: std.ArrayList(json.Value) = .empty;
    try msgs1.append(alloc, try message(alloc, "system", "hermes harness system prompt"));
    try msgs1.append(alloc, .{ .object = ws_msg });
    try msgs1.append(alloc, try message(alloc, "assistant", "acknowledged workspace context"));
    try msgs1.append(alloc, try message(alloc, "user", "task A: inspect file foo"));

    const body1 = try json.newObject(alloc);
    try body1.put(alloc, "messages", .{ .array = msgs1.items });
    try body1.put(alloc, "max_tokens", try json.intValue(alloc, 1));
    var cx1: errors.Cx = .{ .a = alloc };
    const prep1 = try chat.prepare(srv, &cx1, try openai.chatInput(srv, &cx1, .{ .object = body1 }), Never{});
    defer srv.release(prep1.preparing, prep1.request);
    const r1 = prep1.request;

    // Explicit cache_control breakpoint must appear in shared_prefixes.
    try t.expect(r1.shared_prefixes.len >= 1);
    const bp_at = r1.shared_prefixes[0];
    try t.expect(bp_at > 0 and bp_at < r1.history_len);

    const plan1 = try store.beginUser(alloc, r1.prompt, r1.history_len, r1.rewind_len, r1.user_end, r1.shared_prefixes, r1.chunks, null, r1.decode_spans);
    try t.expectEqual(@as(u32, 0), plan1.from);
    try t.expect(std.mem.indexOfScalar(u32, plan1.marks, bp_at) != null);
    f.at = 0;
    f.sum = 0;
    for (r1.prompt) |tok| {
        f.at += 1;
        f.sum = f.sum *% 31 +% tok;
        if (std.mem.indexOfScalar(u32, plan1.marks, f.at) != null) {
            try t.expect(store.keep(r1.prompt, f.at, null, r1.chunks, r1.decode_spans));
        }
    }

    // Branched subagent (Anthropic /v1/messages path): same system + workspace context, different follow-up!
    const anth_raw = (try json.parse(alloc,
        \\{
        \\  "model": "m",
        \\  "max_tokens": 1,
        \\  "system": "hermes harness system prompt",
        \\  "messages": [
        \\    {"role": "user", "content": [{"type": "text", "text": "workspace repo context and memory block", "cache_control": {"type": "ephemeral"}}]},
        \\    {"role": "assistant", "content": "different subagent reply"},
        \\    {"role": "user", "content": "task B: run unit tests"}
        \\  ]
        \\}
    )).ok;
    var cx2: errors.Cx = .{ .a = alloc };
    const anth_chat = try @import("anthropic_translate.zig").translate(&cx2, anth_raw, false);
    const prep2 = try chat.prepare(srv, &cx2, try openai.chatInput(srv, &cx2, anth_chat), Never{});
    defer srv.release(prep2.preparing, prep2.request);
    const r2 = prep2.request;
    const plan2 = try store.beginUser(alloc, r2.prompt, r2.history_len, r2.rewind_len, r2.user_end, r2.shared_prefixes, r2.chunks, null, r2.decode_spans);

    // Must resume directly from the shared workspace breakpoint!
    try t.expectEqual(bp_at, plan2.from);
}
