//! Mistral Tekken v15 tokenizer and chat renderer behind the server's provenance-aware model_text.Text interface.
const std = @import("std");
const tokenizer = @import("tokenizer");
const json = @import("json");
const mt = @import("model_text.zig");
const prompt = @import("mistral_prompt.zig");
const A = std.mem.Allocator;
const Tekken = tokenizer.tekken.Tekken;

pub const MistralText = struct {
    gpa: A,
    arena: std.heap.ArenaAllocator,
    tok: Tekken,
    eos: [1]u32 = .{2},
    vocab_lookup: std.StringHashMapUnmanaged(u32) = .empty,

    pub fn load(gpa: A, io: std.Io, dir: []const u8) !*MistralText {
        const t = try gpa.create(MistralText);
        errdefer gpa.destroy(t);
        t.* = .{ .gpa = gpa, .arena = .init(gpa), .tok = undefined };
        errdefer t.arena.deinit();
        const a = t.arena.allocator();
        t.tok = try Tekken.load(io, gpa, dir);
        errdefer t.tok.deinit();
        t.eos[0] = t.tok.specialId("</s>") orelse 2;
        for (t.tok.specials.items, 0..) |sp, id| {
            try t.vocab_lookup.put(a, sp.text, @intCast(id));
        }
        return t;
    }

    pub fn deinit(t: *MistralText) void {
        t.tok.deinit();
        t.arena.deinit();
        t.gpa.destroy(t);
    }

    pub fn identity(t: *const MistralText) [32]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("mistral-tekken-v15-segments-v1");
        var meta: [8]u8 = undefined;
        std.mem.writeInt(u32, meta[0..4], t.tok.num_special, .little);
        std.mem.writeInt(u32, meta[4..8], t.tok.vocab_size, .little);
        h.update(&meta);
        for (t.tok.specials.items) |sp| {
            var size: [8]u8 = undefined;
            std.mem.writeInt(u64, &size, sp.text.len, .little);
            h.update(&size);
            h.update(sp.text);
            h.update(&.{@intFromBool(sp.is_control)});
        }
        for (t.tok.vocab.items) |piece| {
            var size: [8]u8 = undefined;
            std.mem.writeInt(u64, &size, piece.len, .little);
            h.update(&size);
            h.update(piece);
        }
        h.update(std.mem.sliceAsBytes(&t.eos));
        return h.finalResult();
    }

    pub fn text(t: *MistralText) mt.Text {
        return .{ .ctx = t, .vtable = &.{
            .format = .mistral,
            .encode = encode,
            .encode_plain = plain,
            .encode_masked = masked,
            .decode = decode,
            .token_id = tokenId,
            .token_string = tokenString,
            .token_bytes = tokenBytes,
            .vocab_size = vocab,
            .eos_ids = eosIds,
            .render = render,
            .template_source = source,
            .special = special,
            .added = added,
        } };
    }

    fn self(ctx: *anyopaque) *MistralText {
        return @ptrCast(@alignCast(ctx));
    }

    fn encoded(ctx: *anyopaque, a: A, s: []const u8, allow: bool) mt.Error![]u32 {
        if (!std.unicode.utf8ValidateSlice(s)) return error.Template;
        const t = self(ctx);
        const res = if (allow) t.tok.encodeWithSpecials(a, s) else t.tok.encodeOrdinary(a, s);
        return res catch |err| if (err == error.OutOfMemory) error.OutOfMemory else error.Template;
    }

    fn encode(ctx: *anyopaque, a: A, s: []const u8, add_special: bool) mt.Error![]u32 {
        const body = try encoded(ctx, a, s, true);
        if (!add_special) return body;
        defer a.free(body);
        const bos = self(ctx).tok.specialId("<s>") orelse 1;
        const out = try a.alloc(u32, body.len + 1);
        out[0] = bos;
        @memcpy(out[1..], body);
        return out;
    }

    fn plain(ctx: *anyopaque, a: A, s: []const u8) mt.Error![]u32 {
        return encoded(ctx, a, s, false);
    }

    fn masked(ctx: *anyopaque, a: A, s: []const u8, spans: []const mt.Span, problem: *[]const u8) mt.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        var pos: usize = 0;
        for (spans) |span| {
            if (span[0] < pos or span[1] <= span[0] or span[1] > s.len) {
                problem.* = "invalid Mistral request byte provenance";
                return error.Template;
            }
            const control = try encoded(ctx, a, s[pos..span[0]], true);
            defer a.free(control);
            try out.appendSlice(a, control);
            const data = try encoded(ctx, a, s[span[0]..span[1]], false);
            defer a.free(data);
            try out.appendSlice(a, data);
            pos = span[1];
        }
        const rest = try encoded(ctx, a, s[pos..], true);
        defer a.free(rest);
        try out.appendSlice(a, rest);
        return out.toOwnedSlice(a);
    }

    fn decode(ctx: *anyopaque, a: A, ids: []const u32) A.Error![]u8 {
        return self(ctx).tok.decodeAlloc(a, ids, true);
    }

    fn tokenId(ctx: *anyopaque, piece: []const u8) ?u32 {
        const t = self(ctx);
        if (t.vocab_lookup.get(piece)) |id| return id;
        if (t.tok.ranks.get(piece)) |rank| return rank + t.tok.num_special;
        return null;
    }

    fn tokenString(ctx: *anyopaque, a: A, id: u32) A.Error![]u8 {
        return self(ctx).tok.tokenString(a, id);
    }

    fn tokenBytes(ctx: *anyopaque, a: A, id: u32) A.Error!?[]u8 {
        return if (self(ctx).tok.tokenBytes(id)) |b| try a.dupe(u8, b) else null;
    }

    fn vocab(ctx: *anyopaque) u32 {
        return self(ctx).tok.vocab_size;
    }

    fn eosIds(ctx: *anyopaque) []const u32 {
        return &self(ctx).eos;
    }

    fn added(ctx: *anyopaque, id: u32) bool {
        return self(ctx).tok.isSpecial(id);
    }

    fn special(ctx: *anyopaque, id: u32) bool {
        return self(ctx).tok.isControl(id);
    }

    fn source(_: *anyopaque) []const u8 {
        return "enable_thinking reasoning_effort [\"low\",\"high\",\"max\"] native Mistral Tekken v15";
    }

    fn render(ctx: *anyopaque, a: A, messages: json.Value, options: mt.RenderOptions, problem: *[]const u8) mt.Error!mt.Rendered {
        const t = self(ctx);
        const segments = prompt.render(a, messages, .{
            .thinking = options.enable_thinking,
            .add_generation_prompt = options.add_generation_prompt,
            .reasoning_effort = if (options.enable_thinking) options.reasoning_effort orelse t.tok.default_effort else null,
            .tools = options.tools orelse .null,
            .response_format = options.response_format orelse .null,
            .images = options.images,
        }) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            problem.* = if (err == error.UnsupportedVision)
                "NemoChonk image input needs --vision: serve with --vision to send images"
            else
                try std.fmt.allocPrint(a, "Mistral v15 cannot render this request ({s})", .{@errorName(err)});
            return error.Template;
        };
        var bytes: std.ArrayList(u8) = .empty;
        var spans: std.ArrayList(mt.Span) = .empty;
        const cuts = try a.alloc(mt.Segment, segments.len);
        for (segments, cuts) |s, *cut| {
            const start = bytes.items.len;
            try bytes.appendSlice(a, s.text);
            cut.* = .{ .end = bytes.items.len, .allow_special = s.allow_special };
            if (s.request) try spans.append(a, .{ start, bytes.items.len });
        }
        return .{ .text = bytes.items, .spans = spans.items, .segments = cuts };
    }
};
