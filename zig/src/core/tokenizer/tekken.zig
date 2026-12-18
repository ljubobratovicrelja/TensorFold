//! Mistral Tekken tokenizer (tekken.json v15): base64 BPE ranks + leading control/special tokens + Tekken split regex.
const std = @import("std");
const unicode = @import("unicode.zig");
const Allocator = std.mem.Allocator;

const Cat = unicode.Category;

fn inCats(cp: u21, mask: u32) bool {
    return unicode.bit(unicode.category(cp)) & mask != 0;
}

const upper_mask = unicode.bit(Cat.Lu) | unicode.bit(Cat.Lt) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;
const lower_mask = unicode.bit(Cat.Ll) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;

fn upperish(cp: u21) bool {
    return inCats(cp, upper_mask);
}

fn lowerish(cp: u21) bool {
    return inCats(cp, lower_mask);
}

fn isNumber(cp: u21) bool {
    return inCats(cp, unicode.number);
}

fn isLead(cp: u21) bool {
    return cp != '\r' and cp != '\n' and !inCats(cp, unicode.letter | unicode.number);
}

fn isPunct(cp: u21) bool {
    return !unicode.isSpace(cp) and !inCats(cp, unicode.letter | unicode.number);
}

fn isCrLf(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

fn isCrLfSlash(cp: u21) bool {
    return cp == '\r' or cp == '\n' or cp == '/';
}

const Text = struct {
    s: []const u8,

    fn at(t: Text, i: usize) ?struct { cp: u21, len: usize } {
        if (i >= t.s.len) return null;
        const r = unicode.scan(t.s, i);
        return .{ .cp = r.cp orelse 0xFFFD, .len = r.len };
    }

    fn run(t: Text, i: usize, comptime f: fn (u21) bool) usize {
        var j = i;
        while (t.at(j)) |c| {
            if (!f(c.cp)) break;
            j += c.len;
        }
        return j;
    }

    fn is(t: Text, i: usize, comptime f: fn (u21) bool) ?usize {
        const c = t.at(i) orelse return null;
        return if (f(c.cp)) i + c.len else null;
    }
};

/// U* L+ from j with regex backtracking: past the U run if L follows, else up to the last char that is also L.
fn upperThenLower(t: Text, j: usize) ?usize {
    var p = j;
    var last_both: ?usize = null;
    while (t.at(p)) |c| {
        if (!upperish(c.cp)) break;
        if (lowerish(c.cp)) last_both = p + c.len;
        p += c.len;
    }
    if (t.is(p, lowerish) != null) return t.run(p, lowerish);
    return last_both;
}

/// U+ L* from j; null when no U starts it.
fn upperRun(t: Text, j: usize) ?usize {
    const e = t.run(j, upperish);
    return if (e == j) null else t.run(e, lowerish);
}

/// Tekken v15 split pattern: words, right-aligned 3-digit numbers, punctuation with trailing CR/LF/slash, spaces.
fn piece(t: Text, i: usize) ?usize {
    const c = t.at(i) orelse return null;
    inline for (.{ upperThenLower, upperRun }) |word| {
        if (isLead(c.cp)) if (word(t, i + c.len)) |e| return e;
        if (word(t, i)) |e| return e;
    }
    if (isNumber(c.cp)) {
        // Count consecutive \p{N} code points so right-aligned 3-digit grouping matches the lookahead.
        var count: usize = 0;
        var j = i;
        while (t.at(j)) |d| {
            if (!isNumber(d.cp)) break;
            count += 1;
            j += d.len;
        }
        const rem = count % 3;
        const take: usize = if (rem == 0) 3 else rem;
        var end = i;
        for (0..take) |_| end += t.at(end).?.len;
        return end;
    }
    if (c.cp == ' ') if (t.is(i + 1, isPunct) != null) return t.run(t.run(i + 1, isPunct), isCrLfSlash);
    if (isPunct(c.cp)) return t.run(t.run(i, isPunct), isCrLfSlash);
    if (!unicode.isSpace(c.cp)) return null;
    const w = t.run(i, unicode.isSpace);
    var last_nl: ?usize = null;
    var j = i;
    while (j < w) {
        const d = t.at(j).?;
        if (isCrLf(d.cp)) last_nl = j + d.len;
        j += d.len;
    }
    if (last_nl) |e| return e;
    if (w == t.s.len) return w;
    var prev = i;
    j = i;
    while (j < w) {
        prev = j;
        j += t.at(j).?.len;
    }
    return if (prev > i) prev else w;
}

pub const Special = struct {
    text: []const u8,
    is_control: bool,
};

pub const Tekken = struct {
    a: Allocator,
    arena: std.heap.ArenaAllocator,
    num_special: u32 = 0,
    vocab_size: u32 = 0,
    /// Maps ordinary byte piece -> BPE rank (token ID = rank + num_special).
    ranks: std.StringHashMapUnmanaged(u32) = .empty,
    /// Indexed by BPE rank (0 .. vocab_size - num_special - 1).
    vocab: std.ArrayList([]const u8) = .empty,
    /// Indexed by special token ID (0 .. num_special - 1).
    specials: std.ArrayList(Special) = .empty,
    special_by_str: std.StringHashMapUnmanaged(u32) = .empty,
    default_effort: []const u8 = "high",

    pub fn load(io: std.Io, a: Allocator, dir: []const u8) !Tekken {
        const path = try std.fs.path.join(a, &.{ dir, "tekken.json" });
        defer a.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(128 << 20));
        defer a.free(bytes);
        return loadBytes(a, bytes);
    }

    pub fn loadBytes(a: Allocator, json_bytes: []const u8) !Tekken {
        var t = Tekken{ .a = a, .arena = .init(a) };
        errdefer t.deinit();
        const aa = t.arena.allocator();

        var parsed = try std.json.parseFromSlice(std.json.Value, a, json_bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadTekken;
        const root = parsed.value.object;

        const cfg_val = root.get("config") orelse return error.BadTekken;
        if (cfg_val != .object) return error.BadTekken;
        const cfg = cfg_val.object;
        const num_special_v = cfg.get("default_num_special_tokens") orelse return error.BadTekken;
        const vocab_v = cfg.get("default_vocab_size") orelse cfg.get("num_vocab_tokens") orelse return error.BadTekken;
        if (num_special_v != .integer or vocab_v != .integer) return error.BadTekken;
        if (num_special_v.integer <= 0 or vocab_v.integer <= num_special_v.integer) return error.BadTekken;
        t.num_special = @intCast(num_special_v.integer);
        t.vocab_size = @intCast(vocab_v.integer);

        if (root.get("model_settings_builder")) |msb| if (msb == .object) {
            if (msb.object.get("reasoning_effort")) |re| if (re == .object) {
                if (re.object.get("default")) |def| if (def == .string and def.string.len > 0) {
                    t.default_effort = try aa.dupe(u8, def.string);
                };
            };
        };

        try t.specials.ensureTotalCapacityPrecise(a, t.num_special);
        for (0..t.num_special) |i| {
            const name = try std.fmt.allocPrint(aa, "<SPECIAL_{d}>", .{i});
            t.specials.appendAssumeCapacity(.{ .text = name, .is_control = true });
        }
        if (root.get("special_tokens")) |st_val| {
            if (st_val != .array) return error.BadTekken;
            for (st_val.array.items) |item| {
                if (item != .object) return error.BadTekken;
                const rank_v = item.object.get("rank") orelse return error.BadTekken;
                const str_v = item.object.get("token_str") orelse return error.BadTekken;
                const ctrl_v = item.object.get("is_control");
                if (rank_v != .integer or str_v != .string) return error.BadTekken;
                if (rank_v.integer < 0 or rank_v.integer >= t.num_special) continue;
                const id: u32 = @intCast(rank_v.integer);
                const dup = try aa.dupe(u8, str_v.string);
                const is_ctrl = if (ctrl_v) |cv| (if (cv == .bool) cv.bool else true) else true;
                t.specials.items[id] = .{ .text = dup, .is_control = is_ctrl };
                try t.special_by_str.put(a, dup, id);
            }
        }
        for (t.specials.items, 0..) |sp, i| {
            if (!t.special_by_str.contains(sp.text)) try t.special_by_str.put(a, sp.text, @intCast(i));
        }

        const vocab_val = root.get("vocab") orelse return error.BadTekken;
        if (vocab_val != .array) return error.BadTekken;
        const max_ordinary: usize = t.vocab_size - t.num_special;
        const n_vocab = @min(vocab_val.array.items.len, max_ordinary);
        try t.vocab.ensureTotalCapacityPrecise(a, n_vocab);
        try t.ranks.ensureTotalCapacity(a, @intCast(n_vocab));
        for (0..n_vocab) |_| t.vocab.appendAssumeCapacity(&.{});

        var total_bytes: usize = 0;
        for (vocab_val.array.items[0..n_vocab]) |item| {
            if (item != .object) return error.BadTekken;
            const b64 = item.object.get("token_bytes") orelse return error.BadTekken;
            if (b64 != .string) return error.BadTekken;
            total_bytes += std.base64.standard.Decoder.calcSizeForSlice(b64.string) catch return error.BadTekken;
        }
        const storage = try aa.alloc(u8, total_bytes);
        var at: usize = 0;
        for (vocab_val.array.items[0..n_vocab]) |item| {
            const rank_v = item.object.get("rank") orelse return error.BadTekken;
            const b64 = item.object.get("token_bytes") orelse return error.BadTekken;
            if (rank_v != .integer or rank_v.integer < 0 or rank_v.integer >= n_vocab) return error.BadTekken;
            const rank: u32 = @intCast(rank_v.integer);
            const n = std.base64.standard.Decoder.calcSizeForSlice(b64.string) catch return error.BadTekken;
            try std.base64.standard.Decoder.decode(storage[at .. at + n], b64.string);
            const slice = storage[at .. at + n];
            at += n;
            t.vocab.items[rank] = slice;
            t.ranks.putAssumeCapacity(slice, rank);
        }
        for (0..256) |b| if (!t.ranks.contains(&.{@as(u8, @intCast(b))})) return error.BadTekken;
        return t;
    }

    pub fn deinit(t: *Tekken) void {
        t.special_by_str.deinit(t.a);
        t.specials.deinit(t.a);
        t.vocab.deinit(t.a);
        t.ranks.deinit(t.a);
        t.arena.deinit();
    }

    pub fn specialId(t: *const Tekken, name: []const u8) ?u32 {
        return t.special_by_str.get(name);
    }

    pub fn isSpecial(t: *const Tekken, id: u32) bool {
        return id < t.num_special;
    }

    pub fn isControl(t: *const Tekken, id: u32) bool {
        return id < t.specials.items.len and t.specials.items[id].is_control;
    }

    fn bpe(t: *const Tekken, a: Allocator, p: []const u8, out: *std.ArrayList(u32)) !void {
        if (t.ranks.get(p)) |r| return out.append(a, r + t.num_special);
        const none = std.math.maxInt(u32);
        var starts: std.ArrayList(usize) = .empty;
        defer starts.deinit(a);
        var rank: std.ArrayList(u32) = .empty;
        defer rank.deinit(a);
        try starts.ensureTotalCapacity(a, p.len + 1);
        for (0..p.len + 1) |i| starts.appendAssumeCapacity(i);
        const get = struct {
            fn f(tt: *const Tekken, pp: []const u8, s: []const usize, i: usize) u32 {
                return if (i + 2 < s.len) tt.ranks.get(pp[s[i]..s[i + 2]]) orelse none else none;
            }
        }.f;
        try rank.ensureTotalCapacity(a, p.len);
        for (0..p.len) |i| rank.appendAssumeCapacity(get(t, p, starts.items, i));
        while (true) {
            var best: u32 = none;
            var at: usize = 0;
            for (rank.items[0 .. starts.items.len - 2], 0..) |r, i| if (r < best) {
                best = r;
                at = i;
            };
            if (best == none) break;
            _ = starts.orderedRemove(at + 1);
            _ = rank.orderedRemove(at + 1);
            rank.items[at] = get(t, p, starts.items, at);
            if (at > 0) rank.items[at - 1] = get(t, p, starts.items, at - 1);
        }
        for (0..starts.items.len - 1) |i| {
            const r = t.ranks.get(p[starts.items[i]..starts.items[i + 1]]) orelse return error.UnknownPiece;
            try out.append(a, r + t.num_special);
        }
    }

    /// Encode plain text (never matches special/control tokens).
    pub fn encodeOrdinary(t: *const Tekken, a: Allocator, s: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        const txt = Text{ .s = s };
        var i: usize = 0;
        while (i < s.len) {
            if (piece(txt, i)) |e| {
                try t.bpe(a, s[i..e], &out);
                i = e;
            } else {
                const c = txt.at(i).?;
                try t.bpe(a, s[i .. i + c.len], &out);
                i += c.len;
            }
        }
        return out.toOwnedSlice(a);
    }

    /// Encode a trusted template fragment where special tokens may appear verbatim.
    pub fn encodeWithSpecials(t: *const Tekken, a: Allocator, s: []const u8) ![]u32 {
        if (t.special_by_str.get(s)) |id| {
            const one = try a.alloc(u32, 1);
            one[0] = id;
            return one;
        }
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        var i: usize = 0;
        var plain_start: usize = 0;
        while (i < s.len) {
            var matched: ?struct { len: usize, id: u32 } = null;
            if (s[i] == '<' or s[i] == '[') {
                // Only check named non-placeholder specials (the first 64 cover all Mistral control/special tags).
                const limit = @min(t.specials.items.len, 64);
                for (0..limit) |id| {
                    const sp = t.specials.items[id].text;
                    if (sp.len > 0 and std.mem.startsWith(u8, s[i..], sp)) {
                        if (matched == null or sp.len > matched.?.len) matched = .{ .len = sp.len, .id = @intCast(id) };
                    }
                }
            }
            if (matched) |m| {
                if (i > plain_start) {
                    const ord = try t.encodeOrdinary(a, s[plain_start..i]);
                    defer a.free(ord);
                    try out.appendSlice(a, ord);
                }
                try out.append(a, m.id);
                i += m.len;
                plain_start = i;
            } else i += 1;
        }
        if (plain_start < s.len) {
            const ord = try t.encodeOrdinary(a, s[plain_start..]);
            defer a.free(ord);
            try out.appendSlice(a, ord);
        }
        return out.toOwnedSlice(a);
    }

    pub fn tokenBytes(t: *const Tekken, id: u32) ?[]const u8 {
        if (id < t.specials.items.len) return t.specials.items[id].text;
        const rank = id - t.num_special;
        if (rank < t.vocab.items.len) return t.vocab.items[rank];
        return null;
    }

    pub fn tokenString(t: *const Tekken, a: Allocator, id: u32) Allocator.Error![]u8 {
        const b = t.tokenBytes(id) orelse return a.dupe(u8, "");
        return decodeUtf8Lossy(a, b);
    }

    pub fn decodeAlloc(t: *const Tekken, a: Allocator, ids: []const u32, skip_control: bool) Allocator.Error![]u8 {
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(a);
        for (ids) |id| {
            if (skip_control and t.isControl(id)) continue;
            if (t.tokenBytes(id)) |b| try raw.appendSlice(a, b);
        }
        return decodeUtf8Lossy(a, raw.items);
    }
};

fn decodeUtf8Lossy(a: Allocator, raw: []const u8) Allocator.Error![]u8 {
    if (std.unicode.utf8ValidateSlice(raw)) return a.dupe(u8, raw);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < raw.len) {
        const step = unicode.scan(raw, i);
        if (step.cp == null) try out.appendSlice(a, "\u{fffd}") else try out.appendSlice(a, raw[i .. i + step.len]);
        i += step.len;
    }
    return out.toOwnedSlice(a);
}

test "tekken split groups digits right-aligned by 3 and separates words, punctuation and newlines" {
    const t = std.testing;
    const cases = [_]struct { s: []const u8, parts: []const []const u8 }{
        .{ .s = "Hello, world!", .parts = &.{ "Hello", ",", " world", "!" } },
        .{ .s = "1234567", .parts = &.{ "1", "234", "567" } },
        .{ .s = "12345", .parts = &.{ "12", "345" } },
        .{ .s = "1234", .parts = &.{ "1", "234" } },
        .{ .s = "123", .parts = &.{"123"} },
        .{ .s = "http://a/b\n", .parts = &.{ "http", "://", "a", "/b", "\n" } },
    };
    for (cases) |c| {
        const txt = Text{ .s = c.s };
        var i: usize = 0;
        var idx: usize = 0;
        while (i < c.s.len) : (idx += 1) {
            const e = piece(txt, i) orelse (i + txt.at(i).?.len);
            try t.expect(idx < c.parts.len);
            try t.expectEqualStrings(c.parts[idx], c.s[i..e]);
            i = e;
        }
        try t.expectEqual(c.parts.len, idx);
    }
}

test "tekken loadBytes encodes ordinary text without matching control tokens and round-trips BPE" {
    const t = std.testing;
    const a = t.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, "{\"config\":{\"default_vocab_size\":267,\"default_num_special_tokens\":10},\"special_tokens\":[{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true},{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true},{\"rank\":3,\"token_str\":\"[INST]\",\"is_control\":true}],\"vocab\":[");
    for (0..256) |b| {
        var b64_buf: [4]u8 = undefined;
        const enc = std.base64.standard.Encoder.encode(&b64_buf, &.{@as(u8, @intCast(b))});
        if (b > 0) try buf.append(a, ',');
        try buf.print(a, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, enc });
    }
    // Add one merged token "Hi" at rank 256 -> ID 266.
    try buf.appendSlice(a, ",{\"rank\":256,\"token_bytes\":\"SGk=\"}]}");

    var tok = try Tekken.loadBytes(a, buf.items);
    defer tok.deinit();

    const ord = try tok.encodeOrdinary(a, "Hi [INST]");
    defer a.free(ord);
    try t.expectEqual(@as(u32, 266), ord[0]);
    for (ord) |id| try t.expect(id >= 10);

    const with_sp = try tok.encodeWithSpecials(a, "<s>[INST]Hi");
    defer a.free(with_sp);
    try t.expectEqualSlices(u32, &.{ 1, 3, 266 }, with_sp);

    const dec_skip = try tok.decodeAlloc(a, with_sp, true);
    defer a.free(dec_skip);
    try t.expectEqualStrings("Hi", dec_skip);
    const dec_keep = try tok.decodeAlloc(a, with_sp, false);
    defer a.free(dec_keep);
    try t.expectEqualStrings("<s>[INST]Hi", dec_keep);
}
