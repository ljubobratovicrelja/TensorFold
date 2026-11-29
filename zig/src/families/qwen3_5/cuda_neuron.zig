//! Stage 1 of the qwen36 neuron telemetry (docs/research/qwen36-neurons-stage1.md): the routed rows'
//! compact routing fingerprint, spooled by absolute position, and one JSONL line per accepted token.
//! TENSORFOLD_NEURON_TRACE=1 captures; unset, nothing here runs and the decode path is as it was.
const std = @import("std");
const cuda = @import("cuda");
const E = @import("cuda_engine.zig");

/// The compile-time gate: -Dneuron-trace on a build arms capture; a build without it can never capture,
/// so a serving binary literally cannot run this path regardless of the environment.
pub const build_enabled = @import("neuron_options").enabled;

/// TENSORFOLD_NEURON_TRACE: 1, on or true captures. Anything else, or nothing, leaves capture off.
pub const flag = "TENSORFOLD_NEURON_TRACE";
/// TENSORFOLD_NEURON_PATH: where a session's JSONL lands; its directory must exist.
pub const path_flag = "TENSORFOLD_NEURON_PATH";
/// TENSORFOLD_NEURON_GUARDS: `<open>,<close>` token ids, for a checkpoint whose guards its own tokenizer
/// does not spell whole; unset, the tokenizer's ` thinking` and ` response` entries decide.
pub const guards_flag = "TENSORFOLD_NEURON_GUARDS";
pub const guard_open = " thinking";
pub const guard_close = " response";
pub const default_path = "neuron.jsonl";
/// Slot records a row's fingerprint can hold: the routed picks, then the shared expert.
pub const max_slots = 32;

pub fn enabled() bool {
    // a build without -Dneuron-trace can never capture, whatever the environment says (the gate is compile-time)
    if (comptime !build_enabled) return false;
    const S = struct {
        var on: ?bool = null;
    };
    if (S.on) |v| return v;
    const raw = std.c.getenv(flag) orelse {
        S.on = false;
        return false;
    };
    const v = std.mem.span(raw);
    const on = std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "on") or std.ascii.eqlIgnoreCase(v, "true");
    S.on = on;
    return on;
}

/// A bf16 weight's bits as fp32: `pick` rounds them, so the record keeps them rather than a reparsed tf32.
pub fn bf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// The routed weights' entropy in nats, over the top-k picks alone normalized to one; the shared expert's
/// slot is not a choice and is excluded.
pub fn entropy(wts: []const f32) f32 {
    if (wts.len <= 1) return 0;
    const routed = wts[0 .. wts.len - 1];
    var sum: f32 = 0;
    for (routed) |b| sum += b;
    if (!(sum > 0)) return 0;
    var h: f32 = 0;
    for (routed) |b| {
        const p = b / sum;
        if (p > 0) h -= p * @log(p);
    }
    return h;
}

/// The shared expert's share of the row's routing: its weight over every slot's.
pub fn sharedShare(wts: []const f32) f32 {
    if (wts.len == 0) return 0;
    var sum: f32 = 0;
    for (wts) |b| sum += b;
    if (!(sum > 0)) return 0;
    return wts[wts.len - 1] / sum;
}

/// Where a token sits in the reply, by the chat template's think guards.
pub const Phase = enum {
    pre_think,
    think,
    post_think,

    pub fn name(p: Phase) []const u8 {
        return switch (p) {
            .pre_think => "PRE_THINK",
            .think => "THINK",
            .post_think => "POST_THINK",
        };
    }
};

/// The guards as the tokenizer's own ids. A guard is one added token: matching text would re-guess the
/// boundaries, because a piece's bytes may spell part of it or split across a multi-byte character.
pub const Guards = struct { open: ?u32 = null, close: ?u32 = null };

/// `<open>,<close>` as ids; a malformed value is refused before a session writes anything.
pub fn parseGuards(v: []const u8) !Guards {
    var it = std.mem.splitScalar(u8, v, ',');
    const open = it.next() orelse return error.NeuronBadGuards;
    const close = it.next() orelse return error.NeuronBadGuards;
    if (it.next() != null) return error.NeuronBadGuards;
    return .{
        .open = try std.fmt.parseInt(u32, std.mem.trim(u8, open, " "), 10),
        .close = try std.fmt.parseInt(u32, std.mem.trim(u8, close, " "), 10),
    };
}

/// The guards in effect: TENSORFOLD_NEURON_GUARDS over the tokenizer's own entries.
pub fn guardsFrom(tok: anytype) Guards {
    if (std.c.getenv(guards_flag)) |raw| {
        return parseGuards(std.mem.span(raw)) catch .{};
    }
    return .{ .open = tok.specialTokenId(guard_open), .close = tok.specialTokenId(guard_close) };
}

/// A stream's phase, advanced one emitted token at a time: the opening guard is the first THINK token and
/// the closing one the first POST_THINK, so the labels divide the text exactly at the guards.
pub const PhaseState = struct {
    at: Phase = .pre_think,
    next: ?u64 = null, // the position the next emitted token must take: a gap is a dropped keep

    pub fn step(s: *PhaseState, token: u32, guards: Guards) Phase {
        if (guards.open) |o| if (token == o) {
            s.at = .think;
        };
        if (guards.close) |c| if (token == c) {
            s.at = .post_think;
        };
        return s.at;
    }
};

/// A stream's fingerprint spool: every captured layer's row for the newest `rows` positions, slot
/// `position % rows` — the tap ring's keying, so a later stage can read by absolute position too.
pub const Spool = struct {
    gpa: std.mem.Allocator,
    rows: usize,
    layers: usize,
    slots: usize,
    picks: []u16, // (layers * rows) * slots, the expert each slot routed to
    wts: []f32, // the row's slot weights, as `pick` wrote them
    norms: []f32, // a pair's activation L2 norm over its width
    seen: []bool, // layers a captured forward actually wrote

    pub fn init(gpa: std.mem.Allocator, rows: usize, layers: usize, slots: usize) !Spool {
        if (slots == 0 or slots > max_slots) return error.NeuronRoutingWiderThanSpool;
        const cells = try std.math.mul(usize, try std.math.mul(usize, layers, rows), slots);
        const picks = try gpa.alloc(u16, cells);
        errdefer gpa.free(picks);
        const wts = try gpa.alloc(f32, cells);
        errdefer gpa.free(wts);
        const norms = try gpa.alloc(f32, cells);
        errdefer gpa.free(norms);
        const seen = try gpa.alloc(bool, layers);
        @memset(seen, false);
        return .{ .gpa = gpa, .rows = rows, .layers = layers, .slots = slots, .picks = picks, .wts = wts, .norms = norms, .seen = seen };
    }

    pub fn deinit(s: *Spool) void {
        s.gpa.free(s.picks);
        s.gpa.free(s.wts);
        s.gpa.free(s.norms);
        s.gpa.free(s.seen);
        s.* = undefined;
    }

    /// The fingerprint's bytes a stream keeps: the per-stream budget beside `tapBytes`.
    pub fn bytes(s: Spool) usize {
        return s.picks.len * 2 + s.wts.len * 4 + s.norms.len * 4;
    }

    fn base(s: *const Spool, layer: usize, position: u64) usize {
        return (layer * s.rows + @as(usize, @intCast(position % s.rows))) * s.slots;
    }

    /// Row `position`'s fingerprint: one layer's picks, weights and pair norms, as the scratch held them.
    pub fn put(s: *Spool, layer: usize, position: u64, picks: []const u16, wts: []const f32, norms: []const f32) !void {
        if (layer >= s.layers or picks.len != s.slots or wts.len != s.slots or norms.len != s.slots) return error.NeuronSpoolShape;
        const at = s.base(layer, position);
        @memcpy(s.picks[at..][0..s.slots], picks);
        @memcpy(s.wts[at..][0..s.slots], wts);
        @memcpy(s.norms[at..][0..s.slots], norms);
        s.seen[layer] = true;
    }

    pub const Cell = struct { picks: []const u16, wts: []const f32, norms: []const f32 };

    pub fn get(s: *const Spool, layer: usize, position: u64) Cell {
        const at = s.base(layer, position);
        return .{ .picks = s.picks[at..][0..s.slots], .wts = s.wts[at..][0..s.slots], .norms = s.norms[at..][0..s.slots] };
    }

    /// Whether a layer's fingerprint was ever written: a dense or uncaptured layer is not a low-activation one.
    pub fn has(s: *const Spool, layer: usize) bool {
        return s.seen[layer];
    }

    /// Whether any layer of this stream was captured at all.
    pub fn any(s: *const Spool) bool {
        for (s.seen) |v| if (v) return true;
        return false;
    }
};

/// One emitted token: the window row it was accepted at, the position it fills and the id it carries.
pub const Accepted = struct { row: usize, position: u64, token: u32 };

/// The window rows `path` accepted, in order: row 0 is the pending token, a later row the draft at that
/// index (`w.tokens[row - 1]`). A held draft's token lives in the backend, not the window, and is refused
/// rather than guessed — stage 2's problem, not this branch's.
pub fn accepted(w: anytype, path: []const u32, out: []Accepted) ![]Accepted {
    if (path.len > out.len) return error.NeuronPathTooLong;
    for (path, 0..) |row, i| {
        if (row >= w.rows()) return error.NeuronRowOutOfWindow;
        if (row == 0) {
            out[i] = .{ .row = 0, .position = w.positions[0], .token = w.pending };
        } else {
            if (row - 1 >= w.tokens.len) return error.NeuronHeldDraft;
            out[i] = .{ .row = row, .position = w.positions[row], .token = w.tokens[row - 1] };
        }
    }
    return out[0..path.len];
}

/// The fewest trailing bytes of `b` that start an incomplete UTF-8 sequence (0: `b` ends on a boundary).
/// A piece may end mid-character, and a JSON string must still be valid UTF-8.
pub fn carryStart(b: []const u8) usize {
    const len = b.len;
    if (len == 0) return 0;
    var back: usize = 1;
    while (back <= @min(len, 3)) : (back += 1) {
        const c = b[len - back];
        if (c < 0x80) return 0; // an ascii byte ends a whole sequence
        if (c >= 0xC0) { // a lead byte: whole only if its bytes all landed
            const need: usize = if (c < 0xE0) 2 else if (c < 0xF0) 3 else 4;
            return if (need > back) back else 0;
        }
    }
    return 0; // continuation bytes with no lead in reach: not a split this reader can repair
}

fn writeJsonString(o: *std.Io.Writer, s: []const u8) !void {
    try o.writeByte('"');
    for (s) |c| switch (c) {
        '"' => try o.writeAll("\\\""),
        '\\' => try o.writeAll("\\\\"),
        '\n' => try o.writeAll("\\n"),
        '\r' => try o.writeAll("\\r"),
        '\t' => try o.writeAll("\\t"),
        0x08 => try o.writeAll("\\b"),
        0x0C => try o.writeAll("\\f"),
        else => if (c < 0x20) try o.print("\\u{x:0>4}", .{c}) else try o.writeByte(c),
    };
    try o.writeByte('"');
}

fn writeSlots(o: *std.Io.Writer, comptime T: type, v: []const T, comptime fmt: []const u8) !void {
    try o.writeByte('[');
    for (v, 0..) |x, i| {
        if (i > 0) try o.writeByte(',');
        try o.print(fmt, .{x});
    }
    try o.writeByte(']');
}

/// One JSONL record: the token and where it sits, then every captured layer's fingerprint, in layer order.
pub fn line(o: *std.Io.Writer, row: Accepted, phase: Phase, text: []const u8, s: *const Spool) !void {
    try o.print("{{\"position\":{d},\"token_id\":{d},\"phase\":\"{s}\",\"text\":", .{ row.position, row.token, phase.name() });
    try writeJsonString(o, text);
    try o.writeAll(",\"layers\":[");
    var first = true;
    for (0..s.layers) |l| {
        if (!s.has(l)) continue;
        const c = s.get(l, row.position);
        if (!first) try o.writeByte(',');
        first = false;
        try o.print("{{\"layer\":{d},\"picks\":", .{l});
        try writeSlots(o, u16, c.picks, "{d}");
        try o.writeAll(",\"weights\":");
        try writeSlots(o, f32, c.wts, "{d:.5}");
        try o.writeAll(",\"act_norm\":");
        try writeSlots(o, f32, c.norms, "{d:.5}");
        try o.print(",\"shared_share\":{d:.5},\"router_entropy\":{d:.5}}}", .{ sharedShare(c.wts), entropy(c.wts) });
    }
    try o.writeAll("]}\n");
}

/// A session's JSONL on the host: lines are assembled in memory and published by one rename when the
/// session ends, so a crash leaves no half-written file that looks complete.
pub const Sink = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    tmp: []const u8,
    text: std.ArrayList(u8) = .empty,
    tokenizer: ?@import("core").tokenizer.Tokenizer = null, // absent only in a test that brings its own pieces
    guards: Guards = .{},
    carry: std.ArrayList(u8) = .empty, // a piece's incomplete UTF-8 tail, paid into the next token's text
    states: std.AutoHashMapUnmanaged(*anyopaque, PhaseState) = .empty,
    lines: usize = 0,
    gaps: usize = 0,
    misses: usize = 0,

    /// A sink over `dir`'s tokenizer, or null when the flag is off; a capture without a tokenizer is refused
    /// rather than emitted without text. `path` null takes TENSORFOLD_NEURON_PATH, else `default_path`.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, path_at: ?[]const u8) !?*Sink {
        if (!enabled()) return null;
        const tok = try @import("core").tokenizer.loadTokenizer(io, gpa, dir);
        return try init(gpa, io, path_at, tok);
    }

    /// A sink whatever the flag says; `tok` null is a test that drives `record` with pieces of its own.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, path_at: ?[]const u8, tok: ?@import("core").tokenizer.Tokenizer) !*Sink {
        const path = if (path_at) |p| try gpa.dupe(u8, p) else if (std.c.getenv(path_flag)) |p| try gpa.dupe(u8, std.mem.span(p)) else try gpa.dupe(u8, default_path);
        errdefer gpa.free(path);
        const s = try gpa.create(Sink);
        errdefer gpa.destroy(s);
        s.* = .{ .gpa = gpa, .io = io, .path = path, .tmp = try std.fmt.allocPrint(gpa, "{s}.tmp", .{path}), .tokenizer = tok };
        if (s.tokenizer) |*t| s.guards = guardsFrom(t.*);
        if (s.guards.open == null or s.guards.close == null) {
            std.log.warn("neuron trace: no {s} or no {s} token: every phase reads PRE_THINK (set " ++ guards_flag ++ "=<open>,<close>)", .{ guard_open, guard_close });
        }
        return s;
    }

    pub fn destroy(s: *Sink) void {
        s.states.deinit(s.gpa);
        s.carry.deinit(s.gpa);
        s.text.deinit(s.gpa);
        if (s.tokenizer) |*t| t.deinit();
        s.gpa.free(s.tmp);
        s.gpa.free(s.path);
        s.gpa.destroy(s);
    }

    /// The session's file: the temp written whole, then renamed over the final name.
    pub fn publish(s: *Sink) !void {
        try std.Io.Dir.cwd().writeFile(s.io, .{ .sub_path = s.tmp, .data = s.text.items });
        try std.Io.Dir.cwd().rename(s.tmp, std.Io.Dir.cwd(), s.path, s.io);
    }

    /// The accepted window's tokens: their spooled fingerprints joined to id, position, phase and text.
    pub fn kept(s: *Sink, e: *E.Engine, cache: *E.Cache, w: anytype, path: []const u32) !void {
        const cap = e.neuron orelse return error.NeuronCaptureOff;
        const spool = try cap.spoolOf(cache);
        var acc: [E.most_window]Accepted = undefined;
        const rows = try accepted(w, path, &acc);
        for (rows) |r| try s.emitOne(w.stream, r, spool);
    }

    /// One accepted token emitted: the phase advanced, the position's continuity checked and the line written.
    pub fn emitOne(s: *Sink, stream: anytype, r: Accepted, spool: *const Spool) !void {
        const token: u32 = r.token;
        const st = try s.stateOf(stream);
        const phase = st.step(token, s.guards);
        if (st.next) |at| {
            if (r.position != at) s.gaps += 1; // a keep went missing: the join is no longer exact
        }
        st.next = r.position + 1;
        if (!spool.any()) s.misses += 1; // the forward that made this position wrote no layer
        const tok = if (s.tokenizer) |*t| t else return error.NeuronNoTokenizer;
        const piece = (try tok.tokenBytes(s.gpa, token)) orelse "";
        defer s.gpa.free(piece);
        try s.record(r, phase, piece, spool);
    }

    /// One record appended: this token's piece joined to any tail the last one left incomplete, and the
    /// fingerprint at its position. The carry keeps every line valid UTF-8 and the pieces' join exact.
    pub fn record(s: *Sink, r: Accepted, phase: Phase, piece: []const u8, spool: *const Spool) !void {
        try s.carry.appendSlice(s.gpa, piece);
        const cut = s.carry.items.len - carryStart(s.carry.items);
        var out: std.Io.Writer.Allocating = .fromArrayList(s.gpa, &s.text);
        defer s.text = out.toArrayList();
        try line(&out.writer, r, phase, s.carry.items[0..cut], spool);
        s.lines += 1;
        const rest = s.carry.items.len - cut;
        std.mem.copyForwards(u8, s.carry.items[0..rest], s.carry.items[cut..]);
        s.carry.shrinkRetainingCapacity(rest);
    }

    fn stateOf(s: *Sink, stream: anytype) !*PhaseState {
        const gop = try s.states.getOrPut(s.gpa, stream);
        if (!gop.found_existing) gop.value_ptr.* = .{};
        return gop.value_ptr;
    }
};

/// The decode path's capture: the fingerprint spool of every stream, its rows' absolute positions, and the
/// pinned staging the scratch leaves through. It exists only under the flag.
pub const Capture = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    layers: usize,
    slots: usize,
    top_k: usize,
    width: usize, // g.intermediate, a pair's activation width
    rows_cap: usize,
    pinned: cuda.HostBuffer, // the row slots the launches write and the join reads back
    pos: []u64 = &.{}, // this forward's rows, their absolute positions (the window's keying)
    which: []u8 = &.{}, // and the live spool each belongs to
    live: [E.max_segs]?*Spool = @splat(null),
    rows: usize = 0, // this forward's staged rows: the fingerprint pass must see the same count
    spools: std.AutoHashMapUnmanaged(*E.Cache, *Spool) = .empty,
    layer: usize = 0,
    prompt: bool = false,
    writes: usize = 0,

    pub fn open(e: *E.Engine) !?*Capture {
        if (!enabled()) return null;
        if (e.g.whole != 0) return error.NeuronPipelineStage; // a stage's rows are not the session's positions
        if (e.g.experts == 0 or e.g.slots() > max_slots) return error.NeuronNotRouted;
        const gpa = e.gpa;
        const slots = e.g.slots();
        const rows = E.tap_rows;
        const stage_bytes = E.most_window * slots * (4 + 4 + 2 * e.g.intermediate);
        const c = try gpa.create(Capture);
        errdefer gpa.destroy(c);
        c.* = .{
            .gpa = gpa,
            .d = e.d,
            .layers = e.g.layers,
            .slots = slots,
            .top_k = e.g.top_k,
            .width = e.g.intermediate,
            .rows_cap = rows,
            .pinned = try cuda.HostBuffer.alloc(e.d, stage_bytes),
            .pos = try gpa.alloc(u64, E.max_rows),
            .which = try gpa.alloc(u8, E.max_rows),
        };
        return c;
    }

    pub fn deinit(c: *Capture) void {
        var it = c.spools.valueIterator();
        while (it.next()) |s| {
            s.*.deinit();
            c.gpa.destroy(s.*);
        }
        c.spools.deinit(c.gpa);
        c.gpa.free(c.which);
        c.gpa.free(c.pos);
        c.pinned.free();
        c.gpa.destroy(c);
    }

    /// The bytes a stream's spool holds (the per-stream budget beside `tapBytes`): host memory, so the
    /// device ledger is what it was and capture cannot cost a lane its window.
    pub fn bytes(c: *const Capture) usize {
        return c.layers * c.rows_cap * c.slots * (2 + 4 + 4);
    }

    /// `cache`'s spool, made at the first captured row of it.
    pub fn spoolOf(c: *Capture, cache: *E.Cache) !*Spool {
        if (c.spools.get(cache)) |s| return s;
        const s = try c.gpa.create(Spool);
        errdefer c.gpa.destroy(s);
        s.* = try Spool.init(c.gpa, c.rows_cap, c.layers, c.slots);
        errdefer s.deinit();
        try c.spools.put(c.gpa, cache, s);
        return s;
    }

    /// This layer's routed rows belong to `layer` of `prompt`'s pass (a prompt chunk's rows are not tokens).
    pub fn enter(c: *Capture, layer: usize, prompt: bool) void {
        c.layer = layer;
        c.prompt = prompt;
    }

    /// Each row's absolute position and spool, before the forward writes any fingerprint: the window's own
    /// keying (`cache.len + row + 1`, as `be.Window.positions` counts), so a keep joins by position.
    pub fn stage(c: *Capture, parts: []const E.Part, total: usize) !void {
        if (parts.len > c.live.len) return error.NeuronTooManyStreams;
        var depth: [E.max_rows]u64 = undefined;
        var row: usize = 0;
        for (parts, 0..) |p, i| {
            c.live[i] = try c.spoolOf(p.cache);
            for (0..p.rows) |k| {
                if (row >= c.pos.len) return error.NeuronRowsOverflow;
                // a tree's row sits at its parent's depth, as verifyFn keys it: not at its own index
                const parent: i32 = if (p.parents) |ps| ps[k] else if (k == 0) -1 else @intCast(k - 1);
                if (parent >= @as(i32, @intCast(k))) return error.NeuronBadParents;
                depth[k] = if (parent < 0) 0 else depth[@intCast(parent)] + 1;
                c.pos[row] = p.cache.len + depth[k] + 1;
                c.which[row] = @intCast(i);
                row += 1;
            }
        }
        if (row != total) return error.NeuronRowMismatch;
        c.rows = row;
    }

    /// The layer's routed scratch leaves the device now: picks, weights and per-pair activations are reused
    /// by the next layer, so the fingerprint is taken before this pass returns.
    pub fn rowsDone(c: *Capture, e: *E.Engine, picks: u64, wts: u64, act: u64, total: usize) !void {
        if (c.prompt or c.rows == 0) return;
        // the router runs a tree's rows at its power-of-two bucket (3 -> 4), the extra rows padding at token 0;
        // only the staged real rows are fingerprints, the padding is neither a token nor the one emitted
        if (total < c.rows) return error.NeuronRowMismatch; // routed fewer than staged: the join cannot be exact
        const pairs = c.rows * c.slots;
        const pb = pairs * 4;
        const wb = pairs * 4;
        const ab = pairs * c.width * 2;
        const st = c.pinned.bytes;
        if (pb + wb + ab > st.len) return error.NeuronStageTooSmall;
        try c.d.check(c.d.api.cuMemcpyDtoHAsync_v2(st.ptr, picks, pb, e.stream.handle), "cuMemcpyDtoHAsync");
        try c.d.check(c.d.api.cuMemcpyDtoHAsync_v2(st.ptr + pb, wts, wb, e.stream.handle), "cuMemcpyDtoHAsync");
        try c.d.check(c.d.api.cuMemcpyDtoHAsync_v2(st.ptr + pb + wb, act, ab, e.stream.handle), "cuMemcpyDtoHAsync");
        try e.stream.synchronize();
        const pk = std.mem.bytesAsSlice(u32, st[0..pb]);
        const wt = std.mem.bytesAsSlice(f32, st[pb..][0..wb]);
        const av = std.mem.bytesAsSlice(u16, st[pb + wb ..][0..ab]);
        var np: [max_slots]u16 = undefined;
        var nw: [max_slots]f32 = undefined;
        var nn: [max_slots]f32 = undefined;
        for (0..c.rows) |r| {
            const which = c.which[r];
            const sp = c.live[which] orelse return error.NeuronNoSpool;
            for (0..c.slots) |s| {
                const pair = r * c.slots + s;
                np[s] = @intCast(pk[pair]);
                nw[s] = wt[pair];
                const a = av[pair * c.width ..][0..c.width];
                var sum: f32 = 0;
                for (a) |b| {
                    const v = bf16(b);
                    sum += v * v;
                }
                nn[s] = @sqrt(sum);
            }
            try sp.put(c.layer, c.pos[r], np[0..c.slots], nw[0..c.slots], nn[0..c.slots]);
            c.writes += 1;
        }
    }
};
