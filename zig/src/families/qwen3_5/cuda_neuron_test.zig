//! The stage-1 gate (docs/research/qwen36-neurons-stage1.md): the spool's format, the phase split at the
//! think guards, and the acceptance join that makes the JSONL the visible reply, token for token.
const std = @import("std");
const N = @import("cuda_neuron.zig");

test "neuron spool: a record lands at its absolute position, wraps as the tap ring does and keeps layers apart" {
    var s = try N.Spool.init(std.testing.allocator, 4, 2, 3);
    defer s.deinit();
    try std.testing.expectEqual(@as(usize, 2 * 4 * 3 * (2 + 4 + 4)), s.bytes());

    const one = [_]u16{ 7, 1, 1 };
    const two = [_]u16{ 9, 2, 2 };
    const n = [_]f32{ 1, 2, 3 };
    try s.put(0, 5, &one, &.{ 0.5, 0.3, 0.2 }, &n);
    try s.put(1, 5, &two, &.{ 0.4, 0.6, 0.0 }, &n);
    try std.testing.expectEqualSlices(u16, &one, s.get(0, 5).picks);
    try std.testing.expectEqualSlices(u16, &two, s.get(1, 5).picks); // two layers, one position
    try std.testing.expectEqualSlices(f32, &.{ 0.4, 0.6, 0.0 }, s.get(1, 5).wts);
    try std.testing.expect(s.has(0) and s.has(1) and s.any());
    try std.testing.expectEqual(@as(f32, 3), s.get(0, 5).norms[2]);

    // position 9 is slot 1 again: the ring holds the newest rows and says nothing about the older ones
    try s.put(0, 9, &two, &.{ 0.5, 0.5, 0.0 }, &n);
    try std.testing.expectEqualSlices(u16, &two, s.get(0, 9).picks);
    try std.testing.expectEqualSlices(u16, &two, s.get(0, 5).picks);

    // a layer no forward wrote is not a layer of zeros
    var fresh = try N.Spool.init(std.testing.allocator, 4, 3, 2);
    defer fresh.deinit();
    try std.testing.expect(!fresh.any() and !fresh.has(2));
    try std.testing.expectError(error.NeuronSpoolShape, fresh.put(0, 0, one[0..2], &.{ 0.5, 0.5 }, &n));
    try std.testing.expectError(error.NeuronRoutingWiderThanSpool, N.Spool.init(std.testing.allocator, 4, 1, N.max_slots + 1));
}

test "neuron spool: entropy and the shared share read the slot weights the pick kernel wrote" {
    // two routed picks at half each: one bit of entropy, no shared share
    try std.testing.expectApproxEqAbs(@as(f32, @log(2)), N.entropy(&.{ 0.5, 0.5, 0.0 }), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0), N.sharedShare(&.{ 0.5, 0.5, 0.0 }), 1e-6);
    // the shared expert takes half the row's routing and is no part of the entropy
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), N.sharedShare(&.{ 0.25, 0.25, 0.5 }), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, @log(2)), N.entropy(&.{ 0.25, 0.25, 0.5 }), 1e-6);
    // one routed pick, or no weight at all
    try std.testing.expectEqual(@as(f32, 0), N.entropy(&.{ 1.0, 0.0 }));
    try std.testing.expectEqual(@as(f32, 0), N.entropy(&.{ 0.0, 0.0, 0.0 }));
    try std.testing.expectEqual(@as(f32, 0), N.sharedShare(&.{}));
}

test "neuron phase: the guards' own ids divide the stream, and text that spells a guard does not" {
    const guards: N.Guards = .{ .open = 10, .close = 11 };
    var st: N.PhaseState = .{};
    // the opening guard is the first THINK token, the closing one the first POST_THINK: the labels divide
    // the reply exactly at the guards, and nothing re-reads the text to find them
    const tokens = [_]u32{ 1, 2, 10, 3, 11, 4 };
    const want = [_]N.Phase{ .pre_think, .pre_think, .think, .think, .post_think, .post_think };
    for (tokens, want) |t, w| try std.testing.expectEqual(w, st.step(t, guards));

    // a plain token whose text spells a guard, or a guard split across two pieces: the ids decide, so no
    // piece boundary can move the boundary
    var other: N.PhaseState = .{};
    for ([_]u32{ 12, 13, 14 }) |t| try std.testing.expectEqual(N.Phase.pre_think, other.step(t, guards));
    // a guard seen twice is still one guard; no guards, no THINK on any token
    var twice: N.PhaseState = .{};
    try std.testing.expectEqual(N.Phase.think, twice.step(10, guards));
    try std.testing.expectEqual(N.Phase.think, twice.step(10, guards));
    var none: N.PhaseState = .{};
    try std.testing.expectEqual(N.Phase.pre_think, none.step(10, .{}));

    try std.testing.expectEqualStrings("PRE_THINK", N.Phase.pre_think.name());
    try std.testing.expectEqualStrings("THINK", N.Phase.think.name());
    try std.testing.expectEqualStrings("POST_THINK", N.Phase.post_think.name());
}

test "neuron guards: the env form is two ids and a malformed one is refused" {
    const g = try N.parseGuards(" 248046 , 248047 ");
    try std.testing.expectEqual(@as(?u32, 248046), g.open);
    try std.testing.expectEqual(@as(?u32, 248047), g.close);
    try std.testing.expectError(error.NeuronBadGuards, N.parseGuards("248046"));
    try std.testing.expectError(error.NeuronBadGuards, N.parseGuards("1,2,3"));
    try std.testing.expectError(error.InvalidCharacter, N.parseGuards("think,else"));
}

test "neuron carry: a piece that ends mid-character is paid into the next record's text" {
    try std.testing.expectEqual(@as(usize, 0), N.carryStart("abc"));
    try std.testing.expectEqual(@as(usize, 1), N.carryStart("\xC3")); // the first byte of `é`
    try std.testing.expectEqual(@as(usize, 0), N.carryStart("\xC3\xA9"));
    try std.testing.expectEqual(@as(usize, 2), N.carryStart("\xE2\x9C")); // two bytes of a three-byte rune
    try std.testing.expectEqual(@as(usize, 0), N.carryStart(""));
}

const Window = struct {
    pending: u32,
    held: u32 = 0,
    tokens: []const u32,
    positions: []const u64,

    pub fn rows(w: Window) usize {
        return 1 + w.held + w.tokens.len;
    }
};

test "neuron acceptance: the path's rows are the emitted tokens, and a rejected row leaves none" {
    const w: Window = .{ .pending = 100, .tokens = &.{ 101, 102, 103 }, .positions = &.{ 11, 12, 13, 14 } };
    var buf: [8]N.Accepted = undefined;

    const kept = try N.accepted(w, &.{ 0, 1, 3 }, &buf);
    try std.testing.expectEqual(@as(usize, 3), kept.len);
    try std.testing.expectEqual(@as(u32, 100), kept[0].token);
    try std.testing.expectEqual(@as(u64, 11), kept[0].position);
    try std.testing.expectEqual(@as(u64, 12), kept[1].position);
    try std.testing.expectEqual(@as(u32, 103), kept[2].token); // row 3 is the third draft
    try std.testing.expectEqual(@as(u64, 14), kept[2].position);

    // the whole window, then a tree's branch: paths are window rows, ascending, row 0 first
    try std.testing.expectEqual(@as(usize, 4), (try N.accepted(w, &.{ 0, 1, 2, 3 }, &buf)).len);
    try std.testing.expectEqual(@as(usize, 2), (try N.accepted(w, &.{ 0, 2 }, &buf)).len);
    try std.testing.expectError(error.NeuronRowOutOfWindow, N.accepted(w, &.{ 0, 4 }, &buf));

    // a held draft's token is the backend's, not the window's: refused, never guessed
    const held: Window = .{ .pending = 100, .held = 1, .tokens = &.{}, .positions = &.{ 11, 12 } };
    try std.testing.expectEqual(@as(usize, 1), (try N.accepted(held, &.{0}, &buf)).len);
    try std.testing.expectError(error.NeuronHeldDraft, N.accepted(held, &.{ 0, 1 }, &buf));
}

/// A session file under a fresh temporary directory: the sink writes beside the test, never in the repo.
fn sessionPath(a: std.mem.Allocator, tmp: *const std.testing.TmpDir, name: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, name });
}

test "neuron record: the JSONL parses, carries every captured layer, and a session publishes only whole" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try sessionPath(a, &tmp, "neuron.jsonl");
    defer a.free(path);

    const sink = try N.Sink.init(a, io, path, null);
    defer sink.destroy();
    sink.guards = .{ .open = 10, .close = 11 };

    var s = try N.Spool.init(a, 4, 3, 3);
    defer s.deinit();
    const n = [_]f32{ 3, 4, 0 };
    try s.put(0, 7, &.{ 5, 9, 255 }, &.{ 0.6, 0.4, 0.0 }, &n);
    try s.put(2, 7, &.{ 1, 2, 250 }, &.{ 0.5, 0.5, 0.0 }, &n);

    // nothing is visible until the session closes: a crash leaves no file that looks complete
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)));

    // a layer no forward wrote is not a layer of zeros; the text is escaped
    try sink.record(.{ .row = 0, .position = 7, .token = 42 }, .think, "a\"\n", &s);
    try sink.publish();
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    defer a.free(text);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, text, "\n"));

    var parsed = try std.json.parseFromSlice(std.json.Value, a, std.mem.trimEnd(u8, text, "\n"), .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    try std.testing.expectEqual(@as(i64, 7), o.get("position").?.integer);
    try std.testing.expectEqual(@as(i64, 42), o.get("token_id").?.integer);
    try std.testing.expectEqualStrings("THINK", o.get("phase").?.string);
    try std.testing.expectEqualStrings("a\"\n", o.get("text").?.string);
    const layers = o.get("layers").?.array;
    try std.testing.expectEqual(@as(usize, 2), layers.items.len); // layer 1 was never captured
    try std.testing.expectEqual(@as(i64, 0), layers.items[0].object.get("layer").?.integer);
    try std.testing.expectEqual(@as(i64, 2), layers.items[1].object.get("layer").?.integer);
    const l0 = layers.items[0].object;
    try std.testing.expectEqual(@as(usize, 3), l0.get("picks").?.array.items.len);
    try std.testing.expectEqual(@as(i64, 255), l0.get("picks").?.array.items[2].integer);
    // the slot weights are the row's own, in slot order, the shared expert's last
    try std.testing.expectApproxEqAbs(@as(f64, 0.6), l0.get("weights").?.array.items[0].float, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 0.4), l0.get("weights").?.array.items[1].float, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 0), l0.get("weights").?.array.items[2].float, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0), l0.get("shared_share").?.float, 1e-6);
    try std.testing.expectApproxEqAbs(-(0.6 * @log(0.6) + 0.4 * @log(0.4)), l0.get("router_entropy").?.float, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 3), l0.get("act_norm").?.array.items[0].float, 1e-6);
    // the shared expert's share reads its own slot, which is the last
    const l2 = layers.items[1].object;
    try std.testing.expectEqual(@as(i64, 250), l2.get("picks").?.array.items[2].integer);
    try std.testing.expectApproxEqAbs(@as(f64, 0), l2.get("weights").?.array.items[2].float, 1e-6);
}

test "neuron session: a split character and a rejected row still leave the reply exact" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try sessionPath(a, &tmp, "session.jsonl");
    defer a.free(path);

    const sink = try N.Sink.init(a, io, path, null);
    defer sink.destroy();
    sink.guards = .{ .open = 10, .close = 11 };

    // four rows spooled, one rejected: the acceptance-correctness gate is that the lines are the accepted
    // rows exactly — same count, same order, same ids, same positions — and the reply is their pieces joined
    var s = try N.Spool.init(a, 8, 1, 2);
    defer s.deinit();
    const n = [_]f32{ 1, 2 };
    for ([_]u64{ 21, 22, 23, 24 }) |p| try s.put(0, p, &.{ 3, 254 }, &.{ 0.5, 0.5 }, &n);

    // the guards are rows 1 and 3 of the window: the phase of every line is the state its own token left
    const win: Window = .{ .pending = 900, .tokens = &.{ 10, 902, 11 }, .positions = &.{ 21, 22, 23, 24 } };

    var buf: [8]N.Accepted = undefined;
    const accepted = try N.accepted(win, &.{ 0, 1, 3 }, &buf);
    const phases = [_]N.Phase{ .pre_think, .think, .post_think };
    // `é` arrives as two rows: the reply is the pieces joined, and the split cannot move a guard
    const pieces = [_][]const u8{ "\xC3", "\xA9", "x" };
    for (accepted, phases, pieces) |r, ph, piece| try sink.record(r, ph, piece, &s);
    try sink.publish();

    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    defer a.free(text);
    var lines = std.mem.splitScalar(u8, text, '\n');
    const Emitted = struct { position: i64, token: i64, phase: []const u8, text: []const u8 };
    var emitted: [8]Emitted = undefined;
    var count: usize = 0;
    while (lines.next()) |l| {
        if (l.len == 0) continue;
        var p = try std.json.parseFromSlice(std.json.Value, a, l, .{});
        defer p.deinit();
        const o = p.value.object;
        emitted[count] = .{
            .position = o.get("position").?.integer,
            .token = o.get("token_id").?.integer,
            .phase = try a.dupe(u8, o.get("phase").?.string),
            .text = try a.dupe(u8, o.get("text").?.string),
        };
        count += 1;
    }
    defer for (emitted[0..count]) |e| {
        a.free(e.phase);
        a.free(e.text);
    };
    try std.testing.expectEqual(@as(usize, 3), count);

    // the accepted rows and nothing else: the rejected row's position 23 has no line at all
    for (accepted, 0..) |r, i| {
        try std.testing.expectEqual(@as(i64, @intCast(r.position)), emitted[i].position);
        try std.testing.expectEqual(@as(i64, r.token), emitted[i].token);
    }
    for (emitted[0..count]) |e| try std.testing.expect(e.position != 23);
    // and the rejected row's fingerprint is still spooled: stage 2 reads it without a second pass
    try std.testing.expect(s.has(0));
    try std.testing.expectEqual(@as(u16, 3), s.get(0, 23).picks[0]);

    // the pieces' join is the model's reply, byte for byte, across the split character
    try std.testing.expectEqualStrings("", emitted[0].text);
    try std.testing.expectEqualStrings("\xC3\xA9", emitted[1].text);
    try std.testing.expectEqualStrings("PRE_THINK", emitted[0].phase);
    try std.testing.expectEqualStrings("THINK", emitted[1].phase);
    try std.testing.expectEqualStrings("POST_THINK", emitted[2].phase);
}
