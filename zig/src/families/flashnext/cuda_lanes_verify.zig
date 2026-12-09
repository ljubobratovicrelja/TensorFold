//! A round's drafted windows grouped into shared verify passes (cuda_lanes.zig's verifyFn).
const std = @import("std");
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const be = lanes.backend;

/// A monotonic nanosecond reading: `TF_TAP_TIME` is a throwaway instrument and this module holds no
/// `Io`, so it reads the clock directly rather than growing a field for one experiment.
fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @intCast(@max(0, ts.sec) * std.time.ns_per_s + ts.nsec);
}

/// Windows a shared pass takes at most (a round's streams).
const round_streams = 32;

/// The drafted windows verified in shared passes of up to `cap` rows (both ranks' at TP=2), then drawn.
pub fn windows(self: anytype, wins: []const be.Window, out: []be.Verified, drafted: []const usize, row_ids: []const [mtp.max_rows]u32, cap: usize) !void {
    var seqs: [round_streams]*prompt.Seq = undefined;
    var ds: [round_streams]*mtp.Draft = undefined;
    var idss: [round_streams][]const u32 = undefined;
    var group: [round_streams]*lanes.Stream = undefined;
    var lens: [round_streams]usize = @splat(0);
    var at: usize = 0;
    while (at < drafted.len) {
        var n: usize = 0;
        var rows: usize = 0;
        while (at + n < drafted.len and n < round_streams) : (n += 1) {
            const w = wins[drafted[at + n]];
            if (n > 0 and rows + w.rows() > cap) break;
            const l = try self.lane(w.stream);
            seqs[n] = &l.seq;
            ds[n] = &l.draft.?;
            idss[n] = row_ids[drafted[at + n]][0..w.rows()];
            group[n] = w.stream;
            lens[n] = w.rows();
            rows += w.rows();
        }
        if (n == 1 or cap <= 1) {
            for (drafted[at..][0..n], seqs[0..n], ds[0..n], idss[0..n]) |wi, q, d, ids| {
                var t0: u64 = 0;
                if (std.c.getenv("TF_TAP_TIME") != null) t0 = nowNs();
                // a lone window is a pass over one stream's own rows: its tap ring takes them, and the
                // drafter finds them here (a batched pass with no destination table writes no ring, which
                // is why `cap = 1` was the drafter's cap before the table existed)
                const o = self.opsTapped(wins[wi].stream);
                // The slots this pass writes are `fed0 .. fed0 + n`: the window's own rows, which the
                // position check in cuda_lanes.zig names `seq.fed + 1 + r` (one-based token positions),
                // written to the ring zero-based from the fed the pass starts at (`Pass.tapRingWrite`'s
                // `pos0`) — the same coordinate a prompt chunk notes as `[at, cut.stop)` and a plain
                // round as `[fed - 1, fed)`. Read before the pass, because `verify` moves `seq.fed` by
                // `ids.len`: after it, `q.fed` is one window further on and names slots nothing wrote.
                const fed0 = q.fed;
                try o.verify(q, d, ids);
                if (std.c.getenv("TF_TAP_TIME") != null) {
                    try o.e.stream.*.synchronize();
                    const t1 = nowNs();
                    std.log.info("verify window: {d} rows, {d:.1} ms", .{ ids.len, @as(f64, @floatFromInt(t1 - t0)) / 1e6 });
                }
                if (self.drafter) |draft2| draft2.note(wins[wi].stream, fed0, fed0 + @as(u64, @intCast(ids.len)));
            }
        } else if (self.ranks) |r| {
            // a ranked pass carries no per-lane destination: the collective's verify has no hook
            try r.verifyMany(@TypeOf(self.tri()), self.tri(), seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr);
        } else {
            // A shared pass writes a ring a lane through the destination table, so a drafting round can
            // batch: one pass over all its lanes' rows, each lane's collapsed rows landing in that lane's
            // own ring at that lane's own position (`Pass.tapRingWrite`'s per-lane path).
            const tap = try self.tapGroup(.{}, group[0..n], lens[0..n]);
            // read before the pass: `verifyMany` moves each `fed` by its window, and both the destination
            // and the note must name the rows this pass writes, not the next window's slots
            var fed0: [round_streams]u64 = @splat(0);
            for (0..n) |i| fed0[i] = seqs[i].fed;
            try self.ops().verifyMany(seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr, tap);
            // the pass wrote each lane's ring, so each lane's span is now covered — the same spans the lone
            // path notes, one per lane. Without a table the pass wrote no ring and notes nothing.
            if (tap.n_tap_lanes > 0) if (self.drafter) |dr| for (0..n) |i| dr.note(group[i], fed0[i], fed0[i] + @as(u64, @intCast(lens[i])));
        }
        if (n > 1 and cap > 1 and self.ranks == null) {
            var sms: [round_streams]?mtp.Sampling = undefined;
            var masks: [round_streams][]const u32 = undefined;
            var outputs: [round_streams][]u32 = undefined;
            for (drafted[at..][0..n], 0..) |wi, i| {
                sms[i] = withThinkBias(wins[wi].stream);
                masks[i] = wins[wi].masks;
                outputs[i] = out[wi].sampled[0..wins[wi].rows()];
            }
            try self.ops().drawsMany(self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n]);
        } else for (drafted[at..][0..n], ds[0..n]) |wi, d| try self.ops().draws(d, withThinkBias(wins[wi].stream), wins[wi].masks, out[wi].sampled[0..wins[wi].rows()]);
        at += n;
    }
}

fn withThinkBias(s: anytype) ?mtp.Sampling {
    var sm = s.sampling orelse return null;
    if (!s.think_open or s.think_budget == 0 or s.think_end < 0) return sm;
    const done: f64 = @floatFromInt(s.emitted().len);
    const budget: f64 = @floatFromInt(s.think_budget);
    const progress = done / budget;
    if (progress < 0.80) return sm;
    const ramp = @min(1.0, (progress - 0.80) / 0.45);
    sm.think_end = @intCast(s.think_end);
    sm.think_end_bias = @floatCast(0.001 + ramp * 8.0);
    return sm;
}

test "withThinkBias ramps from 80% to 125% of think_budget" {
    const t = std.testing;
    const Mock = struct {
        sampling: ?mtp.Sampling = .{ .seed = 1 },
        think_open: bool = true,
        think_budget: u32 = 100,
        think_end: i64 = 42,
        n: usize = 0,
        pub fn emitted(self: *const @This()) []const u32 {
            const buf: [150]u32 = @splat(0);
            return buf[0..self.n];
        }
    };
    var m = Mock{ .n = 79 };
    try t.expectEqual(@as(f32, 0.0), withThinkBias(&m).?.think_end_bias);
    m.n = 80;
    const at80 = withThinkBias(&m).?;
    try t.expectEqual(@as(?u32, 42), at80.think_end);
    try t.expect(at80.think_end_bias > 0.0 and at80.think_end_bias < 0.1);
    m.n = 125;
    const at125 = withThinkBias(&m).?;
    try t.expect(at125.think_end_bias > 8.0);
    m.think_open = false;
    try t.expectEqual(@as(f32, 0.0), withThinkBias(&m).?.think_end_bias);
}

test {
    _ = @import("cuda_lanes_verify_test.zig");
}
