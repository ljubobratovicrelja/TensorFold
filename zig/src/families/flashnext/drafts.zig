//! The decode's draft widths: the depth rule over recent landing, and copy drafts from the token history.
//!
//! The governed depth rule is close in effect to `--mtp-confidence` (cuda_lanes_draft.zig's stop): the
//! confidence cut already narrows most rounds, so acceptance-driven width mostly re-derives it. The two
//! overlap — enabling both is fine, but expect the governor to matter only where confidence and landing
//! disagree, and measure before trusting a win.
const std = @import("std");

/// Round width from recent landing: 3 (prose), 6 while drafts land (code), the widest while nearly all land.
pub const DepthRule = struct {
    rate: f64 = 0.6, // moving average of the head's drafts landed over drafts offered
    depth: usize = 3,
    /// The widest the rule may pick: the configured depth, which a governed rule starts at.
    cap: usize = 8,
    pair: bool = false, // speed-up mode: even windows only (an odd window's last row costs a Mac a whole expert row)

    /// A rule over a lane's configured depth: it starts there, so the first round is the round it would have been.
    pub fn governed(cap: usize) DepthRule {
        return .{ .depth = cap, .cap = cap };
    }

    pub fn pick(self: *const DepthRule) usize {
        return @min(self.depth, self.cap);
    }

    /// A head round's drafts and how many landed: 3, 6 or 8 on one Mac, 3 or 7 on the pair, never past the cap.
    pub fn update(self: *DepthRule, depth: usize, landed: usize) void {
        if (depth == 0) return;
        self.rate = 0.7 * self.rate + 0.3 * @as(f64, @floatFromInt(landed)) / @as(f64, @floatFromInt(depth));
        if (self.pair) {
            if (self.depth == 3 and self.rate > 0.95) self.depth = @min(7, self.cap) else if (self.depth == 7 and self.rate < 0.8) self.depth = 3;
            return;
        }
        if (self.depth == 3 and self.rate > 0.8) {
            self.depth = @min(6, self.cap);
        } else if (self.depth == 6 and self.rate > 0.74) {
            self.depth = @min(8, self.cap);
        } else if (self.depth == 8 and self.rate < 0.62) {
            self.depth = 6;
        } else if (self.depth == 6 and self.rate < 0.65) self.depth = 3;
    }
};

test "the pair's depth rule keeps every window even" {
    var pair: DepthRule = .{ .pair = true };
    for (0..20) |_| pair.update(pair.pick(), pair.pick());
    try std.testing.expectEqual(@as(usize, 7), pair.pick());
    for (0..20) |_| pair.update(pair.pick(), 1);
    try std.testing.expectEqual(@as(usize, 3), pair.pick());
    var one: DepthRule = .{};
    for (0..20) |_| one.update(one.pick(), one.pick());
    try std.testing.expectEqual(@as(usize, 8), one.pick());
}

test "a governed depth rule starts at its lane's depth, widens toward the ladder and falls to three, never past the cap" {
    var eight: DepthRule = .governed(8);
    try std.testing.expectEqual(@as(usize, 8), eight.pick());
    // every draft landing keeps the widest rung, and never past the configured eight
    for (0..20) |_| eight.update(eight.pick(), eight.pick());
    try std.testing.expectEqual(@as(usize, 8), eight.pick());
    try std.testing.expect(eight.pick() <= eight.cap);
    // few landing narrows it to three and leaves it there
    for (0..20) |_| eight.update(eight.pick(), 1);
    try std.testing.expectEqual(@as(usize, 3), eight.pick());
    // a configured six is never picked past six, however well the drafts land
    var six: DepthRule = .governed(6);
    for (0..20) |_| six.update(six.pick(), six.pick());
    try std.testing.expectEqual(@as(usize, 6), six.pick());
    // from three, all of them landing widens a round to the cap
    var three: DepthRule = .{ .cap = 6 };
    for (0..20) |_| three.update(three.pick(), three.pick());
    try std.testing.expectEqual(@as(usize, 6), three.pick());
}

/// Copies into `out` what followed the latest earlier match of `hist`'s longest repeated suffix (`min`..8), or 0.
pub fn copyDrafts(hist: []const u32, min: usize, out: []u32) usize {
    const n = hist.len;
    if (n < min + 1) return 0;
    var len: usize = @min(8, n - 1);
    while (len >= min) : (len -= 1) {
        const suffix = hist[n - len ..];
        var end: usize = n - 1;
        while (end >= len) : (end -= 1) {
            if (std.mem.eql(u32, hist[end - len .. end], suffix)) {
                const k = @min(out.len, n - end);
                @memcpy(out[0..k], hist[end .. end + k]);
                return k;
            }
        }
    }
    return 0;
}

test {
    _ = @import("drafts_cost.zig");
}
