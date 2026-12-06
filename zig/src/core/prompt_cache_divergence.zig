//! Diagnose a re-rendered reply without changing exact-prefix lookup or restore.
//!
//! `TENSORFOLD_CACHE_TRACE=1` reports, per request, where the prompt first disagrees with the
//! kept states: the kept positions, the resumed one, and the token index of the first difference.
//! A total miss reports the longest common prefix any kept state shares with the request, which is
//! where the client's bytes changed.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");

pub const Difference = struct { at: usize, kept: u32, request: u32 };

var traced: ?bool = null;

/// TENSORFOLD_CACHE_TRACE: 1, on or true turns the per-request report on; anything else leaves it off.
fn traceEnabled() bool {
    if (traced) |t| return t;
    const on = blk: {
        const raw = std.c.getenv("TENSORFOLD_CACHE_TRACE") orelse break :blk false;
        const v = std.mem.span(raw);
        break :blk std.mem.eql(u8, v, "1") or std.mem.eql(u8, v, "on") or std.mem.eql(u8, v, "true");
    };
    traced = on;
    return on;
}

fn common(kept: []const u32, request: []const u32) usize {
    const n = @min(kept.len, request.len);
    return std.mem.indexOfDiff(u32, kept[0..n], request[0..n]) orelse n;
}

fn logPositions(s: *const pc.Store) void {
    var buf: [512]u8 = undefined;
    var n: usize = 0;
    var shown: usize = 0;
    for (s.by_position.items) |e| {
        if (e.expired or shown == 16) continue;
        shown += 1;
        const piece = std.fmt.bufPrint(buf[n..], "{s}{d}", .{ if (n == 0) "" else ",", e.at }) catch break;
        n += piece.len;
    }
    std.log.info("prompt cache trace: {d} kept positions [{s}]", .{ s.by_position.items.len, buf[0..n] });
}

pub fn find(s: *const pc.Store, prompt: []const u32, spans: []const modes.Span, from: ?*const pc.Entry) ?Difference {
    const resumed = from orelse return null;
    for (s.by_position.items) |e| {
        if (e.at <= resumed.at) break;
        if (e.expired or e.shared or e.born == 0 or e.born > resumed.tokens.len or
            !@import("cache_images.zig").matches(s, e)) continue;
        const at = std.mem.indexOfDiff(u32, e.tokens, prompt) orelse continue;
        if (at < e.born or at >= e.tokens.len or at >= prompt.len or
            !modes.equal(e.decode_spans, spans, @intCast(at))) continue;
        return .{ .at = at, .kept = e.tokens[at], .request = prompt[at] };
    }
    return null;
}

/// The longest common prefix any kept state shares with the request, and whose it is (a total miss).
const Best = struct { at: usize, of: u32, kept: ?u32, request: ?u32 };

/// Why `find` skipped this kept state for this request, in its own order; null when it qualifies.
fn rejectReason(s: *const pc.Store, e: *const pc.Entry, prompt: []const u32, starts: []const u32, spans: []const modes.Span) ?[]const u8 {
    if (e.expired) return "expired";
    if (e.tokens.len > prompt.len) return "state is longer than the prompt";
    if (e.at >= prompt.len) return "state covers the whole prompt";
    if (!s.usable(e.at, starts)) return "not a chunk start of this request (planned marks)";
    const n = e.tokens.len;
    if (prompt[n - 1] != e.tokens[n - 1] or !std.mem.eql(u32, prompt[0..n], e.tokens)) return "bytes differ";
    if (!modes.equal(e.decode_spans, spans, e.at)) return "canonical spans differ";
    if (!@import("cache_images.zig").matches(s, e)) return "images differ";
    return null;
}

fn bestCommon(s: *const pc.Store, prompt: []const u32) ?Best {
    var best: ?Best = null;
    for (s.by_position.items) |e| {
        if (e.expired or e.shared or e.tokens.len == 0) continue;
        const at = common(e.tokens, prompt);
        if (best == null or at > best.?.at) best = .{
            .at = at,
            .of = e.at,
            .kept = if (at < e.tokens.len) e.tokens[at] else null,
            .request = if (at < prompt.len) prompt[at] else null,
        };
    }
    return best;
}

pub fn report(s: *const pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span, from: ?*const pc.Entry) void {
    const testing = @import("builtin").is_test;
    if (!testing and !traceEnabled() and !std.log.logEnabled(.debug, .default)) return;
    const resumed = from orelse {
        if (testing) return;
        logPositions(s);
        const b = bestCommon(s, prompt) orelse {
            std.log.info("prompt cache trace: {d} tokens, no kept state; cold", .{prompt.len});
            return;
        };
        std.log.info(
            "prompt cache trace: {d} tokens, no kept state resumed; longest common prefix {d} with the state at {d} (kept {?d} vs request {?d})",
            .{ prompt.len, b.at, b.of, b.kept, b.request },
        );
        logRejects(s, prompt, starts, spans, 0);
        return;
    };
    const d = find(s, prompt, spans, resumed) orelse {
        if (testing) return;
        logPositions(s);
        std.log.info(
            "prompt cache trace: {d} tokens, resumed at {d}; no longer kept state disagrees", .{ prompt.len, resumed.at });
        logRejects(s, prompt, starts, spans, resumed.at);
        return;
    };
    const fmt = "prompt cache: saved reply diverges at {d}: kept token {d}, request token {d}; resuming at {d}";
    const args = .{ d.at, d.kept, d.request, resumed.at };
    if (testing) return @import("prompt_cache_note.zig").hear(fmt, args);
    std.log.info("prompt cache trace: {d} tokens, resumed at {d};", .{ prompt.len, resumed.at });
    logPositions(s);
    std.log.info(fmt, args);
    logRejects(s, prompt, starts, spans, resumed.at);
}

/// Every kept state longer than the resumed one, with the reason `find` skipped it (trace only).
fn logRejects(s: *const pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span, resumed_at: u32) void {
    for (s.by_position.items) |e| {
        if (e.at <= resumed_at) break;
        const why = rejectReason(s, e, prompt, starts, spans) orelse "QUALIFIES (lookup bug: a longer state matches)";
        if (std.mem.eql(u8, why, "bytes differ")) {
            const at = common(e.tokens, prompt);
            const kept: ?u32 = if (at < e.tokens.len) e.tokens[at] else null;
            const req: ?u32 = if (at < prompt.len) prompt[at] else null;
            std.log.info(
                "prompt cache trace: skipped state at {d} ({d} tokens): bytes differ at {d} (kept {?d} vs request {?d})",
                .{ e.at, e.tokens.len, at, kept, req },
            );
        } else {
            std.log.info("prompt cache trace: skipped state at {d} ({d} tokens): {s}", .{ e.at, e.tokens.len, why });
        }
    }
}
