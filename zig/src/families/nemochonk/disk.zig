//! NemoChonk CUDA kept states on disk (--learn-conversations, --spill-gib, and --learn Imprint).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const api = @import("engine_api");
const cfg = @import("config.zig");
const snap = @import("snap.zig");
const be = @import("backend.zig");
const rows = api.prompt_cache.rows;
const Allocator = std.mem.Allocator;

/// The store's view of a kept state: its 16-byte header, then the flat DeviceBuffer laid out by snap.zig.
pub const image: rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter };

const words = 16;
const Words = extern struct { at: u32, has_mtp: u32, kv8: u32, pad: u32 = 0 };

fn target(ptr: *anyopaque) *be.Backend {
    const b: *be.Backend = @ptrCast(@alignCast(ptr));
    if (b.ctx) |c| c.makeCurrent() catch {};
    return b;
}

fn wordsOf(s: *const snap.Saved) Words {
    return .{ .at = s.at, .has_mtp = @intFromBool(s.has_mtp), .kv8 = @intFromBool(s.kv8) };
}

/// Header, then each DSA layer's K, V, and indexer rows (row-aligned for 256-token block sharing),
/// then the fixed GDP recurrent/conv state and optional MTP state as one own-state tail part.
fn parts(ptr: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) anyerror!void {
    const b: *const be.Backend = @ptrCast(@alignCast(ptr));
    try partsOf(&b.w.config, at, b.use_mtp, b.kv8, out, a);
}

pub fn partsOf(c: *const cfg.Config, at: u32, has_mtp: bool, kv8: bool, out: *std.ArrayList(rows.image.Part), a: Allocator) !void {
    const total = snap.bytes(c, at, has_mtp, kv8);
    const kv_elem: u64 = if (kv8) 1 else 2;
    const kv_row = c.head_dim * kv_elem;
    const idx_row = c.dsa_idx_dim * 2;
    const kv_len = @as(u64, at) * kv_row;
    const idx_len = @as(u64, at) * idx_row;
    const trunk_kv = @as(u64, c.n_dsa) * (2 * kv_len + idx_len);

    try out.append(a, .{ .bytes = words });
    for (0..c.n_dsa) |_| {
        try out.append(a, .{ .bytes = kv_len, .row = @intCast(kv_row) });
        try out.append(a, .{ .bytes = kv_len, .row = @intCast(kv_row) });
        try out.append(a, .{ .bytes = idx_len, .row = @intCast(idx_row) });
    }
    try out.append(a, .{ .bytes = total - trunk_kv });
}

fn gather(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, out: []u8) anyerror!void {
    const b = target(ptr);
    const s: *const snap.Saved = @ptrCast(@alignCast(saved));
    const w = wordsOf(s);
    var o: usize = 0;
    var copied_gpu = false;
    for (ranges) |g| {
        var off: usize = @intCast(g.off);
        var len: usize = @intCast(g.len);
        if (off + len > words + s.buf.len) return error.BadKeptRange;
        if (off < words) {
            const n = @min(len, words - off);
            @memcpy(out[o..][0..n], std.mem.asBytes(&w)[off..][0..n]);
            o += n;
            off += n;
            len -= n;
        }
        if (len == 0) continue;
        try b.d.check(b.d.api.cuMemcpyDtoHAsync_v2(out[o..].ptr, s.buf.ptr + (off - words), len, b.s.handle), "nemochonk disk gather");
        copied_gpu = true;
        o += len;
    }
    if (copied_gpu) try b.s.synchronize();
}

fn blank(ptr: *anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
    const b = target(ptr);
    return @ptrCast(try snap.blank(b.gpa, b.d, &b.w.config, at, b.use_mtp, b.kv8));
}

fn scatter(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, in: []const u8) anyerror!void {
    const b = target(ptr);
    const s: *snap.Saved = @ptrCast(@alignCast(saved));
    var w = wordsOf(s);
    var o: usize = 0;
    var copied_gpu = false;
    for (ranges) |g| {
        var off: usize = @intCast(g.off);
        var len: usize = @intCast(g.len);
        if (off + len > words + s.buf.len) return error.BadKeptRange;
        if (off < words) {
            const n = @min(len, words - off);
            @memcpy(std.mem.asBytes(&w)[off..][0..n], in[o..][0..n]);
            o += n;
            off += n;
            len -= n;
        }
        if (len == 0) continue;
        try b.d.check(b.d.api.cuMemcpyHtoDAsync_v2(s.buf.ptr + (off - words), in[o..].ptr, len, b.s.handle), "nemochonk disk scatter");
        copied_gpu = true;
        o += len;
    }
    if (copied_gpu) try b.s.synchronize();
    if (w.at != s.at or w.has_mtp != @intFromBool(s.has_mtp) or w.kv8 != @intFromBool(s.kv8)) return error.KeptWordsDiffer;
}

/// Write a single Imprint (--learn) state file atomically under `dir/<key>.nc`.
pub fn writeImprint(ptr: *anyopaque, saved: api.prompt_cache.Saved, dir: [:0]const u8, key: u64) anyerror!void {
    const b = target(ptr);
    const s: *const snap.Saved = @ptrCast(@alignCast(saved));
    const total = words + s.buf.len;
    const host = try b.gpa.alloc(u8, total);
    defer b.gpa.free(host);
    const w = wordsOf(s);
    @memcpy(host[0..words], std.mem.asBytes(&w));
    if (s.buf.len > 0) {
        try b.d.check(b.d.api.cuMemcpyDtoHAsync_v2(host[words..].ptr, s.buf.ptr, s.buf.len, b.s.handle), "nemochonk imprint dtoh");
        try b.s.synchronize();
    }
    var tmp_buf: [1100]u8 = undefined;
    var dst_buf: [1100]u8 = undefined;
    const tmp = try std.fmt.bufPrintSentinel(&tmp_buf, "{s}/{x:0>16}.nc.part", .{ dir, key }, 0);
    const dst = try std.fmt.bufPrintSentinel(&dst_buf, "{s}/{x:0>16}.nc", .{ dir, key }, 0);
    const fd = std.c.open(tmp.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    if (fd < 0) return error.ImprintWrite;
    var closed = false;
    errdefer {
        if (!closed) _ = std.c.close(fd);
        _ = std.c.unlink(tmp.ptr);
    }
    var written: usize = 0;
    while (written < host.len) {
        const n = std.c.write(fd, host[written..].ptr, host.len - written);
        if (n <= 0) return error.ImprintWrite;
        written += @intCast(n);
    }
    _ = std.c.close(fd);
    closed = true;
    if (std.c.rename(tmp.ptr, dst.ptr) != 0) return error.ImprintWrite;
}

/// Read a single Imprint (--learn) state file under `dir/<key>.nc` back into a new DeviceBuffer.
pub fn readImprint(ptr: *anyopaque, dir: [:0]const u8, key: u64, at: u32) anyerror!api.prompt_cache.Saved {
    const b = target(ptr);
    const s = try snap.blank(b.gpa, b.d, &b.w.config, at, b.use_mtp, b.kv8);
    errdefer snap.drop(b.gpa, b.s, s);
    const total = words + s.buf.len;
    const host = try b.gpa.alloc(u8, total);
    defer b.gpa.free(host);
    var path_buf: [1100]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/{x:0>16}.nc", .{ dir, key }, 0);
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.ImprintRead;
    defer _ = std.c.close(fd);
    var got: usize = 0;
    while (got < host.len) {
        const n = std.c.read(fd, host[got..].ptr, host.len - got);
        if (n <= 0) return error.ImprintRead;
        got += @intCast(n);
    }
    var w: Words = undefined;
    @memcpy(std.mem.asBytes(&w), host[0..words]);
    if (w.at != s.at or w.has_mtp != @intFromBool(s.has_mtp) or w.kv8 != @intFromBool(s.kv8)) return error.KeptWordsDiffer;
    if (s.buf.len > 0) {
        try b.d.check(b.d.api.cuMemcpyHtoDAsync_v2(s.buf.ptr, host[words..].ptr, s.buf.len, b.s.handle), "nemochonk imprint htod");
        try b.s.synchronize();
    }
    return @ptrCast(s);
}

pub fn forgetImprint(_: *anyopaque, dir: [:0]const u8, key: u64) void {
    var path_buf: [1100]u8 = undefined;
    const path = std.fmt.bufPrintSentinel(&path_buf, "{s}/{x:0>16}.nc", .{ dir, key }, 0) catch return;
    _ = std.c.unlink(path.ptr);
}

/// Bind the CUDA context so background disk threads can make it current before DtoH/HtoD copies.
pub fn bind(b: *be.Backend, ctx: *const cuda.Context) void {
    b.ctx = ctx;
}

/// A fixed prompt's state at the first chunk cut, hashed (a kernel or driver change moves it), and its prompt rate.
pub fn probe(a: Allocator, io: std.Io, backend: lanes.backend.Backend, b: *be.Backend) !struct { hash: u64, rate: f64 } {
    var toks: [be.prompt_rows + 40]u32 = undefined;
    for (&toks, 0..) |*x, i| x.* = @intCast(1000 + i * 7919 % 50000);
    const Hook = struct {
        b: *be.Backend,
        saved: ?*snap.Saved = null,
        failed: ?anyerror = null,
        fn at(ptr: *anyopaque, s: *lanes.Stream, mark: u32) void {
            const p: *@This() = @ptrCast(@alignCast(ptr));
            p.saved = p.b.saveState(s, mark) catch |e| {
                p.failed = e;
                return;
            };
        }
    };
    var hook: Hook = .{ .b = b };
    defer if (hook.saved) |saved| b.dropState(saved);
    const marks = [_]u32{be.prompt_rows};
    var s = try lanes.Stream.init(a, .{ .id = "probe", .prompt = &toks, .max_new = 1, .reuse = .{ .marks = &marks, .hook = .{ .ptr = &hook, .at = Hook.at } } });
    defer s.deinit(a);
    const ns = pass: {
        defer backend.vtable.release(backend.ptr, &s);
        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
        try backend.vtable.prefill(backend.ptr, &s);
        try b.s.synchronize();
        break :pass std.Io.Clock.awake.now(io).toNanoseconds() - t0;
    };
    const saved = hook.saved orelse return hook.failed orelse error.ProbeUnmarked;
    const host = try a.alloc(u8, saved.buf.len);
    defer a.free(host);
    try b.d.check(b.d.api.cuMemcpyDtoHAsync_v2(host.ptr, saved.buf.ptr, saved.buf.len, b.s.handle), "nemochonk probe dtoh");
    try b.s.synchronize();
    var h = std.hash.Wyhash.init(0x4e43);
    h.update(std.mem.asBytes(&wordsOf(saved)));
    h.update(host);
    return .{ .hash = h.final(), .rate = @as(f64, @floatFromInt(toks.len)) / (@as(f64, @floatFromInt(@max(ns, 1))) / 1e9) };
}

pub fn longest(ptr: *anyopaque) u32 {
    const b: *const be.Backend = @ptrCast(@alignCast(ptr));
    return @intCast(@min(b.context, std.math.maxInt(u32)));
}

pub fn facts(b: *const be.Backend) [2]u64 {
    return .{ @intFromBool(b.use_mtp), @intFromBool(b.kv8) };
}

test "nemochonk disk parts sum to words + exact snapshot bytes" {
    const t = std.testing;
    var c = try cfg.parse(t.allocator, cfg.nano_fixture);
    defer c.deinit(t.allocator);
    for ([_]bool{ false, true }) |kv8| {
        for ([_]bool{ false, true }) |has_mtp| {
            var out: std.ArrayList(rows.image.Part) = .empty;
            defer out.deinit(t.allocator);
            try partsOf(&c, 4096, has_mtp, kv8, &out, t.allocator);
            var sum: u64 = 0;
            for (out.items) |p| sum += p.bytes;
            try t.expectEqual(words + snap.bytes(&c, 4096, has_mtp, kv8), sum);
            try t.expectEqual(@as(usize, 1 + 3 * c.n_dsa + 1), out.items.len);
        }
    }
}
