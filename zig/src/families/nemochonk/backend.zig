//! NemoChonk CUDA backend implementing lanes.backend.Backend with chunked prefill, exact rollback, and 3-token MTP.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const snap = @import("snap.zig");

const Allocator = std.mem.Allocator;
const be = lanes.backend;
const Stream = lanes.Stream;

pub const prompt_rows = st.prompt_rows;
pub const max_window = st.decode_rows;
const ring: usize = 512;

const Lane = struct {
    slot: usize,
    len: u64 = 0,
    base: u64 = 0,
    mtp_len: u64 = 0,
    rows: std.ArrayList(u32) = .empty,
    held: std.ArrayList(u32) = .empty,
    sampled: bool = false,
    need_mtp_bridge: bool = false,
    fill: ?usize = null,
};

pub const Backend = struct {
    gpa: Allocator,
    d: *const cuda.Driver,
    w: *const wts.Weights,
    k: *const kern.Kernels,
    s: cuda.Stream,
    slots: []st.Slot,
    free: []bool,
    sc: st.Scratch,
    lanes_map: std.AutoHashMapUnmanaged(*const Stream, Lane) = .empty,
    ring_tok: cuda.DeviceBuffer, // [ring + max_window] u32
    meta: cuda.DeviceBuffer, // [max_window] int32x4 for sample.Draws
    mtp_hist: cuda.DeviceBuffer, // [max_window, dim] BF16 trunk hidden states of last verify
    mtp_tmp: cuda.DeviceBuffer, // [max_window, dim] BF16 MTP output hidden states
    next: u64 = 0,
    context: usize,
    use_mtp: bool,
    mtp_depth: u32,

    pub fn init(gpa: Allocator, d: *const cuda.Driver, w: *const wts.Weights, k: *const kern.Kernels, s: cuda.Stream, context: usize, n_slots: usize, drafts: bool, mtp_drafts: ?u32) !Backend {
        const has_mtp = drafts and w.mtp != null;
        const slots = try gpa.alloc(st.Slot, n_slots);
        errdefer gpa.free(slots);
        var built: usize = 0;
        errdefer for (slots[0..built]) |*sl| sl.deinit();
        for (slots) |*sl| {
            sl.* = try st.Slot.init(d, &w.config, context, has_mtp);
            built += 1;
        }
        const free = try gpa.alloc(bool, n_slots);
        errdefer gpa.free(free);
        @memset(free, true);

        var sc = try st.Scratch.init(d, &w.config, context);
        errdefer sc.deinit();
        var ring_tok = try cuda.DeviceBuffer.alloc(d, (ring + max_window) * 4);
        errdefer ring_tok.free();
        var meta = try cuda.DeviceBuffer.alloc(d, max_window * 16);
        errdefer meta.free();
        var mtp_hist = try cuda.DeviceBuffer.alloc(d, max_window * w.config.dim * 2);
        errdefer mtp_hist.free();
        var mtp_tmp = try cuda.DeviceBuffer.alloc(d, (max_window + 2) * w.config.dim * 2);
        errdefer mtp_tmp.free();

        const depth: u32 = if (has_mtp) @min(mtp_drafts orelse @as(u32, @intCast(w.config.mtp_depth)), @as(u32, @intCast(max_window - 1))) else 0;
        return .{
            .gpa = gpa,
            .d = d,
            .w = w,
            .k = k,
            .s = s,
            .slots = slots,
            .free = free,
            .sc = sc,
            .ring_tok = ring_tok,
            .meta = meta,
            .mtp_hist = mtp_hist,
            .mtp_tmp = mtp_tmp,
            .context = context,
            .use_mtp = has_mtp and depth > 0,
            .mtp_depth = depth,
        };
    }

    pub fn deinit(x: *Backend) void {
        var it = x.lanes_map.valueIterator();
        while (it.next()) |l| {
            l.rows.deinit(x.gpa);
            l.held.deinit(x.gpa);
        }
        x.lanes_map.deinit(x.gpa);
        x.mtp_tmp.free();
        x.mtp_hist.free();
        x.meta.free();
        x.ring_tok.free();
        x.sc.deinit();
        for (x.slots) |*sl| sl.deinit();
        x.gpa.free(x.slots);
        x.gpa.free(x.free);
    }

    pub fn backend(x: *Backend) be.Backend {
        return .{ .ptr = x, .vtable = &vtable, .chunk_invariant = true };
    }

    pub fn facts(x: *const Backend) lanes.Model {
        return .{
            .exact_width = max_window,
            .gpu_tokens = false,
            .mtp = x.use_mtp,
            .speculate = x.use_mtp,
            .speculate_early = false,
            .drafts = x.mtp_depth,
            .hidden_rows = true,
            .batch_rows = max_window,
            .max_streams = @intCast(x.slots.len),
        };
    }

    const vtable: be.Backend.VTable = .{
        .prefill = prefill,
        .prefill_step = prefillStep,
        .first = first,
        .queue = queue,
        .read = read,
        .verify = verify,
        .keep = keep,
        .draft = draft,
        .release = release,
        .reports_fill = true,
    };

    fn self(ptr: *anyopaque) *Backend {
        return @ptrCast(@alignCast(ptr));
    }

    fn upload(x: *Backend, dst: u64, bytes: []const u8) !void {
        try x.d.check(x.d.api.cuMemcpyHtoDAsync_v2(dst, bytes.ptr, bytes.len, x.s.handle), "cuMemcpyHtoDAsync");
    }

    /// Draw `rows` tokens from FP32 `logits_f32` into `ring_tok[at .. at+rows]`.
    fn drawRows(x: *Backend, l: *const Lane, logits_f32: u64, rows: usize, pos0: u64, at: usize) !void {
        const v = x.w.config.vocab_size;
        const dst = x.ring_tok.ptr + at * 4;
        if (!l.sampled) {
            return x.k.argmaxF32(x.s, logits_f32, dst, rows, v);
        }
        try x.k.f32ToBf16(x.s, logits_f32, x.sc.logits_bf16.ptr, rows * v);
        const m = [4]i32{ @intCast(pos0 - 1), 0, 0, 0 };
        try x.upload(x.meta.ptr, std.mem.asBytes(&m));
        try x.k.draws.draw(x.s, x.sc.logits_bf16.ptr, v, x.slots[l.slot].rule.ptr, x.meta.ptr, 0, dst, rows, null, null);
    }

    fn readTokens(x: *Backend, at: usize, out: []u32) !void {
        try x.s.synchronize();
        try x.ring_tok.download(at * 4, std.mem.sliceAsBytes(out));
    }

    fn nextHandle(x: *Backend) usize {
        const h = x.next;
        x.next += 1;
        return @intCast(h % ring);
    }

    fn opening(x: *Backend, s: *Stream) !*Lane {
        const p = s.prompt();
        if (p.len == 0) return error.EmptyPrompt;
        if (s.images.len > 0) return error.NemoChonkTextOnly;
        if (p.len + @as(usize, s.max_new) + max_window > x.context) return error.PastContext;
        const got = try x.lanes_map.getOrPut(x.gpa, s);
        if (!got.found_existing) {
            const slot = std.mem.indexOfScalar(bool, x.free, true) orelse {
                x.lanes_map.removeByPtr(got.key_ptr);
                return error.NoFreeSlot;
            };
            x.free[slot] = false;
            got.value_ptr.* = .{ .slot = slot };
        }
        const l = got.value_ptr;
        l.sampled = false;
        l.len = 0;
        l.mtp_len = 0;
        l.held.clearRetainingCapacity();
        if (s.sampling) |sp| if (sp.temperature > 0) {
            const r = cuda.sample.Rule.from(lanes.gpu_rule.rule(sp));
            try x.upload(x.slots[l.slot].rule.ptr, std.mem.asBytes(&r));
            l.sampled = true;
        };
        s.cached = 0;
        l.need_mtp_bridge = false;
        if (s.reuse.saved) |raw| {
            const saved: *const snap.Saved = @ptrCast(@alignCast(raw));
            if (saved.at == s.reuse.at and saved.at > 0 and saved.at < p.len and saved.has_mtp == x.use_mtp) {
                if (snap.restore(x.d, x.s, &x.slots[l.slot], &x.w.config, saved)) {
                    l.len = saved.at;
                    l.mtp_len = if (x.use_mtp) saved.at - 1 else 0;
                    l.need_mtp_bridge = x.use_mtp;
                    l.fill = saved.at;
                    s.cached = saved.at;
                    s.fill_at.store(@intCast(saved.at), .monotonic);
                    return l;
                } else |_| {
                    s.reuse_failed = true;
                }
            } else {
                s.reuse_failed = true;
            }
        }
        try x.slots[l.slot].reset(x.d, x.s);
        l.fill = 0;
        s.fill_at.store(0, .monotonic);
        return l;
    }

    fn chunk(x: *Backend, s: *Stream, l: *Lane) !bool {
        const p = s.prompt();
        const at = l.fill.?;
        if (s.isCancelled()) return error.Cancelled;
        var end = @min(p.len, at + prompt_rows);
        for (s.reuse.marks) |mk| if (mk > at and mk < end) {
            end = mk;
        };
        const done = end == p.len;
        const sl = &x.slots[l.slot];
        if (x.use_mtp and l.need_mtp_bridge) {
            // Bridge the previous chunk/snapshot's last trunk hidden state with p[at] into MTP KV[at - 1].
            try fwd.runMtp(x.d, x.s, x.w, x.k, sl, &x.sc, p[at .. at + 1], sl.last_hidden.ptr, at - 1, 0, 0);
            l.mtp_len = at;
            l.need_mtp_bridge = false;
        }
        try fwd.runTrunk(
            x.d,
            x.s,
            x.w,
            x.k,
            sl,
            &x.sc,
            p[at..end],
            at,
            if (done) 1 else 0,
            if (done) sl.last_logits.ptr else 0,
            if (done or x.use_mtp) sl.last_hidden.ptr else 0,
            false,
        );
        if (x.use_mtp) {
            // Absorb internal pairs (h_trunk[t], p[t+1]) for t in at .. end-2; leave end-1 for next chunk or draft().
            const n_abs = (end - at) - 1;
            if (n_abs > 0) {
                try fwd.runMtp(x.d, x.s, x.w, x.k, sl, &x.sc, p[at + 1 .. end], x.sc.normed.ptr, at, 0, 0);
            }
            l.mtp_len = end - 1;
            l.need_mtp_bridge = !done;
        }
        s.fill_at.store(@intCast(end), .monotonic);
        l.fill = if (done) null else end;
        l.len = end;
        if (s.reuse.hook) |hk| if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) {
            hk.at(hk.ptr, s, @intCast(end));
        };
        return done;
    }

    pub fn snapBytes(x: *const Backend, at: u32) u64 {
        return snap.bytes(&x.w.config, at, x.use_mtp);
    }

    pub fn saveState(x: *Backend, owner: ?*anyopaque, at: u32) !*snap.Saved {
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        if (at == 0 or l.len != at) return error.InvalidSnapPosition;
        if (x.use_mtp and l.mtp_len < at - 1) return error.InvalidSnapPosition;
        return snap.save(x.gpa, x.d, x.s, &x.slots[l.slot], &x.w.config, at, x.use_mtp);
    }

    pub fn restoreState(x: *Backend, owner: ?*anyopaque, saved: *const snap.Saved) !void {
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        if (saved.has_mtp != x.use_mtp) return error.InvalidSnapPosition;
        try snap.restore(x.d, x.s, &x.slots[l.slot], &x.w.config, saved);
        l.len = saved.at;
        l.mtp_len = if (x.use_mtp) saved.at - 1 else 0;
        l.need_mtp_bridge = x.use_mtp;
    }

    pub fn dropState(x: *Backend, saved: *snap.Saved) void {
        snap.drop(x.gpa, x.s, saved);
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        const l = try x.opening(s);
        errdefer x.dropLane(s);
        while (!try x.chunk(s, l)) {}
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, _: u32) anyerror!bool {
        const x = self(ptr);
        const going = if (x.lanes_map.getPtr(s)) |l| l.fill != null else false;
        const l = if (going) x.lanes_map.getPtr(s).? else try x.opening(s);
        errdefer x.dropLane(s);
        return x.chunk(s, l);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        const h = x.next;
        try x.drawRows(l, x.slots[l.slot].last_logits.ptr, 1, position, x.nextHandle());
        return h;
    }

    fn feedValue(x: *Backend, f: be.Feed) !u32 {
        return switch (f) {
            .value => |v| v,
            .handle => |h| read(x, h),
        };
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        const tok = try x.feedValue(feed);
        if (position != l.len + 1) return error.PositionMismatch;
        const sl = &x.slots[l.slot];
        try fwd.runTrunk(x.d, x.s, x.w, x.k, sl, &x.sc, &.{tok}, @intCast(l.len), 1, x.sc.logits_f32.ptr, sl.last_hidden.ptr, false);
        l.len += 1;
        const h = x.next;
        try x.drawRows(l, x.sc.logits_f32.ptr, 1, position, x.nextHandle());
        return h;
    }

    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        const x = self(ptr);
        if (h >= x.next or x.next - h > ring) return error.NoSuchToken;
        var out: [1]u32 = undefined;
        try x.readTokens(@intCast(h % ring), &out);
        return out[0];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        for (windows, out) |w, o| {
            if (w.parents != null) return error.ChainsOnly;
            if (w.masks.len != 0) return error.StructuresUnsupported;
            const l = x.lanes_map.getPtr(w.stream) orelse return error.UnknownStream;
            if (w.rows() > max_window) return error.WindowTooWide;
            l.base = l.len;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.gpa, w.pending);
            if (w.held > 0) {
                if (w.held > l.held.items.len) return error.NoHeldDrafts;
                try l.rows.appendSlice(x.gpa, l.held.items[0..w.held]);
            } else {
                try l.rows.appendSlice(x.gpa, w.tokens);
            }
            const n = l.rows.items.len;
            for (w.positions[0..n], 0..) |pos, r| if (pos != l.base + r + 1) return error.PositionMismatch;

            const sl = &x.slots[l.slot];
            const use_snap = n > 1 and n <= st.max_snap + 1;
            if (n > 1 and !use_snap) try sl.backupGdp(x.d, x.s);
            try fwd.runTrunk(x.d, x.s, x.w, x.k, sl, &x.sc, l.rows.items, @intCast(l.base), n, x.sc.logits_f32.ptr, x.mtp_hist.ptr, use_snap);
            try x.drawRows(l, x.sc.logits_f32.ptr, n, w.positions[0], ring);

            var got: [max_window]u32 = undefined;
            try x.readTokens(ring, got[0..n]);
            @memcpy(o.sampled[0..n], got[0..n]);
            if (n > 1) @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
            l.len = l.base + n;
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        for (windows, paths) |w, path| {
            const l = x.lanes_map.getPtr(w.stream) orelse return error.UnknownStream;
            if (path.len == 0 or path.len > l.rows.items.len) return error.EmptyPath;
            for (path, 0..) |r, j| if (r != j) return error.ChainsOnly;
            const sl = &x.slots[l.slot];
            const kept = path.len;
            // Copy last kept hidden state for MTP.
            const h_src = x.mtp_hist.ptr + (kept - 1) * x.w.config.dim * 2;
            try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(sl.last_hidden.ptr, h_src, x.w.config.dim * 2, x.s.handle), "copy kept hidden");

            if (kept < l.rows.items.len) {
                if (l.rows.items.len <= st.max_snap + 1) {
                    // Zero-replay exact rollback from per-step GDP snapshots saved during verify().
                    try sl.restoreGdpSnap(x.d, x.s, kept - 1);
                } else {
                    try sl.restoreGdp(x.d, x.s);
                    try fwd.runTrunk(x.d, x.s, x.w, x.k, sl, &x.sc, l.rows.items[0..kept], @intCast(l.base), 0, 0, 0, false);
                }
            }
            l.len = l.base + kept;
        }
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const x = self(ptr);
        for (requests) |req| {
            if (req.lanes != null) return error.ChainsOnly;
            const l = x.lanes_map.getPtr(req.stream) orelse return error.UnknownStream;
            l.held.clearRetainingCapacity();
            if (!x.use_mtp) continue;
            const sl = &x.slots[l.slot];
            const d_steps = @min(req.depth, x.mtp_depth);
            const dim_b = x.w.config.dim * 2;

            // Step 0: absorb committed trunk hidden state(s) + follow token(s) into MTP KV cache.
            var first_buf: [1]u32 = undefined;
            const commit_toks: []const u32 = if (req.first) |f| blk: {
                first_buf[0] = try x.feedValue(f);
                break :blk &first_buf;
            } else req.follow;
            if (commit_toks.len == 0) continue;
            const commit_h: u64 = if (req.rows == null) sl.last_hidden.ptr else x.mtp_hist.ptr;
            const h_abs = x.mtp_tmp.ptr;
            const want_logits: u64 = if (d_steps > 0) x.sc.logits_f32.ptr else 0;
            try fwd.runMtp(
                x.d,
                x.s,
                x.w,
                x.k,
                sl,
                &x.sc,
                commit_toks,
                commit_h,
                @intCast(l.mtp_len),
                if (d_steps > 0) h_abs else 0,
                want_logits,
            );
            l.mtp_len += commit_toks.len;
            if (d_steps == 0) continue;

            try x.k.argmaxF32(x.s, x.sc.logits_f32.ptr, x.ring_tok.ptr + ring * 4, 1, x.w.config.vocab_size);
            var next_tok: [1]u32 = undefined;
            try x.readTokens(ring, &next_tok);
            try l.held.append(x.gpa, next_tok[0]);

            // Ephemeral chained steps 1..d_steps-1 do not advance l.mtp_len; next round overwrites them cleanly.
            var cur_tok = next_tok[0];
            var h_in = h_abs + (commit_toks.len - 1) * dim_b;
            for (1..d_steps) |step| {
                const h_out = x.mtp_tmp.ptr + (max_window + (step % 2)) * dim_b;
                const mtp_pos: usize = @intCast(l.mtp_len + step - 1);
                try fwd.runMtp(x.d, x.s, x.w, x.k, sl, &x.sc, &.{cur_tok}, h_in, mtp_pos, h_out, x.sc.logits_f32.ptr);
                try x.k.argmaxF32(x.s, x.sc.logits_f32.ptr, x.ring_tok.ptr + ring * 4, 1, x.w.config.vocab_size);
                try x.readTokens(ring, &next_tok);
                try l.held.append(x.gpa, next_tok[0]);
                cur_tok = next_tok[0];
                h_in = h_out;
            }
        }
    }

    fn dropLane(x: *Backend, s: *const Stream) void {
        if (x.lanes_map.fetchRemove(s)) |kv| {
            var l = kv.value;
            x.free[l.slot] = true;
            l.rows.deinit(x.gpa);
            l.held.deinit(x.gpa);
        }
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        self(ptr).dropLane(s);
    }
};
