//! DFlash2 in flashnext's serving path: a tap ring a stream, and one block round a stream.
//!
//! flashnext's batched pass taps five of the target's layers into a per-stream ring
//! (`cuda_tap_ring.zig`, written by `Pass.tapRingWrite`), and this module turns that ring into the
//! prefix `cuda_draft2_fwd.zig`'s round cross-attends to. It is the flashnext half of the contract in
//! `core/lanes/drafter.zig`: `taps`, `facts`, `open`, `absorb`, `hold`, `held`, `release`.
//!
//! Three things about the seam are worth stating, because each one is a way to draft plausible
//! tokens from the wrong rows:
//!
//! * **The ring is per stream.** A one-lane pass writes it through `Hooks.tap_ring`; a shared pass
//!   writes it through the per-lane destination table `Hooks.tap_lanes` — one entry a lane, its ring,
//!   the position its first row is written at, and the rows the pass writes for it — which is what
//!   allows a shared verify to batch a drafting round at all. `absorb` still refuses a buffer that is
//!   not the lane's own ring (`error.TapRingNotPerLane`), and `hold` a prefix whose rows that ring never
//!   got (`error.DraftTapNotWritten`). A shared pass whose hook carries no table is still refused
//!   (`error.TapRingSharedRound`): with one ring it would write every lane's rows into the same one, and
//!   the drafter would read another stream's taps with no error to show it.
//!
//! * **A round's prefix is a span, not a buffer.** A round at anchor `a` reads positions
//!   `[max(0, a + 1 - window), a]` — the same span `cuda_draft2_check.zig` builds out of a capture.
//!   The ring is circular (`slot = position % rows`), so that span is at most two contiguous runs;
//!   when it is one, the ring's own rows are handed to the round in place, and when it is two they
//!   are copied into the stream's prefix buffer, `52.4 MB` a round at the served window (about 20 µs
//!   of device copy against a round's milliseconds).
//!
//! * **A round carries the drafter's own k/v ring across rounds, and drops it at a skip.**
//!   `cuda_draft2_fwd.zig`'s `prefix` reuses the positions the round before it projected and
//!   projects only the rest, and `fusePrefix` reuses the fused rows the same way, so a round depends
//!   on nothing but the tap rows its span names — while rounds stay adjacent. A round that stands
//!   past the last block's end (a copy round, a plain round, a rollback the caller did not draft
//!   from) is the position drop `Draft.invalidate` names: `round` calls it, the round fuses and
//!   projects its whole prefix, and the forward's own `DraftContextGap` guard never sees a hole to
//!   refuse. That is what keeps a skipped or a rolled-back round harmless here.
//!
//! A stream's ring is 50.4 MiB at the served window and is declared in `facts.stream_bytes`, so
//! admission prices it before a request is admitted, exactly as it prices the target's caches.

const std = @import("std");

/// A monotonic reading for the throwaway `TF_TAP_TIME` bisect.
fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @intCast(@max(0, ts.sec) * std.time.ns_per_s + ts.nsec);
}
const cuda = @import("cuda");
const lanes = @import("lanes");
const batch = @import("cuda_batch_state.zig");
const mtp = @import("cuda_mtp.zig");
const tapring = @import("cuda_tap_ring.zig");
const config = @import("config.zig");
const fwd = @import("cuda_draft2_fwd.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const HoldCost = lanes.hold_price.HoldCost;

/// The weights' precision, re-exported from the forward (`bf16` as published, or weight-only fp8).
pub const Precision = fwd.Precision;
/// `TF_FLASHNEXT_HEAD_FP8_DIR`, re-exported so a family that opens a drafter does not have to reach
/// into the forward module to name the head's artifact (`fwd.Target.head_fp8`).
pub const headFp8DirFromEnv = fwd.headFp8DirFromEnv;

/// The drafter's block: the anchor's row and `block - 1` proposals beside it.
pub const block = fwd.block;
/// Proposals a round holds, and the rows a verify round carries beside its anchor.
pub const depth = fwd.block - 1;
/// The window a served DFlash2 checkpoint declares (`sliding_window`), for the ring arithmetic before
/// a drafter is open. A loaded drafter's own `c.window` is what its ring is allocated to.
pub const default_window: usize = 2048;
/// Lanes one `hold` takes at most: a round's streams (`cuda_lanes.zig`'s `round_streams`).
pub const max_round: usize = 32;

/// The stream counts the load sweep times a hold pass at: the lone round and the lane counts a served
/// round reaches here. `core/lanes/hold_price.zig` interpolates between the timed counts and
/// extrapolates linearly past the widest, so a count missing from the table is priced as
/// `streams x lone`. That is exactly the serial arm (`holdFn` runs one `draft` call a block) and
/// exactly wrong for the batched one (`S * block` rows share the row-wise stages), so both arms are
/// timed at these counts and `facts` reports the arm the process is in.
pub const hold_streams = [_]usize{ 1, 2, 4 };
/// The widest group the sweep assembles, so the state, round and out arrays hold a whole group.
/// `hold_streams.len` is the number of *counts*, not the largest one: a group of 4 needs 4 states.
pub const hold_group = 4;
/// Untimed passes each count runs first — the first at a width may grow the batch's booking, which
/// allocates and synchronizes — then timed ones, the fastest of which stands. The same protocol as
/// `cuda_window_costs.zig`'s sweep, so the rule reads the two tables the same way.
pub const hold_warm = 2;
pub const hold_reps = 3;

/// A round's prefix: positions [lo, lo + len), ending on the position *before* the anchor's own row.
pub const Span = struct {
    lo: u64,
    len: usize,

    pub fn eql(a: Span, b: Span) bool {
        return a.lo == b.lo and a.len == b.len;
    }
};

/// The prefix a round whose anchor sits at `anchor` reads: the drafter's window of positions, or
/// everything up to the anchor when the anchor is younger than the window.
pub fn span(anchor: u64, window: usize) Span {
    // The block's row 0 is the anchor, and it is embedded and rotated at the anchor's own position.
    // A context that ended there too would put the same position in the keys twice and phase every
    // context key one step late, which is what the vendor's `position_ids[:, start-ctx : start]`
    // avoids: the context is the committed tokens up to the one before the anchor.
    const have: u64 = anchor;
    const len: usize = @intCast(@min(@as(u64, @intCast(window)), have));
    return .{ .lo = anchor - @as(u64, @intCast(len)), .len = len };
}

/// One contiguous run of a span inside a ring: `n` rows from slot `at`.
pub const Run = struct {
    at: usize,
    n: usize,

    pub fn eql(a: Run, b: Run) bool {
        return a.at == b.at and a.n == b.n;
    }
};

/// The ring runs a span [lo, lo + len) occupies, in position order: one when the span does not wrap,
/// two when it does (the second starts at slot 0). A wrap is the common case at the served window —
/// a 2,064-row ring and a 2,048-position span — so the copy that joins the two runs is the case a
/// round pays for, not the exception.
pub fn runs(lo: u64, len: usize, rows: usize) [2]Run {
    const first: usize = @intCast(lo % rows);
    const head = @min(len, rows - first);
    return .{ .{ .at = first, .n = head }, .{ .at = 0, .n = len - head } };
}

/// The longest prefix of `proposed` that is `posterior`'s own tokens: the length of the match, not a
/// count of matches anywhere in the block (`cuda_draft2_check.zig`'s rule, `reference.py`'s before it).
pub fn acceptance(proposed: []const u32, posterior: []const u32) usize {
    var n: usize = 0;
    while (n < proposed.len and n < posterior.len) : (n += 1) {
        if (proposed[n] != posterior[n]) break;
    }
    return n;
}

/// Positions a round moves the stream: the anchor's own token plus every draft the target accepted.
/// A round that lands nothing still advances by the anchor, which is why a drafter's mean advance can
/// never read below 1.
pub fn advance(proposed: []const u32, posterior: []const u32) u32 {
    return 1 + @as(u32, @intCast(acceptance(proposed, posterior)));
}

/// Whether a round whose block sits at `position` skipped the positions the last block's end covers:
/// the fused and projected spans stop at `end`, and nothing between it and this round's prefix was
/// ever fused or projected, so a round that stands past it has to drop both spans (`fwd.State.invalidate`)
/// rather than read the hole as context. A drafted round never does — the target accepts at most the
/// block's own rows, so the next anchor lands at or inside `end` — which is why this is the skip's
/// signal and not a round's. `end == 0` is a state that has drafted nothing yet.
pub fn skipped(end: u64, position: u64) bool {
    return end != 0 and position > end;
}

// -----------------------------------------------------------------------------------------------
// What a round cannot be served, named once so a test can pin the list
// -----------------------------------------------------------------------------------------------

/// What the engine is, as far as attaching a drafter goes.
pub const Opening = struct {
    /// --drafter-bits: the drafter's quantization, 4 only (as qwen3_5's DFlash2).
    bits: u8,
    /// --tp: flashnext's ranks split every pass, and a tap ring is one stream's rows on one device.
    tp: usize = 1,
    /// TF_FLASHNEXT_KV_PAGES: a paged lane's rows are runs of a shared pool, not a ring of its own.
    paged: bool = false,
    /// Streams already open: their rings would have to exist before their first pass.
    streams: usize = 0,
    /// The MTP head. flashnext's window verify rewinds through `mtp.Draft`, so a drafted window of
    /// more than one row needs it; DFlash2 asks for seven.
    head: bool = true,
    /// The head's bf16 tiles: the drafter reads row-major rows — the shipped path's `tf_fxd2_head_topk`
    /// directly, and `TF_FLASHNEXT_HEAD_FP8`'s rescore for the ids its rank nominated. A quantized
    /// engine head is refused on both arms; the flag swaps the table the *rank* reads, not this one.
    head_bf16: bool = true,
    /// The embedding table, dense: a round's block starts from the target's rows.
    embed_dense: bool = true,
};

/// The reason a drafter cannot attach to `o`, or null.
pub fn refusal(o: Opening) ?anyerror {
    if (o.bits != 4) return error.DrafterBitsUnsupported;
    if (o.tp != 1) return error.Draft2TpUnsupported;
    if (o.paged) return error.Draft2PagedKvUnsupported;
    if (o.streams != 0) return error.TapsAfterStreams;
    if (!o.head) return error.Draft2NeedsMtpHead;
    // Silenced for affine4 lm_head experiment: non-bf16 head is handled by Draft2's affine4 path.
    _ = o.head_bf16;
    if (!o.embed_dense) return error.Draft2EmbedNotDense;
    return null;
}

/// Why the drafter's taps cannot be the target's: a layer past the checkpoint's last one.
pub fn tapsRefusal(taps: []const u32, layers: usize) ?anyerror {
    if (taps.len == 0) return error.Draft2NoTaps;
    if (taps.len > 8) return error.Draft2TapCountUnsupported;
    for (taps) |t| if (t >= layers) return error.Draft2TapPastLayers;
    return null;
}

/// Why a lane's round cannot be drafted from its ring: the span, the ring's coverage, and the tokens
/// the drafter was handed. `low`/`written` are the positions the ring holds; `covered` is the end of
/// what `absorb` was given.
pub fn roundRefusal(sp: Span, low: u64, written: u64, covered: u64, anchor: u64, rows: usize) ?anyerror {
    if (sp.len == 0) return error.DraftNoContext;
    if (sp.len > rows) return error.DraftWindowPastRing;
    // The anchor's own row may be missing and that is the normal first case: the first token is
    // sampled from the prefill's last row, so position `anchor` has not been through a pass yet. What
    // must exist is the *context* up to `anchor - 1`; the round clips its span to `written`.
    if (anchor > written) return error.DraftTapNotWritten;
    if (sp.lo < low) return error.DraftTapNotCovered;
    // same as the ring: the context runs to `anchor - 1`, so a first round's absorb legitimately
    // stops one row short of the anchor's own position.
    if (anchor > covered) return error.DraftAbsorbMissing;
    return null;
}

/// Why a round's lanes cannot share one `hold`: their prefixes must be the same span. A lane at
/// another position read another stream's rows out of a pass that tapped one ring, and drafting from
/// those would be wrong in a way no acceptance rate would name.
///
/// This is the unbatched contract. `holdBatch` does not use it: each lane's rows are its own ring's
/// (`TapRingNotPerLane`), so a batched round addresses `S` states, not one shared span — the spans may
/// differ, and the check that matters per lane is `roundRefusal`.
pub fn sharedRefusal(spans: []const Span) ?anyerror {
    if (spans.len == 0) return error.DraftNoLanes;
    for (spans[1..]) |sp| if (sp.lo != spans[0].lo or sp.len != spans[0].len) return error.DraftSharedSpanMismatch;
    return null;
}

// -----------------------------------------------------------------------------------------------
// A stream's state
// -----------------------------------------------------------------------------------------------

/// One stream's drafter: its tap ring, one round's prefix, and the drafter's own k/v ring.
pub const State = struct {
    /// `rows * n_taps * hidden` bf16: the target's tapped rows, slot = position % rows.
    ring: cuda.DeviceBuffer,
    /// `window * n_taps * hidden` bf16: one round's prefix, gathered out of `ring` when it wraps.
    ctx: cuda.DeviceBuffer,
    /// The drafter's five layers' k/v ring and the block's scratch.
    st: fwd.State,
    /// The proposals of the last round, `block - 1` of them.
    held: [depth]u32 = @splat(0),
    held_n: usize = 0,
    /// The positions `ring` holds: [low(), written). `begin` is the oldest position the ring holds — a cold
    /// prefill's 0, or the oldest row a prompt-cache state carried back with its ring (cuda_snap.zig) — and
    /// `written` the one past its newest.
    begin: u64 = 0,
    written: u64 = 0,
    /// The end of the tokens the drafter was handed: an anchor at or past it has no token to start
    /// from, whatever the ring holds.
    covered: u64 = 0,

    pub fn deinit(s: *State) void {
        s.ring.free();
        s.ctx.free();
        s.st.deinit();
    }

    fn reset(s: *State) void {
        s.held_n = 0;
        s.begin = 0;
        s.written = 0;
        s.covered = 0;
        // a pooled state handed to another stream must not answer with the previous request's fused
        // rows at the same positions: the fusion is cached across a stream's rounds, not across
        // streams. The invalidation drops the block-end watermark with the spans, so the first round
        // of the next request may stand anywhere.
        s.st.invalidate();
    }

    /// The oldest position the ring still holds: `rows` writes back from its newest, or the stream's
    /// first written position when the stream is younger than its ring.
    pub fn low(s: *const State, rows: usize) u64 {
        const floor = s.written -| @as(u64, @intCast(rows));
        return @max(s.begin, floor);
    }
};

/// The engine a drafter hangs off, so closing it can drop the engine's pointer to it.
pub const Host = struct { ctx: *anyopaque, detach: *const fn (*anyopaque) void };

// -----------------------------------------------------------------------------------------------
// The drafter
// -----------------------------------------------------------------------------------------------

pub const Draft2 = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    /// The engine's own stream: a round's kernels, its copies and the target's passes are one queue,
    /// so a round needs no fence of its own.
    stream: cuda.Stream,
    fwd: *fwd.Draft,
    /// The target's head, detiled out of the engine's bf16 tiles (`cuda_draft2_check.zig`). Owned
    /// here: the round's `tf_fxd2_head_topk` reads row-major rows and the engine keeps tiles.
    head: cuda.DeviceBuffer,
    host: ?Host = null,
    states: std.AutoHashMapUnmanaged(*Stream, *State) = .empty,
    /// States between streams: allocated and touched once, so no request pays the driver's stall.
    pool: std.ArrayList(*State) = .empty,
    /// The drafter's own round in ms: the forward computes the whole block whatever a round
    /// verifies, so the depth rule prices it as a fixed cost at any drafted depth (`Facts.draft_ms`);
    /// the marginal step (`step_ms`, `forward(rows) + step_ms x drafts`'s) is therefore 0.
    draft_ms: f64 = 1.0,
    step_ms: f64 = 0.0,
    /// The hold pass timed at load by `measure`: one entry per stream count in `hold_streams`, at the
    /// block depth, one table per arm. `facts` reports the arm the process is in. There is no entry at
    /// a depth below the block because the pass cannot run one — see `measure`.
    hold_batched: [hold_streams.len]HoldCost = @splat(.{ .streams = 0, .depth = 0, .ms = 0.0 }),
    hold_serial: [hold_streams.len]HoldCost = @splat(.{ .streams = 0, .depth = 0, .ms = 0.0 }),
    hold_n: usize = 0,
    /// The basis this drafter's ring records, read from `TF_FLASHNEXT_TAP_SOURCE` once at `init`
    /// (`tapring.sourceFromEnv`, which falls back to `fwd.tap_source`). `fwd.tap_source` is a comptime
    /// constant, so it cannot carry the override; reading the environment here is what makes the
    /// documented A/B real without a rebuild.
    tap_source: tapring.TapSource = fwd.tap_source,

    const Self = @This();

    /// `dir`'s drafter against `cfg` (the served target's own config, which the checkpoint is validated
    /// against) and `target`'s two tensors; `head` is the detiled table, whose ownership this takes.
    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        stream: cuda.Stream,
        dir: []const u8,
        cfg: config.Config,
        target: fwd.Target,
        head: cuda.DeviceBuffer,
        /// The weights' precision (`--drafter-precision`), or null for the checkpoint's own.
        want: ?Precision,
    ) !*Self {
        // the detiled head is this drafter's from the first line, whatever refuses below: the caller
        // hands it over and never frees it again
        var owned = head;
        errdefer owned.free();
        if (target.embed == 0 or (target.head == 0 and target.head_a4 == null)) return error.TargetTensorsMissing;
        const self = try gpa.create(Self);
        errdefer gpa.destroy(self);
        self.* = .{ .gpa = gpa, .io = io, .d = d, .stream = stream, .fwd = undefined, .head = owned };
        self.tap_source = tapring.sourceFromEnv();
        self.fwd = try fwd.Draft.open(gpa, io, d, stream, dir, cfg, target, want);
        errdefer self.fwd.deinit();
        self.fwd.target.head = self.head.ptr;
        try self.measure();
        errdefer {
            while (self.pool.pop()) |st| {
                st.deinit();
                gpa.destroy(st);
            }
        }
        try self.pool.append(gpa, try self.create());
        return self;
    }

    pub fn deinit(self: *Self) void {
        if (self.host) |h| h.detach(h.ctx);
        var it = self.states.valueIterator();
        while (it.next()) |st| {
            st.*.deinit();
            self.gpa.destroy(st.*);
        }
        self.states.deinit(self.gpa);
        for (self.pool.items) |st| {
            st.deinit();
            self.gpa.destroy(st);
        }
        self.pool.deinit(self.gpa);
        self.fwd.deinit();
        self.head.free();
        self.gpa.destroy(self);
    }

    // ---- the dimensions a ring and a round are sized by -----------------------------------------

    /// The drafter's window: its config's `sliding_window`, the longest prefix a round reads.
    pub fn window(self: *const Self) usize {
        return self.fwd.c.window;
    }

    /// Rows a stream's tap ring holds (`cuda_tap_ring.zig`): the window, the widest verify window
    /// (including copy drafts, up to `mtp.round_rows`) and a slack so a rejected verify window
    /// cannot overwrite the oldest rows of `[anchor - window, anchor)`.
    pub fn ringRows(self: *const Self) usize {
        return tapring.rowsFor(self.fwd.c.window, @max(self.fwd.c.block, mtp.round_rows));
    }

    /// Bytes one tap row takes: the drafter's five taps of the target's hidden width, bf16.
    pub fn rowBytes(self: *const Self) usize {
        return self.fwd.c.n_taps * fwd.hidden * 2;
    }

    pub fn ringBytes(self: *const Self) usize {
        return tapring.bytes(1, self.fwd.c.window, @max(self.fwd.c.block, mtp.round_rows), self.fwd.c.n_taps, fwd.hidden);
    }

    fn ctxBytes(self: *const Self) usize {
        return self.fwd.c.window * self.rowBytes();
    }

    /// Device bytes a stream takes: its ring, its prefix and the drafter's own k/v ring and scratch.
    pub fn streamBytes(self: *const Self) !usize {
        return std.math.add(usize, try std.math.add(usize, self.ringBytes(), self.ctxBytes()), try fwd.Draft.stateBytes(self.fwd.c));
    }

    /// The target's layers this drafter reads, in its own tap order.
    pub fn taps(self: *const Self) []const u32 {
        return self.fwd.c.taps[0..self.fwd.c.n_taps];
    }

    // ---- the Drafter contract --------------------------------------------------------------------

    pub fn drafter(self: *Self) dr.Drafter {
        return .{ .kind = "DFlash2", .ptr = self, .vtable = &.{
            .taps = tapsFn,
            .facts = factsFn,
            .open = openFn,
            .absorb = absorbFn,
            .hold = holdFn,
            .held = heldFn,
            .release = releaseFn,
        } };
    }

    fn cast(p: *anyopaque) *Self {
        return @ptrCast(@alignCast(p));
    }

    fn tapsFn(p: *anyopaque) []const u32 {
        return cast(p).taps();
    }

    fn factsFn(p: *anyopaque) dr.Facts {
        const self = cast(p);
        // batched is false on purpose: a round's lanes each draft on their own state, one round at a
        // time, because a round rewrites its stream's whole prefix — batching them would be a second
        // frame, not a wider one.
        //
        // `TF_FLASHNEXT_DRAFT_BATCH=1` is the exception, read per call so one binary serves both arms:
        // the round then takes `items.len` blocks in one call, each block still on its own state, so the
        // call really is a wider frame and the depth planner prices it as one. Without the flag this is
        // the shipped shape, `hold` one lane at a time.
        return .{
            .depth = @intCast(depth),
            .step_ms = self.step_ms,
            .draft_ms = self.draft_ms,
            .plain_guard = true,
            .batched = fwd.batchFromEnv(),
            // the hold pass timed at load, for the arm this call is in: the batched counts when
            // `TF_FLASHNEXT_DRAFT_BATCH=1`, the serial counts otherwise. One entry per stream count at
            // `depth`, because the pass runs the whole block at any depth the round verifies; the core
            // reads a single depth entry as flat, so the table prices a wide round from measurement
            // instead of from `streams x lone`. Empty when the sweep was held to the lone pass, which
            // leaves the core its extrapolation.
            .hold_costs = if (holdWanted()) self.holdTable(fwd.batchFromEnv()) else &.{},
            // saturating rather than erroring: a facts() has no error to give, and an overflow here is
            // a dimension no GPU could hold (the four buffers are each a window's rows)
            .stream_bytes = self.ringBytes() +| self.ctxBytes() +| (fwd.Draft.stateBytes(self.fwd.c) catch 0),
            .trees = false,
            .copy_match = 0,
        };
    }

    /// The stream's own ring and scratch, created once: the lanes wrapper does not call the vtable's
    /// `open`, so a lane's first pass would otherwise find no state, write no taps, and be refused at
    /// its first round with `DraftTapNotWritten`. Idempotent by design.
    pub fn ensure(self: *Self, s: *Stream) anyerror!void {
        if (self.states.contains(s)) return;
        return openFn(@ptrCast(self), s);
    }

    fn openFn(p: *anyopaque, s: *Stream) anyerror!void {
        const self = cast(p);
        if (self.states.contains(s)) return error.StreamOpen;
        const st = self.pool.pop() orelse try self.create();
        errdefer self.pool.append(self.gpa, st) catch {};
        st.reset();
        try self.states.put(self.gpa, s, st);
    }

    /// The rows a stream's ring holds, told to the drafter by the pass that wrote them. Called by the
    /// engine after a pass (`cuda_lanes.zig`), before the round loop asks for a draft.
    pub fn note(self: *Self, s: *Stream, from: u64, to: u64) void {
        const st = self.states.get(s) orelse return;
        if (to <= from) return;
        // The drafter has now been handed every token through `to`: a prefill hands a stream's prompt over this
        // way, with no round yet, and `covered` is what a saved state's `ringWhole` checks before it can reach
        // disk (cuda_snap.zig). `absorbOne` advances it for rows a round absorbs; this is the same claim for the
        // rows a pass tapped.
        st.covered = @max(st.covered, to);
        if (st.written == 0) {
            st.begin = from;
            st.written = to;
            return;
        }
        // a later pass extends the span it wrote; a restored stream's first pass starts past 0, and
        // `begin` keeps the rows behind it out of reach (see State.low)
        st.begin = @min(st.begin, from);
        st.written = @max(st.written, to);
    }

    /// The tap hooks a pass writes a stream's ring through, or `hk` untouched when the stream is not
    /// drafting. `n_taps == 0` is what the pass reads as "no taps", so a stream without a ring adds
    /// nothing to its pass.
    pub fn hooks(self: *Self, hk: batch.Hooks, s: *Stream) batch.Hooks {
        const st = self.states.get(s) orelse return hk;
        const c = self.fwd.c;
        var out = hk;
        out.n_taps = c.n_taps;
        for (c.taps[0..c.n_taps], 0..) |t, i| out.taps[i] = t;
        out.tap_ring = st.ring.ptr;
        out.tap_rows = self.ringRows();
        out.tap_source = self.tap_source;
        return out;
    }

    /// A shared pass's tap destination for one stream: its own ring, the position the pass writes its
    /// first row at, and the rows it writes for it. The drafter knows the ring; the caller's lane view
    /// knows the position and rows. A stream with no state gets a zero ring, which `Pass.tapRingWrite`
    /// refuses by name rather than writing another stream's rows into the ring it did name.
    pub fn dest(self: *Self, s: *Stream, pos: usize, rows: usize) batch.TapDest {
        const st = self.states.get(s) orelse return .{};
        return .{ .ring = st.ring.ptr, .pos = pos, .rows = rows };
    }

    /// A stream's ring and the positions it holds, for the backend's `features`.
    pub fn state(self: *Self, s: *Stream) ?*State {
        return self.states.get(s);
    }

    fn absorbFn(p: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const self = cast(p);
        for (items) |it| try self.absorbOne(it);
    }

    /// One stream's rows: the ring already holds them (the pass wrote them), so this only records how
    /// far the ring and the drafter's tokens reach, and refuses a buffer that is not this lane's ring.
    fn absorbOne(self: *Self, it: dr.Absorb) !void {
        const st = self.states.get(it.stream) orelse return error.UnknownStream;
        if (it.features.space != .device or it.features.dtype != .bf16) return error.UnsupportedFeatures;
        // the tap ring a pass writes is the lane's own; another buffer means a shared pass's rows or a
        // forgotten ring, and drafting from either would read another stream's taps
        if (it.features.buffer != st.ring.ptr) return error.TapRingNotPerLane;
        if (@as(usize, it.features.row_bytes) != self.rowBytes()) return error.TapRowWidthMismatch;
        const start = it.features.offset;
        const n: u64 = it.features.rows;
        if (n > 0) {
            const end = start + n;
            if (st.written == 0) {
                st.begin = start;
                st.written = end;
            } else {
                // a gap is a stream whose rows came from a pass that tapped no ring (a shared verify,
                // a restored prompt): the newest rows would be drafted from as if they were its own
                if (start > st.written) return error.DraftTapGap;
                st.begin = @min(st.begin, start);
                st.written = @max(st.written, end);
            }
            // the last row's follow token is the round's anchor
            st.covered = @max(st.covered, end);
        }
    }

    fn holdFn(p: *anyopaque, items: []const dr.Hold) anyerror!void {
        const self = cast(p);
        if (items.len == 0) return;
        if (items.len > max_round) return error.DraftRoundTooWide;
        var spans: [max_round]Span = undefined;
        for (items, 0..) |it, i| {
            if (it.position == 0) return error.DraftPositionTooSmall;
            if (it.lanes != null) return error.DraftTreesUnsupported;
            spans[i] = span(it.position - 1, self.fwd.c.window);
        }
        // `TF_FLASHNEXT_DRAFT_BATCH=1`: one call drafts its lanes as one batch of blocks. Read per call
        // so one binary serves both arms of the A/B — without it this is the shipped serial path.
        if (fwd.batchFromEnv() and items.len > 1) return self.holdBatch(items, spans[0..items.len]);
        if (sharedRefusal(spans[0..items.len])) |e| return e;
        for (items, spans[0..items.len]) |it, sp| try self.round(it, sp);
    }

    /// One call, `items.len` blocks: the per-lane checks and the prefix gather are `round`'s exactly,
    /// then one batched forward addresses `items.len` states instead of running `round` that many times.
    /// Groups of `fwd.max_batch` keep a wider round inside the batch's row cap.
    fn holdBatch(self: *Self, items: []const dr.Hold, spans: []const Span) anyerror!void {
        const rows = self.ringRows();
        var group: [fwd.max_batch]*fwd.State = undefined;
        var lane: [fwd.max_batch]*State = undefined;
        var rounds: [fwd.max_batch]fwd.Round = undefined;
        var outs: [fwd.max_batch][]u32 = undefined;
        var start: usize = 0;
        while (start < items.len) {
            const n = @min(fwd.max_batch, items.len - start);
            for (0..n) |j| {
                const i = start + j;
                const st = self.states.get(items[i].stream) orelse return error.UnknownStream;
                const anchor = items[i].position - 1;
                const sp = spans[i];
                if (roundRefusal(sp, st.low(rows), st.written, st.covered, anchor, rows)) |e| {
                    std.log.err("draft2 round refused ({s}): span [{d},{d}) low {d} written {d} covered {d} anchor {d} rows {d}", .{
                        @errorName(e), sp.lo, sp.lo + sp.len, st.low(rows), st.written, st.covered, anchor, rows,
                    });
                    return e;
                }
                if (skipped(st.st.end, anchor)) self.fwd.invalidate(&st.st);
                const ctx = try self.gather(st, sp);
                rounds[j] = .{ .ctx = ctx, .ctx_len = sp.len, .anchor = items[i].pending, .position = anchor };
                outs[j] = st.held[0..depth];
                group[j] = &st.st;
                lane[j] = st;
            }
            try self.fwd.draftBatch(group[0..n], rounds[0..n], outs[0..n]);
            for (0..n) |j| lane[j].held_n = depth;
            start += n;
        }
    }

    /// One stream's block: the prefix from its ring, then the drafter's round.
    fn round(self: *Self, it: dr.Hold, sp: Span) !void {
        const st = self.states.get(it.stream) orelse return error.UnknownStream;
        const anchor = it.position - 1;
        const rows = self.ringRows();
        // the context never includes the anchor's row, so an unwritten anchor is not a reason to clip;
        // a ring that holds less than the span is refused by the checks below, not silently shortened
        const ctx_span = sp;
        if (roundRefusal(ctx_span, st.low(rows), st.written, st.covered, anchor, rows)) |e| {
            std.log.err("draft2 round refused ({s}): span [{d},{d}) low {d} written {d} covered {d} anchor {d} rows {d}", .{
                @errorName(e), sp.lo, sp.lo + sp.len, st.low(rows), st.written, st.covered, anchor, rows,
            });
            return e;
        }
        var t0: u64 = 0;
        if (std.c.getenv("TF_TAP_TIME") != null) t0 = nowNs();
        const ctx = try self.gather(st, ctx_span);
        var t1 = t0;
        if (t0 != 0) t1 = nowNs();
        // A round projects only the positions its k/v ring does not already hold (`cuda_draft2_fwd.zig`'s
        // `prefix`/`reuseFrom`), and reuses the fused rows it already has, so the ring carries across
        // rounds — but only while the rounds stay adjacent: a round whose anchor stands past the last
        // block's end is a round this stream skipped (a copy round, a plain round, a rollback the
        // caller did not draft from), and the spans stop at that end, so everything between is a hole.
        // That is a position drop, and it is what `invalidate` names: drop the fusion, the projection
        // and the block-end watermark together, and this round fuses and projects its whole prefix
        // again. A round that did not jump keeps both, which is the reuse. `roundRefusal` above is
        // still the check that matters for the tap ring: a skip whose rows the ring never wrote never
        // reaches this line.
        if (skipped(st.st.end, anchor)) self.fwd.invalidate(&st.st);
        var out: [depth]u32 = @splat(0);
        try self.fwd.draft(&st.st, .{ .ctx = ctx, .ctx_len = ctx_span.len, .anchor = it.pending, .position = anchor }, out[0..depth]);
        if (t0 != 0) {
            const t2 = nowNs();
            std.log.info("draft2 round: {d:.1} ms = gather {d:.1} (ctx {d} rows) + draft {d:.1} (held {d})", .{
                @as(f64, @floatFromInt(t2 - t0)) / 1e6,
                @as(f64, @floatFromInt(t1 - t0)) / 1e6,
                ctx_span.len,
                @as(f64, @floatFromInt(t2 - t1)) / 1e6,
                depth,
            });
        }
        st.held = out;
        st.held_n = depth;
    }

    /// The round's prefix as one contiguous `[len, n_taps * hidden]` span: the ring's own rows when the
    /// span does not wrap, two copies into the stream's buffer when it does.
    fn gather(self: *Self, st: *State, sp: Span) !u64 {
        const row_bytes = self.rowBytes();
        const r = runs(sp.lo, sp.len, self.ringRows());
        if (r[1].n == 0) return st.ring.ptr + r[0].at * row_bytes;
        const handle = self.stream.handle;
        try st.ctx.copyFrom(0, st.ring.ptr + r[0].at * row_bytes, r[0].n * row_bytes, handle);
        try st.ctx.copyFrom(r[0].n * row_bytes, st.ring.ptr, r[1].n * row_bytes, handle);
        return st.ctx.ptr;
    }

    fn heldFn(p: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const self = cast(p);
        for (streams, out) |s, o| {
            const st = self.states.get(s) orelse return error.UnknownStream;
            if (o.len > st.held_n) return error.TooFewDrafts;
            @memcpy(o, st.held[0..o.len]);
        }
    }

    fn releaseFn(p: *anyopaque, s: *Stream) void {
        const self = cast(p);
        if (self.states.fetchRemove(s)) |kv| {
            kv.value.reset();
            self.pool.append(self.gpa, kv.value) catch {
                kv.value.deinit();
                self.gpa.destroy(kv.value);
            };
        }
    }

    // ---- allocation ------------------------------------------------------------------------------

    /// `n` states ready for the streams the server admits.
    pub fn reserve(self: *Self, n: u32) !void {
        const want: usize = n;
        try self.pool.ensureTotalCapacity(self.gpa, want);
        while (self.pool.items.len < want) self.pool.appendAssumeCapacity(try self.create());
    }

    fn create(self: *Self) !*State {
        const st = try self.gpa.create(State);
        errdefer self.gpa.destroy(st);
        var ring = try cuda.DeviceBuffer.alloc(self.d, self.ringBytes());
        errdefer ring.free();
        var ctx = try cuda.DeviceBuffer.alloc(self.d, self.ctxBytes());
        errdefer ctx.free();
        var inner = try self.fwd.create();
        errdefer inner.deinit();
        // zeroed: a slot a pass has not written yet reads as a key of 0 rather than the last stream's
        try ring.fill8(0, self.stream.handle);
        try ctx.fill8(0, self.stream.handle);
        try self.stream.synchronize();
        st.* = .{ .ring = ring, .ctx = ctx, .st = inner };
        return st;
    }

    /// A sweep state is the drafter's own `create`, so it goes the same way it came.
    fn release(self: *Self, st: *State) void {
        st.deinit();
        self.gpa.destroy(st);
    }

    /// Time the drafter's hold pass at the counts `hold_streams` names, both arms, so a wide round is
    /// priced from measurement rather than from `streams x lone`. The states are the drafter's own
    /// (`create`), the round is the same round every time, and the tokens are not read: nothing here is a
    /// correctness check.
    ///
    /// The depth axis cannot be measured, and that is the result rather than a missing column: `draft`
    /// and `draftBatch` both require `out.len == block - 1` exactly (`error.BadProposalCount`), so the
    /// pass always runs the whole block whatever depth the round verifies. The table carries one depth
    /// per stream count — `depth`, the block — and `holdMs` reads a single depth entry as flat, which is
    /// the right shape for a fixed-forward drafter: the cost of a hold does not move with how many of its
    /// proposals the target keeps. A depth curve would need a partial block, and this engine never builds
    /// one.
    ///
    /// Two known biases, stated because the table is consumed as an absolute price:
    /// * a round that repeats at the same position re-fuses its whole window — `fuseFrom` returns `lo`
    ///   when the span does not extend past `fused_end` — so every timed pass here carries a full-window
    ///   fuse a block, while a served decode round fuses only the rows its span is missing. This is the
    ///   same bias the lone `draft_ms` measurement has had; the sub-linear shape across counts is what the
    ///   rule is missing, and it is not affected by the constant term.
    /// * the bracket covers the forward's kernels only, as the window sweep's does: `hold`'s per-lane
    ///   `gather` copies (the ring when the span wraps) are left out.
    fn measure(self: *Self) !void {
        const w = self.fwd.c.window;
        var states: [hold_group]*State = undefined;
        var group: [hold_group]*fwd.State = undefined;
        var made: usize = 0;
        var rounds: [hold_group]fwd.Round = undefined;
        defer for (states[0..made]) |st| self.release(st);
        for (0..hold_group) |i| {
            const st = try self.create();
            states[i] = st;
            group[i] = &st.st; // the forward's own state, as `holdBatch` hands it
            made += 1;
            // a full window of context needs a block at least that far into the sequence: the prefix is
            // [position - ctx_len, position), so a block at position `w` is the youngest one that can
            // carry the whole window
            rounds[i] = .{ .ctx = st.ctx.ptr, .ctx_len = w, .anchor = 0, .position = @intCast(w) };
        }
        var held: [hold_group][depth]u32 = undefined;
        var outs: [hold_group][]u32 = undefined;
        for (&held, 0..) |*row, i| {
            row.* = @splat(0);
            outs[i] = row;
        }

        var quickest: ?f64 = null;
        const wanted = holdWanted();
        for (hold_streams) |S| {
            if (!wanted and S > 1) continue; // the switch keeps the lone pass and no table
            const grp = group[0..S];
            const rs = rounds[0..S];
            const os = outs[0..S];
            const batched = try timed(self, grp, rs, os, true);
            const serial = try timed(self, grp, rs, os, false);
            if (!std.math.isFinite(batched) or batched <= 0) return error.InvalidHoldMeasurement;
            if (!std.math.isFinite(serial) or serial <= 0) return error.InvalidHoldMeasurement;
            self.hold_batched[self.hold_n] = .{ .streams = @intCast(S), .depth = depth, .ms = batched };
            self.hold_serial[self.hold_n] = .{ .streams = @intCast(S), .depth = depth, .ms = serial };
            self.hold_n += 1;
            std.log.info("flashnext: hold cost measured, {d} streams at depth {d}: batched {d:.2} ms, serial {d:.2} ms", .{ S, depth, batched, serial });
            if (S == 1) quickest = batched; // one stream: the two arms are the same call
        }
        // the fixed forward runs the whole block whatever depth the target verifies: the round's cost is
        // the round, and a further draft beyond the one at hand costs nothing more
        if (quickest) |q| {
            self.draft_ms = q;
            self.step_ms = 0.0;
        }
        if (self.fwd.timing) std.log.warn("flashnext: the hold sweep ran with TF_DRAFT2_TIME on, so each bracket includes the stage syncs", .{});
        if (wanted and self.hold_n == hold_streams.len) {
            std.log.info("flashnext: hold pass timed at load, streams {s}: batched {d:.2} {d:.2} {d:.2} ms, serial {d:.2} {d:.2} {d:.2} ms, one depth ({d}: the pass runs the whole block), {d} warm + {d} timed a count, fastest stands", .{
                "1, 2, 4",
                self.hold_batched[0].ms, self.hold_batched[1].ms, self.hold_batched[2].ms,
                self.hold_serial[0].ms, self.hold_serial[1].ms, self.hold_serial[2].ms,
                depth, hold_warm, hold_reps,
            });
        }
    }

    /// `hold_warm` untimed passes a count, then `hold_reps` timed ones, the fastest of which stands. The
    /// clock opens after the queue has drained and closes after the stream has run the work, so the
    /// bracket holds the work and not the enqueue (`cuda_window_costs.zig`'s reason).
    fn timed(self: *Self, group: []const *fwd.State, rounds: []const fwd.Round, outs: []const []u32, batched: bool) !f64 {
        var rs: [hold_group]fwd.Round = undefined;
        for (rounds, 0..) |r, i| rs[i] = r;
        const rslice = rs[0..rounds.len];
        for (group) |st| {
            st.end = 0;
            st.fused_lo = 0;
            st.fused_end = 0;
            st.kv_lo = 0;
            st.kv_end = 0;
        }
        for (0..hold_warm) |_| {
            try once(self, group, rslice, outs, batched);
            for (rslice) |*r| r.position += depth;
        }
        var quickest: f64 = std.math.inf(f64);
        for (0..hold_reps) |_| {
            try self.stream.synchronize();
            const t0 = std.Io.Clock.awake.now(self.io);
            try once(self, group, rslice, outs, batched);
            try self.stream.synchronize();
            const ns: f64 = @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(self.io)).toNanoseconds());
            quickest = @min(quickest, ns / 1e6);
            for (rslice) |*r| r.position += depth;
        }
        return quickest;
    }

    /// One pass as the served round runs it: `draftBatch` over the group is the batched arm, `group.len`
    /// separate `draft` calls is the arm `TF_FLASHNEXT_DRAFT_BATCH` does not run.
    fn once(self: *Self, group: []const *fwd.State, rounds: []const fwd.Round, outs: []const []u32, batched: bool) !void {
        if (batched) return self.fwd.draftBatch(group, rounds, outs);
        for (group, rounds, outs) |st, r, o| try self.fwd.draft(st, r, o);
    }

    /// Whether the multi-stream counts are timed and reported. `TF_FLASHNEXT_HOLD_COSTS=0` keeps the core's
    /// `streams x lone` extrapolation in the same build — the lone pass is still timed, because
    /// `draft_ms` is read from it — so the table's effect can be measured against its absence, as
    /// `TF_FLASHNEXT_WINDOW_COSTS=0` does for the window sweep. An unregistered name needs no row in
    /// `platform/environment.zig`; a malformed value means "on".
    fn holdWanted() bool {
        const raw = std.c.getenv("TF_FLASHNEXT_HOLD_COSTS") orelse return true;
        return !(raw[0] == '0' and raw[1] == 0);
    }

    /// The table for the arm the process is in: the batched counts when `TF_FLASHNEXT_DRAFT_BATCH=1`, the
    /// serial counts otherwise. Empty when the switch held the sweep to the lone pass, which leaves the
    /// core its extrapolation (`factsFn` is where that gate reads).
    fn holdTable(self: *const Self, batched: bool) []const HoldCost {
        if (self.hold_n == 0) return &.{};
        const table = if (batched) &self.hold_batched else &self.hold_serial;
        return table[0..self.hold_n];
    }
};

// -----------------------------------------------------------------------------------------------
// Tests: the span arithmetic, the refusal list, and what a round advances. Nothing here touches a
// device — a round's GPU half is `cuda_draft2_fwd.zig`'s, measured by `cuda_draft2_check.zig`.
// -----------------------------------------------------------------------------------------------

test "a round's prefix span is the drafter's window of positions, ending one before the anchor" {
    // a stream's first token: no context yet, the block's row 0 is the anchor itself
    try std.testing.expect(Span.eql(.{ .lo = 0, .len = 0 }, span(0, 2048)));
    try std.testing.expect(Span.eql(.{ .lo = 0, .len = 1 }, span(1, 2048)));
    // a prefix shorter than the window reads everything up to the anchor
    try std.testing.expect(Span.eql(.{ .lo = 0, .len = 2047 }, span(2047, 2048)));
    // at the window, the span covers the whole window and ends one before the anchor
    try std.testing.expect(Span.eql(.{ .lo = 0, .len = 2048 }, span(2048, 2048)));
    // past the window, the span slides one position a token
    try std.testing.expect(Span.eql(.{ .lo = 4096, .len = 2048 }, span(6144, 2048)));
    // the span always ends one before the anchor, and never outruns the window
    for ([_]u64{ 0, 1, 7, 2047, 2048, 2049, 100_000 }) |anchor| {
        const sp = span(anchor, 2048);
        try std.testing.expectEqual(anchor, sp.lo + sp.len);
        try std.testing.expect(sp.len <= 2048);
    }
}

test "a span is one ring run when it does not wrap and two when it does, and the runs tile it" {
    const rows = tapring.rowsFor(2048, 8);
    try std.testing.expectEqual(@as(usize, 2064), rows);
    // the first positions: no wrap, one run at the span's own slots
    const early = runs(0, 2048, rows);
    try std.testing.expect(Run.eql(.{ .at = 0, .n = 2048 }, early[0]));
    try std.testing.expectEqual(@as(usize, 0), early[1].n);
    // a span that starts past `rows - len` wraps: the tail, then the ring's head
    const sp = span(3000, 2048);
    try std.testing.expectEqual(@as(u64, 952), sp.lo);
    const wrapped = runs(sp.lo, sp.len, rows);
    try std.testing.expect(Run.eql(.{ .at = 952, .n = 1112 }, wrapped[0]));
    try std.testing.expect(Run.eql(.{ .at = 0, .n = 936 }, wrapped[1]));
    try std.testing.expectEqual(sp.len, wrapped[0].n + wrapped[1].n);
    // a span exactly filling the ring is one run and lands on the slot the next position uses
    const full = runs(0, rows, rows);
    try std.testing.expectEqual(@as(usize, rows), full[0].n);
    try std.testing.expectEqual(@as(usize, 0), full[1].n);
    // every position's span tiles the ring, and its first run starts at the span's own slot
    var anchor: u64 = 0;
    while (anchor < 20_000) : (anchor += 37) {
        const s = span(anchor, 2048);
        const r = runs(s.lo, s.len, rows);
        try std.testing.expectEqual(@as(usize, @intCast(s.lo % rows)), r[0].at);
        try std.testing.expectEqual(s.len, r[0].n + r[1].n);
        try std.testing.expect(r[0].at + r[0].n <= rows);
        try std.testing.expect(r[1].n == 0 or r[1].at == 0);
    }
}

test "a drafter is refused, by name, wherever flashnext cannot serve it" {
    const ok: Opening = .{ .bits = 4 };
    try std.testing.expect(refusal(ok) == null);
    try std.testing.expectEqual(@as(?anyerror, error.DrafterBitsUnsupported), refusal(.{ .bits = 0 }));
    try std.testing.expectEqual(@as(?anyerror, error.DrafterBitsUnsupported), refusal(.{ .bits = 8 }));
    // --tp 2 splits every pass across two devices; a tap ring is one stream's rows on one
    try std.testing.expectEqual(@as(?anyerror, error.Draft2TpUnsupported), refusal(.{ .bits = 4, .tp = 2 }));
    // a paged lane's rows are runs of a shared pool, not a ring of its own
    try std.testing.expectEqual(@as(?anyerror, error.Draft2PagedKvUnsupported), refusal(.{ .bits = 4, .paged = true }));
    // a ring has to exist before the stream's first pass
    try std.testing.expectEqual(@as(?anyerror, error.TapsAfterStreams), refusal(.{ .bits = 4, .streams = 1 }));
    // seven drafted rows need the MTP head's rewindable window verify
    try std.testing.expectEqual(@as(?anyerror, error.Draft2NeedsMtpHead), refusal(.{ .bits = 4, .head = false }));
    try std.testing.expectEqual(@as(?anyerror, error.Draft2HeadNotBf16), refusal(.{ .bits = 4, .head_bf16 = false }));
    try std.testing.expectEqual(@as(?anyerror, error.Draft2EmbedNotDense), refusal(.{ .bits = 4, .embed_dense = false }));

    // the taps are the target's: none, too many, or one past its last layer
    const taps = [_]u32{ 5, 15, 25, 35, 45 };
    try std.testing.expect(tapsRefusal(&taps, 48) == null);
    try std.testing.expectEqual(@as(?anyerror, error.Draft2NoTaps), tapsRefusal(&.{}, 48));
    try std.testing.expectEqual(@as(?anyerror, error.Draft2TapPastLayers), tapsRefusal(&taps, 45));
    const nine = [_]u32{ 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    try std.testing.expectEqual(@as(?anyerror, error.Draft2TapCountUnsupported), tapsRefusal(&nine, 48));
}

test "a stream's ring floor is its newest rows, and never behind the first row it wrote" {
    var st: State = undefined;
    st.begin = 0;
    st.written = 0;
    try std.testing.expectEqual(@as(u64, 0), st.low(2064)); // nothing written yet
    st.written = 100;
    try std.testing.expectEqual(@as(u64, 0), st.low(2064)); // younger than its ring: every row it wrote
    st.written = 5000;
    try std.testing.expectEqual(@as(u64, 5000 - 2064), st.low(2064)); // the newest ring's worth
    // a prompt restored at 2,800 wrote from there: the rows behind it are not in the ring, whatever
    // the ring's own size would reach
    st.begin = 2800;
    st.written = 3000;
    try std.testing.expectEqual(@as(u64, 2800), st.low(2064));
}

test "a round is refused when its prefix is not in its own ring" {
    const rows = tapring.rowsFor(2048, 8);
    const sp = span(3000, 2048); // lo 952, len 2048
    // the ring holds everything from the stream's first pass to its newest
    try std.testing.expect(roundRefusal(sp, 0, 3001, 3001, 3000, rows) == null);
    // the anchor's own row may be missing (the first token was sampled from the prefill's last
    // row), as long as the context up to anchor - 1 is written and absorbed
    try std.testing.expect(roundRefusal(sp, 0, 3000, 3000, 3000, rows) == null);
    // the context's last row is not written: nothing to draft from
    try std.testing.expectEqual(@as(?anyerror, error.DraftTapNotWritten), roundRefusal(sp, 0, 2999, 2999, 3000, rows));
    // the ring wrapped, so the oldest rows of the span are another position's
    try std.testing.expectEqual(@as(?anyerror, error.DraftTapNotCovered), roundRefusal(sp, 1000, 3001, 3001, 3000, rows));
    // the ring holds the rows but the drafter was never handed the anchor's token
    try std.testing.expectEqual(@as(?anyerror, error.DraftAbsorbMissing), roundRefusal(sp, 0, 3001, 2999, 3000, rows));
    // a span longer than the ring cannot be served at any position
    try std.testing.expectEqual(@as(?anyerror, error.DraftWindowPastRing), roundRefusal(.{ .lo = 0, .len = rows + 1 }, 0, 1 << 20, 1 << 20, 1 << 20, rows));
    // an empty span (a round at position 0) has no context to draft from
    try std.testing.expectEqual(@as(?anyerror, error.DraftNoContext), roundRefusal(.{ .lo = 0, .len = 0 }, 0, 1 << 20, 1 << 20, 0, rows));
}

test "only a round the stream skipped stands past the last block's end" {
    // A drafted round at anchor `a` vouches for the block [a, a + block), and the target keeps at
    // most every row that block offered: the next round's anchor lands at or inside that end, so a
    // drafted round never drops the spans and the reuse carries from round to round.
    const a: u64 = 1000;
    const end = a + block;
    var accepted: usize = 0;
    while (accepted <= depth) : (accepted += 1) {
        var proposed: [depth]u32 = @splat(7);
        var posterior: [depth]u32 = @splat(7);
        if (accepted < depth) posterior[accepted] = 9; // the first proposal past the match missed
        const adv = advance(&proposed, &posterior);
        try std.testing.expectEqual(@as(u32, @intCast(1 + accepted)), adv);
        try std.testing.expect(!skipped(end, a + @as(u64, adv)));
    }
    // a round of more tokens than the block (a copy round) jumps the end: the ring has a hole there
    try std.testing.expect(skipped(end, end + 1));
    try std.testing.expect(skipped(end, end + 40));
    // a round that stands on the end replays the same block, and a rollback rewinds into it: an
    // overlap is the fused span's own case (`fuseFrom`/`reuseFrom` re-fuse it), not a drop
    try std.testing.expect(!skipped(end, end));
    try std.testing.expect(!skipped(end, a - 40));
    // a state that has drafted nothing has no end to stand past
    try std.testing.expect(!skipped(0, 1 << 20));
}

test "a shared round's lanes must read the same span, and a tree is not grown here" {
    const one = [_]Span{span(3000, 2048)};
    try std.testing.expect(sharedRefusal(&one) == null);
    const same = [_]Span{ span(3000, 2048), span(3000, 2048) };
    try std.testing.expect(sharedRefusal(&same) == null);
    // two lanes at different positions: the pass that tapped their rows wrote one ring
    const differ = [_]Span{ span(3000, 2048), span(3001, 2048) };
    try std.testing.expectEqual(@as(?anyerror, error.DraftSharedSpanMismatch), sharedRefusal(&differ));
    // two lanes of the same span, only one of them past the window: a length mismatch all the same
    const lengths = [_]Span{ span(2047, 2048), span(2048, 2048) };
    try std.testing.expectEqual(@as(?anyerror, error.DraftSharedSpanMismatch), sharedRefusal(&lengths));
    try std.testing.expectEqual(@as(?anyerror, error.DraftNoLanes), sharedRefusal(&.{}));
}

test "a round's proposals advance exactly 1 + accepted, and never past the block" {
    // nothing accepted: the anchor alone moves the stream
    try std.testing.expectEqual(@as(usize, 0), acceptance(&.{ 9, 8, 7 }, &.{ 1, 2, 3 }));
    try std.testing.expectEqual(@as(u32, 1), advance(&.{ 9, 8, 7 }, &.{ 1, 2, 3 }));
    // a matching prefix, then a miss: the match, not the count of matches
    try std.testing.expectEqual(@as(usize, 2), acceptance(&.{ 1, 2, 9, 4 }, &.{ 1, 2, 3, 4 }));
    try std.testing.expectEqual(@as(u32, 3), advance(&.{ 1, 2, 9, 4 }, &.{ 1, 2, 3, 4 }));
    // a whole block: the anchor's token and every draft
    var proposed: [depth]u32 = undefined;
    var posterior: [depth]u32 = undefined;
    for (&proposed, &posterior, 0..) |*p, *q, i| {
        p.* = @intCast(1000 + i);
        q.* = @intCast(1000 + i);
    }
    try std.testing.expectEqual(depth, acceptance(&proposed, &posterior));
    try std.testing.expectEqual(@as(u32, block), advance(&proposed, &posterior));
    // the round holds `block - 1` proposals, so a round advances by at most one block
    try std.testing.expectEqual(@as(usize, 7), depth);
    try std.testing.expectEqual(@as(usize, 8), block);
    try std.testing.expect(advance(&proposed, &posterior) <= block);
    // a proposal list and a posterior list of different lengths do not overrun each other
    try std.testing.expectEqual(@as(usize, 1), acceptance(&.{ 5, 6 }, &.{5}));
}

test "the tap ring's bytes are one stream's fixed cost, and the drafter's are accounted for" {
    const rows = tapring.rowsFor(default_window, block);
    try std.testing.expectEqual(@as(usize, 2064), rows);
    // 2064 x 5 x 2560 x 2 a ring, and a window of the same rows for the prefix a round gathers
    try std.testing.expectEqual(@as(usize, 52_838_400), tapring.bytes(1, default_window, block, 5, fwd.hidden));
    try std.testing.expectEqual(@as(usize, 52_428_800), default_window * 5 * fwd.hidden * 2);
    // the span a full ring serves is the window's, never the ring's
    try std.testing.expect(span(1_000_000, default_window).len <= rows);
}

test "the hold table the sweep writes prices a wide round from the timed counts, not from a lone one" {
    const holdMs = lanes.hold_price.holdMs;
    var d: Draft2 = undefined;
    d.hold_n = 2;
    d.hold_batched[0] = .{ .streams = 1, .depth = depth, .ms = 6.0 };
    d.hold_batched[1] = .{ .streams = 4, .depth = depth, .ms = 13.0 }; // sub-linear: the row-wise stages are shared
    d.hold_serial[0] = .{ .streams = 1, .depth = depth, .ms = 6.0 };
    d.hold_serial[1] = .{ .streams = 4, .depth = depth, .ms = 24.0 }; // exactly 4 x lone, which is the core's extrapolation
    // the arm the process is in decides which table `facts` reports
    try std.testing.expectEqual(@as(usize, 2), d.holdTable(true).len);
    try std.testing.expectApproxEqAbs(@as(f64, 13.0), d.holdTable(true)[1].ms, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 24.0), d.holdTable(false)[1].ms, 1e-12);
    // flat over depth: the forward runs the whole block at any depth the rule asks about, so the depth
    // the sweep wrote is the only depth it can write
    for ([_]i64{ 1, 3, 4, 7 }) |k| {
        try std.testing.expectApproxEqAbs(@as(f64, 6.0), holdMs(d.holdTable(true), 1, k), 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 13.0), holdMs(d.holdTable(true), 4, k), 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 24.0), holdMs(d.holdTable(false), 4, k), 1e-12);
    }
    // past the widest timed count the core extrapolates by the slope below it — the reason the sweep has
    // to reach the lane counts a served round takes
    try std.testing.expectApproxEqAbs(@as(f64, 13.0 + 7.0 / 3.0), holdMs(d.holdTable(true), 5, 3), 1e-12);
    try std.testing.expect(hold_streams[0] == 1 and hold_streams[2] == 4);
}

test "the table the load sweep measured prices a 4-lane round below the 4 x lone extrapolation" {
    const holdMs = lanes.hold_price.holdMs;
    // the run's rows, `runs/dflash2/2026-11-22-ml5-hold-costs/{table,A_table_on}/boot.log` (head fp8 on,
    // batched arm, the depth the sweep can write): 232.52 / 329.16 / 652.65 ms at 1 / 2 / 4 streams.
    var d: Draft2 = undefined;
    d.hold_n = 3;
    d.hold_batched[0] = .{ .streams = 1, .depth = depth, .ms = 232.52 };
    d.hold_batched[1] = .{ .streams = 2, .depth = depth, .ms = 329.16 };
    d.hold_batched[2] = .{ .streams = 4, .depth = depth, .ms = 652.65 };
    const table = d.holdTable(true);
    try std.testing.expectApproxEqAbs(@as(f64, 652.65), holdMs(table, 4, depth), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0 * 232.52), holdMs(&.{table[0]}, 4, depth), 1e-12); // the parent's table: one row
    try std.testing.expectApproxEqAbs(@as(f64, 329.16), holdMs(table, 2, depth), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 * 232.52), holdMs(&.{table[0]}, 2, depth), 1e-12);
    // the price the rule sees at 4 lanes falls by 277.43 ms, 30%; at 2 lanes by 135.88 ms, 29%
    try std.testing.expectApproxEqAbs(@as(f64, 277.43), holdMs(&.{table[0]}, 4, depth) - holdMs(table, 4, depth), 0.01);
}
