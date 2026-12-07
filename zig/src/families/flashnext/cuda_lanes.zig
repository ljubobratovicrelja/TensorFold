//! Flash Next's lane backend on the native CUDA server: chunked prompts, MTP draft windows, and shared rounds.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const weights = @import("cuda_prompt_wt.zig");
const mtp = @import("cuda_mtp.zig");
const mtp_ops = @import("cuda_mtp_ops.zig");
const lanes_draft = @import("cuda_lanes_draft.zig");
const depth_rule = @import("drafts.zig");
const snap = @import("cuda_snap.zig");
const ranks = @import("cuda_rank_engine.zig");
const Glue = @import("cuda_glue.zig").Glue;
const living = @import("living");
const slide_mod = @import("cuda_slide.zig");
const train = @import("cuda_train.zig");
const bytes = @import("cuda_lanes_bytes.zig");
const kvl = @import("cuda_kv_lanes.zig");
const tapring = @import("cuda_tap_ring.zig");
const bt = @import("cuda_batch_state.zig");
const d2 = @import("cuda_drafter2.zig");
const api = @import("engine_api");
const be = lanes.backend;
const ring = 1024;
/// Streams a round takes at most (a round with more live streams takes them in turns).
const round_streams = 32;
/// The Triton entry points the pass launches and the head's two more: a captured set replaces our glue with all.
pub const captured_entries = [_][]const u8{ "_embed", "_hc_writeback", "_qmm_hcdown", "_hc_reduce_act", "_qmm_upmix", "_ple_gate", "_ple_conv", "_attn_prep", "_attn_gate", "_pool", "_scores", "_chunks", "_merge", "_router", "_topk_rows" };
pub const captured_head_entries = [_][]const u8{ "_rmsnorm", "_add_streams" };
/// `Tri` launches our glue, or a captured set's. `open` loads the checkpoint and serves greedy or keyed draws.
pub fn Namespace(comptime Tri: type) type {
    return struct {
        /// This family's canonical tag: Qwen3.8-Flash-Next's (engine_api.qwen4_tags, first).
        pub const model_type = api.qwen4_tags[0];
        /// Qwen4-35B-A3B's tag for the same operators at its own geometry: `native/cuda.zig` opens this family for
        /// either tag (`cuda_families.serving`) and `cuda_families.families` lists the family once per tag.
        pub const also_model_types: []const []const u8 = api.qwen4_tags[1..];
        /// --drafter is accepted here: DFlash2 drafts beside the MTP head, which stays the default
        /// (`cuda_refusal.family` and `cuda_drafted.wrap` both read these off `native`, the
        /// namespace this file returns — a decl on the module root is not seen).
        pub const takes_drafter = true;
        pub const openDrafter = @import("cuda_drafter_open.zig").Opener(@This()).openDrafter;
        /// This family's drafter takes `--drafter-precision`: `native/cuda_drafted.zig`'s `wrap`
        /// passes the flag through where this is declared, and refuses `.fp8` where it is not.
        pub const drafter_precision = true;
        pub const formats: []const []const u8 = &.{ "mlx-q4g32", "modelopt-mixed" };
        // the model's window: past 2,048 keys the block indexer picks each row's 512 best blocks of 4 (cuda_batch.zig)
        pub const default_context: i64 = @intCast(prompt.max_tokens);
        // a prompt runs on the batched pass in chunks of this many rows, one a prefill_step: no staggered segments
        pub const max_segments: u32 = 1;
        pub const prompt_rows: u32 = @intCast(prompt.batch.default_chunk);
        /// The prompt cache's copies of a stream's state (cuda_snap.zig), called with `Loaded.target`.
        pub const snap_bytes = snaps.bytes;
        pub const snap_repeat_min: u32 = 16;
        pub const snap_intermediate = snap.ladder;
        pub const snap_save = snaps.save;
        pub const snap_restore = snaps.restore;
        pub const snap_drop = snaps.drop;
        pub const kept_disk = @import("cuda_disk.zig").Kept(@This()); // their disk image, as qwen3_5 declares its own
        /// TF_FLASHNEXT_KV_PAGES: the pool's lanes, the pages of a request's rows and a drafted window (kvl).
        pub const window_rows = kvl.window_rows;
        pub fn attach(p: *anyopaque, streams: u32, count: usize) !void {
            const own = of(p);
            own.kv.pool = try kvl.Pool.init(own.gpa, own.engine, own.kv.layout.?, own.context, own.kv.head, streams, count);
            own.kv.paged_only = kvl.pagedOnly() and streams > 0;
        }
        pub fn fits(p: *anyopaque, rows: u32, max_tokens: u32) bool {
            return of(p).kv.fits(rows, max_tokens);
        }
        pub fn ledgerPool(p: *anyopaque) ?*@import("core").kv_pool.Pool { // what the host's ledger counts (#1943)
            return if (of(p).kv.pool) |x| &x.pool else null;
        }
        /// The pass ignores its cuts, so states keep at any token; the MTP head reads one token on (lookahead 1).
        pub const cache_rules = struct {
            pub const lookahead: u32 = 1;
            pub const planned = false;
            pub const min_gap: u32 = 256;
            pub const min_prompt: u32 = 512;
        };
        pub const Options = struct { vision: ?@import("cuda_images.zig").Limits = null, context: usize, drafts: bool, segments: usize = 1, slide: bool = false, tp: usize = 1, rank: usize = 0, master: ?[]const u8 = null, master_port: u16 = 29551, one_stream: bool = false, kv8: bool = false, kv4v: bool = false, kv16k: bool = false, indexer_top_k: ?u32 = null, no_ple: bool = false, profile_log: ?[]const u8 = null };
        /// Living Weights' learner (--slide): lessons put neurons in each layer's pocket beside its shared expert.
        pub const slide = slide_mod.Slide(Tri);
        /// The first file a lesson would rewrite through a link, or null: a teaching copy may hard-link the others.
        pub const linked = slide_mod.linked;
        /// What a learner over the loaded engine `p` learns into; `dir` must outlive it.
        pub fn learnModel(p: *anyopaque, dir: []const u8) slide.Model {
            const own: *Cuda = @ptrCast(@alignCast(p));
            return .{ .e = own.engine, .tri = own.tri(), .dir = dir, .lay = own.lay };
        }
        /// One stream's prompt-and-reply driver, as native/cuda.zig types it; this family has none.
        pub const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;
        pub const Loaded = struct {
            vision: ?*@import("cuda_images.zig").Vision = null,
            backend: be.Backend,
            facts: lanes.Model,
            rows: u32,
            prompt_rows: u32,
            /// Device bytes each admitted stream allocates: its caches (and with the head, its cache and window).
            stream_bytes: usize,
            /// Every stream allocates its own sequence; none rides on the engine's.
            free_streams: u32 = 0,
            ctx: *anyopaque,
            deinit: *const fn (*anyopaque) void,
            lone: ?LoneRun = null,
            learns: ?*anyopaque = null,
            learn_bytes: usize = 0,
            /// What the prompt cache's copies are taken from: the backend itself (snap_* look up the owner stream).
            target: *anyopaque,
            /// Whether our own glue runs (no captured set given, or one without this family's entry points).
            own_glue: bool = true,
            follow: ?*const fn (*anyopaque) anyerror!void = null,
            /// TF_FLASHNEXT_KV_PAGES: the streams beside the first take pages of one pool (null: their own caches).
            layout: ?@import("core").kv_pool.Layout = null,
        };

        /// Device bytes of the checkpoint: the n-gram tables stay mapped, the MTP head counts; 0 if unread.
        pub fn deviceWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) u64 {
            return bytes.deviceWeightBytes(gpa, io, dir);
        }
        pub fn placementWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize, rank: usize, drafts: bool) !u64 {
            return bytes.placementWeightBytes(gpa, io, dir, world, rank, drafts);
        }

        /// The tower's weights and one call's scratch, which rank zero holds beside the text weights with --vision.
        pub fn visionBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
            return bytes.visionBytes(a, io, dir);
        }

        pub fn healthy(ptr: *anyopaque) bool {
            if (of(ptr).ranks) |r| return r.healthy();
            return true;
        }

        pub fn benchmark(ptr: *anyopaque) struct { ranks: ?u32, group: ?[]const u8 } {
            const r = of(ptr).ranks;
            return .{ .ranks = if (r != null) 2 else 1, .group = if (r) |s| s.benchmark_group else null };
        }

        pub fn rankRoom(ptr: *anyopaque, local: u64) !u64 {
            if (of(ptr).ranks) |r| return r.room(local);
            return local;
        }

        /// A request this engine refuses, in words; with no engine (cuda.zig's open), a load it refuses.
        pub fn explain(ctx: ?*anyopaque, err: anyerror) ?[]const u8 {
            const words = @import("cuda_lanes_explain.zig");
            return if (ctx == null) words.open(err) else words.explain(err);
        }
        pub const explains_open = true;

        /// A stream's caches; with the head, its cache, a window's buffers and the drafts it holds for the next round.
        const Lane = struct {
            seq: prompt.Seq,
            draft: ?mtp.Draft = null,
            chain: mtp.Chain = .{},
            /// TF_FLASHNEXT_ADAPTIVE_DEPTH: the width its next round may draft at, by how many of the last landed.
            rule: ?depth_rule.DepthRule = null,
            /// The prompt's next row while its pass runs a chunk a call; null once the prompt is in.
            filled: ?usize = 0,
            /// Where its caches came from: the pool's lanes, or its own (the one a pool leaves beside it).
            from: kvl.From = .none,
            /// Its sequence's and draft's fixed-size buffers' blocks (Parts), given back when it drops.
            part_seq: ?cuda.DeviceBuffer = null,
            part_draft: ?cuda.DeviceBuffer = null,
            /// Kept states its current prompt chunk fills on the way, until the cache takes them
            prepared: [prompt.batch.max_marks]?*snap.Snap = .{ null, null },
        };

        const Parts = @import("cuda_lane_parts.zig").Parts;
        const seq_parts = @import("cuda_seq_parts.zig");

        const Ops = mtp.Ops(Tri);
        const snaps = @import("cuda_lanes_snap.zig").Snaps(Cuda);

        pub const Cuda = struct {
            gpa: std.mem.Allocator,
            context: usize,
            engine: *prompt.Engine,
            vision: ?*@import("cuda_images.zig").Vision = null,
            ranks: ?*ranks.Session = null,
            head: ?*mtp.Head = null,
            depth: usize = mtp.default_depth,
            depth_greedy: usize = mtp.default_depth_greedy,
            confidence: f64 = mtp.default_confidence,
            /// TF_FLASHNEXT_ADAPTIVE_DEPTH=1, read at load: a lane's round may narrow below the configured depth.
            adaptive: bool = false,
            /// A captured Triton set (TENSORFOLD_CUDA_KERNELS) for comparison, else null: our own glue.
            set: ?cuda.aot.Set = null,
            glue: Glue,
            stream: cuda.Stream,
            lanes: std.AutoHashMapUnmanaged(*lanes.Stream, Lane) = .empty,
            parts: Parts = .{},
            /// A round's scores, every row [round_streams, vocab] bf16.
            logits: cuda.DeviceBuffer,
            drawn: [ring]u32 = undefined,
            next: u64 = 0,
            /// --slide: the pocket's layout, from config.json at load.
            lay: living.Layout = undefined,
            kv: kvl.State = .{},
            /// --drafter: the DFlash2 block drafter, and the tap ring each stream keeps for it. Null
            /// without the flag, and then every tap path below is inert: a pass carries no taps, no
            /// ring is allocated, and the MTP head drafts exactly as it did.
            drafter: ?*d2.Draft2 = null,
            /// The layers the drafter taps, in its own order (its config's `target_layer_ids`).
            taps: [8]u32 = @splat(0),
            n_taps: usize = 0,
            /// One verify forward's ms by width, 1..window_rows rows on a lone stream, timed at load
            /// (cuda_window_costs.zig): what `facts` reports as `window_costs`, the table the depth rule
            /// prices a drafted round by. Empty until the sweep runs, and then the rule keeps its
            /// unmeasured cap of three offers a round.
            costs: [kvl.window_rows]lanes.config.Cost = @splat(lanes.config.Cost{ .width = 0, .ms = 0 }),
            n_costs: usize = 0,

            pub fn tri(self: *Cuda) Tri {
                return .{ .set = if (self.set) |*x| x else null, .own = &self.glue, .s = self.stream };
            }

            pub fn ops(self: *Cuda) Ops {
                return .{ .e = self.engine, .tri = self.tri(), .h = self.head.?, .main = if (self.ranks != null) .{
                    .ptr = self,
                    .forward = mainForward,
                    .verify = mainVerify,
                    .rollback = mainRollback,
                } else null };
            }

            fn mainForward(ptr: *anyopaque, q: *prompt.Seq, ids: []const u32, hooks: prompt.batch.Hooks) anyerror!void {
                const self = of(ptr);
                return self.ranks.?.forward(Tri, self.tri(), q, ids, hooks);
            }

            fn mainVerify(ptr: *anyopaque, q: *prompt.Seq, d: *mtp.Draft, ids: []const u32) anyerror!void {
                const self = of(ptr);
                return self.ranks.?.verify(Tri, self.tri(), q, d, ids);
            }

            fn mainRollback(ptr: *anyopaque, q: *prompt.Seq, d: *mtp.Draft, keep: usize) anyerror!void {
                const self = of(ptr);
                return self.ranks.?.keep(Tri, self.tri(), q, d, keep);
            }

            // ---- the drafter's taps --------------------------------------------------------------

            /// The drafter's tapped layers, before any stream's ring exists: each pass fills them after.
            pub fn setTaps(self: *Cuda, taps: []const u32) !void {
                if (self.lanes.count() != 0) return error.TapsAfterStreams;
                if (d2.tapsRefusal(taps, self.engine.n_layers)) |why| return why;
                // the ring's slots are the drafter's tap order: another list writes one layer's rows
                // into another tap's slot, which drafts plausible tokens from the wrong layer
                if (self.drafter) |d| if (!std.mem.eql(u32, d.taps(), taps)) return error.TapsMismatch;
                for (taps, 0..) |t, i| self.taps[i] = t;
                for (self.taps[taps.len..]) |*t| t.* = 0;
                self.n_taps = taps.len;
            }

            /// Device bytes one stream's tap ring takes, for pricing a stream before its first pass.
            pub fn tapBytes(self: *const Cuda) usize {
                if (self.n_taps == 0) return 0;
                if (self.drafter) |d| return d.ringBytes();
                return tapring.bytes(1, d2.default_window, d2.block, self.n_taps, weights.dims);
            }

            /// `hk` with the stream's taps when a drafter keeps a ring for it, else `hk` untouched.
            pub fn tapHooks(self: *Cuda, hk: bt.Hooks, s: *lanes.Stream) bt.Hooks {
                const d = self.drafter orelse return hk;
                return d.hooks(hk, s);
            }

            /// `hk` with one tap destination a stream in `group`, in the order a shared pass runs them:
            /// that stream's own ring, the position its first row is written at, and the rows this pass
            /// writes for it — the same three facts `tapHooks` gives the lone path, seen per lane. A group
            /// whose first stream has no drafter state comes back untouched (`n_taps == 0`), so its pass
            /// taps no ring at all: the coverage miss the drafter reports by name, not a write into another
            /// stream's ring.
            pub fn tapGroup(self: *Cuda, hk: bt.Hooks, group: []const *lanes.Stream, rows: []const usize) !bt.Hooks {
                const d = self.drafter orelse return hk;
                if (group.len == 0 or group.len != rows.len) return hk;
                if (group.len > bt.tap_lanes_max) return error.TapLaneCountMismatch;
                var out = d.hooks(hk, group[0]);
                if (out.n_taps == 0) return hk;
                for (group, rows, 0..) |s, r, i| {
                    const l = try self.lane(s);
                    out.tap_lanes[i] = d.dest(s, l.seq.fed, r);
                    out.n_tap_lanes += 1;
                }
                return out;
            }

            /// `ops()` with the stream's taps: its window's rows are the rows a drafter's next round reads.
            pub fn opsTapped(self: *Cuda, s: *lanes.Stream) Ops {
                var o = self.ops();
                if (self.drafter) |d| o.tap = d.hooks(.{}, s);
                return o;
            }

            /// Rows [start, start + count) of a stream's tap ring, `offset` the first row's position
            /// (the drafter's absorb reads `buffer` as `tap_rows` slots, slot = position % rows).
            fn featuresFn(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
                const self = of(ptr);
                const d = self.drafter orelse return error.NoDrafter;
                if (!std.mem.eql(u32, taps, d.taps())) return error.TapsMismatch;
                const st = d.state(stream) orelse return error.UnknownStream;
                // a long prompt asks for more rows than the ring keeps: the drafter reads its window of
                // the newest, and an earlier start is another stream's rows (or a restored prompt's zeroes)
                if (count > 0 and (start + count > st.written or start < st.low(d.ringRows()))) return error.RowsNotHeld;
                return .{ .buffer = st.ring.ptr, .offset = start, .rows = count, .row_bytes = @intCast(d.rowBytes()), .space = .device, .dtype = .bf16 };
            }

            /// A drafting stream's prompt, a chunk a pass, every chunk's rows handed to the drafter as it
            /// lands: a prompt longer than the ring is absorbed as it is filled, never in one call.
            fn prefillFeaturesFn(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, sink: be.FeatureSink) anyerror!void {
                const self = of(ptr);
                const d = self.drafter orelse return error.NoDrafter;
                if (!std.mem.eql(u32, taps, d.taps())) return error.TapsMismatch;
                const l = try self.open(s);
                const ids = s.prompt();
                var at: usize = l.filled orelse ids.len;
                while (true) {
                    const done = try self.step(s, l, 0);
                    const to: usize = if (done) ids.len else (l.filled orelse ids.len);
                    if (to > at) {
                        const from = @max(at, to -| d.ringRows());
                        const f = try featuresFn(ptr, s, taps, from, @intCast(to - from));
                        try sink.take(sink.ptr, s, f, from);
                    }
                    at = to;
                    if (done) break;
                }
            }

            fn prepareFeaturesFn(ptr: *anyopaque, taps: []const u32) !void {
                return of(ptr).setTaps(taps);
            }

            pub fn backend(self: *Cuda) be.Backend {
                const scoring_table: be.Backend.VTable = .{
                    .prefill = prefillFn,
                    .prefill_step = prefillStepFn,
                    .cancel_prefill = cancelPrefillFn,
                    .first = firstFn,
                    .queue = queueFn,
                    .read = readFn,
                    .verify = verifyFn,
                    .keep = keepFn,
                    .draft = draftFn,
                    .release = releaseFn,
                    .tree = treeFn,
                    .probabilities = probabilitiesFn,
                    .score = @import("cuda_score.zig").Hook(Cuda, Tri).call,
                    .first_masked = firstMaskedFn,
                    // --drafter: the tapped rows a stream's ring takes, and its prompt absorbed as it fills
                    .prepare_features = prepareFeaturesFn,
                    .features = featuresFn,
                    .prefill_features = prefillFeaturesFn,
                };
                const ranked_table = comptime @import("cuda_score.zig").withoutScore(scoring_table);
                return .{ .ptr = self, .proposal_head = if (self.head) |h| &h.service else null, .first_before_draft = mtp.firstEarly(), .vtable = if (self.ranks == null) &scoring_table else &ranked_table };
            }

            /// With the head: chains of up to 16 rows cut by its confidence, copies of up to 32; else one-row rounds.
            pub fn facts(self: *const Cuda) lanes.Model {
                const drafting = self.head != null;
                return .{
                    .exact_width = if (drafting) mtp.max_rows else 2,
                    .first_copy_rows = if (drafting) mtp.max_chain + 1 else 0,
                    .gpu_tokens = false,
                    .mtp = drafting,
                    .speculate = drafting,
                    .speculate_early = false,
                    .drafts = if (drafting) @intCast(@max(self.depth, self.depth_greedy)) else 0,
                    .draft_probabilities = drafting,
                    .streams_exact = true,
                    .hidden_rows = true,
                    .batch_rows = if (drafting) mtp.round_rows else round_streams,
                    .max_streams = round_streams,
                    // a shared round's streams draft in one head pass a step (lanes_draft.batched)
                    .draft_streams = drafting and lanes_draft.batchHeads(),
                    // the load-time sweep's table prices one stream's own verify pass, which is how a
                    // drafted window runs here (cuda_lanes_verify.zig holds a drafter's round to one
                    // window a pass), so it is reported as a lone stream's cost: no shared round's
                    // forward was measured and none is claimed.
                    //
                    // The drafter's pass is a separate table and is no longer lone: the drafter times
                    // itself at 1, 2 and 4 streams (`cuda_drafter2.zig`'s `hold_streams`) and reports the
                    // arm the process is in. `window_costs_lone` below says only that the *target's*
                    // forward was timed at one stream; the drafting side is priced from measurement at
                    // the counts the sweep timed, and the core still extrapolates past 4.
                    .window_costs = self.costs[0..self.n_costs],
                    .lane_costs = self.costs[0..self.n_costs],
                    .window_costs_lone = true,
                };
            }

            fn take(self: *Cuda, token: u32) u64 {
                const h = self.next;
                self.drawn[h % ring] = token;
                self.next += 1;
                return h;
            }

            pub fn value(self: *const Cuda, feed: be.Feed) u32 {
                return switch (feed) {
                    .handle => |h| self.drawn[h % ring],
                    .value => |v| v,
                };
            }

            /// The token after seq.logits' row at `position`, within `mask` if any: the draw serial decoding makes.
            fn tokenAt(self: *Cuda, seq: *prompt.Seq, s: *lanes.Stream, position: u64, mask: []const u32) !u32 {
                if (s.sampling == null and mask.len == 0) return prompt.argmax(seq.logits);
                const row = try self.gpa.alloc(u16, prompt.vocabulary);
                defer self.gpa.free(row);
                for (row, 0..) |*v, i| v.* = std.mem.readInt(u16, seq.logits[2 * i ..][0..2], .little);
                if (mask.len > 0) mtp.maskRow(row, mask);
                return mtp.drawRow(self.gpa, row, null, position, s.sampling);
            }

            pub fn lane(self: *Cuda, s: *lanes.Stream) !*Lane {
                return self.lanes.getPtr(s) orelse return error.UnknownStream;
            }

            /// The stream's caches, from the kept state the cache names on a restore; its prompt pass starts there.
            fn open(self: *Cuda, s: *lanes.Stream) !*Lane {
                const ids = s.prompt();
                if (ids.len == 0 or ids.len + s.max_new > self.context) return error.PromptTooLong;
                // a drafting stream's ring exists before its first pass, or the pass writes no taps
                if (self.drafter) |draft2| try draft2.ensure(s);
                const gop = try self.lanes.getOrPut(self.gpa, s);
                if (gop.found_existing) dropLane(self, gop.value_ptr);
                const drafting = self.head != null and s.drafts;
                // without the head's drafts, one row a stream a round: only a drafted window can rewind its states
                if (!drafting) {
                    s.drafts = false;
                    s.proposer = null;
                }
                // a window's rows past the reply's last token (its drafts) still need cache slots
                const cap = @min(ids.len + s.max_new + (if (drafting) mtp.max_rows else 0), prompt.max_tokens);
                const from = self.kv.choose();
                // a contiguous lane's fixed-size buffers from the parts kept from an earlier stream
                var part_seq: ?cuda.DeviceBuffer = null;
                if (self.parts.on and self.ranks == null and from != .pool) part_seq = Parts.take(&self.parts.seqs, self.engine.driver, seq_parts.seqPartsBytes(self.engine.heads)) catch null;
                gop.value_ptr.* = .{ .seq = (if (self.ranks) |r| r.create(cap) else if (from == .pool) self.kv.pool.?.open(cap) else if (part_seq) |b| seq_parts.newSeqIn(self.engine, cap, b) else self.engine.newSeq(cap)) catch |err| {
                    if (part_seq) |b| Parts.give(&self.parts.seqs, self.gpa, b);
                    self.lanes.removeByPtr(gop.key_ptr);
                    return err;
                }, .from = from, .part_seq = part_seq };
                self.kv.opened(from);
                const l = gop.value_ptr;
                l.seq.untaught = s.untaught;
                errdefer {
                    dropLane(self, l);
                    self.lanes.removeByPtr(gop.key_ptr);
                }
                if (drafting and from != .pool and l.part_seq != null) {
                    l.part_draft = try Parts.take(&self.parts.drafts, self.engine.driver, mtp.Draft.partsBytes(self.head.?.ids.len, self.engine.chunk, self.engine.heads));
                    l.draft = try mtp.Draft.initParts(self.gpa, self.engine.driver, self.stream, cap, self.head.?.ids.len, self.engine.chunk, self.engine.heads, l.part_draft.?, self.engine.kv8);
                } else if (drafting) l.draft = if (from == .pool) try self.kv.pool.?.draft(&l.seq, cap) else try mtp.Draft.init(self.gpa, self.engine.driver, self.stream, cap, self.head.?.ids.len, self.engine.chunk, self.engine.heads, self.engine.kv8);
                if (s.images.len != 0) {
                    const v = self.vision orelse return error.VisionNotEnabled;
                    l.seq.media = try v.state(ids, s.images);
                    if (self.ranks) |r| try r.setMedia(&l.seq);
                }
                if (l.draft) |*d| {
                    d.label = s.id;
                    d.media = if (l.seq.media) |*m| m.view() else null;
                }

                s.cached = 0;
                const saved = s.reuse.saved orelse return l;
                const kept: *snap.Snap = @ptrCast(@alignCast(saved));
                if (kept.at != s.reuse.at or kept.at == 0 or kept.at >= ids.len) {
                    s.reuse_failed = true;
                } else if (if (self.ranks) |r| r.restore(&l.seq, if (l.draft) |*d| d else null, kept) else snap.restoreWith(self.stream, &l.seq, if (l.draft) |*d| d else null, kept, if (kept.ring) @import("cuda_lanes_snap.zig").ringTarget(self, s) else null)) |_| {
                    l.filled = kept.at;
                    s.cached = @intCast(kept.at);
                } else |err| switch (err) {
                    error.SequenceTooShort, error.NoHeadState => s.reuse_failed = true,
                    else => return err,
                }
                return l;
            }
            /// One prompt chunk, rows picked as it starts, cut at a mark it cannot keep on the way; true once the last.
            fn step(self: *Cuda, s: *lanes.Stream, l: *Lane, _: u32) !bool {
                const ids = s.prompt();
                const at = l.filled orelse return true;
                if (s.isCancelled()) {
                    s.keepInterruptedPrefill(@intCast(at));
                    return error.Cancelled;
                }
                const rows = @import("cuda_chunk.zig").passRows(&self.lanes, s, self.engine.chunk, self.engine.busy_chunk);
                var marks: [prompt.batch.max_marks]prompt.batch.Mark = .{ .{}, .{} };
                defer snaps.dropPrepared(self, l);
                const cut = snaps.cut(self, s, l, ids, at, @min(ids.len, at + rows), &marks);
                const last = cut.stop == ids.len;
                self.engine.ngram.warmAhead(ids, cut.stop, @min(ids.len, cut.stop + rows));
                if (l.draft) |*d| {
                    try self.opsTapped(s).prefillChunk(&l.seq, d, ids, at, cut.stop, marks);
                } else if (self.ranks) |r| {
                    try r.forward(Tri, self.tri(), &l.seq, ids[at..cut.stop], self.tapHooks(.{ .logits = if (last) .last else .none, .prompt = true }, s));
                } else try self.engine.forward(Tri, self.tri(), &l.seq, ids[at..cut.stop], self.tapHooks(.{ .logits = if (last) .last else .none, .prompt = true, .marks = marks }, s));
                l.filled = if (last) null else cut.stop;
                // the ring holds this chunk's rows from here on: the drafter drafts from them, not before
                if (self.drafter) |draft2| draft2.note(s, at, cut.stop);
                if (cut.kept > 0) try snaps.handOver(self, s, l, marks[0..cut.kept]);
                if (!last and std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(cut.stop)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(cut.stop));
                return last;
            }
        };
        pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, captured: ?[]const u8, o: Options) !Loaded {
            return @import("cuda_lanes_load.zig").open(@This(), gpa, io, ctx, dir, captured, o);
        }

        /// The captured set at `dir` when it holds every entry point (the head's too when drafting), else null.
        pub fn comparison(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, ctx: *const cuda.Context, dir: []const u8, drafts: bool) !?cuda.aot.Set {
            return @import("cuda_lanes_load.zig").comparison(gpa, io, driver, ctx, dir, drafts, &captured_entries, &captured_head_entries);
        }

        pub fn follow(ptr: *anyopaque) anyerror!void {
            const self = of(ptr);
            return self.ranks.?.follow(Tri, self.tri(), self.logits.ptr);
        }

        pub fn release(p: *anyopaque) void {
            const own: *Cuda = @ptrCast(@alignCast(p));
            // the drafter is closed before this (cuda_host_close.zig's order): a pointer left here would
            // name memory another owner freed
            own.drafter = null;
            cuda.completion.drain(own.engine.driver, own.stream, "flashnext: release did not drain");
            var it = own.lanes.valueIterator();
            while (it.next()) |l| dropLane(own, l);
            own.lanes.deinit(own.gpa);
            own.parts.deinit(own.gpa);
            own.engine.round_graph.clear();
            own.logits.free();
            if (own.head) |h| h.deinit();
            if (own.vision) |v| v.deinit();
            if (own.ranks) |r| r.deinit();
            if (own.kv.pool) |kp| kp.deinit();
            own.engine.deinit();
            if (own.set) |*x| x.deinit();
            own.glue.deinit();
            own.stream.deinit();
            own.gpa.destroy(own);
        }

        fn dropLane(self: *Cuda, l: *Lane) void {
            cuda.completion.drain(self.engine.driver, self.stream, "flashnext: a failed or closed lane did not drain");
            snaps.dropPrepared(self, l);
            if (l.draft) |*d| d.deinit();
            if (self.ranks) |r| r.drop(&l.seq) else if (!self.kv.close(l.from, &l.seq)) l.seq.deinit(self.gpa);
            // the blocks after both: a state / spare swap may have left views of each in the other
            if (l.part_draft) |b| Parts.give(&self.parts.drafts, self.gpa, b);
            if (l.part_seq) |b| Parts.give(&self.parts.seqs, self.gpa, b);
            l.part_draft = null;
            l.part_seq = null;
        }

        fn of(ptr: *anyopaque) *Cuda {
            return @ptrCast(@alignCast(ptr));
        }

        fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const self = of(ptr);
            const l = try self.open(s);
            while (!try self.step(s, l, 0)) {}
        }

        /// One chunk of the stream's prompt between the other streams' rounds; the first call opens its caches.
        fn prefillStepFn(ptr: *anyopaque, s: *lanes.Stream, _: u32) anyerror!bool {
            const self = of(ptr);
            const l = if (self.lanes.getPtr(s)) |x| (if (x.filled != null) x else try self.open(s)) else try self.open(s);
            return self.step(s, l, 0);
        }

        fn cancelPrefillFn(ptr: *anyopaque, s: *lanes.Stream) !void {
            if (of(ptr).lanes.getPtr(s)) |l| if (l.filled) |at| s.keepInterruptedPrefill(@intCast(at));
        }

        fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.filled != null or position != l.seq.fed) return error.PositionMismatch;
            return self.take(try self.tokenAt(&l.seq, s, position, &.{}));
        }

        /// The first token drawn among `mask`'s allowed tokens (structured output), from the prompt's last row.
        fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.filled != null or position != l.seq.fed) return error.PositionMismatch;
            return self.take(try self.tokenAt(&l.seq, s, position, mask));
        }

        fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, position: u64) anyerror!u64 {
            _ = ptr;
            _ = s;
            _ = feed;
            _ = position;
            return error.NotPipelined;
        }

        fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
            const self = of(ptr);
            if (handle >= self.next or self.next - handle > ring) return error.NoSuchToken;
            return self.drawn[handle % ring];
        }

        /// A monotonic reading, for the throwaway `TF_TAP_TIME` bisect: a round that costs 300 ms with a
        /// 44 ms verify and a 0.3 ms drafter is hiding its time in one of four places, not nowhere.
        fn nowNs() u64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @intCast(@max(0, ts.sec) * std.time.ns_per_s + ts.nsec);
        }

        /// A drafting stream's window in one batched pass; streams without drafts share rounds, each row its own bits.
        fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
            const self = of(ptr);
            const timing = std.c.getenv("TF_TAP_TIME") != null;
            const t0 = if (timing) nowNs() else 0;
            var tA = t0;
            const seqs = try self.gpa.alloc(*prompt.Seq, windows.len);
            defer self.gpa.free(seqs);
            const ids = try self.gpa.alloc(u32, windows.len);
            defer self.gpa.free(ids);
            const at_window = try self.gpa.alloc(usize, windows.len);
            defer self.gpa.free(at_window);
            const row_ids = try self.gpa.alloc([mtp.max_rows]u32, windows.len);
            defer self.gpa.free(row_ids);
            const drafted = try self.gpa.alloc(usize, windows.len);
            defer self.gpa.free(drafted);
            var plain: usize = 0;
            var held: usize = 0;
            for (windows, out, 0..) |w, *o, wi| {
                if (w.held != 0 or w.parents != null) return error.HeldDraftsNotBuilt;
                const l = try self.lane(w.stream);
                const rows = w.rows();
                if (l.draft != null) {
                    if (rows > mtp.max_rows) return error.WindowTooWide;
                    for (w.positions, 0..) |p, r| if (p != l.seq.fed + 1 + r) return error.PositionMismatch;
                    row_ids[wi][0] = w.pending;
                    @memcpy(row_ids[wi][1..rows], w.tokens);
                    drafted[held] = wi;
                    held += 1;
                } else {
                    if (rows != 1) return error.CannotRewind;
                    if (w.positions[0] != l.seq.fed + 1) return error.PositionMismatch;
                    seqs[plain] = &l.seq;
                    ids[plain] = w.pending;
                    at_window[plain] = wi;
                    plain += 1;
                }
                if (w.tokens.len > 0) @memcpy(o.drafts[0..w.tokens.len], w.tokens);
            }
            const env_rows = try @import("sys").environment.read(usize, "TF_FLASHNEXT_WINDOW_ROWS", mtp.round_rows);
            // A shared verify writes a ring a lane through `Hooks.tap_lanes` (`Pass.tapRingWrite`'s
            // per-lane path), so a drafting round batches like any other and the cap is the pass's row cap.
            // `TF_FLASHNEXT_WINDOW_ROWS=1` is the control arm: it puts every window back on its own pass,
            // which is what a drafting round was before the destination table existed.
            const cap = @min(@min(env_rows, mtp.round_rows), self.engine.chunk);
            try @import("cuda_lanes_verify.zig").windows(self, windows, out, drafted[0..held], row_ids, cap);
            if (timing) tA = nowNs();
            var at: usize = 0;
            while (at < plain) : (at += round_streams) {
                const n = @min(round_streams, plain - at);
                // a lone lane's round writes its own tap row; a shared one writes a row a lane, each into
                // that lane's own ring, once the hook carries a destination for every sequence in the pass
                var tap: bt.Hooks = .{};
                if (self.ranks == null) {
                    var g: [round_streams]*lanes.Stream = undefined;
                    var rr: [round_streams]usize = @splat(1); // a plain round is one row a lane
                    for (0..n) |i| g[i] = windows[at_window[at + i]].stream;
                    tap = try self.tapGroup(.{}, g[0..n], rr[0..n]);
                }
                if (self.ranks) |r| try r.round(Tri, self.tri(), seqs[at..][0..n], ids[at..][0..n], self.logits.ptr) else try self.engine.round(Tri, self.tri(), seqs[at..][0..n], ids[at..][0..n], self.logits.ptr, tap);
                if (tap.n_tap_lanes > 0) if (self.drafter) |dr| for (0..n) |i| {
                    // the row this pass wrote for that lane is the one at the fed it started at: `round`
                    // moves `fed` by one, so the span reads [fed - 1, fed) after it
                    const q = seqs[at + i];
                    dr.note(windows[at_window[at + i]].stream, q.fed - 1, q.fed);
                };
            }
            for (seqs[0..plain], at_window[0..plain]) |q, wi| out[wi].sampled[0] = try self.tokenAt(q, windows[wi].stream, windows[wi].positions[0], windows[wi].masks);
            if (timing) {
                const t1 = nowNs();
                std.log.info("round: {d:.1} ms = verify {d:.1} (held {d}, plain {d}) + rest {d:.1}", .{
                    @as(f64, @floatFromInt(t1 - t0)) / 1e6,
                    @as(f64, @floatFromInt(tA - t0)) / 1e6,
                    held,
                    plain,
                    @as(f64, @floatFromInt(t1 - tA)) / 1e6,
                });
            }
        }

        /// Each window keeps its first rows (a chain's prefix): the DeltaNet states replayed over them alone.
        fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
            const self = of(ptr);
            for (windows, paths) |w, path| {
                if (path.len == 0 or path.len > w.rows()) return error.CannotRewind;
                for (path, 0..) |r, i| if (r != i) return error.CannotRewind;
                const l = try self.lane(w.stream);
                // the drafts it offered last round and the ones this window kept: the row it committed is no draft
                if (l.rule) |*g| {
                    const offered = l.chain.n;
                    if (offered > 0) g.update(offered, @min(offered, path.len - 1));
                }
                if (l.draft) |*d| try self.ops().rollback(&l.seq, d, path.len) else if (path.len != w.rows()) return error.CannotRewind;
            }
        }

        /// The head absorbs the kept rows and chains the next window's drafts (Python decode.draft).
        fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
            const self = of(ptr);
            if (self.head == null) return error.NoDraftHead;
            defer lanes_draft.depthLog(self, requests);
            const rule = lanes_draft.rule(self, requests.len);
            // a shared round's chains: their heads in one pass a step (the drafts each would get alone)
            var batched: [mtp_ops.max_lanes]bool = @splat(false);
            if (lanes_draft.batchHeads() and requests.len > 1 and requests.len <= mtp_ops.max_lanes) try lanes_draft.batched(self, requests, &batched);
            for (requests, 0..) |r, ri| {
                if (ri < batched.len and batched[ri]) continue;
                if (r.lanes != null) return error.TreesNotBuilt;
                const l = try self.lane(r.stream);
                if (l.rule == null and self.adaptive) l.rule = lanes_draft.governed(self);
                const d = if (l.draft) |*x| x else return error.NoDraftHead;
                // the window's kept rows: rollback is idempotent, so a later keep finds it done
                if (r.rows) |path| try self.ops().rollback(&l.seq, d, path.len) else {
                    if (d.open) try self.ops().rollback(&l.seq, d, d.rows);
                }
                if (r.position != l.seq.fed + 1) return error.PositionMismatch;
                // the window's rows past the cache's room cannot run: fewer drafts there
                var count = @min(@min(r.depth, mtp.depthFor(r.stream.sampling, self.depth, rule.greedy)), l.seq.cap - l.seq.fed - 1);
                if (l.rule) |*g| count = @min(count, g.pick());
                if (r.rows) |path| {
                    for (path, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                    if (r.follow.len < path.len) return error.PositionMismatch;
                    try self.ops().draft(d, r.follow[0..path.len], d.streams.ptr, r.position, count, r.stream.sampling, lanes_draft.stopFor(self, rule, r.stream.sampling), &l.chain);
                } else {
                    const first = self.value(r.first orelse return error.NoFirstToken);
                    try self.ops().draft(d, &.{first}, d.prompt_last, r.position, count, r.stream.sampling, lanes_draft.stopFor(self, rule, r.stream.sampling), &l.chain);
                }
            }
        }

        /// The held chain as host tokens: the round loop verifies them as it would copied ones.
        fn treeFn(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.draft == null) return null;
            return .{ .count = @intCast(l.chain.n), .tokens = try gpa.dupe(u32, l.chain.slice()) };
        }

        /// Each held draft's chain chance under the head (windows.nodeChances): p1 * ... * pj at temperature 1.
        fn probabilitiesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.draft == null or out.len > l.chain.n) return false;
            var chance: f64 = 1;
            for (out, l.chain.probs[0..out.len]) |*o, p| {
                chance *= p;
                o.* = chance;
            }
            return true;
        }

        fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
            const self = of(ptr);
            if (self.lanes.fetchRemove(s)) |kv| {
                var l = kv.value;
                // its rounds drain first, or the process ends: a failed wait never frees what the GPU may still use
                @import("qwen_vision").completion.drain(self.engine.driver, self.stream);
                dropLane(self, &l);
            }
        }

        test {
            _ = @import("cuda_images_test.zig").Cases(Cuda, Cuda.open, dropLane);
            _ = @import("cuda_lanes_restore_test.zig").Cases(Cuda, Cuda.open, snaps.restore, dropLane);
            _ = @import("cuda_lanes_admission_test.zig").Cases(Cuda, Cuda.open, dropLane);
            _ = @import("cuda_score.zig").CapabilityCases(Cuda);
        }

        test "a bad TF_FLASHNEXT_CHUNK, _CHUNK_SOLO or TF_FLASHNEXT_LOAD_THREADS is refused at load before the loader takes a stream, a module or a buffer" {
            const env = @import("sys").env;
            // every driver entry point undefined: the refusal must come before the first call
            var driver: cuda.Driver = undefined;
            const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
            for ([_]struct { [*:0]const u8, [*:0]const u8, anyerror }{ .{ "TF_FLASHNEXT_CHUNK", "0", error.BadChunk }, .{ "TF_FLASHNEXT_CHUNK", "16385", error.BadChunk }, .{ "TF_FLASHNEXT_CHUNK", "4k", error.BadChunk }, .{ "TF_FLASHNEXT_CHUNK_SOLO", "1024", error.BadChunk }, .{ "TF_FLASHNEXT_LOAD_THREADS", "0", error.BadLoadThreads }, .{ "TF_FLASHNEXT_LOAD_THREADS", "33", error.BadLoadThreads }, .{ "TF_FLASHNEXT_LOAD_THREADS", "8x", error.BadLoadThreads } }) |bad| {
                _ = env.setenv(bad[0], bad[1], 1);
                defer _ = env.unsetenv(bad[0]);
                try std.testing.expectError(bad[2], open(std.testing.allocator, std.testing.io, &ctx, "no-such-checkpoint", null, .{ .context = 4096, .drafts = true }));
            }
        }
    };
}
