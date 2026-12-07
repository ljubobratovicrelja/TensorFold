//! The loaded engine and one stream's caches: prompts and windows on the batched pass, decode rounds over streams.
const std = @import("std");
const cuda = @import("cuda");
const embed = @import("cuda_embed.zig");
const ple = @import("cuda_ple.zig");
const weights = @import("cuda_prompt_wt.zig");
const load = @import("cuda_prompt_load.zig");
pub const batch = @import("cuda_batch.zig");
const fb = @import("cuda_fn_back.zig");
const pocket = @import("cuda_pocket.zig");
const chunks = @import("cuda_chunk.zig");
const tapdump = @import("cuda_tap_dump.zig");
const draftcheck = @import("cuda_draft2_check.zig");
const layer_time = @import("cuda_layer_time.zig");
const Probe = @import("cuda_probe.zig");
const layers_n = weights.layers_n;
const linear_n = weights.linear_n;
const attn_n = weights.attn_n;
const dims = weights.dims;
const streams = weights.streams;
const wide = weights.wide;
const vocab = weights.vocab;
const experts_n = weights.experts_n;
const slots = weights.slots;
const moe_w = weights.moe_w;
const proj_n = weights.proj_n;
const out_k = weights.out_k;
const ple_layer = weights.ple_layer;
const inj_stride = weights.inj_stride;
const wts_stride = weights.wts_stride;
const ple_tail_n = weights.ple_tail_n;
const Store = weights.Store;
const Face = weights.Face;
const Q4 = weights.Q4;
const HcW = weights.HcW;
const linearLayer = weights.linearLayer;
const linearIndex = weights.linearIndex;
const attnIndex = weights.attnIndex;
const promote = weights.promote;
const asF32 = weights.asF32;
const uploadQ4 = weights.uploadQ4;
const join3 = weights.join3;
const loadHc = weights.loadHc;
const stitch = weights.stitch;
const Layer = load.Layer;
const loadLayer = load.loadLayer;
pub fn argmax(raw: []const u8) u32 {
    var best = promote(std.mem.readInt(u16, raw[0..2], .little));
    var at: usize = 0;
    var i: usize = 1;
    while (i < vocab) : (i += 1) {
        const v = promote(std.mem.readInt(u16, raw[2 * i ..][0..2], .little));
        if (v > best) {
            best = v;
            at = i;
        }
    }
    return @intCast(at);
}
/// `n` zeroed buffers, the fill on the compute stream: a legacy-stream memset returns before it lands.
pub fn zeros(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: cuda.Stream, n: usize, len: usize) ![]cuda.DeviceBuffer {
    const Zeroed = struct {
        driver: *cuda.Driver,
        stream: cuda.Stream,
        len: usize,
        pub fn drain(z: @This()) void {
            cuda.completion.drain(z.driver, z.stream, "Flash Next sequence fills did not drain before rollback");
        }
        fn make(z: @This()) !cuda.DeviceBuffer {
            return cuda.DeviceBuffer.alloc(z.driver, z.len);
        }
        fn fill(z: @This(), b: *cuda.DeviceBuffer) !void {
            try b.fill8(0, z.stream.handle);
        }
    };
    return made(cuda.DeviceBuffer, gpa, n, Zeroed{ .driver = driver, .stream = stream, .len = len });
}
/// `n` buffers from `src.make`, each through `src.fill`; on a failure every buffer made so far is freed, the last too.
fn made(comptime B: type, gpa: std.mem.Allocator, n: usize, src: anytype) ![]B {
    const out = try gpa.alloc(B, n);
    var held: usize = 0;
    errdefer {
        if (@hasDecl(@TypeOf(src), "drain")) src.drain();
        for (out[0..held]) |*b| b.free();
        gpa.free(out);
    }
    while (held < n) {
        out[held] = try src.make();
        held += 1; // counted before its fill, so a failed fill frees it with the rest
        try src.fill(&out[held - 1]);
    }
    return out;
}
pub const vocabulary: usize = vocab;
/// Prompt plus reply tokens a sequence can hold: the model's window.
pub const max_tokens: usize = weights.window;
/// A stream's device bytes at a rank's heads (cuda_seq_bytes.zig).
const sizes = @import("cuda_seq_bytes.zig");
pub const seqBytes = sizes.seqBytes;
pub const seqBytesPaged = sizes.seqBytesPaged;
/// The same at a cache precision: `kv8` keeps the attention caches as fp8 rows.
pub const seqBytesOf = sizes.seqBytesOf;
pub const seqBytesPagedOf = sizes.seqBytesPagedOf;
pub const pooledBytes = sizes.pooledBytes;
const Heads = @import("cuda_heads.zig").Heads;
const round_graph = @import("cuda_round_graph.zig");
const pages = @import("cuda_pages.zig");
/// One loaded checkpoint: the embedding table, every layer, the mixer and head, and the batched pass's scratch.
pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    driver: *cuda.Driver,
    stream: *cuda.Stream,
    store: Store,
    model_dir: []u8,
    table: embed.Table,
    mixer: HcW,
    head_q: Q4,
    /// TF_FLASHNEXT_LMHEAD_FP8=<dir>: the head's FP8 arm (`cuda_head_fp8.zig`), loaded beside the
    /// bf16 table the rescore gathers from. Null unless the flag names an artifact, and then no
    /// allocation is made and every head call takes the shipped path.
    head_fp8: ?*@import("cuda_head_fp8.zig").Head = null,
    eos: i64,
    layers: [layers_n]Layer,
    n_layers: usize,
    batch_k: batch.Kernels,
    /// The n-gram table, open for the engine's life (the batched pass gathers its rows from it).
    ngram: ple.Ngram,
    /// The pass's scratch, grown to the widest chunk run.
    batch_s: ?batch.Scratch = null,
    /// Block scores for the sparse rows of an attention block, grown to the longest sequence's need.
    scores: ?cuda.DeviceBuffer = null,
    /// Rows a batched chunk takes at most: TF_FLASHNEXT_CHUNK_SOLO if set, else TF_FLASHNEXT_CHUNK (cuda_chunk.zig).
    chunk: usize,
    /// Rows a lane's prompt pass takes while another stream decodes: TF_FLASHNEXT_CHUNK.
    busy_chunk: usize = batch.default_chunk,
    /// The heads every model layer holds on this rank, which each stream's caches take (the MTP head's are full).
    heads: Heads = .full,
    /// --kv-cache fp8: each stream's attention caches are fp8 rows (cuda_heads.zig), half a bf16 cache's bytes.
    kv8: bool = false,
    /// --indexer-top-k: the QSA selection width every pass launches with; stamped into the scratch at allocation.
    qsa: weights.Qsa = .default,
    round_graph: round_graph.Cache = .{},
    /// TF_FLASHNEXT_LAYER_TIME / _DUMP: the target pass's per-layer GPU times, one event pool for the
    /// engine's life (cuda_layer_time.zig). Null unless a flag asks for it, so the unset path has no
    /// events, no allocation and no synchronise; a pass only branches on a null `Pass.clock`.
    layer_clock: ?layer_time.Clock = null,
    /// TF_FLASHNEXT_EXPERT_DUMP / TF_FLASHNEXT_HIDDEN_DUMP: this engine's captures (cuda_probe.zig),
    /// made once at init for the whole serving life. Null unless a flag names a directory.
    probe: ?@import("cuda_probe.zig").Probes = null,
    graphs: @import("cuda_window_graph.zig").Graphs = .{}, // drafted windows, draft-head pieces, rollbacks on one GPU
    image_factory: ?*@import("cuda_images.zig").Vision = null,
    collective: ?*@import("cuda_collective.zig").Collective = null,
    /// Each layer's Living Weights pocket, from a taught folder's shards or the learner: every pass adds it.
    pockets: pocket.Pockets = .{},
    /// During a round of taught and untaught streams: its rows' pocket scales (0 on an untaught row); 0: none.
    taught_rows: u64 = 0,
    pub fn init(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, stream: *cuda.Stream, model_dir: []const u8) !*Engine {
        return initRank(gpa, io, driver, stream, model_dir, 1, 0, false);
    }
    pub fn initRank(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, stream: *cuda.Stream, model_dir: []const u8, world: usize, rank: usize, no_ple: bool) !*Engine {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        if ((world != 1 and world != 2) or rank >= world) return error.BadRank;
        // refused before anything loads: a bad TF_FLASHNEXT_CHUNK leaves no module or buffer behind
        const busy = try chunkRows();
        const chunk = try chunks.soloRows(busy, false);
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.gpa = gpa;
        e.io = io;
        e.driver = driver;
        e.stream = stream;
        e.n_layers = 0;
        e.collective = null;
        e.head_fp8 = null;
        e.layer_clock = null;
        e.probe = null;
        e.image_factory = null;
        e.round_graph = .{};
        e.graphs = .{};
        errdefer for (e.layers[0..e.n_layers]) |*l| l.free(gpa);
        e.model_dir = try gpa.dupe(u8, model_dir);
        errdefer gpa.free(e.model_dir);
        e.store = try Store.open(gpa, io, e.model_dir);
        errdefer e.store.deinit();
        try e.store.detectNorms();
        const weight = try e.store.tensor(embed.weight_name);
        if (weight.dtype == .bf16) {
            e.table = try embed.Table.uploadDense(driver, weight);
        } else {
            const scales = try e.store.tensor(embed.scales_name);
            const biases = try e.store.tensor(embed.biases_name);
            e.table = try embed.Table.upload(driver, weight, scales, biases);
        }
        errdefer e.table.deinit();
        e.eos = try ple.eosOf(gpa, io, e.model_dir);
        e.mixer = try loadHc(gpa, driver, &e.store, "language_model.model.hyper_connection_mixer", false);
        errdefer e.mixer.free();
        const head_a4_dir: ?[]const u8 = if (std.c.getenv("TF_FLASHNEXT_LMHEAD_AFFINE4")) |p| blk: {
            const s = std.mem.span(p);
            break :blk if (s.len > 0) s else null;
        } else null;
        if (head_a4_dir) |a4_dir| {
            if (try @import("cuda_head.zig").enabled()) return error.BadHeadSharding;
            const w_path = try std.fs.path.join(gpa, &.{ a4_dir, "words.u32" });
            defer gpa.free(w_path);
            const s_path = try std.fs.path.join(gpa, &.{ a4_dir, "scales.bf16" });
            defer gpa.free(s_path);
            const b_path = try std.fs.path.join(gpa, &.{ a4_dir, "biases.bf16" });
            defer gpa.free(b_path);
            const w_bytes = vocab * (dims / 8) * 4;
            const g_bytes = vocab * (dims / 32) * 2;
            const hw = try std.Io.Dir.cwd().readFileAlloc(io, w_path, gpa, .limited(w_bytes + 1));
            defer gpa.free(hw);
            const hs = try std.Io.Dir.cwd().readFileAlloc(io, s_path, gpa, .limited(g_bytes + 1));
            defer gpa.free(hs);
            const hb = try std.Io.Dir.cwd().readFileAlloc(io, b_path, gpa, .limited(g_bytes + 1));
            defer gpa.free(hb);
            if (hw.len != w_bytes or hs.len != g_bytes or hb.len != g_bytes) return error.UnexpectedTensor;
            e.head_q = try uploadQ4(gpa, driver, hw, hs, hb, vocab, dims / 8);
            std.log.info("flashnext: lm_head affine4 armed from {s}: {d} MiB codes", .{ a4_dir, w_bytes >> 20 });
        } else {
            const head_tensor = try e.store.tensor("language_model.lm_head.weight");
            if (head_tensor.dtype == .bf16) {
                if (!head_tensor.is(.bf16, &.{ vocab, dims })) return error.UnexpectedTensor;
                e.head_q = try @import("cuda_projection.zig").dense(gpa, driver, if (try @import("cuda_head.zig").enabled()) try @import("cuda_head.zig").shard(head_tensor, world, rank) else head_tensor);
            } else {
                if (try @import("cuda_head.zig").enabled()) return error.BadHeadSharding;
                var buf: [80]u8 = undefined;
                const head_w = try join3(gpa, &e.store, &buf, "language_model.lm_head", "");
                defer gpa.free(head_w.w);
                defer gpa.free(head_w.s);
                defer gpa.free(head_w.b);
                if (head_w.w.len != vocab * (dims / 8) * 4) return error.UnexpectedTensor;
                e.head_q = try uploadQ4(gpa, driver, head_w.w, head_w.s, head_w.b, vocab, dims / 8);
            }
        }
        errdefer e.head_q.free();
        // TF_FLASHNEXT_LMHEAD_FP8=<dir>: rank through an FP8 copy of this same table and rescore the
        // top-64 from its rows. Resolved here, while the store's maps are still open, and refused on
        // a sharded head: the artifact is the whole vocabulary and the rescore gathers out of the
        // whole tiled table, so half a head would be read at the wrong stride.
        if (@import("cuda_head_fp8.zig").dirFromEnv()) |dir| {
            if (world != 1 or e.head_q.n != vocab or e.head_q.native == null) {
                std.log.err("flashnext: TF_FLASHNEXT_LMHEAD_FP8 needs one rank holding the whole bf16 head (world {d}, {d} rows of {d}, bf16 {s}); refusing", .{
                    world, e.head_q.n, vocab, if (e.head_q.native == null) "no" else "yes",
                });
                return error.HeadFp8WholeHeadRequired;
            }
            e.head_fp8 = try @import("cuda_head_fp8.zig").Head.load(gpa, io, driver, dir, vocab, dims);
        }
        errdefer if (e.head_fp8) |h| h.deinit();
        var pack_mod = try cuda.Module.load(driver, cuda.kernels.experts_pack);
        defer pack_mod.unload();
        const pack_fn = try pack_mod.function(weights.pack_symbol);
        e.pockets = .{};
        errdefer e.pockets.deinit();
        const rows = try gpa.alloc(f32, 3 * fb.max_pocket * dims);
        defer gpa.free(rows);
        var learned: usize = 0;
        for (0..layers_n) |i| {
            const cap = fb.max_pocket * dims;
            var pk: load.Pocket = .{ .gate = rows[0..cap], .up = rows[cap..][0..cap], .down = rows[2 * cap ..][0..cap] };
            e.layers[i] = try load.loadLayerRank(gpa, driver, stream, &e.store, pack_fn, i, world, rank, &pk);
            e.n_layers += 1;
            std.log.info("flashnext: rank {d}/{d} loaded layer {d}/{d}", .{ rank + 1, world, i + 1, layers_n });
            if (pk.n == 0) continue;
            const used = pocket.usedOf(pk.up, pk.n);
            try e.pockets.set(driver, stream, i, pk.gate[0 .. pk.n * dims], pk.up[0 .. pk.n * dims], pk.down[0 .. pk.n * dims], used);
            learned += used;
        }
        e.heads = e.layers[0].heads;
        for (e.layers[0..e.n_layers]) |*l| if (!l.heads.eql(e.heads)) return error.UnexpectedTensor;
        if (learned > 0) std.log.info("flashnext: the folder's Living Weights pockets hold {d} learned neurons beside the shared experts", .{learned});
        e.store.loaded(); // every layer is on the device: no pinned staging, borrowed plane or open shard while serving
        e.ngram = try ple.Ngram.init(gpa, io, e.model_dir, no_ple);
        if (no_ple) std.log.info("flashnext: --no-ple: the n-gram table is detached; layer 1's block runs on zeros", .{});
        errdefer e.ngram.deinit();
        e.batch_k = try batch.Kernels.load(driver);
        e.batch_s = null;
        e.scores = null;
        e.chunk = chunk;
        e.busy_chunk = busy;
        // TF_FLASHNEXT_LAYER_TIME/_DUMP: the pass's event pool, made once here rather than on the pass's path
        if (layer_time.wanted()) e.layer_clock = try layer_time.Clock.init(gpa, io, driver, layers_n);
        // TF_FLASHNEXT_EXPERT_DUMP / _HIDDEN_DUMP: the routing and hidden captures, made once here so a
        // pass only branches on a null `Pass.probe`; a full disk fails boot, not a reply.
        if (Probe.wanted()) e.probe = try Probe.Probes.init(gpa, io, driver, stream.*, chunk, layers_n, dims, slots, experts_n);
        return e;
    }

    pub fn deinit(e: *Engine) void {
        if (e.probe) |*p| p.deinit();
        if (e.layer_clock) |*c| c.deinit();
        e.round_graph.clear();
        e.graphs.clear(e.gpa);
        e.pockets.deinit();
        if (e.batch_s) |*bs| bs.free(e.gpa);
        if (e.scores) |*b| b.free();
        e.batch_k.deinit();
        e.ngram.deinit();
        for (e.layers[0..e.n_layers]) |*l| l.free(e.gpa);
        e.head_q.free();
        if (e.head_fp8) |h| h.deinit();
        e.mixer.free();
        e.table.deinit();
        e.store.deinit();
        e.gpa.free(e.model_dir);
        e.gpa.destroy(e);
    }

    /// Layer `layer`'s pocket for every pass: gate rows, up rows and outputs fp32 [n, dims], the first `used` live.
    pub fn setPocket(e: *Engine, layer: usize, gate: []const f32, up: []const f32, down: []const f32, used: usize) !void {
        try e.pockets.set(e.driver, e.stream, layer, gate, up, down, used);
    }

    /// Layer `layer`'s pocket into gate, up and down ([n, dims] each); the neurons in use (0: none).
    pub fn pocketRead(e: *Engine, layer: usize, gate: []f32, up: []f32, down: []f32) !usize {
        return e.pockets.read(e.stream, layer, gate, up, down);
    }

    /// Layer `layer`'s pocket as the kernels take it, or null with no neuron in use.
    pub fn pocketOf(e: *const Engine, layer: usize) ?fb.Ops.Pocket {
        return e.pockets.of(layer, if (e.batch_s) |bs| bs.pocket_act else 0);
    }

    /// The pocket's kernels on the engine's stream (loaded with the first pocket).
    pub fn pocketOps(e: *const Engine) ?fb.Ops {
        return if (e.pockets.k) |*k| .{ .k = k, .s = e.stream.* } else null;
    }

    /// Every pass's adds to the MoE outputs: each taught layer's pocket behind its shared gate.
    fn servePocket(ctx: *anyopaque, layer: usize, x: u64, ids: u64, wts: u64, out: u64, rows: usize) anyerror!void {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        var pk = e.pocketOf(layer) orelse return;
        pk.scale = e.taught_rows;
        try e.pocketOps().?.pocketRows(pk, .{ .x = x, .ids = ids, .wts = wts }, out, true, rows, dims, slots - 1);
    }

    /// The resident weights a pass reads, with the taught layers' pockets.
    pub fn model(e: *Engine) batch.Model {
        const m = e.pockets.mask();
        return .{ .table_w = e.table.w.ptr, .table_s = e.table.s.ptr, .table_b = e.table.b.ptr, .table_dense = e.table.dense, .collective = e.collective, .layers = e.layers[0..e.n_layers], .mixer = e.mixer, .head = e.head_q, .head_fp8 = e.head_fp8, .ngram = &e.ngram, .pocket = if (m != 0) .{ .ctx = e, .add = servePocket, .layers = m } else null };
    }

    /// The weights a pass of streams that read the model as shipped reads (untaught): the pockets left out.
    pub fn shipped(e: *Engine) batch.Model {
        var m = e.model();
        m.pocket = null;
        return m;
    }

    /// A fresh cache. `cap` is how many tokens it can hold, prompt plus generated.
    pub fn newSeq(e: *Engine, cap: usize) !Seq {
        if (cap == 0 or cap > max_tokens) return error.UnexpectedTensor;
        const test_pages = try pages.pageTest();
        return e.newSeqOn(cap, if (test_pages > 0) try pages.testPages(e.gpa, e.driver, e.stream.*, cap, test_pages) else null);
    }

    /// A fresh cache whose attention caches are `given` pages (owned by the cache from here), else contiguous.
    pub fn newSeqOn(e: *Engine, cap: usize, given: ?pages.Paged) !Seq {
        var paged = given;
        errdefer if (paged) |*p| p.deinit(e.gpa);
        e.round_graph.clear();
        if (cap == 0 or cap > max_tokens) return error.UnexpectedTensor;
        _ = try seqBytesPagedOf(cap, if (paged) |p| p.tokens else 0, e.heads, e.kv8);
        var seq: Seq = .{
            .gen = @import("cuda_window_graph.zig").nextGen(),
            .stream = e.stream.*,
            .heads = e.heads,
            .kv8 = e.kv8,
            .paged = paged,
            .conv = &.{},
            .state = &.{},
            .kc = &.{},
            .vc = &.{},
            .ikc = &.{},
            .pooled = &.{},
            .tail = .{ .d = e.driver, .ptr = 0, .len = 0 },
            .history = .{ e.eos, e.eos },
            .fed = 0,
            .logits = &.{},
            .cap = cap,
        };
        paged = null; // seq owns the pages from here
        // One rollback owns every published array, and drains before releasing any destination.
        errdefer seq.deinit(e.gpa);
        seq.logits = try e.gpa.alloc(u8, vocab * 2);
        seq.conv = try zeros(e.gpa, e.driver, e.stream.*, linear_n, sizes.convBytes(e.heads));
        seq.state = try zeros(e.gpa, e.driver, e.stream.*, linear_n, sizes.stateBytes(e.heads));
        seq.kc = if (seq.paged) |*p| try p.views(e.gpa, e.driver, .key) else try zeros(e.gpa, e.driver, e.stream.*, attn_n, sizes.kvKeyBytes(cap, e.heads, e.kv8));
        seq.vc = if (seq.paged) |*p| try p.views(e.gpa, e.driver, .value) else try zeros(e.gpa, e.driver, e.stream.*, attn_n, sizes.kvValueBytes(cap, e.heads, e.kv8));
        seq.ikc = if (seq.paged) |*p| try p.views(e.gpa, e.driver, .index) else try zeros(e.gpa, e.driver, e.stream.*, attn_n, sizes.indexBytes(cap));
        seq.pooled = if (seq.paged) |*p| try p.views(e.gpa, e.driver, .pooled) else try zeros(e.gpa, e.driver, e.stream.*, attn_n, pooledBytes(cap));
        seq.tail = try cuda.DeviceBuffer.alloc(e.driver, ple_tail_n * wide * 2);
        try seq.tail.fill8(0, e.stream.handle);
        return seq;
    }

    /// A pool lane's cache made fresh for its next stream: zero states and tail, nothing fed, `cap` rows.
    pub fn clearSeq(e: *Engine, s: *Seq, cap: usize) !void {
        e.round_graph.clear();
        for (s.conv) |b| try b.fill8(0, e.stream.handle);
        for (s.state) |b| try b.fill8(0, e.stream.handle);
        try s.tail.fill8(0, e.stream.handle);
        s.history = .{ e.eos, e.eos };
        s.fed = 0;
        s.cap = cap;
        s.untaught = false;
    }

    /// Run `ids` on from `seq.fed` and leave the next token's scores in `seq.logits`.
    pub fn predict(e: *Engine, comptime Tri: type, tri: Tri, seq: *Seq, ids: []const u32) !void {
        return e.forward(Tri, tri, seq, ids, .{});
    }

    pub fn complete(e: *Engine) !void {
        if (e.collective) |c| return c.finish(e.stream.*);
        try e.stream.synchronize();
    }

    /// Block scores for a `cap`-token sequence's chunks of up to `rows` rows, reallocated only to grow.
    pub fn reserveScores(e: *Engine, cap: usize, rows: usize) !u64 {
        const need = batch.scoreBytes(cap, rows);
        if (e.scores) |*b| {
            if (b.len >= need) return b.ptr;
            try e.complete();
            e.round_graph.clear();
            e.graphs.clear(e.gpa);
            b.free();
            e.scores = null;
        }
        e.scores = try cuda.DeviceBuffer.alloc(e.driver, need);
        return e.scores.?.ptr;
    }

    /// The pass's rows as admitted: the scratch's own capacity, so a caller can price its requests without growing it.
    pub fn admittedRows(e: *Engine) usize {
        return if (e.batch_s) |*bs| bs.cap else 0;
    }

    /// Scratch for chunks of `rows` rows, reallocated only to grow.
    pub fn reserve(e: *Engine, rows: usize) !*batch.Scratch {
        if (e.batch_s) |*bs| {
            if (bs.cap >= rows) return bs;
            try e.complete();
            e.round_graph.clear();
            e.graphs.clear(e.gpa);
            bs.free(e.gpa);
            e.batch_s = null;
        }
        // head_local: the draft head's lanes on one GPU, a pass's rows split; native_part only where the lane reduces
        const parts = @import("cuda_batch_state.zig");
        const z: parts.Sizes = .{ .head_rows = if (e.collective != null) @max(rows, parts.head_rows_one) else parts.head_rows_one, .lane_reduce = !e.batch_k.native_lane.clusters };
        e.batch_s = try batch.Scratch.alloc(e.gpa, e.driver, e.stream.*, rows, z);
        e.batch_s.?.qsa = e.qsa;
        return &e.batch_s.?;
    }

    /// The batched pass over `ids` from `seq.fed` in chunks of at most `chunk` rows; a window's hooks take one chunk.
    pub fn forward(e: *Engine, comptime Tri: type, tri: Tri, seq: *Seq, ids: []const u32, hooks: batch.Hooks) !void {
        if (ids.len == 0 or seq.fed + ids.len > seq.cap) return error.UnexpectedTensor;
        if ((hooks.keep != null or hooks.logits == .all) and ids.len > e.chunk) return error.UnexpectedTensor;
        const s = try e.reserve(@min(ids.len, e.chunk));
        const scores = try e.reserveScores(seq.cap, s.cap);
        // TF_FLASHNEXT_TAP_DUMP: one prompt pass records its tap ring to disk (research only, and the
        // only caller of the ring until a drafter is attached). The window graph is skipped for it,
        // because a capture flushes from this function.
        var capture: ?tapdump.Active = null;
        defer if (capture) |*c| c.deinit(e.gpa);
        if (tapdump.dirFromEnv()) |dir| {
            if (hooks.n_taps == 0) capture = try tapdump.begin(e.gpa, e.driver, dir, ids, s.cap);
        }
        const hk = if (capture) |*c| c.hooks() else hooks;
        var p: batch.Pass(Tri) = .{
            .gpa = e.gpa,
            .io = e.io,
            .stream = e.stream.*,
            .tri = tri,
            .k = &e.batch_k,
            .s = s,
            .m = if (seq.untaught) e.shipped() else e.model(),
            .seq = seq.view(scores),
            .hooks = hk,
            .clock = if (e.layer_clock) |*c| c else null,
            .probe = if (e.probe) |*p| p else null,
        };
        if (capture == null) {
            // TF_FLASHNEXT_LAYER_TIME records events on the pass's own stream, which a capture cannot hold
            // (a record becomes a graph node, the pass's one synchronise is illegal inside it): refused
            // here, before the capture begins, so a refusal never leaves window graphs switched off behind it.
            if (e.layer_clock != null and @import("cuda_prompt_windows.zig").captures(e, &p, seq, ids, hk)) {
                std.debug.print("layer_time: this prompt pass would be captured (TF_FLASHNEXT_WINDOW_GRAPH=1); set TF_FLASHNEXT_WINDOW_GRAPH=0 to profile it\n", .{});
                return error.LayerTimeInGraph;
            }
            if (try @import("cuda_prompt_windows.zig").forwardGraph(e, Tri, &p, seq, ids, hk)) return;
        }
        var at: usize = 0;
        while (at < ids.len) {
            const n = @min(s.cap, ids.len - at);
            const last = at + n == ids.len;
            e.ngram.warmAhead(ids, at + n, @min(ids.len, at + n + s.cap));
            p.hooks.logits = if (last) hooks.logits else .none;
            p.hooks.streams = if (hooks.streams != 0) hooks.streams + at * wide * 2 else 0;
            try p.chunk(ids[at..][0..n], seq.fed + at, if (last and hooks.logits != .none and hooks.host_logits) seq.logits else null);
            at += n;
        }
        if (hooks.logits == .none) try e.complete();
        if (capture) |*c| {
            try e.complete();
            try tapdump.flush(c, e.gpa, e.io, e.driver, c.dir);
            // TF_FLASHNEXT_DRAFT_CHECK=1: score the drafter on the ring this pass produced, in the
            // engine's log. Inert unless the variable says 1; it drafts for no reply and holds no
            // cache, and a refusal is a named error rather than a silent skip.
            if (draftcheck.enabled()) {
                // The capture's ids are the pass's own tokens, which the check reads as positions
                // 0..n-1; that is only true of a fresh pass, and a scored walk over the wrong
                // positions would look plausible and be meaningless.
                if (seq.fed != 0) return error.DraftCheckNotAFreshPass;
                const dir = draftcheck.dirFromEnv() orelse return error.DraftCheckNoDrafterDir;
                // The drafter reads the target's own two tensors, as this engine loaded them: the
                // dense embedding table and the head's bf16 tiles (cuda_draft2_check.zig detiles them).
                try draftcheck.run(e.gpa, e.io, e.driver, e.stream.*, dir, .{
                    .embed = if (e.table.dense) e.table.w.ptr else 0,
                    .embed_rows = if (e.table.dense) e.table.rows else 0,
                    .head = e.head_q.w.ptr,
                    .head_rows = e.head_q.n,
                    .head_cols = e.head_q.k,
                    .head_bf16 = e.head_q.native != null,
                }, .{ .ring = c.host, .rows = c.rows, .ids = c.ids, .dir = c.dir }, draftcheck.roundsFromEnv());
            }
        }
        seq.fed += ids.len;
    }
    /// A stream's window in a shared pass and the pass over several (cuda_prompt_windows.zig).
    pub const Window = @import("cuda_prompt_windows.zig").Window;
    pub const windows = @import("cuda_prompt_windows.zig").windows;

    /// One decode round: each of `seqs` takes its token of `ids` in one batched pass; scores as if alone.
    /// One decode round over `seqs`. `hk` carries a drafter's tap hooks, and a shared round may use them
    /// only when every sequence in the pass has its own destination (`hk.tap_lanes`, one entry a lane):
    /// with a single `tap_ring` the pass would write every lane's rows into one stream's ring, which
    /// `Pass.tapRingWrite` refuses (`error.TapRingSharedRound`).
    pub fn round(e: *Engine, comptime Tri: type, tri: Tri, seqs: []const *Seq, ids: []const u32, out: u64, hk: batch.Hooks) !void {
        const tap = if (seqs.len == 1 or hk.n_tap_lanes == seqs.len) hk else batch.Hooks{};
        if (seqs.len == 0 or seqs.len != ids.len) return error.UnexpectedTensor;
        var cap: usize = 0;
        for (seqs) |q| {
            if (q.fed + 1 > q.cap) return error.UnexpectedTensor;
            cap = @max(cap, q.cap);
        }
        const rows = try e.gpa.alloc(batch.Lane, seqs.len);
        defer e.gpa.free(rows);
        const s = try e.reserve(seqs.len);
        // each row's attention runs alone on the block scores
        const scores = try e.reserveScores(cap, 1);
        for (rows, seqs) |*l, q| l.* = .{ .seq = q.view(scores), .pos = q.fed };
        // an untaught stream's row reads no pocket: a round of them alone leaves it out, a mixed one scales it by 0
        const untaught = try e.gpa.alloc(bool, seqs.len);
        defer e.gpa.free(untaught);
        const scales = try e.gpa.alloc(f32, seqs.len);
        defer e.gpa.free(scales);
        for (untaught, seqs) |*u, q| u.* = q.untaught;
        const reads = pocket.reads(untaught, scales);
        defer e.taught_rows = 0;
        if (reads == .some and e.pockets.mask() != 0) e.taught_rows = try e.pockets.rowScales(e.driver, e.stream, scales);
        var p: batch.Pass(Tri) = .{
            .gpa = e.gpa,
            .io = e.io,
            .stream = e.stream.*,
            .tri = tri,
            .k = &e.batch_k,
            .s = s,
            .m = if (reads == .none) e.shipped() else e.model(),
            .seq = rows[0].seq,
            .lanes = rows,
            .hooks = .{
                .logits = .all,
                .logits_out = out,
                .taps = tap.taps,
                .n_taps = tap.n_taps,
                .tap_ring = tap.tap_ring,
                .tap_rows = tap.tap_rows,
                .tap_source = tap.tap_source,
                .tap_lanes = tap.tap_lanes,
                .n_tap_lanes = tap.n_tap_lanes,
            },
            .clock = if (e.layer_clock) |*c| c else null,
            .probe = if (e.probe) |*p| p else null,
        };
        const has_media = for (seqs) |q| {
            if (q.media != null) break true;
        } else false;
        // TF_FLASHNEXT_LAYER_TIME is single-rank: a ranked round runs the collective's verify, not this loop
        if (e.layer_clock != null and e.collective != null) {
            std.debug.print("layer_time: a ranked (TP) round runs the collective's own verify; this profiler is single-rank\n", .{});
            return error.LayerTimeRanked;
        }
        // a recorded round bakes the ring into the graph and its key names none of the tap hook, so a
        // tapped round runs unrecorded — the same rule `window_graph.captures()` applies to a window
        if (e.collective != null and round_graph.enabled() and tap.n_taps == 0 and !has_media and e.layers[0].dense_cut == null) {
            const key = try round_graph.Key.init(seqs, s.ids, scores, out);
            try e.round_graph.run(key, &p, ids);
        } else try p.chunk(ids, 0, null);
        try e.complete();
        const d = e.stream.d;
        for (seqs, 0..) |q, r| {
            try cuda.memory.download(d, out + r * vocab * 2, std.mem.sliceAsBytes(q.logits)[0 .. vocab * 2]);
            q.fed += 1;
        }
    }
};

/// One stream's caches. `fed` tokens have already gone through the model.
pub const Seq = struct {
    /// The owning compute stream; synthetic non-device fixtures may leave it absent.
    stream: ?cuda.Stream = null,
    media: ?@import("cuda_media.zig").State = null,
    rank_id: u64 = 0,
    gen: u64 = 0, // its graphs' keys (cuda_window_graph.nextGen): unique among the engine's sequences
    /// The heads its DeltaNet states and KV caches hold (its engine's), which a snapshot's save and restore read.
    heads: Heads = .full,
    /// The cache's precision its KV rows are laid out at (its engine's): a snapshot of the other precision cannot land.
    kv8: bool = false,
    conv: []cuda.DeviceBuffer,
    state: []cuda.DeviceBuffer,
    kc: []cuda.DeviceBuffer,
    vc: []cuda.DeviceBuffer,
    ikc: []cuda.DeviceBuffer,
    pooled: []cuda.DeviceBuffer,
    /// kc, vc, ikc and pooled as borrowed views of page 0 of these pages (null: each its own contiguous buffer).
    paged: ?pages.Paged = null,
    tail: cuda.DeviceBuffer,
    history: [2]i64,
    fed: usize,
    logits: []u8,
    cap: usize,
    /// The model as shipped: no learned neuron acts on its rows (a lesson writer's and its judge's reads).
    untaught: bool = false,

    /// The caches a batched pass reads and leaves; `scores` the engine's block scores (Engine.reserveScores).
    pub fn view(s: *Seq, scores: u64) batch.SeqState {
        return .{ .gen = s.gen, .media = if (s.media) |*m| m.view() else null, .conv = s.conv, .state = s.state, .kc = s.kc, .vc = s.vc, .ikc = s.ikc, .pooled = s.pooled, .tail = s.tail, .history = &s.history, .cap = s.cap, .scores = scores, .pg = s.pg(), .kv8 = s.kv8 };
    }

    /// The attention kernels' page argument (zero: contiguous caches).
    pub fn pg(s: *const Seq) @import("cuda_glue.zig").Pg {
        return if (s.paged) |*p| p.pg() else .{};
    }

    pub fn deinit(s: *Seq, gpa: std.mem.Allocator) void {
        if (s.stream) |stream| cuda.completion.drain(stream.d, stream, "Flash Next sequence work did not drain before release");
        if (s.media) |*m| m.deinit();
        freeBufs(s.conv);
        freeBufs(s.state);
        freeBufs(s.kc);
        freeBufs(s.vc);
        freeBufs(s.ikc);
        freeBufs(s.pooled);
        gpa.free(s.conv);
        gpa.free(s.state);
        gpa.free(s.kc);
        gpa.free(s.vc);
        gpa.free(s.ikc);
        gpa.free(s.pooled);
        if (s.paged) |*p| p.deinit(gpa);
        if (s.tail.ptr != 0) s.tail.free();
        gpa.free(s.logits);
    }
};

fn freeBufs(bs: []cuda.DeviceBuffer) void {
    for (bs) |*b| b.free();
}

test "linear layers skip every fourth index and attention starts at 3" {
    try std.testing.expect(linearLayer(0));
    try std.testing.expect(!linearLayer(3));
    try std.testing.expect(!linearLayer(47));
    try std.testing.expectEqual(@as(usize, 0), linearIndex(0));
    try std.testing.expectEqual(@as(usize, 2), linearIndex(2));
    try std.testing.expectEqual(@as(usize, 35), linearIndex(46));
    try std.testing.expectEqual(@as(usize, 0), attnIndex(3));
    try std.testing.expectEqual(@as(usize, 11), attnIndex(47));
}

test "a failed fill frees the buffer it was filling and every one before it" {
    const Fake = struct {
        live: *usize,
        pub fn free(b: *@This()) void {
            b.live.* -= 1;
        }
    };
    const Src = struct {
        live: *usize,
        fills: *usize,
        fail_at: usize,
        fn make(s: @This()) !Fake {
            s.live.* += 1;
            return .{ .live = s.live };
        }
        fn fill(s: @This(), _: *Fake) !void {
            s.fills.* += 1;
            if (s.fills.* == s.fail_at) return error.FillFailed;
        }
    };
    for ([_]usize{ 1, 2, 4 }) |fail_at| {
        var live: usize = 0;
        var fills: usize = 0;
        try std.testing.expectError(error.FillFailed, made(Fake, std.testing.allocator, 4, Src{ .live = &live, .fills = &fills, .fail_at = fail_at }));
        try std.testing.expectEqual(@as(usize, 0), live);
    }
    var live: usize = 0;
    var fills: usize = 0;
    const all = try made(Fake, std.testing.allocator, 3, Src{ .live = &live, .fills = &fills, .fail_at = 0 });
    defer std.testing.allocator.free(all);
    try std.testing.expectEqual(@as(usize, 3), live);
}

pub const parseChunk = chunks.parseChunk;
pub const chunkRows = chunks.chunkRows;

test {
    _ = @import("cuda_sequence_completion_test.zig");
    _ = chunks;
    _ = sizes;
}
