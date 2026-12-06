//! Family startup kept separate from the request lifecycle.
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const ranks = @import("cuda_rank_engine.zig");
const config = @import("cuda_config.zig");
const wt = @import("cuda_prompt_wt.zig");
/// The parsed `config.json`, whose geometry `cuda_heads.admit` holds against the comptime constant set.
const family = @import("config.zig");
const heads = @import("cuda_heads.zig");
const Glue = @import("cuda_glue.zig").Glue;
const images = @import("cuda_images.zig");
pub fn open(comptime F: type, gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, captured: ?[]const u8, o: F.Options) !F.Loaded {
    try @import("env_validate.zig").startup();
    if (o.vision) |v| try @import("qwen_vision").media.checkLimits(v);
    var load_cache = @import("core").checkpoint.cache.Load.begin(io, o.tp > 1);
    defer load_cache.deinit();
    const Cuda = F.Cuda;
    const round_streams = 32;

    if (o.context > prompt.max_tokens) return error.ContextOverWindow;
    if (o.segments != 1) return error.UnsupportedOption;
    if (o.tp != 1 and o.tp != 2) return error.FlashNextRanksOverTwo;
    if (o.rank >= o.tp) return error.BadRank;
    // refused before the stream, the glue or a captured set loads: the largest pass, wider at --parallel 1 on one rank
    const chunk = try @import("cuda_chunk.zig").soloRows(try prompt.chunkRows(), o.one_stream and o.tp == 1);
    _ = try @import("cuda_modelopt_threads.zig").configured(); // TF_FLASHNEXT_LOAD_THREADS, refused before any load
    const mode = try config.mode(gpa, io, dir);
    // the checkpoint's geometry against the comptime constant set: another shape declines here, naming the field,
    // before a stream or a buffer exists (cuda_config's table is built from the same constants, so it never
    // disagrees with them). QSA's selection width is not a shape: --indexer-top-k or the checkpoint's
    // indexer_budget picks it, bounded by the build's ceiling and the compress ratio.
    const qsa: wt.Qsa = blk: {
        var cfg = try family.Config.read(gpa, io, dir);
        defer cfg.deinit();
        try heads.admit(&cfg);
        const budget: usize = if (o.indexer_top_k) |b| b else cfg.index_budget;
        break :blk wt.Qsa.fromBudget(budget) catch |err| {
            std.log.err("flashnext: indexer top-k {d} tokens is not served: a multiple of {d} up to {d}", .{ budget, wt.index_ratio, wt.index_top_max * wt.index_ratio });
            return err;
        };
    };
    std.log.info("flashnext: QSA selects {d} blocks ({d} tokens) a row", .{ qsa.top, qsa.top * wt.index_ratio });
    if (o.tp != 1 and mode != .modelopt) return error.FlashNextRanksNeedModelopt;
    if (o.tp != 1 and captured != null) return error.FlashNextRanksOnCapturedGlue;
    // the decode graph captures each layer's collectives; the dense split adds its own until a later stage qualifies it
    if (@import("cuda_round_graph.zig").enabled() and try @import("cuda_dense_split.zig").appliesDir(gpa, io, dir, o.tp)) return error.DecodeGraphWithDenseSplit;
    if (o.slide and (mode != .affine or o.tp != 1)) return error.UnsupportedLearningFormat;
    if (o.slide and captured != null) return error.TrainingOnCapturedGlue;
    const page_tokens = try @import("cuda_kv_lanes.zig").paging();
    if (page_tokens > 0 and (o.tp != 1 or o.slide or captured != null)) return error.FlashNextPagesUnsupported;
    // --kv-cache fp8: the cache's rows are fp8, which the paged, learned and captured paths do not lay out yet (images
    // do: fn_attn_prep_media_kv8 quantizes their keys and values into the same rows)
    if (o.kv8 and page_tokens > 0) return error.FlashNextKv8PagesUnsupported;
    if (o.kv8 and captured != null) return error.FlashNextKv8CapturedGlue;
    if (o.kv8 and o.slide) return error.FlashNextKv8LearningUnsupported;
    if (o.kv8 and o.tp > 1) return error.FlashNextKv8RanksUnsupported;
    // pending DeltaNet rows run on one GPU only: TF_FLASHNEXT_KEEP_LATE=1 with tensor parallel is refused
    const Draft = @import("cuda_mtp_draft.zig").Draft;
    const late_fits = o.tp == 1;
    if (Draft.lateWanted() == true and !late_fits) return error.FlashNextKeepLateUnsupported;
    Draft.late_on = (Draft.lateWanted() orelse true) and late_fits;
    const driver: *cuda.Driver = @constCast(ctx.d);
    const own = try gpa.create(Cuda);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .context = o.context, .engine = undefined, .glue = undefined, .stream = undefined, .logits = undefined };
    // fixed-size lane buffers reused across streams (cuda_lane_parts.zig; TF_FLASHNEXT_LANE_PARTS=0: allocate each)
    own.parts.on = try @import("sys").environment.read(bool, "TF_FLASHNEXT_LANE_PARTS", true);
    own.stream = try cuda.Stream.init(driver, true);
    errdefer own.stream.deinit();
    own.glue = try Glue.load(driver);
    errdefer own.glue.deinit();
    // the attention launches pick the fp8, k8v4, k16v8, or bf16 cache entries from this, once, here
    heads.kv4v_active = o.kv4v;
    heads.kv16k_active = o.kv16k;
    own.glue.kv8 = o.kv8;
    own.glue.kv4v = o.kv4v;
    own.glue.kv16k = o.kv16k;
    own.glue.qsa = qsa;
    // a captured set replaces our glue, for comparison, when it holds every entry point this engine launches
    if (captured) |kernels| own.set = try F.comparison(gpa, io, driver, ctx, kernels, o.drafts);
    errdefer if (own.set) |*x| x.deinit();
    if (o.tp == 2) {
        var id = try ranks.identity(gpa, io, dir, o.context, chunk);
        id.mtp = @intFromBool(o.drafts);
        if (o.vision) |v| {
            try @import("qwen_vision").media.checkLimits(v);
            id.image_tokens = v.image_tokens;
            id.max_images = v.max_images;
        }
        own.ranks = try ranks.Session.init(gpa, io, o.master orelse "127.0.0.1", o.master_port, o.rank, id, ranks.linkWait());
    }
    errdefer if (own.ranks) |r| {
        r.poison();
        r.deinit();
    };
    // --profile-log: the per-layer event clock records every pass and appends one JSON line a pass.
    @import("cuda_layer_time.zig").log_file = o.profile_log;
    own.engine = try prompt.Engine.initRank(gpa, io, driver, &own.stream, dir, o.tp, o.rank, o.no_ple);
    own.engine.chunk = chunk;
    // --kv-cache fp8: every stream's caches and the head's are fp8 rows from here (cuda_seq_bytes.zig prices them)
    own.engine.kv8 = o.kv8;
    own.engine.qsa = qsa;
    if (own.ranks) |r| {
        r.engine = own.engine;
        own.engine.collective = &r.collective;
        r.benchmark_group = try @import("core").benchmark_group.cuda(gpa, io, ctx, &r.collective, own.stream);
    }
    errdefer own.engine.deinit();
    const e = own.engine;
    if (e.chunk != e.busy_chunk) std.log.info("flashnext: prompt passes of {d} rows, {d} while another stream decodes", .{ e.chunk, e.busy_chunk });
    if (o.vision) |limits| {
        if (own.set != null) return error.VisionCapturedSetUnsupported;
        own.vision = try images.Vision.load(gpa, io, driver, own.stream, dir, limits, o.rank, own.glue.f.prep_media, own.glue.f.pool_media, own.glue.f.prep_media_paged, own.glue.f.pool_media_paged);
        own.engine.image_factory = own.vision;
        // --kv-cache fp8/k8v4/k16v8: the media prep quantizes its keys and values into the selected cache rows
        if (o.kv8) own.vision.?.prep8 = if (o.kv16k) own.glue.f.prep_media_k16v8 else if (o.kv4v) own.glue.f.prep_media_k8v4 else own.glue.f.prep_media_kv8;
    }
    errdefer if (own.vision) |v| v.deinit();
    // the pass's scratch for a full chunk, once for the engine (every prompt, window, round and head pass)
    _ = try own.engine.reserve(@max(@min(o.context, own.engine.chunk), if (o.slide) @as(usize, @import("cuda_train.zig").pack_rows) else 0));
    // the MTP head unless --no-drafts (TF_FLASHNEXT_DRAFTS and _CONFIDENCE: the chain's rule, 6 and -0.4)
    if (o.drafts and (o.tp == 1 or o.rank == 0)) {
        own.head = try mtp.Head.init(gpa, io, driver, &own.stream, dir);
        const drafts = try @import("sys").environment.read(usize, "TF_FLASHNEXT_DRAFTS", mtp.default_depth);
        own.depth = @max(1, @min(mtp.max_chain, drafts));
        const greedy = try @import("sys").environment.read(usize, "TF_FLASHNEXT_DRAFTS_GREEDY", mtp.default_depth_greedy);
        own.depth_greedy = @max(1, @min(mtp.max_chain, greedy));
        own.confidence = try @import("sys").environment.read(f64, "TF_FLASHNEXT_CONFIDENCE", mtp.default_confidence);
        // TF_FLASHNEXT_ADAPTIVE_DEPTH: each lane's round width follows how many of its drafts landed.
        // Close in effect to --mtp-confidence below it: the confidence stop already narrows most rounds, so
        // this governor mostly re-derives that; it is off by default and worth only a measured trial.
        own.adaptive = try @import("sys").environment.read(bool, "TF_FLASHNEXT_ADAPTIVE_DEPTH", false);
    }
    errdefer if (own.head) |h| h.deinit();
    @import("cuda_prompt_wt.zig").dropPageCache(io, dir, e.ngram.files.items);
    const window = @min(o.context + mtp.max_rows, prompt.max_tokens);
    // and an attention block's block scores at the window (64 MiB at 262,144 tokens)
    _ = try own.engine.reserveScores(window, @min(o.context, own.engine.chunk));
    // a shared round's or a shared verify's scores: up to a drafting round's rows (facts' batch_rows)
    own.logits = try cuda.DeviceBuffer.alloc(driver, @max(round_streams, mtp.round_rows) * prompt.vocabulary * 2);
    errdefer own.logits.free();
    own.lanes = .empty;
    own.next = 0;
    if (o.slide) own.lay = try @import("cuda_slide.zig").layoutOf(gpa, io, dir);
    const own_seq_bytes = try prompt.seqBytesPagedOf(window, try @import("cuda_pages.zig").pageTest(), own.engine.heads, o.kv8);
    var stream_bytes = own_seq_bytes;
    if (own.head) |h| {
        stream_bytes += mtp.Draft.bytes(window, h.ids.len, own.engine.chunk, own.engine.heads, o.kv8);
    } else if (o.drafts and o.tp == 2) stream_bytes += mtp.Draft.bytes(window, 1, own.engine.chunk, own.engine.heads, o.kv8);
    if (o.vision) |v| stream_bytes += @as(usize, v.image_tokens) * @import("cuda_prompt_wt.zig").dims * 2 + 16 * o.context;
    if (page_tokens > 0) {
        // the lane's head runs at the engine's chunk: its cache on the stream's pages, its buffers in the run
        own.kv.head = if (own.head) |h| .{ .draft_n = h.ids.len, .rows = own.engine.chunk } else null;
        const head_bytes = if (own.head) |h| mtp.Draft.bytes(window, h.ids.len, own.engine.chunk, own.engine.heads, o.kv8) else 0;
        own.kv.layout = @import("cuda_kv_lanes.zig").layout(o.context, page_tokens, own.kv.head, stream_bytes - own_seq_bytes - head_bytes, o.kv8);
    }
    if (own.ranks) |r| try load_cache.finishAfter(.{ r, std.math.maxInt(u64) }, ranks.Session.room) else load_cache.finish();
    // the weights are in: the n-gram table into the page cache behind them, so the first prompt finds its rows in RAM
    own.engine.ngram.warm();
    // the verify forward's ms by width, once, before the first request: `facts` reports the table as
    // window_costs, and without one the depth rule short-circuits at three offers a round whatever the
    // drafter's acceptance (docs/design/flashnext-dflash2-serving-defects.md §3). Only a head that
    // drafts consults it at all; a sweep that fails leaves the table empty and says why, rather than
    // refusing a load that serves capped without it.
    if (own.head != null and @import("cuda_window_costs.zig").wanted()) {
        if (@import("cuda_window_costs.zig").measure(own)) |_| {} else |err| std.log.warn("flashnext: window costs unmeasured ({s}); the depth rule keeps its three-offer cap", .{@errorName(err)});
    }
    return .{
        .layout = own.kv.layout,
        .vision = own.vision,
        .backend = own.backend(),
        .facts = own.facts(),
        .rows = if (own.head != null) mtp.max_rows else 2,
        .prompt_rows = @intCast(own.engine.chunk),
        .stream_bytes = stream_bytes,
        .ctx = own,
        .deinit = F.release,
        .learns = if (o.slide) own else null,
        .learn_bytes = if (o.slide) @import("cuda_train.zig").memory() else 0,
        .target = own,
        .own_glue = own.set == null,
        .follow = if (o.rank != 0) F.follow else null,
    };
}

/// A captured set must provide every launch before it can replace the owned glue.
pub fn comparison(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, ctx: *const cuda.Context, dir: []const u8, drafts: bool, entries: []const []const u8, head_entries: []const []const u8) !?cuda.aot.Set {
    var set = try cuda.aot.Set.load(gpa, io, driver, ctx.device, dir);
    const holds = for (entries) |name| {
        if (!set.has(name)) break false;
    } else for (head_entries) |name| {
        if (drafts and !set.has(name)) break false;
    } else true;
    if (holds) return set;
    set.deinit();
    std.log.info("flashnext: the captured set at {s} lacks Flash Next's kernels; its own glue runs", .{dir});
    return null;
}
