//! NemoChonk CUDA backend: batched multi-lane verify/draft, CUDA graphs, zero-sync MTP, prompt cache, adaptive probs.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const snap = @import("snap.zig");
const vision = @import("vision_offer.zig");

const Allocator = std.mem.Allocator;
const be = lanes.backend;
const Stream = lanes.Stream;

pub const prompt_rows = st.prompt_rows;
pub const max_window = st.decode_rows;
const cobatch_pf_rows: usize = 256;
const ring: usize = 512;

const PendingPrefill = struct {
    stream: *Stream,
    at: usize,
    end: usize,
};

const gb10_costs_bf16 = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 31.0 },
    .{ .width = 2, .ms = 34.5 },
    .{ .width = 3, .ms = 38.0 },
    .{ .width = 4, .ms = 41.5 },
    .{ .width = 5, .ms = 45.0 },
    .{ .width = 6, .ms = 48.5 },
    .{ .width = 8, .ms = 55.0 },
    .{ .width = 12, .ms = 67.5 },
    .{ .width = 16, .ms = 79.5 },
};

const gb10_costs_mxfp8 = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 23.0 },
    .{ .width = 2, .ms = 26.5 },
    .{ .width = 3, .ms = 30.0 },
    .{ .width = 4, .ms = 33.5 },
    .{ .width = 5, .ms = 37.0 },
    .{ .width = 6, .ms = 40.5 },
    .{ .width = 8, .ms = 47.0 },
    .{ .width = 12, .ms = 59.5 },
    .{ .width = 16, .ms = 71.5 },
};

const VerifyKey = struct {
    n_lanes: u8,
    slots: [8]u8 = @splat(0),
    rows: [8]u8 = @splat(0),
    sampled_mask: u8 = 0,
    snap_mask: u8 = 0,
    n_splits: u8 = 1,
    score_bucket: u32 = 0,
};

const DraftKey = struct {
    n_active: u8,
    slots: [8]u8 = @splat(0),
    rows: [8]u8 = @splat(0),
    max_depth: u8 = 0,
    n_splits: u8 = 1,
    score_bucket: u32 = 0,
};

fn scoreBucket(max_pos: usize, topk: usize) u32 {
    if (max_pos <= topk) return 0;
    var b: usize = 4096;
    while (b < max_pos) b <<= 1;
    return @intCast(b);
}

const Lane = struct {
    slot: usize,
    len: u64 = 0,
    base: u64 = 0,
    mtp_len: u64 = 0,
    verify_row0: usize = 0,
    rows: std.ArrayList(u32) = .empty,
    held: std.ArrayList(u32) = .empty,
    held_probs: std.ArrayList(f32) = .empty,
    sampled: bool = false,
    rule_host: cuda.sample.Rule = std.mem.zeroes(cuda.sample.Rule),
    need_mtp_bridge: bool = false,
    fill: ?usize = null,
    media: ?*vision.Media = null,
};

pub const Backend = struct {
    gpa: Allocator,
    d: *const cuda.Driver,
    ctx: ?*const cuda.Context = null,
    w: *const wts.Weights,
    k: *const kern.Kernels,
    s: cuda.Stream,
    slots: []st.Slot,
    free: []bool,
    sc: st.Scratch,
    lanes_map: std.AutoHashMapUnmanaged(*const Stream, Lane) = .empty,
    ring_tok: cuda.DeviceBuffer,
    meta: cuda.DeviceBuffer,
    row_rules: cuda.DeviceBuffer,
    mtp_hist: cuda.DeviceBuffer,
    mtp_in: cuda.DeviceBuffer,
    mtp_tmp: cuda.DeviceBuffer,
    mtp_cur_h: cuda.DeviceBuffer,
    mtp_next_h: cuda.DeviceBuffer,
    draft_ids: cuda.DeviceBuffer,
    draft_probs: cuda.DeviceBuffer,
    graph_eng: *cuda.graph_cache.CudaEngine,
    verify_graphs: cuda.graph_cache.Cache(VerifyKey),
    draft_graphs: cuda.graph_cache.Cache(DraftKey),
    next: u64 = 0,
    context: usize,
    kv8: bool = false,
    use_mtp: bool,
    mtp_depth: u32,
    vt: ?*vision.Tower = null,
    image_tokens: u32 = 0,
    src_dev: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 },
    pending_prefill: ?PendingPrefill = null,
    moe_profile_io: ?std.Io = null,
    moe_profile_path: ?[]const u8 = null,
    moe_prof_layers: usize = 0,
    moe_auto: bool = false,
    moe_verify_count: u64 = 0,
    stage_timer: ?*st.StageTimer = null,
    stage_verify_count: u64 = 0,
    moe_prof_k_hist: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 },
    moe_prof_hits: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 },
    moe_prof_wt: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 },
    moe_prof_reap: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 },

    fn envInt(name: [*:0]const u8, fallback: i32) i32 {
        const raw = std.c.getenv(name) orelse return fallback;
        const s = std.mem.span(raw);
        return std.fmt.parseInt(i32, s, 10) catch fallback;
    }

    fn envFloat(name: [*:0]const u8, fallback: f32) f32 {
        const raw = std.c.getenv(name) orelse return fallback;
        const s = std.mem.span(raw);
        return std.fmt.parseFloat(f32, s) catch fallback;
    }

    pub fn init(gpa: Allocator, io: std.Io, d: *const cuda.Driver, w: *const wts.Weights, k: *const kern.Kernels, s: cuda.Stream, context: usize, n_slots: usize, drafts: bool, mtp_drafts: ?u32, vision_tower: ?*vision.Tower, image_tokens: u32, kv8: bool, moe_top_k: ?u32, moe_top_k_auto: bool, moe_profile: ?[]const u8) !Backend {
        const has_mtp = drafts and w.mtp != null;
        const slots = try gpa.alloc(st.Slot, n_slots);
        errdefer gpa.free(slots);
        var built: usize = 0;
        errdefer for (slots[0..built]) |*sl| sl.deinit();
        for (slots) |*sl| {
            sl.* = try st.Slot.init(d, &w.config, context, has_mtp, kv8);
            built += 1;
        }
        const free = try gpa.alloc(bool, n_slots);
        errdefer gpa.free(free);
        @memset(free, true);

        const dim_b = w.config.dim * 2;
        var sc = try st.Scratch.init(d, &w.config, context);
        errdefer sc.deinit();
        var ring_tok = try cuda.DeviceBuffer.alloc(d, (ring + st.decode_batch_rows) * 4);
        errdefer ring_tok.free();
        var meta = try cuda.DeviceBuffer.alloc(d, st.decode_batch_rows * 16);
        errdefer meta.free();
        var row_rules = try cuda.DeviceBuffer.alloc(d, st.decode_batch_rows * @sizeOf(cuda.sample.Rule));
        errdefer row_rules.free();
        var mtp_hist = try cuda.DeviceBuffer.alloc(d, st.decode_batch_rows * dim_b);
        errdefer mtp_hist.free();
        var mtp_in = try cuda.DeviceBuffer.alloc(d, st.decode_batch_rows * dim_b);
        errdefer mtp_in.free();
        var mtp_tmp = try cuda.DeviceBuffer.alloc(d, st.decode_batch_rows * dim_b);
        errdefer mtp_tmp.free();
        var mtp_cur_h = try cuda.DeviceBuffer.alloc(d, kern.max_lanes * dim_b);
        errdefer mtp_cur_h.free();
        var mtp_next_h = try cuda.DeviceBuffer.alloc(d, kern.max_lanes * dim_b);
        errdefer mtp_next_h.free();
        var draft_ids = try cuda.DeviceBuffer.alloc(d, st.max_snap * kern.max_lanes * 4);
        errdefer draft_ids.free();
        var draft_probs = try cuda.DeviceBuffer.alloc(d, st.max_snap * kern.max_lanes * 4);
        errdefer draft_probs.free();

        const graph_eng = try gpa.create(cuda.graph_cache.CudaEngine);
        errdefer gpa.destroy(graph_eng);
        graph_eng.* = .{ .d = d };
        var vg = cuda.graph_cache.Cache(VerifyKey).init(gpa, graph_eng.engine(), .{ .max = 512, .hold = true });
        vg.name = "nemochonk-verify";
        var dg = cuda.graph_cache.Cache(DraftKey).init(gpa, graph_eng.engine(), .{ .max = 512, .hold = true });
        dg.name = "nemochonk-draft";

        const cap_depth: u32 = @intCast(@min(st.max_snap, max_window - 1));
        const depth: u32 = if (has_mtp) @min(mtp_drafts orelse @as(u32, @intCast(w.config.mtp_depth)), cap_depth) else 0;
        const active_top_k: usize = if (moe_top_k_auto) w.config.top_k else if (moe_top_k) |tk| @intCast(tk) else w.config.top_k;
        sc.active_top_k = active_top_k;
        const auto_k_min: i32 = if (moe_top_k_auto) std.math.clamp(envInt("TF_NEMOCHONK_MOE_AUTO_MIN", 3), 1, @as(i32, @intCast(w.config.top_k))) else 0;
        const auto_mass: f32 = if (moe_top_k_auto) std.math.clamp(envFloat("TF_NEMOCHONK_MOE_AUTO_MASS", 0.60), 0.05, 1.0) else 0.0;
        sc.moe_auto_k_min = auto_k_min;
        sc.moe_auto_mass = auto_mass;
        const prof_layers: usize = w.config.n_moe + @as(usize, if (has_mtp) 1 else 0);
        const prof_elems: usize = prof_layers * w.config.num_experts;
        var prof_k_hist: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        var prof_hits: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        var prof_wt: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        var prof_reap: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        var prof_path_owned: ?[]const u8 = null;
        errdefer if (prof_path_owned) |pp| gpa.free(pp);
        errdefer if (prof_k_hist.len > 0) prof_k_hist.free();
        errdefer if (prof_hits.len > 0) prof_hits.free();
        errdefer if (prof_wt.len > 0) prof_wt.free();
        errdefer if (prof_reap.len > 0) prof_reap.free();
        if (moe_top_k_auto or moe_profile != null) {
            prof_k_hist = try cuda.DeviceBuffer.alloc(d, prof_layers * 32 * @sizeOf(u64));
            try d.check(d.api.cuMemsetD8Async(prof_k_hist.ptr, 0, prof_k_hist.len, s.handle), "zero moe_prof_k_hist");
            sc.moe_prof_k_hist = prof_k_hist.ptr;
        }
        if (moe_profile) |pp| {
            prof_path_owned = try gpa.dupe(u8, pp);
            prof_hits = try cuda.DeviceBuffer.alloc(d, prof_elems * @sizeOf(u64));
            prof_wt = try cuda.DeviceBuffer.alloc(d, prof_elems * @sizeOf(f64));
            prof_reap = try cuda.DeviceBuffer.alloc(d, prof_elems * @sizeOf(f64));
            try d.check(d.api.cuMemsetD8Async(prof_hits.ptr, 0, prof_hits.len, s.handle), "zero moe_prof_hits");
            try d.check(d.api.cuMemsetD8Async(prof_wt.ptr, 0, prof_wt.len, s.handle), "zero moe_prof_wt");
            try d.check(d.api.cuMemsetD8Async(prof_reap.ptr, 0, prof_reap.len, s.handle), "zero moe_prof_reap");
            sc.moe_prof_hits = prof_hits.ptr;
            sc.moe_prof_wt = prof_wt.ptr;
            sc.moe_prof_reap = prof_reap.ptr;
        }
        if (moe_top_k_auto or moe_profile != null) try s.synchronize();
        const stage_timing_on = envInt("TF_NEMOCHONK_STAGE_TIMING", 0) != 0;
        var stage_timer: ?*st.StageTimer = null;
        errdefer if (stage_timer) |tm| {
            tm.deinit();
            gpa.destroy(tm);
        };
        if (stage_timing_on) {
            const tm = try gpa.create(st.StageTimer);
            errdefer gpa.destroy(tm);
            tm.* = try st.StageTimer.init(d);
            stage_timer = tm;
            sc.stage_timer = tm;
            std.log.info("nemochonk stage-timing: ENABLED (eager mode, CUDA events)", .{});
        }
        if (moe_top_k_auto) {
            std.log.info("nemochonk moe: top_k=auto (k_min={d} k_max={d} mass={d:.2}) profile={s}", .{
                auto_k_min,
                w.config.top_k,
                auto_mass,
                moe_profile orelse "off",
            });
        } else if (moe_top_k != null or moe_profile != null) {
            std.log.info("nemochonk moe: top_k={d}/{d} profile={s}", .{
                active_top_k,
                w.config.top_k,
                moe_profile orelse "off",
            });
        }
        var src_dev: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        errdefer if (src_dev.len > 0) src_dev.free();
        if (image_tokens > 0) src_dev = try cuda.DeviceBuffer.alloc(d, prompt_rows * 4);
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
            .row_rules = row_rules,
            .mtp_hist = mtp_hist,
            .mtp_in = mtp_in,
            .mtp_tmp = mtp_tmp,
            .mtp_cur_h = mtp_cur_h,
            .mtp_next_h = mtp_next_h,
            .draft_ids = draft_ids,
            .draft_probs = draft_probs,
            .graph_eng = graph_eng,
            .verify_graphs = vg,
            .draft_graphs = dg,
            .context = context,
            .kv8 = kv8,
            .use_mtp = has_mtp and depth > 0,
            .mtp_depth = depth,
            .vt = vision_tower,
            .image_tokens = image_tokens,
            .src_dev = src_dev,
            .moe_profile_io = if (prof_path_owned != null) io else null,
            .moe_profile_path = prof_path_owned,
            .moe_prof_layers = if (prof_k_hist.len > 0) prof_layers else 0,
            .moe_auto = moe_top_k_auto,
            .stage_timer = stage_timer,
            .moe_prof_k_hist = prof_k_hist,
            .moe_prof_hits = prof_hits,
            .moe_prof_wt = prof_wt,
            .moe_prof_reap = prof_reap,
        };
    }

    fn logKHist(x: *Backend, tag: []const u8) void {
        if (x.moe_prof_k_hist.len == 0 or x.moe_prof_layers == 0) return;
        const n_layers = x.moe_prof_layers;
        const total = n_layers * 32;
        const kh = x.gpa.alloc(u64, total) catch return;
        defer x.gpa.free(kh);
        x.d.check(x.d.api.cuMemcpyDtoH_v2(kh.ptr, x.moe_prof_k_hist.ptr, total * @sizeOf(u64)), "read moe_prof_k_hist") catch return;
        var trunk_hist: [32]u64 = @splat(0);
        var mtp_hist: [32]u64 = @splat(0);
        var trunk_n: u64 = 0;
        var trunk_sum: u64 = 0;
        var mtp_n: u64 = 0;
        var mtp_sum: u64 = 0;
        for (0..n_layers) |li| {
            const is_mtp = li >= x.w.config.n_moe;
            for (0..x.w.config.top_k) |ki| {
                const c = kh[li * 32 + ki];
                if (is_mtp) {
                    mtp_hist[ki] += c;
                    mtp_n += c;
                    mtp_sum += c * (ki + 1);
                } else {
                    trunk_hist[ki] += c;
                    trunk_n += c;
                    trunk_sum += c * (ki + 1);
                }
            }
        }
        if (trunk_n == 0) return;
        var aw: std.Io.Writer.Allocating = .init(x.gpa);
        defer aw.deinit();
        const w = &aw.writer;
        const tmean: f64 = @as(f64, @floatFromInt(trunk_sum)) / @as(f64, @floatFromInt(trunk_n));
        const mmean: f64 = if (mtp_n > 0) @as(f64, @floatFromInt(mtp_sum)) / @as(f64, @floatFromInt(mtp_n)) else 0.0;
        w.print("nemochonk moe auto-k ({s}): trunk mean={d:.2} ({d} rows)", .{ tag, tmean, trunk_n }) catch return;
        for (0..x.w.config.top_k) |ki| {
            if (trunk_hist[ki] > 0) {
                const pct = 100.0 * @as(f64, @floatFromInt(trunk_hist[ki])) / @as(f64, @floatFromInt(trunk_n));
                w.print(" k={d}:{d:.1}%", .{ ki + 1, pct }) catch return;
            }
        }
        if (mtp_n > 0) w.print(" | mtp mean={d:.2} ({d} rows)", .{ mmean, mtp_n }) catch return;
        std.log.info("{s}", .{aw.written()});
    }

    fn dumpMoeProfile(x: *Backend) void {
        const path = x.moe_profile_path orelse return;
        const io = x.moe_profile_io orelse return;
        const n_layers = x.moe_prof_layers;
        const e_cnt = x.w.config.num_experts;
        const total = n_layers * e_cnt;
        x.s.synchronize() catch |err| {
            std.log.err("nemochonk moe profile sync failed: {s}", .{@errorName(err)});
            return;
        };
        const kh = x.gpa.alloc(u64, n_layers * 32) catch return;
        defer x.gpa.free(kh);
        const hits = x.gpa.alloc(u64, total) catch return;
        defer x.gpa.free(hits);
        const wt = x.gpa.alloc(f64, total) catch return;
        defer x.gpa.free(wt);
        const reap = x.gpa.alloc(f64, total) catch return;
        defer x.gpa.free(reap);
        x.d.check(x.d.api.cuMemcpyDtoH_v2(kh.ptr, x.moe_prof_k_hist.ptr, n_layers * 32 * @sizeOf(u64)), "read moe_prof_k_hist") catch |err| {
            std.log.err("nemochonk moe profile copy k_hist failed: {s}", .{@errorName(err)});
            return;
        };
        x.d.check(x.d.api.cuMemcpyDtoH_v2(hits.ptr, x.moe_prof_hits.ptr, total * @sizeOf(u64)), "read moe_prof_hits") catch |err| {
            std.log.err("nemochonk moe profile copy hits failed: {s}", .{@errorName(err)});
            return;
        };
        x.d.check(x.d.api.cuMemcpyDtoH_v2(wt.ptr, x.moe_prof_wt.ptr, total * @sizeOf(f64)), "read moe_prof_wt") catch |err| {
            std.log.err("nemochonk moe profile copy wt failed: {s}", .{@errorName(err)});
            return;
        };
        x.d.check(x.d.api.cuMemcpyDtoH_v2(reap.ptr, x.moe_prof_reap.ptr, total * @sizeOf(f64)), "read moe_prof_reap") catch |err| {
            std.log.err("nemochonk moe profile copy reap failed: {s}", .{@errorName(err)});
            return;
        };

        var aw: std.Io.Writer.Allocating = .init(x.gpa);
        defer aw.deinit();
        const w = &aw.writer;
        const has_mtp = n_layers > x.w.config.n_moe;
        w.print("{{\"model\":\"mistral_large5\",\"num_experts\":{d},\"num_moe_layers\":{d},\"has_mtp\":{s},\"top_k\":{d},\"checkpoint_top_k\":{d},\"auto\":{s},\"auto_k_min\":{d},\"auto_mass\":{d:.4},\"layers\":[", .{
            e_cnt,
            x.w.config.n_moe,
            if (has_mtp) "true" else "false",
            x.sc.active_top_k,
            x.w.config.top_k,
            if (x.moe_auto) "true" else "false",
            x.sc.moe_auto_k_min,
            x.sc.moe_auto_mass,
        }) catch return;
        for (0..n_layers) |li| {
            if (li > 0) w.writeByte(',') catch return;
            const off = li * e_cnt;
            var ln: u64 = 0;
            var lsum: u64 = 0;
            for (0..x.w.config.top_k) |ki| {
                const c = kh[li * 32 + ki];
                ln += c;
                lsum += c * (ki + 1);
            }
            const lmean: f64 = if (ln > 0) @as(f64, @floatFromInt(lsum)) / @as(f64, @floatFromInt(ln)) else 0.0;
            w.print("{{\"layer\":{d},\"mtp\":{s},\"mean_k\":{d:.4},\"k_hist\":[", .{ li, if (li >= x.w.config.n_moe) "true" else "false", lmean }) catch return;
            for (0..x.w.config.top_k) |ki| {
                if (ki > 0) w.writeByte(',') catch return;
                w.print("{d}", .{kh[li * 32 + ki]}) catch return;
            }
            w.writeAll("],\"hits\":[") catch return;
            for (0..e_cnt) |ei| {
                if (ei > 0) w.writeByte(',') catch return;
                w.print("{d}", .{hits[off + ei]}) catch return;
            }
            w.writeAll("],\"weight_sum\":[") catch return;
            for (0..e_cnt) |ei| {
                if (ei > 0) w.writeByte(',') catch return;
                w.print("{d:.6}", .{wt[off + ei]}) catch return;
            }
            w.writeAll("],\"reap_sum\":[") catch return;
            for (0..e_cnt) |ei| {
                if (ei > 0) w.writeByte(',') catch return;
                w.print("{d:.6}", .{reap[off + ei]}) catch return;
            }
            w.writeAll("]}") catch return;
        }
        w.writeAll("]}\n") catch return;

        std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = aw.written() }) catch |err| {
            std.log.err("nemochonk moe profile write to {s} failed: {s}", .{ path, @errorName(err) });
            return;
        };
        std.log.info("nemochonk moe profile written to {s} ({d} layers x {d} experts)", .{ path, n_layers, e_cnt });
    }

    pub fn deinit(x: *Backend) void {
        if (x.stage_timer) |tm| tm.log(x.gpa, "final");
        if (x.moe_auto) x.logKHist("final");
        if (x.moe_profile_path != null) x.dumpMoeProfile();
        if (x.stage_timer) |tm| {
            tm.deinit();
            x.gpa.destroy(tm);
        }
        if (x.moe_prof_reap.len > 0) x.moe_prof_reap.free();
        if (x.moe_prof_wt.len > 0) x.moe_prof_wt.free();
        if (x.moe_prof_hits.len > 0) x.moe_prof_hits.free();
        if (x.moe_prof_k_hist.len > 0) x.moe_prof_k_hist.free();
        if (x.moe_profile_path) |pp| x.gpa.free(pp);
        x.draft_graphs.deinit();
        x.verify_graphs.deinit();
        x.gpa.destroy(x.graph_eng);
        var it = x.lanes_map.valueIterator();
        while (it.next()) |l| {
            if (l.media) |m| m.deinit();
            l.rows.deinit(x.gpa);
            l.held.deinit(x.gpa);
            l.held_probs.deinit(x.gpa);
        }
        x.lanes_map.deinit(x.gpa);
        if (x.src_dev.len > 0) x.src_dev.free();
        x.draft_probs.free();
        x.draft_ids.free();
        x.mtp_next_h.free();
        x.mtp_cur_h.free();
        x.mtp_tmp.free();
        x.mtp_in.free();
        x.mtp_hist.free();
        x.row_rules.free();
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
        const costs: []const lanes.config.Cost = if (x.w.gdp_mxfp8) &gb10_costs_mxfp8 else &gb10_costs_bf16;
        const step_ms: f64 = if (x.w.output_nvfp4 != null) 2.3 else if (x.w.output_mxfp8 != null) 3.8 else 7.1;
        return .{
            .exact_width = max_window,
            .gpu_tokens = false,
            .mtp = x.use_mtp,
            .speculate = x.use_mtp,
            .speculate_early = false,
            .drafts = x.mtp_depth,
            .draft_probabilities = x.use_mtp,
            .streams_exact = true,
            .plain_share = true,
            .plain_guard = true,
            .hidden_rows = true,
            .batch_rows = st.decode_batch_rows,
            .max_streams = @intCast(x.slots.len),
            .draft_streams = x.use_mtp,
            .window_costs = costs,
            .lane_costs = costs,
            .mtp_step_ms = step_ms,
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
        .probabilities = probabilities,
        .release = release,
        .reports_fill = true,
    };

    fn self(ptr: *anyopaque) *Backend {
        return @ptrCast(@alignCast(ptr));
    }

    fn upload(x: *Backend, dst: u64, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        try x.d.check(x.d.api.cuMemcpyHtoDAsync_v2(dst, bytes.ptr, bytes.len, x.s.handle), "cuMemcpyHtoDAsync");
    }

    fn drawSingle(x: *Backend, l: *const Lane, logits_f32: u64, pos0: u64, at: usize) !void {
        const v = x.w.config.vocab_size;
        const dst = x.ring_tok.ptr + at * 4;
        if (!l.sampled) return x.k.argmaxF32(x.s, logits_f32, x.sc.argmax_part.ptr, dst, 0, 1, v);
        try x.k.f32ToBf16(x.s, logits_f32, x.sc.logits_bf16.ptr, v);
        const pos_m1: i32 = @intCast(pos0 - 1);
        try x.upload(x.meta.ptr, std.mem.asBytes(&pos_m1));
        try x.upload(x.row_rules.ptr, std.mem.asBytes(&l.rule_host));
        try x.k.draws.drawRows(x.s, x.sc.logits_bf16.ptr, v, x.row_rules.ptr, x.meta.ptr, dst, 1, x.sc.draw_scratch.ptr);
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
        if (s.images.len > 0 and x.vt == null) return error.NemoChonkTextOnly;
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
        if (l.media) |m| {
            m.deinit();
            l.media = null;
        }
        l.sampled = false;
        l.len = 0;
        l.mtp_len = 0;
        l.held.clearRetainingCapacity();
        l.held_probs.clearRetainingCapacity();
        if (s.sampling) |sp| if (sp.temperature > 0) {
            l.rule_host = cuda.sample.Rule.from(lanes.gpu_rule.rule(sp));
            try x.upload(x.slots[l.slot].rule.ptr, std.mem.asBytes(&l.rule_host));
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

    fn chunk(x: *Backend, s: *Stream, l: *Lane, cap: u32) !bool {
        const p = s.prompt();
        const at = l.fill.?;
        if (s.isCancelled()) return error.Cancelled;
        const step_max: usize = if (cap > 0) @min(@as(usize, cap), prompt_rows) else prompt_rows;
        var end = @min(p.len, at + step_max);
        for (s.reuse.marks) |mk| if (mk > at and mk < end) {
            end = mk;
        };
        const done = end == p.len;
        const sl = &x.slots[l.slot];
        if (x.use_mtp and l.need_mtp_bridge) {
            try fwd.runMtp(x.d, x.s, x.w, x.k, sl, &x.sc, p[at .. at + 1], sl.last_hidden.ptr, at - 1, 0, 0);
            l.mtp_len = at;
            l.need_mtp_bridge = false;
        }
        if (s.images.len > 0 and l.media == null) {
            l.media = try vision.media(x.gpa, x.d, x.vt.?, x.w.config.vision.?, p, s.images, @intCast(at), x.image_tokens);
        }
        var img: fwd.ImageRows = .{};
        if (l.media) |m| {
            const slice = m.p.src[at..end];
            var any = false;
            for (slice) |v| if (v >= 0) {
                any = true;
                break;
            };
            if (any) {
                try x.upload(x.src_dev.ptr, std.mem.sliceAsBytes(slice));
                img = .{ .features = m.features.ptr, .src = x.src_dev.ptr, .tower = x.vt };
            }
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
            img,
        );
        if (x.use_mtp) {
            const n_abs = (end - at) - 1;
            if (n_abs > 0) {
                try fwd.runMtp(x.d, x.s, x.w, x.k, sl, &x.sc, p[at + 1 .. end], x.sc.normed.ptr, at, 0, 0);
            }
            l.mtp_len = end - 1;
            l.need_mtp_bridge = !done;
        }
        if (done) {
            if (l.media) |m| {
                m.deinit();
                l.media = null;
            }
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
        return snap.bytes(&x.w.config, at, x.use_mtp, x.kv8);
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

    fn hasActiveDecoders(x: *const Backend, exclude: *const Stream) bool {
        var it = x.lanes_map.iterator();
        while (it.next()) |e| {
            if (e.key_ptr.* != exclude and e.value_ptr.fill == null) return true;
        }
        return false;
    }

    fn flushPendingPrefill(x: *Backend) !void {
        const pp = x.pending_prefill orelse return;
        x.pending_prefill = null;
        const l = x.lanes_map.getPtr(pp.stream) orelse return;
        if (pp.stream.isCancelled()) return;
        _ = try x.chunk(pp.stream, l, @intCast(pp.end - pp.at));
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        try x.flushPendingPrefill();
        const l = try x.opening(s);
        errdefer x.dropLane(s);
        while (!try x.chunk(s, l, 0)) {}
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, cap: u32) anyerror!bool {
        const x = self(ptr);
        try x.flushPendingPrefill();
        const going = if (x.lanes_map.getPtr(s)) |l| l.fill != null else false;
        const l = if (going) x.lanes_map.getPtr(s).? else try x.opening(s);
        errdefer x.dropLane(s);
        if (s.isCancelled()) return error.Cancelled;
        const has_dec = x.hasActiveDecoders(s);
        if (has_dec and s.images.len == 0) {
            const p = s.prompt();
            const at = l.fill.?;
            const step_max: usize = if (cap > 0) @min(@as(usize, cap), 2048) else @min(prompt_rows, 2048);
            var end = @min(p.len, at + step_max);
            var hit_mark = false;
            for (s.reuse.marks) |mk| if (mk > at and mk < end) {
                end = mk;
                hit_mark = true;
            };
            // Piggyback intermediate non-image, non-mark chunks onto the next decode batch (one forward pass).
            if (end < p.len and !hit_mark and end > at) {
                x.pending_prefill = .{ .stream = s, .at = at, .end = end };
                return false;
            }
        }
        const eff_cap: u32 = if (has_dec) (if (cap > 0) @min(cap, 2048) else 2048) else cap;
        return try x.chunk(s, l, eff_cap);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        const h = x.next;
        try x.drawSingle(l, x.slots[l.slot].last_logits.ptr, position, x.nextHandle());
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
        try fwd.runTrunk(x.d, x.s, x.w, x.k, sl, &x.sc, &.{tok}, @intCast(l.len), 1, x.sc.logits_f32.ptr, sl.last_hidden.ptr, false, .{});
        l.len += 1;
        const h = x.next;
        try x.drawSingle(l, x.sc.logits_f32.ptr, position, x.nextHandle());
        return h;
    }

    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        const x = self(ptr);
        if (h >= x.next or x.next - h > ring) return error.NoSuchToken;
        var out: [1]u32 = undefined;
        try x.readTokens(@intCast(h % ring), &out);
        return out[0];
    }

    const VerifyCtx = struct {
        x: *Backend,
        batch: []const fwd.BatchLane,
        sampled_mask: u8,
        total_rows: usize,
        gcfg: fwd.DsaGraphCfg,

        fn run(raw: *anyopaque, stream: cuda.Stream) anyerror!void {
            const c: *VerifyCtx = @ptrCast(@alignCast(raw));
            const x = c.x;
            try fwd.runTrunkBatchDev(x.d, stream, x.w, x.k, c.batch, &x.sc, x.sc.ids.ptr, c.total_rows, c.total_rows, x.sc.logits_f32.ptr, x.mtp_hist.ptr, c.gcfg, .{});
            const v = x.w.config.vocab_size;
            const tok_dst = x.ring_tok.ptr + ring * 4;
            const all_mask: u8 = (@as(u8, 1) << @intCast(c.batch.len)) - 1;
            if (c.sampled_mask == 0) {
                try x.k.argmaxF32(stream, x.sc.logits_f32.ptr, x.sc.argmax_part.ptr, tok_dst, 0, c.total_rows, v);
            } else if (c.sampled_mask == all_mask) {
                try x.k.f32ToBf16(stream, x.sc.logits_f32.ptr, x.sc.logits_bf16.ptr, c.total_rows * v);
                try x.k.draws.drawRows(stream, x.sc.logits_bf16.ptr, v, x.row_rules.ptr, x.meta.ptr, tok_dst, c.total_rows, x.sc.draw_scratch.ptr);
            } else {
                for (c.batch, 0..) |bl, i| {
                    const is_s = ((c.sampled_mask >> @intCast(i)) & 1) != 0;
                    const lg = x.sc.logits_f32.ptr + bl.row0 * v * 4;
                    if (!is_s) {
                        try x.k.argmaxF32(stream, lg, x.sc.argmax_part.ptr, tok_dst + bl.row0 * 4, 0, bl.rows, v);
                    } else {
                        const bf = x.sc.logits_bf16.ptr + bl.row0 * v * 2;
                        try x.k.f32ToBf16(stream, lg, bf, bl.rows * v);
                        try x.k.draws.drawRows(stream, bf, v, x.row_rules.ptr + bl.row0 * @sizeOf(cuda.sample.Rule), x.meta.ptr + bl.row0 * 4, tok_dst + bl.row0 * 4, bl.rows, x.sc.draw_scratch.ptr);
                    }
                }
            }
        }
    };

    /// Batched multi-lane verify with CUDA Graph replay and single GPU sync.
    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        if (windows.len == 0) return;
        if (windows.len > 8) return error.ParallelPastRound;

        var batch: [8]fwd.BatchLane = undefined;
        var lane_ptrs: [8]*Lane = undefined;
        var host_toks: [st.decode_batch_rows]u32 = undefined;
        var host_rules: [st.decode_batch_rows]cuda.sample.Rule = undefined;
        var host_meta: [st.decode_batch_rows]i32 = undefined;
        var host_pos: [8]i32 = undefined;
        var total_rows: usize = 0;
        var max_pos: usize = 0;
        var key: VerifyKey = .{ .n_lanes = @intCast(windows.len) };

        for (windows, 0..) |w, i| {
            if (w.parents != null) return error.ChainsOnly;
            if (w.masks.len != 0) return error.StructuresUnsupported;
            const l = x.lanes_map.getPtr(w.stream) orelse return error.UnknownStream;
            const n = w.rows();
            if (n > max_window or total_rows + n > st.decode_batch_rows) return error.WindowTooWide;

            l.base = l.len;
            l.verify_row0 = total_rows;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.gpa, w.pending);
            if (w.held > 0) {
                if (w.held > l.held.items.len) return error.NoHeldDrafts;
                try l.rows.appendSlice(x.gpa, l.held.items[0..w.held]);
            } else {
                try l.rows.appendSlice(x.gpa, w.tokens);
            }
            for (w.positions[0..n], 0..) |pos, r| if (pos != l.base + r + 1) return error.PositionMismatch;

            const sl = &x.slots[l.slot];
            const use_snap = n > 1 and n <= st.max_snap + 1;
            if (n > 1 and !use_snap) try sl.backupGdp(x.d, x.s);

            @memcpy(host_toks[total_rows .. total_rows + n], l.rows.items);
            for (0..n) |r| {
                host_rules[total_rows + r] = l.rule_host;
                host_meta[total_rows + r] = @intCast(w.positions[r] - 1);
            }
            host_pos[i] = @intCast(l.base);
            max_pos = @max(max_pos, @as(usize, @intCast(l.base)) + n);

            key.slots[i] = @intCast(l.slot);
            key.rows[i] = @intCast(n);
            if (l.sampled) key.sampled_mask |= @as(u8, 1) << @intCast(i);
            if (use_snap) key.snap_mask |= @as(u8, 1) << @intCast(i);

            batch[i] = .{ .slot = sl, .pos0 = @intCast(l.base), .row0 = total_rows, .rows = n, .snap = use_snap };
            lane_ptrs[i] = l;
            total_rows += n;
        }

        // Co-batch a pending prefill chunk with the decode lanes in ONE forward pass (Sarathi-Serve piggyback).
        var ran_mixed = false;
        if (x.pending_prefill) |pp| {
            x.pending_prefill = null;
            if (windows.len < 8 and !pp.stream.isCancelled()) {
                if (x.lanes_map.getPtr(pp.stream)) |pf_lane| {
                    const p = pp.stream.prompt();
                    const pf_rows = pp.end - pp.at;
                    const pf_sl = &x.slots[pf_lane.slot];
                    if (x.use_mtp and pf_lane.need_mtp_bridge) {
                        try fwd.runMtp(x.d, x.s, x.w, x.k, pf_sl, &x.sc, p[pp.at .. pp.at + 1], pf_sl.last_hidden.ptr, pp.at - 1, 0, 0);
                        pf_lane.mtp_len = pp.at;
                        pf_lane.need_mtp_bridge = false;
                    }
                    var mix_batch: [8]fwd.BatchLane = undefined;
                    mix_batch[0] = .{ .slot = pf_sl, .pos0 = pp.at, .row0 = 0, .rows = pf_rows, .snap = false };
                    for (0..windows.len) |i| {
                        mix_batch[1 + i] = batch[i];
                        mix_batch[1 + i].row0 += pf_rows;
                    }
                    try x.upload(x.sc.ids.ptr, std.mem.sliceAsBytes(p[pp.at..pp.end]));
                    try x.upload(x.sc.ids.ptr + pf_rows * 4, std.mem.sliceAsBytes(host_toks[0..total_rows]));
                    if (key.sampled_mask != 0) {
                        try x.upload(x.row_rules.ptr, std.mem.sliceAsBytes(host_rules[0..total_rows]));
                        try x.upload(x.meta.ptr, std.mem.sliceAsBytes(host_meta[0..total_rows]));
                    }
                    try fwd.runTrunkBatchDev(x.d, x.s, x.w, x.k, mix_batch[0 .. 1 + windows.len], &x.sc, x.sc.ids.ptr, pf_rows + total_rows, total_rows, x.sc.logits_f32.ptr, x.mtp_hist.ptr, .{}, .{});
                    if (x.use_mtp) {
                        const dim_b = x.w.config.dim * 2;
                        const last_h = x.sc.normed.ptr + (pf_rows - 1) * dim_b;
                        try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(pf_sl.last_hidden.ptr, last_h, dim_b, x.s.handle), "copy pf last_hidden");
                    }
                    const v = x.w.config.vocab_size;
                    const tok_dst = x.ring_tok.ptr + ring * 4;
                    const all_mask: u8 = (@as(u8, 1) << @intCast(windows.len)) - 1;
                    if (key.sampled_mask == 0) {
                        try x.k.argmaxF32(x.s, x.sc.logits_f32.ptr, x.sc.argmax_part.ptr, tok_dst, 0, total_rows, v);
                    } else if (key.sampled_mask == all_mask) {
                        try x.k.f32ToBf16(x.s, x.sc.logits_f32.ptr, x.sc.logits_bf16.ptr, total_rows * v);
                        try x.k.draws.drawRows(x.s, x.sc.logits_bf16.ptr, v, x.row_rules.ptr, x.meta.ptr, tok_dst, total_rows, x.sc.draw_scratch.ptr);
                    } else {
                        for (batch[0..windows.len], 0..) |bl, i| {
                            const is_s = ((key.sampled_mask >> @intCast(i)) & 1) != 0;
                            const lg = x.sc.logits_f32.ptr + bl.row0 * v * 4;
                            if (!is_s) {
                                try x.k.argmaxF32(x.s, lg, x.sc.argmax_part.ptr, tok_dst + bl.row0 * 4, 0, bl.rows, v);
                            } else {
                                const bf = x.sc.logits_bf16.ptr + bl.row0 * v * 2;
                                try x.k.f32ToBf16(x.s, lg, bf, bl.rows * v);
                                try x.k.draws.drawRows(x.s, bf, v, x.row_rules.ptr + bl.row0 * @sizeOf(cuda.sample.Rule), x.meta.ptr + bl.row0 * 4, tok_dst + bl.row0 * 4, bl.rows, x.sc.draw_scratch.ptr);
                            }
                        }
                    }
                    if (x.use_mtp) {
                        const n_abs = pf_rows - 1;
                        if (n_abs > 0) {
                            try fwd.runMtp(x.d, x.s, x.w, x.k, pf_sl, &x.sc, p[pp.at + 1 .. pp.end], x.sc.normed.ptr, pp.at, 0, 0);
                        }
                        pf_lane.mtp_len = pp.end - 1;
                        pf_lane.need_mtp_bridge = true;
                    }
                    pf_lane.fill = pp.end;
                    pf_lane.len = pp.end;
                    ran_mixed = true;
                }
            }
        }

        if (!ran_mixed) {
            const bucket = scoreBucket(max_pos, x.w.config.dsa_topk);
            if (bucket > 0) try x.sc.ensureScoreLen(x.d, bucket);
            const n_splits: usize = if (total_rows <= 16 and max_pos > 128) st.mqa_splits else 1;
            key.score_bucket = bucket;
            key.n_splits = @intCast(n_splits);

            // Stage all dynamic inputs before entering captured CUDA graph.
            const pos_dev = x.sc.dsa_pos_dev.ptr;
            try x.upload(x.sc.ids.ptr, std.mem.sliceAsBytes(host_toks[0..total_rows]));
            try x.upload(pos_dev, std.mem.sliceAsBytes(host_pos[0..windows.len]));
            if (key.sampled_mask != 0) {
                try x.upload(x.row_rules.ptr, std.mem.sliceAsBytes(host_rules[0..total_rows]));
                try x.upload(x.meta.ptr, std.mem.sliceAsBytes(host_meta[0..total_rows]));
            }

            var vctx: VerifyCtx = .{
                .x = x,
                .batch = batch[0..windows.len],
                .sampled_mask = key.sampled_mask,
                .total_rows = total_rows,
                .gcfg = .{ .pos_buf = pos_dev, .pos_offset = 0, .score_bucket = bucket, .n_splits = n_splits },
            };
            const fp = x.sc.dsa_scores.ptr;
            if (x.stage_timer != null) {
                try VerifyCtx.run(&vctx, x.s);
            } else {
                _ = try x.verify_graphs.run(key, x.s, fp, .{ .ctx = &vctx, .run = VerifyCtx.run });
            }
        }

        var got: [st.decode_batch_rows]u32 = undefined;
        try x.readTokens(ring, got[0..total_rows]);
        for (windows, out, 0..) |_, o, i| {
            const l = lane_ptrs[i];
            const r0 = batch[i].row0;
            const n = batch[i].rows;
            @memcpy(o.sampled[0..n], got[r0 .. r0 + n]);
            if (n > 1) @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
            l.len = l.base + n;
        }
        if (x.stage_timer) |tm| {
            x.stage_verify_count += 1;
            if (x.stage_verify_count == 10 or x.stage_verify_count % 50 == 0) {
                tm.log(x.gpa, "live");
            }
        }
        if (x.moe_auto) {
            x.moe_verify_count += 1;
            if (x.moe_verify_count == 25 or x.moe_verify_count % 500 == 0) {
                x.logKHist("live");
            }
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        const dim_b = x.w.config.dim * 2;
        for (windows, paths) |w, path| {
            const l = x.lanes_map.getPtr(w.stream) orelse return error.UnknownStream;
            if (path.len == 0 or path.len > l.rows.items.len) return error.EmptyPath;
            for (path, 0..) |r, j| if (r != j) return error.ChainsOnly;
            const sl = &x.slots[l.slot];
            const kept = path.len;
            const h_src = x.mtp_hist.ptr + (l.verify_row0 + kept - 1) * dim_b;
            try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(sl.last_hidden.ptr, h_src, dim_b, x.s.handle), "copy kept hidden");

            if (kept < l.rows.items.len) {
                if (l.rows.items.len <= st.max_snap + 1) {
                    try sl.restoreGdpSnap(x.d, x.s, kept - 1);
                } else {
                    try sl.restoreGdp(x.d, x.s);
                    try fwd.runTrunk(x.d, x.s, x.w, x.k, sl, &x.sc, l.rows.items[0..kept], @intCast(l.base), 0, 0, 0, false, .{});
                }
            }
            l.len = l.base + kept;
        }
    }

    const DraftCtx = struct {
        x: *Backend,
        abs_batch: []const fwd.BatchLane,
        step_batch: []const fwd.BatchLane,
        total_abs: usize,
        max_depth: usize,
        pos0_dev: u64,
        pos1_dev: u64,
        score_bucket: usize,
        n_splits: usize,

        fn run(raw: *anyopaque, stream: cuda.Stream) anyerror!void {
            const c: *DraftCtx = @ptrCast(@alignCast(raw));
            const x = c.x;
            const n_active = c.abs_batch.len;
            const dim_b = x.w.config.dim * 2;
            const v = x.w.config.vocab_size;

            const g0: fwd.DsaGraphCfg = .{ .pos_buf = c.pos0_dev, .pos_offset = 0, .score_bucket = c.score_bucket, .n_splits = c.n_splits };
            try fwd.runMtpBatchDev(x.d, stream, x.w, x.k, c.abs_batch, &x.sc, x.sc.ids.ptr, x.mtp_in.ptr, c.total_abs, if (c.max_depth > 0) x.mtp_tmp.ptr else 0, if (c.max_depth > 0) x.sc.logits_f32.ptr else 0, g0);
            if (c.max_depth == 0) return;

            try x.k.argmaxF32(stream, x.sc.logits_f32.ptr, x.sc.argmax_part.ptr, x.draft_ids.ptr, x.draft_probs.ptr, n_active, v);
            if (c.max_depth <= 1) return;

            for (c.abs_batch, 0..) |bl, i| {
                const last_h = x.mtp_tmp.ptr + (bl.row0 + bl.rows - 1) * dim_b;
                try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(x.mtp_cur_h.ptr + i * dim_b, last_h, dim_b, stream.handle), "mtp chain h0");
            }
            for (1..c.max_depth) |step| {
                const gs: fwd.DsaGraphCfg = .{ .pos_buf = c.pos1_dev, .pos_offset = step - 1, .score_bucket = c.score_bucket, .n_splits = c.n_splits };
                const ids_in = x.draft_ids.ptr + (step - 1) * kern.max_lanes * 4;
                const ids_out = x.draft_ids.ptr + step * kern.max_lanes * 4;
                const probs_out = x.draft_probs.ptr + step * kern.max_lanes * 4;
                const h_in = if (step % 2 == 1) x.mtp_cur_h.ptr else x.mtp_next_h.ptr;
                const h_out = if (step % 2 == 1) x.mtp_next_h.ptr else x.mtp_cur_h.ptr;
                try fwd.runMtpBatchDev(x.d, stream, x.w, x.k, c.step_batch, &x.sc, ids_in, h_in, n_active, h_out, x.sc.logits_f32.ptr, gs);
                try x.k.argmaxF32(stream, x.sc.logits_f32.ptr, x.sc.argmax_part.ptr, ids_out, probs_out, n_active, v);
            }
        }
    };

    /// Batched, CUDA-graphed, zero-sync GPU-chained MTP drafting across all active lanes.
    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const x = self(ptr);
        if (requests.len == 0) return;
        const dim_b = x.w.config.dim * 2;

        var active_lanes: [8]*Lane = undefined;
        var active_depths: [8]usize = undefined;
        var abs_batch: [8]fwd.BatchLane = undefined;
        var step_batch: [8]fwd.BatchLane = undefined;
        var abs_toks: [st.decode_batch_rows]u32 = undefined;
        var pos0_host: [8]i32 = undefined;
        var pos1_host: [8]i32 = undefined;
        var n_active: usize = 0;
        var total_abs: usize = 0;
        var max_depth: usize = 0;
        var max_pos: usize = 0;
        var key: DraftKey = .{ .n_active = 0 };

        for (requests) |req| {
            if (req.lanes != null) return error.ChainsOnly;
            const l = x.lanes_map.getPtr(req.stream) orelse return error.UnknownStream;
            l.held.clearRetainingCapacity();
            l.held_probs.clearRetainingCapacity();
            if (!x.use_mtp) continue;

            var first_buf: [1]u32 = undefined;
            const commit_toks: []const u32 = if (req.first) |f| blk: {
                first_buf[0] = try x.feedValue(f);
                break :blk &first_buf;
            } else req.follow;
            if (commit_toks.len == 0) continue;
            if (n_active >= 8 or total_abs + commit_toks.len > st.decode_batch_rows) return error.WindowTooWide;

            const sl = &x.slots[l.slot];
            const src_h: u64 = if (req.rows == null) sl.last_hidden.ptr else (x.mtp_hist.ptr + l.verify_row0 * dim_b);
            try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(x.mtp_in.ptr + total_abs * dim_b, src_h, commit_toks.len * dim_b, x.s.handle), "pack mtp h");
            @memcpy(abs_toks[total_abs .. total_abs + commit_toks.len], commit_toks);

            const d_steps: usize = @min(req.depth, x.mtp_depth);
            max_depth = @max(max_depth, d_steps);
            const p0: usize = @intCast(l.mtp_len);
            const p1: usize = p0 + commit_toks.len;
            pos0_host[n_active] = @intCast(p0);
            pos1_host[n_active] = @intCast(p1);
            max_pos = @max(max_pos, p1 + d_steps);

            key.slots[n_active] = @intCast(l.slot);
            key.rows[n_active] = @intCast(commit_toks.len);
            abs_batch[n_active] = .{ .slot = sl, .pos0 = p0, .row0 = total_abs, .rows = commit_toks.len };
            step_batch[n_active] = .{ .slot = sl, .pos0 = p1, .row0 = n_active, .rows = 1 };
            active_lanes[n_active] = l;
            active_depths[n_active] = d_steps;
            total_abs += commit_toks.len;
            n_active += 1;
        }
        if (n_active == 0) return;

        const bucket = scoreBucket(max_pos, x.w.config.dsa_topk);
        if (bucket > 0) try x.sc.ensureScoreLen(x.d, bucket);
        const n_splits: usize = if (total_abs <= 16 and max_pos > 128) st.mqa_splits else 1;
        key.n_active = @intCast(n_active);
        key.max_depth = @intCast(max_depth);
        key.score_bucket = bucket;
        key.n_splits = @intCast(n_splits);

        const pos0_dev = x.sc.dsa_pos_dev.ptr + kern.max_lanes * 4;
        const pos1_dev = x.sc.dsa_pos_dev.ptr + 2 * kern.max_lanes * 4;
        try x.upload(x.sc.ids.ptr, std.mem.sliceAsBytes(abs_toks[0..total_abs]));
        try x.upload(pos0_dev, std.mem.sliceAsBytes(pos0_host[0..n_active]));
        try x.upload(pos1_dev, std.mem.sliceAsBytes(pos1_host[0..n_active]));

        var dctx: DraftCtx = .{
            .x = x,
            .abs_batch = abs_batch[0..n_active],
            .step_batch = step_batch[0..n_active],
            .total_abs = total_abs,
            .max_depth = max_depth,
            .pos0_dev = pos0_dev,
            .pos1_dev = pos1_dev,
            .score_bucket = bucket,
            .n_splits = n_splits,
        };
        const fp = x.sc.dsa_scores.ptr;
        if (x.stage_timer != null) {
            try DraftCtx.run(&dctx, x.s);
        } else {
            _ = try x.draft_graphs.run(key, x.s, fp, .{ .ctx = &dctx, .run = DraftCtx.run });
        }

        for (0..n_active) |i| active_lanes[i].mtp_len += abs_batch[i].rows;
        if (max_depth == 0) return;

        var got_ids: [st.max_snap * kern.max_lanes]u32 = undefined;
        var got_probs: [st.max_snap * kern.max_lanes]f32 = undefined;
        const count = max_depth * kern.max_lanes;
        try x.s.synchronize();
        try x.draft_ids.download(0, std.mem.sliceAsBytes(got_ids[0..count]));
        try x.draft_probs.download(0, std.mem.sliceAsBytes(got_probs[0..count]));

        for (0..n_active) |i| {
            const l = active_lanes[i];
            for (0..active_depths[i]) |step| {
                try l.held.append(x.gpa, got_ids[step * kern.max_lanes + i]);
                try l.held_probs.append(x.gpa, got_probs[step * kern.max_lanes + i]);
            }
        }
    }

    fn probabilities(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const x = self(ptr);
        const l = x.lanes_map.getPtr(s) orelse return false;
        if (!x.use_mtp or l.held_probs.items.len < out.len) return false;
        var cum: f64 = 1.0;
        for (l.held_probs.items[0..out.len], out) |p, *v| {
            const pf: f64 = if (std.math.isFinite(p)) std.math.clamp(@as(f64, p), 0.0, 1.0) else 0.0;
            cum *= pf;
            v.* = cum;
        }
        return true;
    }

    fn dropLane(x: *Backend, s: *const Stream) void {
        if (x.pending_prefill) |pp| if (pp.stream == s) {
            x.pending_prefill = null;
        };
        if (x.lanes_map.fetchRemove(s)) |kv| {
            var l = kv.value;
            if (l.media) |m| m.deinit();
            x.free[l.slot] = true;
            l.rows.deinit(x.gpa);
            l.held.deinit(x.gpa);
            l.held_probs.deinit(x.gpa);
        }
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        self(ptr).dropLane(s);
    }
};
