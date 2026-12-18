//! NemoChonk (Mistral 5 Nano 95B-A7B, model_type = "mistral_large5") native CUDA registration (SM 12.1 only).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const st = @import("state.zig");
const be = @import("backend.zig");

pub const model_type = "mistral_large5";
pub const formats: []const []const u8 = &.{"mxfp4"};
pub const default_context: i64 = 32768;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = be.prompt_rows;
pub const snap_lookahead: u32 = 0;
pub const explains_open = true;

pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };

pub const Options = struct {
    context: usize,
    drafts: bool = true,
    mtp_drafts: ?u32 = null,
    segments: usize = 1,
    slide: bool = false,
    lanes: u32 = 4,
    lanes_fixed: bool = false,
    room: ?Room = null,
};

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    target: *be.Backend,
};

const Owned = struct {
    gpa: std.mem.Allocator,
    w: wts.Weights,
    k: kern.Kernels,
    s: cuda.Stream,
    b: be.Backend,
};

fn fit(room: u64, asked: u32, fixed: bool, per_slot: u64, scratch_bytes: u64) !usize {
    const max_lanes: usize = 8;
    if (fixed and asked > max_lanes) return error.ParallelPastRound;
    var n = std.math.clamp(@as(usize, asked), 1, max_lanes);
    while (scratch_bytes + per_slot * @as(u64, n) > room) : (n -= 1) {
        if (fixed) return error.ParallelPastMemory;
        if (n == 1) return error.NoStreamFits;
    }
    return n;
}

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    if (kernels != null) return error.CapturedKernels;
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .w = undefined, .k = undefined, .s = undefined, .b = undefined };
    own.k = try kern.Kernels.load(ctx);
    errdefer own.k.deinit();
    own.s = try cuda.Stream.init(ctx.d, false);
    errdefer own.s.deinit();
    own.w = try wts.load(gpa, io, ctx.d, &own.k, own.s, dir, o.drafts);
    errdefer own.w.deinit();

    const context = @min(o.context, own.w.config.max_position_embeddings);
    const has_mtp = o.drafts and own.w.mtp != null;
    const per_slot = st.Slot.bytesPerSlot(&own.w.config, context, has_mtp);
    const scratch_est: u64 = 1024 << 20;
    const room: u64 = if (o.room) |r| r.read(r.ctx) orelse 0 else std.math.maxInt(u64);
    const n = try fit(room, o.lanes, o.lanes_fixed, per_slot, scratch_est);

    own.b = try be.Backend.init(gpa, ctx.d, &own.w, &own.k, own.s, context, n, o.drafts, o.mtp_drafts);
    errdefer own.b.deinit();
    return .{
        .backend = own.b.backend(),
        .facts = own.b.facts(),
        .rows = be.max_window,
        .stream_bytes = @intCast(per_slot),
        .free_streams = @intCast(n),
        .ctx = own,
        .deinit = release,
        .target = &own.b,
    };
}

fn target(ptr: *anyopaque) *be.Backend {
    return @ptrCast(@alignCast(ptr));
}

pub fn snap_bytes(ptr: *anyopaque, at: u32) u64 {
    return target(ptr).snapBytes(at);
}

pub fn snap_save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    return @ptrCast(try target(ptr).saveState(owner, at));
}

pub fn snap_restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
    return target(ptr).restoreState(owner, @ptrCast(@alignCast(saved)));
}

pub fn snap_drop(ptr: *anyopaque, saved: *anyopaque) void {
    target(ptr).dropState(@ptrCast(@alignCast(saved)));
}

pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.UnsupportedNemoChonkSm => "NemoChonk (mistral_large5) is only supported on NVIDIA GB10 (SM 12.1) in this build",
        error.MissingParamsJson, error.UnsupportedNemoChonkConfig => "invalid or unsupported Mistral params.json for NemoChonk",
        error.UnsupportedNemoChonkGeometry => "this mistral_large5 checkpoint's geometry is not supported by the NemoChonk SM 12.1 kernels",
        error.NemoChonkTextOnly => "NemoChonk vision input is not supported yet; serve without --vision and send text-only messages",
        error.PastContext => "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
        error.NoFreeSlot => "every stream's caches are in use: retry once another request ends",
        error.NoDraftHead => "this NemoChonk checkpoint has no MTP draft head loaded",
        error.StructuresUnsupported => "structured output grammar masks are not built for NemoChonk on CUDA yet",
        error.CapturedKernels => "NemoChonk runs on native SM 12.1 kernels: unset TENSORFOLD_CUDA_KERNELS",
        error.ParallelPastRound => "--parallel: NemoChonk on CUDA holds at most 8 concurrent streams",
        error.ParallelPastMemory => "--parallel: the CUDA memory budget fits fewer NemoChonk streams than asked; lower --parallel or --context",
        error.NoStreamFits => "the CUDA memory budget fits no NemoChonk stream after the weights: lower --context or free device memory",
        else => null,
    };
}

fn release(p: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(p));
    own.b.deinit();
    own.w.deinit();
    own.s.deinit();
    own.k.deinit();
    own.gpa.destroy(own);
}

test "prompt cache hooks match store vtable signature" {
    const pc: struct {
        bytes: *const fn (*anyopaque, u32) u64,
        save: *const fn (*anyopaque, ?*anyopaque, u32) anyerror!*anyopaque,
        restore: *const fn (*anyopaque, ?*anyopaque, *anyopaque) anyerror!void,
        drop: *const fn (*anyopaque, *anyopaque) void,
    } = .{ .bytes = snap_bytes, .save = snap_save, .restore = snap_restore, .drop = snap_drop };
    try std.testing.expect(@intFromPtr(pc.save) != 0);
}

test "nemochonk refusals are worded cleanly" {
    for ([_]anyerror{
        error.UnsupportedNemoChonkSm,
        error.MissingParamsJson,
        error.UnsupportedNemoChonkGeometry,
        error.NemoChonkTextOnly,
        error.PastContext,
        error.NoFreeSlot,
    }) |e| try std.testing.expect(explain(null, e) != null);
    try std.testing.expect(explain(null, error.OutOfMemory) == null);
}
