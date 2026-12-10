//! Checkpoint bytes for one drafts-off prompt: the safetensors reader and the quantized linears.

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const hc = @import("cuda_hc.zig");
const qmm = @import("cuda_qmm.zig");
const gdn = @import("cuda_gdn.zig");

/// The served geometry, declared in shape.zig (this module's own file for it: see `flashnext_memory`).
const shape = @import("flashnext_memory").shape;

// The served geometry, Qwen4-35B-A3B's shape, re-exported under the names this family reads. It is declared once,
// in shape.zig, because the shader-free memory plan lives in another module (flashnext_memory) and must price the
// same numbers this loader sizes its buffers with.
pub const layers_n: usize = shape.layers_n;
pub const linear_n: usize = shape.linear_n;
pub const attn_n: usize = shape.attn_n;
pub const dims: usize = shape.dims;
pub const streams: usize = shape.streams;
pub const wide: usize = shape.wide;
pub const low: usize = shape.low;
pub const eps: f32 = shape.eps;
pub const vocab: usize = shape.vocab;
pub const experts_n: usize = shape.experts_n;
pub const slots: usize = shape.slots;
pub const moe_w: usize = shape.moe_w;
/// The shared expert's width: its own constant, never `moe_w`. A learned pocket (`cuda_config.zig`'s
/// `tensorfold_learned_neurons`) widens the shared expert alone, so the two are equal only by coincidence.
pub const shared_w: usize = shape.shared_w;
pub const block_bytes: usize = 160 * 4;
pub const tile: usize = 16;
pub const q_heads: usize = shape.q_heads;
pub const kv_heads: usize = shape.kv_heads;
pub const head_dim: usize = shape.head_dim;
pub const index_heads: usize = shape.index_heads;
pub const index_dim: usize = shape.index_dim;
pub const half: usize = shape.half;
/// An attention projection row and its out row, derived in shape.zig from the head counts above.
pub const proj_n: usize = shape.proj_n;
pub const out_k: usize = shape.out_k;
/// Chunks of 512 keys a row's attention reads at most at `index_top_max`: 8,196 selected ids plus a tail, or
/// the 8,195 dense ones. Buffers are sized by these; the served width is `Qsa`'s, resolved at open.
pub const nch: usize = (index_top_max * index_ratio + index_ratio + 511) / 512;
pub const dense_nch: usize = ((index_top_max + 1) * index_ratio - 1 + 511) / 512;
/// The block indexer (QSA): keys pooled in blocks of 4, a row past `index_top` complete blocks reads its
/// `index_top` best unless `--indexer-top-k` says otherwise.
pub const index_ratio: usize = shape.index_ratio;
pub const index_top: usize = shape.index_top;
pub const index_top_max: usize = shape.index_top_max;
/// A row's key list: the budget's keys plus a tail of up to ratio - 1 (attention.AttnScratch.idw).
pub const index_idw: usize = index_top * index_ratio + index_ratio;
pub const index_idw_max: usize = index_top_max * index_ratio + index_ratio;
/// Keys a dense row reads at most before selection starts: (top + 1) x ratio - 1.
pub const dense_keys: usize = (index_top + 1) * index_ratio - 1;
pub const dense_keys_max: usize = (index_top_max + 1) * index_ratio - 1;

/// The served selection width, resolved once at open from the checkpoint's `indexer_budget` or
/// `--indexer-top-k`: a hard top-k of `top` compressed blocks, `idw` key ids a row lists, `dense_keys` the
/// most a row reads before selection starts, and the 512-key chunk stride the merge and chunk kernels use.
/// Buffers are sized for `index_top_max`; every launch takes this value, so one build serves any width.
pub const Qsa = struct {
    top: usize,
    idw: usize,
    dense_keys: usize,
    chunks: usize,

    pub const default: Qsa = .{
        .top = shape.index_top,
        .idw = shape.index_top * shape.index_ratio + shape.index_ratio,
        .dense_keys = (shape.index_top + 1) * shape.index_ratio - 1,
        .chunks = ((shape.index_top + 1) * shape.index_ratio - 1 + 511) / 512,
    };

    /// `top` blocks: the value the select and score kernels take.
    pub fn resolve(top: usize) !Qsa {
        const ratio = shape.index_ratio;
        if (top == 0 or top > shape.index_top_max) return error.IndexerTopKOutOfRange;
        const keys = (top + 1) * ratio - 1;
        return .{
            .top = top,
            .idw = top * ratio + ratio,
            .dense_keys = keys,
            .chunks = (keys + 511) / 512,
        };
    }

    /// `budget` tokens, the checkpoint's and llama.cpp's unit: a multiple of the compress ratio.
    pub fn fromBudget(budget: usize) !Qsa {
        if (budget == 0 or budget % shape.index_ratio != 0) return error.IndexerTopKBudget;
        return resolve(budget / shape.index_ratio);
    }
};
/// The model's window (config max_position_embeddings).
pub const window: usize = shape.window;
pub const ple_layer: usize = 1;
pub const inj_stride: usize = 16;
pub const wts_stride: usize = 48;
pub const ple_tail_n: usize = 9;
pub const state_n: usize = gdn.nv * gdn.dv * gdn.dk;
pub const hc_sk: usize = 32;
pub const out_sk: usize = 8;

pub const pack_symbol: [:0]const u8 = "_ZN15tf_experts_pack11pack_kernelILi1EEEvPKjPKtS4_Pjiiiiii";
pub const plan_symbol: [:0]const u8 = "_ZN10tf_experts11plan_kernelEPKiiiiPiS2_S2_";
pub const up_symbol: [:0]const u8 = "_ZN10tf_experts13expert_kernelILi32ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
pub const down_symbol: [:0]const u8 = "_ZN10tf_experts13expert_kernelILi32ELi1ELi0ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";

const Tensor = core.safetensors.Tensor;

const Held = struct { rel: []u8, file: Shard };

/// MADV_WILLNEED over `bytes` one 128 KiB readahead window a call: one call over a whole tensor reads its first window.
fn prefetch(bytes: []const u8) void {
    if (@import("builtin").os.tag != .linux or bytes.len == 0) return;
    const page = std.heap.pageSize();
    const step = 128 << 10;
    const lo = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), page);
    const hi = std.mem.alignForward(usize, @intFromPtr(bytes.ptr) + bytes.len, page);
    var at = lo;
    while (at < hi) : (at += step) _ = std.os.linux.madvise(@ptrFromInt(at), @min(step, hi - at), std.os.linux.MADV.WILLNEED);
}

/// One mapped shard: core.safetensors.File.
const Shard = struct {
    f: core.safetensors.File,
    io: std.Io,

    fn load(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Shard {
        return .{ .f = try core.safetensors.File.open(gpa, io, path), .io = io };
    }

    fn close(self: *Shard) void {
        // A shard may mix loaded tensors with the n-gram table still read at runtime.
        if (!runtimePages(self.f.names.keys())) self.f.release(std.heap.page_allocator); // no keep list: scratch unused
        self.f.close(self.io);
    }

    fn get(self: *const Shard, name: []const u8) ?Tensor {
        return self.f.get(name);
    }
};

fn runtimePages(names: []const []const u8) bool {
    for (names) |name| if (std.mem.indexOf(u8, name, ".ple_embedding.ngram_embedding.") != null) return true;
    return false;
}

/// The final load-only sweep excludes the n-gram table's live mappings.
pub fn dropPageCache(io: std.Io, dir: []const u8, keep: anytype) void {
    core.checkpoint.cache.directory(io, dir, keep);
}

pub const Store = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    parsed: std.json.Parsed(std.json.Value),
    rel: []u8 = &.{},
    file: ?Shard = null,
    held: std.ArrayList(Held) = .empty, // as many shards as one layer's borrowed planes span (no fixed cap)
    /// Pinned upload staging for this store's loaders, grown on demand; freed by dropStaging or deinit.
    staging: ?cuda.HostBuffer = null,
    /// Shards a load already opened, kept open until it ends (loaded or deinit): reopening one parses its header again.
    released: std.ArrayList(Held) = .empty,
    norm_offset: f32 = 0,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Store {
        const index = try std.fs.path.join(gpa, &.{ dir, "model.safetensors.index.json" });
        defer gpa.free(index);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, index, gpa, .limited(1 << 26));
        defer gpa.free(text);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        errdefer parsed.deinit();
        _ = try core.safetensors.index.weightMap(parsed.value);
        return .{ .gpa = gpa, .io = io, .dir = dir, .parsed = parsed };
    }

    /// Infer one checkpoint-wide convention from every decoder HC norm, never from the final mixer's outlier.
    pub fn detectNorms(self: *Store) !void {
        var means: [layers_n]f64 = undefined;
        var buf: [160]u8 = undefined;
        for (0..layers_n) |i| {
            const name = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{i});
            const values = try asF32(self.gpa, try self.tensor(name));
            defer self.gpa.free(values);
            if (values.len != wide) return error.UnexpectedTensor;
            var sum: f64 = 0;
            for (values) |v| {
                if (!std.math.isFinite(v)) return error.InvalidNormConvention;
                sum += v;
            }
            means[i] = sum / @as(f64, @floatFromInt(values.len));
        }
        self.norm_offset = try @import("cuda_norms.zig").offset(layers_n, means);
    }

    pub fn normScale(self: *const Store, gpa: std.mem.Allocator, t: Tensor) ![]f32 {
        const values = try asF32(gpa, t);
        errdefer gpa.free(values);
        for (values) |*v| {
            if (!std.math.isFinite(v.*)) return error.InvalidNormConvention;
            v.* += self.norm_offset;
        }
        return values;
    }

    pub fn deinit(self: *Store) void {
        self.dropStaging();
        self.release();
        self.held.deinit(self.gpa);
        self.closeReleased();
        self.released.deinit(self.gpa);
        self.closeFile();
        self.parsed.deinit();
    }

    /// `len` bytes of the store's pinned staging, grown (reallocated) when a larger request comes.
    pub fn pinned(self: *Store, d: *const cuda.Driver, len: usize) ![]align(16) u8 {
        if (self.staging) |p| if (p.d == d and p.bytes.len >= len) return p.bytes[0..len];
        self.dropStaging();
        self.staging = try cuda.HostBuffer.alloc(d, len);
        return self.staging.?.bytes[0..len];
    }

    /// Frees the pinned staging, if any (a loader calls it once its layers are on the device).
    pub fn dropStaging(self: *Store) void {
        if (self.staging) |*p| p.free();
        self.staging = null;
    }

    /// A finished load: the pinned staging freed, borrowed planes released, every open shard closed.
    pub fn loaded(self: *Store) void {
        self.dropStaging();
        self.release();
        self.closeReleased();
        self.closeFile();
    }

    /// Borrowers expire here; their shards stay open, pages dropped, until the load ends (or close if not kept).
    pub fn release(self: *Store) void {
        for (self.held.items) |h| {
            // the borrowers' pages leave this process (their bytes are copied), except the n-gram table's (Shard.close)
            if (!runtimePages(h.file.f.names.keys())) h.file.f.release(self.gpa);
            self.released.append(self.gpa, h) catch {
                var kept = h.file;
                kept.close();
                self.gpa.free(h.rel);
            };
        }
        self.held.clearRetainingCapacity();
    }

    fn closeReleased(self: *Store) void {
        for (self.released.items) |*h| {
            h.file.close();
            self.gpa.free(h.rel);
        }
        self.released.clearRetainingCapacity();
    }

    /// The held shards as core.direct_gather reads them: each one's path and mapping.
    pub fn sources(self: *const Store, out: []core.direct_gather.Source) ![]core.direct_gather.Source {
        if (self.held.items.len > out.len) return error.TooManySources;
        for (self.held.items, out[0..self.held.items.len]) |h, *o| o.* = .{ .path = h.file.f.path, .memory = h.file.f.map.memory };
        return out[0..self.held.items.len];
    }

    /// hold, the tensor's pages read ahead: only for a reader that copies all of it (the one-GPU threaded loader).
    pub fn holdAhead(self: *Store, requested: []const u8) !Tensor {
        const t = try self.hold(requested);
        prefetch(t.bytes);
        return t;
    }

    pub fn hold(self: *Store, requested: []const u8) !Tensor {
        var mapped: [512]u8 = undefined;
        const key = try self.resolveKey(requested, &mapped);
        const file = try self.shard(key);
        for (self.held.items) |*h| {
            if (std.mem.eql(u8, h.rel, file)) return h.file.get(key) orelse return error.MissingTensor;
        }
        try self.held.ensureUnusedCapacity(self.gpa, 1);
        for (self.released.items, 0..) |cached, i| {
            if (std.mem.eql(u8, cached.rel, file)) {
                self.held.appendAssumeCapacity(cached);
                _ = self.released.swapRemove(i);
                return self.held.items[self.held.items.len - 1].file.get(key) orelse return error.MissingTensor;
            }
        }
        self.held.appendAssumeCapacity(try self.openShard(file));
        return self.held.items[self.held.items.len - 1].file.get(key) orelse {
            std.debug.print("absent {s}\n", .{key});
            return error.MissingTensor;
        };
    }

    pub fn closeFile(self: *Store) void {
        if (self.file) |*f| f.close();
        self.file = null;
        if (self.rel.len != 0) self.gpa.free(self.rel);
        self.rel = &.{};
    }

    pub fn resolveKey(self: *const Store, requested: []const u8, buf: []u8) ![]const u8 {
        const wm = self.parsed.value.object.get("weight_map") orelse return error.MissingTensor;
        if (wm.object.contains(requested)) return requested;
        const aliases = .{
            .{ "language_model.model.", "model.language_model." },
            .{ "language_model.lm_head.", "lm_head." },
            .{ "language_model.mtp.", "mtp." },
        };
        inline for (aliases) |pair| {
            if (std.mem.startsWith(u8, requested, pair[0])) {
                const name = try std.fmt.bufPrint(buf, "{s}{s}", .{ pair[1], requested[pair[0].len..] });
                if (wm.object.contains(name)) return name;
            }
        }
        // A silent miss is the hardest kind to explain from a log: TF_FLASHNEXT_TRACE_MISSING names each one as it is asked.
        if (std.c.getenv("TF_FLASHNEXT_TRACE_MISSING") != null) std.debug.print("unresolved {s}\n", .{requested});
        return error.MissingTensor;
    }

    fn shard(self: *Store, key: []const u8) ![]const u8 {
        const wm = self.parsed.value.object.get("weight_map") orelse return error.MissingTensor;
        const v = wm.object.get(key) orelse {
            std.debug.print("missing {s}\n", .{key});
            return error.MissingTensor;
        };
        return v.string;
    }

    /// `file` (relative to the checkpoint) opened, its header parsed, with its own copy of the name.
    fn openShard(self: *Store, file: []const u8) !Held {
        const rel = try self.gpa.dupe(u8, file);
        errdefer self.gpa.free(rel);
        const path = try std.fs.path.join(self.gpa, &.{ self.dir, file });
        defer self.gpa.free(path);
        return .{ .rel = rel, .file = try Shard.load(self.gpa, self.io, path) };
    }

    /// Switches shards through `released`: the next one taken from there or opened, the current one parked there.
    fn use(self: *Store, key: []const u8) !void {
        const file = try self.shard(key);
        if (self.file != null and std.mem.eql(u8, file, self.rel)) return;
        try self.released.ensureUnusedCapacity(self.gpa, 1);
        const next: Held = for (self.released.items, 0..) |cached, i| {
            if (std.mem.eql(u8, cached.rel, file)) break self.released.swapRemove(i);
        } else try self.openShard(file);
        if (self.file) |*f| {
            // its pages dropped as close drops them: the n-gram table's stay
            if (!runtimePages(f.f.names.keys())) f.f.release(self.gpa);
            self.released.appendAssumeCapacity(.{ .rel = self.rel, .file = f.* });
        }
        self.rel = next.rel;
        self.file = next.file;
    }

    pub fn tensor(self: *Store, requested: []const u8) !Tensor {
        var mapped: [512]u8 = undefined;
        const key = try self.resolveKey(requested, &mapped);
        try self.use(key);
        return self.file.?.get(key) orelse {
            std.debug.print("absent {s}\n", .{key});
            return error.MissingTensor;
        };
    }

    /// Check the exact or compatibility name without mapping its shard.
    pub fn has(self: *const Store, requested: []const u8) bool {
        var mapped: [512]u8 = undefined;
        _ = self.resolveKey(requested, &mapped) catch return false;
        return true;
    }

    /// Checkpoint-reader adapter: the borrowed tensor stays mapped until release().
    pub fn get(self: *Store, key: []const u8) !Tensor {
        return self.hold(key);
    }

    pub fn copyOf(self: *Store, key: []const u8) ![]u8 {
        const t = try self.tensor(key);
        const out = try self.gpa.alloc(u8, t.bytes.len);
        @memcpy(out, t.bytes);
        return out;
    }
};

pub const Face = struct {
    w: []const u8,
    s: []const u8,
    b: []const u8,
    n: usize,
    k: usize,
    routed: bool,
};

pub const Q4 = @import("cuda_projection.zig").Projection;
const HcFp8 = @import("cuda_hc_fp8.zig").Pair;

pub const HcW = struct {
    scale: cuda.DeviceBuffer,
    down: Q4,
    up: Q4,
    n_down: usize,
    has_inj: usize,
    /// TF_FLASHNEXT_HC_FP8: this branch's two input-mix tables as FP8 e4m3 (`cuda_hc_fp8.zig`). Null
    /// unless the flag names an artifact, and then `down`/`up` are empty: the bf16 matrices are not
    /// loaded at all, and the read-out takes its FP8 branch on this field
    /// (`cuda_batch_hc.readoutNative`, `cuda_batch.readoutKeep`, `cuda_batch_hc.fuses`).
    fp8: ?HcFp8 = null,

    pub fn free(self: *HcW) void {
        self.scale.free();
        self.down.free();
        self.up.free();
        if (self.fp8) |*p| p.free();
    }
};

pub fn linearLayer(layer: usize) bool {
    return layer % 4 != 3;
}

pub fn linearIndex(layer: usize) usize {
    return layer - layer / 4;
}

pub fn attnIndex(layer: usize) usize {
    return layer / 4;
}

pub const toBf16 = core.bf16_round.bits;

pub fn promote(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn cint(v: usize) c_int {
    return @intCast(v);
}

pub fn cat(gpa: std.mem.Allocator, parts: []const []const u8) ![]u8 {
    var n: usize = 0;
    for (parts) |p| n += p.len;
    const out = try gpa.alloc(u8, n);
    var at: usize = 0;
    for (parts) |p| {
        @memcpy(out[at..][0..p.len], p);
        at += p.len;
    }
    return out;
}

/// A tensor the engine leaves off the device: the n-gram tables, the draft head and the vision tower.
pub fn hostOnly(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".ple_embedding.ngram_embedding.") != null or
        std.mem.startsWith(u8, name, "language_model.mtp.") or
        std.mem.startsWith(u8, name, "mtp.") or
        std.mem.startsWith(u8, name, "model.visual.") or
        std.mem.startsWith(u8, name, "vision_tower.");
}

/// The checkpoint's tensor bytes the engine uploads, every shard the index names read for its header alone.
pub fn deviceBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    var store = try Store.open(gpa, io, dir);
    defer store.deinit();
    const wm = store.parsed.value.object.get("weight_map") orelse return error.MissingTensor;
    var files: std.StringHashMapUnmanaged(void) = .empty;
    defer files.deinit(gpa);
    var it = wm.object.iterator();
    while (it.next()) |kv| try files.put(gpa, kv.value_ptr.string, {});
    var total: u64 = 0;
    var fi = files.keyIterator();
    while (fi.next()) |rel| {
        const path = try std.fs.path.join(gpa, &.{ dir, rel.* });
        defer gpa.free(path);
        var sh = try Shard.load(gpa, io, path);
        defer sh.close();
        var ni = sh.f.names.iterator();
        while (ni.next()) |e| {
            if (!hostOnly(e.key_ptr.*)) total += e.value_ptr.end - e.value_ptr.begin;
        }
    }
    return total;
}

pub fn asF32(gpa: std.mem.Allocator, t: Tensor) ![]f32 {
    if (t.rank != 1) return error.UnexpectedTensor;
    const out = try gpa.alloc(f32, t.dim(0));
    errdefer gpa.free(out);
    if (t.dtype == .f32 and t.bytes.len == out.len * 4) {
        for (out, 0..) |*o, i| o.* = @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little));
    } else if (t.dtype == .bf16 and t.bytes.len == out.len * 2) {
        for (out, 0..) |*o, i| o.* = promote(std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little));
    } else return error.UnexpectedTensor;
    return out;
}

pub fn uploadQ4(gpa: std.mem.Allocator, driver: *cuda.Driver, words: []const u8, scales: []const u8, biases: []const u8, n: usize, k8: usize) !Q4 {
    var lane = try qmm.pack(gpa, words, scales, biases, n, k8);
    defer lane.deinit(gpa);
    var w = try cuda.DeviceBuffer.fromHost(driver, lane.weight);
    errdefer w.free();
    var s = try cuda.DeviceBuffer.fromHost(driver, lane.scales);
    errdefer s.free();
    const b = try cuda.DeviceBuffer.fromHost(driver, lane.biases);
    return .{ .w = w, .s = s, .b = b, .n = n, .k = k8 * 8 };
}

pub fn uploadTiled(gpa: std.mem.Allocator, driver: *cuda.Driver, words: []const u8, scales: []const u8, biases: []const u8, n: usize, k8: usize) !Q4 {
    const kg = k8 / 4;
    const tiled = try hc.tileWords(gpa, words, n, k8);
    defer gpa.free(tiled);
    const ts = try hc.transposeBf16(gpa, scales, n, kg);
    defer gpa.free(ts);
    const tb = try hc.transposeBf16(gpa, biases, n, kg);
    defer gpa.free(tb);
    var w = try cuda.DeviceBuffer.fromHost(driver, tiled);
    errdefer w.free();
    var s = try cuda.DeviceBuffer.fromHost(driver, ts);
    errdefer s.free();
    const b = try cuda.DeviceBuffer.fromHost(driver, tb);
    return .{ .w = w, .s = s, .b = b, .n = n, .k = k8 * 8 };
}

pub fn join3(gpa: std.mem.Allocator, store: *Store, buf: []u8, prefix: []const u8, name: []const u8) !struct { w: []u8, s: []u8, b: []u8 } {
    const w = try store.copyOf(try std.fmt.bufPrint(buf, "{s}{s}.weight", .{ prefix, name }));
    errdefer gpa.free(w);
    const s = try store.copyOf(try std.fmt.bufPrint(buf, "{s}{s}.scales", .{ prefix, name }));
    errdefer gpa.free(s);
    const b = try store.copyOf(try std.fmt.bufPrint(buf, "{s}{s}.biases", .{ prefix, name }));
    return .{ .w = w, .s = s, .b = b };
}

pub fn loadHc(gpa: std.mem.Allocator, driver: *cuda.Driver, store: *Store, prefix: []const u8, inject: bool) !HcW {
    // TF_FLASHNEXT_HC_FP8: a per-layer branch's two input mixes from the artifact, not from the
    // checkpoint. Decided before the dtype probe so the bf16 matrices are never read, let alone
    // uploaded -- the read-out mixers and the MTP's branches do not match `spec` and load as shipped.
    if (@import("cuda_hc_fp8.zig").dirFromEnv()) |dir| if (@import("cuda_hc_fp8.zig").spec(prefix)) |arm|
        return loadFp8Hc(gpa, driver, store, dir, arm, prefix, inject);
    var buf: [180]u8 = undefined;
    const down_name = try std.fmt.bufPrint(&buf, "{s}.input_mix_weight_down.weight", .{prefix});
    const down_tensor = try store.tensor(down_name);
    if (down_tensor.dtype == .bf16) return loadDenseHc(gpa, driver, store, prefix, inject);
    const down = try join3(gpa, store, &buf, prefix, ".input_mix_weight_down");
    defer gpa.free(down.w);
    defer gpa.free(down.s);
    defer gpa.free(down.b);
    const up = try join3(gpa, store, &buf, prefix, ".input_mix_weight_up");
    defer gpa.free(up.w);
    defer gpa.free(up.s);
    defer gpa.free(up.b);
    const gamma = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.hc_norm.weight", .{prefix}));
    const scale = try store.normScale(gpa, gamma);
    defer gpa.free(scale);
    if (scale.len != wide) return error.UnexpectedTensor;
    var n: usize = low;
    var words: []u8 = undefined;
    var scales: []u8 = undefined;
    var biases: []u8 = undefined;
    var inj_w: []u8 = &.{};
    var inj_s: []u8 = &.{};
    var inj_b: []u8 = &.{};
    if (inject) {
        const inj = try join3(gpa, store, &buf, prefix, ".block_inject_weight");
        inj_w = inj.w;
        inj_s = inj.s;
        inj_b = inj.b;
        n = low + 4;
        words = try cat(gpa, &.{ down.w, inj.w });
        scales = try cat(gpa, &.{ down.s, inj.s });
        biases = try cat(gpa, &.{ down.b, inj.b });
    } else {
        words = try gpa.dupe(u8, down.w);
        scales = try gpa.dupe(u8, down.s);
        biases = try gpa.dupe(u8, down.b);
    }
    defer gpa.free(words);
    defer gpa.free(scales);
    defer gpa.free(biases);
    defer if (inject) gpa.free(inj_w);
    defer if (inject) gpa.free(inj_s);
    defer if (inject) gpa.free(inj_b);
    const k8 = wide / 8;
    if (words.len != n * k8 * 4) return error.UnexpectedTensor;
    var down_q = try uploadTiled(gpa, driver, words, scales, biases, n, k8);
    errdefer down_q.free();
    var up_q = try uploadTiled(gpa, driver, up.w, up.s, up.b, wide, low / 8);
    errdefer up_q.free();
    const scale_b = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(scale));
    return .{ .scale = scale_b, .down = down_q, .up = up_q, .n_down = n, .has_inj = @intFromBool(inject) };
}

fn loadDenseHc(gpa: std.mem.Allocator, driver: *cuda.Driver, store: *Store, prefix: []const u8, inject: bool) !HcW {
    const projection = @import("cuda_projection.zig");
    var buf: [200]u8 = undefined;
    const n = low + if (inject) streams else @as(usize, 0);
    const data = try gpa.alloc(u8, n * wide * 2);
    defer gpa.free(data);
    const down = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.input_mix_weight_down.weight", .{prefix}));
    if (!down.is(.bf16, &.{ low, wide }) or down.bytes.len != low * wide * 2) return error.UnexpectedTensor;
    @memcpy(data[0..down.bytes.len], down.bytes);
    if (inject) {
        const inj = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.block_inject_weight.weight", .{prefix}));
        if (!inj.is(.bf16, &.{ streams, wide }) or inj.bytes.len != streams * wide * 2) return error.UnexpectedTensor;
        @memcpy(data[low * wide * 2 ..], inj.bytes);
    }
    var dq = try projection.dense(gpa, driver, .{ .dtype = .bf16, .rank = 2, .shape = .{ n, wide, 1, 1, 1 }, .bytes = data });
    errdefer dq.free();
    const up = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.input_mix_weight_up.weight", .{prefix}));
    if (!up.is(.bf16, &.{ wide, low })) return error.UnexpectedTensor;
    var uq = try projection.dense(gpa, driver, up);
    errdefer uq.free();
    const gamma = try store.normScale(gpa, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.hc_norm.weight", .{prefix})));
    defer gpa.free(gamma);
    if (gamma.len != wide) return error.UnexpectedTensor;
    const scale = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(gamma));
    return .{ .scale = scale, .down = dq, .up = uq, .n_down = n, .has_inj = @intFromBool(inject) };
}

/// One line for the whole FP8 arm rather than 96: the load loop is single-threaded, so a plain flag
/// is enough, and a per-branch line would bury the rest of the load log.
var fp8_announced = false;

/// A per-layer branch out of `dir`'s FP8 artifact: the two input-mix tables and the norm's gamma.
///
/// The bf16 pair is not loaded: the arm exists to halve a stream, and holding 1.26 GB of bf16 beside
/// the codes would spend the memory it saves. `inject` is required because the artifact's down table
/// is the engine's `n_down = low + streams` rows -- the checkpoint's 320 mix rows with the branch's
/// 4 `block_inject_weight` rows appended.
fn loadFp8Hc(gpa: std.mem.Allocator, driver: *cuda.Driver, store: *Store, dir: []const u8, arm: @import("cuda_hc_fp8.zig").Spec, prefix: []const u8, inject: bool) !HcW {
    var buf: [200]u8 = undefined;
    if (!inject) {
        std.log.err("flashnext: TF_FLASHNEXT_HC_FP8's down table is the layer's mix and inject rows together; {s} loads without inject", .{prefix});
        return error.HcFp8InjectRequired;
    }
    const gamma = try store.normScale(gpa, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.hc_norm.weight", .{prefix})));
    defer gpa.free(gamma);
    if (gamma.len != wide) return error.UnexpectedTensor;
    const n = low + streams;
    var pair = try @import("cuda_hc_fp8.zig").load(gpa, store.io, driver, dir, arm, n, wide, low);
    errdefer pair.free();
    if (!fp8_announced) {
        fp8_announced = true;
        std.log.info("flashnext: hyper-connection input mixes armed from {s}: {d} x {d} and {d} x {d} per branch in FP8 e4m3, {d:.1} MB a branch of codes and row scales, read in one K slice; the bf16 matrices are not loaded", .{
            dir, n, wide, wide, low, @as(f64, @floatFromInt(pair.bytes)) / 1e6,
        });
    }
    const scale = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(gamma));
    return .{
        .scale = scale,
        .down = Q4.empty(driver),
        .up = Q4.empty(driver),
        .n_down = n,
        .has_inj = 1,
        .fp8 = pair,
    };
}

pub fn stitch(gpa: std.mem.Allocator, store: *Store, prefix: []const u8, names: []const []const u8) !struct { w: []u8, s: []u8, b: []u8, n: usize } {
    var buf: [180]u8 = undefined;
    var ws: [6][]u8 = undefined;
    var ss: [6][]u8 = undefined;
    var bs: [6][]u8 = undefined;
    var n: usize = 0;
    for (names, 0..) |part, i| {
        const got = try join3(gpa, store, &buf, prefix, part);
        ws[i] = got.w;
        ss[i] = got.s;
        bs[i] = got.b;
        n += 1;
    }
    defer for (0..n) |i| {
        gpa.free(ws[i]);
        gpa.free(ss[i]);
        gpa.free(bs[i]);
    };
    return .{ .w = try cat(gpa, ws[0..n]), .s = try cat(gpa, ss[0..n]), .b = try cat(gpa, bs[0..n]), .n = n };
}

test {
    _ = @import("cuda_prompt_wt_test.zig");
}

test "Flash Next load cache: a mixed PLE shard keeps its runtime pages" {
    try std.testing.expect(runtimePages(&.{ "language_model.model.norm.weight", "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight" }));
    try std.testing.expect(!runtimePages(&.{ "language_model.model.norm.weight", "language_model.mtp.norm.weight" }));
}
