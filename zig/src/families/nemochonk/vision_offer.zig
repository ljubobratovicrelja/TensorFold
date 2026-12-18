//! NemoChonk's server-facing vision offer and image-row planning; the tower kernels live in vision.zig.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const cfg = @import("config.zig");
const tower_mod = @import("vision.zig");

const Allocator = std.mem.Allocator;

pub const Tower = tower_mod.Tower;
pub const Grid = tower_mod.Grid;
pub const weightBytes = tower_mod.weightBytes;
pub const scratchBytes = tower_mod.scratchBytes;

/// --vision's limits for NemoChonk (the server passes its own --vision-image-tokens and --vision-max-images).
pub const Limits = struct { image_tokens: u32 = 4096, max_images: u32 = 4 };

/// What the server's image requests reach: the Pixtral processor (core/picture/pixtral) and the CUDA tower.
pub const Vision = struct {
    /// The server writes each image's row markers itself: the offer wraps nothing around the placeholder.
    pub const template_wraps = true;
    gpa: Allocator,
    io: std.Io,
    cfg: cfg.VisionConfig,
    tower: *Tower,
    limits: Limits,
    /// open/close are the image token (unused with template_wraps); image is the placeholder token.
    marks: struct { open: u32, image: u32, close: u32 },
    /// {image_token, image_break, image_end}: text that spells one stays text.
    mark_ids: [3]u32,
    /// The markers the server writes after each grid row and after the last.
    row_markers: struct { break_token: u32, end_token: u32 },

    pub fn init(gpa: Allocator, io: std.Io, c: cfg.VisionConfig, tower: *Tower, limits: Limits) !*Vision {
        const v = try gpa.create(Vision);
        v.* = .{
            .gpa = gpa,
            .io = io,
            .cfg = c,
            .tower = tower,
            .limits = limits,
            .marks = .{ .open = c.image_token, .image = c.image_token, .close = c.image_token },
            .mark_ids = .{ c.image_token, c.image_break, c.image_end },
            .row_markers = .{ .break_token = c.image_break, .end_token = c.image_end },
        };
        return v;
    }

    /// Destroys the Vision and the Tower it owns (do not free the tower separately).
    pub fn deinit(v: *Vision) void {
        v.tower.deinit();
        v.gpa.destroy(v);
    }

    /// An image's bytes -> patches (core.picture.pixtral) at most max_tokens; cols = gw / 2 for the server's rows.
    pub fn prepare(v: *Vision, a: Allocator, bytes: []const u8, max_tokens: u32) !struct {
        pixels: []f32,
        gh: u32,
        gw: u32,
        tokens: u32,
        cols: u32,
        hash: u64,
    } {
        const p = try core.picture.pixtral.prepare(v.io, a, bytes, .{
            .patch = v.cfg.patch,
            .merge = v.cfg.merge,
            .image_size = v.cfg.image_size,
        }, max_tokens);
        return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .cols = p.gw / 2, .hash = p.hash };
    }

    /// The words for a prepare error; null for error.ImageTooSmall (the server words that one itself).
    pub fn explain(err: anyerror) ?[]const u8 {
        if (err == error.ImageTooSmall) return null;
        return core.picture.pixtral.problem(err);
    }
};

/// How a prompt's images map onto the feature rows the tower encodes (pure host planning).
pub const Plan = struct {
    /// per prompt row: feature row index into the encoded features, -1 for text rows (also break/end marker rows)
    src: []i32,
    /// total feature rows the encoded images make
    rows: u32,
    grid: std.ArrayList(Grid) = .empty, // grids of the images to encode, in order
    pixels_off: std.ArrayList(usize) = .empty, // start offset into the concatenated pixels of each encoded image
};

fn freePlan(gpa: Allocator, p: *Plan) void {
    gpa.free(p.src);
    p.grid.deinit(gpa);
    p.pixels_off.deinit(gpa);
}

/// Plan a prompt's images: encode those ending after `from`; src maps each prompt row to a feature row (-1: text).
pub fn plan(gpa: Allocator, c: cfg.VisionConfig, prompt: []const u32, images: []const lanes.stream.Image, from: u32, max_rows: u32) !Plan {
    const src = try gpa.alloc(i32, prompt.len);
    errdefer gpa.free(src);
    @memset(src, -1);
    var p: Plan = .{ .src = src, .rows = 0 };
    errdefer {
        p.grid.deinit(gpa);
        p.pixels_off.deinit(gpa);
    }
    const patch_in: usize = 3 * c.patch * c.patch;
    var off: usize = 0;
    for (images) |img| {
        if (img.gh == 0 or img.gw == 0 or img.gh % 2 != 0 or img.gw % 2 != 0) return error.BadImagePlaceholders;
        const rows: usize = img.gh / 2;
        const cols: usize = img.gw / 2;
        if (cols == 0 or @as(u64, img.tokens) != @as(u64, rows) * cols) return error.BadImagePlaceholders;
        const span = rows * (cols + 1);
        const start: usize = img.at;
        if (start + span > prompt.len) return error.BadImagePlaceholders;
        for (0..rows) |r| {
            const row_at = start + r * (cols + 1);
            for (0..cols) |cc| {
                if (prompt[row_at + cc] != c.image_token) return error.BadImagePlaceholders;
            }
            const marker = prompt[row_at + cols];
            const want = if (r + 1 == rows) c.image_end else c.image_break;
            if (marker != want) return error.BadImagePlaceholders;
        }
        if (start + span <= @as(usize, from)) continue;
        if (@as(u64, p.rows) + img.tokens > @as(u64, max_rows)) return error.ImageBudget;
        const feat_base = p.rows;
        for (0..rows) |r| {
            const row_at = start + r * (cols + 1);
            for (0..cols) |cc| {
                const idx: i32 = @intCast(feat_base + @as(u32, @intCast(r * cols + cc)));
                src[row_at + cc] = idx;
            }
        }
        try p.grid.append(gpa, .{ .h = img.gh, .w = img.gw });
        try p.pixels_off.append(gpa, off);
        off += @as(usize, img.gh) * @as(usize, img.gw) * patch_in;
        p.rows += img.tokens;
    }
    return p;
}

/// One prompt pass's encoded image features and the plan that splices them into the trunk's rows.
pub const Media = struct {
    tower: *Tower,
    p: Plan,
    /// [p.rows, cfg.text_hidden] bf16 features (len 0 when p.rows == 0).
    features: cuda.DeviceBuffer,
    /// The concatenated patches of the encoded images (owned; freed in start or deinit).
    pixels: []f32,
    gpa: Allocator,

    /// Encode all planned images into `features` (Tower.encode synchronizes) and free `pixels`.
    pub fn start(self: *Media) !void {
        if (self.p.rows > 0) try self.tower.encode(self.pixels, self.p.grid.items, self.features.ptr);
        if (self.pixels.len > 0) {
            self.gpa.free(self.pixels);
            self.pixels = &.{};
        }
    }

    pub fn deinit(self: *Media) void {
        if (self.pixels.len > 0) self.gpa.free(self.pixels);
        self.features.free();
        freePlan(self.gpa, &self.p);
        self.gpa.destroy(self);
    }
};

/// Plan and encode the images of one prompt pass; the caller owns the returned Media until the pass finishes.
pub fn media(
    gpa: Allocator,
    d: *const cuda.Driver,
    tower: *Tower,
    c: cfg.VisionConfig,
    prompt: []const u32,
    images: []const lanes.stream.Image,
    from: u32,
    max_rows: u32,
) !*Media {
    var p = try plan(gpa, c, prompt, images, from, max_rows);
    var handed = false;
    errdefer if (!handed) freePlan(gpa, &p);
    const patch_in: usize = 3 * c.patch * c.patch;
    var total: usize = 0;
    for (p.grid.items) |g| total += @as(usize, g.h) * @as(usize, g.w) * patch_in;
    const pixels = try gpa.alloc(f32, total);
    errdefer if (!handed) gpa.free(pixels);
    var filled: usize = 0;
    for (images) |img| {
        const rows: usize = img.gh / 2;
        const cols: usize = img.gw / 2;
        if (@as(usize, img.at) + rows * (cols + 1) <= @as(usize, from)) continue;
        const n = @as(usize, img.gh) * @as(usize, img.gw) * patch_in;
        if (img.pixels.len != n or filled + n > pixels.len) return error.BadImagePatches;
        @memcpy(pixels[filled .. filled + n], img.pixels[0..n]);
        filled += n;
    }
    if (filled != pixels.len) return error.BadImagePatches;
    var features = try cuda.DeviceBuffer.alloc(d, @as(usize, p.rows) * c.text_hidden * 2);
    errdefer if (!handed) features.free();
    const m = try gpa.create(Media);
    m.* = .{ .tower = tower, .p = p, .features = features, .pixels = pixels, .gpa = gpa };
    handed = true;
    m.start() catch |e| {
        m.deinit();
        return e;
    };
    return m;
}

test "plan maps a row-layout image onto feature rows and leaves text and markers -1" {
    const t = std.testing;
    const c = cfg.VisionConfig{};
    const img = lanes.stream.Image{ .pixels = &.{}, .gh = 4, .gw = 4, .at = 1, .tokens = 4 };
    const prompt = [_]u32{ 7, 10, 10, 12, 10, 10, 13, 8, 7 };
    var p = try plan(t.allocator, c, &prompt, &.{img}, 0, 4096);
    defer freePlan(t.allocator, &p);
    try t.expectEqual(@as(u32, 4), p.rows);
    try t.expectEqual(@as(usize, 1), p.grid.items.len);
    try t.expectEqual(@as(u32, 4), p.grid.items[0].h);
    try t.expectEqual(@as(u32, 4), p.grid.items[0].w);
    try t.expectEqual(@as(usize, 1), p.pixels_off.items.len);
    try t.expectEqual(@as(usize, 0), p.pixels_off.items[0]);
    try t.expectEqual(prompt.len, p.src.len);
    for (p.src, 0..) |v, i| {
        const want: i32 = switch (i) {
            1 => 0,
            2 => 1,
            4 => 2,
            5 => 3,
            else => -1,
        };
        try t.expectEqual(want, v);
    }
}

test "plan skips images whose span ends at or before the resume row" {
    const t = std.testing;
    const c = cfg.VisionConfig{};
    const img = lanes.stream.Image{ .pixels = &.{}, .gh = 4, .gw = 4, .at = 1, .tokens = 4 };
    const prompt = [_]u32{ 7, 10, 10, 12, 10, 10, 13, 8, 7 };
    var p = try plan(t.allocator, c, &prompt, &.{img}, 7, 4096);
    defer freePlan(t.allocator, &p);
    try t.expectEqual(@as(u32, 0), p.rows);
    try t.expectEqual(@as(usize, 0), p.grid.items.len);
    for (p.src) |v| try t.expectEqual(@as(i32, -1), v);
}

test "plan refuses images past the visual-token budget" {
    const t = std.testing;
    const c = cfg.VisionConfig{};
    const img = lanes.stream.Image{ .pixels = &.{}, .gh = 4, .gw = 4, .at = 1, .tokens = 4 };
    const prompt = [_]u32{ 7, 10, 10, 12, 10, 10, 13, 8, 7 };
    try t.expectError(error.ImageBudget, plan(t.allocator, c, &prompt, &.{img}, 0, 3));
}

test "plan refuses malformed tokens, placeholders, markers and truncation" {
    const t = std.testing;
    const c = cfg.VisionConfig{};
    const good = [_]u32{ 7, 10, 10, 12, 10, 10, 13, 8, 7 };
    const def = lanes.stream.Image{ .pixels = &.{}, .gh = 4, .gw = 4, .at = 1, .tokens = 4 };
    var bad = def;
    bad.tokens = 5;
    try t.expectError(error.BadImagePlaceholders, plan(t.allocator, c, &good, &.{bad}, 0, 4096));
    bad = def;
    bad.gh = 3;
    try t.expectError(error.BadImagePlaceholders, plan(t.allocator, c, &good, &.{bad}, 0, 4096));
    var wrong = good;
    wrong[4] = 11;
    try t.expectError(error.BadImagePlaceholders, plan(t.allocator, c, &wrong, &.{def}, 0, 4096));
    var no_break = good;
    no_break[3] = 13;
    try t.expectError(error.BadImagePlaceholders, plan(t.allocator, c, &no_break, &.{def}, 0, 4096));
    var no_end = good;
    no_end[6] = 12;
    try t.expectError(error.BadImagePlaceholders, plan(t.allocator, c, &no_end, &.{def}, 0, 4096));
    try t.expectError(error.BadImagePlaceholders, plan(t.allocator, c, good[0..6], &.{def}, 0, 4096));
}
