//! Mistral 5 NemoChonk (Pixtral) image processing: geometry, float INTER_AREA resize, CLIP normalization.
const std = @import("std");
const Allocator = std.mem.Allocator;
const picture = @import("picture.zig");
const patches = @import("patches.zig");

pub const Config = struct {
    patch: usize = 14,
    merge: usize = 2,
    image_size: usize = 1540,
};

/// CLIP's RGB channel means and deviations, and the 1/255 rescale Pixtral's processor applies.
pub const mean: [3]f32 = .{ 0.48145466, 0.4578275, 0.40821073 };
pub const channel_std: [3]f32 = .{ 0.26862954, 0.26130258, 0.27577711 };
pub const rescale: f64 = 1.0 / 255.0;

/// The largest token grid per image (55 x 55 patches merged by two).
pub const max_tokens: u32 = 3025;

pub const Grid = struct {
    w_tok: u32,
    h_tok: u32,
};

pub const Prepared = struct { pixels: []f32, gh: u32, gw: u32, tokens: u32, hash: u64 };
pub const Error = picture.Error || error{ImageTooSmall};

pub fn problem(err: anyerror) ?[]const u8 {
    return picture.decoderProblem(err);
}

fn roundEven(value: f64) f64 {
    const lower = @floor(value);
    const tail = value - lower;
    return lower + @as(f64, if (tail > 0.5 or (tail == 0.5 and @mod(lower, 2) != 0)) 1 else 0);
}

/// Merged token columns and rows as mistral-common's ImageEncoder._image_to_num_tokens computes them.
pub fn geometry(width: u32, height: u32, cfg: Config) error{ImageTooSmall}!Grid {
    if (width == 0 or height == 0 or cfg.image_size == 0) return error.ImageTooSmall;
    const unit = cfg.patch * cfg.merge;
    if (unit == 0 or unit > std.math.maxInt(u32)) return error.ImageTooSmall;
    var w: f64 = @floatFromInt(width);
    var h: f64 = @floatFromInt(height);
    const longest: f64 = @floatFromInt(cfg.image_size);
    const ratio = @max(h / longest, w / longest);
    if (ratio > 1) {
        w = @max(roundEven(w / ratio), 1);
        h = @max(roundEven(h / ratio), 1);
    }
    const wi: u32 = @intFromFloat(w);
    const hi: u32 = @intFromFloat(h);
    const step: u32 = @intCast(unit);
    const w_tok = (wi - 1) / step + 1;
    const h_tok = (hi - 1) / step + 1;
    const tokens = @as(u64, w_tok) * h_tok;
    if (tokens > max_tokens) return error.ImageTooSmall;
    return .{ .w_tok = w_tok, .h_tok = h_tok };
}

pub fn prepare(io: std.Io, gpa: Allocator, bytes: []const u8, cfg: Config, budget: u32) Error!Prepared {
    var rgb = try picture.decode(io, gpa, bytes);
    defer rgb.deinit(gpa);
    return prepareRgb(gpa, rgb, picture.identity.ofBytes(0x51e7, bytes), cfg, budget);
}

pub fn prepareRgb(gpa: Allocator, img: picture.Rgb, bytes_hash: u64, cfg: Config, budget: u32) Error!Prepared {
    if (budget == 0) return error.ImageTooSmall;
    const grid = try geometry(@intCast(img.width), @intCast(img.height), cfg);
    const count = @as(u64, grid.w_tok) * grid.h_tok;
    if (count > @min(budget, max_tokens)) return error.ImageTooSmall;
    const unit = cfg.patch * cfg.merge;
    const out_w = @as(usize, grid.w_tok) * unit;
    const out_h = @as(usize, grid.h_tok) * unit;
    const resized = try resizeArea(gpa, img, out_w, out_h);
    defer gpa.free(resized);
    const pixels = try patchify(gpa, resized, out_w, out_h, cfg);
    errdefer gpa.free(pixels);
    const m: u32 = @intCast(cfg.merge);
    const gh = grid.h_tok * m;
    const gw = grid.w_tok * m;
    return .{
        .pixels = pixels,
        .gh = gh,
        .gw = gw,
        .tokens = @intCast(count),
        .hash = picture.identity.withGrid(bytes_hash, .{ gh, gw }),
    };
}

/// One axis's area-integration taps: source indices and overlap weights divided by the scale ratio.
const Axis = struct {
    first: []u32,
    count: []u32,
    weights: []f64,
    stride: usize,

    fn init(a: Allocator, in: usize, out: usize) Allocator.Error!Axis {
        const scale = @as(f64, @floatFromInt(in)) / @as(f64, @floatFromInt(out));
        const stride = @as(usize, @intFromFloat(@ceil(scale))) + 3;
        const first = try a.alloc(u32, out);
        errdefer a.free(first);
        const count = try a.alloc(u32, out);
        errdefer a.free(count);
        const weights = try a.alloc(f64, out * stride);
        errdefer a.free(weights);
        for (0..out) |i| {
            const lo = @as(f64, @floatFromInt(i)) * scale;
            const hi = @as(f64, @floatFromInt(i + 1)) * scale;
            const start: usize = @intFromFloat(@max(@floor(lo), 0));
            const end = @min(@as(usize, @intFromFloat(@ceil(hi))), in);
            const n = if (end > start) end - start else 0;
            first[i] = @intCast(start);
            count[i] = @intCast(n);
            const ws = weights[i * stride ..][0..n];
            for (0..n) |k| {
                const j = start + k;
                const pos: f64 = @floatFromInt(j);
                const overlap = @min(hi, pos + 1) - @max(lo, pos);
                ws[k] = @max(overlap, 0) / scale;
            }
        }
        return .{ .first = first, .count = count, .weights = weights, .stride = stride };
    }

    fn deinit(ax: *Axis, a: Allocator) void {
        a.free(ax.first);
        a.free(ax.count);
        a.free(ax.weights);
    }

    fn at(ax: *const Axis, i: usize) struct { usize, []const f64 } {
        return .{ ax.first[i], ax.weights[i * ax.stride ..][0..ax.count[i]] };
    }
};

/// OpenCV cv2.INTER_AREA on the float32 RGB array: separable area integration, horizontal then vertical.
/// The same overlap formula covers shrinking and enlarging; we match cv2 to ~1e-5, not bit-exact.
pub fn resizeArea(a: Allocator, img: picture.Rgb, out_w: usize, out_h: usize) Allocator.Error![]f32 {
    const in_w = img.width;
    const in_h = img.height;
    var hx = try Axis.init(a, in_w, out_w);
    defer hx.deinit(a);
    const mid = try a.alloc(f32, in_h * out_w * 3);
    defer a.free(mid);
    for (0..in_h) |y| {
        const row = img.pixels[y * in_w * 3 ..][0 .. in_w * 3];
        for (0..out_w) |x| {
            const first, const ws = hx.at(x);
            for (0..3) |c| {
                var acc: f64 = 0;
                for (ws, 0..) |w, k| {
                    const j = first + k;
                    acc += @as(f64, @floatFromInt(row[j * 3 + c])) * w;
                }
                mid[(y * out_w + x) * 3 + c] = @floatCast(acc);
            }
        }
    }
    var vy = try Axis.init(a, in_h, out_h);
    defer vy.deinit(a);
    const out = try a.alloc(f32, out_h * out_w * 3);
    errdefer a.free(out);
    for (0..out_h) |y| {
        const first, const ws = vy.at(y);
        for (0..out_w) |x| {
            for (0..3) |c| {
                var acc: f64 = 0;
                for (ws, 0..) |w, k| {
                    const j = first + k;
                    acc += @as(f64, mid[(j * out_w + x) * 3 + c]) * w;
                }
                out[(y * out_w + x) * 3 + c] = @floatCast(acc);
            }
        }
    }
    return out;
}

fn layoutOf(cfg: Config) patches.Patches {
    return .{
        .patch = @intCast(cfg.patch),
        .temporal = 1,
        .merge = @intCast(cfg.merge),
        .min_pixels = 0,
        .max_pixels = 0,
        .rescale = rescale,
        .mean = mean,
        .std = channel_std,
        .fused = false,
    };
}

/// CLIP normalization and merge-block order (block_y, block_x, merge_y, merge_x, [channel][y][x]).
/// Follows patches.patchify on the resized float pixels, which do not fit its u8 Rgb input.
fn patchify(a: Allocator, pixels: []const f32, width: usize, height: usize, cfg: Config) Allocator.Error![]f32 {
    const layout = layoutOf(cfg);
    const p = cfg.patch;
    const m = cfg.merge;
    const gh = height / p;
    const gw = width / p;
    const out = try a.alloc(f32, gh * gw * layout.width());
    var at: usize = 0;
    for (0..gh / m) |block_y| for (0..gw / m) |block_x| {
        for (0..m) |merge_y| for (0..m) |merge_x| {
            const top = (block_y * m + merge_y) * p;
            const left = (block_x * m + merge_x) * p;
            for (0..3) |channel| for (0..p) |y| for (0..p) |x| {
                const v = pixels[((top + y) * width + left + x) * 3 + channel];
                const scaled: f32 = @floatCast(@as(f64, v) * layout.rescale);
                out[at] = (scaled - layout.mean[channel]) / layout.std[channel];
                at += 1;
            };
        };
    };
    return out;
}

test {
    _ = @import("pixtral_test.zig");
}
