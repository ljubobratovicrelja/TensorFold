//! A real MXFP8 projection on the lane: the checkpoint's codes and UE8M0 bytes, the production pack
//! functions, the model's bf16 activations; the outputs are left for the Python float64 reference
//! (`tools/mxfp8_real_fixture.py` writes the fixture, `tools/mxfp8_real_check.py` reads these).
//!
//! The FP8 arm runs exactly what `cuda_projection.zig:mxfp8` runs — `cuda.mxfp8.packCodes`, `packScales`
//! and `mxfp8.weight` — minus the two `DeviceBuffer.fromHost` copies it already does here. The BF16 arm
//! is `cuda_projection.zig:dense`: `qmmf.packBf16` and `modelopt.bf16Weight`. Both go through
//! `qlinear.Linear.decode`/`decodeF32`, the calls the served layers make, and `.prompt` too (the same
//! lane matmul at another row count, as `qlinear`'s mxfp8 branch takes it).
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const Fixture = @import("fixture.zig").Fixture;
const Gpu = check.Gpu;

pub fn run(gpu: Gpu, dir: []const u8) !void {
    var fx = try Fixture.open(gpu.gpa, gpu.io, dir);
    defer fx.deinit();
    const a = gpu.gpa;
    const n: usize = @intCast(try fx.int("n"));
    const k: usize = @intCast(try fx.int("k"));
    const npad = cuda.mxfp8.padded(n);

    const codes = try fx.bytes("codes");
    defer a.free(codes);
    const scales = try fx.bytes("scales");
    defer a.free(scales);
    if (codes.len != n * k or scales.len != n * (k / 32)) return error.BadFixture;

    // cuda_projection.mxfp8's body.
    const tiled = try a.alloc(u8, npad * k);
    defer a.free(tiled);
    cuda.mxfp8.packCodes(tiled, codes, n, k);
    const tiled_scales = try a.alloc(u8, npad * (k / 32));
    defer a.free(tiled_scales);
    cuda.mxfp8.packScales(tiled_scales, scales, n, k);
    var dw = try cuda.DeviceBuffer.fromHost(gpu.d, tiled);
    defer dw.free();
    var ds = try cuda.DeviceBuffer.fromHost(gpu.d, tiled_scales);
    defer ds.free();
    const w8 = cuda.mxfp8.weight(dw.ptr, ds.ptr, n, k);

    // cuda_projection.dense's body for the BF16 arm.
    const wbf_bytes = try fx.bytes("wbf");
    defer a.free(wbf_bytes);
    if (wbf_bytes.len != n * k * 2) return error.BadFixture;
    const input = try a.alloc(u16, n * k);
    defer a.free(input);
    for (input, 0..) |*v, i| v.* = std.mem.readInt(u16, wbf_bytes[i * 2 ..][0..2], .little);
    const tiled_bf = try a.alloc(u16, npad * k);
    defer a.free(tiled_bf);
    cuda.qmmf.packBf16(tiled_bf, input, n, k);
    var dwb = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(tiled_bf));
    defer dwb.free();
    const wbf = cuda.modelopt.bf16Weight(dwb.ptr, n, k);

    const cap = try gpu.ctx.capability();
    var lane = try cuda.qmmf.Lane.load(gpu.d, cap / 10);
    defer lane.unload();
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    const lin: cuda.qlinear.Linear = .{ .lane = &lane };

    var it = std.mem.tokenizeScalar(u8, try fx.string("rows"), ',');
    while (it.next()) |tok| {
        const m = try std.fmt.parseInt(usize, tok, 10);
        var xname: [16]u8 = undefined;
        var name: [64]u8 = undefined;
        const x = try fx.bytes(try std.fmt.bufPrint(&xname, "x{d}", .{m}));
        defer a.free(x);
        if (x.len != m * k * 2) return error.BadFixture;
        var dx = try cuda.DeviceBuffer.fromHost(gpu.d, x);
        defer dx.free();

        // FP8, bf16 out: what the served layer returns.
        {
            var dy = try cuda.DeviceBuffer.alloc(gpu.d, m * n * 2);
            defer dy.free();
            const pb = lane.partBytes(m, w8);
            var dp = try cuda.DeviceBuffer.alloc(gpu.d, @max(pb, 4));
            defer dp.free();
            const in: cuda.qlinear.Rows = .{ .x = dx.ptr, .ldx = k, .part = dp.ptr };
            try lin.decode(stream, .{ .mxfp8 = w8 }, in, dy.ptr, m);
            try stream.synchronize();
            const got = try check.download(gpu, dy);
            defer a.free(got);
            try writeOut(gpu, dir, try std.fmt.bufPrint(&name, "out_fp8_bf16_{d}.bin", .{m}), got);
        }
        // FP8, fp32 out: the lane's own sums, before the bf16 cast.
        {
            var dy = try cuda.DeviceBuffer.alloc(gpu.d, m * n * 4);
            defer dy.free();
            const pb = lane.partBytes(m, w8);
            var dp = try cuda.DeviceBuffer.alloc(gpu.d, @max(pb, 4));
            defer dp.free();
            const in: cuda.qlinear.Rows = .{ .x = dx.ptr, .ldx = k, .part = dp.ptr };
            try lin.decodeF32(stream, .{ .mxfp8 = w8 }, in, dy.ptr, m);
            try stream.synchronize();
            const got = try check.download(gpu, dy);
            defer a.free(got);
            try writeOut(gpu, dir, try std.fmt.bufPrint(&name, "out_fp8_f32_{d}.bin", .{m}), got);
        }
        // FP8 through prompt(): the same lane matmul, the other entry point.
        {
            var dy = try cuda.DeviceBuffer.alloc(gpu.d, m * n * 2);
            defer dy.free();
            const pb = lane.partBytes(m, w8);
            var dp = try cuda.DeviceBuffer.alloc(gpu.d, @max(pb, 4));
            defer dp.free();
            const in: cuda.qlinear.Rows = .{ .x = dx.ptr, .ldx = k, .part = dp.ptr };
            try lin.prompt(stream, .{ .mxfp8 = w8 }, in, dy.ptr, m);
            try stream.synchronize();
            const got = try check.download(gpu, dy);
            defer a.free(got);
            try writeOut(gpu, dir, try std.fmt.bufPrint(&name, "out_fp8_prompt_{d}.bin", .{m}), got);
        }
        // BF16 weight, fp32 out: the parent's own sums.
        {
            var dy = try cuda.DeviceBuffer.alloc(gpu.d, m * n * 4);
            defer dy.free();
            const pb = lane.partBytes(m, wbf);
            var dp = try cuda.DeviceBuffer.alloc(gpu.d, @max(pb, 4));
            defer dp.free();
            // qlinear.decodeF32 refuses .bf16; the lane's own f32 epilogue is what the BF16 prompt path uses.
            try lane.matmulOut(stream, dx.ptr, k, m, wbf, dy.ptr, .f32, dp.ptr);
            try stream.synchronize();
            const got = try check.download(gpu, dy);
            defer a.free(got);
            try writeOut(gpu, dir, try std.fmt.bufPrint(&name, "out_bf16_f32_{d}.bin", .{m}), got);
        }
        // BF16 weight, bf16 out.
        {
            var dy = try cuda.DeviceBuffer.alloc(gpu.d, m * n * 2);
            defer dy.free();
            const pb = lane.partBytes(m, wbf);
            var dp = try cuda.DeviceBuffer.alloc(gpu.d, @max(pb, 4));
            defer dp.free();
            const in: cuda.qlinear.Rows = .{ .x = dx.ptr, .ldx = k, .part = dp.ptr };
            try lin.decode(stream, .{ .bf16 = wbf }, in, dy.ptr, m);
            try stream.synchronize();
            const got = try check.download(gpu, dy);
            defer a.free(got);
            try writeOut(gpu, dir, try std.fmt.bufPrint(&name, "out_bf16_bf16_{d}.bin", .{m}), got);
        }
        const p = cuda.qmmf.plan(m, n, k, lane.clusters);
        check.pass("mxfp8-real: {d} rows x [{d}, {d}] ran (tile {d}, {d} slices, fused {}, cluster {}, reduce {})", .{ m, n, k, p.bm, p.sk, p.fused, p.cluster, p.reduce });
    }
}

fn writeOut(gpu: Gpu, dir: []const u8, name: []const u8, bytes: []const u8) !void {
    const path = try std.fs.path.join(gpu.gpa, &.{ dir, name });
    defer gpu.gpa.free(path);
    try std.Io.Dir.cwd().writeFile(gpu.io, .{ .sub_path = path, .data = bytes });
}
