//! NemoChonk (Mistral 5 Nano 95B-A7B) CUDA family module and host tests.
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, api: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemochonk/nemochonk.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "engine_api", .module = api },
        },
    });
}

pub fn host(b: *std.Build, m: *std.Build.Module, all: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-nemochonk-host", "NemoChonk params.json parsing, MXFP8 encoding, and refusals without a GPU").dependOn(&run.step);
    all.dependOn(&run.step);
}
