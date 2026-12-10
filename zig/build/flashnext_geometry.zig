//! `-Dflashnext-geometry`: selects which checkpoint geometry the `flashnext` family binary serves.
const std = @import("std");

pub const Geometry = enum {
    flash_next,
    qwen4_35b,
};

var cached_build: ?*const std.Build = null;
var cached_geom: Geometry = .qwen4_35b;
var cached_opts_build: ?*const std.Build = null;
var cached_opts: *std.Build.Step.Options = undefined;

pub fn get(b: *std.Build) Geometry {
    if (cached_build == b) return cached_geom;
    cached_geom = b.option(
        Geometry,
        "flashnext-geometry",
        "Checkpoint geometry for the flashnext family: qwen4_35b (default) or flash_next (Qwen3.8-Flash-Next)",
    ) orelse .qwen4_35b;
    cached_build = b;
    return cached_geom;
}

pub fn options(b: *std.Build) *std.Build.Step.Options {
    if (cached_opts_build == b) return cached_opts;
    const opts = b.addOptions();
    opts.addOption(Geometry, "geometry", get(b));
    cached_opts_build = b;
    cached_opts = opts;
    return opts;
}

pub fn nvccDefine(g: Geometry) []const u8 {
    return switch (g) {
        .flash_next => "-DTF_FLASHNEXT_GEOMETRY_FLASH_NEXT=1",
        .qwen4_35b => "-DTF_FLASHNEXT_GEOMETRY_QWEN4_35B=1",
    };
}
