#pragma once

// Served geometry for the flashnext CUDA kernels, selected at build time via -Dflashnext-geometry
// (zig/build/flashnext_geometry.zig). Defaults to Qwen4-35B-A3B when compiled standalone without the macro,
// matching the build default.
#if defined(TF_FLASHNEXT_GEOMETRY_FLASH_NEXT) && defined(TF_FLASHNEXT_GEOMETRY_QWEN4_35B)
#error "Exactly one TF_FLASHNEXT_GEOMETRY_* macro may be defined"
#endif

namespace fn_shape {
#if defined(TF_FLASHNEXT_GEOMETRY_FLASH_NEXT)
constexpr int DIMS = 2560;
constexpr int STREAMS = 4;
constexpr int HC_SLICES = DIMS / 256;  // 10
constexpr int NK = 16;
constexpr int NV = 48;
#else
// TF_FLASHNEXT_GEOMETRY_QWEN4_35B (default)
constexpr int DIMS = 2048;
constexpr int STREAMS = 4;
constexpr int HC_SLICES = DIMS / 256;  // 8
constexpr int NK = 16;
constexpr int NV = 32;
#endif
constexpr int NK_HALF = NK / 2;
constexpr int NV_HALF = NV / 2;
static_assert(DIMS % 256 == 0, "DIMS must be a multiple of 256");
static_assert(NV % NK == 0, "NV must be a multiple of NK");
}  // namespace fn_shape
