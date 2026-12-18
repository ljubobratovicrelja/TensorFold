// NemoChonk (Mistral Large 5) Pixtral vision tower glue (SM 12.1): 2D rotary, patch merge, patch cast, splice.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace tf_nemochonk_vision {

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 rbf(float x) { return __float2bfloat16_rn(x); }

}  // namespace tf_nemochonk_vision

using namespace tf_nemochonk_vision;

// Wide-residual splice: for src[r] >= 0, stream s row r = features[src[r]].
extern "C" __global__ void __launch_bounds__(256) nemochonk_vision_splice(
    const __nv_bfloat16* __restrict__ features,
    const int32_t* __restrict__ src,
    __nv_bfloat16* __restrict__ streams,
    int rows, int hidden, int n_res) {
    const int r = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || h >= hidden) return;
    const int s = src[r];
    if (s < 0) return;
    const __nv_bfloat16 v = features[static_cast<size_t>(s) * hidden + h];
    for (int k = 0; k < n_res; ++k) {
        streams[(static_cast<size_t>(r) * n_res + k) * hidden + h] = v;
    }
}

// Cast patches f32 [rows, in_cols] to bf16 [rows, out_cols] rounded to nearest even, zero-padding the tail columns.
extern "C" __global__ void __launch_bounds__(256) nemochonk_vision_patch_cast(
    const float* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int rows, int in_cols, int out_cols) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * out_cols;
    if (i >= total) return;
    const int col = static_cast<int>(i % out_cols);
    const int r = static_cast<int>(i / out_cols);
    y[i] = (col < in_cols) ? __float2bfloat16_rn(x[static_cast<int64_t>(r) * in_cols + col]) : __float2bfloat16_rn(0.0f);
}

// 2D RoPE on q,k of qkv: patch i's (row,col) in merge-block order; first half of pairs row angles, rest column.
extern "C" __global__ void __launch_bounds__(64) nemochonk_vision_rope(
    __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    int rows, int heads, int dim, int gw, int side) {
    const int i = blockIdx.x;
    const int slot = blockIdx.y;  // 0 .. heads-1: q heads; heads .. 2*heads-1: k heads
    if (i >= rows || slot >= 2 * heads) return;
    const int pairs = dim / 2;
    const int p = threadIdx.x;
    if (p >= pairs) return;
    const int merge_x = i % 2;
    const int merge_y = (i / 2) % 2;
    const int bw = gw / 2;
    const int block_col = (i / 4) % bw;
    const int block_row = i / (4 * bw);
    const int row = block_row * 2 + merge_y;
    const int col = block_col * 2 + merge_x;
    const int64_t t = (static_cast<int64_t>(row) * side + col) * pairs + p;
    const float c = cos_t[t];
    const float s = sin_t[t];
    const int64_t at = static_cast<int64_t>(i) * (3 * heads * dim) + static_cast<int64_t>(slot) * dim + 2 * p;
    const float e = bf(qkv[at]);
    const float o = bf(qkv[at + 1]);
    qkv[at] = rbf(__fmul_rn(e, c) - __fmul_rn(o, s));
    qkv[at + 1] = rbf(__fmul_rn(e, s) + __fmul_rn(o, c));
}

// Patch merge: merged[m, c*4 + q] = x[m*4 + q, c] for q = 0..3 (the reference projector's unfold order).
extern "C" __global__ void __launch_bounds__(256) nemochonk_vision_merge(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ merged,
    int tokens, int hidden) {
    const int m = blockIdx.x;
    if (m >= tokens) return;
    const __nv_bfloat16* r0 = x + static_cast<size_t>(m) * 4 * hidden;
    __nv_bfloat16* dst = merged + static_cast<size_t>(m) * (4 * hidden);
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        dst[c * 4 + 0] = r0[static_cast<size_t>(0) * hidden + c];
        dst[c * 4 + 1] = r0[static_cast<size_t>(1) * hidden + c];
        dst[c * 4 + 2] = r0[static_cast<size_t>(2) * hidden + c];
        dst[c * 4 + 3] = r0[static_cast<size_t>(3) * hidden + c];
    }
}
