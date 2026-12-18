// NemoChonk (Mistral Large 5) Latent MoE: sigmoid+bias top-k routing, MXFP4 (E2M1 + UE8M0 g32) w1/w2, combine+norm.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace tf_nemochonk_moe {

__device__ __forceinline__ float bf16_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_bf16(float x) { return __float2bfloat16_rn(x); }

// Exact IEEE-754 UE8M0 scale byte -> FP32 (0 => 2^-127 subnormal, 1..254 => 2^(s-127), 255 => NaN).
__device__ __forceinline__ float ue8m0_f32(uint8_t s) {
    if (s == 255u) return __uint_as_float(0x7FC00000u);
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

// E2M1 nibble (0..15) -> exact float32 value.
__device__ __forceinline__ float e2m1_f32(uint32_t c) {
    static constexpr float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return lut[c & 15u];
}

// Dot product of 32 BF16 activations with 32 packed MXFP4 nibbles (16 bytes = uint4) scaled by 1 UE8M0 byte.
__device__ __forceinline__ float dot32_mxfp4(const float* __restrict__ xs, uint4 w, uint8_t sb) {
    const uint32_t words[4] = {w.x, w.y, w.z, w.w};
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = words[j];
        const int base = j * 8;
        acc = fmaf(xs[base + 0], e2m1_f32(u & 15u), acc);
        acc = fmaf(xs[base + 1], e2m1_f32((u >> 4) & 15u), acc);
        acc = fmaf(xs[base + 2], e2m1_f32((u >> 8) & 15u), acc);
        acc = fmaf(xs[base + 3], e2m1_f32((u >> 12) & 15u), acc);
        acc = fmaf(xs[base + 4], e2m1_f32((u >> 16) & 15u), acc);
        acc = fmaf(xs[base + 5], e2m1_f32((u >> 20) & 15u), acc);
        acc = fmaf(xs[base + 6], e2m1_f32((u >> 24) & 15u), acc);
        acc = fmaf(xs[base + 7], e2m1_f32((u >> 28) & 15u), acc);
    }
    return acc * ue8m0_f32(sb);
}

__device__ __forceinline__ bool beats(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

// Sigmoid + score-space bias top-k routing (E <= 1024, topk <= 32). One warp per row.
extern "C" __global__ void __launch_bounds__(32) nemochonk_route_sigmoid_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_wt,
    int R, int E, int topk, float routed_scale) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int lane = threadIdx.x;
    constexpr int MAXC = 32;
    float score[MAXC], sel[MAXC];
    const float* row = logits + static_cast<size_t>(r) * E;
#pragma unroll
    for (int c = 0; c < MAXC; ++c) {
        const int e = lane + 32 * c;
        score[c] = 0.0f;
        sel[c] = -INFINITY;
        if (e < E) {
            const float s = 1.0f / (1.0f + expf(-row[e]));
            score[c] = s;
            const float v = s + bias[e];
            sel[c] = (v != v) ? -INFINITY : v;
        }
    }
    float total = 0.0f;
    float mine_s = 0.0f;
    int mine_e = 0;
    for (int k = 0; k < topk; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int c = 0; c < MAXC; ++c) {
            const int e = lane + 32 * c;
            if (e < E && beats(sel[c], e, bv, bi)) { bv = sel[c]; bi = e; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (beats(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        float p = 0.0f;
#pragma unroll
        for (int c = 0; c < MAXC; ++c) {
            if (bi == lane + 32 * c) { p = score[c]; sel[c] = -INFINITY; }
        }
        p = __shfl_sync(0xffffffffu, p, bi & 31);
        if (lane == k) { mine_s = p; mine_e = bi; }
        total += p;
    }
    if (lane < topk) {
        const float w = (total > 0.0f) ? (mine_s / total) * routed_scale : 0.0f;
        top_idx[static_cast<size_t>(r) * topk + lane] = mine_e;
        top_wt[static_cast<size_t>(r) * topk + lane] = w;
    }
}

// MXFP4 W1 + fused clamped ReLU^2: grid (ceil(N/16), R*topk), 128 threads (16 rows/block, 8 threads/row).
extern "C" __global__ void __launch_bounds__(128) nemochonk_mxfp4_w1_relu2(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ top_idx,
    const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_scales,
    __nv_bfloat16* __restrict__ inter,
    int R, int topk, int N, int K, float clamp_scale, float inv_clamp) {
    const int pair = blockIdx.y;
    const int row = pair / topk;
    if (row >= R) return;
    const int expert = top_idx[pair];
    const int kg = K >> 5;
    const int kbytes = K >> 1;

    extern __shared__ float xs[];
    const __nv_bfloat16* xrow = x + static_cast<size_t>(row) * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = bf16_f32(xrow[i]);
    __syncthreads();

    const int sub_row = threadIdx.x >> 3;  // 0..15
    const int sub_tid = threadIdx.x & 7;   // 0..7
    const int n = blockIdx.x * 16 + sub_row;
    if (n >= N) return;

    const size_t w_row = (static_cast<size_t>(expert) * N + n) * kbytes;
    const size_t s_row = (static_cast<size_t>(expert) * N + n) * kg;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w1_codes + w_row);
    const uint8_t* s_ptr = w1_scales + s_row;

    float acc = 0.0f;
    for (int g = sub_tid; g < kg; g += 8) {
        acc += dot32_mxfp4(xs + (g << 5), __ldg(w_ptr + g), __ldg(s_ptr + g));
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    if (sub_tid == 0) {
        const float c = clamp_scale * tanhf(acc * inv_clamp);
        const float r = (c != c) ? c : (c > 0.0f ? c : 0.0f);
        inter[static_cast<size_t>(pair) * N + n] = f32_bf16(r * r);
    }
}

// MXFP4 W2: grid (ceil(N/4), R*topk), 128 threads (4 warps/block, 32 threads/row) -> FP32 pair_out.
extern "C" __global__ void __launch_bounds__(128) nemochonk_mxfp4_w2(
    const __nv_bfloat16* __restrict__ inter,
    const int32_t* __restrict__ top_idx,
    const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    float* __restrict__ pair_out,
    int R, int topk, int N, int K) {
    const int pair = blockIdx.y;
    const int row = pair / topk;
    if (row >= R) return;
    const int expert = top_idx[pair];
    const int kg = K >> 5;
    const int kbytes = K >> 1;

    extern __shared__ float xs[];
    const __nv_bfloat16* irow = inter + static_cast<size_t>(pair) * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = bf16_f32(irow[i]);
    __syncthreads();

    const int warp = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const size_t w_row = (static_cast<size_t>(expert) * N + n) * kbytes;
    const size_t s_row = (static_cast<size_t>(expert) * N + n) * kg;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w2_codes + w_row);
    const uint8_t* s_ptr = w2_scales + s_row;

    float acc = 0.0f;
    for (int g = lane; g < kg; g += 32) {
        acc += dot32_mxfp4(xs + (g << 5), __ldg(w_ptr + g), __ldg(s_ptr + g));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);

    if (lane == 0) {
        pair_out[static_cast<size_t>(pair) * N + n] = acc;
    }
}

// Deterministic top-k weighted sum + latent RMSNorm (eps = 1e-5). One block per row.
extern "C" __global__ void __launch_bounds__(256) nemochonk_moe_combine_norm(
    const float* __restrict__ pair_out,
    const float* __restrict__ top_wt,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int R, int topk, int D, float eps) {
    const int r = blockIdx.x;
    if (r >= R) return;
    __shared__ float smem[32];
    __shared__ float ws[32];
    if (threadIdx.x < topk) ws[threadIdx.x] = top_wt[static_cast<size_t>(r) * topk + threadIdx.x];
    __syncthreads();

    const float* base = pair_out + static_cast<size_t>(r) * topk * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < topk; ++k) acc = fmaf(ws[k], base[static_cast<size_t>(k) * D + d], acc);
        const float v = bf16_f32(f32_bf16(acc));
        ss += v * v;
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    float tot = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const float inv = rsqrtf(smem[0] / static_cast<float>(D) + eps);
    __nv_bfloat16* dst = out + static_cast<size_t>(r) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < topk; ++k) acc = fmaf(ws[k], base[static_cast<size_t>(k) * D + d], acc);
        const float v = bf16_f32(f32_bf16(acc));
        dst[d] = f32_bf16(v * inv * bf16_f32(norm_w[d]));
    }
}

}  // namespace tf_nemochonk_moe
