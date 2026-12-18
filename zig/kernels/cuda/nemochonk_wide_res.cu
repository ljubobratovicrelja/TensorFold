// NemoChonk (Mistral Large 5) wide residual, RMSNorm, clamped ReLU^2, and MTP helper kernels (SM 12.1).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace tf_nemochonk {

__device__ __forceinline__ float bf16_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_bf16(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    float s = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

// Gather token embeddings and replicate across S=3 wide residual streams: streams[(r * S + s) * H + h].
extern "C" __global__ void nemochonk_embed_wide(
    const uint32_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ embed_w,
    __nv_bfloat16* __restrict__ streams,
    int R, int H, int S) {
    const int r = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R || h >= H) return;
    const uint32_t tok = ids[r];
    const __nv_bfloat16 v = embed_w[static_cast<size_t>(tok) * H + h];
    for (int s = 0; s < S; ++s) {
        streams[(static_cast<size_t>(r) * S + s) * H + h] = v;
    }
}

// Gather single-stream BF16 embeddings (used by MTP head).
extern "C" __global__ void nemochonk_embed_single(
    const uint32_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ embed_w,
    __nv_bfloat16* __restrict__ out,
    int R, int H) {
    const int r = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R || h >= H) return;
    const uint32_t tok = ids[r];
    out[static_cast<size_t>(r) * H + h] = embed_w[static_cast<size_t>(tok) * H + h];
}

// Read S wide residual streams via sigmoid(read_logit), round to BF16, apply RMSNorm(eps) * norm_w.
extern "C" __global__ void nemochonk_wide_read_norm(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int R, int H, int S, float eps) {
    const int r = blockIdx.x;
    if (r >= R) return;
    __shared__ float smem[32];
    __shared__ float rfac[8];
    if (threadIdx.x < S) rfac[threadIdx.x] = sigmoid_f32(bf16_f32(read_logit[threadIdx.x]));
    __syncthreads();

    const __nv_bfloat16* row = streams + static_cast<size_t>(r) * S * H;
    float ss = 0.0f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float mix = 0.0f;
        for (int s = 0; s < S; ++s) mix += rfac[s] * bf16_f32(row[static_cast<size_t>(s) * H + h]);
        const float x = bf16_f32(f32_bf16(mix));
        ss += x * x;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / static_cast<float>(H) + eps);
    __nv_bfloat16* dst = out + static_cast<size_t>(r) * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float mix = 0.0f;
        for (int s = 0; s < S; ++s) mix += rfac[s] * bf16_f32(row[static_cast<size_t>(s) * H + h]);
        const float x = bf16_f32(f32_bf16(mix));
        dst[h] = f32_bf16(x * inv * bf16_f32(norm_w[h]));
    }
}

// Write update (+ optional extra_update) into S wide residual streams in-place.
extern "C" __global__ void nemochonk_wide_write(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ ret_logit,
    int R, int H, int S, float max_forget) {
    const int r = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R || h >= H) return;
    float u = bf16_f32(update[static_cast<size_t>(r) * H + h]);
    if (extra != nullptr) u += bf16_f32(extra[static_cast<size_t>(r) * H + h]);
    __nv_bfloat16* row = streams + static_cast<size_t>(r) * S * H;
    for (int s = 0; s < S; ++s) {
        const float w = 2.0f * sigmoid_f32(bf16_f32(write_logit[s]));
        const float ret = 1.0f - max_forget * sigmoid_f32(-bf16_f32(ret_logit[s]));
        const float prev = bf16_f32(row[static_cast<size_t>(s) * H + h]);
        row[static_cast<size_t>(s) * H + h] = f32_bf16(fmaf(u, w, prev * ret));
    }
}

// Non-gated tanh-clamped squared ReLU: relu(clamp * tanh(x / clamp))^2 (NaN-propagating).
extern "C" __global__ void nemochonk_clamped_relu2(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t numel, float clamp_scale, float inv_clamp) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    const float v = bf16_f32(x[i]);
    const float c = clamp_scale * tanhf(v * inv_clamp);
    const float r = (c != c) ? c : (c > 0.0f ? c : 0.0f);
    out[i] = f32_bf16(r * r);
}

// Standard RMSNorm: out = rmsnorm(x, eps) * w.
extern "C" __global__ void nemochonk_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int R, int H, float eps) {
    const int r = blockIdx.x;
    if (r >= R) return;
    __shared__ float smem[32];
    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * H;
    __nv_bfloat16* yr = out + static_cast<size_t>(r) * H;
    float ss = 0.0f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        const float v = bf16_f32(xr[h]);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / static_cast<float>(H) + eps);
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        yr[h] = f32_bf16(bf16_f32(xr[h]) * inv * bf16_f32(w[h]));
    }
}

// Residual add + RMSNorm (used by MTP single-stream layer): res = res + x; out = rmsnorm(res, eps) * w.
extern "C" __global__ void nemochonk_rmsnorm_add(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int R, int H, float eps) {
    const int r = blockIdx.x;
    if (r >= R) return;
    __shared__ float smem[32];
    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * H;
    __nv_bfloat16* rr = res + static_cast<size_t>(r) * H;
    __nv_bfloat16* yr = out + static_cast<size_t>(r) * H;
    float ss = 0.0f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        const float sum = bf16_f32(rr[h]) + bf16_f32(xr[h]);
        const __nv_bfloat16 s16 = f32_bf16(sum);
        rr[h] = s16;
        const float v = bf16_f32(s16);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / static_cast<float>(H) + eps);
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        yr[h] = f32_bf16(bf16_f32(rr[h]) * inv * bf16_f32(w[h]));
    }
}

// Elementwise BF16 add: out = a + b.
extern "C" __global__ void nemochonk_add_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    out[i] = f32_bf16(bf16_f32(a[i]) + bf16_f32(b[i]));
}

// Concatenate [R, H] a and [R, H] b into [R, 2*H] out (MTP [norm_e(e) | norm_h(h)]).
extern "C" __global__ void nemochonk_concat2_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int R, int H) {
    const int r = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R || h >= H) return;
    out[static_cast<size_t>(r) * (2 * H) + h] = a[static_cast<size_t>(r) * H + h];
    out[static_cast<size_t>(r) * (2 * H) + H + h] = b[static_cast<size_t>(r) * H + h];
}

// Elementwise FP32 -> BF16 cast (used when keyed sampler consumes FP32 unembedding logits).
extern "C" __global__ void nemochonk_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    dst[i] = f32_bf16(src[i]);
}

// Greedy argmax over FP32 logits [R, V] -> out_ids [R].
extern "C" __global__ void nemochonk_argmax_f32(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    int R, int V) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const float* row = logits + static_cast<size_t>(r) * V;
    float bv = -INFINITY;
    int bi = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    if (warp == 0) {
        bv = (lane < nwarps) ? sv[lane] : -INFINITY;
        bi = (lane < nwarps) ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_ids[r] = static_cast<uint32_t>(bi);
    }
}

}  // namespace tf_nemochonk
