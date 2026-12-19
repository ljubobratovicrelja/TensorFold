// NemoChonk (Mistral Large 5) wide residual, RMSNorm, clamped ReLU^2, and MTP helper kernels (SM 12.1).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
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

// 32-CTA parallel argmax (+ optional single-pass online softmax sum): grid (32, R), block 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_argmax_part_f32(
    const float* __restrict__ logits,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    float* __restrict__ part_sum,
    int R, int V) {
    const int sp = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= R) return;
    const int nsp = gridDim.x;
    const int chunk = (V + nsp - 1) / nsp;
    const int i0 = sp * chunk;
    const int i1 = min(V, i0 + chunk);
    const float* row = logits + static_cast<size_t>(r) * V;
    const bool want_sum = (part_sum != nullptr);

    float bv = -INFINITY;
    int bi = 0x7fffffff;
    float ls = 0.0f;
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        const float v = row[i];
        if (want_sum) {
            if (v > bv) {
                ls = (bv == -INFINITY) ? 1.0f : (ls * expf(bv - v) + 1.0f);
                bv = v;
                bi = i;
            } else {
                if (v == bv && i < bi) bi = i;
                ls += (bv == -INFINITY) ? 0.0f : expf(v - bv);
            }
        } else {
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        const float ol = want_sum ? __shfl_xor_sync(0xffffffffu, ls, off) : 0.0f;
        if (want_sum) {
            const float m = fmaxf(bv, ov);
            const float w1 = (bv == -INFINITY) ? 0.0f : expf(bv - m);
            const float w2 = (ov == -INFINITY) ? 0.0f : expf(ov - m);
            ls = ls * w1 + ol * w2;
        }
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float sl[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; sl[warp] = ls; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? sv[lane] : -INFINITY;
        bi = (lane < 8) ? si[lane] : 0x7fffffff;
        ls = (want_sum && lane < 8) ? sl[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const float ol = want_sum ? __shfl_xor_sync(0xffffffffu, ls, off) : 0.0f;
            if (want_sum) {
                const float m = fmaxf(bv, ov);
                const float w1 = (bv == -INFINITY) ? 0.0f : expf(bv - m);
                const float w2 = (ov == -INFINITY) ? 0.0f : expf(ov - m);
                ls = ls * w1 + ol * w2;
            }
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            const size_t at = static_cast<size_t>(r) * nsp + sp;
            part_val[at] = bv;
            part_idx[at] = bi;
            if (want_sum) part_sum[at] = ls;
        }
    }
}

// Merge 32 argmax (+ optional online softmax) slices per row: grid R, block 32.
extern "C" __global__ void __launch_bounds__(32) nemochonk_argmax_merge_f32(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    const float* __restrict__ part_sum,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_probs,
    int R) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int lane = threadIdx.x;
    const bool want_sum = (part_sum != nullptr && out_probs != nullptr);
    const size_t at = static_cast<size_t>(r) * 32 + lane;
    float bv = part_val[at];
    int bi = part_idx[at];
    float ls = want_sum ? part_sum[at] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        const float ol = want_sum ? __shfl_xor_sync(0xffffffffu, ls, off) : 0.0f;
        if (want_sum) {
            const float m = fmaxf(bv, ov);
            const float w1 = (bv == -INFINITY) ? 0.0f : expf(bv - m);
            const float w2 = (ov == -INFINITY) ? 0.0f : expf(ov - m);
            ls = ls * w1 + ol * w2;
        }
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        out_ids[r] = static_cast<uint32_t>(bi);
        if (want_sum) out_probs[r] = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    }
}

// GPU packer matching qmmf.zig:packBf16 bit-for-bit: raw BF16 [n, k] -> packed [npad * k] u16.
extern "C" __global__ void __launch_bounds__(256) nemochonk_pack_bf16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n, int k) {
    const int npad = ((n + 127) / 128) * 128;
    const size_t total = static_cast<size_t>(npad) * k;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int e = static_cast<int>(i & 3);
    const int lane = static_cast<int>((i >> 2) & 31);
    const int kt = static_cast<int>((i >> 7) & 3);
    const int jj = static_cast<int>((i >> 9) & 7);
    const size_t tg = i >> 12;
    const size_t kg = static_cast<size_t>(k >> 6);
    const size_t row = (tg / kg) * 64 + jj * 8 + (lane >> 2);
    const size_t col = (tg % kg) * 64 + kt * 16 + 2 * (lane & 3) + (e & 1) + 8 * (e >> 1);
    dst[i] = (row < static_cast<size_t>(n)) ? src[row * k + col] : 0u;
}

// GPU BF16 -> raw MXFP8 codes [n, k] + UE8M0 scales [n, k/32]. Uses qscale if non-null, else dynamic group-32 amax.
// Grid: (ceil(n * (k/32) / 8)), Block: 256 (8 warps, 1 warp per 32-element group).
extern "C" __global__ void __launch_bounds__(256) nemochonk_quant_mxfp8_bf16(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ qscale,
    uint8_t* __restrict__ raw_codes,
    uint8_t* __restrict__ raw_scales,
    int n, int k) {
    const int kg = k >> 5;
    const size_t total_g = static_cast<size_t>(n) * kg;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t gid = static_cast<size_t>(blockIdx.x) * 8 + warp;
    if (gid >= total_g) return;
    const float v = bf16_f32(src[gid * 32 + lane]);
    uint8_t sb;
    float inv_s;
    if (qscale != nullptr) {
        const float s = qscale[gid];
        sb = static_cast<uint8_t>((__float_as_uint(s) >> 23) & 0xFFu);
        inv_s = (s != 0.0f) ? (1.0f / s) : 0.0f;
    } else {
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (amax == 0.0f) {
            sb = 127u;
            inv_s = 1.0f;
        } else {
            const float ratio = amax / 448.0f;
            const uint32_t bits = __float_as_uint(ratio);
            int exp_i = static_cast<int>((bits >> 23) & 0xFFu) - 127;
            if ((bits & 0x7FFFFFu) != 0u) exp_i += 1;
            const int u = max(1, min(254, exp_i + 127));
            sb = static_cast<uint8_t>(u);
            inv_s = 1.0f / __uint_as_float(static_cast<uint32_t>(u) << 23);
        }
    }
    const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(v * inv_s, __NV_SATFINITE, __NV_E4M3);
    raw_codes[gid * 32 + lane] = static_cast<uint8_t>(c);
    if (lane == 0) raw_scales[gid] = sb;
}

// GPU packer matching fp8.zig:packCodes + mxfp8.zig:packScales bit-for-bit.
extern "C" __global__ void __launch_bounds__(256) nemochonk_pack_mxfp8(
    const uint8_t* __restrict__ raw_codes,
    const uint8_t* __restrict__ raw_scales,
    uint8_t* __restrict__ dst_codes,
    uint8_t* __restrict__ dst_scales,
    int n, int k) {
    const int npad = ((n + 127) / 128) * 128;
    const size_t total = static_cast<size_t>(npad) * k;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t kg = static_cast<size_t>(k >> 6);
    if (i < total) {
        const int b = static_cast<int>(i & 7);
        const int h = static_cast<int>((i >> 3) & 1);
        const int lane = static_cast<int>((i >> 4) & 31);
        const int a = static_cast<int>((i >> 9) & 7);
        const size_t tg = i >> 12;
        const size_t row = (tg / kg) * 64 + a * 8 + (lane >> 2);
        const int p = 16 * (b >> 2) + 4 * (lane & 3) + (b & 3);
        const int kin = 16 * (p >> 4) + 2 * ((p & 15) >> 2) + (p & 1) + 8 * ((p & 3) >> 1);
        const size_t col = (tg % kg) * 64 + h * 32 + kin;
        dst_codes[i] = (row < static_cast<size_t>(n)) ? raw_codes[row * k + col] : 0u;
    }
    const size_t total_s = static_cast<size_t>(npad) * (k >> 5);
    if (i < total_s) {
        const int h = static_cast<int>(i & 1);
        const int r = static_cast<int>((i >> 1) & 63);
        const size_t tg = i >> 7;
        const size_t row = (tg / kg) * 64 + r;
        const size_t g = tg % kg;
        dst_scales[i] = (row < static_cast<size_t>(n)) ? raw_scales[row * (k >> 5) + g * 2 + h] : 127u;
    }
}

__device__ __forceinline__ uint8_t f32_to_e2m1(float x) {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    uint8_t mag;
    if (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.5f) mag = 4u;
    else if (a < 3.5f) mag = 5u;
    else if (a < 5.0f) mag = 6u;
    else mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ float e2m1_to_f32(uint8_t nib) {
    constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = LUT[nib & 7u];
    return (nib & 8u) ? -v : v;
}

// GPU BF16 -> raw NVFP4 codes [n, k/2] + E4M3 scales [n, k/16] (16 threads per group).
// When mse_align != 0, searches a small per-block scale multiplier grid to minimize ||W_bf16 - W_dequant||_2^2.
// Grid: (ceil(n * (k/16) / 16)), Block: 256 (16 half-warps).
extern "C" __global__ void __launch_bounds__(256) nemochonk_quant_nvfp4_bf16(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ raw_codes,
    uint8_t* __restrict__ raw_scales,
    float global_scale,
    int n, int k, int mse_align) {
    const size_t total_g = static_cast<size_t>(n) * (k >> 4);
    const int hw = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const size_t gid = static_cast<size_t>(blockIdx.x) * 16 + hw;
    if (gid >= total_g) return;
    const float v = bf16_f32(src[gid * 16 + hl]);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

    __nv_fp8_storage_t best_sb = 0;
    uint32_t best_nib = 0;
    if (mse_align != 0 && global_scale > 0.0f && amax > 0.0f) {
        constexpr float MULTS[8] = {1.00f, 0.94f, 0.88f, 0.82f, 0.76f, 0.70f, 1.06f, 1.12f};
        float best_err = 3.402823466e+38f;
        const float base = amax / (6.0f * global_scale);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(base * MULTS[m], __NV_SATFINITE, __NV_E4M3);
            const float s_dec = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3))) * global_scale;
            const float inv_s = (s_dec > 0.0f) ? (1.0f / s_dec) : 0.0f;
            const uint8_t nib = f32_to_e2m1(v * inv_s);
            const float diff = v - e2m1_to_f32(nib) * s_dec;
            float err = diff * diff;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) err += __shfl_xor_sync(0xffffffffu, err, off);
            if (err < best_err) {
                best_err = err;
                best_sb = sb;
                best_nib = nib;
            }
        }
    } else {
        const float s_raw = (global_scale > 0.0f) ? (amax / (6.0f * global_scale)) : 0.0f;
        best_sb = __nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3);
        const float s_dec = __half2float(__half(__nv_cvt_fp8_to_halfraw(best_sb, __NV_E4M3))) * global_scale;
        const float inv_s = (s_dec > 0.0f) ? (1.0f / s_dec) : 0.0f;
        best_nib = f32_to_e2m1(v * inv_s);
    }
    const uint32_t hi_nib = __shfl_down_sync(0xffffffffu, best_nib, 1);
    if ((hl & 1) == 0) {
        raw_codes[gid * 8 + (hl >> 1)] = static_cast<uint8_t>((best_nib & 0xFu) | ((hi_nib & 0xFu) << 4));
    }
    if (hl == 0) raw_scales[gid] = static_cast<uint8_t>(best_sb);
}

// GPU packer matching nvfp4.zig:packWords + nvfp4.zig:packScales bit-for-bit.
extern "C" __global__ void __launch_bounds__(256) nemochonk_pack_nvfp4(
    const uint8_t* __restrict__ raw_codes,
    const uint8_t* __restrict__ raw_scales,
    uint32_t* __restrict__ dst_words,
    uint8_t* __restrict__ dst_scales,
    int n, int k) {
    const int npad = ((n + 127) / 128) * 128;
    const size_t kg = static_cast<size_t>(k >> 6);
    const size_t total_w = static_cast<size_t>(npad >> 6) * kg * 512;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_w) {
        const int v = static_cast<int>(idx & 1);
        const int lane = static_cast<int>((idx >> 1) & 31);
        const int j = static_cast<int>((idx >> 6) & 7);
        const size_t tg = idx >> 9;
        const size_t g = tg % kg;
        const size_t row = (tg / kg) * 64 + j * 8 + (lane >> 2);
        uint32_t word = 0u;
        if (row < static_cast<size_t>(n)) {
            static constexpr int offs[8] = {0, 8, 16, 24, 1, 9, 17, 25};
            const uint8_t* crow = raw_codes + row * (k >> 1);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int inp = static_cast<int>(g) * 64 + 32 * v + 2 * (lane & 3) + offs[p];
                const uint8_t byte = crow[inp >> 1];
                const uint32_t nib = (inp & 1) ? (byte >> 4) : (byte & 0xFu);
                word |= nib << (4 * p);
            }
        }
        dst_words[idx] = word;
    }
    const size_t total_s = static_cast<size_t>(npad) * (k >> 4);
    if (idx < total_s) {
        const int q = static_cast<int>(idx & 3);
        const int c = static_cast<int>((idx >> 2) & 63);
        const size_t tg = idx >> 8;
        const size_t g = tg % kg;
        const size_t row = (tg / kg) * 64 + c;
        dst_scales[idx] = (row < static_cast<size_t>(n)) ? raw_scales[row * (k >> 4) + g * 4 + q] : 0u;
    }
}

}  // namespace tf_nemochonk
