// NemoChonk (Mistral Large 5) DSA NoPE Sparse MQA: strided LN, multi-lane KV write, TC indexer, radix top-k, 16-head TC MQA.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "common/qmm_frag.cuh"

namespace tf_nemochonk_dsa {

constexpr int MAX_LANES = 16;

struct DsaLane {
    __nv_bfloat16* k_cache;
    __nv_bfloat16* v_cache;
    __nv_bfloat16* idx_cache;
    int pos0;
    int row0;
    int rows;
};

struct DsaLanes {
    DsaLane l[MAX_LANES];
    const int* pos_buf;
    int n;
    int pos_offset;
};

__device__ __forceinline__ int lane_pos0(const DsaLanes& lanes, int li) {
    return (lanes.pos_buf != nullptr) ? (lanes.pos_buf[li] + lanes.pos_offset) : lanes.l[li].pos0;
}

__device__ __forceinline__ float bf16_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_bf16(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ uint32_t pack2(__nv_bfloat16 a, __nv_bfloat16 b) {
    const uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    const uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}
__device__ __forceinline__ uint8_t bf16_to_fp8(__nv_bfloat16 x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(bf16_f32(x), __NV_SATFINITE, __NV_E4M3));
}
__device__ __forceinline__ uint4 fp8x8_to_bf16x8(uint2 u) {
    __nv_bfloat16 out[8];
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const __nv_fp8_e4m3 f = *reinterpret_cast<const __nv_fp8_e4m3*>(&b[k]);
        out[k] = f32_bf16(static_cast<float>(f));
    }
    return *reinterpret_cast<const uint4*>(out);
}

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

// Standard LayerNorm with weight, bias, and input row stride (eps = 1e-6).
extern "C" __global__ void nemochonk_layernorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int R, int D, int x_stride, float eps) {
    const int r = blockIdx.x;
    if (r >= R) return;
    __shared__ float smem[32];
    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * x_stride;
    __nv_bfloat16* yr = out + static_cast<size_t>(r) * D;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += bf16_f32(xr[d]);
    const float mean = block_sum(sum, smem) / static_cast<float>(D);
    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float diff = bf16_f32(xr[d]) - mean;
        var += diff * diff;
    }
    const float inv = rsqrtf(block_sum(var, smem) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float y = (bf16_f32(xr[d]) - mean) * inv * bf16_f32(w[d]) + bf16_f32(b[d]);
        yr[d] = f32_bf16(y);
    }
}

// Multi-lane KV + indexer K cache write from fused qkv [R, qkv_stride] (K at q_dim, V at q_dim+D_kv) and idx_k [R, D_idx].
// Grid: (ceil(D_kv/256), max_rows, n_lanes), Block: 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_kv_idx_write_lanes(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ idx_k,
    int q_dim, int qkv_stride, int D_kv, int D_idx,
    const DsaLanes lanes) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int r_local = blockIdx.y;
    const int li = blockIdx.z;
    if (li >= lanes.n) return;
    const DsaLane& ln = lanes.l[li];
    if (r_local >= ln.rows) return;
    const size_t r = static_cast<size_t>(ln.row0 + r_local);
    const size_t dst = static_cast<size_t>(lane_pos0(lanes, li) + r_local);
    if (d < D_kv) {
        ln.k_cache[dst * D_kv + d] = qkv[r * qkv_stride + q_dim + d];
        ln.v_cache[dst * D_kv + d] = qkv[r * qkv_stride + q_dim + D_kv + d];
    }
    if (d < D_idx && idx_k != nullptr && ln.idx_cache != nullptr) {
        ln.idx_cache[dst * D_idx + d] = idx_k[r * D_idx + d];
    }
}

// Multi-lane FP8 E4M3 KV + BF16 indexer K cache write.
extern "C" __global__ void __launch_bounds__(256) nemochonk_kv_idx_write_lanes_fp8(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ idx_k,
    int q_dim, int qkv_stride, int D_kv, int D_idx,
    const DsaLanes lanes) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int r_local = blockIdx.y;
    const int li = blockIdx.z;
    if (li >= lanes.n) return;
    const DsaLane& ln = lanes.l[li];
    if (r_local >= ln.rows) return;
    const size_t r = static_cast<size_t>(ln.row0 + r_local);
    const size_t dst = static_cast<size_t>(lane_pos0(lanes, li) + r_local);
    if (d < D_kv) {
        reinterpret_cast<uint8_t*>(ln.k_cache)[dst * D_kv + d] = bf16_to_fp8(qkv[r * qkv_stride + q_dim + d]);
        reinterpret_cast<uint8_t*>(ln.v_cache)[dst * D_kv + d] = bf16_to_fp8(qkv[r * qkv_stride + q_dim + D_kv + d]);
    }
    if (d < D_idx && idx_k != nullptr && ln.idx_cache != nullptr) {
        ln.idx_cache[dst * D_idx + d] = idx_k[r * D_idx + d];
    }
}

// Fast Tensor Core DSA indexer scores for prefill (R >= 8): BM=16 queries x BN=64 keys per CTA, 128 threads.
// Reads idx_cache [64, 128] ONCE across all 4 indexer heads and 16 query rows (64x less KV traffic).
// Grid: (ceil(max_len/64), ceil(R/16)), Block: 128.
extern "C" __global__ void __launch_bounds__(128) nemochonk_dsa_indexer_tc(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_buf,
    int w_off, int w_stride,
    const __nv_bfloat16* __restrict__ idx_cache,
    float* __restrict__ scores,
    int R, int pos0, int H_idx, int max_len) {
    constexpr int D = 128;
    constexpr int BM = 16;
    constexpr int BN = 64;
    const int k0 = blockIdx.x * BN;
    const int r0 = blockIdx.y * BM;
    if (k0 >= max_len || r0 >= R) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..3 -> keys k0 + warp*16 .. k0 + warp*16 + 15
    const int lane = tid & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;
    const float scale = rsqrtf(static_cast<float>(D * H_idx));

    __shared__ __align__(16) __nv_bfloat16 sm_k[BN][D];
    __shared__ __align__(16) __nv_bfloat16 sm_q[BM][D];

    // Load K[64, 128] ONCE into shared memory (16-byte vectorized loads).
    const int k_chunks = (BN * D) / 8;  // 1024 uint4s -> 8 per thread
    for (int i = tid; i < k_chunks; i += 128) {
        const int kr = i >> 4;
        const int kc = (i & 15) * 8;
        const int gk = k0 + kr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gk < max_len) v = *reinterpret_cast<const uint4*>(idx_cache + static_cast<size_t>(gk) * D + kc);
        *reinterpret_cast<uint4*>(&sm_k[kr][kc]) = v;
    }

    float tot[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    for (int h = 0; h < H_idx; ++h) {
        const int q_chunks = (BM * D) / 8;  // 256 uint4s -> 2 per thread
        for (int i = tid; i < q_chunks; i += 128) {
            const int qr = i >> 4;
            const int qc = (i & 15) * 8;
            const int gr = r0 + qr;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gr < R) v = *reinterpret_cast<const uint4*>(q_idx + (static_cast<size_t>(gr) * H_idx + h) * D + qc);
            *reinterpret_cast<uint4*>(&sm_q[qr][qc]) = v;
        }
        __syncthreads();

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q[gq][kk + 2 * t]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q[gq + 8][kk + 2 * t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q[gq][kk + 2 * t + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q[gq + 8][kk + 2 * t + 8]);
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int kr = warp * 16 + nj * 8 + gq;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][kk + 2 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][kk + 2 * t + 8]);
                qmm_frag::mma(acc[nj], a0, a1, a2, a3, b0, b1);
            }
        }

        const int gr0 = r0 + gq;
        const int gr1 = r0 + gq + 8;
        const float w0 = (gr0 < R) ? (bf16_f32(w_buf[static_cast<size_t>(gr0) * w_stride + w_off + h]) * scale) : 0.0f;
        const float w1 = (gr1 < R) ? (bf16_f32(w_buf[static_cast<size_t>(gr1) * w_stride + w_off + h]) * scale) : 0.0f;
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
            tot[nj][0] = fmaf(w0, acc[nj][0] > 0.0f ? acc[nj][0] : 0.0f, tot[nj][0]);
            tot[nj][1] = fmaf(w0, acc[nj][1] > 0.0f ? acc[nj][1] : 0.0f, tot[nj][1]);
            tot[nj][2] = fmaf(w1, acc[nj][2] > 0.0f ? acc[nj][2] : 0.0f, tot[nj][2]);
            tot[nj][3] = fmaf(w1, acc[nj][3] > 0.0f ? acc[nj][3] : 0.0f, tot[nj][3]);
        }
        __syncthreads();
    }

    const int gr0 = r0 + gq;
    const int gr1 = r0 + gq + 8;
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
        const int gk0 = k0 + warp * 16 + nj * 8 + 2 * t;
        const int gk1 = gk0 + 1;
        if (gr0 < R) {
            const int p0 = pos0 + gr0;
            if (gk0 < max_len) scores[static_cast<size_t>(gr0) * max_len + gk0] = (gk0 <= p0) ? tot[nj][0] : -INFINITY;
            if (gk1 < max_len) scores[static_cast<size_t>(gr0) * max_len + gk1] = (gk1 <= p0) ? tot[nj][1] : -INFINITY;
        }
        if (gr1 < R) {
            const int p1 = pos0 + gr1;
            if (gk0 < max_len) scores[static_cast<size_t>(gr1) * max_len + gk0] = (gk0 <= p1) ? tot[nj][2] : -INFINITY;
            if (gk1 < max_len) scores[static_cast<size_t>(gr1) * max_len + gk1] = (gk1 <= p1) ? tot[nj][3] : -INFINITY;
        }
    }
}

// Multi-lane decode DSA indexer scores (vectorized uint2 loads): grid (ceil(max_len/4), max_rows, n_lanes), block 128.
extern "C" __global__ void __launch_bounds__(128) nemochonk_dsa_indexer_lanes(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_buf,
    int w_off, int w_stride,
    float* __restrict__ scores,
    int H_idx, int max_len,
    const DsaLanes lanes) {
    constexpr int D = 128;
    const int li = blockIdx.y;
    if (li >= lanes.n) return;
    const DsaLane& ln = lanes.l[li];
    if (ln.rows <= 0) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + warp;
    if (j >= max_len) return;

    const int pos0 = lane_pos0(lanes, li);
    if (j > pos0 + ln.rows - 1) {
        if (lane == 0) {
            for (int r_local = 0; r_local < ln.rows; ++r_local) {
                scores[static_cast<size_t>(ln.row0 + r_local) * max_len + j] = -INFINITY;
            }
        }
        return;
    }

    const float scale = rsqrtf(static_cast<float>(D * H_idx));
    const uint2 k2 = *reinterpret_cast<const uint2*>(ln.idx_cache + static_cast<size_t>(j) * D + lane * 4);
    const __nv_bfloat162 ka = *reinterpret_cast<const __nv_bfloat162*>(&k2.x);
    const __nv_bfloat162 kb = *reinterpret_cast<const __nv_bfloat162*>(&k2.y);
    const float kv0 = __low2float(ka), kv1 = __high2float(ka), kv2 = __low2float(kb), kv3 = __high2float(kb);

    for (int r_local = 0; r_local < ln.rows; ++r_local) {
        const int r = ln.row0 + r_local;
        if (j > pos0 + r_local) {
            if (lane == 0) scores[static_cast<size_t>(r) * max_len + j] = -INFINITY;
            continue;
        }
        float total = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            const uint2 q2 = *reinterpret_cast<const uint2*>(q_idx + (static_cast<size_t>(r) * H_idx + h) * D + lane * 4);
            const __nv_bfloat162 qa = *reinterpret_cast<const __nv_bfloat162*>(&q2.x);
            const __nv_bfloat162 qb = *reinterpret_cast<const __nv_bfloat162*>(&q2.y);
            float dot = __low2float(qa) * kv0 + __high2float(qa) * kv1 + __low2float(qb) * kv2 + __high2float(qb) * kv3;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (lane == 0) {
                const float rel = dot > 0.0f ? dot : 0.0f;
                total = fmaf(bf16_f32(w_buf[static_cast<size_t>(r) * w_stride + w_off + h]) * scale, rel, total);
            }
        }
        if (lane == 0) scores[static_cast<size_t>(r) * max_len + j] = total;
    }
}

__device__ __forceinline__ uint32_t float_to_order(float x) {
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Multi-lane exact O(seq_len) 32-bit radix top-k selector: grid (max_rows, n_lanes), block 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_dsa_topk_lanes(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_idx,
    int topk, int max_len,
    const DsaLanes lanes) {
    const int r_local = blockIdx.x;
    const int li = blockIdx.y;
    if (li >= lanes.n) return;
    const DsaLane& ln = lanes.l[li];
    if (r_local >= ln.rows) return;
    const int r = ln.row0 + r_local;
    const int n = lane_pos0(lanes, li) + r_local + 1;
    int32_t* out = topk_idx + static_cast<size_t>(r) * topk;
    if (n <= topk) {
        for (int i = threadIdx.x; i < topk; i += blockDim.x) out[i] = (i < n) ? i : -1;
        return;
    }

    const float* row = scores + static_cast<size_t>(r) * max_len;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_val;
    __shared__ int32_t rem_k;
    __shared__ uint32_t write_pos;

    if (threadIdx.x == 0) { prefix_val = 0u; rem_k = topk; write_pos = 0u; }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[threadIdx.x] = 0u;
        __syncthreads();
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        const uint32_t pfx = prefix_val;
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            const uint32_t key = float_to_order(row[j]);
            if ((key & mask) == pfx) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int32_t need = rem_k;
            for (int b = 255; b >= 0; --b) {
                const int32_t cnt = static_cast<int32_t>(hist[b]);
                if (cnt >= need) {
                    prefix_val = pfx | (static_cast<uint32_t>(b) << shift);
                    rem_k = need;
                    break;
                }
                need -= cnt;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh = prefix_val;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        if (float_to_order(row[j]) > thresh) {
            const uint32_t slot = atomicAdd(&write_pos, 1u);
            if (slot < static_cast<uint32_t>(topk)) out[slot] = j;
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        if (float_to_order(row[j]) == thresh) {
            const uint32_t slot = atomicAdd(&write_pos, 1u);
            if (slot < static_cast<uint32_t>(topk)) out[slot] = j;
        }
    }
}

// 16-head shared-KV Tensor Core MQA (D=256, n_heads=16, n_kv_heads=1, scale=0.0625).
// Loads each KV block ONCE across all 16 Q heads (16x less KV traffic!).
// When n_splits == 1, writes BF16 directly to out_bf16; when n_splits > 1, writes FP32 partial_out/partial_ml.
// Grid: (max_rows, n_splits, n_lanes), Block: 128 threads (4 warps).
template <bool KV_FP8>
__device__ __forceinline__ void dsa_mqa_tc_lanes_impl(
    const __nv_bfloat16* __restrict__ q_buf,
    int q_stride,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ partial_out,
    float* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out_bf16,
    int n_heads, int topk, int n_splits,
    const DsaLanes& lanes) {
    constexpr int D = 256;
    constexpr int H = 16;
    constexpr int BKV = 32;
    constexpr int KV_STRIDE = D + 8;  // +8 BF16 padding eliminates shared bank conflicts on V gather

    const int r_local = blockIdx.x;
    const int sp = blockIdx.y;
    const int li = blockIdx.z;
    if (li >= lanes.n || sp >= n_splits) return;
    const DsaLane& ln = lanes.l[li];
    if (r_local >= ln.rows) return;

    const int r = ln.row0 + r_local;
    const int pos = lane_pos0(lanes, li) + r_local;
    const bool use_sparse = (topk_idx != nullptr) && (pos + 1 > topk);
    const int total_kv = use_sparse ? topk : (pos + 1);
    const int chunk = (total_kv + n_splits - 1) / n_splits;
    const int j_start = sp * chunk;
    const int j_end = min(total_kv, j_start + chunk);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int gq = lane >> 2;   // 0..7
    const int t = lane & 3;     // 0..3

    __shared__ __align__(16) __nv_bfloat16 sm_q[H][D];
    __shared__ __align__(16) __nv_bfloat16 sm_kv[BKV][KV_STRIDE];
    __shared__ float sm_s[H][BKV];
    __shared__ __align__(16) __nv_bfloat16 sm_p[H][BKV];
    __shared__ float sm_m[H];
    __shared__ float sm_l[H];
    __shared__ float sm_res[H];
    __shared__ int sm_pos[BKV];

    // Load Q[16, 256] once into shared memory (512 uint4s -> 4 per thread).
    const __nv_bfloat16* qrow = q_buf + static_cast<size_t>(r) * q_stride;
    for (int i = tid; i < (H * D) / 8; i += 128) {
        const int h = i >> 5;
        const int c = (i & 31) * 8;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (h < n_heads) v = *reinterpret_cast<const uint4*>(qrow + h * D + c);
        *reinterpret_cast<uint4*>(&sm_q[h][c]) = v;
    }
    if (tid < H) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    __syncthreads();

    float o_acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;

    const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(r) * topk) : nullptr;
    const __nv_bfloat16* kc = ln.k_cache;
    const __nv_bfloat16* vc = ln.v_cache;

    for (int jb = j_start; jb < j_end; jb += BKV) {
        const int n_tile = min(BKV, j_end - jb);
        if (tid < BKV) {
            int p = -1;
            if (tid < n_tile) {
                const int kp = use_sparse ? idx_row[jb + tid] : (jb + tid);
                if (kp >= 0 && kp <= pos) p = kp;
            }
            sm_pos[tid] = p;
        }
        __syncthreads();

        // Load K[32, 256] into sm_kv (1024 uint4s -> 8 per thread).
        for (int i = tid; i < (BKV * D) / 8; i += 128) {
            const int kr = i >> 5;
            const int c = (i & 31) * 8;
            const int kp = sm_pos[kr];
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (kp >= 0) {
                if constexpr (KV_FP8) {
                    const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kc) + static_cast<size_t>(kp) * D + c);
                    v = fp8x8_to_bf16x8(u);
                } else {
                    v = *reinterpret_cast<const uint4*>(kc + static_cast<size_t>(kp) * D + c);
                }
            }
            *reinterpret_cast<uint4*>(&sm_kv[kr][c]) = v;
        }
        __syncthreads();

        // S[16, 32] = Q[16, 256] @ K[32, 256]^T using m16n8k16 (each warp computes 8 keys).
        float s_acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q[gq][kk + 2 * t]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q[gq + 8][kk + 2 * t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q[gq][kk + 2 * t + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q[gq + 8][kk + 2 * t + 8]);
            const int kr = warp * 8 + gq;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_kv[kr][kk + 2 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_kv[kr][kk + 2 * t + 8]);
            qmm_frag::mma(s_acc, a0, a1, a2, a3, b0, b1);
        }
        const int kcol0 = warp * 8 + 2 * t;
        const bool ok0 = sm_pos[kcol0] >= 0;
        const bool ok1 = sm_pos[kcol0 + 1] >= 0;
        sm_s[gq][kcol0] = ok0 ? (s_acc[0] * 0.0625f) : -INFINITY;
        sm_s[gq][kcol0 + 1] = ok1 ? (s_acc[1] * 0.0625f) : -INFINITY;
        sm_s[gq + 8][kcol0] = ok0 ? (s_acc[2] * 0.0625f) : -INFINITY;
        sm_s[gq + 8][kcol0 + 1] = ok1 ? (s_acc[3] * 0.0625f) : -INFINITY;
        __syncthreads();

        // Online softmax for all 16 heads (4 warps x 4 heads/warp, 32 lanes = 32 keys).
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const int h = warp * 4 + hi;
            const float sv = sm_s[h][lane];
            float mb = sv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
            const float m_old = sm_m[h];
            const float m_new = fmaxf(m_old, mb);
            const float res = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float pv = (sv == -INFINITY) ? 0.0f : expf(sv - m_new);
            float lb = pv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) lb += __shfl_xor_sync(0xffffffffu, lb, off);
            sm_p[h][lane] = f32_bf16(pv);
            if (lane == 0) {
                sm_res[h] = res;
                sm_m[h] = m_new;
                sm_l[h] = sm_l[h] * res + lb;
            }
        }

        // Load V[32, 256] into sm_kv (overwriting K; sync ensures K MMA finished).
        for (int i = tid; i < (BKV * D) / 8; i += 128) {
            const int kr = i >> 5;
            const int c = (i & 31) * 8;
            const int kp = sm_pos[kr];
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (kp >= 0) {
                if constexpr (KV_FP8) {
                    const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(vc) + static_cast<size_t>(kp) * D + c);
                    v = fp8x8_to_bf16x8(u);
                } else {
                    v = *reinterpret_cast<const uint4*>(vc + static_cast<size_t>(kp) * D + c);
                }
            }
            *reinterpret_cast<uint4*>(&sm_kv[kr][c]) = v;
        }
        __syncthreads();

        // Rescale o_acc and accumulate P[16, 32] @ V[32, 256] (each warp owns 64 D-cols = 8 n8 tiles).
        const float res0 = sm_res[gq];
        const float res1 = sm_res[gq + 8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_acc[j][0] *= res0; o_acc[j][1] *= res0;
            o_acc[j][2] *= res1; o_acc[j][3] *= res1;
        }
#pragma unroll
        for (int kk = 0; kk < BKV; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_p[gq][kk + 2 * t]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_p[gq + 8][kk + 2 * t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_p[gq][kk + 2 * t + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_p[gq + 8][kk + 2 * t + 8]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int dc = warp * 64 + j * 8 + gq;
                const uint32_t b0 = pack2(sm_kv[kk + 2 * t][dc], sm_kv[kk + 2 * t + 1][dc]);
                const uint32_t b1 = pack2(sm_kv[kk + 2 * t + 8][dc], sm_kv[kk + 2 * t + 9][dc]);
                qmm_frag::mma(o_acc[j], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // Write final output (direct BF16 if n_splits == 1, else FP32 partials for merge).
    const int h0 = gq;
    const int h1 = gq + 8;
    if (n_splits == 1) {
        const float inv0 = (sm_l[h0] > 0.0f) ? (1.0f / sm_l[h0]) : 0.0f;
        const float inv1 = (sm_l[h1] > 0.0f) ? (1.0f / sm_l[h1]) : 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d0 = warp * 64 + j * 8 + 2 * t;
            if (h0 < n_heads) {
                *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (static_cast<size_t>(r) * n_heads + h0) * D + d0) =
                    __floats2bfloat162_rn(o_acc[j][0] * inv0, o_acc[j][1] * inv0);
            }
            if (h1 < n_heads) {
                *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (static_cast<size_t>(r) * n_heads + h1) * D + d0) =
                    __floats2bfloat162_rn(o_acc[j][2] * inv1, o_acc[j][3] * inv1);
            }
        }
    } else {
        if (tid < n_heads) {
            const size_t base = (static_cast<size_t>(r) * n_heads + tid) * n_splits + sp;
            partial_ml[base * 2 + 0] = sm_m[tid];
            partial_ml[base * 2 + 1] = sm_l[tid];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d0 = warp * 64 + j * 8 + 2 * t;
            if (h0 < n_heads) {
                const size_t b0 = (static_cast<size_t>(r) * n_heads + h0) * n_splits + sp;
                *reinterpret_cast<float2*>(partial_out + b0 * D + d0) = make_float2(o_acc[j][0], o_acc[j][1]);
            }
            if (h1 < n_heads) {
                const size_t b1 = (static_cast<size_t>(r) * n_heads + h1) * n_splits + sp;
                *reinterpret_cast<float2*>(partial_out + b1 * D + d0) = make_float2(o_acc[j][2], o_acc[j][3]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) nemochonk_dsa_mqa_tc_lanes(
    const __nv_bfloat16* __restrict__ q_buf, int q_stride, const int32_t* __restrict__ topk_idx,
    float* __restrict__ partial_out, float* __restrict__ partial_ml, __nv_bfloat16* __restrict__ out_bf16,
    int n_heads, int topk, int n_splits, const DsaLanes lanes) {
    dsa_mqa_tc_lanes_impl<false>(q_buf, q_stride, topk_idx, partial_out, partial_ml, out_bf16, n_heads, topk, n_splits, lanes);
}

extern "C" __global__ void __launch_bounds__(128) nemochonk_dsa_mqa_tc_lanes_fp8(
    const __nv_bfloat16* __restrict__ q_buf, int q_stride, const int32_t* __restrict__ topk_idx,
    float* __restrict__ partial_out, float* __restrict__ partial_ml, __nv_bfloat16* __restrict__ out_bf16,
    int n_heads, int topk, int n_splits, const DsaLanes lanes) {
    dsa_mqa_tc_lanes_impl<true>(q_buf, q_stride, topk_idx, partial_out, partial_ml, out_bf16, n_heads, topk, n_splits, lanes);
}

// Merge split-K MQA outputs into BF16 out [R, n_heads, D=256]. Grid: (n_heads, R), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256) nemochonk_sparse_mqa_merge(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out,
    int R, int n_heads, int n_splits) {
    constexpr int D = 256;
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_heads || r >= R || d >= D) return;

    const size_t base = (static_cast<size_t>(r) * n_heads + h) * n_splits;
    float m_all = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) m_all = fmaxf(m_all, partial_ml[(base + sp) * 2 + 0]);

    float l_all = 0.0f;
    float o_val = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float ms = partial_ml[(base + sp) * 2 + 0];
        const float ls = partial_ml[(base + sp) * 2 + 1];
        if (ms == -INFINITY) continue;
        const float w = expf(ms - m_all);
        l_all += ls * w;
        o_val += partial_out[(base + sp) * D + d] * w;
    }
    out[(static_cast<size_t>(r) * n_heads + h) * D + d] = f32_bf16(l_all > 0.0f ? (o_val / l_all) : 0.0f);
}

}  // namespace tf_nemochonk_dsa
