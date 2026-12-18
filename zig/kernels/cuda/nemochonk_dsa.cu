// NemoChonk (Mistral Large 5) DSA NoPE Sparse MQA kernels: LayerNorm, KV/indexer write, indexer score, top-k, MQA.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace tf_nemochonk_dsa {

__device__ __forceinline__ float bf16_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_bf16(float x) { return __float2bfloat16_rn(x); }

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

// Standard LayerNorm with weight and bias (eps = 1e-6): used by indexer q_input_norm (3072) and k_norm (128).
extern "C" __global__ void nemochonk_layernorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int R, int D, float eps) {
    const int r = blockIdx.x;
    if (r >= R) return;
    __shared__ float smem[32];
    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * D;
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

// Append R tokens of MQA K, V [R, 256] and indexer K [R, 128] into linear caches at [pos0 .. pos0+R-1].
extern "C" __global__ void nemochonk_kv_idx_write(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ idx_k_in,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ idx_cache,
    int R, int pos0, int D_kv, int D_idx) {
    const int r = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const size_t dst_pos = static_cast<size_t>(pos0 + r);
    if (d < D_kv) {
        k_cache[dst_pos * D_kv + d] = k_in[static_cast<size_t>(r) * D_kv + d];
        v_cache[dst_pos * D_kv + d] = v_in[static_cast<size_t>(r) * D_kv + d];
    }
    if (d < D_idx && idx_k_in != nullptr && idx_cache != nullptr) {
        idx_cache[dst_pos * D_idx + d] = idx_k_in[static_cast<size_t>(r) * D_idx + d];
    }
}

// DSA indexer scores: grid (ceil(max_len/4), R), block 128 (1 warp/key, 32 lanes * 4 = 128).
extern "C" __global__ void __launch_bounds__(128) nemochonk_dsa_indexer_scores(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ weights,
    const __nv_bfloat16* __restrict__ idx_cache,
    float* __restrict__ scores,
    int R, int pos0, int H_idx, int max_len) {
    constexpr int D = 128;
    const int r = blockIdx.y;
    if (r >= R) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + warp;
    if (j >= max_len) return;
    const int pos = pos0 + r;
    if (j > pos) {
        if (lane == 0) scores[static_cast<size_t>(r) * max_len + j] = -INFINITY;
        return;
    }

    const float scale = rsqrtf(static_cast<float>(D * H_idx));
    const __nv_bfloat16* krow = idx_cache + static_cast<size_t>(j) * D;
    float kv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) kv[i] = bf16_f32(krow[lane * 4 + i]);

    float total = 0.0f;
    for (int h = 0; h < H_idx; ++h) {
        const __nv_bfloat16* qrow = q_idx + (static_cast<size_t>(r) * H_idx + h) * D;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(bf16_f32(qrow[lane * 4 + i]), kv[i], dot);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if (lane == 0) {
            const float rel = dot > 0.0f ? dot : 0.0f;
            total = fmaf(bf16_f32(weights[static_cast<size_t>(r) * H_idx + h]) * scale, rel, total);
        }
    }
    if (lane == 0) scores[static_cast<size_t>(r) * max_len + j] = total;
}

// Exact sortable float32 -> uint32 key (order-preserving: larger float => larger uint32).
__device__ __forceinline__ uint32_t float_to_order(float x) {
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exact O(seq_len) 32-bit radix histogram top-k selector in shared memory: grid R, block 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_dsa_topk(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_idx,
    int R, int pos0, int topk, int max_len) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int n = pos0 + r + 1;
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

    if (threadIdx.x == 0) {
        prefix_val = 0u;
        rem_k = topk;
        write_pos = 0u;
    }
    __syncthreads();

    // 4-byte radix pass from MSB (shift=24) to LSB (shift=0) to find the exact k-th threshold key.
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[threadIdx.x] = 0u;
        __syncthreads();
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        const uint32_t pfx = prefix_val;
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            const uint32_t key = float_to_order(row[j]);
            if ((key & mask) == pfx) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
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
    // Pass 1: collect all indices strictly greater than threshold.
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        if (float_to_order(row[j]) > thresh) {
            const uint32_t slot = atomicAdd(&write_pos, 1u);
            if (slot < static_cast<uint32_t>(topk)) out[slot] = j;
        }
    }
    __syncthreads();
    // Pass 2: fill remaining slots with indices equal to threshold (up to topk).
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        if (float_to_order(row[j]) == thresh) {
            const uint32_t slot = atomicAdd(&write_pos, 1u);
            if (slot < static_cast<uint32_t>(topk)) out[slot] = j;
        }
    }
}

// NoPE Sparse/Dense MQA split-K (D=256, scale=0.0625): grid (n_heads, R, n_splits), block 128.
extern "C" __global__ void __launch_bounds__(128) nemochonk_sparse_mqa_split(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ partial_out,
    float* __restrict__ partial_ml,
    int R, int pos0, int n_heads, int topk, int n_splits) {
    constexpr int D = 256;
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int sp = blockIdx.z;
    if (h >= n_heads || r >= R || sp >= n_splits) return;

    const int pos = pos0 + r;
    const bool use_sparse = (topk_idx != nullptr) && (pos + 1 > topk);
    const int total_kv = use_sparse ? topk : (pos + 1);
    const int chunk = (total_kv + n_splits - 1) / n_splits;
    const int j_start = sp * chunk;
    const int j_end = min(total_kv, j_start + chunk);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = 0.0625f;  // 1 / sqrt(256)

    const __nv_bfloat16* qrow = q + (static_cast<size_t>(r) * n_heads + h) * D;
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = bf16_f32(qrow[lane * 8 + i]) * scale;

    const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(r) * topk) : nullptr;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int step = j_start + warp; step < j_end; step += 4) {
        const int kv_pos = use_sparse ? idx_row[step] : step;
        if (kv_pos < 0 || kv_pos > pos) continue;
        const __nv_bfloat16* krow = k_cache + static_cast<size_t>(kv_pos) * D;
        const __nv_bfloat16* vrow = v_cache + static_cast<size_t>(kv_pos) * D;

        float qk = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) qk = fmaf(qv[i], bf16_f32(krow[lane * 8 + i]), qk);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) qk += __shfl_xor_sync(0xffffffffu, qk, off);

        const float m_new = fmaxf(m_i, qk);
        const float rescale = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        const float p = expf(qk - m_new);
        l_i = l_i * rescale + p;
        m_i = m_new;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, bf16_f32(vrow[lane * 8 + i]), acc[i] * rescale);
    }

    // Reduce across the 4 warps in shared memory.
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][D];
    if (lane == 0) { sm_m[warp] = m_i; sm_l[warp] = l_i; }
#pragma unroll
    for (int i = 0; i < 8; ++i) sm_o[warp][lane * 8 + i] = acc[i];
    __syncthreads();

    if (warp == 0) {
        float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] == -INFINITY) ? 0.0f : expf(sm_m[0] - m_all);
        float w1 = (sm_m[1] == -INFINITY) ? 0.0f : expf(sm_m[1] - m_all);
        float w2 = (sm_m[2] == -INFINITY) ? 0.0f : expf(sm_m[2] - m_all);
        float w3 = (sm_m[3] == -INFINITY) ? 0.0f : expf(sm_m[3] - m_all);
        float l_all = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;

        const size_t base = (static_cast<size_t>(r) * n_heads + h) * n_splits + sp;
        if (lane == 0) {
            partial_ml[base * 2 + 0] = m_all;
            partial_ml[base * 2 + 1] = l_all;
        }
        float* dst = partial_out + base * D;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane * 8 + i;
            dst[d] = sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3;
        }
    }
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
