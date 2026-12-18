// NemoChonk (Mistral Large 5) Gated DeltaProduct (GDP) kernels: conv1d+SiLU, 3-Householder recurrence, Mamba2 o_norm.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace tf_nemochonk_gdp {

__device__ __forceinline__ float bf16_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_bf16(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f32(float x) { return (x <= 20.0f) ? logf(1.0f + expf(x)) : x; }

// Causal width-4 depthwise conv1d + SiLU over [R, D] with BF16 conv_state [3, D] and optional per-step snap.
extern "C" __global__ void nemochonk_gdp_conv1d_silu(
    const __nv_bfloat16* __restrict__ in_buf,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ out_buf,
    __nv_bfloat16* __restrict__ conv_snap,
    int64_t snap_stride,
    int R, int D) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    const __nv_bfloat16* wr = weight + static_cast<size_t>(c) * 4;
    const float w0 = bf16_f32(wr[0]);
    const float w1 = bf16_f32(wr[1]);
    const float w2 = bf16_f32(wr[2]);
    const float w3 = bf16_f32(wr[3]);

    float s0 = bf16_f32(conv_state[0 * static_cast<size_t>(D) + c]);
    float s1 = bf16_f32(conv_state[1 * static_cast<size_t>(D) + c]);
    float s2 = bf16_f32(conv_state[2 * static_cast<size_t>(D) + c]);

    for (int t = 0; t < R; ++t) {
        const float x = bf16_f32(in_buf[static_cast<size_t>(t) * D + c]);
        float acc = 0.0f;
        acc += s0 * w0;
        acc += s1 * w1;
        acc += s2 * w2;
        acc += x * w3;
        out_buf[static_cast<size_t>(t) * D + c] = f32_bf16(silu_f32(acc));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_snap != nullptr && t + 1 < R) {
            __nv_bfloat16* sn = conv_snap + static_cast<size_t>(t) * snap_stride;
            sn[0 * static_cast<size_t>(D) + c] = f32_bf16(s0);
            sn[1 * static_cast<size_t>(D) + c] = f32_bf16(s1);
            sn[2 * static_cast<size_t>(D) + c] = f32_bf16(s2);
        }
    }
    conv_state[0 * static_cast<size_t>(D) + c] = f32_bf16(s0);
    conv_state[1 * static_cast<size_t>(D) + c] = f32_bf16(s1);
    conv_state[2 * static_cast<size_t>(D) + c] = f32_bf16(s2);
}

// Gated DeltaProduct (DK=128, DV=64, H_hh=3) with full FP32 state [n_heads, 64, 128] in registers (256 threads).
extern "C" __global__ void __launch_bounds__(256) nemochonk_gdp_recurrence(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay,
    const __nv_bfloat16* __restrict__ beta,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ state_snap,
    int64_t snap_stride,
    int R, int n_heads, int H_hh) {
    constexpr int DK = 128;
    constexpr int DV = 64;
    const int h = blockIdx.x;
    if (h >= n_heads) return;

    const int warp = threadIdx.x >> 5;  // 0..7 -> rows warp*8 .. warp*8+7
    const int lane = threadIdx.x & 31;  // 0..31 -> cols lane*4 .. lane*4+3
    const int row0 = warp * 8;
    const int col0 = lane * 4;

    float* sh = state + static_cast<size_t>(h) * DV * DK;
    float S[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float4 w = *reinterpret_cast<const float4*>(sh + (row0 + r) * DK + col0);
        S[r][0] = w.x; S[r][1] = w.y; S[r][2] = w.z; S[r][3] = w.w;
    }

    const float neg_exp_a = -expf(bf16_f32(a_log[h]));
    const float bias_h = bf16_f32(dt_bias[h]);
    const float q_scale = rsqrtf(static_cast<float>(DK));

    __shared__ float k_vec[DK];
    __shared__ float q_vec[DK];
    __shared__ float v_vec[DV];
    __shared__ float norm_red[8];

    for (int t = 0; t < R; ++t) {
        // 1. Apply token decay ONCE before the Householder updates.
        const float g_in = bf16_f32(decay[static_cast<size_t>(t) * n_heads + h]) + bias_h;
        const float alpha = expf(neg_exp_a * softplus_f32(g_in));
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            S[r][0] *= alpha; S[r][1] *= alpha; S[r][2] *= alpha; S[r][3] *= alpha;
        }

        // 2. Apply H_hh (=3) sequential Householder delta-rule updates.
        for (int u = 0; u < H_hh; ++u) {
            const size_t k_off = ((static_cast<size_t>(t) * n_heads + h) * H_hh + u) * DK;
            const size_t v_off = ((static_cast<size_t>(t) * n_heads + h) * H_hh + u) * DV;
            if (threadIdx.x < DK) k_vec[threadIdx.x] = bf16_f32(k[k_off + threadIdx.x]);
            if (threadIdx.x < DV) v_vec[threadIdx.x] = bf16_f32(v[v_off + threadIdx.x]);
            __syncthreads();

            // L2-normalize k_vec across 128 elements (warp 0..3 each hold 32 elements).
            float kss = 0.0f;
            if (threadIdx.x < DK) {
                const float kv = k_vec[threadIdx.x];
                kss = kv * kv;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) kss += __shfl_xor_sync(0xffffffffu, kss, off);
            if (lane == 0) norm_red[warp] = kss;
            __syncthreads();
            const float k_inv = rsqrtf(norm_red[0] + norm_red[1] + norm_red[2] + norm_red[3] + 1e-6f);
            const float ku0 = k_vec[col0 + 0] * k_inv;
            const float ku1 = k_vec[col0 + 1] * k_inv;
            const float ku2 = k_vec[col0 + 2] * k_inv;
            const float ku3 = k_vec[col0 + 3] * k_inv;

            const float beta_u = sigmoid_f32(bf16_f32(beta[(static_cast<size_t>(t) * n_heads + h) * H_hh + u]));

#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float dot = S[r][0] * ku0 + S[r][1] * ku1 + S[r][2] * ku2 + S[r][3] * ku3;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                const float delta = (v_vec[row0 + r] - dot) * beta_u;
                S[r][0] = fmaf(delta, ku0, S[r][0]);
                S[r][1] = fmaf(delta, ku1, S[r][1]);
                S[r][2] = fmaf(delta, ku2, S[r][2]);
                S[r][3] = fmaf(delta, ku3, S[r][3]);
            }
            __syncthreads();
        }

        // 3. Read output ONCE with L2-normalized q * (1 / sqrt(DK)).
        const size_t q_off = (static_cast<size_t>(t) * n_heads + h) * DK;
        if (threadIdx.x < DK) q_vec[threadIdx.x] = bf16_f32(q[q_off + threadIdx.x]);
        __syncthreads();

        float qss = 0.0f;
        if (threadIdx.x < DK) {
            const float qv = q_vec[threadIdx.x];
            qss = qv * qv;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) qss += __shfl_xor_sync(0xffffffffu, qss, off);
        if (lane == 0) norm_red[warp] = qss;
        __syncthreads();
        const float q_inv = rsqrtf(norm_red[0] + norm_red[1] + norm_red[2] + norm_red[3] + 1e-6f) * q_scale;
        const float qu0 = q_vec[col0 + 0] * q_inv;
        const float qu1 = q_vec[col0 + 1] * q_inv;
        const float qu2 = q_vec[col0 + 2] * q_inv;
        const float qu3 = q_vec[col0 + 3] * q_inv;

        __nv_bfloat16* out_row = out + (static_cast<size_t>(t) * n_heads + h) * DV;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float dot = S[r][0] * qu0 + S[r][1] * qu1 + S[r][2] * qu2 + S[r][3] * qu3;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (lane == 0) out_row[row0 + r] = f32_bf16(dot);
        }
        if (state_snap != nullptr && t + 1 < R) {
            float* snh = state_snap + static_cast<size_t>(t) * snap_stride + static_cast<size_t>(h) * DV * DK;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                *reinterpret_cast<float4*>(snh + (row0 + r) * DK + col0) = make_float4(S[r][0], S[r][1], S[r][2], S[r][3]);
            }
        }
        __syncthreads();
    }

    // Write final state back once.
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        *reinterpret_cast<float4*>(sh + (row0 + r) * DK + col0) = make_float4(S[r][0], S[r][1], S[r][2], S[r][3]);
    }
}

// Mamba2-style RMSNormGated(norm_before_gate=False, group_size=64, silu, eps=1e-5); grid (n_heads, R), block 64.
extern "C" __global__ void __launch_bounds__(64) nemochonk_gdp_onorm_gate(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int R, int n_heads, int DV, float eps) {
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_heads || r >= R || d >= DV) return;
    const size_t idx = (static_cast<size_t>(r) * n_heads + h) * DV + d;
    const float y = bf16_f32(x[idx]) * silu_f32(bf16_f32(gate[idx]));
    float ss = y * y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float warp_ss[2];
    if ((d & 31) == 0) warp_ss[d >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((warp_ss[0] + warp_ss[1]) / static_cast<float>(DV) + eps);
    out[idx] = f32_bf16(y * inv * bf16_f32(w[h * DV + d]));
}

}  // namespace tf_nemochonk_gdp
