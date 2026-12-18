// NemoChonk (Mistral Large 5) Gated DeltaProduct (GDP): fused parallel front, split-DV 0-barrier recurrence, o_norm.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace tf_nemochonk_gdp {

constexpr int DK = 128;
constexpr int DV = 64;
constexpr int MAX_LANES = 16;

struct GdpLane {
    __nv_bfloat16* conv_state;
    __nv_bfloat16* conv_snap;
    float* ssm_state;
    float* ssm_snap;
    int row0;
    int rows;
};

struct GdpLanes {
    GdpLane l[MAX_LANES];
    int n;
};

__device__ __forceinline__ float bf16_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_bf16(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float silu_bf16(float x) {
    return bf16_f32(f32_bf16(x / (1.0f + expf(-x))));
}
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f32(float x) { return (x <= 20.0f) ? logf(1.0f + expf(x)) : x; }

__device__ __forceinline__ float conv4_silu(
    const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    int row0, int r_local, int c, int conv_dim, int PW) {
    const __nv_bfloat16* wr = conv_w + static_cast<size_t>(c) * 4;
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int at = r_local + tap;
        const float x = (at < 3)
            ? bf16_f32(conv_state[static_cast<size_t>(at) * conv_dim + c])
            : bf16_f32(proj[static_cast<size_t>(row0 + at - 3) * PW + c]);
        acc += x * bf16_f32(wr[tap]);
    }
    return silu_bf16(acc);
}

// Parallel GDP front across all rows & lanes: conv1d+SiLU + L2-norm(q, k) + alpha/beta gates.
// Grid: (n_heads, max_rows, n_lanes), Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256) nemochonk_gdp_front_lanes(
    const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ qn,
    float* __restrict__ kn,
    float* __restrict__ vn,
    float* __restrict__ ab,
    int n_heads, int H_hh, int PW,
    const GdpLanes lanes) {
    const int h = blockIdx.x;
    const int r_local = blockIdx.y;
    const int li = blockIdx.z;
    if (h >= n_heads || li >= lanes.n) return;
    const GdpLane& ln = lanes.l[li];
    if (r_local >= ln.rows) return;

    const int r = ln.row0 + r_local;
    const int q_dim = n_heads * DK;
    const int k_dim = n_heads * H_hh * DK;
    const int v_dim = n_heads * H_hh * DV;
    const int conv_dim = q_dim + k_dim + v_dim;
    const int decay_off = conv_dim + n_heads * DV;
    const int beta_off = decay_off + n_heads;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float wred[4];

    // 1. Q conv + L2-norm * (1/sqrt(DK)) on threads 0..127; V conv on threads 128..255.
    if (tid < DK) {
        const float qv = conv4_silu(proj, ln.conv_state, conv_w, ln.row0, r_local, h * DK + tid, conv_dim, PW);
        float ss = qv * qv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) wred[warp] = ss;
        __syncthreads();
        const float inv = rsqrtf(wred[0] + wred[1] + wred[2] + wred[3] + 1e-6f) * rsqrtf(static_cast<float>(DK));
        qn[(static_cast<size_t>(r) * n_heads + h) * DK + tid] = qv * inv;
    } else {
        const int vi = tid - DK;  // 0..127 -> covers u=0,1 (128 elems)
        const int v_base_c = q_dim + k_dim + h * H_hh * DV;
        if (vi < H_hh * DV) {
            const float vv = conv4_silu(proj, ln.conv_state, conv_w, ln.row0, r_local, v_base_c + vi, conv_dim, PW);
            vn[(static_cast<size_t>(r) * n_heads + h) * H_hh * DV + vi] = vv;
        }
        if (vi + 128 < H_hh * DV) {
            const float vv2 = conv4_silu(proj, ln.conv_state, conv_w, ln.row0, r_local, v_base_c + vi + 128, conv_dim, PW);
            vn[(static_cast<size_t>(r) * n_heads + h) * H_hh * DV + vi + 128] = vv2;
        }
        __syncthreads();
    }

    // 2. K[0..H_hh-1] conv + L2-norm on threads 0..127.
    for (int u = 0; u < H_hh; ++u) {
        if (tid < DK) {
            const int kc = q_dim + (h * H_hh + u) * DK + tid;
            const float kv = conv4_silu(proj, ln.conv_state, conv_w, ln.row0, r_local, kc, conv_dim, PW);
            float ss = kv * kv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if (lane == 0) wred[warp] = ss;
            __syncthreads();
            const float inv = rsqrtf(wred[0] + wred[1] + wred[2] + wred[3] + 1e-6f);
            kn[((static_cast<size_t>(r) * n_heads + h) * H_hh + u) * DK + tid] = kv * inv;
        } else {
            __syncthreads();
        }
        __syncthreads();
    }

    // 3. Decay alpha and Householder betas -> float4 ab[r, h].
    if (tid == 0) {
        const float neg_exp_a = -expf(bf16_f32(a_log[h]));
        const float g_in = bf16_f32(proj[static_cast<size_t>(r) * PW + decay_off + h]) + bf16_f32(dt_bias[h]);
        const float alpha = expf(neg_exp_a * softplus_f32(g_in));
        float* dst = ab + (static_cast<size_t>(r) * n_heads + h) * 4;
        dst[0] = alpha;
        for (int u = 0; u < H_hh && u < 3; ++u) {
            dst[1 + u] = sigmoid_f32(bf16_f32(proj[static_cast<size_t>(r) * PW + beta_off + h * H_hh + u]));
        }
    }
}

// Shift each lane's conv_state [3, conv_dim] past lane.rows rows (and write optional per-step conv_snap).
// Grid: (ceil(conv_dim / 256), n_lanes), Block: 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_gdp_shift_conv_lanes(
    const __nv_bfloat16* __restrict__ proj,
    int conv_dim, int PW, int64_t snap_stride,
    const GdpLanes lanes) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int li = blockIdx.y;
    if (c >= conv_dim || li >= lanes.n) return;
    const GdpLane& ln = lanes.l[li];
    const int rows = ln.rows;
    if (rows <= 0) return;

    __nv_bfloat16* cs = ln.conv_state;
    const __nv_bfloat16 w0 = cs[0 * static_cast<size_t>(conv_dim) + c];
    const __nv_bfloat16 w1 = cs[1 * static_cast<size_t>(conv_dim) + c];
    const __nv_bfloat16 w2 = cs[2 * static_cast<size_t>(conv_dim) + c];

    auto get_tap = [&](int idx) -> __nv_bfloat16 {
        if (idx == 0) return w0;
        if (idx == 1) return w1;
        if (idx == 2) return w2;
        return proj[static_cast<size_t>(ln.row0 + idx - 3) * PW + c];
    };

    if (ln.conv_snap != nullptr && rows > 1) {
        for (int t = 0; t + 1 < rows; ++t) {
            __nv_bfloat16* sn = ln.conv_snap + static_cast<size_t>(t) * snap_stride;
            sn[0 * static_cast<size_t>(conv_dim) + c] = get_tap(t + 1);
            sn[1 * static_cast<size_t>(conv_dim) + c] = get_tap(t + 2);
            sn[2 * static_cast<size_t>(conv_dim) + c] = get_tap(t + 3);
        }
    }
    cs[0 * static_cast<size_t>(conv_dim) + c] = get_tap(rows + 0);
    cs[1 * static_cast<size_t>(conv_dim) + c] = get_tap(rows + 1);
    cs[2 * static_cast<size_t>(conv_dim) + c] = get_tap(rows + 2);
}

// Split-DV zero-barrier GDP recurrence (H_hh=3): grid (n_heads, 4, n_lanes), block 128 (4 warps x 4 V-rows).
// 96 CTAs/lane saturates all 48 SMs on GB10; zero __syncthreads(), double-buffered prefetch.
extern "C" __global__ void __launch_bounds__(128) nemochonk_gdp_recurrence_lanes(
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const float* __restrict__ vn,
    const float* __restrict__ ab,
    __nv_bfloat16* __restrict__ out,
    int n_heads, int H_hh, int64_t snap_stride,
    const GdpLanes lanes) {
    const int h = blockIdx.x;
    const int dv_blk = blockIdx.y;  // 0..3 -> 16 V-rows per CTA
    const int li = blockIdx.z;
    if (h >= n_heads || li >= lanes.n) return;
    const GdpLane& ln = lanes.l[li];
    const int rows = ln.rows;
    if (rows <= 0) return;

    const int warp = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;  // 0..31 -> cols lane*4 .. lane*4+3
    const int row0 = dv_blk * 16 + warp * 4;
    const int col0 = lane * 4;

    float* sh = ln.ssm_state + static_cast<size_t>(h) * DV * DK;
    float S[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 w = *reinterpret_cast<const float4*>(sh + (row0 + j) * DK + col0);
        S[j][0] = w.x; S[j][1] = w.y; S[j][2] = w.z; S[j][3] = w.w;
    }

    auto load_step = [&](int r, float4& q4, float4 (&k4)[3], float4 (&v4)[3], float4& ab4) {
        q4 = *reinterpret_cast<const float4*>(qn + (static_cast<size_t>(r) * n_heads + h) * DK + col0);
        ab4 = *reinterpret_cast<const float4*>(ab + (static_cast<size_t>(r) * n_heads + h) * 4);
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            if (u < H_hh) {
                k4[u] = *reinterpret_cast<const float4*>(kn + ((static_cast<size_t>(r) * n_heads + h) * H_hh + u) * DK + col0);
                v4[u] = *reinterpret_cast<const float4*>(vn + ((static_cast<size_t>(r) * n_heads + h) * H_hh + u) * DV + row0);
            }
        }
    };

    float4 q4, k4[3], v4[3], ab4;
    load_step(ln.row0, q4, k4, v4, ab4);

    for (int t = 0; t < rows; ++t) {
        float4 nq4, nk4[3], nv4[3], nab4;
        if (t + 1 < rows) load_step(ln.row0 + t + 1, nq4, nk4, nv4, nab4);

        const float alpha = ab4.x;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            S[j][0] *= alpha; S[j][1] *= alpha; S[j][2] *= alpha; S[j][3] *= alpha;
        }

        const float betas[3] = {ab4.y, ab4.z, ab4.w};
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            if (u >= H_hh) break;
            const float ku0 = k4[u].x, ku1 = k4[u].y, ku2 = k4[u].z, ku3 = k4[u].w;
            const float vv[4] = {v4[u].x, v4[u].y, v4[u].z, v4[u].w};
            const float bu = betas[u];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float dot = S[j][0] * ku0 + S[j][1] * ku1 + S[j][2] * ku2 + S[j][3] * ku3;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                const float delta = (vv[j] - dot) * bu;
                S[j][0] = fmaf(delta, ku0, S[j][0]);
                S[j][1] = fmaf(delta, ku1, S[j][1]);
                S[j][2] = fmaf(delta, ku2, S[j][2]);
                S[j][3] = fmaf(delta, ku3, S[j][3]);
            }
        }

        const int r = ln.row0 + t;
        __nv_bfloat16* out_row = out + (static_cast<size_t>(r) * n_heads + h) * DV;
        __nv_bfloat16 o4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float dot = S[j][0] * q4.x + S[j][1] * q4.y + S[j][2] * q4.z + S[j][3] * q4.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            o4[j] = f32_bf16(dot);
        }
        if (lane == 0) {
            *reinterpret_cast<uint2*>(out_row + row0) = *reinterpret_cast<const uint2*>(o4);
        }

        if (ln.ssm_snap != nullptr && t + 1 < rows) {
            float* snh = ln.ssm_snap + static_cast<size_t>(t) * snap_stride + static_cast<size_t>(h) * DV * DK;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                *reinterpret_cast<float4*>(snh + (row0 + j) * DK + col0) = make_float4(S[j][0], S[j][1], S[j][2], S[j][3]);
            }
        }
        if (t + 1 < rows) {
            q4 = nq4; ab4 = nab4;
#pragma unroll
            for (int u = 0; u < 3; ++u) { k4[u] = nk4[u]; v4[u] = nv4[u]; }
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<float4*>(sh + (row0 + j) * DK + col0) = make_float4(S[j][0], S[j][1], S[j][2], S[j][3]);
    }
}

// Mamba2-style RMSNormGated(norm_before_gate=False, group_size=64, silu, eps=1e-5); reads gate from proj[r, gate_off..].
extern "C" __global__ void __launch_bounds__(64) nemochonk_gdp_onorm_gate(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int R, int n_heads, int gate_off, int PW, float eps) {
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_heads || r >= R || d >= DV) return;
    const size_t idx = (static_cast<size_t>(r) * n_heads + h) * DV + d;
    const float g = bf16_f32(proj[static_cast<size_t>(r) * PW + gate_off + h * DV + d]);
    const float y = bf16_f32(x[idx]) * (g / (1.0f + expf(-g)));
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
