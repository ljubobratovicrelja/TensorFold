// NemoChonk (Mistral Large 5) Latent MoE: routing, GPU MXFP4 pack, expert plan, grouped TC MXFP4 W1/W2, combine+norm.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "common/cp_async.cuh"
#include "common/fp_pairs.cuh"
#include "common/qmm_frag.cuh"

namespace tf_nemochonk_moe {

constexpr int NTW = 4;        // 4 n8 tiles = 32 output columns per warp
constexpr int COLS = 32;
constexpr int BLOCK4 = 34;    // 32 uint4 of E2M1 nibbles + 2 uint4 of UE8M0 scales = 544 bytes (exact zero bloat)
constexpr int XBYTES_TILE = 2 * 32 * 16;  // 1024 bytes per 16-row x 32-BF16 tile

using tf_common::cp16;
using tf_common::cp4;
using tf_common::cp_commit;
using tf_common::cp_wait;
using tf_common::fp4pair;
using tf_common::ld_nc;

__device__ __forceinline__ float bf16_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_bf16(float x) { return __float2bfloat16_rn(x); }

// Exact IEEE-754 UE8M0 scale byte -> FP32 (0 => 2^-127 subnormal, 1..254 => 2^(s-127), 255 => NaN).
__device__ __forceinline__ float ue8m0_f32(uint32_t s) {
    if (s == 255u) return __uint_as_float(0x7FC00000u);
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(s << 23);
}

__device__ __forceinline__ uint32_t comp(const uint4& v, int c) {
    return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w;
}

__device__ __forceinline__ void mma0(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                     uint32_t b0, uint32_t b1) {
    qmm_frag::mma0(d, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                    uint32_t b0, uint32_t b1) {
    qmm_frag::mma(d, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ float clamped_relu2(float x, float clamp_scale, float inv_clamp) {
    const float c = clamp_scale * tanhf(x * inv_clamp);
    const float r = (c != c) ? c : (c > 0.0f ? c : 0.0f);
    return r * r;
}

__device__ __forceinline__ bool beats(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

// Sigmoid + score-space bias top-k routing (E <= 1024, topk <= 32). One warp per row.
// When auto_k_min > 0, keeps the fewest top experts (>= auto_k_min, <= topk) covering auto_mass_thresh of top-k
// sigmoid mass, emits (-1, 0.0) for dropped slots, and renormalizes kept weights to routed_scale.
// When k_hist != nullptr, records kept_k into k_hist[layer_idx * 32 + (kept_k - 1)].
extern "C" __global__ void __launch_bounds__(32) nemochonk_route_sigmoid_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_wt,
    int R, int E, int topk, float routed_scale,
    int auto_k_min, float auto_mass_thresh,
    int layer_idx, unsigned long long* __restrict__ k_hist) {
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

    int kept_k = topk;
    float kept_total = total;
    if (auto_k_min > 0 && topk > 1) {
        const int kmin = (auto_k_min < 1) ? 1 : (auto_k_min > topk ? topk : auto_k_min);
        const float target = total * auto_mass_thresh;
        float cum = 0.0f;
        int chosen = topk;
        for (int k = 0; k < topk; ++k) {
            const float sk = __shfl_sync(0xffffffffu, mine_s, k);
            cum += sk;
            if (k + 1 >= kmin && cum >= target) {
                chosen = k + 1;
                break;
            }
        }
        kept_k = chosen;
        kept_total = cum;
    }

    if (lane == 0 && k_hist != nullptr && kept_k >= 1 && kept_k <= 32) {
        atomicAdd(k_hist + static_cast<size_t>(layer_idx) * 32 + (kept_k - 1), 1ULL);
    }

    if (lane < topk) {
        if (lane < kept_k) {
            const float w = (kept_total > 0.0f) ? (mine_s / kept_total) * routed_scale : 0.0f;
            top_idx[static_cast<size_t>(r) * topk + lane] = mine_e;
            top_wt[static_cast<size_t>(r) * topk + lane] = w;
        } else {
            top_idx[static_cast<size_t>(r) * topk + lane] = -1;
            top_wt[static_cast<size_t>(r) * topk + lane] = 0.0f;
        }
    }
}

// GPU lossless packer: raw MXFP4 codes [E, N, K/2] + UE8M0 scales [E, N, K/32] -> packed [E, N/32, K/32, 34] uint4.
// Grid: (K/32, N/32, E), Block: 32 threads (1 warp per 32x32 block).
extern "C" __global__ void __launch_bounds__(32) nemochonk_moe_pack_mxfp4(
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    uint4* __restrict__ packed,
    int E, int N, int K) {
    const int g = blockIdx.x;
    const int cb = blockIdx.y;
    const int e = blockIdx.z;
    const int KG = K >> 5;
    const int NB = N >> 5;
    if (g >= KG || cb >= NB || e >= E) return;

    const int lane = threadIdx.x;
    const int gq = lane >> 2;
    const int t = lane & 3;
    const int kbytes = K >> 1;

    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = cb * 32 + j * 8 + gq;
        const uint8_t* crow = codes + (static_cast<size_t>(e) * N + row) * kbytes + g * 16;
        const uint32_t lo = static_cast<uint32_t>(crow[2 * t]) | (static_cast<uint32_t>(crow[2 * t + 1]) << 8);
        const uint32_t hi = static_cast<uint32_t>(crow[8 + 2 * t]) | (static_cast<uint32_t>(crow[8 + 2 * t + 1]) << 8);
        const uint32_t n0 = lo & 0xFu, n4 = (lo >> 4) & 0xFu, n1 = (lo >> 8) & 0xFu, n5 = (lo >> 12) & 0xFu;
        const uint32_t n2 = hi & 0xFu, n6 = (hi >> 4) & 0xFu, n3 = (hi >> 8) & 0xFu, n7 = (hi >> 12) & 0xFu;
        w[j] = n0 | (n1 << 4) | (n2 << 8) | (n3 << 12) | (n4 << 16) | (n5 << 20) | (n6 << 24) | (n7 << 28);
    }
    uint4* dst = packed + ((static_cast<size_t>(e) * NB + cb) * KG + g) * BLOCK4;
    dst[lane] = make_uint4(w[0], w[1], w[2], w[3]);

    if (lane < 4) {
        uint8_t sb[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r0 = cb * 32 + j * 8 + 2 * lane;
            sb[2 * j + 0] = scales[(static_cast<size_t>(e) * N + r0) * KG + g];
            sb[2 * j + 1] = scales[(static_cast<size_t>(e) * N + r0 + 1) * KG + g];
        }
        uint2 u;
        u.x = static_cast<uint32_t>(sb[0]) | (static_cast<uint32_t>(sb[1]) << 8) |
              (static_cast<uint32_t>(sb[2]) << 16) | (static_cast<uint32_t>(sb[3]) << 24);
        u.y = static_cast<uint32_t>(sb[4]) | (static_cast<uint32_t>(sb[5]) << 8) |
              (static_cast<uint32_t>(sb[6]) << 16) | (static_cast<uint32_t>(sb[7]) << 24);
        reinterpret_cast<uint2*>(dst + 32)[lane] = u;
    }
}

// Single-CTA expert grouper for any P pairs and E <= 1024 experts. Emits items (e, first, cnt), members, counts[2].
extern "C" __global__ void __launch_bounds__(1024) nemochonk_moe_plan(
    const int32_t* __restrict__ picks,
    int P, int E, int T,
    int32_t* __restrict__ members,
    int32_t* __restrict__ items,
    int32_t* __restrict__ counts) {
    __shared__ int cnt[1024];
    __shared__ int cur[1024];
    __shared__ int wsum[3][32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    cnt[tid] = 0;
    __syncthreads();

    for (int p = tid; p < P; p += 1024) {
        const int e = picks[p];
        if (e >= 0 && e < E) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();

    const int c = (tid < E) ? cnt[tid] : 0;
    const int tiles = (c + T - 1) / T;
    int a = c, b = tiles, u = (c > 0) ? 1 : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int ua = __shfl_up_sync(0xffffffffu, a, o);
        const int ub = __shfl_up_sync(0xffffffffu, b, o);
        const int uu = __shfl_up_sync(0xffffffffu, u, o);
        if (lane >= o) { a += ua; b += ub; u += uu; }
    }
    if (lane == 31) { wsum[0][warp] = a; wsum[1][warp] = b; wsum[2][warp] = u; }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            int v = wsum[s][lane];
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int w = __shfl_up_sync(0xffffffffu, v, o);
                if (lane >= o) v += w;
            }
            wsum[s][lane] = v;
        }
    }
    __syncthreads();
    const int off = (warp ? wsum[0][warp - 1] : 0) + a - c;
    const int ioff = (warp ? wsum[1][warp - 1] : 0) + b - tiles;
    if (tid == 0) {
        counts[0] = wsum[1][31];
        counts[1] = wsum[2][31];
    }
    if (tid < E) {
        cur[tid] = off;
        for (int j = 0; j < tiles; ++j) {
            int32_t* it = items + 3 * (ioff + j);
            it[0] = tid;
            it[1] = off + T * j;
            it[2] = min(T, c - T * j);
        }
    }
    __syncthreads();

    for (int p = tid; p < P; p += 1024) {
        const int e = picks[p];
        if (e >= 0 && e < E) {
            const int pos = atomicAdd(&cur[e], 1);
            members[pos] = p;
        }
    }
}

template <int EPI, int RT>
__device__ __forceinline__ void store_epilogue(
    const float (&acc)[RT][NTW][4], int r, void* out, int N, int col0,
    int pr0, int pr1, bool v0, bool v1, float clamp_scale, float inv_clamp) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (!(h ? v1 : v0)) continue;
        const size_t row = static_cast<size_t>(h ? pr1 : pr0) * N;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
            const int col = col0 + 8 * j;
            const float a0 = acc[r][j][2 * h];
            const float a1 = acc[r][j][2 * h + 1];
            if constexpr (EPI == 0) {
                *reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + row + col) = make_float2(a0, a1);
            } else {
                const float o0 = clamped_relu2(a0, clamp_scale, inv_clamp);
                const float o1 = clamped_relu2(a1, clamp_scale, inv_clamp);
                *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + row + col) =
                    __floats2bfloat162_rn(o0, o1);
            }
        }
    }
}

struct DecStage {
    uint4 w;
    uint2 s;
    uint2 xa[2], xb[2];
};

__device__ __forceinline__ void load_dec_stage(
    DecStage& st, const uint4* blk, int g, int lane, int t,
    const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1) {
    const uint4* b = blk + static_cast<size_t>(g) * BLOCK4;
    st.w = ld_nc(b + lane);
    st.s = tf_common::ld_nc2(reinterpret_cast<const uint2*>(b + 32) + t);
    const uint2 zero = make_uint2(0u, 0u);
    const int k0 = g * 32 + 4 * t;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        st.xa[h] = v0 ? __ldg(reinterpret_cast<const uint2*>(x0 + k0 + 16 * h)) : zero;
        st.xb[h] = v1 ? __ldg(reinterpret_cast<const uint2*>(x1 + k0 + 16 * h)) : zero;
    }
}

__device__ __forceinline__ void compute_dec_stage(float (&acc)[1][NTW][4], const DecStage& st, bool hi) {
    const uint32_t sx = st.s.x, sy = st.s.y;
#pragma unroll
    for (int j = 0; j < NTW; ++j) {
        const uint32_t word = comp(st.w, j);
        const uint32_t sw = (j < 2) ? sx : sy;
        const int sh = (j & 1) * 16;
        const float s0 = ue8m0_f32((sw >> sh) & 0xFFu);
        const float s1 = ue8m0_f32((sw >> (sh + 8)) & 0xFFu);
        float p[4];
        mma0(p, st.xa[0].x, st.xb[0].x, st.xa[0].y, st.xb[0].y, fp4pair(word, 0), fp4pair(word, 4));
        mma(p, st.xa[1].x, st.xb[1].x, st.xa[1].y, st.xb[1].y, fp4pair(word, 8), fp4pair(word, 12));
        float (&a)[4] = acc[0][j];
        a[0] = fmaf(p[0], s0, a[0]);
        a[1] = fmaf(p[1], s1, a[1]);
        if (hi) {
            a[2] = fmaf(p[2], s0, a[2]);
            a[3] = fmaf(p[3], s1, a[3]);
        }
    }
}

// Grouped Tensor Core MXFP4 MoE decode kernel (1 warp = 32 output cols, up to 16 rows/tile, 2-stage register pipeline).
template <int EPI, int WARPS>
__device__ __forceinline__ void decode_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    const uint4* __restrict__ W, int KG, int NB,
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts,
    const int32_t* __restrict__ members, void* __restrict__ out, int N,
    float clamp_scale, float inv_clamp) {
    const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
    const int units = __ldg(counts) * NB;
    for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
        const int it = unit / NB, cb = unit - it * NB;
        const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
        const uint4* blk = W + (static_cast<size_t>(e) * NB + cb) * static_cast<size_t>(KG) * BLOCK4;
        for (int r0 = 0; r0 < cnt; r0 += 16) {
            const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
            const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
            const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
            const int x0r = slots ? (pr0 / slots) : pr0;
            const int x1r = slots ? (pr1 / slots) : pr1;
            const __nv_bfloat16* x0 = X + static_cast<size_t>(x0r) * x_stride;
            const __nv_bfloat16* x1 = X + static_cast<size_t>(x1r) * x_stride;

            float acc[1][NTW][4];
#pragma unroll
            for (int j = 0; j < NTW; ++j) acc[0][j][0] = acc[0][j][1] = acc[0][j][2] = acc[0][j][3] = 0.0f;

            DecStage st[2];
            if (0 < KG) load_dec_stage(st[0], blk, 0, lane, t, x0, x1, v0, v1);
            if (1 < KG) load_dec_stage(st[1], blk, 1, lane, t, x0, x1, v0, v1);
            for (int g0 = 0; g0 < KG; g0 += 2) {
                compute_dec_stage(acc, st[0], v1);
                if (g0 + 2 < KG) load_dec_stage(st[0], blk, g0 + 2, lane, t, x0, x1, v0, v1);
                if (g0 + 1 < KG) {
                    compute_dec_stage(acc, st[1], v1);
                    if (g0 + 3 < KG) load_dec_stage(st[1], blk, g0 + 3, lane, t, x0, x1, v0, v1);
                }
            }
            store_epilogue<EPI, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, clamp_scale, inv_clamp);
        }
    }
}

template <int RT>
__device__ __forceinline__ void tile_compute(
    float (&acc)[RT][NTW][4], uint4 w, uint2 s, const char* xs, int lane) {
    uint4 xf[RT][2];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        xf[r][0] = *reinterpret_cast<const uint4*>(xs + r * XBYTES_TILE + lane * 16);
        xf[r][1] = *reinterpret_cast<const uint4*>(xs + r * XBYTES_TILE + (32 + lane) * 16);
    }
    const uint32_t sx = s.x, sy = s.y;
#pragma unroll
    for (int j = 0; j < NTW; ++j) {
        const uint32_t word = comp(w, j);
        const uint32_t b00 = fp4pair(word, 0), b01 = fp4pair(word, 4);
        const uint32_t b10 = fp4pair(word, 8), b11 = fp4pair(word, 12);
        const uint32_t sw = (j < 2) ? sx : sy;
        const int sh = (j & 1) * 16;
        const float s0 = ue8m0_f32((sw >> sh) & 0xFFu);
        const float s1 = ue8m0_f32((sw >> (sh + 8)) & 0xFFu);
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            float p[4];
            mma0(p, xf[r][0].x, xf[r][0].y, xf[r][0].z, xf[r][0].w, b00, b01);
            mma(p, xf[r][1].x, xf[r][1].y, xf[r][1].z, xf[r][1].w, b10, b11);
            float (&a)[4] = acc[r][j];
            a[0] = fmaf(p[0], s0, a[0]);
            a[1] = fmaf(p[1], s1, a[1]);
            a[2] = fmaf(p[2], s0, a[2]);
            a[3] = fmaf(p[3], s1, a[3]);
        }
    }
}

template <int EPI, int WARPS, int RT, int STAGES>
__device__ __forceinline__ void tile_chunk(
    char* smem, const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    const uint4* blk, bool active, int KG, const int32_t* __restrict__ members,
    int first, int cnt, int r0, void* out, int N, int cb,
    float clamp_scale, float inv_clamp, int tid, int lane, int gq, int t, int wp) {
    constexpr int NT = WARPS * 32;
    constexpr int CP = (RT * 256 + NT - 1) / NT;
    constexpr int WSLAB = BLOCK4 * 16;   // 544 bytes per warp
    constexpr int XBYTES = 4 * XBYTES_TILE;  // fixed 4096-byte X slot
    constexpr int STRIDE = XBYTES + WARPS * WSLAB;  // 6272 bytes/stage (4 stages = 25088 B)

    const __nv_bfloat16* csrc[CP];
    int cdst[CP];
    bool cok[CP];
#pragma unroll
    for (int i = 0; i < CP; ++i) {
        const int idx = tid + i * NT;
        const int rr = idx >> 4;
        const int w = idx & 15;
        cok[i] = (idx < RT * 256) && (r0 + rr < cnt);
        const int pr = cok[i] ? __ldg(members + first + r0 + rr) : 0;
        csrc[i] = X + static_cast<size_t>(slots ? (pr / slots) : pr) * x_stride + 2 * w;
        const int lane2 = (rr & 7) * 4 + ((w & 7) >> 1);
        cdst[i] = (rr >> 4) * XBYTES_TILE + ((w >> 3) * 32 + lane2) * 16 + ((w & 1) * 2 + ((rr >> 3) & 1)) * 4;
    }

    auto stage = [&](int g, int slot) {
        char* base = smem + slot * STRIDE;
#pragma unroll
        for (int i = 0; i < CP; ++i) {
            if (cok[i]) cp4(base + cdst[i], csrc[i] + g * 32);
        }
        if (active) {
            const uint4* src = blk + static_cast<size_t>(g) * BLOCK4;
            char* dst = base + XBYTES + wp * WSLAB;
            cp16(dst + lane * 16, src + lane);
            if (lane < 2) cp16(dst + (32 + lane) * 16, src + 32 + lane);
        }
    };

    bool v0[RT], v1[RT];
    int pr0[RT], pr1[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        const int b = r0 + 16 * r;
        v0[r] = (b + gq) < cnt;
        v1[r] = (b + gq + 8) < cnt;
        pr0[r] = v0[r] ? __ldg(members + first + b + gq) : 0;
        pr1[r] = v1[r] ? __ldg(members + first + b + gq + 8) : 0;
    }

    float acc[RT][NTW][4];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KG) stage(s, s);
        cp_commit();
    }
    for (int g = 0; g < KG; ++g) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        if (g + STAGES - 1 < KG) stage(g + STAGES - 1, (g + STAGES - 1) % STAGES);
        cp_commit();
        if (active) {
            const char* base = smem + (g % STAGES) * STRIDE;
            const char* wsm = base + XBYTES + wp * WSLAB;
            const uint4 wv = *reinterpret_cast<const uint4*>(wsm + lane * 16);
            const uint2 sv = *reinterpret_cast<const uint2*>(wsm + 32 * 16 + t * 8);
            tile_compute<RT>(acc, wv, sv, base, lane);
        }
    }
    cp_wait<0>();
    __syncthreads();
    if (!active) return;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        store_epilogue<EPI, RT>(acc, r, out, N, cb * COLS + 2 * t, pr0[r], pr1[r], v0[r], v1[r], clamp_scale, inv_clamp);
    }
}

template <int EPI, int WARPS, int STAGES>
__device__ __forceinline__ void prefill_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    const uint4* __restrict__ W, int KG, int NB,
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts,
    const int32_t* __restrict__ members, void* __restrict__ out, int N,
    float clamp_scale, float inv_clamp) {
    extern __shared__ __align__(16) char smem[];
    const int tid = threadIdx.x, lane = tid & 31, gq = lane >> 2, t = lane & 3, wp = tid >> 5;
    const int groups = (NB + WARPS - 1) / WARPS;
    const int units = __ldg(counts) * groups;
    for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
        const int it = unit / groups, cg = unit - it * groups;
        const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
        const int cb = cg * WARPS + wp;
        const bool active = cb < NB;
        const uint4* blk = W + (static_cast<size_t>(e) * NB + (active ? cb : 0)) * static_cast<size_t>(KG) * BLOCK4;
        for (int r0 = 0; r0 < cnt;) {
            const int rt = (cnt - r0 + 15) >> 4;
            if (rt >= 4) {
                tile_chunk<EPI, WARPS, 4, STAGES>(smem, X, x_stride, slots, blk, active, KG, members, first, cnt, r0,
                                                  out, N, cb, clamp_scale, inv_clamp, tid, lane, gq, t, wp);
                r0 += 64;
            } else if (rt == 3) {
                tile_chunk<EPI, WARPS, 3, STAGES>(smem, X, x_stride, slots, blk, active, KG, members, first, cnt, r0,
                                                  out, N, cb, clamp_scale, inv_clamp, tid, lane, gq, t, wp);
                r0 += 48;
            } else if (rt == 2) {
                tile_chunk<EPI, WARPS, 2, STAGES>(smem, X, x_stride, slots, blk, active, KG, members, first, cnt, r0,
                                                  out, N, cb, clamp_scale, inv_clamp, tid, lane, gq, t, wp);
                r0 += 32;
            } else {
                tile_chunk<EPI, WARPS, 1, STAGES>(smem, X, x_stride, slots, blk, active, KG, members, first, cnt, r0,
                                                  out, N, cb, clamp_scale, inv_clamp, tid, lane, gq, t, wp);
                r0 += 16;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) nemochonk_mxfp4_w1_decode(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    const uint4* __restrict__ W, int KG, int NB,
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts,
    const int32_t* __restrict__ members, void* __restrict__ out, int N,
    float clamp_scale, float inv_clamp) {
    decode_body<1, 4>(X, x_stride, slots, W, KG, NB, items, counts, members, out, N, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(128) nemochonk_mxfp4_w2_decode(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    const uint4* __restrict__ W, int KG, int NB,
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts,
    const int32_t* __restrict__ members, void* __restrict__ out, int N) {
    decode_body<0, 4>(X, x_stride, slots, W, KG, NB, items, counts, members, out, N, 0.0f, 0.0f);
}

extern "C" __global__ void __launch_bounds__(128) nemochonk_mxfp4_w1_prefill(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    const uint4* __restrict__ W, int KG, int NB,
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts,
    const int32_t* __restrict__ members, void* __restrict__ out, int N,
    float clamp_scale, float inv_clamp) {
    prefill_body<1, 4, 4>(X, x_stride, slots, W, KG, NB, items, counts, members, out, N, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(128) nemochonk_mxfp4_w2_prefill(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    const uint4* __restrict__ W, int KG, int NB,
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts,
    const int32_t* __restrict__ members, void* __restrict__ out, int N) {
    prefill_body<0, 4, 4>(X, x_stride, slots, W, KG, NB, items, counts, members, out, N, 0.0f, 0.0f);
}

// Deterministic top-k weighted sum + latent RMSNorm (eps = 1e-5). One block per row.
// When hit_cnt != nullptr, also accumulates per-(layer, expert) hit count, gate-weight sum, and REAP (w * ||E(x)||_2).
extern "C" __global__ void __launch_bounds__(256) nemochonk_moe_combine_norm(
    const float* __restrict__ pair_out,
    const float* __restrict__ top_wt,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int R, int topk, int D, float eps,
    const int32_t* __restrict__ top_idx,
    int E, int layer_idx,
    unsigned long long* __restrict__ hit_cnt,
    double* __restrict__ wt_sum,
    double* __restrict__ reap_sum) {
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
        for (int k = 0; k < topk; ++k) {
            if (ws[k] == 0.0f) continue;
            acc = fmaf(ws[k], base[static_cast<size_t>(k) * D + d], acc);
        }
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
        for (int k = 0; k < topk; ++k) {
            if (ws[k] == 0.0f) continue;
            acc = fmaf(ws[k], base[static_cast<size_t>(k) * D + d], acc);
        }
        const float v = bf16_f32(f32_bf16(acc));
        dst[d] = f32_bf16(v * inv * bf16_f32(norm_w[d]));
    }
    if (hit_cnt != nullptr) {
        const size_t n_warps = blockDim.x >> 5;
        for (int k = 0; k < topk; ++k) {
            const float* pbase = base + static_cast<size_t>(k) * D;
            float kss = 0.0f;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                const float pv = pbase[d];
                kss = fmaf(pv, pv, kss);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) kss += __shfl_xor_sync(0xffffffffu, kss, off);
            if (lane == 0) smem[warp] = kss;
            __syncthreads();
            if (warp == 0) {
                float ktot = (lane < static_cast<int>(n_warps)) ? smem[lane] : 0.0f;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) ktot += __shfl_xor_sync(0xffffffffu, ktot, off);
                if (lane == 0) {
                    const int e = top_idx[static_cast<size_t>(r) * topk + k];
                    if (e >= 0 && e < E) {
                        const size_t idx = static_cast<size_t>(layer_idx) * E + e;
                        const double w = static_cast<double>(ws[k]);
                        const double norm = sqrt(static_cast<double>(ktot));
                        atomicAdd(hit_cnt + idx, 1ULL);
                        atomicAdd(wt_sum + idx, w);
                        atomicAdd(reap_sum + idx, w * norm);
                    }
                }
            }
            __syncthreads();
        }
    }
}

}  // namespace tf_nemochonk_moe
