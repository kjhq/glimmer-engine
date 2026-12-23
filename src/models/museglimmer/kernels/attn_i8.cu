// src/models/museglimmer/kernels/attn_i8.cu - the decode attention's chunks (attn_split.cuh) over an int8 cache, on the int8
// tensor cores: the stored codes are multiplied as they are, so nothing is widened to fp16.
//
// A block takes one chunk of the keys of up to RG rows of one segment (a warp a row, its 16 rows the query heads of one
// key/value head). Keys stream in tiles of 32 on a fixed grid of positions, staged once for all the rows; a tree window's
// last tiles, whose cells differ by row, are staged by each warp for itself (as in attn_mma.cu).
//   Scores: a query is two int8 terms per 64 channels, q = s (h + l / 254) with s = amax / 127, so 15 bits of it reach the
//   exact integer sum 254 sum(h k) + sum(l k), which the query's and the key's scales turn into fp32.
//   Values: per 64 channels a probability times its value row's scale, against the row's largest over the tile, is two u8
//   terms (16 bits); their products with the stored codes sum exactly in int32.
// The online softmax is fp32, base 2. A row's arithmetic does not depend on the rows beside it. The u8 x s8 form of P V
// with its even/odd byte split follows kernels/cuda/gqa_prompt_i8.cuh (from Infernix, Apache-2.0: THIRD_PARTY_LICENSES).
#include "attn_split.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

constexpr int HD = kHeadDim;
constexpr int kKeys = 64;                      // keys a tile: two k32 steps of P V
constexpr int kGrp = HD / kKvGroup;            // scale groups a row
constexpr int kRow = HD + 16;                  // a staged row's bytes, padded: ldmatrix without bank conflicts
constexpr float kLog2e = 1.4426950408889634f;
static_assert(kGrp == 2 && HD == 128, "two scale groups of 64 channels");

// a stage of N keys: the keys' codes, the values' codes, the keys' scales, the values' scales
template <int N> constexpr int kStage = 2 * N * kRow + 2 * N * kGrp * 2;
template <int RG> constexpr size_t smem_bytes(bool tree) {
    const size_t shared = 2 * (size_t) kStage<kKeys>, own = RG * (size_t) kStage<16>;
    return tree && own > shared ? own : shared;
}

struct I8Args {
    const float* q = nullptr;
    const int32_t* pos = nullptr;
    LayerShape sh;
    KvSegs kv;
    float* out = nullptr;
    const int32_t* tree = nullptr;
    Warm warm;
    uint8_t grp_r0[kBatchRows] = {};
    uint8_t grp_rn[kBatchRows] = {};
    uint8_t grp_seg[kBatchRows] = {};
};
static_assert(sizeof(I8Args) <= 4096, "I8Args fits in standard CUDA parameter space");

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_s8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_u8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp4(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
// An integer sum that starts at kBias and stays within 2^22 of it is, read as a float, kBiasF plus the sum: no conversion.
constexpr int kBias = 0x4B400000;
constexpr float kBiasF = 12582912.f;
__device__ __forceinline__ float unbias(int c) { return __int_as_float(c) - kBiasF; }
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ unsigned bytes4(int a, int b, int c, int d) {
    return (unsigned) (a & 255) | (unsigned) (b & 255) << 8 | (unsigned) (c & 255) << 16 | (unsigned) d << 24;
}

// The next products' first weights into L2, region by region, a line a thread: the attention computes and leaves the
// memory idle, so their streams start from the cache.
__device__ __forceinline__ void warm_weights(const Warm& w) {
    const int64_t me = ((int64_t) blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    int64_t i = me * blockDim.x + threadIdx.x;
    const int64_t step = (int64_t) gridDim.x * gridDim.y * gridDim.z * blockDim.x;
    for (int k = 0; k < w.n; ++k) {
        const WarmRegion& r = w.r[k];
        const int64_t n = (int64_t) r.rows * r.lines;
        for (; i < n; i += step) {
            const uint8_t* a = r.p + (i / r.lines) * r.pitch + (i % r.lines) * 128;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(a));
        }
        i -= n;
    }
}

template <int RG>
__global__ void __launch_bounds__(RG * 32, 1) attn_i8_kernel(I8Args a, int rows) {
    constexpr int kThreads = RG * 32;
    extern __shared__ __align__(16) uint8_t sm[];
    warm_weights(a.warm);
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, rg = tid >> 5, g = lane >> 2, t = lane & 3;
    const int gi = (int) blockIdx.x, ch = (int) blockIdx.y, h = (int) blockIdx.z;
    const int r0 = a.grp_r0[gi], rn = a.grp_rn[gi];
    const SegKv cache = a.kv.c[a.grp_seg[gi]];
    int kmin = INT_MAX, kmax = -1, wlo = 0, whi = -1, w0_min = INT_MAX;
    for (int j = 0; j < rn; ++j) {
        const Split sp = split_of(a.pos[r0 + j], W);
        if (ch >= sp.chunks) continue;
        const int lo = (int) sp.first(ch), hi = (int) sp.last(ch);
        kmin = min(kmin, lo), kmax = max(kmax, hi);
        if (a.tree) w0_min = min(w0_min, a.tree[(size_t) (r0 + j) * kTreeSlots]);
        if (j == rg) wlo = lo, whi = hi;
    }
    if (kmax < 0) return;
    const bool wact = rg < rn && whi >= 0;   // this warp's row has this chunk
    const int row = rg < rn ? r0 + rg : r0;
    const int64_t span = (int64_t) sh.n_kv * HD;
    const int64_t k_stride = cache.cs ? cache.cs : span, v_stride = cache.vcs ? cache.vcs : span;
    const auto wrap = [&](int64_t cell) -> int64_t {
        return cell < cache.cap ? cell : (int64_t) ((unsigned) cell % (unsigned) cache.cap);
    };
    // Keys [first, first + N) into the stage at `to`, by `nth` threads of which this is `me`: those in [lo, hi], from the
    // cells of the positions, or of `tt` (a tree row's table). The others' codes and scales are zero.
    const auto stage = [&]<int N>(uint8_t* to, int first, int lo, int hi, const int32_t* tt, int me, int nth) {
        const auto cell_of = [&](int key) { return wrap(tt ? (int64_t) tree_cell(tt, key) : (int64_t) key); };
        for (int i = me; i < N * (HD / 16); i += nth) {
            const int j = i >> 3, c = (i & 7) * 16, key = first + j;
            const bool ok = key >= lo && key <= hi;
            const int64_t cell = ok ? cell_of(key) : 0;
            cp16(to + j * kRow + c, static_cast<const uint8_t*>(cache.k) + cell * k_stride + (int64_t) h * HD + c, ok);
            cp16(to + (N + j) * kRow + c, static_cast<const uint8_t*>(cache.v) + cell * v_stride + (int64_t) h * HD + c, ok);
        }
        for (int i = me; i < 2 * N; i += nth) {
            const bool isv = i >= N;
            const int key = first + (isv ? i - N : i);
            const bool ok = key >= lo && key <= hi;
            const uint8_t* src = static_cast<const uint8_t*>(isv ? cache.v : cache.k) +
                                 (ok ? cell_of(key) : 0) * (isv ? v_stride : k_stride) + span + h * kGrp * 2;
            cp4(to + 2 * N * kRow + i * kGrp * 2, src, ok);
        }
    };

    // this thread's two rows of the group, heads g and g + 8; a padding row holds zeros and is not stored
    bool rok[2];
    float qs[2][kGrp];                           // the query's step per 64 channels, of the low term
    unsigned qh[HD / 32][4], ql[HD / 32][4];     // the A fragments of its two terms

    float o[HD / 16][2][4];                      // 16-channel blocks: even and odd channels
#pragma unroll
    for (int b = 0; b < HD / 16; ++b)
#pragma unroll
        for (int p = 0; p < 2; ++p) o[b][p][0] = o[b][p][1] = o[b][p][2] = o[b][p][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

    // the keys [first, first + N) staged at `st` against this warp's row, those in [lo, hi]
    const auto tile_attn = [&]<int N>(const uint8_t* st, int first, int lo, int hi) {
        constexpr int NT = N / 8, NH = (N + 31) / 32;
        const uint8_t* vt = st + N * kRow;
        const __half* ks = reinterpret_cast<const __half*>(st + 2 * N * kRow);
        const __half* vs = ks + N * kGrp;
        float s[NT][4];
        bool live[NH];
#pragma unroll
        for (int hh = 0; hh < NH; ++hh) live[hh] = first + hh * 32 <= hi && first + hh * 32 + 31 >= lo;
#pragma unroll
        for (int n = 0; n < NT; n += 2) {
#pragma unroll
            for (int e = 0; e < 2; ++e) s[n + e][0] = s[n + e][1] = s[n + e][2] = s[n + e][3] = live[n / 4] ? 0.f : -INFINITY;
            if (!live[n / 4]) continue;
#pragma unroll
            for (int grp = 0; grp < kGrp; ++grp) {
                unsigned b[2][4];
#pragma unroll
                for (int k = 0; k < 2; ++k)
                    ldsm_x4(b[k], st + (n * 8 + (lane & 7) + ((lane >> 4) << 3)) * kRow + (grp * 2 + k) * 32 + ((lane >> 3) & 1) * 16);
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int ch[4] = {kBias, kBias, kBias, kBias}, cl[4] = {kBias, kBias, kBias, kBias};
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        mma_s8(ch, qh[grp * 2 + k], b[k][2 * e], b[k][2 * e + 1]);
                        mma_s8(cl, ql[grp * 2 + k], b[k][2 * e], b[k][2 * e + 1]);
                    }
                    const int key = (n + e) * 8 + 2 * t;
                    const float s0 = __half2float(ks[key * kGrp + grp]), s1 = __half2float(ks[(key + 1) * kGrp + grp]);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        s[n + e][i] = fmaf(fmaf(254.f, unbias(ch[i]), unbias(cl[i])) * (i & 1 ? s1 : s0), qs[i >> 1][grp], s[n + e][i]);
                }
            }
        }
        if (first < lo || first + N - 1 > hi) {
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int key = first + n * 8 + 2 * t + c;
                    if (key < lo || key > hi) s[n][c] = s[n][2 + c] = -INFINITY;
                }
        }
        // the online softmax: s becomes the probabilities against the row's running maximum
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float mx = m[e];
#pragma unroll
            for (int n = 0; n < NT; ++n) mx = fmaxf(mx, fmaxf(s[n][2 * e], s[n][2 * e + 1]));
            mx = quad_max(mx);
            if (mx != m[e]) {   // a new maximum: what is summed so far against it
                const float corr = ex2(m[e] - mx);
                l[e] *= corr;
#pragma unroll
                for (int b = 0; b < HD / 16; ++b)
#pragma unroll
                    for (int p = 0; p < 2; ++p) o[b][p][2 * e] *= corr, o[b][p][2 * e + 1] *= corr;
                m[e] = mx;
            }
            const float ref = mx == -INFINITY ? 0.f : mx;   // no key of the row yet: every probability is zero
            float sum = 0.f;
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float& v = s[n][2 * e + c];
                    v = ex2(v - ref);
                    sum += v;
                }
            l[e] += sum;
        }
#pragma unroll
        for (int grp = 0; grp < kGrp; ++grp) {
            float pv[NT][4], mx[2] = {0.f, 0.f};
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int key = n * 8 + 2 * t;
                const float s0 = __half2float(vs[key * kGrp + grp]), s1 = __half2float(vs[(key + 1) * kGrp + grp]);
                pv[n][0] = s[n][0] * s0, pv[n][1] = s[n][1] * s1, pv[n][2] = s[n][2] * s0, pv[n][3] = s[n][3] * s1;
                mx[0] = fmaxf(mx[0], fmaxf(pv[n][0], pv[n][1]));
                mx[1] = fmaxf(mx[1], fmaxf(pv[n][2], pv[n][3]));
            }
            float step[2], inv[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                mx[e] = quad_max(mx[e]);
                inv[e] = mx[e] > 1e-30f ? 65535.f / mx[e] : 0.f;
                step[e] = mx[e] * (1.f / 65535.f);
            }
            unsigned ph[NH][4], pl[NH][4];   // keys {2t, 2t + 1, 8 + 2t, 9 + 2t} (and + 16) of each 32
#pragma unroll
            for (int hh = 0; hh < NH; ++hh)
#pragma unroll
                for (int n = 0; n < 4; n += 2)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        if (hh * 4 + n >= NT) {
                            ph[hh][n + e] = pl[hh][n + e] = 0u;
                            continue;
                        }
                        unsigned u[4];   // rounded in the low 16 bits of a float from 2^23 up
#pragma unroll
                        for (int c = 0; c < 4; ++c)
                            u[c] = __float_as_uint(fmaf(pv[hh * 4 + n + (c >> 1)][2 * e + (c & 1)], inv[e], 8388608.f));
                        const unsigned x = __byte_perm(u[0], u[1], 0x4051), y = __byte_perm(u[2], u[3], 0x4051);
                        ph[hh][n + e] = __byte_perm(x, y, 0x5410);
                        pl[hh][n + e] = __byte_perm(x, y, 0x7632);
                    }
#pragma unroll
            for (int b4 = 0; b4 < 4; ++b4) {
                const int b = grp * 4 + b4;
                int ch[2][4], cl[2][4];
#pragma unroll
                for (int i = 0; i < 4; ++i) ch[0][i] = ch[1][i] = cl[0][i] = cl[1][i] = kBias;
#pragma unroll
                for (int hh = 0; hh < NH; ++hh) {
                    if (!live[hh]) continue;
                    unsigned r[4];
                    if constexpr (N >= 32) {
                        ldsm_x4_t(r, vt + (hh * 32 + lane) * kRow + b * 16);
                    } else {   // 16 keys: the upper half of the k32 step is zero
                        ldsm_x4_t(r, vt + (lane & 15) * kRow + b * 16);
                        r[2] = r[3] = 0u;
                    }
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const unsigned sel = p ? 0x7531u : 0x6420u, b0 = __byte_perm(r[0], r[1], sel), b1 = __byte_perm(r[2], r[3], sel);
                        mma_u8(ch[p], ph[hh], b0, b1);
                        mma_u8(cl[p], pl[hh], b0, b1);
                    }
                }
#pragma unroll
                for (int p = 0; p < 2; ++p)
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        o[b][p][i] = fmaf(step[i >> 1], fmaf(256.f, unbias(ch[p][i]), unbias(cl[p][i])), o[b][p][i]);
            }
        }
    };

    // A tree window's rows share the keys before its first position w0; those from w0 on sit in cells of the row's own.
    const int kshared = a.tree ? min(kmax, w0_min - 1) : kmax, wsh = a.tree ? min(whi, w0_min - 1) : whi;
    const int t0 = kmin / kKeys, t1 = kshared >= kmin ? kshared / kKeys : -1, wt0 = wlo / kKeys, wt1 = wsh >= wlo ? wsh / kKeys : -1;
    const auto at = [&](int buf) { return sm + buf * kStage<kKeys>; };
    if (t0 <= t1) {
        stage.template operator()<kKeys>(at(0), t0 * kKeys, kmin, kshared, nullptr, tid, kThreads);
        cp_commit();
    }
    {   // the queries, while the first tile loads
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = g + 8 * e;
            rok[e] = rr < G;
            const float* q = a.q + ((size_t) row * sh.n_head + h * G + (rok[e] ? rr : 0)) * HD;
#pragma unroll
            for (int grp = 0; grp < kGrp; ++grp) {
                float v[4][4], amax = 0.f;
#pragma unroll
                for (int p = 0; p < 4; ++p) {   // 16-channel pieces of the group: k steps 2 grp, 2 grp + 1
                    const float4 x = *reinterpret_cast<const float4*>(q + grp * 64 + p * 16 + 4 * t);
                    v[p][0] = x.x, v[p][1] = x.y, v[p][2] = x.z, v[p][3] = x.w;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (!rok[e]) v[p][i] = 0.f;
                        amax = fmaxf(amax, fabsf(v[p][i]));
                    }
                }
                amax = quad_max(amax);
                const float step = amax / 127.f, inv = amax > 1e-30f ? 127.f / amax : 0.f;
                qs[e][grp] = step * (kLog2e / 254.f);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    int hi[4], lo[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float x = v[p][i] * inv;
                        hi[i] = max(-127, min(127, __float2int_rn(x)));
                        lo[i] = max(-127, min(127, __float2int_rn((x - (float) hi[i]) * 254.f)));
                    }
                    qh[grp * 2 + (p >> 1)][(p & 1) * 2 + e] = bytes4(hi[0], hi[1], hi[2], hi[3]);
                    ql[grp * 2 + (p >> 1)][(p & 1) * 2 + e] = bytes4(lo[0], lo[1], lo[2], lo[3]);
                }
            }
        }
    }
    for (int tile = t0; tile <= t1; ++tile) {
        const int buf = (tile - t0) & 1;
        cp_wait();
        __syncthreads();   // the tile is in, and every warp is done with the other stage
        if (tile < t1) stage.template operator()<kKeys>(at(buf ^ 1), (tile + 1) * kKeys, kmin, kshared, nullptr, tid, kThreads);
        cp_commit();
        if (wact && tile >= wt0 && tile <= wt1) tile_attn.template operator()<kKeys>(at(buf), tile * kKeys, wlo, wsh);
    }
    if (a.tree && kmax >= w0_min) {   // the keys whose cells are the row's own, 16 at a time
        if (t0 <= t1) {
            cp_wait();
            __syncthreads();
        }
        if (wact) {
            uint8_t* own = sm + (size_t) rg * kStage<16>;
            const int32_t* tt = a.tree + (size_t) row * kTreeSlots;
            const int olo = max(wlo, w0_min);
            for (int first = olo / 16 * 16; first <= whi; first += 16) {
                stage.template operator()<16>(own, first, olo, whi, tt, lane, 32);
                cp_commit();
                cp_wait();
                __syncwarp();
                tile_attn.template operator()<16>(own, first, olo, whi);
                __syncwarp();
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = quad_sum(l[e]);
        if (!rok[e] || !wact) continue;
        // the chunk's unnormalized output, its max (natural log units) and sum (attn_split.cuh)
        const size_t to = ((size_t) row * sh.n_head + h * G + g + 8 * e) * kMaxChunks + ch;
        if (t == 0) *reinterpret_cast<float2*>(a.out + part_ml(rows, sh.n_head) + 2 * to) = make_float2(m[e] * 0.6931471805599453f, L);
        float* out = a.out + to * HD + 4 * t;
#pragma unroll
        for (int b = 0; b < HD / 16; ++b)
            *reinterpret_cast<float4*>(out + b * 16) = make_float4(o[b][0][2 * e], o[b][1][2 * e], o[b][0][2 * e + 1], o[b][1][2 * e + 1]);
    }
}

template <int RG>
void launch(const I8Args& a, int rows, dim3 grid, cudaStream_t st) {
    static_assert(smem_bytes<RG>(true) <= 99 * 1024, "the block's shared memory");
    const auto kernel = attn_i8_kernel<RG>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_bytes<RG>(true));
    bk::launch_pdl(kernel, grid, dim3(RG * 32), smem_bytes<RG>(a.tree != nullptr), st, a, rows);
}

}  // namespace

void attn_chunks_i8(const Attn& d, int rows, cudaStream_t st) {
    I8Args a;
    a.q = d.q, a.pos = d.pos, a.sh = d.sh, a.kv = d.kv, a.tree = d.tree, a.out = d.scratch, a.warm = d.warm;
    const int64_t keys = d.sh.window > 0 && d.max_keys > d.sh.window ? d.sh.window : d.max_keys;
    const int nseg = d.kv.at.n > 0 ? d.kv.at.n : 1;
    const auto r0_of = [&](int s) { return d.kv.at.n > 0 ? (int) d.kv.at.row0[s] : 0; };
    const auto r1_of = [&](int s) { return d.kv.at.n > 0 ? (int) d.kv.at.row0[s + 1] : rows; };
    int max_seg = 0;
    for (int s = 0; s < nseg; ++s) max_seg = std::max(max_seg, r1_of(s) - r0_of(s));
    const int rg = max_seg > 4 ? 8 : max_seg > 1 ? 4 : 1;
    int n = 0;
    for (int s = 0; s < nseg; ++s)
        for (int r = r0_of(s); r < r1_of(s); r += rg, ++n) {
            a.grp_r0[n] = (uint8_t) r;
            a.grp_rn[n] = (uint8_t) std::min(rg, r1_of(s) - r);
            a.grp_seg[n] = (uint8_t) s;
        }
    const dim3 grid((unsigned) n, (unsigned) chunk_bound(keys), (unsigned) d.sh.n_kv);
    if (rg == 8) launch<8>(a, rows, grid, st);
    else if (rg == 4) launch<4>(a, rows, grid, st);
    else launch<1>(a, rows, grid, st);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_chunks_i8: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer
