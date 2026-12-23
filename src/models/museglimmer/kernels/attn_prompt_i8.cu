// src/models/museglimmer/kernels/attn_prompt_i8.cu - a prompt chunk's attention over an int8 cache on the int8 tensor
// cores: the stored codes are multiplied as they are, so nothing is widened to fp16.
//
// The blocks, their rows and the masks are attn_prompt.cu's (flash style, 12 warps of 16 (head, position) rows, no block
// barrier a tile: the first lane issues the tensor copies of a ring of stages between its own tiles). Keys stream in tiles
// of 64 on a fixed grid of positions, each copied as two halves of 32 (a window's ring is whole halves).
//   Scores: a query is int8 against its largest channel, summed per 64 channels against the stored codes, exactly, in
//   int32; a key's scales join its groups in fp32, the query's scale the exponent.
//   Values: per 64 channels a probability times its value row's scale is u8 against the row's largest over the tile; the
//   products with the stored codes sum exactly in int32.
// The online softmax is fp32, base 2. A row's arithmetic depends on its own query and keys alone.
#include "attn_prompt.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

constexpr int HD = kHeadDim;
constexpr int kWarps = 12;                     // three a scheduler
constexpr int kKeys = 64;                      // keys a tile: two k32 steps of P V
constexpr int kHalf = 32;                      // keys a tensor copy
constexpr int kParts = 4;                      // most runs a row's tiles are cut into (RowParts)
constexpr int kMinPart = 32;                   // tiles a run, at least
constexpr int kPartRow = HD + 8;               // floats of a row's part: its sums o, l of 4 lanes, their maximum, the row's step
constexpr int kStages = 5;
constexpr int kGrp = HD / kKvGroup;            // scale groups a row
constexpr int kScaleRow = 16;                  // bytes of a cell's scales, every head's
constexpr int kStage = 2 * kKeys * (HD + kScaleRow);   // the keys' codes, the values' codes, the keys' scales, the values'
constexpr int kBars = 2 * kStages * 8;         // then the barriers, then each thread's sums l, m of its two rows' parts so far
constexpr int kSoFar = kWarps * 32 * 16;       // then each row's place in the chunk
constexpr int kSmem = kStages * kStage + kBars + kSoFar + kWarps * 16 * 4;
constexpr float kLog2e = 1.4426950408889634f;
static_assert(kGrp == 2 && HD == 128, "two scale groups of 64 channels");
static_assert(kSmem <= 99 * 1024, "the block's shared memory");
static_assert(kStage % 1024 == 0, "the swizzle's pattern is of the address");

// The rows' blocks: the first `big` hold 16 * kWarps / G positions each, from the chunk's end down, and fill whole waves of
// the card's SMs (one block an SM). The `left` positions before them are dealt evenly to `per_h` blocks a kv head, and with
// `parts` > 1 each of those blocks takes one part of its rows' keys: a few rows alone on the card then take a part's time.
struct I8Blocks {
    int big, left, per_h, parts;
};
struct I8Rows {
    int h, first, last, part;   // part: -1 for every key
};
__device__ __forceinline__ I8Rows i8_rows(const I8Blocks& a, int b, int n_kv, int rows, int per) {
    if (b < a.big) {
        const int per_h = a.big / n_kv, h = b / per_h, top = rows - (b - h * per_h) * per;
        return {h, max(0, top - per), top - 1, -1};
    }
    b -= a.big;
    const int h = b / (a.per_h * a.parts), k = b - h * a.per_h * a.parts, j = k % a.per_h;
    const int n = a.left / a.per_h, more = a.left - n * a.per_h, top = a.left - j * n - min(j, more);
    return {h, top - n - (j < more ? 1 : 0), top - 1, a.parts > 1 ? k / a.per_h : -1};
}

struct I8PromptArgs {
    const float* q;
    int64_t pos0;
    const float* gate;
    int64_t ld_gate;
    LayerShape sh;
    int64_t cap;
    float* out;
    MapArg kmap, vmap;     // [cells][n_kv][HD] codes of the keys, of the values (box 128 x 1 x kHalf, 128-byte swizzle)
    MapArg ksmap, vsmap;   // [cells][16] bytes from the cell's scales on (box 16 x kHalf)
    I8Blocks blocks;
    float* scratch;        // [parts][left][n_head][kPartRow]
};

__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su32(p)));
}
// Two 16 x 16 byte matrices, a row's 16 bytes at each lane's address (lanes 0..15 the first's), transposed: lane (g, t)
// gets bytes g (r[0], r[2]) and g + 8 (r[1], r[3]) of the rows of lanes 4 t .. 4 t + 3 (and + 16).
__device__ __forceinline__ void ldsm_bytes_t(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su32(p)));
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
__device__ __forceinline__ float qmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ int qimax(int v) {   // over the warp's rows
#pragma unroll
    for (int d = 4; d < 32; d *= 2) v = max(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}
__device__ __forceinline__ float qsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ unsigned bytes4(int a, int b, int c, int d) {
    return (unsigned) (a & 255) | (unsigned) (b & 255) << 8 | (unsigned) (c & 255) << 16 | (unsigned) d << 24;
}
// byte `piece` * 16 of row r of a stage's codes, as the tensor copies' 128-byte swizzle lays it: 8 rows, 8 banks
__device__ __forceinline__ int sw(int r, int piece) { return r * HD + ((piece ^ (r & 7)) << 4); }

// The tiles [t0, t1] of the row at position p, in up to kParts runs of `per` (the last one may be short): a function of the
// row's position alone, and neither t0 nor per falls as p rises. A row's result is always its parts' sums joined in order,
// whether one warp ran the parts one after another or blocks side by side.
struct RowParts {
    int t0, t1, per;
    __host__ __device__ __forceinline__ RowParts(int p, int W) {
        t0 = (W > 0 && p >= W ? p - W + 1 : 0) / kKeys, t1 = p / kKeys;
        const int even = (t1 + kParts) / kParts;
        per = W > 0 ? W / kKeys + 1 : even > kMinPart ? even : kMinPart;   // a window is one part
    }
    __host__ __device__ __forceinline__ int parts() const { return (t1 - t0 + per) / per; }
};
// A lane's sums of a row's parts so far: l against the maximum m. add() takes the next part's in, and of() then does so for
// a channel, y the parts so far and x the next one's.
struct Joined {
    float l = 0.f, m = -INFINITY;
    float was, now;
    bool first, none;
    __device__ __forceinline__ void add(float pl, float pm, float qs) {
        none = pm == -INFINITY, first = m == -INFINITY;   // no key of the row in the part; in those before it
        if (none) return;
        const float mx = fmaxf(m, pm);
        was = first ? 0.f : ex2((m - mx) * qs), now = ex2((pm - mx) * qs);
        l = first ? pl : fmaf(l, was, pl * now), m = mx;
    }
    __device__ __forceinline__ float of(float y, float x) const { return none ? y : first ? x : fmaf(y, was, x * now); }
};
// a channel's output: over the softmax's sum, times the gate's sigmoid
__device__ __forceinline__ float gated(float o, float inv, float gate) { return o * inv * (1.0f / (1.0f + expf(-gate))); }

// kJoins: whether any of the rows has more than one part
template <bool kJoins>
__global__ void __launch_bounds__(kWarps * 32, 1) attn_prompt_i8_kernel(const __grid_constant__ I8PromptArgs a, int rows) {
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t* full = reinterpret_cast<uint64_t*>(sm + kStages * kStage);   // a stage's tile in
    uint64_t* empty = full + kStages;                                      // a stage read by every warp
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    const I8Rows at = i8_rows(a.blocks, blockIdx.x, sh.n_kv, rows, 16 * kWarps / G);
    const int h = at.h, first = at.first, last = at.last;
    const int P = last - first + 1;           // positions a block
    const int active = (P * G + 15) / 16;     // its warps holding rows
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    int t0 = kmin / kKeys, t1 = kmax / kKeys;
    if (kJoins && at.part >= 0) {   // the tiles of this part of any of its positions
        const RowParts lo((int) a.pos0 + first, W), hi(kmax, W);
        t0 = lo.t0 + at.part * lo.per, t1 = min(hi.t1, hi.t0 + (at.part + 1) * hi.per - 1);
    }
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) bar_init(full + s, 1), bar_init(empty + s, active);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    // a block's keys span less than a ring, so a cell wraps once
    const int cap = (int) a.cap, cell0 = (int) (((unsigned) t0 * kKeys) % (unsigned) cap);
    // Tile i into stage i % kStages once its last use is released. Cells past the map's (the chunk's end) come in as zeros;
    // keys of a tile outside [kmin, kmax] are written cells, or those zeros.
    const auto stage_tile = [&](int i) {
        const int s = i % kStages;
        if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
        uint8_t* st = sm + s * kStage;
        bar_expect(full + s, kStage);
#pragma unroll
        for (int hh = 0; hh < kKeys / kHalf; ++hh) {
            const int c = cell0 + i * kKeys + hh * kHalf, c0 = c >= cap ? c - cap : c;
            tma3(st + hh * kHalf * HD, &a.kmap, 0, h, c0, full + s);
            tma3(st + (kKeys + hh * kHalf) * HD, &a.vmap, 0, h, c0, full + s);
            tma2(st + 2 * kKeys * HD + hh * kHalf * kScaleRow, &a.ksmap, 0, c0, full + s);
            tma2(st + 2 * kKeys * HD + (kKeys + hh * kHalf) * kScaleRow, &a.vsmap, 0, c0, full + s);
        }
    };
    if (tid == 0)
        for (int i = 0; i < kStages && t0 + i <= t1; ++i) stage_tile(i);
    if (wp >= active) return;   // no rows: off the tensor pipe

    // This thread's two rows of the warp's 16, g and g + 8; a padding row holds zeros and is not stored. Where they are is
    // kept in shared memory: only a mask, a join and the end ask, and the sums need the registers.
    struct Row {
        int row, head, p;
        bool ok;
    };
    unsigned* const places = reinterpret_cast<unsigned*>(sm + kStages * kStage + kBars + kSoFar) + wp * 16 + g;
    const auto row_of = [&](int e) {
        const unsigned v = *reinterpret_cast<const volatile unsigned*>(places + 8 * e);
        return Row{(int) (v >> 9), (int) (v >> 1 & 255), (int) a.pos0 + (int) (v >> 9), (v & 1) != 0};
    };
    const auto keys_of = [&](const Row& r) {   // the first and the last key it reads here
        int2 k = make_int2(W > 0 ? r.p - W + 1 : 0, r.p);
        if (kJoins && at.part >= 0) {
            const RowParts rp(r.p, W);
            k = make_int2(max(k.x, (rp.t0 + at.part * rp.per) * kKeys), min(k.y, (rp.t0 + (at.part + 1) * rp.per) * kKeys - 1));
        }
        return k;
    };
    int whole0 = 0, whole1 = INT_MAX;    // the keys every row of the warp reads
    float qs[2];                         // the row's query step, in the softmax's base 2
    unsigned qf[HD / 32][4];             // the A fragments
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = wp * 16 + g + 8 * e;
        const bool ok = rr < P * G;
        const int row = ok ? first + rr % P : last, head = h * G + (ok ? rr / P : 0);
        if (t == 0) places[8 * e] = (unsigned) row << 9 | (unsigned) head << 1 | (ok ? 1u : 0u);
        const int2 k = keys_of(Row{row, head, (int) a.pos0 + row, ok});
        whole0 = max(whole0, k.x), whole1 = min(whole1, k.y);
        const float* q = a.q + ((size_t) row * sh.n_head + head) * HD;
        float v[HD / 16][4], amax = 0.f;
#pragma unroll
        for (int b = 0; b < HD / 16; ++b) {   // 16-channel pieces: two a k step
            const float4 x = *reinterpret_cast<const float4*>(q + b * 16 + 4 * t);
            v[b][0] = x.x, v[b][1] = x.y, v[b][2] = x.z, v[b][3] = x.w;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (!ok) v[b][i] = 0.f;
                amax = fmaxf(amax, fabsf(v[b][i]));
            }
        }
        amax = qmax(amax);
        const float inv = amax > 1e-30f ? 127.f / amax : 0.f;
        qs[e] = fmaxf(amax, 1e-30f) / 127.f * kLog2e;   // never zero: a masked key stays at -inf
#pragma unroll
        for (int b = 0; b < HD / 16; ++b) {
            int c[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) c[i] = max(-127, min(127, __float2int_rn(v[b][i] * inv)));
            qf[b >> 1][(b & 1) * 2 + e] = bytes4(c[0], c[1], c[2], c[3]);
        }
    }
    float o[HD / 8][4];
#pragma unroll
    for (int i = 0; i < HD / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float* const so_far = reinterpret_cast<float*>(sm + kStages * kStage + kBars) + tid * 4;
    so_far[0] = so_far[1] = 0.f, so_far[2] = so_far[3] = -INFINITY;
    const auto joined = [&](int e) {
        Joined j;
        j.l = so_far[e], j.m = so_far[2 + e];
        return j;
    };
    const auto out_of = [&](const Row& r) { return a.out + ((size_t) r.row * sh.n_head + r.head) * HD + 2 * t; };
    // the last tile of the part a row is in at `tile`, the sooner of the two rows'
    const auto part_end = [&](int tile) {
        int at_tile = INT_MAX;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const RowParts rp(row_of(e).p, W);
            at_tile = min(at_tile, rp.t0 + (max(0, tile - rp.t0) / rp.per + 1) * rp.per - 1);
        }
        return at_tile;
    };
    __syncwarp();   // the rows' places are written
    int next_end = kJoins && at.part < 0 ? part_end(t0) : INT_MAX;
    whole0 = qimax(whole0), whole1 = -qimax(-whole1);

    // the key of V's row k = lane in a k16 step, so that the probabilities' A fragment is what this lane's scores hold
    const int vkey = (lane >> 4) * 16 + ((lane >> 1) & 1) * 8 + 2 * ((lane & 15) >> 2) + (lane & 1);
    for (int i = 0; t0 + i <= t1;) {
        const int stop = min(t1, next_end) - t0;   // a part's end, for one of the warp's rows
        for (; i <= stop; ++i) {
            const int st_i = i % kStages, first_key = (t0 + i) * kKeys;
            // the stage of the tile before the last one, which every warp has long left
            if (tid == 0 && i >= 2 && t0 + i + kStages - 2 <= t1) stage_tile(i + kStages - 2);
            bar_wait(full + st_i, (unsigned) ((i / kStages) & 1));
            const uint8_t *kc = sm + st_i * kStage, *vc = kc + kKeys * HD;
            const __half* ks = reinterpret_cast<const __half*>(vc + kKeys * HD) + h * kGrp;   // rows 8 halves apart
            const __half* vs = ks + kKeys * (kScaleRow / 2);
            float s[kKeys / 8][4];
#pragma unroll
            for (int n = 0; n < kKeys / 8; n += 2) {
#pragma unroll
                for (int e = 0; e < 2; ++e) s[n + e][0] = s[n + e][1] = s[n + e][2] = s[n + e][3] = 0.f;
#pragma unroll
                for (int grp = 0; grp < kGrp; ++grp) {
                    int c[2][4] = {};
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        unsigned b[4];
                        ldsm_x4(b, kc + sw(n * 8 + (lane & 7) + ((lane >> 4) << 3), (grp * 2 + k) * 2 + ((lane >> 3) & 1)));
#pragma unroll
                        for (int e = 0; e < 2; ++e) mma_s8(c[e], qf[grp * 2 + k], b[2 * e], b[2 * e + 1]);
                    }
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int key = (n + e) * 8 + 2 * t;
                        const float s0 = __half2float(ks[key * 8 + grp]), s1 = __half2float(ks[(key + 1) * 8 + grp]);
#pragma unroll
                        for (int x = 0; x < 4; ++x) s[n + e][x] = fmaf((float) c[e][x], x & 1 ? s1 : s0, s[n + e][x]);
                    }
                }
            }
            if (first_key + kKeys - 1 > whole1 || first_key < whole0) {   // a key outside some row's
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int2 k = keys_of(row_of(e));
#pragma unroll
                    for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int key = first_key + n * 8 + 2 * t + c;
                            if (key < k.x || key > k.y) s[n][2 * e + c] = -INFINITY;
                        }
                }
            }
            // the online softmax: s becomes the probabilities against the row's running maximum
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float mx = m[e];
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) mx = fmaxf(mx, fmaxf(s[n][2 * e], s[n][2 * e + 1]));
                mx = qmax(mx);
                if (mx != m[e]) {   // a new maximum: what is summed so far against it
                    const float corr = ex2((m[e] - mx) * qs[e]);
                    l[e] *= corr;
#pragma unroll
                    for (int b = 0; b < HD / 8; ++b) o[b][2 * e] *= corr, o[b][2 * e + 1] *= corr;
                    m[e] = mx;
                }
                const float ref = mx == -INFINITY ? 0.f : -mx * qs[e];   // no key of the row yet: every probability is zero
                float sum = 0.f;
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        float& v = s[n][2 * e + c];
                        v = ex2(fmaf(v, qs[e], ref));
                        sum += v;
                    }
                l[e] += sum;
            }
#pragma unroll
            for (int grp = 0; grp < kGrp; ++grp) {
                float pv[kKeys / 8][4], step[2], inv[2];
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
                    const int key = n * 8 + 2 * t;
                    const float s0 = __half2float(vs[key * 8 + grp]), s1 = __half2float(vs[(key + 1) * 8 + grp]);
                    pv[n][0] = s[n][0] * s0, pv[n][1] = s[n][1] * s1, pv[n][2] = s[n][2] * s0, pv[n][3] = s[n][3] * s1;
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float mx = 0.f;
#pragma unroll
                    for (int n = 0; n < kKeys / 8; ++n) mx = fmaxf(mx, fmaxf(pv[n][2 * e], pv[n][2 * e + 1]));
                    mx = qmax(mx);
                    inv[e] = mx > 1e-30f ? 255.f * rcp(mx) : 0.f;
                    step[e] = mx * (1.f / 255.f);
                }
                unsigned pf[kKeys / 32][4];   // keys {2t, 2t + 1, 8 + 2t, 9 + 2t} (and + 16) of each 32
#pragma unroll
                for (int hh = 0; hh < kKeys / 32; ++hh)
#pragma unroll
                    for (int n = 0; n < 4; n += 2)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            unsigned u[4];   // rounded in the low bits of a float from 2^23 up
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                                u[c] = __float_as_uint(fmaf(pv[hh * 4 + n + (c >> 1)][2 * e + (c & 1)], inv[e], 8388608.f));
                            pf[hh][n + e] = __byte_perm(__byte_perm(u[0], u[1], 0x0040), __byte_perm(u[2], u[3], 0x0040), 0x5410);
                        }
#pragma unroll
                for (int b = grp * 4; b < grp * 4 + 4; ++b) {   // 16 channels
                    int c[2][4] = {};
#pragma unroll
                    for (int hh = 0; hh < kKeys / 32; ++hh) {
                        unsigned r[4];
                        ldsm_bytes_t(r, vc + sw(hh * 32 + vkey, b));
#pragma unroll
                        for (int x = 0; x < 2; ++x) mma_u8(c[x], pf[hh], r[x], r[2 + x]);
                    }
#pragma unroll
                    for (int x = 0; x < 2; ++x)
#pragma unroll
                        for (int i = 0; i < 4; ++i) o[2 * b + x][i] = fmaf(step[i >> 1], (float) c[x][i], o[2 * b + x][i]);
                }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // reads before the refill
            __syncwarp();
            if (lane == 0) bar_arrive(empty + st_i);
        }
        if (kJoins && t0 + stop == next_end) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const Row at_row = row_of(e);
                const RowParts rp(at_row.p, W);
                if ((next_end - rp.t0 + 1) % rp.per != 0 || next_end >= rp.t1) continue;   // the last part joins below
                Joined j = joined(e);
                j.add(l[e], m[e], qs[e]);
                so_far[e] = j.l, so_far[2 + e] = j.m;
                float* out = out_of(at_row);
#pragma unroll
                for (int b = 0; b < HD / 8; ++b) {
                    float2& y = *reinterpret_cast<float2*>(out + b * 8);
                    if (at_row.ok) y = make_float2(j.of(y.x, o[b][2 * e]), j.of(y.y, o[b][2 * e + 1]));
                    o[b][2 * e] = o[b][2 * e + 1] = 0.f;
                }
                l[e] = 0.f, m[e] = -INFINITY;
            }
            next_end = part_end(next_end + 1);
        }
    }
    if (kJoins && at.part >= 0) {   // attn_prompt_i8_join adds the parts up
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const Row at_row = row_of(e);
            if (!at_row.ok) continue;
            float* to = a.scratch + (((size_t) at.part * a.blocks.left + at_row.row) * sh.n_head + at_row.head) * kPartRow;
#pragma unroll
            for (int b = 0; b < HD / 8; ++b) *reinterpret_cast<float2*>(to + b * 8 + 2 * t) = make_float2(o[b][2 * e], o[b][2 * e + 1]);
            to[HD + t] = l[e];
            if (t == 0) to[HD + 4] = m[e], to[HD + 5] = qs[e];
        }
        return;
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        Joined j = joined(e);
        j.add(l[e], m[e], qs[e]);
        const float inv = 1.f / qsum(j.l);
        const Row at_row = row_of(e);
        if (!at_row.ok) continue;
        const float* gt = a.gate + (size_t) at_row.row * a.ld_gate + (size_t) at_row.head * HD + 2 * t;
        float* out = out_of(at_row);
#pragma unroll
        for (int b = 0; b < HD / 8; ++b) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + b * 8);
            float2& y = *reinterpret_cast<float2*>(out + b * 8);
            const float2 x = j.first ? make_float2(0.f, 0.f) : y;
            y = make_float2(gated(j.of(x.x, o[b][2 * e]), inv, gv.x), gated(j.of(x.y, o[b][2 * e + 1]), inv, gv.y));
        }
    }
}

// The rows left over from the full waves, from their parts: a row for 4 threads, the lanes' shares as in the kernel above.
__global__ void __launch_bounds__(256) attn_prompt_i8_join(const __grid_constant__ I8PromptArgs a) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int n_head = a.sh.n_head, at = (int) blockIdx.x * 64 + (int) (threadIdx.x >> 2), t = threadIdx.x & 3;
    const bool ok = at < a.blocks.left * n_head;
    const int row = ok ? at / n_head : 0, head = ok ? at % n_head : 0;
    float* out = a.out + (size_t) at * HD + 2 * t;
    float y[HD / 8][2] = {};
    Joined all;
    for (int j = 0; ok && j < a.blocks.parts; ++j) {
        const float* from = a.scratch + ((size_t) j * a.blocks.left * n_head + at) * kPartRow;
        all.add(from[HD + t], from[HD + 4], from[HD + 5]);
#pragma unroll
        for (int b = 0; b < HD / 8; ++b) {
            const float2 x = *reinterpret_cast<const float2*>(from + b * 8 + 2 * t);
            y[b][0] = all.of(y[b][0], x.x), y[b][1] = all.of(y[b][1], x.y);
        }
    }
    const float inv = 1.f / qsum(all.l);
    if (!ok) return;
    const float* gt = a.gate + (size_t) row * a.ld_gate + (size_t) head * HD + 2 * t;
#pragma unroll
    for (int b = 0; b < HD / 8; ++b) {
        const float2 gv = *reinterpret_cast<const float2*>(gt + b * 8);
        *reinterpret_cast<float2*>(out + b * 8) = make_float2(gated(y[b][0], inv, gv.x), gated(y[b][1], inv, gv.y));
    }
}

void launch(const I8PromptArgs& a, int rows, unsigned blocks, cudaStream_t st) {
    const bool joins = RowParts((int) a.pos0 + rows - 1, a.sh.window).parts() > 1;
    const auto kernel = joins ? attn_prompt_i8_kernel<true> : attn_prompt_i8_kernel<false>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    bk::launch_pdl(kernel, dim3(blocks), dim3(kWarps * 32), kSmem, st, a, rows);
}

// `rows` positions as blocks (I8Blocks); the count. `room`: the scratch's floats.
int i8_blocks(I8Blocks& a, int64_t pos0, int rows, int n_head, int n_kv, int W, size_t room) {
    int dev = 0, sms = 1;   // the card it runs on (a split's cards differ)
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int per = 16 * kWarps * n_kv / n_head, full = n_kv * ((rows + per - 1) / per);
    a.big = full / sms * sms / n_kv * n_kv;   // whole waves, whole kv heads
    a.left = std::max(0, rows - a.big / n_kv * per), a.per_h = 0, a.parts = 1;
    if (a.left == 0) return a.big;
    const int parts = RowParts((int) pos0 + a.left - 1, W).parts();   // of the last one: no row before it has more
    if ((size_t) a.left * n_head * parts * kPartRow <= room) a.parts = parts;
    // whole waves again, as few as hold them
    int slots = 0;
    do slots += sms;
    while (slots / (n_kv * a.parts) * per < a.left);
    a.per_h = std::min(a.left, slots / (n_kv * a.parts));
    return a.big + n_kv * a.parts * a.per_h;
}

}  // namespace

void attn_prompt_i8(const AttnPrompt& p, int rows, cudaStream_t st) {
    const int64_t cell = kv_cell_bytes(KvType::I8, p.sh.n_kv, HD), kcs = p.kv.cs ? p.kv.cs : cell, vcs = p.kv.vcs ? p.kv.vcs : cell;
    if (p.sh.window > 0 && p.kv.cap % kHalf != 0)
        throw std::runtime_error("museglimmer attn_prompt_i8: a ring of part tiles (ring_cells)");
    I8PromptArgs a{};
    a.q = p.q, a.pos0 = p.pos0, a.gate = p.gate, a.ld_gate = p.ld_gate, a.sh = p.sh, a.cap = p.kv.cap, a.out = p.out;
    // the cells a key may sit in: to the chunk's end (cells after it are not written yet)
    const cuuint64_t cells = (cuuint64_t) std::min<int64_t>(p.kv.cap, p.pos0 + rows), nkv = (cuuint64_t) p.sh.n_kv;
    const cuuint64_t dim[3] = {HD, nkv, cells}, sdim[2] = {kScaleRow, cells};
    const cuuint32_t box[3] = {HD, 1, kHalf}, sbox[2] = {kScaleRow, kHalf};
    const cuuint64_t ks[2] = {HD, (cuuint64_t) kcs}, vs[2] = {HD, (cuuint64_t) vcs}, kss[1] = {(cuuint64_t) kcs}, vss[1] = {(cuuint64_t) vcs};
    const auto u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
    a.kmap = encode(u8, 3, p.kv.k, dim, ks, box, CU_TENSOR_MAP_SWIZZLE_128B);
    a.vmap = encode(u8, 3, p.kv.v, dim, vs, box, CU_TENSOR_MAP_SWIZZLE_128B);
    const int64_t at = (int64_t) p.sh.n_kv * HD;   // a cell's scales after its codes
    a.ksmap = encode(u8, 2, static_cast<const uint8_t*>(p.kv.k) + at, sdim, kss, sbox, CU_TENSOR_MAP_SWIZZLE_NONE);
    a.vsmap = encode(u8, 2, static_cast<const uint8_t*>(p.kv.v) + at, sdim, vss, sbox, CU_TENSOR_MAP_SWIZZLE_NONE);
    a.scratch = p.scratch;
    const unsigned blocks = (unsigned) i8_blocks(a.blocks, p.pos0, rows, p.sh.n_head, p.sh.n_kv, p.sh.window, p.scratch ? p.scratch_floats : 0);
    launch(a, rows, blocks, st);
    if (a.blocks.left > 0 && a.blocks.parts > 1)
        bk::launch_pdl(attn_prompt_i8_join, dim3((unsigned) (a.blocks.left * p.sh.n_head + 63) / 64), dim3(256), 0, st, a);
}

}  // namespace basalt::models::museglimmer
