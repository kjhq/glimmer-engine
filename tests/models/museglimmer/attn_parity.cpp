// tests/models/museglimmer/attn_parity.cpp - prompt and decode attention against a CPU reference in double over the same
// queries and fp16 or int8 keys and values: 32 query heads over 2 key/value heads of 128, a sliding-window layer (window
// 2048, its ring of 4128 cells) and a global one, rows that start past the window, the output times sigmoid of the gate. Exits 77
// without a GPU. Cases follow PierpaoloPernici's community port.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

double fp16(float x) { return (double) __half2float(__float2half_rn(x)); }

// One layer: `rows` positions from pos0 over keys [max(0, p - window + 1), p] (window 0: [0, p]), a cache of `cap` cells.
void run(const char* name, int window, int64_t cap, int64_t pos0, int rows, double q_std,
         mg::KvType type = mg::KvType::F16, bool decode = false, int check_every = 7) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    const int64_t keys = pos0 + rows;
    std::mt19937 rng(1234 + window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = (float) (nd(rng) * q_std);
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    const int64_t cell_bytes = mg::kv_cell_bytes(type, KV, HD);
    // Leave different amounts of padding between K and V cells to catch a copy using the other plane's stride.
    const bool padded = type == mg::KvType::I8;
    const int64_t ks = cell_bytes + (padded ? 16 : 0), vs = cell_bytes + (padded ? 32 : 0);
    // Keep the values actually stored in the cache for the double reference.
    auto pack = [&](std::vector<float>& x, int64_t stride) {
        std::vector<uint8_t> cache((size_t) (cap * stride), 0xFF);   // a cell not written yet holds NaN scales
        for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p) {
            auto* cell = cache.data() + (p % cap) * stride;
            for (int i = 0; i < KV * HD; ++i) {
                float& value = x[(size_t) (p * KV * HD + i)];
                if (type == mg::KvType::F16) {
                    const __half v = __float2half_rn(value);
                    std::memcpy(cell + i * 2, &v, 2);
                } else {
                    const int group = i / mg::kKvGroup;
                    const float scale = (4 + group) / 128.f;
                    const __half sc = __float2half_rn(scale);
                    if (i % mg::kKvGroup == 0) std::memcpy(cell + KV * HD + group * 2, &sc, 2);
                    const int code = std::clamp((int) std::round(value / scale), -127, 127);
                    cell[i] = (uint8_t) code;
                    value = (float) code * scale;
                }
            }
        }
        return cache;
    };
    const auto kc = pack(kf, ks), vc = pack(vf, vs);
    float *dq, *dg, *dout;
    void *dk, *dv;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dout, q.size() * 4));
    ck(cudaMalloc(&dk, kc.size()));
    ck(cudaMalloc(&dv, vc.size()));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, kc.data(), kc.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, vc.data(), vc.size(), cudaMemcpyHostToDevice));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.out = dout;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap;
    a.kv_type = type, a.kv.cs = ks, a.kv.vcs = vs;
    // with room for it an int8 chunk's last few rows run spread over the card, else as every other row: the same bits
    float* room = nullptr;
    const size_t room_floats = type == mg::KvType::I8 && !decode ? (size_t) 10 << 20 : 0;
    if (room_floats) ck(cudaMalloc(&room, room_floats * sizeof(float))), ck(cudaMemset(room, 0xFF, room_floats * sizeof(float)));
    a.scratch = room, a.scratch_floats = room_floats;
    auto attend = [&](int n, float* dst) {
        const size_t count = (size_t) n * H * HD;
        if (!decode) {
            mg::attn_prompt(a, n, nullptr);
            ck(cudaMemcpy(dst, dout, count * sizeof(float), cudaMemcpyDeviceToHost));
            return;
        }
        std::vector<int32_t> pos(n);
        for (int r = 0; r < n; ++r) pos[r] = (int32_t) (a.pos0 + r);
        int32_t* dp;
        float* scratch;
        ck(cudaMalloc(&dp, n * sizeof(int32_t)));
        ck(cudaMemcpy(dp, pos.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
        const size_t bytes = mg::attn_scratch_floats(n, H, HD) * sizeof(float);
        ck(cudaMalloc(&scratch, bytes));
        ck(cudaMemset(scratch, 0xFF, bytes));
        mg::Attn d;
        d.q = a.q, d.pos = dp, d.gate = a.gate, d.ld_gate = a.ld_gate, d.sh = a.sh;
        d.kv.c[0] = a.kv, d.kv_type = type, d.max_keys = keys;
        d.scratch = scratch, d.act = dout;
        mg::attn_decode(d, n, nullptr);
        std::vector<uint16_t> bits(count);
        ck(cudaMemcpy(bits.data(), dout, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (!window) {
            // A captured graph covers the full context even on its shortest call. Unused chunks stay untouched.
            std::vector<uint8_t> partial(bytes), replay(bytes);
            ck(cudaMemcpy(partial.data(), scratch, bytes, cudaMemcpyDeviceToHost));
            d.max_keys = std::max<int64_t>(keys, 524288);
            ck(cudaMemset(scratch, 0xFF, bytes));
            ck(cudaMemset(dout, 0xFF, count * sizeof(uint16_t)));
            mg::attn_decode(d, n, nullptr);
            ck(cudaMemcpy(replay.data(), scratch, bytes, cudaMemcpyDeviceToHost));
            std::vector<uint16_t> wide(count);
            ck(cudaMemcpy(wide.data(), dout, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            check(partial == replay && bits == wide, "global decode partials and output match at full grid size");
        }
        std::transform(bits.begin(), bits.end(), dst, basalt::kernels::f32_from_bf16);
        ck(cudaFree(scratch));
        ck(cudaFree(dp));
    };
    std::vector<float> out(q.size()), again(q.size());
    attend(rows, out.data());
    a.scratch_floats = 0;
    attend(rows, again.data());
    a.scratch_floats = room_floats;
    // Check some rows and the last. The fp16 prompt rounds its queries to fp16; the int8 decode keeps the residual of
    // its as a second term, so compare against the full query. The int8 prompt rounds a query to 8 bits of its largest
    // channel, and a tile's probabilities times a value group's scale to 8 bits of their largest: its reference does the
    // same in double, and `full` is the one that rounds neither.
    const bool coarse = type == mg::KvType::I8 && !decode;
    constexpr int kTile = 64;
    double max_err = 0, sum_sq = 0, ref_sq = 0, full_sq = 0;
    double max_relative = 0, worst_ref = 0, worst_out = 0;
    std::vector<double> s, sf;
    std::vector<float> qi(HD);
    for (int r = 0; r < rows; r = r + check_every < rows || r == rows - 1 ? r + check_every : rows - 1) {
        const int64_t p = pos0 + r, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            const float* qr = &q[((size_t) r * H + h) * HD];
            s.assign((size_t) (p - lo + 1), 0.0), sf = s;
            double mx = -1e300, mxf = -1e300;
            float amax = 0.f;
            for (int i = 0; i < HD; ++i) amax = std::max(amax, std::fabs(qr[i]));
            const float inv = 127.f / amax;   // in fp32 as the kernel's, to round alike
            for (int i = 0; i < HD; ++i) qi[i] = std::nearbyint(qr[i] * inv);
            for (int64_t j = lo; j <= p; ++j) {
                double d = 0, df = 0;
                for (int i = 0; i < HD; ++i) {
                    const double k = fp16(kf[(size_t) ((j * KV + kh) * HD + i)]);
                    d += (decode ? (double) qr[i] : coarse ? (double) qi[i] * amax / 127.0 : fp16(qr[i])) * k;
                    df += (double) qr[i] * k;
                }
                s[(size_t) (j - lo)] = d, sf[(size_t) (j - lo)] = df;
                mx = std::max(mx, d), mxf = std::max(mxf, df);
            }
            double l = 0, lf = 0;
            for (double& x : s) l += (x = std::exp(x - mx));
            for (double& x : sf) lf += (x = std::exp(x - mxf));
            // the group's scale is one for all its cells here (pack), so a tile's probabilities round against their largest
            if (coarse)
                for (int64_t t0 = lo / kTile * kTile; t0 <= p; t0 += kTile) {
                    const auto b = s.begin() + (std::max(t0, lo) - lo), e = s.begin() + (std::min(t0 + kTile - 1, p) - lo + 1);
                    const double top = *std::max_element(b, e);
                    if (top > 0) std::for_each(b, e, [&](double& x) { x = std::nearbyint(x / top * 255) * top / 255; });
                }
            for (int i = 0; i < HD; ++i) {
                double o = 0, of = 0;
                for (int64_t j = lo; j <= p; ++j) {
                    const double v = fp16(vf[(size_t) ((j * KV + kh) * HD + i)]);
                    o += s[(size_t) (j - lo)] * v, of += sf[(size_t) (j - lo)] * v;
                }
                const size_t at = ((size_t) r * H + h) * HD + i;
                const double sig = 1.0 / (1.0 + std::exp(-(double) gate[at]));
                o = o / l * sig, of = of / lf * sig;
                full_sq += (of - out[at]) * (of - out[at]);
                const double e = std::fabs(o - out[at]);
                max_err = std::max(max_err, e);
                if (decode && o != 0.0 && e / std::fabs(o) > max_relative) {
                    max_relative = e / std::fabs(o);
                    worst_ref = o;
                    worst_out = out[at];
                }
                sum_sq += e * e, ref_sq += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("%s: max abs error %.3g, relative rms %.3g\n", name, max_err, rel);
    if (decode)
        std::printf("max relative error %.3g at reference %.6g, output %.6g\n", max_relative, worst_ref, worst_out);
    // a coarse reference leaves only fp32 noise, and here and there a probability that rounds to the other side
    check(rel < (coarse ? 2e-4 : 2e-3) && max_err < (coarse ? 2e-3 : 2e-2), name);
    if (coarse) {   // what the rounding itself costs on random keys
        const double off = std::sqrt(full_sq / std::max(ref_sq, 1e-300));
        std::printf("relative rms %.3g from the unrounded reference\n", off);
        check(off < 3e-2, "the 8-bit queries and probabilities");
    }
    check(std::equal(out.begin(), out.end(), again.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits on a second call");
    // Recompute the last position alone with the same prefix and ring contents.
    const size_t at = (size_t) (rows - 1) * H * HD;
    a.q = dq + at, a.gate = dg + at, a.pos0 += rows - 1;
    attend(1, again.data());
    check(std::memcmp(again.data(), out.data() + at, H * HD * 4) == 0, "the same bits alone and at the end of a batch");
    if (!decode) {   // the same rows read in pieces of any length, each from an unaligned start
        std::vector<float> cut(q.size());
        for (int r0 = 0, i = 0; r0 < rows; ++i) {
            const int lens[] = {1, 37, 64, 5, 192, 131, 12, 700}, n = std::min(lens[i % 8], rows - r0);
            const size_t from = (size_t) r0 * H * HD;
            a.q = dq + from, a.gate = dg + from, a.pos0 = pos0 + r0;
            a.scratch_floats = i % 3 == 2 ? 0 : room_floats;
            attend(n, cut.data() + from);
            r0 += n;
        }
        check(std::memcmp(cut.data(), out.data(), out.size() * 4) == 0, "the same bits read in pieces");
    }
    if (room) cudaFree(room);
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    run("sliding window 2048, ring of 4128, rows 3000..3299", 2048, 4128, 3000, 300, 0.25);
    run("global, rows 2048..2347 over every key", 0, 2048 + 300, 2048, 300, 0.25);
    run("global, sharp scores, rows 0..199", 0, 200, 0, 200, 0.6);
    run("int8, global, past 4096 keys", 0, 4352, 4096, 160, 0.25, mg::KvType::I8);
    run("int8, global, a prompt's first rows", 0, 512, 0, 200, 0.25, mg::KvType::I8);
    run("int8, global, sharp scores, a short last chunk", 0, 8192, 6144, 77, 0.6, mg::KvType::I8, false, 19);
    run("int8, global, one row", 0, 2048, 1000, 1, 0.25, mg::KvType::I8);
    run("int8, global, a whole chunk", 0, 4096, 2048, 2048, 0.25, mg::KvType::I8, false, 509);
    run("int8, global, both sides of a tile boundary", 0, 128, 29, 68, 0.25, mg::KvType::I8);
    run("int8, sliding window, ring wrap", 2048, 4128, 4093, 99, 0.25, mg::KvType::I8);
    run("int8, sliding window, before it fills", 2048, 4128, 0, 300, 0.25, mg::KvType::I8, false, 23);
    run("int8, sliding window, a whole chunk across the ring's end", 2048, 4128, 8192, 2048, 0.25, mg::KvType::I8, false, 509);
    run("int8, sliding window, an odd wrap from an unaligned start", 2048, 4128, 12345, 333, 0.6, mg::KvType::I8, false, 41);
    run("int8, global, the longest chunk", 0, 8192, 4096, 4096, 0.25, mg::KvType::I8, false, 1021);
    run("int8, sliding window, the longest chunk across the ring's end", 2048, 6176, 8192, 4096, 0.25, mg::KvType::I8, false, 1021);
    run("int8 decode, unequal cell strides", 0, 128, 29, 16, 0.25, mg::KvType::I8, true);
    run("int8 decode, one and two tiles in the same group", 0, 1088, 1017, 63, 0.25, mg::KvType::I8, true);
    run("int8 decode, across 4096 keys", 0, 4160, 4089, 16, 0.25, mg::KvType::I8, true);
    run("int8 decode, unequal strides across ring wrap", 2048, 4128, 4120, 16, 0.25, mg::KvType::I8, true);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
