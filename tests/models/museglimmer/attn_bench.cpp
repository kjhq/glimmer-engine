// tests/models/museglimmer/attn_bench.cpp - the decode attention's time a call over an int8 cache, back to back: a window
// layer and global layers of several lengths, plain and as a drafter's tree. Not a test: prints microseconds.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

int main(int argc, char** argv) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim;
    const int reps = argc > 1 ? std::atoi(argv[1]) : 40;
    const int64_t cell = mg::kv_cell_bytes(mg::KvType::I8, KV, HD), cap = 200000;
    std::mt19937 rng(1);
    std::vector<uint8_t> kv((size_t) (cell * cap));
    for (size_t i = 0; i + 4 <= kv.size(); i += 4) {
        const uint32_t v = rng();
        for (int b = 0; b < 4; ++b) kv[i + (size_t) b] = (uint8_t) (int8_t) ((int) ((v >> (8 * b)) & 0xff) % 127);
    }
    for (int64_t c = 0; c < cap; ++c)
        for (int s = 0; s < 4; ++s) reinterpret_cast<uint16_t*>(kv.data() + c * cell + KV * HD)[s] = 0x1800;   // 2^-9
    uint8_t *k = nullptr, *v = nullptr;
    float *q = nullptr, *gate = nullptr, *scr = nullptr;
    int32_t *pos = nullptr, *tree = nullptr;
    uint16_t* act = nullptr;
    std::vector<float> qh((size_t) 16 * H * HD);
    std::normal_distribution<float> nd(0.f, 0.25f);
    for (float& x : qh) x = nd(rng);
    cudaMalloc(&k, kv.size()), cudaMalloc(&v, kv.size()), cudaMalloc(&q, qh.size() * 4), cudaMalloc(&gate, qh.size() * 4);
    cudaMalloc(&scr, mg::attn_scratch_floats(16, H, HD) * 4), cudaMalloc(&pos, 64), cudaMalloc(&act, qh.size() * 2);
    cudaMalloc(&tree, 16 * mg::kTreeSlots * 4);
    cudaMemcpy(k, kv.data(), kv.size(), cudaMemcpyHostToDevice), cudaMemcpy(v, kv.data(), kv.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(q, qh.data(), qh.size() * 4, cudaMemcpyHostToDevice), cudaMemcpy(gate, qh.data(), qh.size() * 4, cudaMemcpyHostToDevice);
    const int par[16] = {-1, 0, 1, 2, 0, 3, 1, 5, 4, 6, 7, 2, 10, 9, 12, 8};
    for (const auto [window, w0] : {std::pair<int, int>{2048, 5007}, {0, 2007}, {0, 32007}, {0, 100007}, {0, 180007}})
        for (const bool tr : {false, true}) {
            int32_t dep[16] = {}, p[16];
            std::vector<int32_t> th((size_t) 16 * mg::kTreeSlots, 0);
            for (int t = 0; t < 16; ++t) {
                dep[t] = t ? dep[par[t]] + 1 : 0;
                p[t] = w0 + (tr ? dep[t] : t);
                int32_t* row = &th[(size_t) t * mg::kTreeSlots];
                row[0] = w0;
                for (int u = t; u >= 0; u = par[u]) row[1 + dep[u]] = w0 + u;
            }
            cudaMemcpy(pos, p, sizeof p, cudaMemcpyHostToDevice), cudaMemcpy(tree, th.data(), th.size() * 4, cudaMemcpyHostToDevice);
            mg::Attn a;
            a.q = q, a.pos = pos, a.gate = gate, a.ld_gate = H * HD;
            a.sh.n_head = H, a.sh.n_kv = KV, a.sh.hd = HD, a.sh.rot = 0, a.sh.window = window;
            a.kv_type = mg::KvType::I8, a.max_keys = window ? window : cap;
            a.scratch = scr, a.act = act, a.tree = tr ? tree : nullptr;
            a.kv.c[0] = {k, v, window ? 4096 : cap, cell, cell};
            double best = 1e9;
            for (int round = 0; round < 60; ++round) {
                cudaDeviceSynchronize();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) mg::attn_decode(a, 16, nullptr);
                cudaDeviceSynchronize();
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
            }
            std::printf("%s keys %6d %s: %7.2f us\n", window ? "window" : "global", window ? window : w0 + 1, tr ? "tree " : "plain", best);
        }
    if (cudaGetLastError() != cudaSuccess) return 1;
    return 0;
}
