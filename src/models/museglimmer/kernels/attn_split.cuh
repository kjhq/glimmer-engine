// src/models/museglimmer/kernels/attn_split.cuh - how the decode attention splits a row's keys (attn.cu, attn_mma.cu): in
// chunks by the row's own key count, so a row's bits do not depend on the other rows of its call; each chunk's
// unnormalized output per query head goes to the scratch [row][head][chunk][hd], its (max, sum) after those of every row of
// the call ([row][head][chunk][2] at part_ml), merged by attn.cu. A warp's stores fill whole 32-byte sectors.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace basalt::models::museglimmer {

constexpr int kMaxChunks = 85;     // chunks a row's keys split into at most: two row groups x 2 kv heads x 85 fill 170 SMs
constexpr int kMinChunk = 16;      // keys a chunk holds at least
constexpr int kTileKeys = 64;      // and past 16 such chunks: a tile of the kernels

// Where a call of `rows` rows keeps its chunks' (max, sum) pairs in the scratch, in floats.
__host__ __device__ __forceinline__ size_t part_ml(int rows, int n_head) { return (size_t) rows * n_head * kMaxChunks * kHeadDim; }

// A row's split: its keys [lo, lo + n) cut at the multiples of `len`, from its own position only: `chunks` pieces, the first
// and last of them short. Rows of one tree so share their cuts, and a chunk starts on a tile of the kernels.
struct Split {
    int64_t lo, n;
    int64_t len;
    int chunks;
    __host__ __device__ __forceinline__ int64_t first(int c) const { return c == 0 ? lo : (lo / len + c) * len; }
    __host__ __device__ __forceinline__ int64_t last(int c) const { return c == chunks - 1 ? lo + n - 1 : (lo / len + c + 1) * len - 1; }
};
__host__ __device__ __forceinline__ int64_t chunk_len(int64_t n) {
    if (n <= 16 * kMinChunk) return kMinChunk;
    if (n <= kTileKeys * (kMaxChunks - 1)) return kTileKeys;
    const int64_t len = (n + kMaxChunks - 2) / (kMaxChunks - 1);
    return (len + 63) / 64 * 64;
}
// The most chunks any row of at most n keys splits into (a launch's grid; chunk_len is not monotonic in n).
inline int64_t chunk_bound(int64_t n) {
    const int64_t b = n <= 16 * kMinChunk ? (n + kMinChunk - 1) / kMinChunk + 1 : std::max<int64_t>(17, (n + kTileKeys - 1) / kTileKeys + 1);
    return b < kMaxChunks ? b : kMaxChunks;
}
__host__ __device__ __forceinline__ Split split_of(int pos, int window) {
    Split s;
    s.lo = window > 0 && pos - window + 1 > 0 ? pos - window + 1 : 0;
    s.n = pos - s.lo + 1;
    s.len = chunk_len(s.n);
    s.chunks = (int) (pos / s.len - s.lo / s.len + 1);
    return s;
}

// The chunks of every row (`a.max_keys` bounds the grid) into a.scratch, on the tensor cores (attn_mma.cu).
void attn_chunks(const Attn& a, int rows, cudaStream_t st);
// The same over an int8 cache, on the int8 tensor cores (attn_i8.cu).
void attn_chunks_i8(const Attn& a, int rows, cudaStream_t st);

}  // namespace basalt::models::museglimmer
