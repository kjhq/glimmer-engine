// include/basalt/kernels/bf16_gemv.hpp - the block size of llama.cpp's CUDA MMVF for a BF16 row (native_mmvq.cu's scalar gate).
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// The MMVF's threads per block for an n_in-long row: the fewest pair iterations, the smallest block among ties.
inline int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

}  // namespace basalt::kernels
