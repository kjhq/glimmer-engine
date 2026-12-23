// src/kernels/cpu/x86_absent.cpp - the x86 kernels' names on a build that has none of them (Arm64).
//
// The shared dispatch (exl3_cpu.cpp, stq_pair_cpu.cpp) names the AVX2 / AVX-512 kernels behind run-time probes.
// On Arm64 every probe says no (they read CPUID, which answers zero), so no kernel here is ever reached: a kernel that is
// called anyway stops the engine by name rather than computing something.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::kernels::cpu {
namespace {

[[noreturn]] void absent(const char* name) {
    basalt::log::error("basalt", "the x86 CPU kernel %s was called on an Arm64 build", name);
    std::abort();
}

}  // namespace

namespace exl3_detail {
void rows_avx2(int, const uint8_t*, int, const Exl3Act* const*, int, float* const*, int, int) { absent("exl3 rows_avx2"); }
void rows_avx2_base(int, const uint8_t*, int, const Exl3Act* const*, int, float* const*, int, int) {
    absent("exl3 rows_avx2_base");
}
void rows_avx2_vnni(int, const uint8_t*, int, const Exl3Act* const*, int, float* const*, int, int) {
    absent("exl3 rows_avx2_vnni");
}
void rows_avx512(int, const uint8_t*, int, const Exl3Act* const*, int, float* const*, int, int) { absent("exl3 rows_avx512"); }
void prep_avx2(const float*, const uint8_t*, int, Exl3Act&) { absent("exl3 prep_avx2"); }
void prep_stq_avx2(const float*, const uint8_t*, int, int, Exl3Act&) { absent("stq prep_stq_avx2"); }
void finish_avx2(float*, const uint8_t*, int, int) { absent("exl3 finish_avx2"); }
void stq_rows_avx2(int, const uint8_t*, int, const Exl3Act* const*, int, float* const*, int, int) {
    absent("stq_rows_avx2");
}
void stq_rows_avx2_vnni(int, const uint8_t*, int, const Exl3Act* const*, int, float* const*, int, int) {
    absent("stq_rows_avx2_vnni");
}
void stq_rows_avx512(int, const uint8_t*, int, const Exl3Act* const*, int, float* const*, int, int) {
    absent("stq_rows_avx512");
}
}  // namespace exl3_detail

}  // namespace basalt::kernels::cpu
