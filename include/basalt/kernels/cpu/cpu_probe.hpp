// include/basalt/kernels/cpu/cpu_probe.hpp - the run-time questions the CPU row kernels are chosen by.  Probed in a file
// compiled without AVX, so asking is safe everywhere.
#pragma once

namespace basalt::kernels::cpu {

/// The AVX-512 kernels (EXL3, STQ PAIR1): F, DQ, CD, BW, VL, VNNI and BMI2.
bool cpu_avx512_novbmi_ok();
/// Whether this CPU (and its OS) runs the AVX2 kernels (AVX, AVX2, FMA, F16C).
bool cpu_avx2_ok();
/// Whether this CPU (and its OS) also has the 256-bit AVX-VNNI instructions (`vpdpwssd`, `vpdpbusd`) and BMI2.
bool cpu_avxvnni_ok();

}  // namespace basalt::kernels::cpu
