// src/kernels/cpu/cpu_probe.cpp - which instruction sets this CPU and its OS run.  See the header.
#include "basalt/kernels/cpu/cpu_probe.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"

namespace basalt::kernels::cpu {

bool cpu_avx2_ok() {
    static const bool ok = [] {
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) { platform::cpuid(leaf, sub, r); };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        const unsigned ecx1 = r[2];
        // FMA (12), OSXSAVE (27), AVX (28), F16C (29)
        if (!((ecx1 >> 12) & 1u) || !((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u) || !((ecx1 >> 29) & 1u)) return false;
        const unsigned long long xcr0 = platform::xgetbv0();
        if ((xcr0 & 0x6) != 0x6) return false;            // the OS saves the SSE and AVX state
        cpuid(7, 0);
        return ((r[1] >> 5) & 1u) != 0;                    // AVX2
    }();
    return ok;
}

bool cpu_avx512_novbmi_ok() {
    static const bool ok = [] {
        if (!cpu_avx2_ok()) return false;
        if ((platform::xgetbv0() & 0xE6) != 0xE6) return false;
        unsigned r[4] = {};
        platform::cpuid(7, 0, r);
        // F, DQ, CD, BW, VL, VNNI and BMI2; CD also covers MSVC's /arch:AVX512.
        constexpr unsigned ebx_required = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31) | (1u << 8);
        return (r[1] & ebx_required) == ebx_required && (r[2] & (1u << 11)) != 0;
    }();
    return ok;
}

bool cpu_avxvnni_ok() {
    static const bool ok = [] {
        if (!cpu_avx2_ok()) return false;
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(0, 0, r);
        if (r[0] < 7) return false;
        platform::cpuid(7, 0, r);
        if (r[0] < 1) return false;                        // leaf 7 has no sub-leaf 1
        if (!((r[1] >> 8) & 1u)) return false;             // BMI2
        platform::cpuid(7, 1, r);
        return ((r[0] >> 4) & 1u) != 0;                    // AVX-VNNI
    }();
    return ok;
}

}  // namespace basalt::kernels::cpu
