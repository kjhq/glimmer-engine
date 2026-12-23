// src/kernels/cpu/native_expert.cpp - EXL3 and STQ-Trellis (PAIR1) matrix triples on the CPU: the reference the GPU
// kernels of those formats are checked against.  See the header.
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <cstring>

namespace basalt::kernels::cpu {

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err,
                float swiglu_limit, int up_type) {
    if (up_type < 0) up_type = gu_type;
    const bool pair = stq_pair_supported(gu_type) || stq_pair_supported(d_type);
    if (exl3_supported(gu_type) || exl3_supported(d_type) || pair) {
        // one trellis codebook per layer: the mul1 ids and the PAIR1 ids do not mix
        if ((!exl3_supported(gu_type) && !stq_pair_supported(gu_type)) ||
            (!exl3_supported(d_type) && !stq_pair_supported(d_type)) || up_type != gu_type ||
            stq_pair_supported(gu_type) != stq_pair_supported(d_type)) {
            err = "native experts: an EXL3 layer needs EXL3 gate, up and down of one gate/up type";
            return false;
        }
        if (n_embd <= 0 || n_ff <= 0) {
            err = "native experts: EXL3 expert geometry " + std::to_string(n_embd) + " x " + std::to_string(n_ff) +
                  " is empty";
            return false;
        }
        if (n_embd % kExl3Had || n_ff % kExl3Had) {
            err = "native experts: EXL3 expert geometry is not whole 128-value blocks";
            return false;
        }
        if (n_embd > kExl3MaxN || n_ff > kExl3MaxN) {
            err = "native experts: EXL3 experts take at most " + std::to_string(kExl3MaxN) + " inputs per matrix";
            return false;
        }
        f.gu_type = gu_type;
        f.up_type = gu_type;
        f.d_type = d_type;
        f.gu_act = f.d_act = kNativeActF32;
        f.n_embd = n_embd;
        f.n_ff = f.n_ffk = n_ff;
        f.swiglu_limit = swiglu_limit > 0.f ? swiglu_limit : 0.f;
        f.gate_softcap = f.up_softcap = 0.f;
        f.gu_row = pair ? stq_pair_matrix_bytes(gu_type, n_embd, 1) : exl3_matrix_bytes(gu_type, n_embd, 1);
        f.up_row = f.gu_row;
        f.d_row = pair ? stq_pair_matrix_bytes(d_type, n_ff, 1) : exl3_matrix_bytes(d_type, n_ff, 1);
        f.up_off = f.gu_row * (size_t) n_ff;
        f.down_off = 2 * f.up_off;
        f.tail = exl3_vec_bytes(n_embd, n_ff);
        f.bytes = f.down_off + f.d_row * (size_t) n_embd + f.tail;
        f.act_bytes = sizeof(float) * (size_t) n_embd;
        f.h_bytes = sizeof(float) * (size_t) n_ff;
        // the activation has no fixed buffer here (n_embd <= kExl3MaxN above): callers size it by native_act_stride()
        if (f.h_bytes > kNativeHBytes) {
            err = "native experts: activation larger than the pool's buffers";
            return false;
        }
        return true;
    }
    err = "no CPU rows for weight types " + std::to_string(gu_type) + " and " + std::to_string(d_type) +
          ": this build has them for EXL3 and STQ-Trellis PAIR1 only";
    return false;
}

void native_quant_act(const NativeFmt& f, const float* x, void* dst) { std::memcpy(dst, x, f.act_bytes); }

void native_quant_h(const NativeFmt& f, const float* h, void* dst) { std::memcpy(dst, h, f.h_bytes); }

void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1) {
    if (stq_pair_supported(f.gu_type)) stq_gu_rows(exl3_isa(), f, blob, (const float* const*) act, nt, ff, r0, r1);
    else exl3_gu_rows(exl3_isa(), f, blob, (const float* const*) act, nt, ff, r0, r1);
}

void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1) {
    if (stq_pair_supported(f.d_type)) stq_down_rows(exl3_isa(), f, blob, (const float* const*) hq, nt, out, r0, r1);
    else exl3_down_rows(exl3_isa(), f, blob, (const float* const*) hq, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu
