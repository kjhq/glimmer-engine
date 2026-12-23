// limits.cu - the card's own ceilings, measured: VRAM read rate, L2 read rate and tensor-core rate per number format.
// Every figure is a sustained run of at least --ms per case, with the clocks and power NVML reports during that run.
//   nvcc -O3 -std=c++20 --gpu-architecture=compute_120a --gpu-code=sm_120a limits.cu -lnvidia-ml -o limits && ./limits [--gib 8] [--ms 1500]
#include <cuda_runtime.h>
#include <nvml.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// ---- memory: every 16-byte word of the buffer read once, folded into a checksum the host verifies --------------------
__global__ void fill(uint32_t* p, size_t words) {
    const size_t n = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < words; i += n) p[i] = (uint32_t) (i * 2654435761u);
}
__global__ void read_all(const uint4* p, size_t n16, int reps, uint32_t* out) {
    const size_t n = (size_t) gridDim.x * blockDim.x, i0 = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t a = 0, b = 0, c = 0, d = 0;
    for (int r = 0; r < reps; ++r)
        for (size_t i = i0; i < n16; i += n) {
            const uint4 v = __ldg(p + i);
            a ^= v.x + r, b ^= v.y + r, c ^= v.z + r, d ^= v.w + r;
        }
    out[i0] = a ^ b ^ c ^ d;
}

// ---- tensor cores: registers only, 8 independent accumulators per warp so latency never limits the rate --------------
enum Fmt { BF16, F16_32, F16_16, S8, E4M3, MXFP8, NVFP4 };
template <int F> __device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) {
    constexpr uint16_t z = 0;
    if constexpr (F == BF16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    else if constexpr (F == F16_32)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    else if constexpr (F == F16_16) {
        uint32_t* u = reinterpret_cast<uint32_t*>(c);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                     : "+r"(u[0]), "+r"(u[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    } else if constexpr (F == S8) {
        int* u = reinterpret_cast<int*>(c);
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+r"(u[0]), "+r"(u[1]), "+r"(u[2]), "+r"(u[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    } else if constexpr (F == E4M3)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    else if constexpr (F == MXFP8)
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z), "h"(z));
    else
        asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0x38383838u), "h"(z), "h"(z), "r"(0x38383838u), "h"(z), "h"(z));
}
// random bits made finite and near 1 in the format, so the multipliers toggle as with real data
template <int F> __device__ uint32_t value(uint32_t& s) {
    s ^= s << 13, s ^= s >> 17, s ^= s << 5;
    if constexpr (F == BF16) return (s & 0x807F807Fu) | 0x3F803F80u;
    else if constexpr (F == F16_32 || F == F16_16) return (s & 0x83FF83FFu) | 0x38003800u;
    else if constexpr (F == E4M3 || F == MXFP8) return (s & 0x87878787u) | 0x38383838u;
    else return s;
}
constexpr int kAcc = 8, kUnroll = 8;
template <int F> __global__ void tensor(int iters, float* out) {
    uint32_t s = 0x9E3779B9u * (blockIdx.x * blockDim.x + threadIdx.x + 1) | 1u, a[2][4], b[2][2];
    for (auto& r : a) for (auto& v : r) v = value<F>(s);
    for (auto& r : b) for (auto& v : r) v = value<F>(s);
    float c[kAcc][4] = {};
    for (int i = 0; i < iters; ++i)
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
#pragma unroll
            for (int k = 0; k < kAcc; ++k) mma<F>(c[k], a[(u + k) & 1], b[(u ^ k) & 1]);
    float t = 0;
    for (auto& r : c) for (float v : r) t += v;
    out[blockIdx.x * blockDim.x + threadIdx.x] = t;
}

struct Watch {   // clocks and power while a case runs
    nvmlDevice_t d;
    std::atomic<bool> stop{false};
    double sm = 0, mem = 0, w = 0;
    int n = 0;
    std::thread th;
    explicit Watch(nvmlDevice_t dev) : d(dev) {
        th = std::thread([this] {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));   // past the ramp
            while (!stop) {
                unsigned a = 0, b = 0, p = 0;
                nvmlDeviceGetClockInfo(d, NVML_CLOCK_SM, &a), nvmlDeviceGetClockInfo(d, NVML_CLOCK_MEM, &b), nvmlDeviceGetPowerUsage(d, &p);
                sm += a, mem += b, w += p / 1000.0, ++n;
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        });
    }
    void end() { stop = true, th.join(); if (n) sm /= n, mem /= n, w /= n; }
};

int main(int argc, char** argv) {
    double gib = 8, ms = 1500;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--gib")) gib = atof(argv[i + 1]);
        if (!strcmp(argv[i], "--ms")) ms = atof(argv[i + 1]);
    }
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    nvmlDevice_t dev;
    if (nvmlInit_v2() != NVML_SUCCESS || nvmlDeviceGetHandleByIndex_v2(0, &dev) != NVML_SUCCESS) return fprintf(stderr, "no NVML\n"), 1;
    unsigned lim = 0;
    nvmlDeviceGetPowerManagementLimit(dev, &lim);
    const int sms = pr.multiProcessorCount;
    printf("# %d SMs, power limit %u W\n%-22s %12s %10s %10s %8s\n", sms, lim / 1000, "case", "rate", "SM MHz", "mem MHz", "watts");

    // launches repeat until `ms` has passed; work counts what they did
    auto timed = [&](auto&& launch, double& sec, Watch& w) {
        launch();
        CK(cudaDeviceSynchronize());
        int n = 0;
        const auto t0 = std::chrono::steady_clock::now();
        do {
            launch(), ++n;
            CK(cudaDeviceSynchronize());
            sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } while (sec * 1000 < ms);
        w.end();
        return n;
    };

    const int threads = 256, per_sm = 8, blocks = sms * per_sm;
    const size_t slots = (size_t) blocks * threads;
    uint32_t* sum;
    CK(cudaMalloc(&sum, slots * 4));
    const size_t bytes = (size_t) (gib * (1ull << 30)) / (slots * 16) * (slots * 16);
    uint32_t* buf;
    CK(cudaMalloc(&buf, bytes));
    fill<<<blocks, threads>>>(buf, bytes / 4);
    CK(cudaDeviceSynchronize());
    struct Read { const char* name; size_t n; int reps; };
    const size_t l2 = (size_t) (48ull << 20) / (slots * 16) * (slots * 16);
    for (const Read& r : {Read{"VRAM read", bytes, 1}, Read{"L2 read (48 MiB)", l2, 200}}) {
        Watch w(dev);
        double sec;
        const int n = timed([&] { read_all<<<blocks, threads>>>((const uint4*) buf, r.n / 16, r.reps, sum); }, sec, w);
        std::vector<uint32_t> h(slots);
        CK(cudaMemcpy(h.data(), sum, slots * 4, cudaMemcpyDeviceToHost));
        uint32_t got = 0, want = 0;
        for (uint32_t v : h) got ^= v;
        if (r.reps == 1) {
            for (size_t i = 0; i < r.n / 4; ++i) want ^= (uint32_t) (i * 2654435761u);
            if (got != want) return fprintf(stderr, "checksum differs: the read skipped data\n"), 1;
        }
        printf("%-22s %7.1f GB/s %10.0f %10.0f %8.0f\n", r.name, (double) r.n * r.reps * n / sec / 1e9, w.sm, w.mem, w.w);
        fflush(stdout);
    }
    CK(cudaFree(buf));

    auto tc = [&]<int F>(const char* name, double flop) {
        const int iters = 20000;
        Watch w(dev);
        double sec;
        const int n = timed([&] { tensor<F><<<blocks, threads>>>(iters, (float*) sum); }, sec, w);
        const double total = flop * (double) iters * kUnroll * kAcc * blocks * (threads / 32) * n, rate = total / sec;
        printf("%-22s %7.1f TFLOPS %8.0f %10.0f %8.0f   %.0f FLOP/clock/SM\n", name, rate / 1e12, w.sm, w.mem, w.w, rate / (w.sm * 1e6 * sms));
        fflush(stdout);
    };
    tc.template operator()<BF16>("BF16 -> FP32", 2.0 * 16 * 8 * 16);
    tc.template operator()<F16_32>("FP16 -> FP32", 2.0 * 16 * 8 * 16);
    tc.template operator()<F16_16>("FP16 -> FP16", 2.0 * 16 * 8 * 16);
    tc.template operator()<S8>("INT8 -> INT32", 2.0 * 16 * 8 * 32);
    tc.template operator()<E4M3>("FP8 E4M3 -> FP32", 2.0 * 16 * 8 * 32);
    tc.template operator()<MXFP8>("MXFP8 -> FP32", 2.0 * 16 * 8 * 32);
    tc.template operator()<NVFP4>("NVFP4 -> FP32", 2.0 * 16 * 8 * 64);
    nvmlShutdown();
    return 0;
}
