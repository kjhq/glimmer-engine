// include/basalt/kernels/cpu/pool.hpp - how worker threads are placed on the CPU's cores (--pool-affinity).
#pragma once

#include "basalt/platform/cpu.hpp"

namespace basalt::kernels::cpu {

/// How worker threads are allocated across physical/logical CPU cores.  `All` uses every core and is the default; the
/// hybrid-aware ones are opt-in (--pool-affinity auto|p-cores).
using PoolAffinity = platform::CpuAffinity;
using CpuTopology = platform::CpuTopology;

using platform::detect_cpu_topology;

}  // namespace basalt::kernels::cpu
