// Written by tools/flags/gen.py from data/flags.toml: edit the table and run it again.
#pragma once

#include <cstdint>

/// The default of each engine flag that states one, under the flag's name: what an option struct starts from.
namespace basalt::model::flag_default {
inline constexpr int64_t prompt_cache_root = 2048;
inline constexpr int stall_seconds = 60;
inline constexpr int64_t max_new = 16;
inline constexpr int64_t max_context = 8192;
inline constexpr int seed = 0;
inline constexpr int top_k = 20;
inline constexpr double top_p = 0.95;
inline constexpr double temperature = 1.0;
inline constexpr int prompt_cache = 6;
inline constexpr int64_t checkpoint_pool_mib = 4096;
inline constexpr int64_t conversation_cache_mib = 0;
inline constexpr int64_t conversation_cache_prefault_mib = 0;
inline constexpr int conversation_cache_slots = 4;
inline constexpr int64_t conversation_cache_min_free_mib = 2560;
inline constexpr int64_t ram_reserve_mib = 2048;
inline constexpr int conversation_cache_min_tokens = 0;
inline constexpr int conversation_idle_seconds = 0;
inline constexpr int conversation_cache_disk_min_tokens = -1;
inline constexpr int64_t conversation_cache_disk_mib = 0;
inline constexpr int64_t conversation_cache_disk_queue_mib = 4096;
inline constexpr int max_running = 0;
inline constexpr int64_t prompt_cache_every = 0;
inline constexpr int64_t turn_token = -1;
inline constexpr int64_t tail_role_token = -1;
inline constexpr int spec = 0;
inline constexpr int expert_cache = 0;
inline constexpr int vram_reserve_mib = 0;
inline constexpr int peer_reserve_mib = 600;
inline constexpr int pool_workers = 0;
inline constexpr int diag_gpu_cut = 0;
inline constexpr int diag_tier_ram = -1;
inline constexpr int diag_tier_vram = -1;
inline constexpr int64_t image_pad_id = -1;
}  // namespace basalt::model::flag_default
