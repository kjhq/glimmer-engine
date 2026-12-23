// tests/program/flag_dump.cpp - what an argument list parses to: `flag_dump ARCH [args...]` runs the engine's argument
// parser for the model ARCH (`-`: no model) and prints its exit code and every option field, one `name=value` line
// each, so two builds of the parser can be compared on the same arguments. A value the parser refuses ends the
// process the way the engine's start would (an error line on stderr and exit code 2).
#include "arguments.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/options.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using basalt::program::CommonOptions;

[[maybe_unused]] void put(const char* name, bool v) { std::printf("%s=%s\n", name, v ? "true" : "false"); }
[[maybe_unused]] void put(const char* name, int v) { std::printf("%s=%d\n", name, v); }
[[maybe_unused]] void put(const char* name, int64_t v) { std::printf("%s=%" PRId64 "\n", name, v); }
[[maybe_unused]] void put(const char* name, uint64_t v) { std::printf("%s=%" PRIu64 "\n", name, v); }
[[maybe_unused]] void put(const char* name, float v) { std::printf("%s=%.9g\n", name, (double) v); }
[[maybe_unused]] void put(const char* name, double v) { std::printf("%s=%.17g\n", name, v); }
[[maybe_unused]] void put(const char* name, const std::string& v) { std::printf("%s=\"%s\"\n", name, v.c_str()); }
[[maybe_unused]] void put(const char* name, basalt::kernels::cpu::PoolAffinity v) { put(name, (int) v); }
[[maybe_unused]] void put(const char* name, CommonOptions::ScriptFilter v) { put(name, (int) v); }
[[maybe_unused]] void put(const char* name, CommonOptions::ConversationEviction v) { put(name, (int) v); }
[[maybe_unused]] void put(const char* name, CommonOptions::ConversationParkMode v) { put(name, (int) v); }
[[maybe_unused]] void put(const char* name, const std::pair<std::string, float>& v) {
    put((std::string(name) + ".file").c_str(), v.first);
    put((std::string(name) + ".scale").c_str(), v.second);
}
template <class T>
[[maybe_unused]] void put(const char* name, const std::vector<T>& v) {
    std::printf("%s=[%zu]\n", name, v.size());
    for (size_t i = 0; i < v.size(); ++i) put((std::string(name) + "." + std::to_string(i)).c_str(), v[i]);
}
[[maybe_unused]] void put(const char* name, const std::map<std::string, double>& v) {
    std::printf("%s=[%zu]\n", name, v.size());
    for (const auto& [key, value] : v) put((std::string(name) + "." + key).c_str(), value);
}

void dump_common(const CommonOptions& o) {
    put("model", o.model); put("tokens", o.tokens); put("max_new", o.max_new);
    put("max_context", o.max_context); put("stall_seconds", o.stall_seconds); put("greedy", o.greedy);
    put("seed", o.seed); put("top_k", o.top_k); put("top_p", o.top_p);
    put("temperature", o.temperature); put("native_shards", o.native_shards); put("pool_workers", o.pool_workers);
    put("pool_affinity", o.pool_affinity); put("resident_budget", o.resident_budget); put("expert_cache", o.expert_cache);
    put("peer_reserve_mib", o.peer_reserve_mib); put("kv", o.kv);
    put("peer_reserve_given", o.peer_reserve_given);
   
   
    put("diag_gpu_cut", o.diag_gpu_cut); put("expert_profile", o.expert_profile); put("vram_reserve_mib", o.vram_reserve_mib);
    put("vram_reserve_given", o.vram_reserve_given); put("grammar", o.grammar); put("script_filter", o.script_filter);
    put("more_samplers", o.more_samplers); put("kv_floor", o.kv_floor); put("batch", o.batch);
    put("max_running", o.max_running); put("resident_budget_given", o.resident_budget_given); put("pool_affinity_given", o.pool_affinity_given);
    put("pool_workers_given", o.pool_workers_given); put("stop_eos", o.stop_eos); put("ram_reserve_mib", o.ram_reserve_mib);
    put("eos_ids", o.eos_ids); put("gpu", o.gpu); put("gpu_mode", o.gpu_mode);
    put("gpu_share", o.gpu_share); put("gpu_plan", o.gpu_plan); put("arch", o.arch);
    put("ppl_base", o.ppl_base); put("ppl_out", o.ppl_out); put("spec", o.spec);
    put("spec_given", o.spec_given); put("suffix_draft", o.suffix_draft); put("mtp_max_t", o.mtp_max_t);
    put("reproducible", o.reproducible);
    put("diag_tier_frozen", o.diag_tier_frozen);
    put("diag_sleep_refuse", o.diag_sleep_refuse);
    put("diag_tier_ram", o.diag_tier_ram); put("diag_tier_vram", o.diag_tier_vram);
    put("diag_serial_prompt", o.diag_serial_prompt); put("diag_logits", o.diag_logits); put("diag_batch_check", o.diag_batch_check);
    put("diag_gpu_check", o.diag_gpu_check); put("diag_gpu_same", o.diag_gpu_same); put("diag_gpu_trace", o.diag_gpu_trace);
    put("diag_gpu_ref", o.diag_gpu_ref); put("images", o.images); put("image_at", o.image_at);
    put("image_pad_given", o.image_pad_given); put("image_pad_id", o.image_pad_id); put("video_pad_id", o.video_pad_id);
    put("serve", o.serve); put("generates", o.generates); put("vision", o.vision);
    put("vision_in_engine", o.vision_in_engine); put("prompt_cache", o.prompt_cache); put("checkpoint_pool_mib", o.checkpoint_pool_mib);
    put("conversation_cache_prefault_mib", o.conversation_cache_prefault_mib); put("conversation_cache_mib", o.conversation_cache_mib);
    put("conversation_cache_page_lock", o.conversation_cache_page_lock); put("conversation_cache_slots", o.conversation_cache_slots);
    put("conversation_cache_min_free_mib", o.conversation_cache_min_free_mib); put("conversation_cache_min_tokens", o.conversation_cache_min_tokens); put("conversation_cache_disk_min_tokens", o.conversation_cache_disk_min_tokens);
    put("conversation_cache_dir", o.conversation_cache_dir); put("conversation_cache_disk_mib", o.conversation_cache_disk_mib); put("conversation_cache_disk_queue_mib", o.conversation_cache_disk_queue_mib);
    put("conversation_cache_eviction", o.conversation_cache_eviction); put("conversation_cache_park_mode", o.conversation_cache_park_mode); put("prompt_cache_root", o.prompt_cache_root); put("prompt_cache_every", o.prompt_cache_every); put("turn_token", o.turn_token);
    put("turn_token_given", o.turn_token_given); put("reply_role_token", o.reply_role_token); put("system_role_token", o.system_role_token);
    put("tail_role_token", o.tail_role_token);
    std::printf("lossy=[%zu]\n", o.lossy.size());
    for (size_t i = 0; i < o.lossy.size(); ++i)
        std::printf("lossy.%zu=\"%s\" \"%s\"\n", i, o.lossy[i].flag.c_str(), o.lossy[i].effect.c_str());
}

void dump_globals() {
    const basalt::core::Diag& d = basalt::core::diagnostics();
    put("diag.decode_timing", d.decode_timing);
    put("diag.gap_warnings", d.gap_warnings); put("diag.gap_warnings_bar_ms", d.gap_warnings_bar_ms); put("diag.gap_warnings_all", d.gap_warnings_all);
    put("diag.trace_ring_s", d.trace_ring_s); put("diag.trace_dir", d.trace_dir); put("diag.trace_gap_ms", d.trace_gap_ms);
    put("diag.draft_log", d.draft_log);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: flag_dump ARCH|- [engine arguments...]\n");
        return 64;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    basalt::models::register_builtin_models();
    const basalt::model::ModelAdapter* adapter = nullptr;
    if (std::strcmp(argv[1], "-") != 0) {
        adapter = basalt::model::find_adapter(argv[1]);
        if (adapter == nullptr) {
            std::fprintf(stderr, "flag_dump: this build has no model %s\n", argv[1]);
            return 64;
        }
    }
    std::unique_ptr<CommonOptions> o = adapter != nullptr ? adapter->make_options() : std::make_unique<CommonOptions>();
    if (adapter != nullptr) o->arch = adapter->arch();
    std::vector<char*> args = {argv[0]};
    for (int i = 2; i < argc; ++i) args.push_back(argv[i]);
    const std::optional<int> code = basalt::program::cli::parse_options((int) args.size(), args.data(), *o, adapter);
    if (code) std::printf("code=%d\n", *code);
    else std::printf("code=none\n");
    dump_common(*o);
    dump_globals();
    return code ? *code : 0;
}
