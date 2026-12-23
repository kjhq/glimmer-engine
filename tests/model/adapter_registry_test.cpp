// tests/model/adapter_registry_test.cpp - the adapter registry: lookup by architecture, the refusal of another model's file,
// and the geometry an adapter reads from its own metadata. Host only: no model and no runtime are linked.
#include "../core/gguf_fixture.hpp"
#include "basalt/model/adapter.hpp"
#include "meta_adapters.hpp"

#include <cstdio>
#include <filesystem>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    using namespace basalt;
    test::register_meta_adapters();
    test::register_meta_adapters();
    check(model::find_adapter("fixture") != nullptr && model::adapter_names().size() == 1, "the adapter is registered once");
    check(model::find_adapter("llama") == nullptr, "an unknown architecture has no adapter");

    const auto dir = std::filesystem::temp_directory_path() / "basalt_adapter_registry_test";
    std::filesystem::create_directories(dir);
    using namespace fixture;

    write(dir / "other.gguf", {str("general.architecture", "llama")}, {});
    const std::string why = model::check_architecture(GgufFile((dir / "other.gguf").string()));
    check(why.find("'llama'") != std::string::npos && why.find("no model adapter") != std::string::npos,
          "an unregistered architecture is refused by name");
    check(why.find("only Muse Glimmer") != std::string::npos && why.find("github.com/jesdga95/basalt") != std::string::npos,
          "the refusal says what this build serves and where the other models are");

    write(dir / "none.gguf", {u32("fixture.block_count", 3)}, {});
    check(model::check_architecture(GgufFile((dir / "none.gguf").string())).find("missing general.architecture") != std::string::npos,
          "a file that names no architecture is refused");

    write(dir / "bare.gguf", {str("general.architecture", "fixture")}, {});
    check(model::check_architecture(GgufFile((dir / "bare.gguf").string())).find("block_count") != std::string::npos,
          "a known architecture without its keys is refused");

    write(dir / "whole.gguf", {str("general.architecture", "fixture"), u32("fixture.block_count", 43),
                               u32("fixture.embedding_length", 5120)}, {});
    const GgufFile g((dir / "whole.gguf").string());
    check(model::check_architecture(g).empty(), "with its keys it validates");
    std::string err;
    const model::ModelAdapter* a = model::adapter_for(g, err);
    check(a != nullptr && std::string(a->arch()) == "fixture", "adapter_for picks it");
    if (a) {
        const model::ModelDesc d = a->describe(g);
        check(d.n_layers == 43 && d.n_embd == 5120, "describe() reads the geometry from the metadata");
    }
    std::filesystem::remove_all(dir);
    return failures ? 1 : 0;
}
