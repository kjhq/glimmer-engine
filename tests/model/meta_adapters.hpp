// tests/model/meta_adapters.hpp - registers an adapter for the made-up architecture "fixture" that has metadata rules and
// nothing else, so a CPU test links no model and no runtime.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <memory>
#include <string>

namespace basalt::test {

class MetaAdapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "fixture"; }
    std::string validate(const GgufFile& g) const override {
        for (const char* key : {"fixture.block_count", "fixture.embedding_length"})
            if (g.get(key) == nullptr || g.get(key)->num() <= 0) return std::string(key) + " is missing or 0";
        return {};
    }
    model::ModelDesc describe(const GgufFile& g) const override {
        model::ModelDesc d;
        d.n_layers = (int) g.get("fixture.block_count")->num();
        d.n_embd = (int) g.get("fixture.embedding_length")->num();
        return d;
    }
    model::TokenizerSpec tokenizer_spec() const override { return {}; }
    int max_slots() const override { return 1; }
    program::GpuModes gpu_modes() const override { return {}; }
    model::TokenNames token_names() const override { return {}; }
    PreTokenizer pretokenizer() const override { return {}; }
    program::grammar::ToolForm tool_form() const override { return {}; }
};

inline void register_meta_adapters() {
    if (model::find_adapter("fixture") == nullptr) model::register_adapter(std::make_unique<MetaAdapter>());
}

}  // namespace basalt::test
