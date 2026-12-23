// Adapter registry: architecture name -> ModelAdapter.
#include "basalt/model/adapter.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/program/options.hpp"

#include <map>

namespace basalt::model {

std::unique_ptr<program::CommonOptions> ModelAdapter::make_options() const {
    return std::make_unique<program::CommonOptions>();
}

int ModelAdapter::planned_spec(const program::CommonOptions& o) const { return o.spec >= 2 ? o.spec : 0; }

namespace {
std::map<std::string, std::unique_ptr<ModelAdapter>>& table() {
    static std::map<std::string, std::unique_ptr<ModelAdapter>> t;
    return t;
}
}  // namespace

void register_adapter(std::unique_ptr<ModelAdapter> a, const char* file_arch) {
    const std::string name = file_arch != nullptr ? file_arch : a->arch();
    table()[name] = std::move(a);
}

const ModelAdapter* find_adapter(const std::string& arch) {
    const auto it = table().find(arch);
    return it == table().end() ? nullptr : it->second.get();
}

std::vector<std::string> adapter_names() {
    std::vector<std::string> v;
    for (const auto& kv : table()) v.push_back(kv.first);
    return v;
}

std::string unavailable_architecture(const std::string& arch) {
    std::string registered;
    for (const std::string& n : adapter_names()) registered += (registered.empty() ? "" : ", ") + n;
    return "architecture is '" + arch + "', no model adapter is registered for it (known: " +
           (registered.empty() ? "none" : registered) +
           "). This is a fork of Basalt that serves only Muse Glimmer; upstream Basalt serves other models: " +
           "https://github.com/jesdga95/basalt";
}

const ModelAdapter* adapter_for(const GgufFile& meta, std::string& err) {
    const MetaValue* arch = meta.get("general.architecture");
    if (!arch) {
        err = "missing general.architecture";
        return nullptr;
    }
    const ModelAdapter* a = find_adapter(arch->s);
    if (!a) err = unavailable_architecture(arch->s);
    return a;
}

std::string check_architecture(const GgufFile& meta) {
    std::string err;
    const ModelAdapter* a = adapter_for(meta, err);
    return a ? a->validate(meta) : err;
}

}  // namespace basalt::model
