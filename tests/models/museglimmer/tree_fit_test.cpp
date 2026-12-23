// tests/models/museglimmer/tree_fit_test.cpp - a drafter's tree constants from a pack's metadata (CPU, no pack): without
// keys the release's exact values, with keys the pack's own, each on its own, and a value that cannot be one refused by
// its key's name.
#include "models/museglimmer/tree_fit.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

bool read(const std::string& text, mg::TreeFit& fit, std::string& bad) {
    basalt::core::Json kv;
    std::string err;
    if (!basalt::core::parse_json(text.data(), text.size(), kv, err)) {
        std::printf("  json: %s\n", err.c_str());
        return false;
    }
    return mg::read_tree_fit(kv, fit, bad);
}

void refused(const std::string& value, const std::string& name, const char* what) {
    mg::TreeFit fit;
    std::string bad;
    const std::string key = "museglimmer.dflash.tree." + name;
    check(!read("{\"" + key + "\": " + value + "}", fit, bad) && bad == key, what);
}

bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

}  // namespace

int main() {
    std::string bad;
    {
        mg::TreeFit f;
        check(read(R"({"museglimmer.dflash.block_count": 5})", f, bad), "a pack without constants reads");
        check(same(f.scale, 1.0f / (1.0f / 0.6f)) && same(f.drawn.edge, 0.69f) && same(f.drawn.leaf, 1.09f) &&
                  same(f.drawn.first, 0.39f) && same(f.drawn.bend, 0.5f) && same(f.drawn.beside, 0.80f),
              "a pack without constants keeps the release's, bit for bit");
    }
    {
        mg::TreeFit f;
        check(read(R"({"museglimmer.dflash.tree.scale": 0.75, "museglimmer.dflash.tree.drawn_edge": 0.875,
                       "museglimmer.dflash.tree.drawn_leaf": 1.25, "museglimmer.dflash.tree.drawn_first": 0.25,
                       "museglimmer.dflash.tree.drawn_bend": 0, "museglimmer.dflash.tree.drawn_beside": 1})", f, bad),
              "a pack with its own constants reads");
        check(f.scale == 0.75f && f.drawn.edge == 0.875f && f.drawn.leaf == 1.25f && f.drawn.first == 0.25f && f.drawn.bend == 0.0f &&
                  f.drawn.beside == 1.0f,
              "the pack's constants are used");
    }
    {
        mg::TreeFit f;
        check(read(R"({"museglimmer.dflash.tree.drawn_leaf": 1.25})", f, bad) && f.drawn.leaf == 1.25f && same(f.drawn.edge, 0.69f) &&
                  same(f.scale, mg::TreeFit{}.scale),
              "one constant leaves the others the release's");
    }
    refused("0", "scale", "a scale of 0");
    refused("-1", "drawn_edge", "a negative scale");
    refused("0", "drawn_leaf", "a leaf scale of 0");
    refused("11", "drawn_first", "a value above 10");
    refused("-0.5", "drawn_bend", "a negative exponent");
    refused("\"0.8\"", "drawn_beside", "a string");
    refused("null", "scale", "a null");
    if (g_failures == 0) std::printf("tree constants: ok\n");
    return g_failures != 0;
}
