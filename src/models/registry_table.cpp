// src/models/registry_table.cpp - the one list of the supported models: name, architecture and shape fingerprint (see
// basalt/program/model_registry.hpp for what matches against it). This build serves Muse Glimmer alone.
#include "basalt/models/builtin.hpp"
#include "basalt/program/model_registry.hpp"

#include <cstddef>

namespace basalt::models {

namespace {

using program::ModelShape;

// registry:begin
// One entry per supported model: the shape is the release's, as its adapter and loader check it.
const ModelShape kShapes[] = {
    {"Muse-Glimmer-1.5-30B", "museglimmer", "museglimmer", 52, 6656, 0, "", nullptr},
};
// registry:end

}  // namespace

void register_model_table() { program::register_model_shapes(kShapes, sizeof(kShapes) / sizeof(kShapes[0])); }

}  // namespace basalt::models
