// src/models/museglimmer/tree_fit.hpp - the draft tree's constants: how far a drafter's stated chances are believed when
// its tree is grown. They belong to the drafter, so a pack may carry its own; they change which drafts are verified and
// never what a request can answer.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cmath>
#include <string>

namespace basalt::models::museglimmer {

/// The drawn growth's constants (drawn_tree). An edge's chance c is the softmax of the raw scores (temperature 1) times
/// `edge`; the drawn leaf's proposal the softmax times `leaf`. A row's first child counts for at least first * left^bend
/// (left: the chance not yet covered), since it can be drawn; a child beside a leaf that is drawn anyway counts `beside`
/// times its chance.
struct DrawnFit {
    float edge = 0.69f, leaf = 1.09f, first = 0.39f, bend = 0.5f, beside = 0.80f;
};

/// A drafter's constants, by default those of Meta's release.
struct TreeFit {
    /// The tree's edge scores are the selector's terms times this. The release's stated chances run high (an edge stated
    /// 0.6 is kept about a third of the time), so the softer scores spend the tree's nodes on alternatives near the root
    /// more and on long paths less, which keeps more tokens a window.
    float scale = 1.0f / (1.0f / 0.6f);
    DrawnFit drawn;
};

/// Reads a pack's own constants (meta.gguf_kv museglimmer.dflash.tree.*), each of them optional: one that is absent keeps
/// the release's. False, and the key in `bad`: a value that is no number, or outside (0, 10] (a scale) or [0, 10].
inline bool read_tree_fit(const core::Json& kv, TreeFit& fit, std::string& bad) {
    const auto read = [&](const char* name, bool scale, float& v) {
        const std::string key = std::string("museglimmer.dflash.tree.") + name;
        const core::Json* j = kv.get(key);
        if (!j) return true;
        const float x = j->is_number() ? (float) j->num() : NAN;
        if (!(x >= 0.0f && x <= 10.0f) || (scale && x == 0.0f)) {
            bad = key;
            return false;
        }
        v = x;
        return true;
    };
    return read("scale", true, fit.scale) && read("drawn_edge", true, fit.drawn.edge) && read("drawn_leaf", true, fit.drawn.leaf) &&
           read("drawn_first", false, fit.drawn.first) && read("drawn_bend", false, fit.drawn.bend) &&
           read("drawn_beside", false, fit.drawn.beside);
}

}  // namespace basalt::models::museglimmer
