// src/models/museglimmer/drawn_tree.hpp - a solo window's draft tree with drawn leaves (host only).
//
// A tree of fixed nodes keeps a row's token when it is one of the row's children. Where a row's newest child is a leaf,
// that leaf may instead be DRAWN from the drafter's chances of the candidates that are not the row's other children: the
// sampler (SamplerParams::drafts) keeps it with chance min(1, p / q) and otherwise draws the rest of p, so the row's
// token has the model's distribution exactly, its other children are kept as before, and the drawn leaf is kept with
// chance sum(min(p, q)) over the candidates left, not with one candidate's p. Only leaves are drawn: a node with
// children of its own must be the likeliest one, so that they are reached. Nor is the first draft (node 1): the engine
// picks between the drafts and a prompt lookup by it, and a window chosen by a drawn token would bend the distribution.
#pragma once

#include "basalt/kernels/dense_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace basalt::models::museglimmer {

constexpr int kDrawnTop = 16;   ///< the most candidates a drawn leaf's proposal holds

/// The drawn leaves by their row (the parent): SamplerParams' drafts, q_ids and q_p. A row without one: ids -1, p 0,
/// which draws the plain distribution.
struct DrawnRows {
    int32_t draft[32];
    int32_t ids[32][kDrawnTop];
    float p[32][kDrawnTop];
    int32_t node[32];   ///< the drawn leaf's node (host only), -1: none

    void clear(int row) {
        draft[row] = node[row] = -1;
        std::fill(ids[row], ids[row] + kDrawnTop, -1);
        std::fill(p[row], p[row] + kDrawnTop, 0.0f);
    }
};

/// The growth's constants. An edge's chance c is the softmax of the raw scores (temperature 1) times `edge`; the drawn
/// leaf's proposal the softmax times `leaf`. A row's first child counts for at least first * left^bend (left: the chance
/// not yet covered), since it can be drawn; a child beside a leaf that is drawn anyway counts `beside` times its chance.
struct DrawnFit {
    float edge = 0.69f, leaf = 1.09f, first = 0.39f, bend = 0.5f, beside = 0.80f;
};

/// Uniform in [0, 1) from (seed, pos, node): a stream apart from the sampler's own.
inline double drawn_uniform(uint64_t seed, int64_t pos, int node) {
    const auto mix = [](uint64_t z) {
        z += 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    };
    return (double) (mix(mix(mix(seed) ^ (uint64_t) pos) ^ (uint64_t) node) >> 11) * 0x1.0p-53;
}

/// Grows `n_nodes` nodes best-first below `anchor` and draws the leaves. `lp`: the candidates' rows (kernels::row_logprobs:
/// ids at 2 + 2 k), `pairs`: [depth][parent's candidate][top] edge scores that are the raw ones times `scale`
/// (candidate_tree's pairs). `soft`: the request's temperature, which the proposal follows.
inline void drawn_tree(const float* lp, int stride, const float* pairs, float scale, int top, int max_depth, int n_nodes, int32_t anchor,
                       float soft, uint64_t seed, int64_t pos, kernels::DraftTree& t, DrawnRows& rows, const DrawnFit& fit = {}) {
    top = std::min(top, kDrawnTop);
    n_nodes = std::clamp(n_nodes, 1, 32);
    float w[32][kDrawnTop];   // a node's candidates not yet its children: their chances, -1 once taken
    float path[32], left[32];
    int cand[32], kids[32] = {}, last[32];
    const auto id_of = [&](int d, int k) {
        int32_t id;
        std::memcpy(&id, lp + (size_t) d * stride + 2 + 2 * k, 4);
        return id;
    };
    const auto chances = [&](int n, float s, float* out) {   // softmax over the node's candidates, 0 for a hole
        const float* e = pairs + ((size_t) t.depth[n] * top + cand[n]) * top;
        float mx = -INFINITY, z = 0.0f;
        for (int k = 0; k < top; ++k) mx = std::max(mx, e[k]);
        for (int k = 0; k < top; ++k) z += out[k] = std::isfinite(e[k]) ? std::exp((e[k] - mx) * s) : 0.0f;
        for (int k = 0; k < top; ++k) out[k] = z > 0.0f ? out[k] / z : 0.0f;
    };
    const auto add = [&](int n, int32_t tok, int par, int k, float chance) {
        t.tokens[n] = tok, t.parent[n] = par, t.edge_p[n] = chance;
        t.depth[n] = par < 0 ? 0 : t.depth[par] + 1;
        t.mask[n] = (par < 0 ? 0u : t.mask[par]) | 1u << n;
        cand[n] = k, path[n] = par < 0 ? 1.0f : path[par] * chance, left[n] = 1.0f, last[n] = -1;
        rows.clear(n);
        if (t.depth[n] < max_depth) chances(n, fit.edge / scale, w[n]);
    };
    add(0, anchor, -1, 0, 1.0f);
    int n = 1;
    for (; n < n_nodes; ++n) {
        float best = 0.0f;
        int bi = -1, bk = -1;
        for (int a = 0; a < n; ++a) {
            if (t.depth[a] >= max_depth) continue;
            const int k = (int) (std::max_element(w[a], w[a] + top) - w[a]);
            float g = w[a][k];
            if (g <= 0.0f) continue;
            if (kids[a] == 0) g = std::max(g, fit.first * std::pow(left[a], fit.bend));
            else if (kids[last[a]] == 0) g *= fit.beside;
            if (path[a] * g > best) best = path[a] * g, bi = a, bk = k;
        }
        if (bi < 0) break;
        const float c = w[bi][bk];
        w[bi][bk] = -1.0f;
        left[bi] = std::max(left[bi] - c, 0.0f);
        ++kids[bi], last[bi] = n;
        add(n, id_of(t.depth[bi], bk), bi, bk, c);
    }
    t.n_nodes = n;
    for (int a = 0; a < n; ++a) {
        const int leaf = last[a];
        if (leaf < 2 || kids[leaf] > 0) continue;   // (none, or the first draft)
        w[a][cand[leaf]] = 0.0f;   // the leaf's own candidate is one of those left
        float q[kDrawnTop];
        chances(a, fit.leaf / (scale * std::max(soft, 0.05f)), q);
        double z = 0.0;
        for (int k = 0; k < top; ++k) z += w[a][k] >= 0.0f ? q[k] : 0.0;
        if (!(z > 0.0)) continue;
        const double u = drawn_uniform(seed, pos, a) * z;
        double cum = 0.0;
        int pick = -1;
        for (int k = 0; k < top; ++k) {
            if (w[a][k] < 0.0f || q[k] <= 0.0f) continue;
            rows.ids[a][k] = id_of(t.depth[a], k);
            rows.p[a][k] = (float) (q[k] / z);
            if (pick >= 0 && u < cum) continue;
            pick = k, cum += q[k];
        }
        t.tokens[leaf] = rows.draft[a] = rows.ids[a][pick];
        t.edge_p[leaf] = rows.p[a][pick];
        rows.node[a] = leaf;
    }
}

}  // namespace basalt::models::museglimmer
