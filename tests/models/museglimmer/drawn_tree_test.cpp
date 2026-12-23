// tests/models/museglimmer/drawn_tree_test.cpp - the draft tree with drawn leaves (CPU only): its shape, and that the
// sampler's rule over it (sampler_tail.cuh's drawn_pick, repeated here) gives a row the model's distribution, whatever the
// drafter's chances are.
#include "models/museglimmer/drawn_tree.hpp"

#include "basalt/kernels/logprobs.hpp"

#include <cstdio>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace bk = basalt::kernels;

int main() {
    constexpr int kTop = 16, kDepth = 15, kStride = bk::kLogprobStride, kDraws = 100000;
    int fails = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) std::printf("drawn_tree_test: FAIL %s\n", what), ++fails;
    };
    std::mt19937_64 gen(7);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    int drawn = 0, mixed = 0;
    for (int round = 0; round < 12; ++round) {
        std::vector<float> lp((size_t) kDepth * kStride), pairs((size_t) kDepth * kTop * kTop);
        for (int d = 0; d < kDepth; ++d)
            for (int k = 0; k < kTop; ++k) {
                const int32_t id = 1000 * (d + 1) + k;
                std::memcpy(&lp[(size_t) d * kStride + 2 + 2 * k], &id, 4);
            }
        for (float& e : pairs) e = 1.2f * gauss(gen);
        if (round % 3 == 0) pairs[5] = -INFINITY;   // a hole
        // the root's true chances: two tokens outside the candidates, then the candidates, some of them never
        std::vector<int32_t> ids{1, 2};
        std::vector<double> p{0.4 * uni(gen), 0.2 * uni(gen)};
        for (int k = 0; k < kTop; ++k) ids.push_back(1000 + k), p.push_back(uni(gen) < 0.3 ? 0.0 : std::exp(1.5 * gauss(gen)));
        double z = 0.0;
        for (const double v : p) z += v;
        for (double& v : p) v /= z;
        std::vector<double> seen(p.size(), 0.0);
        double kept = 0.0, want = 0.0;
        for (int n = 0; n < kDraws; ++n) {
            bk::DraftTree t;
            mg::DrawnRows rows;
            mg::drawn_tree(lp.data(), kStride, pairs.data(), 0.6f, kTop, kDepth, round % 2 ? 24 : 5, 42, 1.0f, 99, n, t, rows);
            if (n == 0) {
                check(t.n_nodes == (round % 2 ? 24 : 5) && t.tokens[0] == 42 && t.parent[0] == -1, "the root and the size");
                for (int a = 1; a < t.n_nodes; ++a) {
                    check(t.parent[a] >= 0 && t.parent[a] < a && t.depth[a] == t.depth[t.parent[a]] + 1 && t.depth[a] <= kDepth, "a node's parent");
                    check(t.tokens[a] / 1000 == t.depth[a], "a node's token is a candidate of its depth");
                    for (int b = 1; b < a; ++b) check(t.parent[a] != t.parent[b] || t.tokens[a] != t.tokens[b], "a row's children differ");
                }
                for (int a = 0; a < t.n_nodes; ++a) {
                    if (rows.node[a] < 0) continue;
                    ++drawn;
                    check(rows.node[a] > 1, "the first draft is not drawn");
                    double s = 0.0;
                    for (int k = 0; k < kTop; ++k) s += rows.p[a][k];
                    check(std::fabs(s - 1.0) < 1e-5, "a proposal sums to 1");
                    check(t.parent[rows.node[a]] == a && t.tokens[rows.node[a]] == rows.draft[a], "a drawn leaf is its row's child");
                    for (int b = 1; b < t.n_nodes; ++b) {
                        check(t.parent[b] != rows.node[a], "a drawn node is a leaf");
                        if (t.parent[b] != a || b == rows.node[a]) continue;
                        ++mixed;
                        for (int k = 0; k < kTop; ++k) check(rows.ids[a][k] != t.tokens[b], "a proposal leaves the other children out");
                    }
                }
            }
            // the sampler's rule at the root
            const auto q_of = [&](int32_t v) {
                for (int k = 0; k < kTop; ++k)
                    if (rows.ids[0][k] == v) return (double) rows.p[0][k];
                return 0.0;
            };
            size_t pick = ids.size();
            double pd = 0.0;
            for (size_t i = 0; i < ids.size(); ++i)
                if (ids[i] == rows.draft[0]) pd = p[i], pick = i;
            const double qd = q_of(rows.draft[0]);
            if (!(qd > 0.0 && uni(gen) * qd < pd)) {
                double mass = 0.0, cum = 0.0;
                for (size_t i = 0; i < ids.size(); ++i) mass += std::max(p[i] - q_of(ids[i]), 0.0);
                const double u = uni(gen) * mass;
                for (size_t i = 0; i < ids.size(); ++i) {
                    const double r = std::max(p[i] - q_of(ids[i]), 0.0);
                    if (r <= 0.0) continue;
                    pick = i, cum += r;
                    if (u < cum) break;
                }
            }
            seen[pick] += 1.0;
            for (int b = 1; b < t.n_nodes; ++b) kept += t.parent[b] == 0 && t.tokens[b] == ids[pick];
            for (size_t i = 0; i < ids.size(); ++i) {   // the fixed children's p, and min(p, q) of the rest
                bool fixed = false;
                for (int b = 1; b < t.n_nodes; ++b) fixed |= t.parent[b] == 0 && b != rows.node[0] && t.tokens[b] == ids[i];
                want += fixed ? p[i] : std::min(p[i], q_of(ids[i]));
            }
        }
        for (size_t i = 0; i < p.size(); ++i)
            check(std::fabs(seen[i] / kDraws - p[i]) < 5.0 * std::sqrt(p[i] * (1.0 - p[i]) / kDraws) + 1e-9, "a row draws the model's distribution");
        check(std::fabs(kept - want) < 5.0 * std::sqrt(0.25 * kDraws), "the kept share is the fixed children's p plus min(p, q)");
    }
    check(drawn > 0 && mixed > 0, "the trees have drawn leaves, some beside other children");
    if (!fails) std::printf("drawn_tree_test: ok (%d drawn leaves, %d beside fixed children)\n", drawn, mixed);
    return fails != 0;
}
