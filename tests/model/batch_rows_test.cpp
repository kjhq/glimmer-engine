// tests/model/batch_rows_test.cpp - the model sizes its batch windows from the slots a start runs
// (--max-running) through model::batch_window_rows, so a start of fewer slots holds fewer rows and reserves less.
#include "basalt/model/batch_rows.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cstdio>
#include <functional>
#include <string>

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// rows(slots) for slots 1..64: the shared rule's at every count, never fewer for more slots, one slot's own window at 1 and
// the model's widest window at 64
void model_rows(const char* name, const std::function<int(int)>& rows, int window, int cap) {
    bool same = true, grows = true;
    for (int n = 1; n <= 64; ++n) {
        same = same && rows(n) == basalt::model::batch_window_rows(n, window, cap);
        grows = grows && (n == 1 || rows(n) >= rows(n - 1));
    }
    check(same, std::string(name) + ": rows from model::batch_window_rows");
    check(grows, std::string(name) + ": rows never fall as --max-running rises");
    check(rows(1) == (window < cap ? window : cap) && rows(64) == cap, std::string(name) + ": one slot's window at 1, the cap at 64");
}

}  // namespace

int main() {
    using basalt::model::batch_window_rows;
    check(batch_window_rows(1, 8, 256) == 8 && batch_window_rows(8, 8, 256) == 64 && batch_window_rows(64, 8, 256) == 256,
          "the rule: slots x window, at most the cap");
    check(batch_window_rows(0, 8, 256) == 8, "no slots count as one");

    namespace mg = basalt::models::museglimmer;
    model_rows("museglimmer", [](int n) { return mg::window_rows(n); }, mg::kRows, mg::kBatchRows);

    if (failures) std::fprintf(stderr, "batch_rows_test: %d failed\n", failures);
    else std::puts("batch_rows_test: passed");
    return failures ? 1 : 0;
}
