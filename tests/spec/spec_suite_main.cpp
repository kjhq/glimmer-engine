#include "../common/suite_main.hpp"

int run_suffix_drafter_test();
int run_draft_policy_test();

int main(int argc, char** argv) {
    return basalt::test::run_suite("spec", {
        {"suffix_drafter", run_suffix_drafter_test},
        {"draft_policy", run_draft_policy_test},
    }, argc, argv);
}
