// tests/models/vram_reserve_test.cpp - the default --vram-reserve-mib and the docs row that states it (no GPU).
// argv[1]: docs/configuration/index.md
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"

#include <cstdio>
#include <fstream>
#include <string>

using namespace basalt::models;
using basalt::program::resolve_vram_reserve;
using How = basalt::program::VramReserve::How;

int main(int argc, char** argv) {
    int failures = 0;
    auto check = [&](bool ok, const std::string& what) {
        std::printf("%-70s %s\n", what.c_str(), ok ? "ok" : "FAIL");
        failures += !ok;
    };
    constexpr int kFloor = 128;   // the platform floor on Linux
    const VramReserveDefault& d = kMuseglimmerReserve;
    check(default_vram_reserve_mib(d, 1) == 1024, "unset, one card: 1024");
    check(default_vram_reserve_mib(d, 2) == 1024, "unset, split: 1024");
    check(resolve_vram_reserve(false, 0, d.mib, 0).mib == d.mib && resolve_vram_reserve(false, 0, d.mib, 0).how == How::Default,
          "unset resolves to the default");
    check(resolve_vram_reserve(true, 333, d.mib, 0).mib == 333, "a value given is kept");
    check(resolve_vram_reserve(false, 0, d.mib, kFloor).mib == d.mib, "the default clears the platform floor");
    check(resolve_vram_reserve(false, 0, d.mib, 256).mib == d.mib, "and the paging drivers' floor");
    check(resolve_vram_reserve(true, 64, d.mib, kFloor).mib == kFloor, "a value under the floor is raised");
    check(resolve_vram_reserve(false, 0, 0, 512 + 900).mib == 512 + 900, "unset under a higher floor takes the floor");
    check(resolve_vram_reserve(true, 0, 0, 512 + 900).how == How::Raised, "a given 0 is raised to the floor");
    check(d.covers && *d.covers, "says what the reserve covers");

    if (argc < 2) { std::printf("no docs path\n"); return 1; }
    std::ifstream f(argv[1]);
    std::string line, row;
    while (std::getline(f, line))
        if (line.rfind("| `vram-reserve-mib` |", 0) == 0) row = line;
    check(!row.empty(), "docs: the vram-reserve-mib row exists");
    check(row.find("| MiB | " + std::to_string(d.mib) + " |") != std::string::npos, "docs: the row's default is the code's");
    return failures ? 1 : 0;
}
