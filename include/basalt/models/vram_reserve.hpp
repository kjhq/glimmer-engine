// include/basalt/models/vram_reserve.hpp - Muse Glimmer's default `--vram-reserve-mib`.
//
// The reserve is the VRAM the main card leaves free: the late allocations (graphs, scratch, a window's buffers) that the
// memory plan does not count. A value given on the command line replaces it (program/flag_rules.hpp,
// resolve_vram_reserve), and the platform's floor raises either one. tests/models/vram_reserve_test.cpp keeps the
// `vram-reserve-mib` row of docs/configuration/index.md equal to it.
#pragma once

namespace basalt::models {

struct VramReserveDefault {
    const char* arch;        ///< the model's architecture name
    int mib;                 ///< the default on one card
    int split_card_mib;      ///< the default a card takes when the model runs over several cards
    const char* covers;      ///< what the reserve is for
};

/// The default a start with `cards` cards takes.
constexpr int default_vram_reserve_mib(const VramReserveDefault& d, int cards) { return cards > 1 ? d.split_card_mib : d.mib; }

inline constexpr VramReserveDefault kMuseglimmerReserve = {
    "museglimmer", 1024, 1024,
    "the card's spare: the graphs and scratch allocated after the plan, and the vision modules' load"};

}  // namespace basalt::models
