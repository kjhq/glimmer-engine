// include/basalt/core/diag.hpp - the engine's diagnostic switches, set from the command line before any work starts.
#pragma once

#include <string>

namespace basalt::core {

struct Diag {
    bool decode_timing = false;   ///< --decode-timing: the per-request decode timing line
    bool gap_warnings = false;      ///< --gap-warnings[=N|all]: a warning line per decode gap over N ms (50), rate-limited; all: no per-slot limit
    double gap_warnings_bar_ms = 50;
    bool gap_warnings_all = false;
    double trace_ring_s = 0;   ///< --trace-ring SECONDS (0-60): > 0 runs the flight recorder, dumping on request
    std::string trace_dir;     ///< --trace-dir DIR: where the dumps go (default: basalt-traces)
    double trace_gap_ms = 0;   ///< --trace-gap-ms MS: a decode gap of MS or more dumps the flight recorder (at most once a minute)
    std::string draft_log;     ///< --draft-log FILE: one line per verify window (width, accepted, ms)
};

inline Diag& diagnostics() {
    static Diag d;
    return d;
}

}  // namespace basalt::core
