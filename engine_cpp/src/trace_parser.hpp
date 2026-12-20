#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "report.hpp"

namespace ortrace {

// Parses an ONNX Runtime Chrome-trace JSON file into TimelineEvent entries.
// Only complete events (ph == "X") are emitted. ORT trace does not carry
// per-node precision, so precision is always "unknown" here.
std::vector<TimelineEvent> parse_ort_trace(const std::string& trace_path);

// Returns the most recently modified file in `dir` whose name starts with
// `prefix` and ends with ".json", or std::nullopt if none exists.
std::optional<std::string> find_latest_profile_file(
    const std::string& dir, const std::string& prefix);

}  // namespace ortrace
