#pragma once

#include "cli.hpp"
#include "report.hpp"

namespace ortrace {

// Maps a CLI ExecutionProvider to its ONNX Runtime provider name string.
const char* ep_to_ort_provider_name(ExecutionProvider ep);

// Runs model loading, EP configuration (with strict failure or explicit fallback),
// metadata-driven input generation, warmup (excluded), and timed runs.
ReportData run_benchmark(const CliOptions& opts);

}  // namespace ortrace
