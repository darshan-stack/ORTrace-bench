#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "stats.hpp"

namespace ortrace {

struct TensorInfoRecord {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
};

struct ModelReport {
    std::string path;
    std::string name;
    std::vector<TensorInfoRecord> inputs;
    std::vector<TensorInfoRecord> outputs;
};

struct RuntimeReport {
    std::string ort_version;
    std::string requested_ep;
    std::string actual_ep;
    bool allow_fallback = false;
    bool fallback_occurred = false;
    std::optional<std::string> fallback_reason;
    std::string graph_optimization_level = "ORT_ENABLE_ALL";
    int intra_op_threads = 0;
    int inter_op_threads = 0;
    std::vector<std::string> available_eps;
};

struct BenchmarkReport {
    int warmup_runs = 0;
    int timed_runs = 0;
    LatencyStats latency_ms;
    double throughput_ips = 0.0;
};

struct TimelineEvent {
    std::string op_name;
    std::string op_type;
    std::string ep;
    double start_us = 0.0;
    double duration_us = 0.0;
    bool is_memcpy = false;
    std::optional<std::vector<int64_t>> input_shape;
    std::optional<std::vector<int64_t>> output_shape;
    std::string precision = "unknown";
};

struct ProvenanceReport {
    bool is_synthetic = true;  // bench inputs are generated from metadata
    std::optional<std::string> notes;
};

struct ReportData {
    std::string schema_version = "1.0.0";
    std::string timestamp_utc;
    ModelReport model;
    RuntimeReport runtime;
    BenchmarkReport benchmark;
    std::vector<TimelineEvent> timeline;
    std::optional<ProvenanceReport> provenance;
};

// Returns current UTC timestamp in ISO-8601 format: YYYY-MM-DDTHH:MM:SSZ.
std::string current_utc_timestamp_iso8601();

// Serializes ReportData to a JSON object conforming to schema/report.schema.json.
// Milestone 1 always writes "accuracy": null.
nlohmann::json serialize_report(const ReportData& report);

// Writes serialized report JSON to `output_path`, creating parent directories if needed.
void write_report_json(const ReportData& report, const std::string& output_path);

}  // namespace ortrace
