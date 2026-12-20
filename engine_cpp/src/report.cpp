#include "report.hpp"

#include <ctime>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace ortrace {

std::string current_utc_timestamp_iso8601() {
    const std::time_t now = std::time(nullptr);
    std::tm utc_tm{};
#if defined(_WIN32)
    if (gmtime_s(&utc_tm, &now) != 0) {
        throw std::runtime_error("Failed to convert current time to UTC.");
    }
#else
    if (gmtime_r(&now, &utc_tm) == nullptr) {
        throw std::runtime_error("Failed to convert current time to UTC.");
    }
#endif
    char buffer[32];
    if (std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &utc_tm) == 0) {
        throw std::runtime_error("Failed to format UTC timestamp.");
    }
    return std::string(buffer);
}

static nlohmann::json serialize_tensor_list(const std::vector<TensorInfoRecord>& tensors) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& t : tensors) {
        arr.push_back({
            {"name", t.name},
            {"dtype", t.dtype},
            {"shape", t.shape},
        });
    }
    return arr;
}

nlohmann::json serialize_report(const ReportData& report) {
    nlohmann::json j;
    j["schema_version"] = report.schema_version;
    j["timestamp_utc"] = report.timestamp_utc;

    j["model"] = {
        {"path", report.model.path},
        {"name", report.model.name},
        {"inputs", serialize_tensor_list(report.model.inputs)},
        {"outputs", serialize_tensor_list(report.model.outputs)},
    };

    nlohmann::json fallback_reason_json = nullptr;
    if (report.runtime.fallback_reason.has_value()) {
        fallback_reason_json = *report.runtime.fallback_reason;
    }

    j["runtime"] = {
        {"ort_version", report.runtime.ort_version},
        {"requested_ep", report.runtime.requested_ep},
        {"actual_ep", report.runtime.actual_ep},
        {"allow_fallback", report.runtime.allow_fallback},
        {"fallback_occurred", report.runtime.fallback_occurred},
        {"fallback_reason", fallback_reason_json},
        {"graph_optimization_level", report.runtime.graph_optimization_level},
        {"intra_op_threads", report.runtime.intra_op_threads},
        {"inter_op_threads", report.runtime.inter_op_threads},
        {"available_eps", report.runtime.available_eps},
    };

    j["benchmark"] = {
        {"warmup_runs", report.benchmark.warmup_runs},
        {"timed_runs", report.benchmark.timed_runs},
        {"latency_ms", {
            {"method", "nearest-rank"},
            {"unit", "ms"},
            {"count", report.benchmark.latency_ms.count},
            {"min", report.benchmark.latency_ms.min_ms},
            {"max", report.benchmark.latency_ms.max_ms},
            {"mean", report.benchmark.latency_ms.mean_ms},
            {"stddev", report.benchmark.latency_ms.stddev_ms},
            {"p50", report.benchmark.latency_ms.p50_ms},
            {"p95", report.benchmark.latency_ms.p95_ms},
            {"p99", report.benchmark.latency_ms.p99_ms},
        }},
        {"throughput_ips", report.benchmark.throughput_ips},
    };

    // Milestone 1: accuracy stays strictly null.
    j["accuracy"] = nullptr;

    // Timeline (Milestone 2): null when profiling was not requested.
    if (report.timeline.empty()) {
        j["timeline"] = nullptr;
    } else {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& ev : report.timeline) {
            nlohmann::json item;
            item["op_name"] = ev.op_name;
            item["op_type"] = ev.op_type;
            item["ep"] = ev.ep;
            item["start_us"] = ev.start_us;
            item["duration_us"] = ev.duration_us;
            item["is_memcpy"] = ev.is_memcpy;
            item["input_shape"] =
                ev.input_shape ? nlohmann::json(*ev.input_shape) : nlohmann::json(nullptr);
            item["output_shape"] =
                ev.output_shape ? nlohmann::json(*ev.output_shape) : nlohmann::json(nullptr);
            item["precision"] = ev.precision;
            arr.push_back(item);
        }
        j["timeline"] = arr;
    }

    // Provenance: benchmark inputs are synthetic by construction.
    if (report.provenance.has_value()) {
        nlohmann::json prov;
        prov["is_synthetic"] = report.provenance->is_synthetic;
        prov["notes"] = report.provenance->notes.value_or(nlohmann::json(nullptr));
        j["provenance"] = prov;
    } else {
        j["provenance"] = nullptr;
    }

    return j;
}

void write_report_json(const ReportData& report, const std::string& output_path) {
    const std::filesystem::path path(output_path);
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open report output file for writing: " + output_path);
    }

    const nlohmann::json json = serialize_report(report);
    out << json.dump(2) << '\n';
    if (!out.good()) {
        throw std::runtime_error("Failed to write JSON report to: " + output_path);
    }
}

}  // namespace ortrace
