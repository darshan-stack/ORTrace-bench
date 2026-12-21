#include "trace_parser.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace ortrace {

namespace {

std::string string_from_args(const nlohmann::json& args, const std::string& key,
                             const std::string& fallback) {
    if (args.contains(key) && args[key].is_string()) {
        return args[key].get<std::string>();
    }
    return fallback;
}

bool is_memcpy_event(const std::string& name, const std::string& cat) {
    const std::string n = name;
    const std::string c = cat;
    return n.find("memcpy") != std::string::npos ||
           n.find("Memcpy") != std::string::npos ||
           c.find("memcpy") != std::string::npos;
}

}  // namespace

std::vector<TimelineEvent> parse_ort_trace(const std::string& trace_path) {
    std::ifstream in(trace_path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open ORT trace file: " + trace_path);
    }

    nlohmann::json doc;
    in >> doc;

    std::vector<TimelineEvent> events;
    // ORT <= 1.20 wraps events in {"traceEvents": [...]}; ORT 1.32 writes a
    // top-level array of events.
    const nlohmann::json* trace_events = nullptr;
    if (doc.is_array()) {
        trace_events = &doc;
    } else if (doc.contains("traceEvents") && doc["traceEvents"].is_array()) {
        trace_events = &doc["traceEvents"];
    } else {
        return events;
    }

    for (const auto& ev : *trace_events) {
        if (!ev.contains("ph") || !ev["ph"].is_string()) {
            continue;
        }
        if (ev["ph"].get<std::string>() != "X") {
            continue;  // only complete events
        }

        TimelineEvent te;
        te.op_name = ev.contains("name") && ev["name"].is_string()
                         ? ev["name"].get<std::string>()
                         : "";
        te.op_type = string_from_args(ev.value("args", nlohmann::json::object()),
                                      "op_type", "unknown");
        te.ep = string_from_args(ev.value("args", nlohmann::json::object()),
                                 "execution_provider", "CPU");
        te.start_us = ev.contains("ts") && ev["ts"].is_number()
                          ? ev["ts"].get<double>()
                          : 0.0;
        te.duration_us = ev.contains("dur") && ev["dur"].is_number()
                             ? ev["dur"].get<double>()
                             : 0.0;
        te.is_memcpy = is_memcpy_event(te.op_name,
                                       ev.contains("cat") && ev["cat"].is_string()
                                           ? ev["cat"].get<std::string>()
                                           : "");
        te.precision = "unknown";

        events.push_back(std::move(te));
    }

    std::sort(events.begin(), events.end(),
              [](const TimelineEvent& a, const TimelineEvent& b) {
                  return a.start_us < b.start_us;
              });
    return events;
}

std::optional<std::string> find_latest_profile_file(
    const std::string& dir, const std::string& prefix) {
    std::filesystem::path dir_path(dir.empty() ? "." : dir);
    if (!std::filesystem::exists(dir_path) || !std::filesystem::is_directory(dir_path)) {
        return std::nullopt;
    }

    std::optional<std::filesystem::file_time_type> best_time;
    std::optional<std::string> best_path;

    for (const auto& entry : std::filesystem::directory_iterator(dir_path)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::string name = entry.path().filename().string();
        if (name.rfind(prefix, 0) != 0 || name.size() < 5 ||
            name.compare(name.size() - 5, 5, ".json") != 0) {
            continue;
        }
        const auto ft = entry.last_write_time();
        if (!best_time || ft > *best_time) {
            best_time = ft;
            best_path = entry.path().string();
        }
    }
    return best_path;
}

}  // namespace ortrace
