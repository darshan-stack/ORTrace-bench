#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ortrace {

enum class ExecutionProvider {
    Cpu,
    Cuda,
    TensorRt,
    OpenVino,
};

enum class GraphOptLevel {
    DisableAll,
    EnableBasic,
    EnableExtended,
    EnableAll,
};

struct CliOptions {
    std::string model_path;
    ExecutionProvider ep = ExecutionProvider::Cpu;
    int threads = 0;        // 0 = ORT default
    int inter_threads = 0;  // 0 = ORT default
    GraphOptLevel opt_level = GraphOptLevel::EnableAll;
    int warmup = 20;
    int runs = 100;
    std::string export_path = "report.json";
    bool allow_fallback = false;
    bool profile = false;
    std::string profile_path;
    uint64_t seed = 42;
    std::map<std::string, int64_t> dynamic_dims;                    // --dim name=value
    std::map<std::string, std::vector<int64_t>> input_shapes;       // --input-shape name:d0,d1,...
    bool show_help = false;
};

std::string to_string(ExecutionProvider ep);
ExecutionProvider parse_execution_provider(const std::string& value);

std::string to_string(GraphOptLevel level);
GraphOptLevel parse_graph_opt_level(const std::string& value);

// Parses "name=positive_int".
std::pair<std::string, int64_t> parse_dim_override(const std::string& spec);

// Parses "input_name:d0,d1,..." where each d_i is a positive integer.
std::pair<std::string, std::vector<int64_t>> parse_input_shape_override(const std::string& spec);

CliOptions parse_cli(int argc, char** argv);
std::string format_usage(const char* argv0);

}  // namespace ortrace
