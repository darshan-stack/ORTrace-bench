#include "cli.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>

namespace ortrace {

namespace {

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string to_upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return s;
}

int parse_non_negative_int(const std::string& value, const std::string& flag) {
    size_t idx = 0;
    int parsed = 0;
    try {
        parsed = std::stoi(value, &idx);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid integer for " + flag + ": " + value);
    }
    if (idx != value.size() || parsed < 0) {
        throw std::invalid_argument(flag + " must be a non-negative integer, got: " + value);
    }
    return parsed;
}

int64_t parse_positive_int64(const std::string& value, const std::string& context) {
    size_t idx = 0;
    int64_t parsed = 0;
    try {
        parsed = std::stoll(value, &idx);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid integer in " + context + ": " + value);
    }
    if (idx != value.size() || parsed <= 0) {
        throw std::invalid_argument(context + " must be a positive integer, got: " + value);
    }
    return parsed;
}

uint64_t parse_uint64(const std::string& value, const std::string& flag) {
    if (!value.empty() && value.front() == '-') {
        throw std::invalid_argument(flag + " must be a non-negative integer, got: " + value);
    }
    size_t idx = 0;
    uint64_t parsed = 0;
    try {
        parsed = std::stoull(value, &idx);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid unsigned integer for " + flag + ": " + value);
    }
    if (idx != value.size()) {
        throw std::invalid_argument(flag + " must be an unsigned integer, got: " + value);
    }
    return parsed;
}

std::string require_arg(int argc, char** argv, int& i, const std::string& flag) {
    if (i + 1 >= argc) {
        throw std::invalid_argument("Missing value for argument: " + flag);
    }
    return std::string(argv[++i]);
}

}  // namespace

std::string to_string(ExecutionProvider ep) {
    switch (ep) {
        case ExecutionProvider::Cpu:
            return "cpu";
        case ExecutionProvider::Cuda:
            return "cuda";
        case ExecutionProvider::TensorRt:
            return "tensorrt";
        case ExecutionProvider::OpenVino:
            return "openvino";
    }
    throw std::invalid_argument("Unknown ExecutionProvider.");
}

ExecutionProvider parse_execution_provider(const std::string& value) {
    const std::string lower = to_lower(value);
    if (lower == "cpu") return ExecutionProvider::Cpu;
    if (lower == "cuda") return ExecutionProvider::Cuda;
    if (lower == "tensorrt") return ExecutionProvider::TensorRt;
    if (lower == "openvino") return ExecutionProvider::OpenVino;
    throw std::invalid_argument(
        "Unsupported --ep value '" + value + "'. Expected one of: cpu, cuda, tensorrt, openvino.");
}

std::string to_string(GraphOptLevel level) {
    switch (level) {
        case GraphOptLevel::DisableAll:
            return "ORT_DISABLE_ALL";
        case GraphOptLevel::EnableBasic:
            return "ORT_ENABLE_BASIC";
        case GraphOptLevel::EnableExtended:
            return "ORT_ENABLE_EXTENDED";
        case GraphOptLevel::EnableAll:
            return "ORT_ENABLE_ALL";
    }
    throw std::invalid_argument("Unknown GraphOptLevel.");
}

GraphOptLevel parse_graph_opt_level(const std::string& value) {
    const std::string upper = to_upper(value);
    if (upper == "ORT_DISABLE_ALL" || upper == "DISABLE" || upper == "NONE") {
        return GraphOptLevel::DisableAll;
    }
    if (upper == "ORT_ENABLE_BASIC" || upper == "BASIC") {
        return GraphOptLevel::EnableBasic;
    }
    if (upper == "ORT_ENABLE_EXTENDED" || upper == "EXTENDED") {
        return GraphOptLevel::EnableExtended;
    }
    if (upper == "ORT_ENABLE_ALL" || upper == "ALL") {
        return GraphOptLevel::EnableAll;
    }
    throw std::invalid_argument(
        "Unsupported --opt-level value '" + value +
        "'. Expected: disable|basic|extended|all (or ORT_DISABLE_ALL|ORT_ENABLE_BASIC|ORT_ENABLE_EXTENDED|ORT_ENABLE_ALL).");
}

std::pair<std::string, int64_t> parse_dim_override(const std::string& spec) {
    const auto eq = spec.find('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
        throw std::invalid_argument(
            "Invalid --dim format '" + spec + "'. Expected name=value (positive integer).");
    }
    const std::string name = spec.substr(0, eq);
    const int64_t value = parse_positive_int64(spec.substr(eq + 1), "--dim " + name);
    return {name, value};
}

std::pair<std::string, std::vector<int64_t>> parse_input_shape_override(const std::string& spec) {
    const auto colon = spec.find(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size()) {
        throw std::invalid_argument(
            "Invalid --input-shape format '" + spec + "'. Expected input_name:d0,d1,...");
    }
    const std::string name = spec.substr(0, colon);
    const std::string dims_str = spec.substr(colon + 1);

    std::vector<int64_t> dims;
    std::stringstream ss(dims_str);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) {
            throw std::invalid_argument("Empty dimension in --input-shape '" + spec + "'.");
        }
        dims.push_back(parse_positive_int64(token, "--input-shape " + name));
    }
    if (dims.empty()) {
        throw std::invalid_argument("No dimensions provided in --input-shape '" + spec + "'.");
    }
    return {name, dims};
}

std::string format_usage(const char* argv0) {
    std::ostringstream oss;
    oss << "Usage: " << (argv0 ? argv0 : "ortrace_bench") << " --model <onnx> [options]\n"
        << "\nOptions:\n"
        << "  --model <path>             Path to the ONNX model file (required)\n"
        << "  --ep <name>                Execution provider: cpu|cuda|tensorrt|openvino (default: cpu)\n"
        << "  --threads <N>              Intra-op thread count (0 = ORT default, default: 0)\n"
        << "  --inter-threads <N>        Inter-op thread count (0 = ORT default, default: 0)\n"
        << "  --opt-level <level>        Graph opt level: disable|basic|extended|all\n"
        << "                             (default: ORT_ENABLE_ALL)\n"
        << "  --warmup <N>               Number of warmup runs excluded from stats (default: 20)\n"
        << "  --runs <N>                 Number of timed runs (default: 100)\n"
        << "  --export <path>            Output JSON report path (default: report.json)\n"
        << "  --allow-fallback           Fall back to CPU if requested EP is unavailable\n"
        << "  --profile                  Enable ONNX Runtime profiling (Chrome trace JSON)\n"
        << "  --profile [path]           Profile output path prefix (default: ./ortrace_profile)\n"
        << "  --dim <name=value>         Override a symbolic dynamic dimension (repeatable)\n"
        << "  --input-shape <name:dims>  Override full shape for an input, e.g. x:1,3,224,224 (repeatable)\n"
        << "  --seed <uint64>            RNG seed for synthetic input generation (default: 42)\n"
        << "  -h, --help                 Show this help message\n";
    return oss.str();
}

CliOptions parse_cli(int argc, char** argv) {
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            opts.show_help = true;
            return opts;
        } else if (arg == "--model") {
            opts.model_path = require_arg(argc, argv, i, arg);
        } else if (arg == "--ep") {
            opts.ep = parse_execution_provider(require_arg(argc, argv, i, arg));
        } else if (arg == "--threads") {
            opts.threads = parse_non_negative_int(require_arg(argc, argv, i, arg), arg);
        } else if (arg == "--inter-threads") {
            opts.inter_threads = parse_non_negative_int(require_arg(argc, argv, i, arg), arg);
        } else if (arg == "--opt-level") {
            opts.opt_level = parse_graph_opt_level(require_arg(argc, argv, i, arg));
        } else if (arg == "--warmup") {
            opts.warmup = parse_non_negative_int(require_arg(argc, argv, i, arg), arg);
        } else if (arg == "--runs") {
            opts.runs = parse_non_negative_int(require_arg(argc, argv, i, arg), arg);
            if (opts.runs < 1) {
                throw std::invalid_argument("--runs must be >= 1.");
            }
        } else if (arg == "--export") {
            opts.export_path = require_arg(argc, argv, i, arg);
        } else if (arg == "--allow-fallback") {
            opts.allow_fallback = true;
        } else if (arg == "--profile") {
            opts.profile = true;
            // Optional next arg is the profile output path prefix.
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                opts.profile_path = std::string(argv[++i]);
            }
        } else if (arg == "--dim") {
            const auto kv = parse_dim_override(require_arg(argc, argv, i, arg));
            opts.dynamic_dims[kv.first] = kv.second;
        } else if (arg == "--input-shape") {
            const auto kv = parse_input_shape_override(require_arg(argc, argv, i, arg));
            opts.input_shapes[kv.first] = kv.second;
        } else if (arg == "--seed") {
            opts.seed = parse_uint64(require_arg(argc, argv, i, arg), arg);
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }

    if (opts.model_path.empty()) {
        throw std::invalid_argument("Missing required argument: --model <onnx>");
    }
    if (opts.export_path.empty()) {
        throw std::invalid_argument("--export path must not be empty.");
    }
    return opts;
}

}  // namespace ortrace
