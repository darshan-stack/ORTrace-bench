#pragma once

#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace ortrace {

struct GeneratedInput {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> storage;
    Ort::Value tensor{nullptr};
};

// Converts an ONNXTensorElementDataType enum value to a human-readable string.
std::string element_type_to_string(ONNXTensorElementDataType type);

// Resolves a tensor input shape using explicit --input-shape and --dim overrides.
// Throws std::invalid_argument with an actionable message if any dynamic dim remains unresolved.
std::vector<int64_t> resolve_input_shape(
    const std::string& input_name,
    const std::vector<int64_t>& raw_shape,
    const std::vector<std::string>& symbolic_dims,
    const std::map<std::string, int64_t>& dynamic_dims,
    const std::map<std::string, std::vector<int64_t>>& input_shapes);

// Builds synthetic CPU-backed Ort::Value inputs for all model inputs from session metadata.
std::vector<GeneratedInput> generate_model_inputs(
    const Ort::Session& session,
    const Ort::MemoryInfo& memory_info,
    const std::map<std::string, int64_t>& dynamic_dims,
    const std::map<std::string, std::vector<int64_t>>& input_shapes,
    uint64_t seed);

}  // namespace ortrace
