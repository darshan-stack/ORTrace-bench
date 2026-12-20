#include "input_gen.hpp"

#include <cstddef>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace ortrace {

namespace {

size_t compute_element_count(const std::vector<int64_t>& shape, const std::string& name) {
    size_t count = 1;
    for (int64_t d : shape) {
        if (d <= 0) {
            throw std::invalid_argument("Resolved shape for input '" + name +
                                        "' contains non-positive dimension.");
        }
        const size_t dim = static_cast<size_t>(d);
        if (count > std::numeric_limits<size_t>::max() / dim) {
            throw std::overflow_error("Tensor element count overflows size_t for input '" + name +
                                      "'.");
        }
        count *= dim;
    }
    return count;
}

uint16_t float_to_fp16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

uint16_t float_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

template <typename T, typename FillFn>
void fill_typed_buffer(std::vector<uint8_t>& storage, size_t count, FillFn&& fill) {
    storage.resize(count * sizeof(T));
    auto* ptr = reinterpret_cast<T*>(storage.data());
    for (size_t i = 0; i < count; ++i) {
        ptr[i] = fill();
    }
}

Ort::Value create_tensor_value(const Ort::MemoryInfo& memory_info,
                               ONNXTensorElementDataType elem_type,
                               const std::vector<int64_t>& shape,
                               size_t elem_count,
                               std::vector<uint8_t>& storage,
                               std::mt19937_64& rng,
                               const std::string& input_name) {
    switch (elem_type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: {
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            fill_typed_buffer<float>(storage, elem_count, [&]() { return dist(rng); });
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: {
            std::uniform_real_distribution<double> dist(-1.0, 1.0);
            fill_typed_buffer<double>(storage, elem_count, [&]() { return dist(rng); });
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: {
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            fill_typed_buffer<uint16_t>(storage, elem_count,
                                        [&]() { return float_to_fp16(dist(rng)); });
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: {
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            fill_typed_buffer<uint16_t>(storage, elem_count,
                                        [&]() { return float_to_bf16(dist(rng)); });
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: {
            std::uniform_int_distribution<int64_t> dist(0, 100);
            fill_typed_buffer<int64_t>(storage, elem_count, [&]() { return dist(rng); });
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: {
            std::uniform_int_distribution<int32_t> dist(0, 100);
            fill_typed_buffer<int32_t>(storage, elem_count, [&]() { return dist(rng); });
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: {
            std::uniform_int_distribution<int> dist(-32, 32);
            fill_typed_buffer<int16_t>(storage, elem_count,
                                       [&]() { return static_cast<int16_t>(dist(rng)); });
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: {
            std::uniform_int_distribution<int> dist(-32, 32);
            fill_typed_buffer<int8_t>(storage, elem_count,
                                      [&]() { return static_cast<int8_t>(dist(rng)); });
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: {
            std::uniform_int_distribution<int> dist(0, 255);
            fill_typed_buffer<uint8_t>(storage, elem_count,
                                       [&]() { return static_cast<uint8_t>(dist(rng)); });
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: {
            std::uniform_int_distribution<int> dist(0, 255);
            fill_typed_buffer<uint16_t>(storage, elem_count,
                                        [&]() { return static_cast<uint16_t>(dist(rng)); });
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: {
            std::uniform_int_distribution<uint32_t> dist(0, 255);
            fill_typed_buffer<uint32_t>(storage, elem_count, [&]() { return dist(rng); });
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: {
            std::uniform_int_distribution<uint64_t> dist(0, 255);
            fill_typed_buffer<uint64_t>(storage, elem_count, [&]() { return dist(rng); });
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: {
            std::uniform_int_distribution<int> dist(0, 1);
            fill_typed_buffer<uint8_t>(storage, elem_count,
                                       [&]() { return static_cast<uint8_t>(dist(rng)); });
            break;
        }
        default:
            throw std::runtime_error("Unsupported input tensor element type '" +
                                     element_type_to_string(elem_type) + "' for input '" +
                                     input_name + "'.");
    }

    return Ort::Value::CreateTensor(memory_info,
                                    storage.data(),
                                    storage.size(),
                                    shape.data(),
                                    shape.size(),
                                    elem_type);
}

}  // namespace

std::string element_type_to_string(ONNXTensorElementDataType type) {
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED:
            return "undefined";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
            return "float32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
            return "uint8";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
            return "int8";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
            return "uint16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
            return "int16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
            return "int32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
            return "int64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING:
            return "string";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
            return "bool";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
            return "float16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
            return "float64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
            return "uint32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
            return "uint64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
            return "bfloat16";
        default:
            return "unknown(" + std::to_string(static_cast<int>(type)) + ")";
    }
}

std::vector<int64_t> resolve_input_shape(
    const std::string& input_name,
    const std::vector<int64_t>& raw_shape,
    const std::vector<std::string>& symbolic_dims,
    const std::map<std::string, int64_t>& dynamic_dims,
    const std::map<std::string, std::vector<int64_t>>& input_shapes) {
    auto override_it = input_shapes.find(input_name);
    if (override_it != input_shapes.end()) {
        if (!raw_shape.empty() && override_it->second.size() != raw_shape.size()) {
            std::ostringstream oss;
            oss << "Rank mismatch for --input-shape '" << input_name << "': model expects "
                << raw_shape.size() << " dims, got " << override_it->second.size() << ".";
            throw std::invalid_argument(oss.str());
        }
        return override_it->second;
    }

    std::vector<int64_t> resolved = raw_shape;
    for (size_t d = 0; d < resolved.size(); ++d) {
        if (resolved[d] > 0) {
            continue;
        }
        const std::string sym = d < symbolic_dims.size() ? symbolic_dims[d] : "";
        if (!sym.empty()) {
            auto dim_it = dynamic_dims.find(sym);
            if (dim_it != dynamic_dims.end()) {
                resolved[d] = dim_it->second;
                continue;
            }
        }
        std::ostringstream oss;
        oss << "Input '" << input_name << "' has unresolved dynamic dimension at axis " << d;
        if (!sym.empty()) {
            oss << " (symbolic name: '" << sym << "'). Specify --dim " << sym
                << "=<size> or --input-shape " << input_name << ":<d0,d1,...>.";
        } else {
            oss << ". Specify --input-shape " << input_name << ":<d0,d1,...>.";
        }
        throw std::invalid_argument(oss.str());
    }
    return resolved;
}

std::vector<GeneratedInput> generate_model_inputs(
    const Ort::Session& session,
    const Ort::MemoryInfo& memory_info,
    const std::map<std::string, int64_t>& dynamic_dims,
    const std::map<std::string, std::vector<int64_t>>& input_shapes,
    uint64_t seed) {
    Ort::AllocatorWithDefaultOptions allocator;
    const size_t input_count = session.GetInputCount();
    std::vector<GeneratedInput> inputs;
    inputs.reserve(input_count);

    std::mt19937_64 rng(seed);

    for (size_t i = 0; i < input_count; ++i) {
        auto name_alloc = session.GetInputNameAllocated(i, allocator);
        const std::string name = name_alloc.get();

        Ort::TypeInfo type_info = session.GetInputTypeInfo(i);
        if (type_info.GetONNXType() != ONNX_TYPE_TENSOR) {
            throw std::runtime_error("Non-tensor input '" + name + "' is not supported in Milestone 1.");
        }

        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        const ONNXTensorElementDataType elem_type = tensor_info.GetElementType();
        const std::vector<int64_t> raw_shape = tensor_info.GetShape();
        std::vector<const char*> raw_sym_dims(raw_shape.size(), nullptr);
        if (!raw_sym_dims.empty()) {
            tensor_info.GetSymbolicDimensions(raw_sym_dims.data(), raw_sym_dims.size());
        }
        std::vector<std::string> sym_dims;
        sym_dims.reserve(raw_sym_dims.size());
        for (const char* s : raw_sym_dims) {
            sym_dims.emplace_back(s ? s : "");
        }

        const std::vector<int64_t> resolved_shape =
            resolve_input_shape(name, raw_shape, sym_dims, dynamic_dims, input_shapes);
        const size_t elem_count = compute_element_count(resolved_shape, name);

        GeneratedInput item;
        item.name = name;
        item.dtype = element_type_to_string(elem_type);
        item.shape = resolved_shape;
        item.tensor = create_tensor_value(
            memory_info, elem_type, item.shape, elem_count, item.storage, rng, name);
        inputs.push_back(std::move(item));
    }

    return inputs;
}

}  // namespace ortrace
