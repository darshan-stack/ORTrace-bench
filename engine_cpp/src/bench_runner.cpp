#include "bench_runner.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "input_gen.hpp"
#include "stats.hpp"
#include "trace_parser.hpp"

namespace ortrace {

namespace {

GraphOptimizationLevel to_ort_opt_level(GraphOptLevel level) {
    switch (level) {
        case GraphOptLevel::DisableAll:
            return GraphOptimizationLevel::ORT_DISABLE_ALL;
        case GraphOptLevel::EnableBasic:
            return GraphOptimizationLevel::ORT_ENABLE_BASIC;
        case GraphOptLevel::EnableExtended:
            return GraphOptimizationLevel::ORT_ENABLE_EXTENDED;
        case GraphOptLevel::EnableAll:
            return GraphOptimizationLevel::ORT_ENABLE_ALL;
    }
    return GraphOptimizationLevel::ORT_ENABLE_ALL;
}

bool contains_provider(const std::vector<std::string>& providers, const std::string& target) {
    return std::find(providers.begin(), providers.end(), target) != providers.end();
}

std::string join_strings(const std::vector<std::string>& values, const std::string& sep) {
    std::ostringstream oss;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) oss << sep;
        oss << values[i];
    }
    return oss.str();
}

struct EpConfigResult {
    ExecutionProvider actual_ep = ExecutionProvider::Cpu;
    bool fallback_occurred = false;
    std::optional<std::string> fallback_reason;
};

EpConfigResult configure_execution_provider(Ort::SessionOptions& session_options,
                                              ExecutionProvider requested_ep,
                                              bool allow_fallback,
                                              const std::vector<std::string>& available_eps) {
    EpConfigResult result;
    result.actual_ep = requested_ep;

    if (requested_ep == ExecutionProvider::Cpu) {
        return result;
    }

    const std::string provider_name = ep_to_ort_provider_name(requested_ep);
    auto handle_unavailable = [&](const std::string& reason) -> EpConfigResult {
        if (!allow_fallback) {
            std::ostringstream oss;
            oss << "Execution provider '" << to_string(requested_ep) << "' (" << provider_name
                << ") is unavailable: " << reason << ". Available providers: ["
                << join_strings(available_eps, ", ")
                << "]. Re-run with --allow-fallback to fall back to CPU.";
            throw std::runtime_error(oss.str());
        }
        std::cerr << "[WARN] " << reason << " Falling back to CPU execution provider.\n";
        result.actual_ep = ExecutionProvider::Cpu;
        result.fallback_occurred = true;
        result.fallback_reason = reason;
        return result;
    };

    if (!contains_provider(available_eps, provider_name)) {
        return handle_unavailable("Provider '" + provider_name +
                                  "' is not compiled or registered in this ONNX Runtime build.");
    }

    try {
        switch (requested_ep) {
            case ExecutionProvider::Cuda: {
                OrtCUDAProviderOptions cuda_opts{};
                session_options.AppendExecutionProvider_CUDA(cuda_opts);
                break;
            }
            case ExecutionProvider::TensorRt: {
                OrtTensorRTProviderOptions trt_opts{};
                session_options.AppendExecutionProvider_TensorRT(trt_opts);
                break;
            }
            case ExecutionProvider::OpenVino: {
                OrtOpenVINOProviderOptions ov_opts{};
                session_options.AppendExecutionProvider_OpenVINO(ov_opts);
                break;
            }
            case ExecutionProvider::Cpu:
                break;
        }
    } catch (const Ort::Exception& ex) {
        return handle_unavailable(std::string("Failed to initialize provider '") + provider_name +
                                  "': " + ex.what());
    }

    return result;
}

std::vector<TensorInfoRecord> collect_output_metadata(const Ort::Session& session,
                                                      Ort::AllocatorWithDefaultOptions& allocator,
                                                      std::vector<std::string>& output_names) {
    const size_t output_count = session.GetOutputCount();
    std::vector<TensorInfoRecord> outputs;
    outputs.reserve(output_count);
    output_names.reserve(output_count);

    for (size_t i = 0; i < output_count; ++i) {
        auto name_alloc = session.GetOutputNameAllocated(i, allocator);
        std::string name = name_alloc.get();
        output_names.push_back(name);

        TensorInfoRecord rec;
        rec.name = std::move(name);
        Ort::TypeInfo type_info = session.GetOutputTypeInfo(i);
        if (type_info.GetONNXType() == ONNX_TYPE_TENSOR) {
            auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            rec.dtype = element_type_to_string(tensor_info.GetElementType());
            rec.shape = tensor_info.GetShape();
        } else {
            rec.dtype = "non-tensor";
        }
        outputs.push_back(std::move(rec));
    }
    return outputs;
}

}  // namespace

const char* ep_to_ort_provider_name(ExecutionProvider ep) {
    switch (ep) {
        case ExecutionProvider::Cpu:
            return "CPUExecutionProvider";
        case ExecutionProvider::Cuda:
            return "CUDAExecutionProvider";
        case ExecutionProvider::TensorRt:
            return "TensorrtExecutionProvider";
        case ExecutionProvider::OpenVino:
            return "OpenVINOExecutionProvider";
    }
    throw std::invalid_argument("Unknown ExecutionProvider.");
}

ReportData run_benchmark(const CliOptions& opts) {
    const std::filesystem::path model_fs_path(opts.model_path);
    if (!std::filesystem::exists(model_fs_path)) {
        throw std::runtime_error("Model file does not exist: " + opts.model_path);
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ortrace_bench");
    const std::vector<std::string> available_eps = Ort::GetAvailableProviders();

    Ort::SessionOptions session_options;
    session_options.SetGraphOptimizationLevel(to_ort_opt_level(opts.opt_level));
    if (opts.threads > 0) {
        session_options.SetIntraOpNumThreads(opts.threads);
    }
    if (opts.inter_threads > 0) {
        session_options.SetInterOpNumThreads(opts.inter_threads);
    }

    const EpConfigResult ep_result = configure_execution_provider(
        session_options, opts.ep, opts.allow_fallback, available_eps);

    std::string profile_prefix;
    if (opts.profile) {
        profile_prefix = opts.profile_path.empty() ? "ortrace_profile" : opts.profile_path;
#if defined(_WIN32)
        session_options.EnableProfiling(
            std::wstring(profile_prefix.begin(), profile_prefix.end()).c_str());
#else
        session_options.EnableProfiling(profile_prefix.c_str());
#endif
    }

    // Run the session inside a scoped block so the ONNX Runtime session is
    // destroyed (flushing the profile file) before we scan for the trace output.
    std::vector<TimelineEvent> timeline;
    std::vector<TensorInfoRecord> report_model_inputs;
    std::vector<TensorInfoRecord> report_model_outputs;
    LatencyStats stats{};
    {
#if defined(_WIN32)
        const std::wstring model_path_ort = model_fs_path.wstring();
        Ort::Session session(env, model_path_ort.c_str(), session_options);
#else
        Ort::Session session(env, opts.model_path.c_str(), session_options);
#endif

        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<GeneratedInput> inputs = generate_model_inputs(
            session, memory_info, opts.dynamic_dims, opts.input_shapes, opts.seed);

        std::vector<const char*> input_names;
        std::vector<Ort::Value> input_tensors;
        input_names.reserve(inputs.size());
        input_tensors.reserve(inputs.size());

        std::vector<TensorInfoRecord> input_records;
        input_records.reserve(inputs.size());
        for (auto& in : inputs) {
            input_names.push_back(in.name.c_str());
            input_tensors.push_back(std::move(in.tensor));
            input_records.push_back({in.name, in.dtype, in.shape});
        }

        Ort::AllocatorWithDefaultOptions allocator;
        std::vector<std::string> output_names_owned;
        std::vector<TensorInfoRecord> output_records =
            collect_output_metadata(session, allocator, output_names_owned);
        std::vector<const char*> output_names;
        output_names.reserve(output_names_owned.size());
        for (const auto& name : output_names_owned) {
            output_names.push_back(name.c_str());
        }

        Ort::RunOptions run_options;

        // Warmup runs (excluded from latency statistics).
        for (int i = 0; i < opts.warmup; ++i) {
            auto outputs = session.Run(run_options,
                                       input_names.data(),
                                       input_tensors.data(),
                                       input_tensors.size(),
                                       output_names.data(),
                                       output_names.size());
            (void)outputs;
        }

        // Timed runs.
        std::vector<double> latencies_ms;
        latencies_ms.reserve(static_cast<size_t>(opts.runs));

        using Clock = std::chrono::steady_clock;
        for (int i = 0; i < opts.runs; ++i) {
            const auto start = Clock::now();
            auto outputs = session.Run(run_options,
                                       input_names.data(),
                                       input_tensors.data(),
                                       input_tensors.size(),
                                       output_names.data(),
                                       output_names.size());
            const auto end = Clock::now();
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(end - start).count();
            latencies_ms.push_back(elapsed_ms);

            // Capture resolved output shapes from the first timed run.
            if (i == 0 && outputs.size() == output_records.size()) {
                for (size_t o = 0; o < outputs.size(); ++o) {
                    if (outputs[o].IsTensor()) {
                        auto info = outputs[o].GetTensorTypeAndShapeInfo();
                        output_records[o].shape = info.GetShape();
                    }
                }
            }
        }

        stats = compute_latency_stats(latencies_ms);

        // Move captured data out of the scoped block.
        report_model_inputs = std::move(input_records);
        report_model_outputs = std::move(output_records);
    }  // session destroyed here -> ORT profile file flushed

    // Parse ORT profile trace if profiling was enabled.
    if (opts.profile) {
        const std::filesystem::path prefix_path(profile_prefix);
        const std::string dir = prefix_path.has_parent_path()
                                    ? prefix_path.parent_path().string()
                                    : "";
        const std::string prefix = prefix_path.filename().string();
        if (auto found = find_latest_profile_file(dir, prefix)) {
            timeline = parse_ort_trace(*found);
        }
    }

    ReportData report;
    report.schema_version = "1.0.0";
    report.timestamp_utc = current_utc_timestamp_iso8601();

    report.model.path = opts.model_path;
    report.model.name = model_fs_path.filename().string();
    report.model.inputs = std::move(report_model_inputs);
    report.model.outputs = std::move(report_model_outputs);

    report.runtime.ort_version = OrtGetApiBase()->GetVersionString();
    report.runtime.requested_ep = to_string(opts.ep);
    report.runtime.actual_ep = to_string(ep_result.actual_ep);
    report.runtime.allow_fallback = opts.allow_fallback;
    report.runtime.fallback_occurred = ep_result.fallback_occurred;
    report.runtime.fallback_reason = ep_result.fallback_reason;
    report.runtime.graph_optimization_level = to_string(opts.opt_level);
    report.runtime.intra_op_threads = opts.threads;
    report.runtime.inter_op_threads = opts.inter_threads;
    report.runtime.available_eps = available_eps;

    report.benchmark.warmup_runs = opts.warmup;
    report.benchmark.timed_runs = opts.runs;
    report.benchmark.latency_ms = stats;
    report.benchmark.throughput_ips = compute_throughput_ips(stats.mean_ms);

    report.timeline = std::move(timeline);

    // Honest provenance: inputs are RNG-generated, not real data.
    ProvenanceReport provenance;
    provenance.is_synthetic = true;
    provenance.notes =
        "Benchmark inputs generated from model input metadata with a seeded RNG; "
        "latency is real, input data is synthetic.";
    report.provenance = std::move(provenance);

    return report;
}

}  // namespace ortrace
