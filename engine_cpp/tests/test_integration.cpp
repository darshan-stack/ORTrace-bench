#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <onnxruntime_cxx_api.h>

#include "bench_runner.hpp"
#include "cli.hpp"

namespace ortrace {
namespace {

std::string fixture_path(const char* name) {
    return std::string(ORTRACE_TEST_FIXTURES_DIR) + "/" + name;
}

bool provider_available(const std::string& name) {
    for (const auto& p : Ort::GetAvailableProviders()) {
        if (p == name) return true;
    }
    return false;
}

CliOptions tiny_options(const char* model) {
    CliOptions opts;
    opts.model_path = fixture_path(model);
    opts.ep = ExecutionProvider::Cpu;
    opts.threads = 1;
    opts.warmup = 1;
    opts.runs = 2;
    return opts;
}

TEST(IntegrationTest, CpuBenchmarkProducesReport) {
    const ReportData report = run_benchmark(tiny_options("tiny_static.onnx"));
    EXPECT_EQ(report.runtime.actual_ep, "cpu");
    EXPECT_EQ(report.runtime.requested_ep, "cpu");
    EXPECT_FALSE(report.runtime.fallback_occurred);
    EXPECT_EQ(report.benchmark.timed_runs, 2);
    ASSERT_EQ(report.model.inputs.size(), 1u);
    EXPECT_EQ(report.model.inputs[0].shape, (std::vector<int64_t>{1, 3}));
}

TEST(IntegrationTest, UnavailableProviderFailsAndFallbackRequiresFlag) {
    struct Candidate {
        ExecutionProvider ep;
        const char* ort_name;
    };
    const Candidate candidates[] = {
        {ExecutionProvider::Cuda, "CUDAExecutionProvider"},
        {ExecutionProvider::TensorRt, "TensorrtExecutionProvider"},
        {ExecutionProvider::OpenVino, "OpenVINOExecutionProvider"},
    };
    const Candidate* missing = nullptr;
    for (const auto& c : candidates) {
        if (!provider_available(c.ort_name)) {
            missing = &c;
            break;
        }
    }
    if (missing == nullptr) {
        GTEST_SKIP() << "Every accelerator provider is available in this ORT build.";
    }

    CliOptions opts = tiny_options("tiny_static.onnx");
    opts.ep = missing->ep;
    opts.allow_fallback = false;

    bool threw = false;
    try {
        (void)run_benchmark(opts);
    } catch (const std::runtime_error& ex) {
        threw = true;
        const std::string msg = ex.what();
        EXPECT_NE(msg.find("unavailable"), std::string::npos) << msg;
        EXPECT_NE(msg.find("--allow-fallback"), std::string::npos) << msg;
        EXPECT_NE(msg.find("Available providers"), std::string::npos) << msg;
    }
    EXPECT_TRUE(threw) << "Unavailable provider must fail without --allow-fallback";

    opts.allow_fallback = true;
    const ReportData report = run_benchmark(opts);
    EXPECT_EQ(report.runtime.requested_ep, to_string(missing->ep));
    EXPECT_EQ(report.runtime.actual_ep, "cpu");
    EXPECT_TRUE(report.runtime.allow_fallback);
    EXPECT_TRUE(report.runtime.fallback_occurred);
    ASSERT_TRUE(report.runtime.fallback_reason.has_value());
    EXPECT_FALSE(report.runtime.fallback_reason->empty());
}

TEST(IntegrationTest, DynamicDimensionsRequireExplicitValue) {
    CliOptions opts = tiny_options("tiny_dynamic.onnx");

    bool threw = false;
    try {
        (void)run_benchmark(opts);
    } catch (const std::invalid_argument& ex) {
        threw = true;
        const std::string msg = ex.what();
        EXPECT_NE(msg.find("unresolved dynamic dimension"), std::string::npos) << msg;
        EXPECT_NE(msg.find("--dim"), std::string::npos) << msg;
        EXPECT_NE(msg.find("--input-shape"), std::string::npos) << msg;
    }
    EXPECT_TRUE(threw) << "Dynamic input must require --dim or --input-shape";

    opts.dynamic_dims["batch"] = 2;
    const ReportData by_dim = run_benchmark(opts);
    ASSERT_EQ(by_dim.model.inputs.size(), 1u);
    EXPECT_EQ(by_dim.model.inputs[0].shape, (std::vector<int64_t>{2, 3}));

    opts.dynamic_dims.clear();
    opts.input_shapes["x"] = {4, 3};
    const ReportData by_shape = run_benchmark(opts);
    ASSERT_EQ(by_shape.model.inputs.size(), 1u);
    EXPECT_EQ(by_shape.model.inputs[0].shape, (std::vector<int64_t>{4, 3}));
}

}  // namespace
}  // namespace ortrace
