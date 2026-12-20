#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "cli.hpp"
#include "report.hpp"

namespace ortrace {
namespace {

ReportData make_sample_report() {
    ReportData report;
    report.schema_version = "1.0.0";
    report.timestamp_utc = "2026-12-20T00:00:00Z";
    report.model.path = "models/mobilenetv2-12.onnx";
    report.model.name = "mobilenetv2-12.onnx";
    report.model.inputs = {{"input", "float32", {1, 3, 224, 224}}};
    report.model.outputs = {{"output", "float32", {1, 1000}}};
    report.runtime.ort_version = "1.32.0";
    report.runtime.requested_ep = "cpu";
    report.runtime.actual_ep = "cpu";
    report.runtime.allow_fallback = false;
    report.runtime.fallback_occurred = false;
    report.runtime.fallback_reason = std::nullopt;
    report.runtime.graph_optimization_level = "ORT_ENABLE_ALL";
    report.runtime.intra_op_threads = 4;
    report.runtime.inter_op_threads = 0;
    report.runtime.available_eps = {"CPUExecutionProvider"};
    report.benchmark.warmup_runs = 20;
    report.benchmark.timed_runs = 100;
    report.benchmark.latency_ms = {100, 1.1, 3.4, 1.8, 0.4, 1.75, 2.9, 3.3};
    report.benchmark.throughput_ips = 1000.0 / 1.8;
    return report;
}

TEST(ReportTest, SerializesExactSchemaKeysAndAccuracyNull) {
    const ReportData data = make_sample_report();
    const nlohmann::json j = serialize_report(data);

    const std::set<std::string> expected_top = {
        "schema_version", "timestamp_utc", "model", "runtime", "benchmark",
        "accuracy", "timeline", "provenance"};
    std::set<std::string> actual_top;
    for (auto it = j.begin(); it != j.end(); ++it) {
        actual_top.insert(it.key());
    }
    EXPECT_EQ(actual_top, expected_top);

    EXPECT_EQ(j.at("schema_version").get<std::string>(), "1.0.0");
    EXPECT_EQ(j.at("timestamp_utc").get<std::string>(), "2026-12-20T00:00:00Z");
    EXPECT_TRUE(j.at("accuracy").is_null());
    EXPECT_TRUE(j.at("timeline").is_null());

    const auto& model = j.at("model");
    EXPECT_EQ(model.at("name").get<std::string>(), "mobilenetv2-12.onnx");
    ASSERT_EQ(model.at("inputs").size(), 1u);
    EXPECT_EQ(model.at("inputs")[0].at("dtype").get<std::string>(), "float32");
    EXPECT_EQ(model.at("inputs")[0].at("shape").get<std::vector<int64_t>>(),
              (std::vector<int64_t>{1, 3, 224, 224}));
    ASSERT_EQ(model.at("outputs").size(), 1u);
    EXPECT_EQ(model.at("outputs")[0].at("shape").get<std::vector<int64_t>>(),
              (std::vector<int64_t>{1, 1000}));

    const auto& rt = j.at("runtime");
    EXPECT_EQ(rt.at("requested_ep").get<std::string>(), "cpu");
    EXPECT_EQ(rt.at("actual_ep").get<std::string>(), "cpu");
    EXPECT_FALSE(rt.at("allow_fallback").get<bool>());
    EXPECT_FALSE(rt.at("fallback_occurred").get<bool>());
    EXPECT_TRUE(rt.at("fallback_reason").is_null());
    EXPECT_EQ(rt.at("graph_optimization_level").get<std::string>(), "ORT_ENABLE_ALL");
    EXPECT_EQ(rt.at("intra_op_threads").get<int>(), 4);
    EXPECT_EQ(rt.at("available_eps").get<std::vector<std::string>>(),
              (std::vector<std::string>{"CPUExecutionProvider"}));

    const auto& bench = j.at("benchmark");
    EXPECT_EQ(bench.at("warmup_runs").get<int>(), 20);
    EXPECT_EQ(bench.at("timed_runs").get<int>(), 100);
    const auto& lat = bench.at("latency_ms");
    EXPECT_EQ(lat.at("method").get<std::string>(), "nearest-rank");
    EXPECT_EQ(lat.at("unit").get<std::string>(), "ms");
    EXPECT_EQ(lat.at("count").get<std::size_t>(), 100u);
    EXPECT_DOUBLE_EQ(lat.at("p50").get<double>(), 1.75);
    EXPECT_DOUBLE_EQ(lat.at("p95").get<double>(), 2.9);
    EXPECT_DOUBLE_EQ(lat.at("p99").get<double>(), 3.3);
}

TEST(ReportTest, SerializesFallbackReasonWhenFallbackOccurred) {
    ReportData data = make_sample_report();
    data.runtime.requested_ep = "cuda";
    data.runtime.actual_ep = "cpu";
    data.runtime.allow_fallback = true;
    data.runtime.fallback_occurred = true;
    data.runtime.fallback_reason = "CUDAExecutionProvider is unavailable.";

    const nlohmann::json j = serialize_report(data);
    EXPECT_EQ(j.at("runtime").at("requested_ep").get<std::string>(), "cuda");
    EXPECT_EQ(j.at("runtime").at("actual_ep").get<std::string>(), "cpu");
    EXPECT_TRUE(j.at("runtime").at("allow_fallback").get<bool>());
    EXPECT_TRUE(j.at("runtime").at("fallback_occurred").get<bool>());
    EXPECT_EQ(j.at("runtime").at("fallback_reason").get<std::string>(),
              "CUDAExecutionProvider is unavailable.");
}

TEST(ReportTest, SerializesTimelineAndProvenanceWhenPresent) {
    ReportData data = make_sample_report();
    TimelineEvent ev;
    ev.op_name = "MobilenetV2/Conv/Conv2D";
    ev.op_type = "Conv";
    ev.ep = "CPUExecutionProvider";
    ev.start_us = 120.5;
    ev.duration_us = 340.25;
    ev.is_memcpy = false;
    ev.input_shape = std::vector<int64_t>{1, 3, 224, 224};
    data.timeline.push_back(ev);

    ProvenanceReport prov;
    prov.is_synthetic = true;
    prov.notes = "synthetic inputs";
    data.provenance = prov;

    const nlohmann::json j = serialize_report(data);
    ASSERT_TRUE(j.at("timeline").is_array());
    EXPECT_EQ(j.at("timeline").size(), 1u);
    const auto& t0 = j.at("timeline")[0];
    EXPECT_EQ(t0.at("op_name").get<std::string>(), "MobilenetV2/Conv/Conv2D");
    EXPECT_EQ(t0.at("op_type").get<std::string>(), "Conv");
    EXPECT_EQ(t0.at("ep").get<std::string>(), "CPUExecutionProvider");
    EXPECT_DOUBLE_EQ(t0.at("start_us").get<double>(), 120.5);
    EXPECT_DOUBLE_EQ(t0.at("duration_us").get<double>(), 340.25);
    EXPECT_FALSE(t0.at("is_memcpy").get<bool>());
    EXPECT_TRUE(t0.at("input_shape").is_array());
    EXPECT_TRUE(t0.at("output_shape").is_null());
    EXPECT_EQ(t0.at("precision").get<std::string>(), "unknown");

    EXPECT_TRUE(j.at("provenance").is_object());
    EXPECT_TRUE(j.at("provenance").at("is_synthetic").get<bool>());
    EXPECT_EQ(j.at("provenance").at("notes").get<std::string>(), "synthetic inputs");
}

TEST(ReportTest, TimelineNullWhenNoProfile) {
    ReportData data = make_sample_report();
    const nlohmann::json j = serialize_report(data);
    EXPECT_TRUE(j.at("timeline").is_null());
    EXPECT_TRUE(j.at("provenance").is_null());
}

TEST(ReportTest, WritesValidJsonFileCreatingParentDirs) {
    const std::filesystem::path temp_dir =
        std::filesystem::temp_directory_path() / "ortrace_report_test_dir" / "nested";
    const std::filesystem::path out_file = temp_dir / "report.json";
    std::filesystem::remove_all(temp_dir.parent_path());

    const ReportData data = make_sample_report();
    write_report_json(data, out_file.string());

    ASSERT_TRUE(std::filesystem::exists(out_file));
    std::ifstream in(out_file);
    nlohmann::json parsed;
    in >> parsed;
    EXPECT_EQ(parsed, serialize_report(data));

    std::filesystem::remove_all(temp_dir.parent_path());
}

TEST(ReportTest, TimestampMatchesIso8601Utc) {
    const std::string ts = current_utc_timestamp_iso8601();
    const std::regex iso_re("^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$");
    EXPECT_TRUE(std::regex_match(ts, iso_re)) << "Timestamp was: " << ts;
}

TEST(CliTest, ParsesFullArgumentsAndOverrides) {
    const char* argv[] = {
        "ortrace_bench",
        "--model", "m.onnx",
        "--ep", "cuda",
        "--threads", "8",
        "--opt-level", "basic",
        "--warmup", "5",
        "--runs", "50",
        "--export", "out.json",
        "--allow-fallback",
        "--dim", "batch=2",
        "--input-shape", "input:1,3,224,224",
    };
    const CliOptions opts = parse_cli(static_cast<int>(sizeof(argv) / sizeof(argv[0])),
                                      const_cast<char**>(argv));
    EXPECT_EQ(opts.model_path, "m.onnx");
    EXPECT_EQ(opts.ep, ExecutionProvider::Cuda);
    EXPECT_EQ(opts.threads, 8);
    EXPECT_EQ(opts.opt_level, GraphOptLevel::EnableBasic);
    EXPECT_EQ(opts.warmup, 5);
    EXPECT_EQ(opts.runs, 50);
    EXPECT_EQ(opts.export_path, "out.json");
    EXPECT_TRUE(opts.allow_fallback);
    EXPECT_EQ(opts.dynamic_dims.at("batch"), 2);
    EXPECT_EQ(opts.input_shapes.at("input"), (std::vector<int64_t>{1, 3, 224, 224}));
}

TEST(CliTest, RejectsInvalidFlags) {
    EXPECT_THROW(parse_execution_provider("rocm"), std::invalid_argument);
    EXPECT_THROW(parse_graph_opt_level("turbo"), std::invalid_argument);
    EXPECT_THROW(parse_dim_override("batch=0"), std::invalid_argument);
    EXPECT_THROW(parse_input_shape_override("input:1,-1,224,224"), std::invalid_argument);

    const char* missing_model[] = {"ortrace_bench", "--ep", "cpu"};
    EXPECT_THROW(parse_cli(3, const_cast<char**>(missing_model)), std::invalid_argument);
}

}  // namespace
}  // namespace ortrace
