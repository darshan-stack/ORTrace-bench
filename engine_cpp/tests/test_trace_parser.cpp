#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "trace_parser.hpp"

#ifndef ORTRACE_TEST_FIXTURES_DIR
#define ORTRACE_TEST_FIXTURES_DIR "."
#endif

namespace ortrace {
namespace {

TEST(TraceParserTest, ParsesCompleteEventsSortedByStart) {
    const std::string fixture =
        std::string(ORTRACE_TEST_FIXTURES_DIR) + "/ort_trace.json";

    const auto events = parse_ort_trace(fixture);
    ASSERT_EQ(events.size(), 3u);

    EXPECT_EQ(events[0].op_name, "MobilenetV2/Conv/Conv2D");
    EXPECT_EQ(events[0].op_type, "Conv");
    EXPECT_EQ(events[0].ep, "CPUExecutionProvider");
    EXPECT_DOUBLE_EQ(events[0].start_us, 120.5);
    EXPECT_DOUBLE_EQ(events[0].duration_us, 340.25);
    EXPECT_FALSE(events[0].is_memcpy);
    EXPECT_EQ(events[0].precision, "unknown");

    EXPECT_EQ(events[1].op_name, "MobilenetV2/expanded_conv/Relu");
    EXPECT_DOUBLE_EQ(events[1].start_us, 461.0);
    EXPECT_DOUBLE_EQ(events[1].duration_us, 55.5);

    EXPECT_EQ(events[2].op_name, "Memcpy DtoH");
    EXPECT_TRUE(events[2].is_memcpy);
    EXPECT_EQ(events[2].ep, "CUDAExecutionProvider");
}

TEST(TraceParserTest, ThrowsOnMissingFile) {
    EXPECT_THROW(parse_ort_trace("no/such/trace_file.json"), std::runtime_error);
}

TEST(TraceParserTest, EmptyVectorForTraceWithoutCompleteEvents) {
    // A file with only metadata should parse to zero events, not throw.
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / "ortrace_empty_trace.json";
    std::ofstream out(tmp);
    out << R"({"traceEvents": [{"ph": "i", "ts": 1.0}], "meta": {}})";
    out.close();

    const auto events = parse_ort_trace(tmp.string());
    EXPECT_TRUE(events.empty());

    std::filesystem::remove(tmp);
}

TEST(TraceParserTest, ParsesTopLevelArrayTraceFormat) {
    // ONNX Runtime 1.32 writes the Chrome trace as a top-level JSON array.
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / "ortrace_array_trace.json";
    std::ofstream out(tmp);
    out << R"([{"cat":"Node","ph":"X","ts":10.0,"dur":5.0,"name":"Conv_0","args":{"provider":"CPUExecutionProvider"}},)"
        << R"({"cat":"Session","ph":"i","ts":1.0,"name":"ignore"}])";
    out.close();

    const auto events = parse_ort_trace(tmp.string());
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0].op_name, "Conv_0");
    EXPECT_DOUBLE_EQ(events[0].start_us, 10.0);
    EXPECT_DOUBLE_EQ(events[0].duration_us, 5.0);

    std::filesystem::remove(tmp);
}

TEST(FindLatestProfileTest, PicksNewestMatchingJson) {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "ortrace_profile_scan";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    const auto p1 = dir / "ortrace_profile1.json";
    const auto p2 = dir / "ortrace_profile2.json";
    const auto other = dir / "unrelated.json";
    for (const auto* path : {&p1, &p2, &other}) {
        std::ofstream out(*path);
        out << "{}";
    }
    // Ensure distinct modification times.
    std::filesystem::last_write_time(
        p1, std::filesystem::file_time_type::clock::now() - std::chrono::hours(2));
    std::filesystem::last_write_time(
        p2, std::filesystem::file_time_type::clock::now() - std::chrono::hours(1));

    const auto found = find_latest_profile_file(dir.string(), "ortrace_profile");
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(std::filesystem::path(*found).filename().string(), "ortrace_profile2.json");

    std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace ortrace
