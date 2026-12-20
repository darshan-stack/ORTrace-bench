#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "stats.hpp"

namespace ortrace {
namespace {

TEST(StatsTest, ThrowsOnEmptySamples) {
    EXPECT_THROW(compute_latency_stats({}), std::invalid_argument);
    EXPECT_THROW(nearest_rank_percentile_sorted({}, 50.0), std::invalid_argument);
}

TEST(StatsTest, ThrowsOnInvalidPercentiles) {
    const std::vector<double> sorted = {1.0, 2.0, 3.0};
    EXPECT_THROW(nearest_rank_percentile_sorted(sorted, 0.0), std::invalid_argument);
    EXPECT_THROW(nearest_rank_percentile_sorted(sorted, -10.0), std::invalid_argument);
    EXPECT_THROW(nearest_rank_percentile_sorted(sorted, 100.1), std::invalid_argument);
    EXPECT_THROW(nearest_rank_percentile_sorted(
                     sorted, std::numeric_limits<double>::quiet_NaN()),
                 std::invalid_argument);
}

TEST(StatsTest, ThrowsOnNegativeOrNonFiniteSamples) {
    EXPECT_THROW(compute_latency_stats({1.0, -0.5, 2.0}), std::invalid_argument);
    EXPECT_THROW(compute_latency_stats({1.0, std::numeric_limits<double>::infinity()}),
                 std::invalid_argument);
    EXPECT_THROW(compute_latency_stats({std::numeric_limits<double>::quiet_NaN()}),
                 std::invalid_argument);
}

TEST(StatsTest, SingleSample) {
    const auto stats = compute_latency_stats({4.25});
    EXPECT_EQ(stats.count, 1u);
    EXPECT_DOUBLE_EQ(stats.min_ms, 4.25);
    EXPECT_DOUBLE_EQ(stats.max_ms, 4.25);
    EXPECT_DOUBLE_EQ(stats.mean_ms, 4.25);
    EXPECT_DOUBLE_EQ(stats.stddev_ms, 0.0);
    EXPECT_DOUBLE_EQ(stats.p50_ms, 4.25);
    EXPECT_DOUBLE_EQ(stats.p95_ms, 4.25);
    EXPECT_DOUBLE_EQ(stats.p99_ms, 4.25);
}

TEST(StatsTest, NearestRankOnHundredElements) {
    std::vector<double> samples;
    samples.reserve(100);
    for (int i = 100; i >= 1; --i) {
        samples.push_back(static_cast<double>(i));
    }

    const auto stats = compute_latency_stats(samples);
    EXPECT_EQ(stats.count, 100u);
    EXPECT_DOUBLE_EQ(stats.min_ms, 1.0);
    EXPECT_DOUBLE_EQ(stats.max_ms, 100.0);
    EXPECT_DOUBLE_EQ(stats.mean_ms, 50.5);
    EXPECT_DOUBLE_EQ(stats.p50_ms, 50.0);
    EXPECT_DOUBLE_EQ(stats.p95_ms, 95.0);
    EXPECT_DOUBLE_EQ(stats.p99_ms, 99.0);
    EXPECT_NEAR(stats.stddev_ms, std::sqrt(833.25), 1e-9);

    // Caller's vector must remain unmodified.
    EXPECT_DOUBLE_EQ(samples.front(), 100.0);
    EXPECT_DOUBLE_EQ(samples.back(), 1.0);
}

TEST(StatsTest, NearestRankOnSmallSizes) {
    // N = 5: p50 -> ceil(2.5) = 3rd (30), p95 -> ceil(4.75) = 5th (50), p99 -> ceil(4.95) = 5th (50)
    const auto s5 = compute_latency_stats({50.0, 10.0, 40.0, 20.0, 30.0});
    EXPECT_DOUBLE_EQ(s5.p50_ms, 30.0);
    EXPECT_DOUBLE_EQ(s5.p95_ms, 50.0);
    EXPECT_DOUBLE_EQ(s5.p99_ms, 50.0);

    // N = 20: p50 -> 10th, p95 -> 19th, p99 -> 20th
    std::vector<double> v20;
    for (int i = 1; i <= 20; ++i) {
        v20.push_back(static_cast<double>(i) * 0.5);
    }
    const auto s20 = compute_latency_stats(v20);
    EXPECT_DOUBLE_EQ(s20.p50_ms, 5.0);
    EXPECT_DOUBLE_EQ(s20.p95_ms, 9.5);
    EXPECT_DOUBLE_EQ(s20.p99_ms, 10.0);
}

TEST(StatsTest, NearestRankEdgeCases) {
    // n = 1: every percentile is the single sample.
    const std::vector<double> one = {7.5};
    EXPECT_DOUBLE_EQ(nearest_rank_percentile_sorted(one, 50.0), 7.5);
    EXPECT_DOUBLE_EQ(nearest_rank_percentile_sorted(one, 95.0), 7.5);
    EXPECT_DOUBLE_EQ(nearest_rank_percentile_sorted(one, 99.0), 7.5);
    EXPECT_DOUBLE_EQ(nearest_rank_percentile_sorted(one, 100.0), 7.5);

    // n = 2: p99 -> ceil(1.98) = 2nd (max), p50 -> ceil(1.0) = 1st.
    const std::vector<double> two = {1.0, 2.0};
    EXPECT_DOUBLE_EQ(nearest_rank_percentile_sorted(two, 50.0), 1.0);
    EXPECT_DOUBLE_EQ(nearest_rank_percentile_sorted(two, 99.0), 2.0);

    // n = 10: p99 -> ceil(9.9) = 10th (max), p95 -> ceil(9.5) = 10th.
    std::vector<double> ten;
    for (int i = 1; i <= 10; ++i) ten.push_back(static_cast<double>(i));
    EXPECT_DOUBLE_EQ(nearest_rank_percentile_sorted(ten, 95.0), 10.0);
    EXPECT_DOUBLE_EQ(nearest_rank_percentile_sorted(ten, 99.0), 10.0);
    EXPECT_DOUBLE_EQ(nearest_rank_percentile_sorted(ten, 10.0), 1.0);

    // compute_latency_stats on 3 samples: p99 is the maximum sample.
    const auto s3 = compute_latency_stats({9.0, 1.0, 5.0});
    EXPECT_DOUBLE_EQ(s3.p50_ms, 5.0);
    EXPECT_DOUBLE_EQ(s3.p95_ms, 9.0);
    EXPECT_DOUBLE_EQ(s3.p99_ms, 9.0);
}

TEST(StatsTest, ThroughputComputation) {
    EXPECT_DOUBLE_EQ(compute_throughput_ips(10.0), 100.0);
    EXPECT_DOUBLE_EQ(compute_throughput_ips(2.5), 400.0);
    EXPECT_DOUBLE_EQ(compute_throughput_ips(0.0), 0.0);
    EXPECT_DOUBLE_EQ(compute_throughput_ips(-5.0), 0.0);
    EXPECT_DOUBLE_EQ(compute_throughput_ips(std::numeric_limits<double>::quiet_NaN()), 0.0);
}

}  // namespace
}  // namespace ortrace
