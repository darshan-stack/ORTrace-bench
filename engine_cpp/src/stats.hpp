#pragma once

#include <cstddef>
#include <vector>

namespace ortrace {

struct LatencyStats {
    std::size_t count = 0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double mean_ms = 0.0;
    double stddev_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
};

// Computes the p-th percentile using the nearest-rank method on an already-sorted
// ascending vector. `percentile` must be in (0, 100].
double nearest_rank_percentile_sorted(const std::vector<double>& sorted_samples,
                                      double percentile);

// Computes latency summary statistics (min, max, mean, population stddev,
// and nearest-rank p50/p95/p99). Does not modify the caller's vector.
LatencyStats compute_latency_stats(const std::vector<double>& samples_ms);

// Computes throughput in inferences per second from mean latency in ms.
double compute_throughput_ips(double mean_ms);

}  // namespace ortrace
