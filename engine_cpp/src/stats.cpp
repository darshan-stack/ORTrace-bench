#include "stats.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ortrace {

double nearest_rank_percentile_sorted(const std::vector<double>& sorted_samples,
                                      double percentile) {
    if (sorted_samples.empty()) {
        throw std::invalid_argument("Cannot compute percentile of empty sample set.");
    }
    if (!(percentile > 0.0 && percentile <= 100.0)) {
        throw std::invalid_argument("Percentile must be in (0, 100].");
    }

    const double n = static_cast<double>(sorted_samples.size());
    // Subtract a tiny epsilon to guard against IEEE-754 representation rounding
    // such as (95.0 / 100.0) * 100.0 == 95.00000000000001 pushing ceil up by 1.
    const double raw_rank = (percentile * n) / 100.0;
    const std::size_t rank = static_cast<std::size_t>(std::ceil(raw_rank - 1e-12));
    const std::size_t clamped_rank = std::clamp<std::size_t>(rank, 1, sorted_samples.size());
    return sorted_samples[clamped_rank - 1];
}

LatencyStats compute_latency_stats(const std::vector<double>& samples_ms) {
    if (samples_ms.empty()) {
        throw std::invalid_argument("Cannot compute latency stats of empty sample set.");
    }
    for (double v : samples_ms) {
        if (!std::isfinite(v) || v < 0.0) {
            throw std::invalid_argument("Latency samples must be finite and non-negative.");
        }
    }

    std::vector<double> sorted = samples_ms;
    std::sort(sorted.begin(), sorted.end());

    LatencyStats stats;
    stats.count = sorted.size();
    stats.min_ms = sorted.front();
    stats.max_ms = sorted.back();

    const double sum = std::accumulate(sorted.begin(), sorted.end(), 0.0);
    stats.mean_ms = sum / static_cast<double>(sorted.size());

    double sq_diff_sum = 0.0;
    for (double v : sorted) {
        const double diff = v - stats.mean_ms;
        sq_diff_sum += diff * diff;
    }
    stats.stddev_ms = std::sqrt(sq_diff_sum / static_cast<double>(sorted.size()));

    stats.p50_ms = nearest_rank_percentile_sorted(sorted, 50.0);
    stats.p95_ms = nearest_rank_percentile_sorted(sorted, 95.0);
    stats.p99_ms = nearest_rank_percentile_sorted(sorted, 99.0);
    return stats;
}

double compute_throughput_ips(double mean_ms) {
    if (!std::isfinite(mean_ms) || mean_ms <= 0.0) {
        return 0.0;
    }
    return 1000.0 / mean_ms;
}

}  // namespace ortrace
