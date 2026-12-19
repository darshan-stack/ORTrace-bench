#include <exception>
#include <iomanip>
#include <iostream>

#include "bench_runner.hpp"
#include "cli.hpp"
#include "report.hpp"

int main(int argc, char** argv) {
    try {
        const ortrace::CliOptions opts = ortrace::parse_cli(argc, argv);
        if (opts.show_help) {
            std::cout << ortrace::format_usage(argv[0]);
            return 0;
        }

        const ortrace::ReportData report = ortrace::run_benchmark(opts);
        ortrace::write_report_json(report, opts.export_path);

        const auto& lat = report.benchmark.latency_ms;
        std::cout << std::fixed << std::setprecision(3)
                  << "Model: " << report.model.name << "\n"
                  << "EP: " << report.runtime.actual_ep;
        if (report.runtime.fallback_occurred) {
            std::cout << " (fallback from " << report.runtime.requested_ep << ")";
        }
        std::cout << " | OptLevel: " << report.runtime.graph_optimization_level << "\n"
                  << "Warmup: " << report.benchmark.warmup_runs
                  << " | Runs: " << report.benchmark.timed_runs << "\n"
                  << "Latency (ms, nearest-rank): p50=" << lat.p50_ms
                  << " p95=" << lat.p95_ms
                  << " p99=" << lat.p99_ms
                  << " mean=" << lat.mean_ms
                  << " min=" << lat.min_ms
                  << " max=" << lat.max_ms << "\n"
                  << "Throughput (inf/s): " << report.benchmark.throughput_ips << "\n"
                  << "Report written to: " << opts.export_path << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
