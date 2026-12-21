#!/usr/bin/env python3
"""Aggregate repeated benchmark reports into median and run-to-run CV.

CV (%) = sample standard deviation (n-1) / mean * 100 across the runs.
"median" for latency p50 is the median of the per-run p50 values.

Usage:
    python scripts/summarize_benchmarks.py --dir docs/results \
        --models fp32,int8,healed --runs 5 \
        --output docs/results/stable_benchmarks_summary.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

LATENCY_STATS = ["p50", "p95", "p99", "mean", "min", "max"]


def cv_percent(values: list[float]) -> float:
    if len(values) < 2 or statistics.fmean(values) == 0:
        return 0.0
    return statistics.stdev(values) / statistics.fmean(values) * 100.0


def summarize(values: list[float]) -> dict:
    return {
        "runs": values,
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "mean": statistics.fmean(values),
        "cv_percent": cv_percent(values),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", required=True)
    p.add_argument("--models", required=True, help="comma-separated labels")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    out = {
        "method": {
            "cv_percent": "sample stddev (n-1) / mean * 100 across runs",
            "median_of_medians": "median across runs of each per-run statistic (p50 median is the median of medians)",
        },
        "models": {},
    }
    for label in args.models.split(","):
        reports = []
        for r in range(1, args.runs + 1):
            path = f"{args.dir}/mobilenetv2_{label}_run{r}.json"
            with open(path) as f:
                reports.append((path, json.load(f)))
        first = reports[0][1]
        lat = {
            k: summarize([rep["benchmark"]["latency_ms"][k] for _, rep in reports])
            for k in LATENCY_STATS
        }
        out["models"][label] = {
            "files": [path for path, _ in reports],
            "warmup_runs": first["benchmark"]["warmup_runs"],
            "timed_runs": first["benchmark"]["timed_runs"],
            "ort_version": first["runtime"]["ort_version"],
            "intra_op_threads": first["runtime"]["intra_op_threads"],
            "actual_ep": first["runtime"]["actual_ep"],
            "latency_ms": lat,
            "throughput_ips": summarize(
                [rep["benchmark"]["throughput_ips"] for _, rep in reports]
            ),
        }
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
