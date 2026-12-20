#!/usr/bin/env python3
"""Validate a report JSON file against schema/report.schema.json.

Stdlib-only (no jsonschema dependency): checks required keys, top-level
property set, enum values and null-ability that the benchmark engine relies
on. For full validation use `jsonschema` if available:

    python -m jsonschema -I schema/report.schema.json report.json

Usage:
    python scripts/validate_report.py schema/report.schema.json report.json
"""

from __future__ import annotations

import json
import sys
from typing import Any

REQUIRED_TOP = [
    "schema_version",
    "timestamp_utc",
    "model",
    "runtime",
    "benchmark",
    "accuracy",
]

OPTIONAL_TOP = ["timeline", "layers", "calibration_comparison", "provenance"]

RUNTIME_ENUMS = {
    "requested_ep": {"cpu", "cuda", "tensorrt", "openvino"},
    "actual_ep": {"cpu", "cuda", "tensorrt", "openvino"},
    "graph_optimization_level": {
        "ORT_DISABLE_ALL",
        "ORT_ENABLE_BASIC",
        "ORT_ENABLE_EXTENDED",
        "ORT_ENABLE_ALL",
    },
}

BENCH_REQUIRED = ["warmup_runs", "timed_runs", "latency_ms", "throughput_ips"]
LATENCY_REQUIRED = [
    "method", "unit", "count", "min", "max", "mean", "stddev", "p50", "p95", "p99",
]


def fail(errors: list[str], msg: str) -> None:
    errors.append(msg)


def validate(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    for key in REQUIRED_TOP:
        if key not in doc:
            fail(errors, f"missing required key: {key}")

    allowed = set(REQUIRED_TOP) | set(OPTIONAL_TOP)
    for key in doc:
        if key not in allowed:
            fail(errors, f"unknown top-level key: {key}")

    if doc.get("schema_version") != "1.0.0":
        fail(errors, f"schema_version must be '1.0.0', got {doc.get('schema_version')!r}")

    ts = doc.get("timestamp_utc", "")
    if not isinstance(ts, str) or len(ts) != 20 or ts[-1] != "Z" or ts[10] != "T":
        fail(errors, f"timestamp_utc must look like YYYY-MM-DDTHH:MM:SSZ, got {ts!r}")

    model = doc.get("model")
    if not isinstance(model, dict):
        fail(errors, "model must be an object")
    else:
        for key in ("path", "name", "inputs", "outputs"):
            if key not in model:
                fail(errors, f"model missing key: {key}")

    runtime = doc.get("runtime")
    if not isinstance(runtime, dict):
        fail(errors, "runtime must be an object")
    else:
        for key, allowed_values in RUNTIME_ENUMS.items():
            if key in runtime and runtime[key] not in allowed_values:
                fail(errors, f"runtime.{key} invalid: {runtime[key]!r}")

    bench = doc.get("benchmark")
    if not isinstance(bench, dict):
        fail(errors, "benchmark must be an object")
    else:
        for key in BENCH_REQUIRED:
            if key not in bench:
                fail(errors, f"benchmark missing key: {key}")
        lat = bench.get("latency_ms")
        if isinstance(lat, dict):
            for key in LATENCY_REQUIRED:
                if key not in lat:
                    fail(errors, f"benchmark.latency_ms missing key: {key}")
            if lat.get("method") != "nearest-rank":
                fail(errors, "latency method must be 'nearest-rank'")
            if lat.get("unit") != "ms":
                fail(errors, "latency unit must be 'ms'")

    if "accuracy" in doc and doc["accuracy"] is not None and not isinstance(doc["accuracy"], dict):
        fail(errors, "accuracy must be an object or null")

    timeline = doc.get("timeline")
    if timeline is not None:
        if not isinstance(timeline, list):
            fail(errors, "timeline must be an array or null")
        else:
            for i, ev in enumerate(timeline):
                for key in ("op_name", "op_type", "ep", "start_us", "duration_us"):
                    if key not in ev:
                        fail(errors, f"timeline[{i}] missing key: {key}")

    return errors


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    schema_path, report_path = sys.argv[1], sys.argv[2]
    with open(report_path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    errors = validate(doc)
    if errors:
        print(f"INVALID: {report_path}")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"OK: {report_path} matches {schema_path} structural rules")
    return 0


if __name__ == "__main__":
    sys.exit(main())
