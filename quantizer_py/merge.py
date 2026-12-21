"""Merge quantization results into a C++ benchmark report JSON.

Adds ``layers[]`` (per-layer SQNR/cosine/MSE) and
``calibration_comparison[]`` (calibration method vs accuracy) into the report
produced by ``ortrace_bench``.
"""

from __future__ import annotations

import json
from typing import Any


def merge_into_report(
    report_path: str,
    diagnosis: dict[str, Any],
    calibration_comparison: list[dict[str, Any]],
    output_path: str | None = None,
    accuracy: dict[str, Any] | None = None,
    provenance_notes: str | None = None,
) -> dict[str, Any]:
    """Load a C++ report JSON, inject quantization fields, and write it back.

    Returns the merged report dict. If `output_path` is None, overwrites
    `report_path` in place. `accuracy` (from `evaluate`) fills the report's
    accuracy object; `provenance_notes` updates `provenance.notes` while
    keeping the benchmark's `is_synthetic` flag (benchmark inputs are still
    RNG-generated).
    """
    with open(report_path, "r", encoding="utf-8") as fh:
        report = json.load(fh)

    report["layers"] = diagnosis.get("layers", [])
    report["calibration_comparison"] = calibration_comparison
    if accuracy is not None:
        report["accuracy"] = accuracy
    if provenance_notes is not None:
        provenance = report.get("provenance") or {"is_synthetic": True}
        provenance["notes"] = provenance_notes
        report["provenance"] = provenance

    target = output_path or report_path
    with open(target, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    return report


def calibration_entry(
    method: str,
    sample_count: int,
    accuracy: float | None,
    avg_sqnr_db: float | None,
) -> dict[str, Any]:
    """Build a single calibration_comparison[] entry."""
    return {
        "method": method,
        "sample_count": sample_count,
        "accuracy": accuracy,
        "avg_sqnr_db": avg_sqnr_db,
    }
