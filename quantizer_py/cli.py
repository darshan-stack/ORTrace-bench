"""Command-line interface for the ortrace quantization doctor.

Commands:
  quantize  - static PTQ to QDQ (MinMax/Entropy/Percentile)
  diagnose  - per-layer SQNR / cosine / MSE between FP32 and QDQ
  heal      - exclude sensitive nodes and re-quantize
  merge     - inject layers[] and calibration_comparison[] into a C++ report
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Iterator

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization.calibrate import CalibrationDataReader

from .diagnose import diagnose_model
from .heal import heal_model
from .merge import calibration_entry, merge_into_report
from .quantize import QuantizeConfig, quantize_model


class SyntheticCalibrationReader(CalibrationDataReader):
    """Generates synthetic calibration inputs from a model's input metadata."""

    def __init__(self, model_path: str, sample_count: int, seed: int = 42):
        self._session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self._input_names = [i.name for i in self._session.get_inputs()]
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._sample_count = sample_count
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= self._sample_count:
            return None
        self._index += 1
        feeds: dict[str, np.ndarray] = {}
        for inp in self._session.get_inputs():
            shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape or [1]]
            dtype = np.float32
            feeds[inp.name] = self._rng.uniform(
                -1.0, 1.0, size=tuple(shape)
            ).astype(dtype)
        return feeds

    def rewind(self) -> None:
        self._index = 0
        self._rng = np.random.default_rng(self._seed)


def _build_calibration_reader(model_path: str, sample_count: int) -> CalibrationDataReader:
    return SyntheticCalibrationReader(model_path, sample_count)


def cmd_quantize(args: argparse.Namespace) -> int:
    config = QuantizeConfig(
        algorithm=args.algorithm,
        weight_type=args.weight_type,
        activation_type=args.activation_type,
        calibration_sample_count=args.calibration_samples,
        nodes_to_exclude=args.exclude_node or [],
        op_types_to_quantize=args.op_types or None,
    )
    reader = _build_calibration_reader(args.model, args.calibration_samples)
    record = quantize_model(
        model_path=args.model,
        output_path=args.output,
        calibration_data_reader=reader,
        config=config,
    )
    print(json.dumps(record, indent=2))
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    reader = _build_calibration_reader(args.model, args.calibration_samples)
    result = diagnose_model(
        fp32_model_path=args.model,
        qdq_model_path=args.qdq_model,
        calibration_data_reader=reader,
        sensitivity_threshold_db=args.threshold,
        op_types=args.op_types or None,
    )
    print(json.dumps(result, indent=2))
    return 0


def cmd_heal(args: argparse.Namespace) -> int:
    # First diagnose to find sensitive nodes.
    reader = _build_calibration_reader(args.model, args.calibration_samples)
    diagnosis = diagnose_model(
        fp32_model_path=args.model,
        qdq_model_path=args.qdq_model,
        calibration_data_reader=reader,
        sensitivity_threshold_db=args.threshold,
        op_types=args.op_types or None,
    )
    sensitive = [
        layer["name"]
        for layer in diagnosis.get("layers", [])
        if layer.get("sensitive")
    ]
    if not sensitive:
        print(
            json.dumps(
                {
                    "error": "No sensitive nodes flagged at threshold "
                    f"{args.threshold}; refusing to heal (the output would "
                    "be a duplicate of the input QDQ model).",
                    "sensitive_node_count": 0,
                    "sensitivity_threshold_db": args.threshold,
                    "total_node_count": diagnosis.get("total_node_count", 0),
                },
                indent=2,
            )
        )
        return 1

    try:
        result = heal_model(
            fp32_model_path=args.model,
            qdq_model_path=args.qdq_model,
            calibrated_qdq_path=args.output,
            calibration_data_reader=reader,
            sensitive_nodes=sensitive,
            sensitivity_threshold_db=args.threshold,
            op_types=args.op_types or None,
        )
    except (ValueError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1
    print(json.dumps(result, indent=2))
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    with open(args.diagnosis, "r", encoding="utf-8") as fh:
        diagnosis = json.load(fh)

    calibration_comparison: list[dict[str, Any]] = []
    if args.calibration_comparison:
        with open(args.calibration_comparison, "r", encoding="utf-8") as fh:
            calibration_comparison = json.load(fh)
    else:
        # Build a single entry from the diagnosis summary.
        calibration_comparison = [
            calibration_entry(
                method=diagnosis.get("method", "MinMax"),
                sample_count=diagnosis.get("sample_count", 0),
                accuracy=diagnosis.get("accuracy"),
                avg_sqnr_db=diagnosis.get("avg_sqnr_db"),
            )
        ]

    merge_into_report(
        report_path=args.report,
        diagnosis=diagnosis,
        calibration_comparison=calibration_comparison,
        output_path=args.output,
    )
    print(f"Merged quantization results into {args.output or args.report}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ortrace-quantize")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_io(p: argparse.ArgumentParser) -> None:
        p.add_argument("model", help="FP32 ONNX model path")
        p.add_argument(
            "--calibration-samples",
            type=int,
            default=100,
            help="Number of synthetic calibration samples (default: 100)",
        )
        p.add_argument(
            "--algorithm",
            choices=["MinMax", "Entropy", "Percentile"],
            default="MinMax",
            help="Calibration algorithm (default: MinMax)",
        )
        p.add_argument(
            "--weight-type",
            choices=["QInt8", "QUInt8"],
            default="QInt8",
            help="Weight quantization type (default: QInt8)",
        )
        p.add_argument(
            "--activation-type",
            choices=["QInt8", "QUInt8"],
            default="QInt8",
            help="Activation quantization type (default: QInt8)",
        )
        p.add_argument(
            "--exclude-node",
            action="append",
            default=[],
            help="Node name to exclude from quantization (repeatable)",
        )
        p.add_argument(
            "--op-types",
            nargs="+",
            default=None,
            help="Op types to quantize or diagnose (default: all supported / Conv, Gemm, MatMul, Add)",
        )
        p.add_argument(
            "--threshold",
            type=float,
            default=30.0,
            help="SQNR sensitivity threshold in dB (default: 30.0)",
        )

    p_quant = sub.add_parser("quantize", help="Static PTQ to QDQ ONNX model")
    add_io(p_quant)
    p_quant.add_argument("output", help="Output QDQ model path")
    p_quant.set_defaults(func=cmd_quantize)

    p_diag = sub.add_parser("diagnose", help="Diagnose FP32 vs QDQ quantization loss")
    add_io(p_diag)
    p_diag.add_argument("qdq_model", help="QDQ ONNX model path")
    p_diag.set_defaults(func=cmd_diagnose)

    p_heal = sub.add_parser("heal", help="Exclude sensitive nodes and re-quantize")
    add_io(p_heal)
    p_heal.add_argument("qdq_model", help="QDQ ONNX model path")
    p_heal.add_argument("output", help="Output healed QDQ model path")
    p_heal.set_defaults(func=cmd_heal)

    p_merge = sub.add_parser("merge", help="Merge quantization into a C++ report")
    p_merge.add_argument("report", help="C++ report JSON path (from ortrace_bench)")
    p_merge.add_argument("diagnosis", help="Diagnosis JSON output")
    p_merge.add_argument(
        "--calibration-comparison",
        help="Optional calibration comparison JSON array",
    )
    p_merge.add_argument("--output", help="Output report path (default: overwrite input)")
    p_merge.set_defaults(func=cmd_merge)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
