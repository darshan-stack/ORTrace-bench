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
import os
import subprocess
import sys
from typing import Any, Iterator

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization.calibrate import CalibrationDataReader

from .diagnose import diagnose_model
from .heal import heal_model
from .images import (
    evaluate_accuracy,
    load_image_array,
    make_image_calibration_reader,
)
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


def _build_calibration_reader(
    model_path: str,
    sample_count: int,
    calibration_source: str = "synthetic",
    images_dir: str | None = None,
    images_split: str = "train",
) -> CalibrationDataReader:
    if calibration_source == "images":
        if not images_dir:
            raise ValueError(
                "--images-dir is required when --calibration-source images."
            )
        return make_image_calibration_reader(
            model_path, images_dir, images_split, sample_count
        )
    return SyntheticCalibrationReader(model_path, sample_count)


def _reader_for_args(args: argparse.Namespace) -> CalibrationDataReader:
    return _build_calibration_reader(
        args.model,
        args.calibration_samples,
        args.calibration_source,
        args.images_dir,
        args.images_split,
    )


def _quantize_config_from_args(args: argparse.Namespace) -> QuantizeConfig:
    return QuantizeConfig(
        algorithm=args.algorithm,
        weight_type=args.weight_type,
        activation_type=args.activation_type,
        calibration_sample_count=args.calibration_samples,
        calibration_source=args.calibration_source,
        nodes_to_exclude=args.exclude_node or [],
        op_types_to_quantize=args.op_types or None,
    )


def cmd_quantize(args: argparse.Namespace) -> int:
    config = _quantize_config_from_args(args)
    reader = _reader_for_args(args)
    record = quantize_model(
        model_path=args.model,
        output_path=args.output,
        calibration_data_reader=reader,
        config=config,
    )
    print(json.dumps(record, indent=2))
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    reader = _reader_for_args(args)
    result = diagnose_model(
        fp32_model_path=args.model,
        qdq_model_path=args.qdq_model,
        calibration_data_reader=reader,
        sensitivity_threshold_db=args.threshold,
        op_types=args.op_types or None,
    )
    result["calibration_source"] = args.calibration_source
    print(json.dumps(result, indent=2))
    return 0


def cmd_heal(args: argparse.Namespace) -> int:
    # First diagnose to find sensitive nodes.
    reader = _reader_for_args(args)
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
            config=_quantize_config_from_args(args),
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

    accuracy = None
    if args.accuracy:
        with open(args.accuracy, "r", encoding="utf-8") as fh:
            accuracy = json.load(fh)

    merge_into_report(
        report_path=args.report,
        diagnosis=diagnosis,
        calibration_comparison=calibration_comparison,
        output_path=args.output,
        accuracy=accuracy,
        provenance_notes=args.provenance_notes,
    )
    print(f"Merged quantization results into {args.output or args.report}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    images, labels, _ = load_image_array(
        args.images_dir, args.split, args.samples, cache=not args.no_cache
    )
    result = evaluate_accuracy(args.model, images, labels)
    result.update(
        {
            "model": args.model,
            "dataset": os.path.basename(os.path.normpath(args.images_dir)),
            "split": args.split,
        }
    )
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 0


def _run_cli(args: list[str]) -> dict:
    """Run a CLI subcommand in a fresh process (isolates ORT memory per stage)."""
    snippet = (
        "from quantizer_py.cli import main; import sys; "
        "sys.exit(main(sys.argv[1:]))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", snippet, *args], capture_output=True, text=True
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(
            f"ortrace-quantize {' '.join(args)} failed ({proc.returncode}): {detail}"
        )
    # Entropy calibration prints "Finding optimal threshold ..." before the JSON.
    start = proc.stdout.find("{")
    if start < 0:
        raise RuntimeError(f"ortrace-quantize {' '.join(args)} printed no JSON")
    return json.loads(proc.stdout[start:])


def cmd_compare_calibration(args: argparse.Namespace) -> int:
    # ORT's Entropy/Percentile HistogramCalibrater buffers every sample's
    # intermediate outputs in memory before histogramming; at 100 images that
    # exceeded this machine's RAM. Each quantize/diagnose stage runs in its own
    # subprocess so peak memory is released between stages.
    eval_images, eval_labels, _ = load_image_array(
        args.images_dir, args.eval_split, args.eval_samples, cache=not args.no_cache
    )
    stem = os.path.splitext(os.path.basename(args.model))[0]
    common = [
        "--calibration-source", "images",
        "--images-dir", args.images_dir,
        "--images-split", args.calibration_split,
        "--calibration-samples", str(args.calibration_samples),
    ]
    op_args = ["--op-types", *args.op_types] if args.op_types else []
    entries: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for algo in ("MinMax", "Entropy", "Percentile"):
        out_model = os.path.join(args.work_dir, f"{stem}_int8_{algo.lower()}.onnx")
        _run_cli(["quantize", args.model, out_model, *common,
                  "--algorithm", algo, *op_args])
        diag = _run_cli(["diagnose", args.model, out_model, *common,
                         "--threshold", str(args.threshold), *op_args])
        acc = evaluate_accuracy(out_model, eval_images, eval_labels)
        entry = calibration_entry(
            algo, args.calibration_samples, acc["top1"], diag["avg_sqnr_db"]
        )
        entries.append(entry)
        details.append(
            {
                "method": algo,
                "model": out_model,
                "calibration": {
                    "source": "images",
                    "split": args.calibration_split,
                    "sample_count": args.calibration_samples,
                },
                "accuracy": acc,
                "avg_sqnr_db": diag["avg_sqnr_db"],
                "sensitive_node_count": diag["sensitive_node_count"],
                "total_node_count": diag["total_node_count"],
            }
        )
        print(json.dumps(details[-1]), flush=True)
    text = json.dumps(details, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(entries, fh, indent=2)
            fh.write("\n")
    if args.details:
        with open(args.details, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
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
            help="Number of calibration samples (default: 100)",
        )
        p.add_argument(
            "--calibration-source",
            choices=["images", "synthetic"],
            default="images",
            help="Calibration data source (default: images; synthetic uses RNG noise)",
        )
        p.add_argument(
            "--images-dir",
            default=None,
            help="Dataset root with train/ and val/ synset folders (Imagenette layout)",
        )
        p.add_argument(
            "--images-split",
            default="train",
            help="Dataset split used for calibration images (default: train)",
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
    p_merge.add_argument(
        "--accuracy", help="Optional accuracy JSON (from evaluate) to fill accuracy"
    )
    p_merge.add_argument(
        "--provenance-notes", help="Optional provenance notes text override"
    )
    p_merge.add_argument("--output", help="Output report path (default: overwrite input)")
    p_merge.set_defaults(func=cmd_merge)

    p_eval = sub.add_parser(
        "evaluate", help="Top-1 accuracy on real images (Wilson 95%% CI)"
    )
    p_eval.add_argument("model", help="ONNX model path")
    p_eval.add_argument(
        "--images-dir", required=True, help="Dataset root (Imagenette layout)"
    )
    p_eval.add_argument("--split", default="val", help="Dataset split (default: val)")
    p_eval.add_argument(
        "--samples", type=int, default=500, help="Number of eval images (default: 500)"
    )
    p_eval.add_argument("--no-cache", action="store_true", help="Bypass image cache")
    p_eval.add_argument("--output", help="Write accuracy JSON to this path")
    p_eval.set_defaults(func=cmd_evaluate)

    p_cmp = sub.add_parser(
        "compare-calibration",
        help="Quantize/diagnose/evaluate MinMax, Entropy and Percentile calibration",
    )
    p_cmp.add_argument("model", help="FP32 ONNX model path")
    p_cmp.add_argument(
        "--images-dir", required=True, help="Dataset root (Imagenette layout)"
    )
    p_cmp.add_argument("--calibration-split", default="train")
    p_cmp.add_argument("--calibration-samples", type=int, default=100)
    p_cmp.add_argument("--eval-split", default="val")
    p_cmp.add_argument("--eval-samples", type=int, default=500)
    p_cmp.add_argument("--threshold", type=float, default=30.0)
    p_cmp.add_argument("--op-types", nargs="+", default=None)
    p_cmp.add_argument("--work-dir", default=".")
    p_cmp.add_argument("--no-cache", action="store_true")
    p_cmp.add_argument("--output", help="Write calibration_comparison[] JSON array")
    p_cmp.add_argument("--details", help="Write detailed per-method JSON")
    p_cmp.set_defaults(func=cmd_compare_calibration)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
