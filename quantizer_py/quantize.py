"""Static post-training quantization (PTQ) to QDQ ONNX models.

Uses onnxruntime.quantization.quantize_static with QDQ format.
Supported calibration algorithms: MinMax, Entropy, Percentile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import onnx
from onnxruntime.quantization import (
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)


@dataclass
class QuantizeConfig:
    algorithm: str = "MinMax"            # MinMax | Entropy | Percentile
    weight_type: str = "QInt8"           # QInt8 | QUInt8
    activation_type: str = "QInt8"       # QInt8 | QUInt8
    calibration_sample_count: int = 100
    calibration_source: str = "synthetic"  # synthetic | images
    nodes_to_exclude: list[str] = field(default_factory=list)
    op_types_to_quantize: Optional[list[str]] = None
    extra_options: dict = field(default_factory=dict)


def _calibration_method(name: str) -> CalibrationMethod:
    table = {
        "MinMax": CalibrationMethod.MinMax,
        "Entropy": CalibrationMethod.Entropy,
        "Percentile": CalibrationMethod.Percentile,
    }
    try:
        return table[name]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported calibration algorithm '{name}'. "
            f"Expected one of: {', '.join(table)}."
        ) from exc


def _quant_type(name: str) -> QuantType:
    table = {"QInt8": QuantType.QInt8, "QUInt8": QuantType.QUInt8}
    try:
        return table[name]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported quant type '{name}'. Expected one of: QInt8, QUInt8."
        ) from exc


def quantize_model(
    model_path: str,
    output_path: str,
    calibration_data_reader,
    config: Optional[QuantizeConfig] = None,
) -> dict:
    """Quantize `model_path` to a QDQ model at `output_path`.

    `calibration_data_reader` must be an onnxruntime CalibrationDataReader
    yielding input feeds for calibration. Returns a record dict with the
    configuration used (for inclusion in the report).
    """
    cfg = config or QuantizeConfig()
    calib_method = _calibration_method(cfg.algorithm)
    q_weight = _quant_type(cfg.weight_type)
    q_activation = _quant_type(cfg.activation_type)

    quantize_static(
        model_input=model_path,
        model_output=output_path,
        calibration_data_reader=calibration_data_reader,
        quant_format=QuantFormat.QDQ,
        weight_type=q_weight,
        activation_type=q_activation,
        calibrate_method=calib_method,
        nodes_to_exclude=cfg.nodes_to_exclude or None,
        op_types_to_quantize=cfg.op_types_to_quantize,
        extra_options=cfg.extra_options or None,
    )

    return {
        "algorithm": cfg.algorithm,
        "weight_type": cfg.weight_type,
        "activation_type": cfg.activation_type,
        "calibration_sample_count": cfg.calibration_sample_count,
        "calibration_source": cfg.calibration_source,
        "nodes_to_exclude": list(cfg.nodes_to_exclude),
        "op_types_to_quantize": cfg.op_types_to_quantize,
        "format": "QDQ",
        "output_model": output_path,
    }
