"""Quantization healing: exclude sensitive nodes and re-quantize.

Re-runs quantization with ``nodes_to_exclude`` set to the sensitive node
names found during diagnosis, then re-runs diagnosis to confirm recovery.
"""

from __future__ import annotations

from typing import Optional, Sequence

from .diagnose import diagnose_model
from .quantize import QuantizeConfig, quantize_model


def _rewind(reader) -> None:
    rewind = getattr(reader, "rewind", None)
    if callable(rewind):
        rewind()


def heal_model(
    fp32_model_path: str,
    qdq_model_path: str,
    calibrated_qdq_path: str,
    calibration_data_reader,
    sensitive_nodes: list[str],
    config: Optional[QuantizeConfig] = None,
    sensitivity_threshold_db: float = 30.0,
    op_types: Optional[Sequence[str]] = None,
) -> dict:
    """Re-quantize excluding `sensitive_nodes`, then diagnose the healed model.

    Returns a dict with the heal config, the before/after diagnosis summaries,
    and a boolean `accuracy_recovered` indicating whether the healed model's
    average SQNR meets the threshold.
    """
    cfg = config or QuantizeConfig()
    heal_cfg = QuantizeConfig(
        algorithm=cfg.algorithm,
        weight_type=cfg.weight_type,
        activation_type=cfg.activation_type,
        calibration_sample_count=cfg.calibration_sample_count,
        nodes_to_exclude=list(sensitive_nodes),
        op_types_to_quantize=cfg.op_types_to_quantize,
        extra_options=cfg.extra_options,
    )

    _rewind(calibration_data_reader)
    quantize_model(
        model_path=fp32_model_path,
        output_path=calibrated_qdq_path,
        calibration_data_reader=calibration_data_reader,
        config=heal_cfg,
    )

    _rewind(calibration_data_reader)
    before = diagnose_model(
        fp32_model_path, qdq_model_path, calibration_data_reader,
        sensitivity_threshold_db=sensitivity_threshold_db, op_types=op_types,
    )
    _rewind(calibration_data_reader)
    after = diagnose_model(
        fp32_model_path, calibrated_qdq_path, calibration_data_reader,
        sensitivity_threshold_db=sensitivity_threshold_db, op_types=op_types,
    )

    before_avg = before.get("avg_sqnr_db")
    after_avg = after.get("avg_sqnr_db")
    recovered = False
    if after_avg is not None:
        recovered = after_avg >= sensitivity_threshold_db

    return {
        "heal_config": {
            "nodes_excluded": list(sensitive_nodes),
            "excluded_count": len(sensitive_nodes),
            "algorithm": heal_cfg.algorithm,
            "calibration_sample_count": heal_cfg.calibration_sample_count,
        },
        "before": {
            "sensitive_node_count": before["sensitive_node_count"],
            "total_node_count": before["total_node_count"],
            "avg_sqnr_db": before_avg,
        },
        "after": {
            "sensitive_node_count": after["sensitive_node_count"],
            "total_node_count": after["total_node_count"],
            "avg_sqnr_db": after_avg,
        },
        "accuracy_recovered": recovered,
        "healed_model": calibrated_qdq_path,
    }
