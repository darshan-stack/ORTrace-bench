"""Quantization healing: exclude sensitive nodes and re-quantize.

Re-runs quantization with ``nodes_to_exclude`` set to the sensitive node
names found during diagnosis, then re-runs diagnosis to confirm recovery.
"""

from __future__ import annotations

import hashlib
import os
from typing import Optional, Sequence

from .diagnose import diagnose_model
from .quantize import QuantizeConfig, quantize_model


def _rewind(reader) -> None:
    rewind = getattr(reader, "rewind", None)
    if callable(rewind):
        rewind()


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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

    Refuses to write a model when `sensitive_nodes` is empty, and raises if
    the healed model is byte-identical to the input QDQ model (no node was
    actually excluded). Returns a dict with the heal config, model hashes and
    sizes, the before/after diagnosis summaries, and a boolean
    `accuracy_recovered` indicating whether the healed model's average SQNR
    meets the threshold.
    """
    if not sensitive_nodes:
        raise ValueError(
            "No sensitive nodes flagged; refusing to heal because the output "
            "would be a duplicate of the input QDQ model."
        )

    cfg = config or QuantizeConfig()
    heal_cfg = QuantizeConfig(
        algorithm=cfg.algorithm,
        weight_type=cfg.weight_type,
        activation_type=cfg.activation_type,
        calibration_sample_count=cfg.calibration_sample_count,
        calibration_source=cfg.calibration_source,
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

    qdq_hash = _sha256(qdq_model_path)
    healed_hash = _sha256(calibrated_qdq_path)
    if healed_hash == qdq_hash:
        # Do not leave a duplicate model behind when the output is a new path.
        if os.path.abspath(calibrated_qdq_path) != os.path.abspath(qdq_model_path):
            os.remove(calibrated_qdq_path)
        raise RuntimeError(
            "Healed model is byte-identical to the input QDQ model "
            f"(SHA-256 {healed_hash}); none of nodes_to_exclude "
            f"{list(sensitive_nodes)} changed the graph. Check that the node "
            "names exist in the FP32 model."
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
            "sensitivity_threshold_db": sensitivity_threshold_db,
            "algorithm": heal_cfg.algorithm,
            "calibration_sample_count": heal_cfg.calibration_sample_count,
            "calibration_source": heal_cfg.calibration_source,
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
        "models": {
            "qdq_model": qdq_model_path,
            "qdq_sha256": qdq_hash,
            "qdq_size_bytes": os.path.getsize(qdq_model_path),
            "healed_model": calibrated_qdq_path,
            "healed_sha256": healed_hash,
            "healed_size_bytes": os.path.getsize(calibrated_qdq_path),
        },
        "accuracy_recovered": recovered,
        "healed_model": calibrated_qdq_path,
    }
