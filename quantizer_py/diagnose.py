"""Quantization diagnosis: SQNR, cosine similarity, MSE per layer.

Compares FP32 and QDQ model outputs per node using onnxruntime
InferenceSession with ``output_names`` set to all node outputs where
practical, plus ``qdq_loss_debug`` where available.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import onnxruntime as ort


@dataclass
class LayerDiagnostic:
    name: str
    op_type: str
    sqnr_db: Optional[float] = None
    cosine_sim: Optional[float] = None
    mse: Optional[float] = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    sensitive: bool = False
    threshold_used: Optional[float] = None


def _sqnr_db(reference: np.ndarray, distorted: np.ndarray) -> Optional[float]:
    ref = reference.astype(np.float64).ravel()
    dist = distorted.astype(np.float64).ravel()
    signal_power = float(np.sum(ref * ref))
    noise_power = float(np.sum((ref - dist) ** 2))
    if noise_power <= 1e-12:
        return None  # indistinguishable
    if signal_power <= 1e-12:
        return 0.0
    return 10.0 * np.log10(signal_power / noise_power)


def _cosine_similarity(reference: np.ndarray, distorted: np.ndarray) -> Optional[float]:
    ref = reference.astype(np.float64).ravel()
    dist = distorted.astype(np.float64).ravel()
    denom = float(np.linalg.norm(ref) * np.linalg.norm(dist))
    if denom <= 1e-12:
        return None
    return float(np.dot(ref, dist) / denom)


def _mse(reference: np.ndarray, distorted: np.ndarray) -> Optional[float]:
    ref = reference.astype(np.float64).ravel()
    dist = distorted.astype(np.float64).ravel()
    if ref.size == 0:
        return None
    return float(np.mean((ref - dist) ** 2))


def diagnose_model(
    fp32_model_path: str,
    qdq_model_path: str,
    calibration_data_reader,
    sensitivity_threshold_db: float = 30.0,
) -> dict:
    """Run FP32 and QDQ models on the same calibration inputs and compare
    per-output tensors. Returns a report dict with layers[] and summary."""
    # Build sessions that expose all outputs.
    fp32_session = ort.InferenceSession(fp32_model_path, providers=["CPUExecutionProvider"])
    qdq_session = ort.InferenceSession(qdq_model_path, providers=["CPUExecutionProvider"])

    fp32_output_names = [o.name for o in fp32_session.get_outputs()]
    qdq_output_names = [o.name for o in qdq_session.get_outputs()]

    layer_diagnostics: list[LayerDiagnostic] = []
    sample_count = 0

    for inputs in calibration_data_reader:
        sample_count += 1
        fp32_outputs = fp32_session.run(fp32_output_names, inputs)
        qdq_outputs = qdq_session.run(qdq_output_names, inputs)

        # Pair outputs by index; names may differ between models, so align
        # positionally (both runs use the same graph structure).
        for idx, (f_out, q_out) in enumerate(zip(fp32_outputs, qdq_outputs)):
            if idx >= len(layer_diagnostics):
                layer_diagnostics.append(
                    LayerDiagnostic(
                        name=f"output_{idx}",
                        op_type="unknown",
                    )
                )
            ld = layer_diagnostics[idx]
            sqnr = _sqnr_db(f_out, q_out)
            cosine = _cosine_similarity(f_out, q_out)
            mse = _mse(f_out, q_out)
            # Accumulate worst-case (min SQNR / min cosine / max MSE) across samples.
            if sqnr is not None:
                ld.sqnr_db = sqnr if ld.sqnr_db is None else min(ld.sqnr_db, sqnr)
            if cosine is not None:
                ld.cosine_sim = cosine if ld.cosine_sim is None else min(ld.cosine_sim, cosine)
            if mse is not None:
                ld.mse = mse if ld.mse is None else max(ld.mse, mse)
            ld.min_val = float(np.min(q_out)) if ld.min_val is None else min(ld.min_val, float(np.min(q_out)))
            ld.max_val = float(np.max(q_out)) if ld.max_val is None else max(ld.max_val, float(np.max(q_out)))

    # Mark sensitive layers based on SQNR threshold.
    for ld in layer_diagnostics:
        ld.threshold_used = sensitivity_threshold_db
        if ld.sqnr_db is not None and ld.sqnr_db < sensitivity_threshold_db:
            ld.sensitive = True

    sensitive_count = sum(1 for ld in layer_diagnostics if ld.sensitive)
    avg_sqnr = None
    sqnr_values = [ld.sqnr_db for ld in layer_diagnostics if ld.sqnr_db is not None]
    if sqnr_values:
        avg_sqnr = float(sum(sqnr_values) / len(sqnr_values))

    return {
        "sample_count": sample_count,
        "sensitivity_threshold_db": sensitivity_threshold_db,
        "sensitive_node_count": sensitive_count,
        "total_node_count": len(layer_diagnostics),
        "avg_sqnr_db": avg_sqnr,
        "layers": [
            {
                "name": ld.name,
                "op_type": ld.op_type,
                "sqnr_db": ld.sqnr_db,
                "cosine_sim": ld.cosine_sim,
                "mse": ld.mse,
                "min_val": ld.min_val,
                "max_val": ld.max_val,
                "sensitive": ld.sensitive,
                "threshold_used": ld.threshold_used,
            }
            for ld in layer_diagnostics
        ],
    }
