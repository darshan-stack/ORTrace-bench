"""Quantization diagnosis: per-node SQNR, cosine similarity, MSE, min, max.

Adds the output tensor of every selected node (Conv, Gemm, MatMul, Add by
default) as a graph output in both the FP32 and the QDQ model, runs both on
the same inputs, and pairs tensors by node name.

Note: onnxruntime.quantization.qdq_loss_debug exists in the pinned ORT and
its collect_activations works, but create_activation_matching pairs tensors
by tensor name. quantize_static folds Clip/Relu into the activation range and
renames the tensor, so qdq tensor "317" (pre-Clip Conv_0 output) would be
paired with fp32 tensor "317" (post-Clip output) -- a semantic mismatch.
Pairing by node name avoids that.
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

DEFAULT_DIAGNOSE_OP_TYPES: tuple[str, ...] = ("Conv", "Gemm", "MatMul", "Add")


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
    return 10.0 * math.log10(signal_power / noise_power)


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


class _RunningMetrics:
    """Accumulates SQNR/cosine/MSE across samples for one node output."""

    __slots__ = ("signal", "noise", "dot", "dist_sq", "count", "min_val", "max_val")

    def __init__(self) -> None:
        self.signal = 0.0
        self.noise = 0.0
        self.dot = 0.0
        self.dist_sq = 0.0
        self.count = 0
        self.min_val: Optional[float] = None
        self.max_val: Optional[float] = None

    def update(self, reference: np.ndarray, distorted: np.ndarray) -> None:
        ref = reference.astype(np.float64).ravel()
        dist = distorted.astype(np.float64).ravel()
        if ref.shape != dist.shape:
            raise ValueError(f"shape mismatch: {ref.shape} vs {dist.shape}")
        diff = ref - dist
        self.signal += float(np.dot(ref, ref))
        self.noise += float(np.dot(diff, diff))
        self.dot += float(np.dot(ref, dist))
        self.dist_sq += float(np.dot(dist, dist))
        self.count += ref.size
        if ref.size:
            lo = float(np.min(dist))
            hi = float(np.max(dist))
            self.min_val = lo if self.min_val is None else min(self.min_val, lo)
            self.max_val = hi if self.max_val is None else max(self.max_val, hi)

    def sqnr_db(self) -> Optional[float]:
        if self.noise <= 1e-12:
            return None
        if self.signal <= 1e-12:
            return 0.0
        return 10.0 * math.log10(self.signal / self.noise)

    def cosine_sim(self) -> Optional[float]:
        denom = math.sqrt(self.signal * self.dist_sq)
        if denom <= 1e-12:
            return None
        return self.dot / denom

    def mse(self) -> Optional[float]:
        if self.count == 0:
            return None
        return self.noise / self.count


def _tensor_elem_types(model: onnx.ModelProto) -> dict[str, int]:
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
    except Exception:
        inferred = model
    types: dict[str, int] = {}
    for coll in (inferred.graph.input, inferred.graph.output, inferred.graph.value_info):
        for vi in coll:
            if vi.type.HasField("tensor_type"):
                types[vi.name] = vi.type.tensor_type.elem_type
    return types


def _paired_nodes(
    fp32_model: onnx.ModelProto,
    qdq_model: onnx.ModelProto,
    op_types: Sequence[str],
) -> list[tuple[str, str, str, str]]:
    """Return (node_name, op_type, fp32_output, qdq_output) for paired nodes."""
    qdq_nodes = {n.name: n for n in qdq_model.graph.node if n.name}
    pairs: list[tuple[str, str, str, str]] = []
    for node in fp32_model.graph.node:
        if node.op_type not in op_types or not node.name or not node.output:
            continue
        q = qdq_nodes.get(node.name)
        if q is None or q.op_type != node.op_type or not q.output:
            continue
        pairs.append((node.name, node.op_type, node.output[0], q.output[0]))
    return pairs


def _augment_model_with_outputs(
    model: onnx.ModelProto, tensor_names: Sequence[str], output_path: str
) -> None:
    elem_types = _tensor_elem_types(model)
    existing = {o.name for o in model.graph.output}
    for name in tensor_names:
        if name in existing:
            continue
        vi = helper.make_tensor_value_info(
            name, elem_types.get(name, TensorProto.FLOAT), None
        )
        model.graph.output.append(vi)
        existing.add(name)
    onnx.save(model, output_path)


def diagnose_model(
    fp32_model_path: str,
    qdq_model_path: str,
    calibration_data_reader,
    sensitivity_threshold_db: float = 30.0,
    op_types: Optional[Sequence[str]] = None,
) -> dict:
    """Run FP32 and QDQ models on the same inputs and compare per-node outputs.

    Only nodes of `op_types` present by name in both graphs are reported.
    Returns a report dict with layers[] and summary.
    """
    selected = tuple(op_types) if op_types else DEFAULT_DIAGNOSE_OP_TYPES
    fp32_model = onnx.load(fp32_model_path)
    qdq_model = onnx.load(qdq_model_path)
    pairs = _paired_nodes(fp32_model, qdq_model, selected)
    if not pairs:
        raise ValueError(
            "No matching nodes to diagnose. Ensure the QDQ model preserves FP32 "
            f"node names and contains nodes of types {list(selected)}."
        )

    fp32_tensors = [p[2] for p in pairs]
    qdq_tensors = [p[3] for p in pairs]
    accumulators = {p[0]: _RunningMetrics() for p in pairs}
    sample_count = 0

    with tempfile.TemporaryDirectory() as tmp:
        fp32_aug = os.path.join(tmp, "fp32_aug.onnx")
        qdq_aug = os.path.join(tmp, "qdq_aug.onnx")
        _augment_model_with_outputs(fp32_model, fp32_tensors, fp32_aug)
        _augment_model_with_outputs(qdq_model, qdq_tensors, qdq_aug)

        fp32_session = ort.InferenceSession(
            fp32_aug, providers=["CPUExecutionProvider"]
        )
        qdq_session = ort.InferenceSession(
            qdq_aug, providers=["CPUExecutionProvider"]
        )

        for inputs in calibration_data_reader:
            sample_count += 1
            fp32_outputs = fp32_session.run(fp32_tensors, inputs)
            qdq_outputs = qdq_session.run(qdq_tensors, inputs)
            for pair, f_out, q_out in zip(pairs, fp32_outputs, qdq_outputs):
                accumulators[pair[0]].update(f_out, q_out)

    if sample_count == 0:
        raise ValueError("Calibration data reader produced no samples.")

    layer_diagnostics: list[LayerDiagnostic] = []
    for name, op_type, _f_tensor, _q_tensor in pairs:
        acc = accumulators[name]
        ld = LayerDiagnostic(
            name=name,
            op_type=op_type,
            sqnr_db=acc.sqnr_db(),
            cosine_sim=acc.cosine_sim(),
            mse=acc.mse(),
            min_val=acc.min_val,
            max_val=acc.max_val,
        )
        ld.threshold_used = sensitivity_threshold_db
        if ld.sqnr_db is not None and ld.sqnr_db < sensitivity_threshold_db:
            ld.sensitive = True
        layer_diagnostics.append(ld)

    sensitive_count = sum(1 for ld in layer_diagnostics if ld.sensitive)
    sqnr_values = [ld.sqnr_db for ld in layer_diagnostics if ld.sqnr_db is not None]
    avg_sqnr = float(sum(sqnr_values) / len(sqnr_values)) if sqnr_values else None

    return {
        "sample_count": sample_count,
        "sensitivity_threshold_db": sensitivity_threshold_db,
        "diagnose_op_types": list(selected),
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
