"""Heal tests: excluded nodes stay in float, duplicate models are refused."""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.calibrate import CalibrationDataReader

from quantizer_py.cli import main as cli_main
from quantizer_py.heal import heal_model
from quantizer_py.quantize import QuantizeConfig, quantize_model


def _make_conv_chain(path: Path) -> None:
    rng = np.random.default_rng(0)
    w0 = rng.uniform(-0.5, 0.5, (2, 1, 3, 3)).astype(np.float32)
    w1 = rng.uniform(-0.5, 0.5, (2, 2, 3, 3)).astype(np.float32)
    nodes = [
        helper.make_node("Conv", ["x", "w0"], ["t0"], name="Conv_0", pads=[1, 1, 1, 1]),
        helper.make_node("Conv", ["t0", "w1"], ["y"], name="Conv_2", pads=[1, 1, 1, 1]),
    ]
    graph = helper.make_graph(
        nodes,
        "conv_chain",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4, 4])],
        initializer=[
            numpy_helper.from_array(w0, "w0"),
            numpy_helper.from_array(w1, "w1"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


class _Reader(CalibrationDataReader):
    def __init__(self, n: int = 8):
        self._n = n
        self._i = 0
        self._rng = np.random.default_rng(42)

    def get_next(self):
        if self._i >= self._n:
            return None
        self._i += 1
        return {"x": self._rng.uniform(-1, 1, (1, 1, 4, 4)).astype(np.float32)}

    def rewind(self) -> None:
        self._i = 0
        self._rng = np.random.default_rng(42)


class HealTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.fp32 = self.dir / "fp32.onnx"
        self.qdq = self.dir / "qdq.onnx"
        _make_conv_chain(self.fp32)
        quantize_model(
            str(self.fp32),
            str(self.qdq),
            _Reader(),
            QuantizeConfig(calibration_sample_count=8),
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_heal_excludes_node_and_differs_from_int8(self) -> None:
        healed = self.dir / "healed.onnx"
        result = heal_model(
            str(self.fp32),
            str(self.qdq),
            str(healed),
            _Reader(),
            sensitive_nodes=["Conv_0"],
            config=QuantizeConfig(calibration_sample_count=8),
            sensitivity_threshold_db=30.0,
        )
        self.assertEqual(result["heal_config"]["nodes_excluded"], ["Conv_0"])
        self.assertEqual(result["heal_config"]["excluded_count"], 1)
        self.assertNotEqual(
            result["models"]["healed_sha256"], result["models"]["qdq_sha256"]
        )
        self.assertEqual(
            result["models"]["healed_sha256"],
            hashlib.sha256(healed.read_bytes()).hexdigest(),
        )
        self.assertEqual(result["models"]["healed_size_bytes"], healed.stat().st_size)

        model = onnx.load(str(healed))
        nodes = {n.name: n for n in model.graph.node}
        inits = {i.name: i for i in model.graph.initializer}

        # Excluded Conv_0 must keep float inputs/weights, no QDQ around it.
        self.assertEqual(list(nodes["Conv_0"].input), ["x", "w0"])
        self.assertEqual(inits["w0"].data_type, TensorProto.FLOAT)
        self.assertNotIn("w0_quantized", inits)

        # Non-excluded Conv_2 must still be quantized (INT8 weight + DQ).
        conv2_w = nodes["Conv_2"].input[1]
        self.assertTrue(conv2_w.endswith("_DequantizeLinear_Output"), conv2_w)
        self.assertIn("w1_quantized", inits)
        self.assertEqual(inits["w1_quantized"].data_type, TensorProto.INT8)

    def test_empty_node_list_refuses_without_writing(self) -> None:
        healed = self.dir / "healed_empty.onnx"
        with self.assertRaises(ValueError):
            heal_model(
                str(self.fp32), str(self.qdq), str(healed), _Reader(), sensitive_nodes=[]
            )
        self.assertFalse(healed.exists())

    def test_unknown_node_is_caught_as_duplicate(self) -> None:
        healed = self.dir / "healed_unknown.onnx"
        with self.assertRaises(RuntimeError):
            heal_model(
                str(self.fp32),
                str(self.qdq),
                str(healed),
                _Reader(),
                sensitive_nodes=["NoSuchNode"],
                config=QuantizeConfig(calibration_sample_count=8),
            )
        self.assertFalse(healed.exists())

    def test_cli_exits_nonzero_when_nothing_flagged(self) -> None:
        healed = self.dir / "cli_healed.onnx"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main([
                "heal", str(self.fp32), str(self.qdq), str(healed),
                "--threshold", "-1000", "--calibration-samples", "4",
                "--calibration-source", "synthetic",
            ])
        self.assertEqual(code, 1)
        self.assertFalse(healed.exists())
        self.assertIn("No sensitive nodes flagged", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
