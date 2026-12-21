"""Per-node diagnose tests on a tiny 2-node ONNX fixture with known SQNR."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.calibrate import CalibrationDataReader

from quantizer_py.diagnose import diagnose_model


def _make_add_chain(path: Path, const_a: float, const_b: float) -> None:
    """x -> Add_a(+const_a) -> t1 -> Add_b(+const_b) -> y."""
    nodes = [
        helper.make_node("Add", ["x", "const_a"], ["t1"], name="Add_a"),
        helper.make_node("Add", ["t1", "const_b"], ["y"], name="Add_b"),
    ]
    inits = [
        numpy_helper.from_array(np.array([const_a], dtype=np.float32), "const_a"),
        numpy_helper.from_array(np.array([const_b], dtype=np.float32), "const_b"),
    ]
    graph = helper.make_graph(
        nodes,
        "add_chain",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


class _FixedReader(CalibrationDataReader):
    def __init__(self, feeds: dict[str, np.ndarray]):
        self._feeds = feeds
        self._done = False

    def get_next(self):
        if self._done:
            return None
        self._done = True
        return {k: v.copy() for k, v in self._feeds.items()}


class DiagnosePerNodeTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.fp32 = tmp / "fp32.onnx"
        self.qdq = tmp / "qdq.onnx"
        # Distortion: Add_a output is offset by -0.5; Add_b adds the same 2.0.
        _make_add_chain(self.fp32, const_a=1.0, const_b=2.0)
        _make_add_chain(self.qdq, const_a=0.5, const_b=2.0)
        self.x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_reports_real_node_names_with_known_sqnr(self) -> None:
        result = diagnose_model(
            str(self.fp32),
            str(self.qdq),
            _FixedReader({"x": self.x}),
            sensitivity_threshold_db=30.0,
        )
        self.assertEqual(result["sample_count"], 1)
        self.assertEqual(result["total_node_count"], 2)
        layers = result["layers"]
        self.assertEqual([l["name"] for l in layers], ["Add_a", "Add_b"])
        self.assertEqual([l["op_type"] for l in layers], ["Add", "Add"])

        # Add_a: ref=x+1=[2,3,4,5], dist=x+0.5=[1.5,2.5,3.5,4.5]
        a = layers[0]
        self.assertAlmostEqual(a["sqnr_db"], 10.0 * math.log10(54.0), places=5)
        self.assertAlmostEqual(a["mse"], 0.25, places=6)
        self.assertAlmostEqual(a["cosine_sim"], 47.0 / math.sqrt(54.0 * 41.0), places=6)
        self.assertAlmostEqual(a["min_val"], 1.5, places=6)
        self.assertAlmostEqual(a["max_val"], 4.5, places=6)
        self.assertTrue(a["sensitive"])
        self.assertEqual(a["threshold_used"], 30.0)

        # Add_b: ref=x+3=[4,5,6,7], dist=x+2.5=[3.5,4.5,5.5,6.5]
        b = layers[1]
        self.assertAlmostEqual(b["sqnr_db"], 10.0 * math.log10(126.0), places=5)
        self.assertAlmostEqual(b["mse"], 0.25, places=6)
        self.assertAlmostEqual(b["cosine_sim"], 115.0 / math.sqrt(126.0 * 105.0), places=6)
        self.assertAlmostEqual(b["min_val"], 3.5, places=6)
        self.assertAlmostEqual(b["max_val"], 6.5, places=6)
        self.assertTrue(b["sensitive"])

        self.assertEqual(result["sensitive_node_count"], 2)
        self.assertAlmostEqual(
            result["avg_sqnr_db"],
            (10.0 * math.log10(54.0) + 10.0 * math.log10(126.0)) / 2.0,
            places=5,
        )

    def test_threshold_controls_sensitivity(self) -> None:
        result = diagnose_model(
            str(self.fp32),
            str(self.qdq),
            _FixedReader({"x": self.x}),
            sensitivity_threshold_db=10.0,
        )
        self.assertEqual(result["sensitive_node_count"], 0)
        self.assertTrue(all(not l["sensitive"] for l in result["layers"]))
        self.assertTrue(all(l["threshold_used"] == 10.0 for l in result["layers"]))

    def test_no_matching_nodes_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "no_match.onnx"
            _make_add_chain(other, const_a=1.0, const_b=2.0)
            model = onnx.load(str(other))
            for node in model.graph.node:
                node.name = node.name + "_renamed"
            onnx.save(model, str(other))
            with self.assertRaises(ValueError):
                diagnose_model(
                    str(self.fp32), str(other), _FixedReader({"x": self.x})
                )


if __name__ == "__main__":
    unittest.main()
