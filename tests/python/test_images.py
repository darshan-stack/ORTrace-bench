"""Tests for real-image preprocessing, Wilson CI, calibration reader, accuracy."""

from __future__ import annotations

import io
import json
import contextlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from quantizer_py.cli import main as cli_main
from quantizer_py.images import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ImageCalibrationReader,
    evaluate_accuracy,
    preprocess_uint8,
    select_image_paths,
    wilson_interval,
)


def _make_logit_model(path: Path) -> None:
    # logits = x @ [[1,0,0],[0,1,0]] -> [x0, x1, 0]
    w = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "W"], ["logits"], name="MatMul_0")],
        "logit_model",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3])],
        initializer=[numpy_helper.from_array(w, "W")],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(path))


class WilsonTest(unittest.TestCase):
    def test_known_intervals(self) -> None:
        cases = [
            (50, 100, 0.403832, 0.596168),
            (0, 1, 0.0, 0.793451),
            (1, 1, 0.206549, 1.0),
            (2, 4, 0.150039, 0.849961),
            (0, 10, 0.0, 0.277533),
            (10, 10, 0.722467, 1.0),
        ]
        for k, n, lo, hi in cases:
            got_lo, got_hi = wilson_interval(k, n)
            self.assertAlmostEqual(got_lo, lo, places=5, msg=(k, n))
            self.assertAlmostEqual(got_hi, hi, places=5, msg=(k, n))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            wilson_interval(0, 0)
        with self.assertRaises(ValueError):
            wilson_interval(3, 2)


class PreprocessTest(unittest.TestCase):
    def test_uint8_to_nchw_normalized(self) -> None:
        img = np.zeros((224, 224, 3), dtype=np.uint8)
        img[:, :, 0] = 255
        out = preprocess_uint8(img)
        self.assertEqual(out.shape, (1, 3, 224, 224))
        self.assertEqual(out.dtype, np.float32)
        expected_c0 = (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
        expected_c1 = (0.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1]
        self.assertAlmostEqual(float(out[0, 0, 0, 0]), float(expected_c0), places=5)
        self.assertAlmostEqual(float(out[0, 1, 0, 0]), float(expected_c1), places=5)


class CalibrationReaderTest(unittest.TestCase):
    def test_yields_normalized_images_and_rewinds(self) -> None:
        images = np.zeros((2, 224, 224, 3), dtype=np.uint8)
        images[1] = 255
        reader = ImageCalibrationReader(images, "input")
        first = reader.get_next()
        self.assertEqual(list(first), ["input"])
        self.assertEqual(first["input"].shape, (1, 3, 224, 224))
        self.assertLess(float(first["input"][0, 0, 0, 0]), -1.0)
        second = reader.get_next()
        self.assertGreater(float(second["input"][0, 0, 0, 0]), 1.0)
        self.assertIsNone(reader.get_next())
        reader.rewind()
        again = reader.get_next()
        np.testing.assert_array_equal(again["input"], first["input"])


class AccuracyTest(unittest.TestCase):
    def test_top1_and_wilson_on_tiny_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "logits.onnx"
            _make_logit_model(model)
            x = np.array(
                [[[5.0, 1.0]], [[1.0, 5.0]], [[0.0, 0.0]], [[1.0, 2.0]]],
                dtype=np.float32,
            ).reshape(4, 1, 2)
            labels = np.array([0, 0, 1, 1], dtype=np.int32)
            result = evaluate_accuracy(str(model), x, labels, preprocess=None)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["samples"], 4)
        self.assertAlmostEqual(result["top1"], 0.5)
        self.assertEqual(result["class_indices"], [0, 1])
        lo, hi = wilson_interval(2, 4)
        self.assertAlmostEqual(result["ci95_wilson"][0], lo)
        self.assertAlmostEqual(result["ci95_wilson"][1], hi)

    def test_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_accuracy("unused.onnx", np.zeros((1, 224, 224, 3), np.uint8), np.array([0, 1]))


class DatasetSelectionTest(unittest.TestCase):
    def test_select_image_paths_round_robin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for synset in ("n01440764", "n02102040"):
                d = Path(tmp) / "train" / synset
                d.mkdir(parents=True)
                for i in range(3):
                    (d / f"{synset}_{i}.JPEG").write_bytes(b"")
            selected = select_image_paths(tmp, "train", 4)
        self.assertEqual(len(selected), 4)
        self.assertEqual([label for _, label in selected], [0, 217, 0, 217])
        self.assertEqual([Path(p).name for p, _ in selected],
                         ["n01440764_0.JPEG", "n02102040_0.JPEG",
                          "n01440764_1.JPEG", "n02102040_1.JPEG"])

    def test_missing_images_dir_is_clear_cli_error(self) -> None:
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "logits.onnx"
            _make_logit_model(model)
            out = Path(tmp) / "out.onnx"
            with contextlib.redirect_stdout(buf):
                code = cli_main(["quantize", str(model), str(out)])
        self.assertEqual(code, 1)
        self.assertIn("--images-dir is required", buf.getvalue())
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
