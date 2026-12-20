"""Unit tests for quantizer_py numeric helpers (no model files needed)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from quantizer_py.diagnose import _cosine_similarity, _mse, _sqnr_db


class QuantizerHelpersTest(unittest.TestCase):
    def test_sqnr_identical_is_none(self) -> None:
        ref = np.array([1.0, 2.0], dtype=np.float32)
        self.assertIsNone(_sqnr_db(ref, ref.copy()))

    def test_sqnr_known_value(self) -> None:
        ref = np.array([2.0, 0.0])
        dist = np.array([1.0, 0.0])
        # signal=4, noise=1 -> 10*log10(4)
        self.assertAlmostEqual(_sqnr_db(ref, dist), 10.0 * math.log10(4.0), places=9)

    def test_cosine_similarity(self) -> None:
        a = np.array([1.0, 0.0])
        self.assertAlmostEqual(_cosine_similarity(a, a), 1.0)
        self.assertAlmostEqual(_cosine_similarity(a, np.array([0.0, 1.0])), 0.0)
        self.assertIsNone(_cosine_similarity(a, np.zeros(2)))

    def test_mse(self) -> None:
        ref = np.array([1.0, 2.0, 3.0])
        dist = np.array([2.0, 2.0, 1.0])
        self.assertAlmostEqual(_mse(ref, dist), (1.0 + 0.0 + 4.0) / 3.0)


if __name__ == "__main__":
    unittest.main()
