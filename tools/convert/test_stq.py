"""Tests for the STQ codebooks (stq.py): the PAIR1 table's digest and tile decoding at every low rate.

    python3 -m unittest discover -s tools/convert -p 'test_stq.py'"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import stq  # noqa: E402


class StqTest(unittest.TestCase):
    def test_stq_weight_uses_f16_view(self) -> None:
        rng = np.random.default_rng(42)
        it, ot, n = 128 // 16, 128 // 16, 32
        trellis = rng.integers(0, 65536, size=(it, ot, n), dtype=np.uint16)
        suh = rng.normal(0, 0.1, size=(128,)).astype(np.float16)
        svh = rng.normal(0, 0.1, size=(128,)).astype(np.float16)
        w = stq.weight(trellis, suh, svh, n)
        self.assertEqual(w.shape, (128, 128))
        self.assertTrue(np.all(np.isfinite(w)))
        # Without .view('<f2'), raw uint16 bits would blow norm up by ~10^4
        self.assertLess(float(np.max(np.abs(w))), 20.0)

    def test_sub24_rates_decode(self) -> None:
        # Pinned legacy table digest must remain unchanged.
        self.assertEqual(stq.digest_of("pair1", stq.PAIR_N_LO, stq.PAIR_ROWS), "c089b4eb")
        rng = np.random.default_rng(99)
        suh = rng.normal(0, 0.1, size=(128,)).astype(np.float16)
        svh = rng.normal(0, 0.1, size=(128,)).astype(np.float16)
        for n in (16, 18, 20, 22):
            trellis = rng.integers(0, 65536, size=(8, 8, n), dtype=np.uint16)
            w = stq.weight(trellis, suh, svh, n)
            self.assertEqual(w.shape, (128, 128))
            self.assertTrue(np.all(np.isfinite(w)))
            self.assertLess(float(np.max(np.abs(w))), 20.0)


if __name__ == "__main__":
    unittest.main()
