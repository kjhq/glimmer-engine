"""MXFP8 rows (fp8_fp4_codecs.py) against a plain float64 reference, bit for bit.

    python3 -m unittest discover -s tools/convert -p 'test_mxfp8.py'"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import model_sections as S  # noqa: E402
from checkpoint_file import E4M3  # noqa: E402
from fp8_fp4_codecs import mxfp8_scaled  # noqa: E402

UE4M3 = E4M3[:127].astype(np.float64)     # the finite non-negative codes, ascending


def _ref_ue4m3_round(x: np.ndarray) -> np.ndarray:
    ue64 = UE4M3
    x64 = np.minimum(np.asarray(x, dtype=np.float64), 448.0)
    i = np.clip(np.searchsorted(ue64, x64), 1, 126)
    lo, hi = ue64[i - 1], ue64[i]
    up = (x64 - lo > hi - x64) | ((x64 - lo == hi - x64) & (i % 2 == 0))
    return np.where(up, i, i - 1).astype(np.uint8)


def _ref_e4m3_round(x: np.ndarray) -> np.ndarray:
    c = _ref_ue4m3_round(np.abs(x))
    return c | np.where((x < 0) & (c > 0), 0x80, 0).astype(np.uint8)


def _ref_mxfp8_matrix(x: np.ndarray) -> bytes:
    rows, K = x.shape
    b = x.reshape(rows, K // 32, 32).astype(np.float64)
    amax = np.abs(b).max(axis=2)
    e = np.frexp(amax / 448.0)[1].astype(np.int64)
    e = np.where(amax <= np.ldexp(448.0, e - 1), e - 1, e)
    e = np.where(amax > np.ldexp(448.0, e), e + 1, e)
    e = np.clip(np.where(amax > 0, e, -127), -127, 127)
    codes = _ref_e4m3_round(np.ldexp(b, -e[:, :, None])).reshape(rows, K)
    # a block of 128 values: the 4 scale bytes of its 32-value sub-blocks, then the 128 codes
    scales = (e + 127).astype(np.uint8).reshape(rows, K // 128, 4)
    return np.concatenate([scales, codes.reshape(rows, K // 128, 128)], axis=2).tobytes()


class Mxfp8Test(unittest.TestCase):
    def test_mxfp8_bit_exact(self):
        rng = np.random.default_rng(23)
        # Float32: multi-chunk (> 131072 elems), zero rows/blocks, -0.0, subnormals, 448*2^k +- 1 ULP, overflow.
        x32 = (rng.standard_normal((1040, 256)) * 0.1).astype(np.float32)
        x32[0, :] = 0.0
        x32[1, :32] = -0.0
        x32[2, :32] = np.float32(2.0 ** -149)
        x32[2, 32:64] = np.float32(-2.0 ** -130)
        x32[2, 64:96] = np.float32(2.0 ** -126)
        b_edge = np.float32(448.0 * (2.0 ** -127))
        x32[3, 0] = np.nextafter(b_edge, np.float32(0.0))
        x32[3, 32] = b_edge
        x32[3, 64] = np.nextafter(b_edge, np.float32(np.inf))
        x32[4, 0] = np.nextafter(np.float32(448.0), np.float32(0.0))
        x32[4, 32] = np.float32(448.0)
        x32[4, 64] = np.nextafter(np.float32(448.0), np.float32(np.inf))
        x32[5, :32] = np.float32(3.4028235e38)
        x32[5, 32:64] = np.float32(-3.4028235e38)
        self.assertEqual(mxfp8_scaled(x32, None), _ref_mxfp8_matrix(x32))
        self.assertEqual(mxfp8_scaled(x32[::2], None), _ref_mxfp8_matrix(x32[::2]))
        self.assertEqual(mxfp8_scaled(x32[:4, :].astype(">f4"), None), _ref_mxfp8_matrix(x32[:4, :].astype(">f4")))

        # Non-finite values (NaN / +-inf) are rejected cleanly with ConvertError in both dtypes.
        for dt in (np.float32, np.float64):
            for bad in (np.inf, -np.inf, np.nan, -np.nan):
                m = np.full((2, 128), 0.1, dtype=dt)
                m[1, 37] = dt(bad)
                with self.assertRaisesRegex(S.ConvertError, "non-finite"):
                    mxfp8_scaled(m, None)


if __name__ == "__main__":
    unittest.main()
