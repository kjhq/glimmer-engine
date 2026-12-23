"""BF16 and E4M3 codes as float32 values."""
from __future__ import annotations

import sys

import numpy as np


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    if sys.byteorder == "little" and isinstance(u16, np.ndarray) and u16.size >= 131072 and u16.dtype == np.uint16:
        out = np.zeros(u16.shape, dtype=np.uint32)
        out.view(np.uint16)[..., 1::2] = u16
        return out.view(np.float32)
    out = u16.astype(np.uint32)
    out <<= np.uint32(16)
    return out.view(np.float32)


def _build_fp8_e4m3_table() -> np.ndarray:
    """All 256 E4M3 (finite-only, bias 7) codes as float32; the two NaN codes are NaN."""
    b = np.arange(256)
    sign = np.where(b >> 7, -1.0, 1.0)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e.astype(np.float64) - 7))
    v = np.where((e == 15) & (m == 7), np.nan, v)
    return (sign * v).astype(np.float32)


_FP8_E4M3_TABLE = _build_fp8_e4m3_table()


def fp8_e4m3_table() -> np.ndarray:
    """All 256 E4M3 (finite-only, bias 7) codes as float32; the two NaN codes are NaN."""
    return _FP8_E4M3_TABLE.copy()


# The IQ4_NL codebook: ggml's 16 fp4 values, one signed fp16 scale per 32 values (see iq4_nl).
