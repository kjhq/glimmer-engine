"""Bit-exact IEEE-754 E4M3 rounding and MXFP8 rows."""
from __future__ import annotations

import numpy as np

import model_sections as S


def _e4m3_f32_into(flat: np.ndarray, out: np.ndarray, mag_buf: np.ndarray, tmp_buf: np.ndarray,
                   lsb_buf: np.ndarray, sub_buf: np.ndarray, keep_neg_zero: bool = False) -> None:
    """Native contiguous float32 1D `flat` -> E4M3FN codes in `out` via IEEE-754 RNE bit rounding."""
    n = flat.size
    step = mag_buf.size
    abs_mask = np.uint32(0x7FFFFFFF)
    inf_u = np.uint32(0x7F800000)
    max_u = np.uint32(0x43E00000)      # 448.0
    min_norm = np.uint32(0x3C800000)   # 2^-6: smallest normal E4M3 value
    bias_rne = np.uint32(0x3BF80001)   # (120 << 23) - ((1 << 19) - 1): exponent rebias plus RNE half-ULP - 1
    sh = np.uint32(20)
    sh_s = np.uint32(24)
    one = np.uint32(1)
    sign_u = np.uint32(0x80)
    scale_sub = np.float32(512.0)
    for i in range(0, n, step):
        j = min(i + step, n)
        k = j - i
        u = flat[i:j].view(np.uint32)
        m = mag_buf[:k]
        t = tmp_buf[:k]
        l = lsb_buf[:k]
        b = sub_buf[:k]
        o = out[i:j]
        np.bitwise_and(u, abs_mask, out=m)
        np.minimum(m, max_u, out=t)
        np.right_shift(t, sh, out=l)
        l &= one
        t -= bias_rne
        t += l
        t >>= sh
        np.right_shift(u, sh_s, out=l)
        l &= sign_u
        t |= l
        np.copyto(o, t, casting="unsafe")
        np.less(m, min_norm, out=b)
        if b.any():
            sc = np.rint(m[b].view(np.float32) * scale_sub).astype(np.uint8)
            sb = ((u[b] >> sh_s) & sign_u).astype(np.uint8)
            o[b] = sc | sb if keep_neg_zero else sc | np.where(sc != 0, sb, np.uint8(0))
        np.greater(m, inf_u, out=b)
        if b.any():
            o[b] = np.uint8(0x7D) | ((u[b] >> sh_s) & sign_u).astype(np.uint8) if keep_neg_zero else np.uint8(0x7D)


def mxfp8_scaled(x: np.ndarray, scales: np.ndarray | None) -> bytes:
    """[rows][K] values as MXFP8 (type 46). `scales` [rows][K/32] power-of-two FP32 scales (the release's), or None for
    the smallest power of two that brings each 32 values' largest magnitude within E4M3's 448. Codes round to nearest
    even, saturating at 448."""
    rows, K = x.shape
    if K % 128:
        raise S.ConvertError(f"an MXFP8 matrix has a multiple of 128 columns, not {K}")
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(rows, K // 32, 32)
    if not np.isfinite(b).all():
        raise S.ConvertError("non-finite weight")
    if scales is None:
        amax = np.abs(b).max(axis=2)
        au = amax.view(np.uint32)
        exp = (au >> np.uint32(23)).astype(np.int32)
        mant = au & np.uint32(0x7FFFFF)
        e = np.where(exp > 0, exp - 135 + (mant > np.uint32(0x600000)), -127)
        e = np.clip(e, -127, 127)
    else:
        s = np.ascontiguousarray(scales, dtype=np.float32).reshape(rows, K // 32)
        bits = s.view(np.uint32)
        exp = bits >> np.uint32(23)
        if ((bits & np.uint32(0x807FFFFF)) != 0).any() or (exp == 0).any() or (exp == 255).any():
            raise S.ConvertError("an MXFP8 scale is not a positive power of two")
        e = exp.astype(np.int32) - 127
    work = np.ldexp(b, -e[:, :, None]).astype(np.float32)
    np.clip(work, -448.0, 448.0, out=work)
    flat = work.reshape(-1)
    codes = np.empty(flat.size, dtype=np.uint8)
    step = min(flat.size, 1 << 16)
    _e4m3_f32_into(flat, codes, np.empty(step, np.uint32), np.empty(step, np.uint32), np.empty(step, np.uint32),
                   np.empty(step, np.bool_), keep_neg_zero=False)
    out = np.empty((rows, K // 128, 132), dtype=np.uint8)
    out[:, :, :4] = (e + 127).astype(np.uint8).reshape(rows, K // 128, 4)
    out[:, :, 4:] = codes.reshape(rows, K // 128, 128)
    return out.tobytes()
