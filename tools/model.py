"""Bit-exact classical model of a no-Newton invsqrt: normalize -> table index -> fixed-point Horner.

x in [1, MAX_X]. Normalize: xn = x * 4^s with xn in [2^20, 2^22) (22-bit), u = xn / 2^20 in [1, 4).
Then 1/sqrt(x) = 2^(s-10) / sqrt(u). We compute y ~ 1/sqrt(u) in fixed point:
  index = top (2 + m) bits of xn  -> 3 * 2^m pieces of width 2^-m in u
  d     = remaining low bits of xn, as a fraction in [0, 2^-m)
  y     = c0 + d*(c1 + d*(c2 + d*c3))   (Horner, each product truncated to a set width)
The phase is y * 2^(s-10); the check is the official one: |phase - 1/sqrt(x)| <= 2^-24 / sqrt(x),
i.e. relative error of y vs 1/sqrt(u) <= 2^-24 (s cancels). Only xn matters, so we test every
reachable xn once (3 * 2^20 values), which covers every x.
"""
from __future__ import annotations

import argparse
import numpy as np

MAX_X = 3 * (2**10 - 2) ** 2


def reachable_xn() -> np.ndarray:
    xn = np.arange(1 << 20, 1 << 22, dtype=np.int64)
    # xn is reachable iff some x <= MAX_X maps to it: x = xn >> 2s exactly (low 2s bits zero).
    ok = xn <= MAX_X  # s = 0
    for s in range(1, 11):
        ok |= ((xn & ((1 << 2 * s) - 1)) == 0) & ((xn >> 2 * s) >= 1) & ((xn >> 2 * s) <= MAX_X)
    return xn[ok]


def fit_coeffs(m: int, deg: int) -> np.ndarray:
    """Per-piece polynomial in d (d in [0, 2^-m)) fitted to 1/sqrt(u) minimizing relative error
    (weighted least squares at Chebyshev nodes, a close stand-in for minimax)."""
    n_pieces = 3 << m
    C = np.zeros((n_pieces, deg + 1))
    h = 2.0 ** -m
    k = np.arange(4 * deg + 8)
    t = (np.cos((2 * k + 1) * np.pi / (2 * len(k))) + 1) / 2 * h
    for i in range(n_pieces):
        u0 = 1 + i * h
        f = (u0 + t) ** -0.5
        A = np.vander(t, deg + 1, increasing=True) / f[:, None]
        C[i] = np.linalg.lstsq(A, np.ones_like(t), rcond=None)[0]
    return C


def evaluate(m: int, deg: int, coef_bits: list[int], d_bits: int, acc_bits: list[int],
             xn: np.ndarray, C: np.ndarray) -> tuple[float, np.ndarray]:
    """Fixed-point Horner. coef_bits[k]: fractional bits of c_k. d keeps its top d_bits bits
    (as a fraction with d_bits + m fractional bits). acc_bits[j]: fractional bits kept after the
    j-th multiply. Returns (max relative error, y as float)."""
    idx = (xn >> (20 - m)) - (1 << m)            # 0 .. 3*2^m - 1
    low = xn & ((1 << (20 - m)) - 1)             # 20-m bits, d = low / 2^20
    fd = m + d_bits                              # fractional bits of d
    dq = low >> max(0, (20 - m) - d_bits)        # truncate d to d_bits significant bits
    if d_bits > 20 - m:
        dq = low << (d_bits - (20 - m))
    qc = [np.round(C[:, k] * 2.0 ** coef_bits[k]).astype(np.int64) for k in range(deg + 1)]
    acc = qc[deg][idx]
    fa = coef_bits[deg]
    for j, k in enumerate(range(deg - 1, -1, -1)):
        prod = acc * dq                           # fractional bits fa + fd
        keep = acc_bits[j]
        prod >>= (fa + fd - keep)                 # truncate (floor) to `keep` fractional bits
        ck = qc[k][idx]
        shift = coef_bits[k] - keep
        acc = prod + (ck >> shift if shift >= 0 else ck << -shift)
        fa = keep
    y = acc.astype(np.float64) / 2.0 ** fa
    exact = 2.0 ** 10 / np.sqrt(xn.astype(np.float64))
    rel = np.abs(y / exact - 1)
    return float(rel.max()), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--m', type=int, default=4)
    ap.add_argument('--deg', type=int, default=3)
    args = ap.parse_args()
    xn = reachable_xn()
    print(f'reachable xn: {len(xn):,}')
    C = fit_coeffs(args.m, args.deg)
    big = [40] * (args.deg + 1)
    e, _ = evaluate(args.m, args.deg, big, 20 - args.m, [40] * args.deg, xn, C)
    print(f'm={args.m} deg={args.deg} pieces={3 << args.m}: approximation-only max rel err '
          f'{e:.3e} = 2^{np.log2(e):.2f}  (limit 2^-24)')


if __name__ == '__main__':
    main()
