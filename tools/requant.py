"""Re-quantize Givens-tree unit vectors to fewer angle bits by coordinate descent.

Each row is a unit vector u = G_74(theta_74) ... G_0(theta_0) e_0 on a fixed tree. Rounding every
angle independently compounds errors along the chain; here each angle in turn is set to the
value on the coarse grid that minimizes ||u_hat - target||, holding the others fixed, for a few
sweeps. Candidates are a small window of grid values around the current one.
"""
from __future__ import annotations

import numpy as np


def rotate(vecs: np.ndarray, theta: np.ndarray, p: int, c: int) -> None:
    """In place: (v_p, v_c) <- (cos v_p - sin v_c, sin v_p + cos v_c). Broadcasts over leading dims."""
    vp, vc = vecs[..., p].copy(), vecs[..., c]
    cs, sn = np.cos(theta), np.sin(theta)
    vecs[..., p] = cs * vp - sn * vc
    vecs[..., c] = sn * vp + cs * vc


def decode(words: np.ndarray, tree: np.ndarray, bits: int) -> np.ndarray:
    n = words.shape[1] + 1
    v = np.zeros(words.shape[:-1] + (n,))
    v[..., 0] = 1.0
    th = np.pi * words / (1 << (bits - 1))
    for t, (p, c) in enumerate(tree):
        rotate(v, th[..., t], p, c)
    return v


def requantize(target: np.ndarray, start_words: np.ndarray, tree: np.ndarray, bits: int,
               window: int = 3, sweeps: int = 3, verbose: bool = True) -> np.ndarray:
    """target: (M, N) unit vectors. start_words: (M, N-1) ints on the `bits` grid."""
    M, N = target.shape
    words = start_words.copy() % (1 << bits)
    deltas = np.arange(-window, window + 1)
    K = len(deltas)
    for sw in range(sweeps):
        changed = 0
        for t in range(N - 1):
            # prefix: apply rotations 0..t-1 once
            pre = np.zeros((M, N)); pre[:, 0] = 1.0
            th = np.pi * words / (1 << (bits - 1))
            for s in range(t):
                rotate(pre, th[:, s], *tree[s])
            cand = (words[:, t, None] + deltas[None, :]) % (1 << bits)        # (M, K)
            v = np.repeat(pre[:, None, :], K, axis=1)                           # (M, K, N)
            rotate(v, np.pi * cand / (1 << (bits - 1)), *tree[t])
            for s in range(t + 1, N - 1):
                rotate(v, th[:, s, None], *tree[s])
            err = np.sum((v - target[:, None, :]) ** 2, axis=2)                 # (M, K)
            best = cand[np.arange(M), err.argmin(axis=1)]
            changed += int(np.sum(best != words[:, t]))
            words[:, t] = best
        if verbose:
            d = np.linalg.norm(decode(words, tree, bits) - target, axis=1)
            print(f'  sweep {sw+1}: changed {changed}, mean |u_hat-u| {d.mean():.4f}, max {d.max():.4f}',
                  flush=True)
        if changed == 0:
            break
    return words
