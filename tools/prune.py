"""Prune the k weakest two-body vectors per rho (by sum_c |w_brc|) from a DF-THC-SOS factorization.

Keeps the 7-bit words of the kept rows unchanged, drops their weights, and folds nothing else:
W (capital) is kept as is, H2_I = W + sum_b w is recomputed so the verifier sees the same W.
"""
import numpy as np


def prune(npz_path: str, k: int, out_path: str, drop_C: int = 0) -> dict:
    d = dict(np.load(npz_path))
    w = d['W']; R, B, C = w.shape; N = d['U'].shape[-1]
    Wcap = d['H2_I'] - w.sum(axis=1)
    strength = np.abs(w).sum(axis=2)                      # (R, B)
    keep = np.sort(np.argsort(-strength, axis=1)[:, :B - k], axis=1)
    w2 = np.take_along_axis(w, keep[:, :, None], axis=1)
    if drop_C:
        cs = np.abs(w2).sum(axis=(0, 1)) + np.abs(Wcap).sum(axis=0)
        keepc = np.sort(np.argsort(-cs)[:C - drop_C])
        w2 = w2[:, :, keepc]; Wcap = Wcap[:, keepc]
    words = d['angle_words']
    two = words[N:].reshape(R, B, N - 1)
    two2 = np.take_along_axis(two, keep[:, :, None], axis=1).reshape(-1, N - 1)
    U = d['U']; U2 = np.take_along_axis(U, keep[:, :, None], axis=1)
    d.update(W=w2, H2_I=Wcap + w2.sum(axis=1), U=U2, angle_words=np.vstack([words[:N], two2]))
    np.savez(out_path, **d)
    return dict(R=R, B=B - k, C=w2.shape[2])
