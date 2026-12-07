"""Quantization-aware training of a FeMoCo DF-THC-SOS factorization at a lower angle precision.

Trains, jointly: the two-body Givens angles (R*B rows), the one-body Givens angles (N rows) and the
weights w (R,B,C), W (R,C), with every angle snapped to the `bits` grid in the forward pass
(straight-through estimator). Loss = lambda_eff + penalties that hold error_1, error_2 under a
target (default 19.5 mHa) and E_gap / Lambda above their floors.

All formulas follow the official verifier (dfthcsos/scoreinfra/dfthc_math.py):
  X_rc      = sum_b w_brc u_b u_b^T
  error_2   = || sum_rc X_rc (x) X_rc - tei - (S (x) I + I (x) S)/2 ||_F
  h1_prime  = h1_thc - eta/2 S + beta_1 I - sum_rc W_rc X_rc
  error_1   = || sum_j lambda_j v_j v_j^T - h1_prime ||_F   (lambda_j: exact eigenvalues of h1_prime,
              v_j: decoded one-body rows, matched one-to-one by |overlap|)
  Lambda    = sum_j |lambda_j| + 1/4 sum_rc (sum_b |w_brc| + |W_rc + sum_b w_brc|)^2
  E_SOS     = ecore - eta beta_1 - (sum|lambda| - sum lambda) - 1/2 sum W^2;  E_gap = E_upper - E_SOS
  lambda_eff = sqrt(E_gap (2 Lambda - E_gap))
Every saved candidate is re-scored with the official evaluate_words before it is trusted.

Usage (Kaggle GPU or CPU):
  python qat6.py --start submission.npz --bits 6 --steps 3000 --out out_dir [--verifiers DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

DT = torch.float64


# --------------------------------------------------------------------------------------------
def tree_angles(U: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Exact inverse of the Givens tree: theta/pi for unit vectors U (M, N) built from e_0."""
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    M, N = U.shape
    th = np.zeros((M, N - 1))
    # Undo rotations from the last edge back to the first.
    v = U.copy()
    for t in range(N - 2, -1, -1):
        p, c = edges[t]
        # forward: (vp, vc) = (cos a, sin a) * vp_before when vc_before = 0 (child untouched before t)
        a = np.arctan2(v[:, c], v[:, p])
        th[:, t] = a / np.pi
        cs, sn = np.cos(a), np.sin(a)
        vp = cs * v[:, p] + sn * v[:, c]
        v[:, c] = 0.0
        v[:, p] = vp
    return th


def decode_t(theta_over_pi: torch.Tensor, edges: np.ndarray) -> torch.Tensor:
    M, A = theta_over_pi.shape
    N = A + 1
    cols = [torch.zeros(M, dtype=DT, device=theta_over_pi.device) for _ in range(N)]
    cols[0] = torch.ones(M, dtype=DT, device=theta_over_pi.device)
    th = torch.pi * theta_over_pi
    cs, sn = torch.cos(th), torch.sin(th)
    for t, (p, c) in enumerate(edges):
        vp, vc = cols[p], cols[c]
        cols[p] = cs[:, t] * vp - sn[:, t] * vc
        cols[c] = sn[:, t] * vp + cs[:, t] * vc
    return torch.stack(cols, dim=1)


def snap(theta_over_pi: torch.Tensor, bits: int) -> torch.Tensor:
    """Straight-through rounding to the `bits` grid (theta/pi = word / 2**(bits-1))."""
    scale = float(1 << (bits - 1))
    q = torch.round(theta_over_pi * scale) / scale
    return theta_over_pi + (q - theta_over_pi).detach()


# --------------------------------------------------------------------------------------------
class Problem:
    def __init__(self, inputs, device):
        ref = inputs.ref
        self.N = int(np.asarray(ref['oei']).shape[0])
        self.eta = int(ref['electrons'])
        self.ecore = float(ref['ecore'])
        self.E_upper = float(inputs.energy_upper)
        self.beta_1 = float(inputs.beta_1)
        tei = np.asarray(ref['tei'], np.float64)
        oei = np.asarray(ref['oei'], np.float64)
        S = np.asarray(inputs.S, np.float64)
        N = self.N
        h1_thc = oei - 0.5 * np.einsum('prrq->pq', tei)
        self.h1_base = torch.tensor(h1_thc - 0.5 * self.eta * S + self.beta_1 * np.eye(N), dtype=DT,
                                    device=device)
        target = tei.copy()
        d = np.arange(N)
        target[:, :, d, d] += 0.5 * S[:, :, None]
        target[d, d, :, :] += 0.5 * S[None, :, :]
        self.M = torch.tensor(target.reshape(N * N, N * N), dtype=DT, device=device)
        del tei, target


def metrics(prob: Problem, u2: torch.Tensor, v1: torch.Tensor, w: torch.Tensor, W: torch.Tensor,
            assign: np.ndarray | None):
    R, B, C = w.shape
    N = prob.N
    u = u2.reshape(R, B, N)
    X = torch.einsum('rbp,rbq,rbc->rcpq', u, u, w)                     # (R, C, N, N)
    Xm = X.reshape(R * C, N * N)
    err2 = torch.linalg.norm(Xm.T @ Xm - prob.M)
    h1p = prob.h1_base - torch.einsum('rc,rcpq->pq', W, X)
    h1p = 0.5 * (h1p + h1p.T)
    lam, vec = torch.linalg.eigh(h1p)
    if assign is None:
        ov = torch.abs(v1.detach() @ vec.detach()).cpu().numpy()
        r, c = linear_sum_assignment(-ov)
        assign = np.empty(N, dtype=int)
        assign[r] = c
    lam_m = lam[torch.as_tensor(assign, device=lam.device)]
    err1 = torch.linalg.norm(torch.einsum('j,jp,jq->pq', lam_m, v1, v1) - h1p)
    lam_h1 = torch.sum(torch.abs(lam))
    w_B = W + w.sum(dim=1)
    lam_h2 = 0.25 * torch.sum((torch.abs(w).sum(dim=1) + torch.abs(w_B)) ** 2)
    Lam = lam_h1 + lam_h2
    E_sos = prob.ecore - prob.eta * prob.beta_1 - (lam_h1 - lam.sum()) - 0.5 * torch.sum(W ** 2)
    E_gap = prob.E_upper - E_sos
    lam_eff = torch.sqrt(torch.clamp(E_gap * (2 * Lam - E_gap), min=1e-12))
    return dict(err1=err1, err2=err2, Lambda=Lam, E_gap=E_gap, lambda_eff=lam_eff), assign


# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', required=True)
    ap.add_argument('--bits', type=int, default=6)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--lr', type=float, default=5e-4, help='angles (theta/pi units; 6-bit grid step = 1/32)')
    ap.add_argument('--lr_w', type=float, default=1e-5, help='small weights w (median |w| ~ 3e-3)')
    ap.add_argument('--lr_W', type=float, default=1e-4, help='W (median |W| ~ 1.5)')
    ap.add_argument('--target', type=float, default=0.0195)
    ap.add_argument('--penalty', type=float, default=1e5)
    ap.add_argument('--feasibility_only', action='store_true',
                    help='minimize the errors only (ignore lambda_eff) until both pass')
    ap.add_argument('--out', default='qat_out')
    ap.add_argument('--verifiers', default=None)
    ap.add_argument('--eval_every', type=int, default=50)
    args = ap.parse_args()

    if args.verifiers:
        sys.path.insert(0, args.verifiers)
    from dfthcsos.verify import load_inputs, evaluate_words

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', device, flush=True)
    os.makedirs(args.out, exist_ok=True)
    inputs = load_inputs(args.start)
    raw = np.load(args.start)
    edges = np.asarray(raw['tree_edges']).astype(int)
    words0 = np.asarray(raw['angle_words']).astype(np.int64)
    bits0 = max(1, int(words0.max()).bit_length())
    N = int(np.asarray(inputs.ref['oei']).shape[0])
    theta0 = words0 / float(1 << (bits0 - 1))           # theta/pi of the starting words
    prob = Problem(inputs, device)

    th1 = torch.tensor(theta0[:N], dtype=DT, device=device, requires_grad=True)
    th2 = torch.tensor(theta0[N:], dtype=DT, device=device, requires_grad=True)
    w = torch.tensor(np.asarray(inputs.w), dtype=DT, device=device, requires_grad=True)
    W = torch.tensor(np.asarray(inputs.W), dtype=DT, device=device, requires_grad=True)
    opt = torch.optim.Adam([{'params': [th1, th2], 'lr': args.lr}, {'params': [w], 'lr': args.lr_w},
                            {'params': [W], 'lr': args.lr_W}])

    def words_now(bits):
        sc = 1 << (bits - 1)
        allth = torch.cat([th1, th2]).detach().cpu().numpy()
        return (np.round(allth * sc).astype(np.int64)) % (1 << bits)

    def official(bits):
        """Score the current snapped words and weights with the official function."""
        params = dict(np.load(args.start))
        wn, Wn = w.detach().cpu().numpy(), W.detach().cpu().numpy()
        params['W'] = wn
        params['H2_I'] = Wn + wn.sum(axis=1)
        inp = load_inputs(params)
        return evaluate_words(inp, words_now(bits), edges, bits), params

    with torch.no_grad():
        m0, assign = metrics(prob, decode_t(snap(th2, bits0), edges), decode_t(snap(th1, bits0), edges),
                             w, W, None)
    print('start @%d bits (ours): err1 %.3f err2 %.3f mHa lambda_eff %.4f' %
          (bits0, 1e3 * m0['err1'], 1e3 * m0['err2'], m0['lambda_eff']), flush=True)
    off0, _ = official(bits0)
    print('start @%d bits (official): err1 %.3f err2 %.3f mHa lambda_eff %.4f' %
          (bits0, 1e3 * off0['error_1'], 1e3 * off0['error_2'], off0['lambda_eff']), flush=True)

    best = None
    t0 = time.time()
    log = open(os.path.join(args.out, 'log.jsonl'), 'a')
    for step in range(1, args.steps + 1):
        opt.zero_grad()
        u2 = decode_t(snap(th2, args.bits), edges)
        v1 = decode_t(snap(th1, args.bits), edges)
        m, assign = metrics(prob, u2, v1, w, W, assign if step % 200 else None)
        tgt = args.target
        pen = args.penalty * (torch.relu(m['err1'] - tgt) ** 2 + torch.relu(m['err2'] - tgt) ** 2)
        pen = pen + args.penalty * torch.relu(3.914899 - m['E_gap']) ** 2 + args.penalty * torch.relu(49.01 - m['Lambda']) ** 2
        loss = pen if args.feasibility_only else m['lambda_eff'] + pen
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            off, params = official(args.bits)
            ok = off['error_1'] <= 0.02 and off['error_2'] <= 0.02 and off['E_gap'] > 3.914898 and off['Lambda'] > 49.0
            rec = dict(step=step, sec=round(time.time() - t0), err1_mHa=1e3 * off['error_1'],
                       err2_mHa=1e3 * off['error_2'], lambda_eff=off['lambda_eff'], E_gap=off['E_gap'],
                       Lambda=off['Lambda'], passes=bool(ok))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + '\n'); log.flush()
            lastp = dict(params); lastp['angle_words'] = words_now(args.bits)
            np.savez(os.path.join(args.out, f'last_b{args.bits}.npz'), **lastp)
            if ok and (best is None or off['lambda_eff'] < best):
                best = off['lambda_eff']
                params['angle_words'] = words_now(args.bits)
                np.savez(os.path.join(args.out, f'best_b{args.bits}.npz'), **params)
                print(f'  saved best: lambda_eff {best:.4f}', flush=True)
    print('done; best passing lambda_eff:', best)


if __name__ == '__main__':
    main()
