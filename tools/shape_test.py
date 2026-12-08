"""FeMoCo shape test: can a many-small-groups factorization (e.g. R=18, B=64, C=23) reach
error_2 <= 20 mHa at lambda_eff near the public 46.86?  On paper that shape is ~13% cheaper.

Two arms, same optimizer (L-BFGS, float64), continuous angles (quantization comes later):
  control : public shape (9,127,45), weights damaged until err2 matches the split arm's start
  split   : public solution re-split into the new shape (vectors and weight columns divided)
Stage A  minimize err2 only, until err2 <= 12 mHa (feasibility, the capacity question)
Stage B  minimize lambda_eff  s.t. err2 <= 18 mHa and E_gap >= floor (penalty, increasing)
Reading: control recovers + split does not  -> shape too weak (stop).
         both reach stage B                  -> compare lambda_eff; projected score printed.
err2 uses the exact identity ||X^T X - M||^2 = ||X X^T||^2 - 2 tr(X M X^T) + ||M||^2 on the
symmetric subspace (X symmetric), identical to the official value.
"""
import argparse, glob, hashlib, json, math, os, sys, time
import numpy as np
import torch

DT = torch.float64
dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def find(pattern, check=None):
    for p in sorted(glob.glob(pattern, recursive=True)):
        if check is None or check(p):
            return p
    return None


class Prob:
    def __init__(self, inp):
        ref = inp.ref
        N = self.N = int(np.asarray(ref['oei']).shape[0])
        self.eta = int(ref['electrons']); self.ecore = float(ref['ecore'])
        self.E_upper = float(inp.energy_upper); self.beta_1 = float(inp.beta_1)
        tei = np.asarray(ref['tei'], np.float64); oei = np.asarray(ref['oei'], np.float64)
        S = np.asarray(inp.S, np.float64)
        self.h1_base = torch.tensor(oei - 0.5 * np.einsum('prrq->pq', tei) - 0.5 * self.eta * S
                                    + self.beta_1 * np.eye(N), dtype=DT, device=dev)
        t = tei.copy(); d = np.arange(N)
        t[:, :, d, d] += 0.5 * S[:, :, None]; t[d, d, :, :] += 0.5 * S[None, :, :]
        M = t.reshape(N * N, N * N); M = 0.5 * (M + M.T)
        iu = np.triu_indices(N)
        P = np.zeros((N * N, len(iu[0])))           # orthonormal basis of symmetric matrices
        for k, (i, j) in enumerate(zip(*iu)):
            if i == j: P[i * N + j, k] = 1.0
            else: P[i * N + j, k] = P[j * N + i, k] = 1 / math.sqrt(2)
        self.iu = iu
        self.scale = torch.tensor(np.where(iu[0] == iu[1], 1.0, math.sqrt(2)), dtype=DT, device=dev)
        self.Ms = torch.tensor(P.T @ M @ P, dtype=DT, device=dev)
        self.M2 = float((M * M).sum())
        del t, M, P

    def metrics(self, u, w, W):
        R, B, C = w.shape; N = self.N
        un = u / torch.linalg.norm(u, dim=2, keepdim=True)
        X = torch.einsum('rbp,rbq,rbc->rcpq', un, un, w)
        Xs = X[:, :, self.iu[0], self.iu[1]].reshape(R * C, -1) * self.scale
        G = Xs @ Xs.T
        e2sq = (G * G).sum() - 2 * ((Xs @ self.Ms) * Xs).sum() + self.M2
        err2 = torch.sqrt(torch.clamp(e2sq, min=1e-30))
        h1p = self.h1_base - torch.einsum('rc,rcpq->pq', W, X); h1p = 0.5 * (h1p + h1p.T)
        lam = torch.linalg.eigvalsh(h1p)
        lh1 = lam.abs().sum()
        Lam = lh1 + 0.25 * torch.sum((w.abs().sum(1) + (W + w.sum(1)).abs()) ** 2)
        E_sos = self.ecore - self.eta * self.beta_1 - (lh1 - lam.sum()) - 0.5 * torch.sum(W ** 2)
        E_gap = self.E_upper - E_sos
        le = torch.sqrt(torch.clamp(E_gap * (2 * Lam - E_gap), min=1e-12))
        return err2, Lam, E_gap, le


def split_init(U0, w0, Wc0, s, B, C, rng):
    R0, B0, N = U0.shape; C0 = w0.shape[2]; R = R0 * s
    U = np.zeros((R, B, N)); w = np.zeros((R, B, C)); Wc = np.zeros((R, C))
    bs = np.array_split(np.arange(B0), s); cs = np.array_split(np.arange(C0), s)
    for r0 in range(R0):
        for g in range(s):
            r = r0 * s + g; bi = bs[g][:B]; ci = cs[g][:C]
            U[r, :len(bi)] = U0[r0, bi]
            if len(bi) < B:
                x = rng.normal(size=(B - len(bi), N)); U[r, len(bi):] = x / np.linalg.norm(x, axis=1, keepdims=True)
            w[r, :len(bi), :len(ci)] = w0[r0][np.ix_(bi, ci)]
            Wc[r, :len(ci)] = Wc0[r0, ci]
    return U, w, Wc


def run_arm(name, prob, U, w, Wc, args, log):
    u = torch.tensor(U, dtype=DT, device=dev, requires_grad=True)
    wt = torch.tensor(w, dtype=DT, device=dev, requires_grad=True)
    Wt = torch.tensor(Wc, dtype=DT, device=dev, requires_grad=True)
    t0 = time.time()

    def rec(stage, it):
        with torch.no_grad():
            e2, L, Eg, le = prob.metrics(u, wt, Wt)
        r = dict(arm=name, stage=stage, it=it, err2_mHa=round(1e3 * e2.item(), 3), Lambda=round(L.item(), 3),
                 E_gap=round(Eg.item(), 6), lambda_eff=round(le.item(), 4), sec=round(time.time() - t0))
        print(json.dumps(r), flush=True); log.write(json.dumps(r) + '\n'); log.flush()
        return r

    r = rec('init', 0)
    # Stage A: feasibility (err2 only; u and w)
    opt = torch.optim.LBFGS([u, wt], lr=1, max_iter=20, history_size=50, line_search_fn='strong_wolfe')
    def closA():
        opt.zero_grad(); e2 = prob.metrics(u, wt, Wt)[0]; loss = (e2 / 0.02) ** 2; loss.backward(); return loss
    for it in range(1, args.itersA + 1):
        opt.step(closA)
        r = rec('A', it)
        if r['err2_mHa'] <= 12.0 or time.time() - t0 > args.maxsecA: break
    if r['err2_mHa'] > 20.0:
        return dict(arm=name, feasible=False, err2_mHa=r['err2_mHa'])
    # Stage B: lambda with penalties, increasing weight
    best = None
    for mu in (1e1, 1e2, 1e3, 1e4):
        opt = torch.optim.LBFGS([u, wt, Wt], lr=1, max_iter=20, history_size=50, line_search_fn='strong_wolfe')
        def closB():
            opt.zero_grad(); e2, L, Eg, le = prob.metrics(u, wt, Wt)
            loss = le + mu * ((torch.relu(e2 - 0.018) / 0.018) ** 2 + torch.relu(3.9149 - Eg) ** 2
                              + torch.relu(49.01 - L) ** 2)
            loss.backward(); return loss
        for it in range(1, args.itersB + 1):
            opt.step(closB)
            r = rec(f'B{int(math.log10(mu))}', it)
            if r['err2_mHa'] <= 18.05 and r['E_gap'] >= 3.914898 and (best is None or r['lambda_eff'] < best['lambda_eff']):
                best = r
                np.savez(os.path.join(args.out, f'best_{name}.npz'),
                         U=(u / torch.linalg.norm(u, dim=2, keepdim=True)).detach().cpu().numpy(),
                         W=wt.detach().cpu().numpy(), Wcap=Wt.detach().cpu().numpy())
    return dict(arm=name, feasible=True, best=best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', type=int, default=2); ap.add_argument('--B', type=int, default=64)
    ap.add_argument('--C', type=int, default=23)
    ap.add_argument('--itersA', type=int, default=150); ap.add_argument('--itersB', type=int, default=60)
    ap.add_argument('--maxsecA', type=float, default=3 * 3600)
    ap.add_argument('--arms', default='control,split')
    ap.add_argument('--out', default='/kaggle/working/shape_test' if os.path.isdir('/kaggle') else 'shape_test')
    ap.add_argument('--verifiers', default=None); ap.add_argument('--npz', default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ver = args.verifiers or os.path.dirname(os.path.dirname(find('/kaggle/input/**/dfthcsos/verify.py')))
    sys.path.insert(0, ver)
    from dfthcsos.verify import load_inputs, heuristic_costs
    npz = args.npz or find('/kaggle/input/**/dfthcsos/*.npz',
                           lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest().startswith('738527f3'))
    print('device', dev, '| verifiers', ver, '| npz', npz, flush=True)
    inp = load_inputs(npz); raw = dict(np.load(npz))
    U0 = raw['U']; w0 = raw['W']; Wc0 = raw['H2_I'] - w0.sum(1)
    prob = Prob(inp)
    log = open(os.path.join(args.out, 'log.jsonl'), 'a')
    rng = np.random.default_rng(0)
    Us, ws, Wcs = split_init(U0, w0, Wc0, args.split, args.B, args.C, rng)
    with torch.no_grad():
        e_split = prob.metrics(torch.tensor(Us, device=dev), torch.tensor(ws, device=dev),
                               torch.tensor(Wcs, device=dev))[0].item()
    print('split init err2 mHa', 1e3 * e_split, flush=True)
    results = []
    for arm in args.arms.split(','):
        if arm == 'control':     # damage public weights until err2 ~ split start
            lo, hi = 0.0, 5.0
            for _ in range(30):
                sig = 0.5 * (lo + hi)
                wn = w0 * (1 + sig * np.random.default_rng(1).normal(size=w0.shape))
                with torch.no_grad():
                    e = prob.metrics(torch.tensor(U0, device=dev), torch.tensor(wn, device=dev),
                                     torch.tensor(Wc0, device=dev))[0].item()
                lo, hi = (sig, hi) if e < e_split else (lo, sig)
            print('control damage sigma %.3f -> err2 %.1f mHa' % (sig, 1e3 * e), flush=True)
            results.append(run_arm('control', prob, U0, wn, Wc0, args, log))
        else:
            results.append(run_arm(f'split_R{U0.shape[0] * args.split}_B{args.B}_C{args.C}', prob, Us, ws, Wcs, args, log))
    # projected score from the formula (angles ~5.29 Toffolis/row at brot 7; lambda from stage B)
    print('\n==== SUMMARY ====')
    for res in results:
        print(json.dumps(res))
    R1 = U0.shape[0] * args.split
    for (R, B, C, tag) in [(U0.shape[0], U0.shape[1], w0.shape[2], 'control'), (R1, args.B, args.C, 'split')]:
        h = heuristic_costs(76, R, B, C, 7)
        T = h['toffoli'] + 6450 / 1219 * (R * B + 76); Q = h['persistent_qubits'] + 35 + max(h['temporary_qubits'], 82)
        res = [x for x in results if x['arm'].startswith(tag)]
        lam = res[0]['best']['lambda_eff'] if res and res[0].get('best') else None
        print(f'{tag}: R{R} B{B} C{C}  T~{T:.0f} Q~{Q}  lambda {lam}  projected score ' +
              (f'{lam * T * Q:.4g}' if lam else 'n/a') + '   (public 2.4426e+08)')


if __name__ == '__main__':
    main()
