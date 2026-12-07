"""Weights-only refit (w, W) at fixed angle words with L-BFGS: minimize err1^2 + err2^2 (+ optional
lambda_eff with penalties). Uses qat6.metrics; angles are frozen, so the loss is smooth."""
import os, sys, time, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qat6 import Problem, metrics, decode_t, DT

def refit(npz, verifiers, iters=30, mode='feas', out=None, target=0.0195):
    sys.path.insert(0, verifiers)
    from dfthcsos.verify import load_inputs, evaluate_words
    inp = load_inputs(npz); raw = np.load(npz)
    edges = raw['tree_edges'].astype(int); words = raw['angle_words'].astype(np.int64)
    bits = int(words.max()).bit_length(); N = 76
    prob = Problem(inp, 'cpu')
    th = torch.tensor(words / float(1 << (bits - 1)), dtype=DT)
    with torch.no_grad():
        u1 = decode_t(th[:N], edges); u2 = decode_t(th[N:], edges)
    w = torch.tensor(np.asarray(inp.w), dtype=DT, requires_grad=True)
    W = torch.tensor(np.asarray(inp.W), dtype=DT, requires_grad=True)
    _, assign = metrics(prob, u2, u1, w.detach(), W.detach(), None)
    opt = torch.optim.LBFGS([w, W], lr=1, max_iter=20, history_size=20, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        m, _ = metrics(prob, u2, u1, w, W, assign)
        loss = (m['err1'] / target) ** 2 + (m['err2'] / target) ** 2
        if mode == 'lam':
            loss = m['lambda_eff'] + 1e3 * (torch.relu(m['err1'] - target) ** 2 + torch.relu(m['err2'] - target) ** 2) / target ** 2 \
                   + 1e3 * torch.relu(3.914899 - m['E_gap']) ** 2
        loss.backward(); return loss
    t0 = time.time()
    for it in range(iters):
        opt.step(closure)
        params = dict(np.load(npz)); wn, Wn = w.detach().numpy(), W.detach().numpy()
        params['W'] = wn; params['H2_I'] = Wn + wn.sum(axis=1)
        m = evaluate_words(load_inputs(params), words, edges, bits)
        print(json.dumps(dict(it=it + 1, sec=round(time.time() - t0), err1=round(1e3 * m['error_1'], 3),
                              err2=round(1e3 * m['error_2'], 3), lam=round(m['lambda_eff'], 4),
                              Egap=round(m['E_gap'], 6), Lam=round(m['Lambda'], 3))), flush=True)
        if out: np.savez(out, **params)
    return m

if __name__ == '__main__':
    refit(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else 'feas',
          sys.argv[5] if len(sys.argv) > 5 else None)
