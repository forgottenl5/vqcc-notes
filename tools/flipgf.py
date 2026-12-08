"""Flip-graph search for low-rank bilinear multiplication formulas in GF(2^n) (polynomial basis, modulus f).

A formula is a list of terms (a, b, c) of n-bit masks with  x*y mod f = sum_t <a_t,x><b_t,y> c_t.
Each term costs one AND (one Toffoli in the circuit); all linear parts are CNOTs.
Kauers-Moosbauer flips: two terms sharing a factor are rewritten; a term with a zero factor is dropped;
two terms sharing two factors are merged (rank drops). Plateaus are escaped by 'plus' splits.
"""
import random, sys, time


def tensor(n, f):
    T = set()
    for i in range(n):
        for j in range(n):
            p = 1 << (i + j)
            for d in range(2 * n - 2, n - 1, -1):
                if p >> d & 1:
                    p ^= f << (d - n)
            for k in range(n):
                if p >> k & 1:
                    T.add((i, j, k))
    return T


def expand(terms, n):
    T = set()
    for a, b, c in terms:
        for i in range(n):
            if not a >> i & 1: continue
            for j in range(n):
                if not b >> j & 1: continue
                for k in range(n):
                    if c >> k & 1:
                        T ^= {(i, j, k)}
    return T


def schoolbook(n, f):
    """n^2 terms: x_i y_j -> column (x^(i+j) mod f)."""
    out = []
    for i in range(n):
        for j in range(n):
            p = 1 << (i + j)
            for d in range(2 * n - 2, n - 1, -1):
                if p >> d & 1: p ^= f << (d - n)
            out.append((1 << i, 1 << j, p))
    return out


def reduce_merge(terms):
    """merge terms sharing two factors; drop zero terms."""
    changed = True
    while changed:
        changed = False
        seen = {}
        for idx, (a, b, c) in enumerate(terms):
            for key, other in (((0, a, b), c), ((1, a, c), b), ((2, b, c), a)):
                if key in seen:
                    j = seen[key]; a2, b2, c2 = terms[j]
                    if key[0] == 0: new = (a, b, c ^ c2)
                    elif key[0] == 1: new = (a, b ^ b2, c)
                    else: new = (a ^ a2, b, c)
                    terms = [t for q, t in enumerate(terms) if q not in (idx, j)]
                    if new[0] and new[1] and new[2]: terms.append(new)
                    changed = True
                    break
                seen[key] = idx
            if changed: break
    return terms


def search(terms, n, target, seconds, seed=0, plateau=20000, log=True):
    rng = random.Random(seed)
    terms = reduce_merge(list(terms))
    best = list(terms); t0 = time.time(); steps = 0; since = 0
    while time.time() - t0 < seconds and len(best) > target:
        steps += 1; since += 1
        # pick a random shared factor
        pos = rng.randrange(3)
        groups = {}
        for i, t in enumerate(terms):
            groups.setdefault(t[pos], []).append(i)
        cands = [g for g in groups.values() if len(g) > 1]
        if not cands or since > plateau:
            # plus transition: split a random term a(x)b(y)c into a = a1 + a2
            i = rng.randrange(len(terms)); a, b, c = terms[i]
            r = rng.randrange(1, 1 << n)
            if r != a:
                terms[i] = (r, b, c); terms.append((a ^ r, b, c))
            since = 0
            continue
        g = rng.choice(cands); i, j = rng.sample(g, 2)
        t1, t2 = list(terms[i]), list(terms[j])
        o = [p for p in range(3) if p != pos]
        if rng.random() < 0.5: o.reverse()
        u, v = o
        # t1 = s*x1*y1, t2 = s*x2*y2 (x at slot u, y at slot v) -> s*(x1+x2)*y1 + s*x2*(y1+y2)
        t1[u] ^= t2[u]; t2[v] ^= t1[v]
        new = [tuple(t1), tuple(t2)]
        rest = [t for q, t in enumerate(terms) if q not in (i, j)]
        terms = reduce_merge(rest + [t for t in new if all(t)])
        if len(terms) < len(best):
            best = list(terms); since = 0
            if log: print(f'  rank {len(best)} after {steps} steps, {time.time() - t0:.0f}s', flush=True)
    return best


if __name__ == '__main__':
    n = int(sys.argv[1]); f = int(sys.argv[2], 0); target = int(sys.argv[3]); secs = float(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    T = tensor(n, f)
    start = schoolbook(n, f)
    assert expand(start, n) == T
    best = search(start, n, target, secs, seed)
    assert expand(best, n) == T, 'decomposition wrong'
    print('FINAL rank', len(best), 'verified')
    print(best)
