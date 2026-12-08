"""Build a 45-AND bilinear formula for GF(2^12) mod 4179 from a 15-AND GF(2^6) formula via the tower
GF(2^12) = GF(2^6)[t]/(t^2 + t + beta), then map to the polynomial basis by a linear isomorphism."""
import ast, sys
sys.path.insert(0, '.')
from flipgf import tensor, expand

F6 = 0x43
def m6(a, b):
    r = 0
    for i in range(6):
        if b >> i & 1: r ^= a << i
    for d in range(10, 5, -1):
        if r >> d & 1: r ^= F6 << (d - 6)
    return r

def tr6(a):  # absolute trace of GF(2^6) element
    s, x = 0, a
    for _ in range(6): s ^= x; x = m6(x, x)
    return s

beta = next(b for b in range(1, 64) if tr6(b) == 1)   # t^2+t+beta irreducible iff Tr(beta)=1

def mt(u, v):  # tower multiply, element = a0 | a1<<6
    a0, a1, b0, b1 = u & 63, u >> 6, v & 63, v >> 6
    m0, m1, m2 = m6(a0, b0), m6(a1, b1), m6(a0 ^ a1, b0 ^ b1)
    return (m0 ^ m6(beta, m1)) | ((m2 ^ m0) << 6)

def fpoly(x):  # evaluate f(x) = x^12 + x^6 + x^4 + x + 1 in the tower
    p = [1]
    for _ in range(12): p.append(mt(p[-1], x))
    return p[12] ^ p[6] ^ p[4] ^ p[1] ^ p[0], p
theta, powers = next((x, fpoly(x)[1]) for x in range(2, 4096) if fpoly(x)[0] == 0)
cols = powers[:12]                     # tower coords of theta^i  (matrix M, column i)

def mat_inv(cols, n=12):
    # rows of M from columns, then Gauss-Jordan over GF(2); returns function tower->poly
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) for i in range(n)]
    aug = [(rows[i], 1 << i) for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if aug[r][0] >> c & 1)
        aug[c], aug[p] = aug[p], aug[c]
        for r in range(n):
            if r != c and aug[r][0] >> c & 1:
                aug[r] = (aug[r][0] ^ aug[c][0], aug[r][1] ^ aug[c][1])
    inv_rows = [aug[i][1] for i in range(n)]  # Minv row i as mask over tower coords
    return lambda v: sum((bin(inv_rows[i] & v).count('1') & 1) << i for i in range(n))
to_poly = mat_inv(cols)
def form_pull(a_tower):  # linear form on tower coords -> form on poly coords: a.(Mx) = (M^T a).x
    return sum((bin(a_tower & cols[i]).count('1') & 1) << i for i in range(12))

f6 = ast.literal_eval(open(sys.argv[1]).read().strip())
# tower terms: each sub-multiply k in {0:(a0,b0), 1:(a1,b1), 2:(a0+a1,b0+b1)} with outputs routed
def lift(mask, which):  # form on a GF(2^6) operand -> form on 12-bit tower element
    return {0: mask, 1: mask << 6, 2: mask | (mask << 6)}[which]
terms = []
for k in range(3):
    for a, b, c in f6:
        # output contribution of m_k's coefficient-vector c (a GF(2^6) element) to tower output
        if k == 0: out = c | (c << 6)            # m0 -> c0 and c1
        elif k == 1: out = m6(beta, c)           # beta*m1 -> c0  (linear in c, applied to basis-vector sum)
        else: out = c << 6                        # m2 -> c1
        terms.append((lift(a, k), lift(b, k), out))
# beta*m1: m1 = sum t_i c_i  -> beta*m1 = sum t_i (beta*c_i): linear per term, so the above is exact
# sanity in tower coords
for _ in range(200):
    import random
    u, v = random.randrange(4096), random.randrange(4096)
    s = 0
    for a, b, c in terms:
        if bin(a & u).count('1') & 1 and bin(b & v).count('1') & 1: s ^= c
    assert s == mt(u, v)
poly_terms = [(form_pull(a), form_pull(b), to_poly(c)) for a, b, c in terms]
assert expand(poly_terms, 12) == tensor(12, 4179), 'poly-basis tensor mismatch'
print('beta', beta, 'theta', theta, 'VERIFIED rank', len(poly_terms))
print(poly_terms)
