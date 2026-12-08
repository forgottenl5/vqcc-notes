"""Emit target ^= x*y in GF(2^12) mod 4179 from a bilinear formula: one CCX per term, no ancilla.
Per term (a, b, c): CNOT-fold form a onto a pivot of x, form b onto a pivot of y, spread pivot of c over
target with CNOTs, CCX, undo. Then verify by kickmix simulation against GF2Field.mul (exhaustive)."""
import ast, sys, time
import numpy as np
import kickmix as km

F = km.GF2Field(12)
QT = [km.q(i) for i in range(12)]; QX = [km.q(i) for i in range(12, 24)]; QY = [km.q(i) for i in range(24, 36)]


def bits(m):
    return [i for i in range(12) if m >> i & 1]


def emit(b, x, y, t, terms):
    for a, bb, c in terms:
        pa, pb, pc = bits(a)[0], bits(bb)[0], bits(c)[0]
        fold_x = [(x[i], x[pa]) for i in bits(a)[1:]]
        fold_y = [(y[i], y[pb]) for i in bits(bb)[1:]]
        spread = [(t[pc], t[k]) for k in bits(c)[1:]]
        for s, d in fold_x + fold_y + spread: b.cx(s, d)
        b.ccx(x[pa], y[pb], t[pc])
        for s, d in fold_x + fold_y + spread: b.cx(s, d)


def build(terms):
    b = km.CircuitBuilder()
    t = b.create_quantum_register(12, 't'); x = b.create_quantum_register(12, 'x'); y = b.create_quantum_register(12, 'y')
    emit(b, x, y, t, terms)
    return b.finish_circuit()


def to_bits(vals):
    return np.array([(vals >> i) & 1 for i in range(12)], dtype=bool)


def from_bits(bm):
    return sum(bm[i].astype(np.int64) << i for i in range(12))


def verify(c, exhaustive=True):
    # reference product table via log/antilog
    g = F.primitive_element
    antilog = np.zeros(4095, np.int64); v = 1
    for k in range(4095): antilog[k] = v; v = F.mul(v, g)
    log = np.zeros(4096, np.int64); log[antilog] = np.arange(4095)
    def ref(xv, yv):
        out = antilog[(log[xv] + log[yv]) % 4095]
        return np.where((xv == 0) | (yv == 0), 0, out)
    BATCH = 1 << 20
    xs_all = np.repeat(np.arange(4096), 4096); ys_all = np.tile(np.arange(4096), 4096)
    rng = np.random.default_rng(0)
    bad = 0
    for s in range(0, len(xs_all), BATCH):
        xv, yv = xs_all[s:s + BATCH], ys_all[s:s + BATCH]; tv = rng.integers(0, 4096, len(xv))
        sim = km.Simulator(batch_size=len(xv))
        sim.write_across_shots(QX, to_bits(xv)); sim.write_across_shots(QY, to_bits(yv))
        sim.write_across_shots(QT, to_bits(tv))
        sim.do(c)
        got_t = from_bits(sim.read_across_shots(QT)); got_x = from_bits(sim.read_across_shots(QX))
        got_y = from_bits(sim.read_across_shots(QY))
        bad += int(np.sum(got_t != (tv ^ ref(xv, yv))) + np.sum(got_x != xv) + np.sum(got_y != yv))
    return bad


if __name__ == '__main__':
    terms = ast.literal_eval(open(sys.argv[1]).read().strip())
    c = build(terms)
    s = c.operation_statistics()
    print('toffolis', s.num_toffoli_like, 'qubits', c.num_qubits, 'CX', s['CX'])
    t0 = time.time(); bad = verify(c)
    print(f'exhaustive check over all 4096x4096 inputs (random targets): {bad} mismatches, {time.time() - t0:.0f}s')
    c.to_file(sys.argv[2], format='kmx')
