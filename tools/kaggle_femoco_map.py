# VQCC: map every public FeMoCo (dfthcsos) factorization: shape, lambda_eff, errors, T, Q, score.
# Paste into one cell of a Kaggle notebook (CPU). Add inputs:
#   1. the competition data (Google Quantum AI - Verifiable Quantum Circuit Compilation)
#   2. the dataset "QCC Circuit Atlas + Verified Refit Toolkit" (asteriospanoras/qcc-circuit-atlas)
# Writes /kaggle/working/femoco_map.csv and prints the best rows. Roughly 10-40 min for ~300 files.
#
# EXACT (official verifier code): lambda_eff, error_1, error_2, E_gap, Lambda, pass/fail of the
#   accuracy gates (evaluate_words on the npz's stored angle_words), and the heuristic T and Q
#   (heuristic_costs for the shape and brot). Files without angle_words are skipped and counted.
# ESTIMATED: the ANGLES part (the loader circuits). Scaled from the public loader: 6,450 Toffolis
#   for 1,219 rows at brot 7, proportional to rows x brot; J = 5 word registers (J*brot persistent
#   qubits) and 82 temporary qubits. score_est uses it; score_floor sets ANGLES Toffolis to zero.
import glob, os, sys, time, csv
import numpy as np

FACT_GLOB = os.environ.get('FACT_GLOB', '/kaggle/input/**/factorizations/*.npz')
OUT = os.environ.get('OUT_CSV', '/kaggle/working/femoco_map.csv')

v = (glob.glob('/kaggle/input/**/verifiers/dfthcsos/verify.py', recursive=True)
     or glob.glob(os.environ.get('VERIFIERS', '/nonexistent') + '/dfthcsos/verify.py'))
assert v, 'competition data not attached'
VER = os.path.dirname(os.path.dirname(v[0]))
sys.path.insert(0, VER)
for km in glob.glob(os.path.join(os.path.dirname(VER), 'kickmix')):
    sys.path.insert(0, km)

from dfthcsos.verify import (SubmissionInputs, native_inputs, evaluate_words, heuristic_costs,
                             passes_accuracy, UPPER_ENERGY)
from dfthcsos.scoreinfra.reference import (ORBITALS, check_fcidump, load_factorization,
                                           load_fixed_shifts, load_reference)

PUB_ROWS, PUB_BROT, PUB_ANGLES = 1219, 7, 6450.0
J, ANGLES_TEMP = 5, 82

t0 = time.time()
REF = load_reference(check_fcidump())          # the 128 MB FCIDUMP, read once
SHIFTS = load_fixed_shifts()
print(f'reference loaded in {time.time()-t0:.0f}s')

files = sorted(set(glob.glob(FACT_GLOB, recursive=True)))
print(len(files), 'factorization files')
rows, skipped = [], {'no_angle_words': 0, 'error': 0}
for n, path in enumerate(files):
    try:
        raw = np.load(path, allow_pickle=False)
        if 'angle_words' not in raw.files or 'tree_edges' not in raw.files:
            skipped['no_angle_words'] += 1
            continue
        words = np.asarray(raw['angle_words'], dtype=np.int64)
        tree = np.asarray(raw['tree_edges'])
        params = load_factorization(path)
        if np.shape(params['U'])[-1] != ORBITALS:
            raise ValueError('wrong orbital count')
        params.update(SHIFTS)
        w, W, S, beta_1 = native_inputs(params)
        inputs = SubmissionInputs(factorization_file=None, params=params, ref=REF, w=w, W=W,
                                  S=S, beta_1=beta_1, energy_upper=UPPER_ENERGY)
        brot = max(1, int(words.max()).bit_length())
        m = evaluate_words(inputs, words, tree, brot)
        R, B, C = w.shape
        h = heuristic_costs(ORBITALS, R, B, C, brot)
        nrows = ORBITALS + R * B
        angles = PUB_ANGLES * (nrows / PUB_ROWS) * (brot / PUB_BROT)
        Q = h['persistent_qubits'] + J * brot + max(h['temporary_qubits'], ANGLES_TEMP)
        T_est, T_floor = h['toffoli'] + angles, h['toffoli']
        lam = float(m['lambda_eff'])
        rows.append(dict(file=os.path.basename(path), R=R, B=B, C=C, brot=brot, rows=nrows,
                         passes=bool(passes_accuracy(m)), lambda_eff=lam,
                         error_1=float(m['error_1']), error_2=float(m['error_2']),
                         Lambda=float(m['Lambda']), E_gap=float(m['E_gap']),
                         T_heur=h['toffoli'], T_angles_est=round(angles), Q=Q,
                         score_est=lam * T_est * Q, score_floor=lam * T_floor * Q))
    except Exception as ex:  # keep going; count the failure
        skipped['error'] += 1
        print('  skip', os.path.basename(path), type(ex).__name__, str(ex)[:120])
    if (n + 1) % 25 == 0:
        print(f'  {n+1}/{len(files)} done ({time.time()-t0:.0f}s)', flush=True)

rows.sort(key=lambda r: (not r['passes'], r['score_est']))
if rows:
    with open(OUT, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
REF_SCORE = 3355599505.16
print(f'\nscored {len(rows)}, skipped {skipped}; wrote {OUT}')
print(f"{'R':>3} {'B':>4} {'C':>4} {'brot':>4} {'pass':>5} {'lambda':>8} {'err1':>7} {'err2':>7} "
      f"{'T_heur':>7} {'Q':>4} {'ratio_est':>9} {'ratio_max':>9}  file")
for r in rows[:30]:
    print(f"{r['R']:3d} {r['B']:4d} {r['C']:4d} {r['brot']:4d} {str(r['passes']):>5} "
          f"{r['lambda_eff']:8.3f} {1e3*r['error_1']:7.3f} {1e3*r['error_2']:7.3f} {r['T_heur']:7d} "
          f"{r['Q']:4d} {REF_SCORE/r['score_est']:9.3f} {REF_SCORE/r['score_floor']:9.3f}  {r['file']}")
