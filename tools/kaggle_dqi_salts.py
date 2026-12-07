# VQCC: DQI salt sweep on Kaggle (Linux, so the official verifier runs its 4 workers in parallel).
# Paste into one cell of a new Kaggle notebook. Inputs to add (right panel, "+ Add Input"):
#   1. the competition data (Google Quantum AI - Verifiable Quantum Circuit Compilation)
#   2. the notebook whose dqi.kmb you want to test, e.g. "Google Quantum AI VQCC 33.62343 SOTA Apex"
# Settings: Accelerator None (CPU), Internet can stay off. Then Run All.
# It prints one line per salt and a summary, and writes /kaggle/working/dqi_salts.jsonl.

import glob, json, os, subprocess, sys, time

SALTS = ['', 'private-1', 'private-2', 'private-3', 'zq81', 'final-2027', 'Kaggle', '0', 'x' * 40]

verifier = glob.glob('/kaggle/input/**/verifiers/dqi/verify_submission_dqi.py', recursive=True)
assert verifier, 'competition data not attached'
verifiers_dir = os.path.dirname(os.path.dirname(verifier[0]))
comp_dir = os.path.dirname(verifiers_dir)
kickmix_dir = os.path.join(comp_dir, 'kickmix')

# Unzip any attached submission.zip so dqi.kmb is reachable.
for z in glob.glob('/kaggle/input/**/submission*.zip', recursive=True):
    d = '/kaggle/working/unzipped/' + str(abs(hash(z)))
    if not os.path.exists(d):
        os.makedirs(d)
        subprocess.run(['unzip', '-q', z, '-d', d], check=True)
cands = [p for p in glob.glob('/kaggle/input/**/dqi.kmb', recursive=True)
         + glob.glob('/kaggle/working/unzipped/**/dqi.kmb', recursive=True)
         if 'sample_submission' not in p]
print('dqi.kmb candidates:', *cands, sep='\n  ')
assert cands, 'no dqi.kmb found outside sample_submission; attach the notebook/dataset that has it'
dqi = cands[0]
print('testing', dqi, f'({os.path.getsize(dqi)/1e9:.2f} GB)')

env = dict(os.environ, PYTHONPATH=kickmix_dir + os.pathsep + os.environ.get('PYTHONPATH', ''))
out = '/kaggle/working/dqi_salts.jsonl'
rows = []
for salt in SALTS:
    t0 = time.time()
    cmd = [sys.executable, 'dqi/verify_submission_dqi.py', dqi] + (['--salt', salt] if salt else [])
    p = subprocess.run(cmd, cwd=verifiers_dir, env=env, capture_output=True, text=True)
    txt = p.stdout.strip()
    try:
        r = json.loads(txt[txt.index('{'):txt.rindex('}') + 1])
    except ValueError:
        r = {'status': 'FAIL', 'error': (p.stdout + p.stderr)[-1500:]}
    rec = {'salt': salt, 'seconds': round(time.time() - t0, 1), **{k: r.get(k) for k in (
        'status', 'score', 'value_errors', 'phase_errors', 'repetition_factor',
        'toffoli_count', 'num_qubits', 'circuit_sha256', 'error')}}
    rows.append(rec)
    with open(out, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(f"salt={salt!r:14} {rec['status']} score={rec['score']} errors="
          f"{rec['value_errors']}+{rec['phase_errors']} ({rec['seconds']} s)", flush=True)

ok = [r for r in rows if r['status'] == 'PASS']
print(f'\n{len(ok)}/{len(rows)} PASS')
if ok:
    s = [r['score'] for r in ok]
    print(f'cost best {min(s):.6g}  worst {max(s):.6g}  (+{100*(max(s)/min(s)-1):.3f}%)')
for r in rows:
    if r['status'] != 'PASS':
        print('FAIL at', repr(r['salt']), r['error'])
