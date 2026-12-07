"""Run the official VQCC verifiers on a submission at several salts and log every result.

Usage (from the vqcc folder, on the 8-core PC):
    python tools/run_checks.py SUBMISSION_DIR [--tasks invsqrt,dfthcsos,dqi] [--salts 8] [--label NAME]

SUBMISSION_DIR holds invsqrt.kmb, dqi.kmb and dfthcsos/ (angle_k_*.kmb + submission.npz),
the same layout as the zip Kaggle takes.

Each (task, salt) result is appended as one JSON line to runs/<label>.jsonl. Runs already in
that file are skipped, so the script can be stopped and restarted. At the end it prints a table:
pass count, best/worst cost, worst margin, and the score ratio against Google's reference.

Salts: '' (the default) plus 'private-1' ... 'private-N' and a few random strings. The real
private salt is unknown; passing all of these is evidence, not proof.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMP = next(p for p in ROOT.iterdir() if p.is_dir() and p.name.startswith('google-verifiable'))
VERIFIERS = COMP / 'verifiers'

# Google's reference cost per task (score of the sample submission at the default salt).
# Derived from public cost x published ratio (alexchilton's salt notebook, Dec 2); our own
# verifier runs reproduce those costs exactly for invsqrt and dfthcsos. Replace with a direct
# run of the reference circuits (comp/sample_submission) when convenient.
REFERENCE_COST = {
    'invsqrt': 2_076_774.24,      # 260 qubits x 7,987.6 Toffoli-equivalent
    'dqi': 24_439_467_027_234.0,
    'dfthcsos': 3_355_599_505.16,
}

EXTRA_SALTS = ['zq81', 'final-2027', 'Kaggle', '0', 'x' * 40]


def salts(n: int) -> list[str]:
    return [''] + [f'private-{i}' for i in range(1, n + 1)] + EXTRA_SALTS


def command(task: str, sub: Path, salt: str) -> list[str]:
    py = sys.executable
    if task == 'invsqrt':
        cmd = [py, 'invsqrt/verify_submission_invsqrt.py', str(sub / 'invsqrt.kmb')]
    elif task == 'dqi':
        cmd = [py, 'dqi/verify_submission_dqi.py', str(sub / 'dqi.kmb')]
    elif task == 'dfthcsos':
        cmd = [py, 'dfthcsos/verify.py', str(sub / 'dfthcsos')]
    else:
        raise ValueError(task)
    if salt:
        cmd += ['--salt', salt]
    return cmd


def parse_json(text: str) -> dict:
    """The verifiers print one JSON object; take the last {...} block in the output."""
    end = text.rfind('}')
    depth = 0
    for i in range(end, -1, -1):
        if text[i] == '}':
            depth += 1
        elif text[i] == '{':
            depth -= 1
            if depth == 0:
                return json.loads(text[i:end + 1])
    return {'status': 'FAIL', 'error': 'no JSON in output', 'tail': text[-2000:]}


def margin(task: str, r: dict) -> float | None:
    """Distance to failure. invsqrt: worst |error|/tol (limit 1). dqi: value+phase errors seen
    (each raises the repetition factor). dfthcsos: max(error_1, error_2) in Ha (limit 0.02)."""
    if task == 'invsqrt':
        return r.get('worst_error_over_tolerance')
    if task == 'dqi':
        return (r.get('value_errors') or 0) + (r.get('phase_errors') or 0)
    if task == 'dfthcsos':
        r = r.get('metrics', r)
        e = [r[k] for k in ('error_1', 'error_2') if isinstance(r.get(k), (int, float))]
        if not e:
            e = [v for k, v in r.items() if k.startswith('error') and isinstance(v, (int, float))]
        return max(e) if e else None
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('submission')
    ap.add_argument('--tasks', default='invsqrt,dfthcsos,dqi')
    ap.add_argument('--salts', type=int, default=8)
    ap.add_argument('--label', default=None)
    ap.add_argument('--jobs', type=int, default=1,
                    help='verifier processes to run at once. On Windows each verifier uses one core '
                         '(no fork), so set this to the core count for invsqrt/dfthcsos. Keep 1 for '
                         'dqi: one dqi process already uses most of the RAM.')
    args = ap.parse_args()

    sub = Path(args.submission).resolve()
    label = args.label or sub.name
    out = ROOT / 'runs' / f'{label}.jsonl'
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            d = json.loads(line)
            done.add((d['task'], d['salt']))

    todo = [(t, s) for t in args.tasks.split(',') for s in salts(args.salts) if (t, s) not in done]

    def run_one(job):
        task, salt = job
        t0 = time.time()
        print(f'[{time.strftime("%H:%M:%S")}] start {task} salt={salt!r}', flush=True)
        p = subprocess.run(command(task, sub, salt), cwd=VERIFIERS, capture_output=True, text=True)
        r = parse_json(p.stdout + '\n' + p.stderr)
        return {'task': task, 'salt': salt, 'seconds': round(time.time() - t0, 1),
                'status': r.get('status'), 'score': r.get('score'), 'result': r}

    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        for fut in as_completed([ex.submit(run_one, j) for j in todo]):
            rec = fut.result()
            with out.open('a') as f:
                f.write(json.dumps(rec) + '\n')
            print(f'    done {rec["task"]} salt={rec["salt"]!r}: {rec["status"]} '
                  f'score={rec["score"]} ({rec["seconds"]} s)', flush=True)

    summarize(out)


def summarize(path: Path) -> None:
    rows: dict[str, list[dict]] = {}
    for line in path.read_text().splitlines():
        d = json.loads(line)
        rows.setdefault(d['task'], []).append(d)
    print(f'\n{"task":9} {"pass":>6} {"best cost":>18} {"worst cost":>18} {"ratio@worst":>12} worst margin')
    ratios = {}
    for task, rs in rows.items():
        ok = [r for r in rs if r['status'] == 'PASS']
        costs = [r['score'] for r in ok]
        worst = max(costs) if costs else math.nan
        ref = REFERENCE_COST.get(task)
        ratio = ref / worst if ref and costs and len(ok) == len(rs) else 0.0
        ratios[task] = ratio
        ms = [margin(task, r['result']) for r in ok]
        ms = [m for m in ms if isinstance(m, (int, float))]
        print(f'{task:9} {len(ok):>3}/{len(rs):<2} {min(costs) if costs else math.nan:>18.6g} '
              f'{worst:>18.6g} {ratio:>12.4f} {max(ms) if ms else "-"}')
        for r in rs:
            if r['status'] != 'PASS':
                print(f'   FAIL at salt={r["salt"]!r}: {r["result"].get("error")}')
    if len(ratios) == 3 and all(ratios.values()):
        gm = math.prod(ratios.values()) ** (1 / 3)
        print(f'\ngeometric mean at worst salt: {gm:.5f}')


if __name__ == '__main__':
    main()
