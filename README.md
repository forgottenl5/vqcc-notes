# VQCC notes: salt-checking the public frontier, a map of 412 FeMoCo factorizations, and two negative results

Work on the Google Quantum AI **Verifiable Quantum Circuit Compilation** competition (Kaggle, 2026),
by forgottenl5. No new circuit beats the public frontier here. What this repository adds is
measurement: tools that reproduce the official scores exactly, a salt study of the public bundle,
the first public map of the FeMoCo factorization frontier, and two documented dead ends, so the
next person does not have to repeat them.

All numbers come from the **official verifiers, run unmodified** (kickmix 1.0.0). Where a number is
a model estimate, it says so.

## 1. Checker: exact, and a Windows gotcha

`tools/run_checks.py` runs the three official verifiers on a submission folder at many salts and
logs every result. On the public bundle it reproduces the published costs exactly
(invsqrt 60,127.786, dfthcsos 244,296,667.97).

**Windows note.** The verifiers parallelize only where the OS supports `fork`
(`_run_parallel` falls back to a plain loop otherwise). On Windows every verifier therefore runs on
**one core**: invsqrt took ~50 min per salt on an 8-core PC versus 7.6 min on 2 Linux cores.
`run_checks.py --jobs N` runs salts side by side instead. dqi needs ~1 GB of RAM per process, so
run it one at a time, or on Kaggle (`tools/kaggle_dqi_salts.py`).

## 2. Does the public 33.62343 bundle survive the private salt?

The final ranking reruns the verifiers with a secret salt; one failing task zeroes the submission.
Results for the public 33.62343 bundle (`results/salt_sweep_public_3362.jsonl`):

| task | salts | result | what moves with the salt |
|---|---|---|---|
| invsqrt (36 qubits) | 8 / 8 pass | cost 60,127.74 - 60,127.79 | nothing that matters: worst error is 0.99882 of tolerance at x = 484 at **every** salt (deterministic arithmetic error, not measurement randomness) |
| dfthcsos | 7 / 7 pass | identical score | nothing: the loader is deterministic |
| dqi (900 qubits) | 9 / 9 pass | cost +0 to +0.85 % | failed shots out of 102,400: 0 at 4 salts, 1 at 4, 2 at 1 |

Because each failed dqi shot raises the repetition factor, the **geometric mean of this bundle
moves between 33.529 and 33.6235 with the salt**. The public board drew 0 failures. Every team that
ships this dqi circuit gets the same draw, since the seeds come from the circuit hash.

## 3. invsqrt: where the public circuit comes from

The 36-qubit public circuit descends from Syed Asad Ali's Apache-2.0 generator (Kaggle dataset
syed3000/vqcc-own-circuit-portfolio): a 128-segment table with a quadratic per segment and one main
multiplication (no Newton step), then a line of gate-level patches by maoxin123, Elias T.-H. Shieh
and Aaron Flouro, each worth well under 1 %. A bit-exact model of a "table plus short polynomial"
design (`tools/model.py`, tested on all 3,145,728 reachable normalized inputs) lands at roughly the
same compute cost as the leaders' circuit: the residual operand needs 16-17 bits whatever the table
size, so the multiplies do not shrink. Measured breakdown of the public circuit (4,096 random inputs):
compute ~622 Toffolis, phase ~87, uncompute ~724; its 33 rotations cost ~236 Toffoli-equivalents
(14 % of C).

## 4. A map of the FeMoCo (dfthcsos) frontier

`tools/kaggle_femoco_map.py` scores every factorization in the QCC Circuit Atlas
(asteriospanoras/qcc-circuit-atlas): **412 files, 409 pass, 31 distinct (R, B, C, brot)**.
lambda_eff, the errors and the formula part of T and Q are **exact** (official functions); the loader
Toffolis are an **estimate** scaled from the public loader (6,450 Toffolis for 1,219 rows at brot 7).
Best factorization of each main shape (all 31 shapes in `results/femoco_map.csv`; ratio = reference cost / estimated cost):

| R, B, C | brot | files | best lambda_eff | est. ratio |
|---|---|---:|---:|---:|
| 9, 127, 45 | 7 | 14 | 46.862 | **13.74** |
| 9, 127, 46 | 7 | 87 | 46.910 | 13.64 |
| 8, 143, 44 | 8 | 103 | 46.891 | 11.94 |
| 8, 143, 45 | 8 | 27 | 46.875 | 11.87 |
| 9, 143, 39-43 | 8 | 71 | 46.98-47.05 | 10.93-11.19 |
| 8, 143, 60-62 | 8 | 71 | 48.26 | 10.46-10.56 |
| 10, 129, 46-60 | 8 | 15 | 47.40-47.60 | 9.48-10.27 |
| 4, 239-333, 120-128 | 8 | 6 | 47.48-48.77 | 6.73-9.27 |
| 24, 60, 30 / 10, 120, 54 / 6, 144, 127 | 10 | 5 | 47.43-48.65 | 5.94-6.06 |
| 1, 496, 384 | 11 | 1 | 48.611 | 5.52 |
| 65, 60, 30-60 (reference family) | 10-12 | 7 | 47.54-48.85 | 2.04-2.67 |

Findings:
1. **lambda_eff barely depends on the shape.** Passing factorizations sit at 46.86-49.5 from 1 x 496 to
   65 x 60 (one outlier at 64.9). It is fixed by the Hamiltonian and the 20 mHa budget, not a lever.
2. **Angle precision (brot) is the decisive lever.** The only brot-7 family beats every brot-8 family
   by at least 13 %. No public factorization uses brot < 7.
3. **The loader is half of T.** In the public bundle 6,450 of 12,872 Toffolis come from the 15 angle
   circuits; with a free loader this task's ratio would be ~27.5. Every public loader circuit uses
   exactly the 128-qubit cap (11 address + 35 word + 82 work qubits) and ~200-245 Toffolis, against
   ~1,218 for a plain QROM: AND-count minimization, the same problem as crypto S-box synthesis.

## 5. Negative result: 6-bit angles

The cost model says brot 6 on the 9 x 127 x 45 shape would cut T x Q by 10.6 % (task ratio ~15.4).
- Halving the 7-bit words: error_1 4,307 mHa, error_2 839 mHa (limit 20). Splitting the blame: one-body
  rows at 6 bits alone give 254 / 20 mHa; two-body rows at 6 bits give 4,274 / 839 mHa.
- Re-quantizing each vector by coordinate descent over its 75 Givens angles (`tools/requant.py`)
  cannot beat ~0.08 vector error at 6 bits (grid step 0.098 rad): no gain.
- Training the angles and weights jointly with 6-bit snapping (straight-through estimator,
  `tools/qat6.py`, Kaggle T4, ~0.6 s/step) plateaus by step ~1,300 at error_2 770-810 mHa and
  error_1 2,600-3,200 mHa.

Rough bound: the 7-bit family gains ~10x over naive rounding; the same gain at 6 bits would still
leave ~80 mHa, four times the limit, for this shape.

## 6. Negative result: fewer vectors at 7 bits

Fewer two-body vectors would also pay (model: 9 x 112 x 45 -> T x Q 0.942; 8 x 112 x 40 -> 0.836), and
nothing in the atlas has fewer than 1,219 rows at brot 7. The weakest 20 % of vectors carry only 7 %
of sum |w|, yet removing them breaks the fit (`tools/prune.py`):

| vectors removed per rho | error_1 | error_2 | lambda_eff |
|---:|---:|---:|---:|
| 0 | 20.0 | 20.0 | 46.86 |
| 3 | 664 | 140 | 74.2 |
| 7 | 1,480 | 290 | 110.8 |
| 15 | 3,087 | 695 | 179.0 |

Recovery from k = 3 (CPU): snapped 7-bit training stays at error_2 135-170; a weights-only L-BFGS refit
(`tools/refit_lbfgs.py`) flattens at ~113 (and only looks better on lambda_eff because E_gap drops
below its floor); continuous-angle training keeps improving (error_2 140 -> 108 in 120 steps).
On a T4, k = 7 with continuous angles for 2,500 steps reached error_1 27, error_2 190 mHa,
lambda_eff 68.2, still ~10x over the two-body limit and far above the lambda_eff (~48) at which this
shape would break even. Conclusion: the public 7-bit factorization is a sharp optimum, and
perturbing it (fewer bits or fewer vectors) then retraining locally does not get back to it.

## Tools

| file | what it does |
|---|---|
| `tools/run_checks.py`, `run_checks.bat` | official verifiers at many salts, resumable, `--jobs` for Windows |
| `tools/kaggle_dqi_salts.py` | dqi salt sweep in a Kaggle notebook |
| `tools/kaggle_femoco_map.py` | the FeMoCo frontier map (section 4) |
| `tools/model.py` | bit-exact model of a table + polynomial invsqrt |
| `tools/qat6.py` | joint angle + weight training for DF-THC-SOS with brot snapping; matches the official error_1, error_2 and lambda_eff exactly at 7 bits |
| `tools/requant.py`, `prune.py`, `refit_lbfgs.py` | re-quantization, vector pruning and weights-only refit |

## Credits

Public circuits and factorizations used here are the work of their authors under Apache-2.0, among
them Syed Asad Ali (original invsqrt and dqi generators), maoxin123, Elias T.-H. Shieh, Aaron Flouro,
goodpjw2008, ozertuu (SOTA Apex bundle), alexchilton (salt study notebook) and Asterios Panoras
(QCC Circuit Atlas). The verifiers and kickmix are Google Quantum AI's competition materials.

License: Apache-2.0 for the code and data in this repository.
