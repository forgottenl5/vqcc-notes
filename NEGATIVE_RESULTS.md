# What did not work, and why (VQCC, as of 2026-12-08)

Negative results and hard floors measured against the public 33.62521 bundle
(invsqrt `19ac00a3`, dqi `0af13d33`, dfthcsos factorization `738527f3`).
Every number below was measured with the official verifiers or derived from the official inputs.
Other people's circuits and tools are credited where used; all are public and Apache-2.0.

## The target, reverse-engineered

Public bundle ratios: invsqrt 34.54, dqi 80.12, dfthcsos 13.74 (geometric mean 33.625).
A score of 35.5 needs the product of ratios to be 1.177 times higher: one task about 15% cheaper,
or the same gain spread over several. So the question for each task is whether 15% exists.

## dfthcsos (FeMoCo): score = lambda_eff x Toffolis x qubits = 46.86 x 12,870 x 405

| Idea | Result |
|---|---|
| 6-bit rotation angles | Naive rounding: errors 4307 / 839 mHa. Quantization-aware training plateaus at 770-810 mHa (limit 20). |
| Prune vectors at 7 bits | k=3: 664 / 140 mHa. k=7 with continuous GPU refit: error_2 190 mHa, lambda 68. |
| 8-bit angles | The qubit formula jumps from 405 to about 697. This cliff is why the field sits at 7 bits. |
| Many small groups (R=18, B=64, C=23; 13% cheaper on paper) | Control arm (public shape, weights damaged to the same start) recovers 751 -> 17.2 mHa. Split arm stalls: 764 -> 53.5 mHa, trend about 45. The shape cannot reach 20 mHa; `shape_test.py`. |
| Lower lambda by re-weighting | `sum_b |w_brc|` equals the nuclear norm of every `X_rc` exactly (ratio 1.0000). No slack in the weights. |
| Re-solve the five heavy loaders (k0,1,5,7,11 at 238-245 Toffolis vs about 200) with h8-loaders | "no stage-A plan" on all five. The method does not fit those loaders. |

Hard floor: from the eigenvalues of the target matrix, error_2 <= 20 mHa needs R x C >= about 290
for any factorization of this form. At R x C = 405 the floor is 3.9 mHa.

## dqi: 900 qubits, 316k Toffolis per shot, repetition factor 1.1967

- Qubit floor is 840 (70 syndromes x 12 bits): at most 12.9% from qubits, even with zero scratch.
- Repetition-factor floor (zero failed shots) is 1.1913: 0.4% left.
- Approximate decoding is dead: the error-weight distribution has P(35) = 2.8%, P(34) = 9.2%,
  so skipping even the top weight fails about 2,800 of 102,400 shots.
- Each Toffoli computes a distinct product (311,937 distinct of 318,962); nothing is recomputed.
- Field multiplication: kickmix `ixor_gf2_mul` in GF(2^12) costs 63 Toffolis. A tower-field formula
  gives 45 (see below). The public lineage already multiplies in GF(2^24) with a 99-term bilinear
  formula, which is the same idea one level up, so this is not a gain over the frontier.

## invsqrt: 36 qubits = 22 input + 14 scratch

All 14 scratch qubits are live 30% of the time and at least 13 are live 52% of the time.
There is no idle qubit to drop; 15% needs a redesign, not a trim.

## A verified 45-Toffoli GF(2^12) multiplier

For the competition field (modulus 4179, x^12 + x^6 + x^4 + x + 1):

- `flipgf.py`: flip-graph search for bilinear formulas; finds a 15-AND GF(2^6) formula (the known optimum).
- `tower12.py`: lifts it through GF((2^6)^2) to a 45-term formula in the polynomial basis, checked against the full multiplication tensor.
- `mul45.py`: emits `target ^= x*y` as a kickmix circuit with 45 Toffolis and no ancilla, and checks all 4096 x 4096 inputs (0 mismatches).
- `gf12_mul45_terms.txt`: the 45 terms `(a, b, c)`, meaning `x*y = sum <a,x><b,y> c`.

## Salt notes

A commuting-gate swap changes a circuit's hash and so redraws the verifier's random shots.
For dqi this moves the public score by a failed shot or two without changing the circuit's
private-salt odds. Public scores that differ only by such a swap are the same bet.
