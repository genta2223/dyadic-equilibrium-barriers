# Cycle 1 (PURE DISCOVERY) Report

## Step 1: Cycle 0 Audit
- **Group C Normalization Confounding**: Under post-hoc `[0, 1]` normalization, all C1/C2/C3 have `||J||_inf = 1.0000`, so `C2/C3` have smaller `norm_R_b_glob` than `C1` due to payoff-span scaling rather than geometric amplification.
- **Cycle 0 `L_b_lin` Overestimate (63.89%)**: Out of 324 non-trivial cells, 19 escaped outside `+-2/2^b` (`R_b_glob < R_b_loc`), and 188 had `R_b_glob == R_b_loc` with `L_b_lin > R_b_glob` because `L_b_lin` evaluates `(1-p_i^*)` / `-p_i^*` at `p^*` instead of `(1-x_i)` / `-x_i` at the grid point `x`.

## Exp 1A: Isospectral Sign-Flip Pairs (Common Scale)
- Pair 1 (`b=4`): `R(F+)/R(F-) = 0.491228`; max ratio = `2.027778` at `b=7`.

## Exp 1B: Exact 3rd-Order Phase Expansion (Lemma 2)
- q3_even_b2_4_6_8: 4th-point exact zero error = `True` (err=0/1)
- q3_odd_b3_5_7_9: 4th-point exact zero error = `True` (err=0/1)

## Exp 1D: Precision Resource Dimension (Lemma 3)
- `d=3`: measured slope = `-0.3895` (theoretical `-0.3333`)
- `d=2`: measured slope = `-0.5306` (theoretical `-0.5`)
- `d=1`: measured slope = `-0.4466` (theoretical `-1.0`)

- Elapsed time: 3.86 s