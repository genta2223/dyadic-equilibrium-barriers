# Cycle 4 (PROOF PHASE) Report

- Total elapsed time: 7.646 s (`4A`: 0.862s, `4B`: 0.744s, `4C`: 0.759s, `4D`: 5.28s)

## Exp 4A (`P41`): Arbitrary-$N$ Tightness Family (`N = 3, 4, 5`)

| N | min_bracket | |det J| | pure_NE | A_N (N-th coeff) | A_N != 0 | exact poly coeffs (u^0..u^N) | b exact_zero |
|---:|---:|---:|---:|---|:---:|---|---|
| 3 | `2/3` | 1 | 0 | **`1/27`** | True | `['0/1', '2/9', '-7/27', '1/27']` | `[(2, True), (4, True), (6, True), (8, True)]` |
| 4 | `7/9` | 1 | 0 | **`-1/81`** | True | `['0/1', '2/9', '-2/9', '1/81', '-1/81']` | `[(2, True), (4, True), (6, True)]` |
| 5 | `23/27` | 1 | 0 | **`1/243`** | True | `['0/1', '2/9', '-2/9', '0/1', '-1/243', '1/243']` | `[(2, True), (4, True), (6, True)]` |

## Exp 4B (`P42`): Uncapped Free-Budget Infinite-Tail Certification

| Case | d | delta_out | leaves | db range | total cands | winning ties | P_win(u) | u_crit (type) | Certified m0 |
|---|---:|---|---:|---|---:|---:|---|---|---:|
| Part 1 (B=3m) | 3 | `11/1536` (0.0071614583) | 42 | `[-1, 2]` | 98 | 2 (`[[-1, 1, 0], [0, 0, 0]]`) | `['0/1', '1/9', '-4/27', '1/27']` | `1/64` (certified_rational_lower_bound) | **6** |
| Part 2 (B=2m+1) | 2 | `13/1536` (0.0084635417) | 26 | `[-1, 1]` | 19 | 1 (`[[0, 0, 1]]`) | `['0/1', '1/9', '-1/9']` | `1/64` (certified_rational_lower_bound) | **6** |

## Exp 4C (`P43`): Uniform Critical-Point Certification (`t in [1, 2]`)

- 4D outer bound (`r0 = 1/32`, `t in [1, 2]`): `delta_out = 671/262144` (`0.0025596619`), `1071` disjoint 4D leaves.
- Uniform localization: `M_exact = 1024/261` (`3.923372`), `|C_M| = 512` (`510` third branches uniformly excluded via `1040` Sturm checks).
- Uniform threshold: **`b0 = 10`** (`u_crit = 1/1024`, `certified_rational_lower_bound`).
- Exact identity `R_A - R_B = (3q - (3q-1)t)/(9q^3)` verified: **True**.

## Exp 4D (`P44`): Zero-Shared-Code Independent Checker & 5-Mutation Suite

| Certificate | Valid Accepted | M1_drop_leaf | M2_inflate_delta | M3_drop_cand | M4_flip_sign | M5_lower_thresh | False Accepts |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---:|
| `cert_4B_part1` | **True** | REJECT | REJECT | REJECT | REJECT | REJECT | **0** |
| `cert_4B_part2` | **True** | REJECT | REJECT | REJECT | REJECT | REJECT | **0** |
| `cert_4C_uniform_t` | **True** | REJECT | REJECT | REJECT | REJECT | REJECT | **0** |
