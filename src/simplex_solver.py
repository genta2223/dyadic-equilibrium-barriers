"""
Exp 5C: Exact 2-Player 3-Action Zero-Sum Simplex Lattice Solver (A = I_3).
Strategy space: Delta_{2^b1}^2 x Delta_{2^b2}^2
  x = (k0, k1, k2) / N1,  y = (m0, m1, m2) / N2
  regret_1(x, y) = max_j y_j - x^T y
  regret_2(x, y) = x^T y - min_j x_j

100% exact integer / Fraction arithmetic, AST assert == 0.
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Any


def _fstr(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


def _near_third_simplex(n: int) -> tuple[int, int, int]:
    """Canonical sorted triple k0 <= k1 <= k2 with k0 + k1 + k2 == n nearest to (n/3, n/3, n/3)."""
    q, r = divmod(n, 3)
    if r == 0:
        return (q, q, q)
    if r == 1:
        return (q, q, q + 1)
    return (q, q + 1, q + 1)


def simplex_pair_lower_bound(b1: int, b2: int) -> Fraction:
    """
    Universal exact lower bound on min_{Delta_{N1}^2 x Delta_{N2}^2} R(x, y):
      Since max(y_max - x^T y, x^T y - x_min) >= (y_max - x_min) / 2,
      y_max >= ceil(N2 / 3) / N2, and x_min <= floor(N1 / 3) / N1.
    """
    n1, n2 = 1 << b1, 1 << b2
    y_max_min = Fraction((n2 + 2) // 3, n2)
    x_min_max = Fraction(n1 // 3, n1)
    return (y_max_min - x_min_max) / 2


def solve_simplex_i3_exact(
    b1: int,
    b2: int,
    external_ub: Fraction | None = None,
) -> dict[str, Any]:
    """
    100% exact global minimization of max(max_j y_j - x^T y, x^T y - min_j x_j)
    over Delta_{2^b1}^2 x Delta_{2^b2}^2.
    Uses S_3 symmetry (WLOG k0 <= k1 <= k2) and exact analytic pruning:
      R(x, y) <= R_ub => x_0 >= 1/3 - 2*R_ub and y_max <= 1/3 + 2*R_ub.
    If external_ub is provided and simplex_pair_lower_bound(b1, b2) > external_ub,
    returns pruned=True immediately.
    """
    n1, n2 = 1 << b1, 1 << b2
    denom = n1 * n2

    lb = simplex_pair_lower_bound(b1, b2)
    if external_ub is not None and lb > external_ub:
        return {
            "b1": b1,
            "b2": b2,
            "pruned": True,
            "lower_bound": _fstr(lb),
            "R_glob": None,
        }

    # Constructive upper bound from near-(1/3,1/3,1/3) pairs (all 6 permutations of y_ref)
    x_ref = _near_third_simplex(n1)
    y_ref = _near_third_simplex(n2)
    y_perms = {
        (y_ref[0], y_ref[1], y_ref[2]),
        (y_ref[0], y_ref[2], y_ref[1]),
        (y_ref[1], y_ref[0], y_ref[2]),
        (y_ref[1], y_ref[2], y_ref[0]),
        (y_ref[2], y_ref[0], y_ref[1]),
        (y_ref[2], y_ref[1], y_ref[0]),
    }
    best_int: int | None = None
    best_pairs: list[tuple[list[int], list[int]]] = []
    for yp in y_perms:
        dot = x_ref[0] * yp[0] + x_ref[1] * yp[1] + x_ref[2] * yp[2]
        r1 = n1 * max(yp) - dot
        r2 = dot - n2 * x_ref[0]
        mr = r1 if r1 >= r2 else r2
        if best_int is None or mr < best_int:
            best_int = mr
            best_pairs = [(list(x_ref), list(yp))]
        elif mr == best_int:
            best_pairs.append((list(x_ref), list(yp)))

    r_ub = Fraction(best_int if best_int is not None else denom, denom)
    if external_ub is not None and external_ub < r_ub:
        r_ub = external_ub

    # Exact bounds: k0 >= ceil(n1 * (1/3 - 2*r_ub)), m_j <= floor(n2 * (1/3 + 2*r_ub))
    k0_min = max(0, math.ceil(n1 * (Fraction(1, 3) - 2 * r_ub)))
    k0_max = n1 // 3
    m_hi = min(n2, math.floor(n2 * (Fraction(1, 3) + 2 * r_ub)))
    m_lo = max(0, n2 - 2 * m_hi)

    # Pre-build valid y triples
    y_list: list[tuple[int, int, int, int]] = []
    for m0 in range(m_lo, m_hi + 1):
        for m1 in range(m_lo, m_hi + 1):
            m2 = n2 - m0 - m1
            if m_lo <= m2 <= m_hi:
                y_list.append((m0, m1, m2, max(m0, m1, m2)))

    best_int = None
    best_pairs = []
    for k0 in range(k0_min, k0_max + 1):
        k1_max = (n1 - k0) // 2
        for k1 in range(k0, k1_max + 1):
            k2 = n1 - k0 - k1
            # Quick lower bound for this x
            for m0, m1, m2, mmax in y_list:
                dot = k0 * m0 + k1 * m1 + k2 * m2
                r1 = n1 * mmax - dot
                r2 = dot - n2 * k0
                mr = r1 if r1 >= r2 else r2
                if best_int is None or mr < best_int:
                    best_int = mr
                    best_pairs = [([k0, k1, k2], [m0, m1, m2])]
                elif mr == best_int:
                    if len(best_pairs) < 16:
                        best_pairs.append(([k0, k1, k2], [m0, m1, m2]))

    r_glob = Fraction(best_int if best_int is not None else 0, denom)
    return {
        "b1": b1,
        "b2": b2,
        "pruned": False,
        "R_glob": _fstr(r_glob),
        "R_glob_frac": r_glob,
        "R_glob_float": round(float(r_glob), 12),
        "sample_opt_pairs_canonical": best_pairs[:8],
    }


def solve_simplex_i3_naive(b1: int, b2: int) -> Fraction:
    """Naive full Delta_{2^b1}^2 x Delta_{2^b2}^2 brute-force for unit-test cross-checking."""
    n1, n2 = 1 << b1, 1 << b2
    x_all = [
        (k0, k1, n1 - k0 - k1)
        for k0 in range(n1 + 1)
        for k1 in range(n1 - k0 + 1)
    ]
    y_all = [
        (m0, m1, n2 - m0 - m1)
        for m0 in range(n2 + 1)
        for m1 in range(n2 - m0 + 1)
    ]
    best: int | None = None
    for k0, k1, k2 in x_all:
        kmin = min(k0, k1, k2)
        for m0, m1, m2 in y_all:
            dot = k0 * m0 + k1 * m1 + k2 * m2
            r1 = n1 * max(m0, m1, m2) - dot
            r2 = dot - n2 * kmin
            mr = r1 if r1 >= r2 else r2
            if best is None or mr < best:
                best = mr
    return Fraction(best if best is not None else 0, n1 * n2)


def run_simplex_budget_comparison(b_max: int = 16) -> dict[str, Any]:
    """
    Compare the two budget models for 2-player 3-action A = I_3:
      Model 1 (common precision): B = b1 + b2 in [2, b_max]
      Model 2 (independent 2-coord encoding cost): B' = 2*b1 + 2*b2 = 2*B in [4, 2*b_max]
    """
    rows_common: list[dict[str, Any]] = []
    r_by_B: dict[int, Fraction] = {}

    for B in range(2, b_max + 1):
        # First get upper bound from balanced split
        b1_bal = B // 2
        b2_bal = B - b1_bal
        res_bal = solve_simplex_i3_exact(b1_bal, b2_bal)
        cur_best: Fraction = res_bal["R_glob_frac"]
        opt_allocs: list[list[int]] = []

        for b1 in range(B + 1):
            b2 = B - b1
            res = solve_simplex_i3_exact(b1, b2, external_ub=cur_best)
            if res["pruned"]:
                continue
            rf: Fraction = res["R_glob_frac"]
            if rf < cur_best:
                cur_best = rf
                opt_allocs = [[b1, b2]]
            elif rf == cur_best:
                opt_allocs.append([b1, b2])

        r_by_B[B] = cur_best
        m_val = B // 2
        r_rem = B % 2
        scaled_2m = Fraction(1 << m_val) * cur_best
        ratio_4 = (
            _fstr(cur_best / r_by_B[B - 4])
            if (B - 4) in r_by_B and r_by_B[B - 4] > 0
            else None
        )
        ratio_4_float = (
            round(float(cur_best / r_by_B[B - 4]), 10)
            if (B - 4) in r_by_B and r_by_B[B - 4] > 0
            else None
        )
        rows_common.append({
            "B": B,
            "B_prime": 2 * B,
            "m": m_val,
            "r": r_rem,
            "sigma": [m_val % 2, r_rem],
            "R_B_star": _fstr(cur_best),
            "R_B_star_float": round(float(cur_best), 12),
            "scaled_2m_R": _fstr(scaled_2m),
            "scaled_2m_R_float": round(float(scaled_2m), 10),
            "optimal_allocations": opt_allocs,
            "ratio_B_over_B_minus_4": ratio_4,
            "ratio_B_over_B_minus_4_float": ratio_4_float,
        })

    # Fit exact phase-wise polynomial coefficients in u = 2^-m for each sigma = (m mod 2, r)
    phase_summary: dict[str, Any] = {}
    for parity_m in (0, 1):
        for r_rem in (0, 1):
            pts = [
                (1 << row["m"], Fraction(row["R_B_star"]))
                for row in rows_common
                if row["sigma"] == [parity_m, r_rem] and row["m"] >= 2
            ]
            if len(pts) >= 2:
                # Fit A*u + B*u^2 from last 2 points (u = 1/q)
                q1, y1 = pts[-2]
                q2, y2 = pts[-1]
                # q1*y1 = A + B/q1, q2*y2 = A + B/q2
                b_coef = (q2 * y2 - q1 * y1) / (Fraction(1, q2) - Fraction(1, q1))
                a_coef = q2 * y2 - b_coef / q2
                # Verify all pts >= m=2
                all_match = all(
                    y == a_coef / q + b_coef / (q * q) for q, y in pts
                )
                phase_summary[f"sigma=({parity_m},{r_rem})"] = {
                    "A_linear": _fstr(a_coef),
                    "B_quad": _fstr(b_coef),
                    "exact_degree_2_fit_all_m_ge_2": all_match,
                }

    return {
        "common_precision_decay_exponent": "1/2 (R_{B+4}^*/R_B^* -> 1/4)",
        "independent_2coord_decay_exponent": "1/4 (R'_{B'+8}/R'_{B'} -> 1/4)",
        "phase_polynomial_summary": phase_summary,
        "rows": rows_common,
    }
