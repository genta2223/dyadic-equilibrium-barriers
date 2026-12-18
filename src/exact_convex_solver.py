"""
Exact convex binary-search global solver for 3-player 2-action games.
Exploits convexity of g(x_i) = max_r regret_r(x_i, x_j, x_k) along the largest-bit axis.
Uses exact int64 (with automatic fallback to Python arbitrary-precision int) and Fraction.
AST assert count: 0 (no assert statements).
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Any

import numpy as np

from src.exact_solver import _lcm_list, extract_delta_coeffs


def _frac_record(val: Fraction) -> dict[str, Any]:
    return {
        "frac": f"{val.numerator}/{val.denominator}",
        "float": round(float(val), 10),
    }


def solve_convex_global(
    tensors: list[list[list[list[Fraction]]]],
    b_tuple: tuple[int, int, int],
    max_ties_save: int = 64,
) -> dict[str, Any]:
    """
    Exact global minimization over {0..2^b0} x {0..2^b1} x {0..2^b2}
    via vectorized integer binary search along i_max = argmax(b_tuple).
    """
    n0, n1, n2 = (1 << b_tuple[0]), (1 << b_tuple[1]), (1 << b_tuple[2])
    ns = (n0, n1, n2)
    coeffs = extract_delta_coeffs(tensors)
    denoms = [c.denominator for tup in coeffs for c in tup]
    d_lcm = _lcm_list(denoms)
    int_coeffs = [tuple(int(c * d_lcm) for c in tup) for tup in coeffs]

    max_abs_sum = max(sum(abs(v) for v in tup) for tup in int_coeffs)
    use_int64 = (n0 * n1 * n2 * max_abs_sum) < (1 << 60)
    dtype = np.int64 if use_int64 else object

    i_max = int(np.argmax(b_tuple))
    others = [i for i in range(3) if i != i_max]
    j_ax, k_ax = others[0], others[1]

    n_imax = ns[i_max]
    nj, nk = ns[j_ax], ns[k_ax]

    kj = np.arange(nj + 1, dtype=dtype)[:, None]
    kk = np.arange(nk + 1, dtype=dtype)[None, :]

    def eval_reg_all(ki_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k_map = {i_max: ki_arr, j_ax: kj, k_ax: kk}
        kv0, kv1, kv2 = k_map[0], k_map[1], k_map[2]

        c0_0, c0_1, c0_2, c0_3 = int_coeffs[0]
        d0 = c0_0 * (n1 * n2) + c0_1 * n2 * kv1 + c0_2 * n1 * kv2 + c0_3 * kv1 * kv2
        r0 = np.maximum(0, np.maximum((n0 - kv0) * d0, -kv0 * d0))

        c1_0, c1_1, c1_2, c1_3 = int_coeffs[1]
        d1 = c1_0 * (n0 * n2) + c1_1 * n2 * kv0 + c1_2 * n0 * kv2 + c1_3 * kv0 * kv2
        r1 = np.maximum(0, np.maximum((n1 - kv1) * d1, -kv1 * d1))

        c2_0, c2_1, c2_2, c2_3 = int_coeffs[2]
        d2 = c2_0 * (n0 * n1) + c2_1 * n1 * kv0 + c2_2 * n0 * kv1 + c2_3 * kv0 * kv1
        r2 = np.maximum(0, np.maximum((n2 - kv2) * d2, -kv2 * d2))

        return r0, r1, r2, np.maximum(r0, np.maximum(r1, r2))

    lo = np.zeros((nj + 1, nk + 1), dtype=dtype)
    hi = np.full((nj + 1, nk + 1), n_imax, dtype=dtype)

    while bool(np.any(lo < hi)):
        mid = (lo + hi) // 2
        _, _, _, g_mid = eval_reg_all(mid)
        _, _, _, g_next = eval_reg_all(np.minimum(mid + 1, n_imax))
        go_left = g_mid <= g_next
        hi = np.where(go_left, mid, hi)
        lo = np.where(go_left, lo, mid + 1)

    r0_opt, r1_opt, r2_opt, g_opt = eval_reg_all(lo)
    min_int = int(g_opt.min())
    opt_2d = np.argwhere(g_opt == min_int)

    all_argmin_k: list[list[int]] = []
    num_ties = 0
    best_lex_k: list[int] | None = None
    active_players_first: list[int] = []

    for jj, kk_val in opt_2d:
        jj_i, kk_i = int(jj), int(kk_val)
        ki_start = int(lo[jj_i, kk_i])

        # Collect flat minimum along i_max
        ki_cur = ki_start
        while ki_cur <= n_imax:
            # Evaluate single point
            pt = {i_max: ki_cur, j_ax: jj_i, k_ax: kk_i}
            kv0, kv1, kv2 = pt[0], pt[1], pt[2]
            c0_0, c0_1, c0_2, c0_3 = int_coeffs[0]
            d0 = c0_0 * (n1 * n2) + c0_1 * n2 * kv1 + c0_2 * n1 * kv2 + c0_3 * kv1 * kv2
            rv0 = max(0, (n0 - kv0) * d0, -kv0 * d0)

            c1_0, c1_1, c1_2, c1_3 = int_coeffs[1]
            d1 = c1_0 * (n0 * n2) + c1_1 * n2 * kv0 + c1_2 * n0 * kv2 + c1_3 * kv0 * kv2
            rv1 = max(0, (n1 - kv1) * d1, -kv1 * d1)

            c2_0, c2_1, c2_2, c2_3 = int_coeffs[2]
            d2 = c2_0 * (n0 * n1) + c2_1 * n1 * kv0 + c2_2 * n0 * kv1 + c2_3 * kv0 * kv1
            rv2 = max(0, (n2 - kv2) * d2, -kv2 * d2)

            if max(rv0, rv1, rv2) == min_int:
                num_ties += 1
                k_vec = [kv0, kv1, kv2]
                if best_lex_k is None or k_vec < best_lex_k:
                    best_lex_k = k_vec
                    active_players_first = [
                        p for p, rv in enumerate((rv0, rv1, rv2))
                        if rv == min_int
                    ]
                if len(all_argmin_k) < max_ties_save:
                    all_argmin_k.append(k_vec)
                ki_cur += 1
            else:
                break

    all_argmin_k.sort()
    if best_lex_k is not None and (not all_argmin_k or all_argmin_k[0] != best_lex_k):
        all_argmin_k = [best_lex_k] + [k for k in all_argmin_k if k != best_lex_k][: max_ties_save - 1]

    scale = d_lcm * n0 * n1 * n2
    r_glob = Fraction(min_int, scale)

    return {
        "b_tuple": list(b_tuple),
        "used_int64": use_int64,
        "R_glob": _frac_record(r_glob),
        "num_ties": num_ties,
        "all_argmin_k": all_argmin_k,
        "argmin_k": all_argmin_k[0] if all_argmin_k else [0, 0, 0],
        "active_players": active_players_first,
    }
