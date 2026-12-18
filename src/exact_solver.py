"""
Exact integer grid search solver and local linearized lower bound (L_b_lin).
Uses exact int64 (with automatic fallback to Python arbitrary-precision int)
and fractions.Fraction.
AST assert count: 0 (no assert statements).
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Any

import numpy as np


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b) if a and b else 0


def _lcm_list(nums: list[int]) -> int:
    res = 1
    for n in nums:
        if n != 0:
            res = _lcm(res, n)
    return res


def extract_delta_coeffs(
    tensors: list[list[list[list[Fraction]]]],
) -> list[tuple[Fraction, Fraction, Fraction, Fraction]]:
    """
    For each player i, express Delta_i(x_j, x_k) = c0 + c1*x_j + c2*x_k + c3*x_j*x_k.
    (For i=0: (j,k)=(1,2); for i=1: (j,k)=(0,2); for i=2: (j,k)=(0,1)).
    """
    coeffs: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
    for i in range(3):
        if i == 0:
            d00 = tensors[0][1][0][0] - tensors[0][0][0][0]
            d10 = tensors[0][1][1][0] - tensors[0][0][1][0]
            d01 = tensors[0][1][0][1] - tensors[0][0][0][1]
            d11 = tensors[0][1][1][1] - tensors[0][0][1][1]
        elif i == 1:
            d00 = tensors[1][0][1][0] - tensors[1][0][0][0]
            d10 = tensors[1][1][1][0] - tensors[1][1][0][0]
            d01 = tensors[1][0][1][1] - tensors[1][0][0][1]
            d11 = tensors[1][1][1][1] - tensors[1][1][0][1]
        else:
            d00 = tensors[2][0][0][1] - tensors[2][0][0][0]
            d10 = tensors[2][1][0][1] - tensors[2][1][0][0]
            d01 = tensors[2][0][1][1] - tensors[2][0][1][0]
            d11 = tensors[2][1][1][1] - tensors[2][1][1][0]

        c0 = d00
        c1 = d10 - d00
        c2 = d01 - d00
        c3 = d11 - d10 - d01 + d00
        coeffs.append((c0, c1, c2, c3))
    return coeffs


def _frac_record(val: Fraction) -> dict[str, Any]:
    return {
        "frac": f"{val.numerator}/{val.denominator}",
        "float": round(float(val), 8),
    }


def solve_exact_grid(
    tensors: list[list[list[list[Fraction]]]],
    p_star: tuple[Fraction, Fraction, Fraction],
    b: int,
) -> dict[str, Any]:
    """
    Exact integer grid search on {0, ..., 2^b}^3.
    Returns R_b_glob, R_b_loc (+-2/2^b), R_b_round, argmin_k, norm_R_b_glob = 2^b * R_b_glob.
    """
    n = 1 << b
    coeffs = extract_delta_coeffs(tensors)
    denoms = [c.denominator for tup in coeffs for c in tup]
    d_lcm = _lcm_list(denoms)

    int_coeffs = [
        tuple(int(c * d_lcm) for c in tup)
        for tup in coeffs
    ]

    # Check int64 overflow bound: N^3 * max_sum_abs_c < 2^62
    max_abs_sum = max(sum(abs(v) for v in tup) for tup in int_coeffs)
    max_possible = (n ** 3) * max_abs_sum
    use_int64 = max_possible < (1 << 62)
    dtype = np.int64 if use_int64 else object

    k_vec = np.arange(n + 1, dtype=dtype)
    kj = k_vec[:, None]
    kk = k_vec[None, :]

    d_mats = []
    for c0, c1, c2, c3 in int_coeffs:
        mat = c0 * (n * n) + c1 * n * kj + c2 * n * kk + c3 * kj * kk
        d_mats.append(mat)

    d0, d1, d2 = d_mats
    reg0 = np.maximum(
        0,
        np.maximum(
            (n - k_vec)[:, None, None] * d0[None, :, :],
            -k_vec[:, None, None] * d0[None, :, :],
        ),
    )
    reg1 = np.maximum(
        0,
        np.maximum(
            (n - k_vec)[None, :, None] * d1[:, None, :],
            -k_vec[None, :, None] * d1[:, None, :],
        ),
    )
    reg2 = np.maximum(
        0,
        np.maximum(
            (n - k_vec)[None, None, :] * d2[:, :, None],
            -k_vec[None, None, :] * d2[:, :, None],
        ),
    )

    max_reg = np.maximum(reg0, np.maximum(reg1, reg2))
    scale = d_lcm * (n ** 3)

    min_int = int(max_reg.min())
    argmin_flat = int(max_reg.argmin())
    argmin_k = [int(idx) for idx in np.unravel_index(argmin_flat, max_reg.shape)]

    r_glob = Fraction(min_int, scale)
    norm_r_glob = r_glob * n

    # Local neighborhood: +-2 / 2^b around p_star
    loc_ranges = []
    round_k = []
    for p_i in p_star:
        target = p_i * n
        nearest = int(target.numerator // target.denominator)
        # Round to nearest integer (tie-break: standard)
        rem = target - nearest
        if rem > Fraction(1, 2):
            nearest += 1
        nearest = max(0, min(n, nearest))
        round_k.append(nearest)

        lo = max(0, math.floor(float(target)) - 2)
        hi = min(n, math.ceil(float(target)) + 2)
        loc_ranges.append((lo, hi + 1))

    sub_reg = max_reg[
        loc_ranges[0][0]:loc_ranges[0][1],
        loc_ranges[1][0]:loc_ranges[1][1],
        loc_ranges[2][0]:loc_ranges[2][1],
    ]
    r_loc = Fraction(int(sub_reg.min()), scale)
    r_round = Fraction(int(max_reg[round_k[0], round_k[1], round_k[2]]), scale)

    return {
        "b": b,
        "used_int64": use_int64,
        "R_b_glob": _frac_record(r_glob),
        "R_b_loc": _frac_record(r_loc),
        "R_b_round": _frac_record(r_round),
        "norm_R_b_glob": _frac_record(norm_r_glob),
        "argmin_k": argmin_k,
        "round_k": round_k,
    }


def compute_local_linearized_bound(
    jac: list[list[Fraction]],
    p_star: tuple[Fraction, Fraction, Fraction],
    b: int,
    radius: int = 3,
) -> dict[str, Any]:
    """
    Exact Fraction computation of L_b_lin(G) and theoretical lower bound L_b_lin_abs(G)
    over k in N_3(p^*).
    """
    n = 1 << b
    ranges: list[range] = []
    for p_i in p_star:
        target = p_i * n
        lo = max(0, math.floor(float(target)) - radius)
        hi = min(n, math.ceil(float(target)) + radius)
        ranges.append(range(lo, hi + 1))

    m_vec = [min(p_i, Fraction(1) - p_i) for p_i in p_star]

    best_lin: Fraction | None = None
    best_abs: Fraction | None = None

    for k0 in ranges[0]:
        d0 = Fraction(k0, n) - p_star[0]
        for k1 in ranges[1]:
            d1 = Fraction(k1, n) - p_star[1]
            for k2 in ranges[2]:
                d2 = Fraction(k2, n) - p_star[2]
                delta = (d0, d1, d2)

                max_lin = Fraction(0)
                max_abs = Fraction(0)
                for i in range(3):
                    j_dot = (
                        jac[i][0] * delta[0]
                        + jac[i][1] * delta[1]
                        + jac[i][2] * delta[2]
                    )
                    val_lin = max(
                        (Fraction(1) - p_star[i]) * j_dot,
                        -p_star[i] * j_dot,
                    )
                    val_abs = m_vec[i] * abs(j_dot)
                    if val_lin > max_lin:
                        max_lin = val_lin
                    if val_abs > max_abs:
                        max_abs = val_abs

                if best_lin is None or max_lin < best_lin:
                    best_lin = max_lin
                if best_abs is None or max_abs < best_abs:
                    best_abs = max_abs

    if best_lin is None:
        best_lin = Fraction(0)
    if best_abs is None:
        best_abs = Fraction(0)

    return {
        "L_b_lin": _frac_record(best_lin),
        "L_b_lin_abs": _frac_record(best_abs),
    }
