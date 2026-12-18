"""
Cycle 1 (PURE DISCOVERY): Anisotropic exact integer grid search, local high-b search,
asymmetric lattice distance L_q, and exact Fraction 3rd-order linear solver.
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


def solve_anisotropic_grid(
    tensors: list[list[list[list[Fraction]]]],
    p_star: tuple[Fraction, Fraction, Fraction],
    b_tuple: tuple[int, int, int],
    loc_radius: int = 2,
) -> dict[str, Any]:
    """
    Exact integer grid search on {0, ..., 2^b0} x {0, ..., 2^b1} x {0, ..., 2^b2}.
    Returns R_glob, R_loc, num_ties, active_players, argmin_k.
    """
    n0, n1, n2 = (1 << b_tuple[0]), (1 << b_tuple[1]), (1 << b_tuple[2])
    coeffs = extract_delta_coeffs(tensors)
    denoms = [c.denominator for tup in coeffs for c in tup]
    d_lcm = _lcm_list(denoms)
    int_coeffs = [tuple(int(c * d_lcm) for c in tup) for tup in coeffs]

    # Scale for each player's regret:
    # player 0: D * n0 * n1 * n2 * regret_0
    # player 1: D * n0 * n1 * n2 * regret_1
    # player 2: D * n0 * n1 * n2 * regret_2
    max_abs_sum = max(sum(abs(v) for v in tup) for tup in int_coeffs)
    max_n = max(n0, n1, n2)
    use_int64 = (n0 * n1 * n2 * max_abs_sum) < (1 << 62)
    dtype = np.int64 if use_int64 else object

    k0 = np.arange(n0 + 1, dtype=dtype)
    k1 = np.arange(n1 + 1, dtype=dtype)
    k2 = np.arange(n2 + 1, dtype=dtype)

    c0_0, c0_1, c0_2, c0_3 = int_coeffs[0]
    d0 = c0_0 * (n1 * n2) + c0_1 * n2 * k1[:, None] + c0_2 * n1 * k2[None, :] + c0_3 * k1[:, None] * k2[None, :]
    reg0 = np.maximum(
        0,
        np.maximum((n0 - k0)[:, None, None] * d0[None, :, :], -k0[:, None, None] * d0[None, :, :]),
    )

    c1_0, c1_1, c1_2, c1_3 = int_coeffs[1]
    d1 = c1_0 * (n0 * n2) + c1_1 * n2 * k0[:, None] + c1_2 * n0 * k2[None, :] + c1_3 * k0[:, None] * k2[None, :]
    reg1 = np.maximum(
        0,
        np.maximum((n1 - k1)[None, :, None] * d1[:, None, :], -k1[None, :, None] * d1[:, None, :]),
    )

    c2_0, c2_1, c2_2, c2_3 = int_coeffs[2]
    d2 = c2_0 * (n0 * n1) + c2_1 * n1 * k0[:, None] + c2_2 * n0 * k1[None, :] + c2_3 * k0[:, None] * k1[None, :]
    reg2 = np.maximum(
        0,
        np.maximum((n2 - k2)[None, None, :] * d2[:, :, None], -k2[None, None, :] * d2[:, :, None]),
    )

    max_reg = np.maximum(reg0, np.maximum(reg1, reg2))
    scale = d_lcm * n0 * n1 * n2

    min_int = int(max_reg.min())
    tie_coords = np.argwhere(max_reg == min_int)
    num_ties = int(len(tie_coords))
    argmin_k = [int(v) for v in tie_coords[0]]

    i0, i1, i2 = argmin_k
    active_players = [
        p for p, arr in enumerate((reg0, reg1, reg2))
        if int(arr[i0, i1, i2]) == min_int
    ]

    r_glob = Fraction(min_int, scale)

    # Local neighborhood
    ns = (n0, n1, n2)
    loc_ranges = []
    for p_i, n_i in zip(p_star, ns):
        target = p_i * n_i
        lo = max(0, math.floor(float(target)) - loc_radius)
        hi = min(n_i, math.ceil(float(target)) + loc_radius)
        loc_ranges.append((lo, hi + 1))

    sub_reg = max_reg[
        loc_ranges[0][0]:loc_ranges[0][1],
        loc_ranges[1][0]:loc_ranges[1][1],
        loc_ranges[2][0]:loc_ranges[2][1],
    ]
    r_loc = Fraction(int(sub_reg.min()), scale)

    return {
        "b_tuple": list(b_tuple),
        "used_int64": use_int64,
        "R_glob": _frac_record(r_glob),
        "R_loc": _frac_record(r_loc),
        "num_ties": num_ties,
        "active_players": active_players,
        "argmin_k": argmin_k,
    }


def solve_local_grid_exact(
    tensors: list[list[list[list[Fraction]]]],
    p_star: tuple[Fraction, Fraction, Fraction],
    b: int,
    radius: int = 8,
) -> dict[str, Any]:
    """
    Exact Fraction local grid search around p_star within +-radius/2^b.
    Used for b=8,9,10 where full 3D grid is huge, after verifying radius sufficiency at b=6,7.
    """
    n = 1 << b
    coeffs = extract_delta_coeffs(tensors)
    ranges = []
    for p_i in p_star:
        target = p_i * n
        lo = max(0, math.floor(float(target)) - radius)
        hi = min(n, math.ceil(float(target)) + radius)
        ranges.append(range(lo, hi + 1))

    best_reg: Fraction | None = None
    best_k = [0, 0, 0]
    num_ties = 0

    for k0 in ranges[0]:
        x0 = Fraction(k0, n)
        for k1 in ranges[1]:
            x1 = Fraction(k1, n)
            for k2 in ranges[2]:
                x2 = Fraction(k2, n)
                d0 = coeffs[0][0] + coeffs[0][1] * x1 + coeffs[0][2] * x2 + coeffs[0][3] * x1 * x2
                d1 = coeffs[1][0] + coeffs[1][1] * x0 + coeffs[1][2] * x2 + coeffs[1][3] * x0 * x2
                d2 = coeffs[2][0] + coeffs[2][1] * x0 + coeffs[2][2] * x1 + coeffs[2][3] * x0 * x1
                r0 = max(Fraction(0), (Fraction(1) - x0) * d0, -x0 * d0)
                r1 = max(Fraction(0), (Fraction(1) - x1) * d1, -x1 * d1)
                r2 = max(Fraction(0), (Fraction(1) - x2) * d2, -x2 * d2)
                mr = max(r0, r1, r2)
                if best_reg is None or mr < best_reg:
                    best_reg = mr
                    best_k = [k0, k1, k2]
                    num_ties = 1
                elif mr == best_reg:
                    num_ties += 1

    if best_reg is None:
        best_reg = Fraction(0)
    return {
        "b": b,
        "radius": radius,
        "R_loc": _frac_record(best_reg),
        "num_ties": num_ties,
        "argmin_k": best_k,
    }


def compute_asymmetric_lattice_distance(
    jac: list[list[Fraction]],
    p_star: tuple[Fraction, Fraction, Fraction],
    q: int,
    z_radius: int = 6,
) -> dict[str, Any]:
    """
    Exact Fraction computation of L_q = min_{k in Z^3, |k - q*p| <= z_radius} Phi_p(J (k - q*p)).
    """
    ranges = []
    for p_i in p_star:
        center = round(float(p_i * q))
        ranges.append(range(center - z_radius, center + z_radius + 1))

    best_val: Fraction | None = None
    best_z = [Fraction(0), Fraction(0), Fraction(0)]
    for k0 in ranges[0]:
        z0 = Fraction(k0) - q * p_star[0]
        for k1 in ranges[1]:
            z1 = Fraction(k1) - q * p_star[1]
            for k2 in ranges[2]:
                z2 = Fraction(k2) - q * p_star[2]
                z = (z0, z1, z2)
                max_phi = Fraction(0)
                for i in range(3):
                    jz = jac[i][0] * z[0] + jac[i][1] * z[1] + jac[i][2] * z[2]
                    phi_i = max((Fraction(1) - p_star[i]) * jz, -p_star[i] * jz)
                    if phi_i > max_phi:
                        max_phi = phi_i
                if best_val is None or max_phi < best_val:
                    best_val = max_phi
                    best_z = [z0, z1, z2]

    if best_val is None:
        best_val = Fraction(0)
    return {
        "q": q,
        "L_q": _frac_record(best_val),
        "best_z": [f"{v.numerator}/{v.denominator}" for v in best_z],
    }


def solve_3rd_order_expansion(
    q_vals: tuple[int, int, int],
    r_vals: tuple[Fraction, Fraction, Fraction],
) -> tuple[Fraction, Fraction, Fraction]:
    """
    Solve R_b = A/q + B/q^2 + C/q^3 from 3 exact points (q1, q2, q3) using exact Fraction
    Gaussian elimination.
    """
    mat = [
        [Fraction(1, q), Fraction(1, q * q), Fraction(1, q * q * q), r]
        for q, r in zip(q_vals, r_vals)
    ]
    for col in range(3):
        piv = col
        while piv < 3 and mat[piv][col] == 0:
            piv += 1
        if piv == 3:
            raise ValueError("Singular system in 3rd-order expansion")
        mat[col], mat[piv] = mat[piv], mat[col]
        div = mat[col][col]
        for j in range(col, 4):
            mat[col][j] /= div
        for row in range(3):
            if row != col and mat[row][col] != 0:
                fac = mat[row][col]
                for j in range(col, 4):
                    mat[row][j] -= fac * mat[col][j]
    return (mat[0][3], mat[1][3], mat[2][3])
