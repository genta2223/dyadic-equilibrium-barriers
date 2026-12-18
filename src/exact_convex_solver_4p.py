"""
Exact 4-player 2-action convex binary-search global solver and boundary NE certifier.
Exploits convexity of g(x_{i_max}) = max_{r in {0,1,2,3}} regret_r(x0, x1, x2, x3).
100% exact int64 (with arbitrary-precision object fallback) and Fraction arithmetic.
AST assert count: 0 (no assert statements).
"""

from __future__ import annotations

from fractions import Fraction
import heapq
from typing import Any, Callable

import numpy as np

from src.exact_certifier import RationalInterval
from src.exact_solver import _lcm_list

OTHER_TRIPLES_4P = (
    (1, 2, 3),
    (0, 2, 3),
    (0, 1, 3),
    (0, 1, 2),
)


def extract_trilinear_coeffs_4p(
    delta_fns: list[Callable[[Fraction, Fraction, Fraction], Fraction]],
) -> list[tuple[Fraction, ...]]:
    """
    Extract exact 8 trilinear coefficients (c0, c1, c2, c3, c4, c5, c6, c7)
    for each player i's Delta_i(xj, xk, xl):
      c0 + c1*xj + c2*xk + c3*xl + c4*xj*xk + c5*xj*xl + c6*xk*xl + c7*xj*xk*xl
    """
    out: list[tuple[Fraction, ...]] = []
    z, o = Fraction(0), Fraction(1)
    for fn in delta_fns:
        f000 = fn(z, z, z)
        f100 = fn(o, z, z)
        f010 = fn(z, o, z)
        f001 = fn(z, z, o)
        f110 = fn(o, o, z)
        f101 = fn(o, z, o)
        f011 = fn(z, o, o)
        f111 = fn(o, o, o)
        c0 = f000
        c1 = f100 - c0
        c2 = f010 - c0
        c3 = f001 - c0
        c4 = f110 - c0 - c1 - c2
        c5 = f101 - c0 - c1 - c3
        c6 = f011 - c0 - c2 - c3
        c7 = f111 - (c0 + c1 + c2 + c3 + c4 + c5 + c6)
        out.append((c0, c1, c2, c3, c4, c5, c6, c7))
    return out


def eval_trilinear_exact(
    coeffs: tuple[Fraction, ...],
    a: Fraction,
    b: Fraction,
    c: Fraction,
) -> Fraction:
    c0, c1, c2, c3, c4, c5, c6, c7 = coeffs
    return (
        c0
        + c1 * a
        + c2 * b
        + c3 * c
        + c4 * a * b
        + c5 * a * c
        + c6 * b * c
        + c7 * a * b * c
    )


def eval_trilinear_interval(
    coeffs: tuple[Fraction, ...],
    ia: RationalInterval,
    ib: RationalInterval,
    ic: RationalInterval,
) -> RationalInterval:
    """Exact range of a trilinear function on ia x ib x ic (attained at the 8 corners)."""
    vals = [
        eval_trilinear_exact(coeffs, a, b, c)
        for a in (ia.lo, ia.hi)
        for b in (ib.lo, ib.hi)
        for c in (ic.lo, ic.hi)
    ]
    return RationalInterval(min(vals), max(vals))


def eval_regret_interval_4p(
    coeffs_4p: list[tuple[Fraction, ...]],
    boxes: tuple[RationalInterval, RationalInterval, RationalInterval, RationalInterval],
) -> RationalInterval:
    """Exact sound enclosure of max_{i in {0,1,2,3}} regret_i(x) on 4D box."""
    reg_lo_max = Fraction(0)
    reg_hi_max = Fraction(0)
    one = Fraction(1)
    for i in range(4):
        j, k, l = OTHER_TRIPLES_4P[i]
        d_iv = eval_trilinear_interval(coeffs_4p[i], boxes[j], boxes[k], boxes[l])
        xi = boxes[i]
        if d_iv.lo > 0:
            r_lo = (one - xi.hi) * d_iv.lo
            r_hi = (one - xi.lo) * d_iv.hi
        elif d_iv.hi < 0:
            r_lo = xi.lo * (-d_iv.hi)
            r_hi = xi.hi * (-d_iv.lo)
        else:
            r_lo = Fraction(0)
            r_hi = max(Fraction(0), (one - xi.lo) * d_iv.hi, xi.hi * (-d_iv.lo))
        if r_lo > reg_lo_max:
            reg_lo_max = r_lo
        if r_hi > reg_hi_max:
            reg_hi_max = r_hi
    return RationalInterval(reg_lo_max, reg_hi_max)


def audit_boundary_zero_4p(
    delta_fns: list[Callable[[Fraction, Fraction, Fraction], Fraction]],
    p_star: tuple[Fraction, Fraction, Fraction, Fraction],
    max_splits_per_facet: int = 1000,
) -> dict[str, Any]:
    """
    Certify:
      1. p_star is an exact interior NE (Delta_i(p*) == 0 for all i=0..3)
      2. 0 pure NE across all 16 vertices
      3. Strictly positive regret lower bound across ALL 8 boundary facets x_i in {0, 1}
         (which simultaneously rules out all 16 vertices, 32 edges, 24 2D faces, 8 3D facets).
    """
    coeffs_4p = extract_trilinear_coeffs_4p(delta_fns)
    for i in range(4):
        j, k, l = OTHER_TRIPLES_4P[i]
        if eval_trilinear_exact(coeffs_4p[i], p_star[j], p_star[k], p_star[l]) != Fraction(0):
            raise ValueError(f"p_star not exact 4p NE for player {i}")

    pure_ne = 0
    for bits in range(16):
        x = tuple(Fraction((bits >> i) & 1) for i in range(4))
        ok = True
        for i in range(4):
            j, k, l = OTHER_TRIPLES_4P[i]
            d = eval_trilinear_exact(coeffs_4p[i], x[j], x[k], x[l])
            if (x[i] == 1 and d < 0) or (x[i] == 0 and d > 0):
                ok = False
                break
        if ok:
            pure_ne += 1

    unit = RationalInterval(Fraction(0), Fraction(1))
    facet_min_lo: Fraction | None = None
    total_splits = 0
    all_facets_positive = True

    for fixed_ax in range(4):
        for fixed_val in (Fraction(0), Fraction(1)):
            init_box = tuple(
                RationalInterval(fixed_val, fixed_val) if ax == fixed_ax else unit
                for ax in range(4)
            )
            iv = eval_regret_interval_4p(coeffs_4p, init_box)
            heap: list[tuple[Fraction, int, tuple[RationalInterval, ...]]] = [(iv.lo, 0, init_box)]
            counter = 1
            splits = 0
            while splits < max_splits_per_facet and heap and heap[0][0] <= Fraction(0):
                _, _, box = heapq.heappop(heap)
                free_axes = [ax for ax in range(4) if ax != fixed_ax]
                split_ax = max(free_axes, key=lambda ax: box[ax].width())
                mid = box[split_ax].midpoint()
                for child_iv in (
                    RationalInterval(box[split_ax].lo, mid),
                    RationalInterval(mid, box[split_ax].hi),
                ):
                    c_list = list(box)
                    c_list[split_ax] = child_iv
                    cbox = (c_list[0], c_list[1], c_list[2], c_list[3])
                    civ = eval_regret_interval_4p(coeffs_4p, cbox)
                    heapq.heappush(heap, (civ.lo, counter, cbox))
                    counter += 1
                splits += 1
            total_splits += splits
            f_lo = heap[0][0]
            if f_lo <= Fraction(0):
                all_facets_positive = False
            if facet_min_lo is None or f_lo < facet_min_lo:
                facet_min_lo = f_lo

    return {
        "pure_ne": pure_ne,
        "all_8_facets_strictly_positive": all_facets_positive,
        "boundary_min_regret_lower_bound": (
            f"{facet_min_lo.numerator}/{facet_min_lo.denominator}"
            if facet_min_lo is not None
            else "0/1"
        ),
        "boundary_splits": total_splits,
        "total_boundary_ne": 0 if (pure_ne == 0 and all_facets_positive) else -1,
    }


def solve_convex_global_4p(
    delta_fns: list[Callable[[Fraction, Fraction, Fraction], Fraction]],
    b_tuple: tuple[int, int, int, int],
    max_ties_save: int = 64,
) -> dict[str, Any]:
    """
    Exact global minimization over {0..2^b0} x {0..2^b1} x {0..2^b2} x {0..2^b3}
    via sliced vectorized integer binary search along i_max = argmax(b_tuple).
    """
    ns = tuple(1 << b for b in b_tuple)
    n0, n1, n2, n3 = ns
    coeffs_4p = extract_trilinear_coeffs_4p(delta_fns)
    denoms = [c.denominator for tup in coeffs_4p for c in tup]
    d_lcm = _lcm_list(denoms)
    int_coeffs = [tuple(int(c * d_lcm) for c in tup) for tup in coeffs_4p]

    max_abs_sum = max(sum(abs(v) for v in tup) for tup in int_coeffs)
    prod_n = n0 * n1 * n2 * n3
    use_int64 = (prod_n * max_abs_sum) < (1 << 60)
    dtype = np.int64 if use_int64 else object

    i_max = int(np.argmax(b_tuple))
    others = [i for i in range(4) if i != i_max]
    s_ax, j_ax, k_ax = others[0], others[1], others[2]

    n_imax = ns[i_max]
    ns_val, nj, nk = ns[s_ax], ns[j_ax], ns[k_ax]

    kj = np.arange(nj + 1, dtype=dtype)[:, None]
    kk = np.arange(nk + 1, dtype=dtype)[None, :]

    def eval_single_point(k0: int, k1: int, k2: int, k3: int) -> tuple[int, int, int, int]:
        ks = (k0, k1, k2, k3)
        regs = [0, 0, 0, 0]
        for i in range(4):
            ja, ka, la = OTHER_TRIPLES_4P[i]
            c0, c1, c2, c3, c4, c5, c6, c7 = int_coeffs[i]
            na, nb, nc = ns[ja], ns[ka], ns[la]
            va, vb, vc = ks[ja], ks[ka], ks[la]
            di = (
                c0 * na * nb * nc
                + c1 * va * nb * nc
                + c2 * na * vb * nc
                + c3 * na * nb * vc
                + c4 * va * vb * nc
                + c5 * va * nb * vc
                + c6 * na * vb * vc
                + c7 * va * vb * vc
            )
            regs[i] = max(0, (ns[i] - ks[i]) * di, -ks[i] * di)
        return regs[0], regs[1], regs[2], regs[3]

    global_min_int: int | None = None
    all_argmin_k: list[list[int]] = []
    num_ties = 0
    best_lex_k: list[int] | None = None
    active_players_first: list[int] = []

    for ks_i in range(ns_val + 1):
        ks_scalar = np.int64(ks_i) if use_int64 else ks_i

        def eval_slice(ki_arr: np.ndarray) -> np.ndarray:
            k_map = {i_max: ki_arr, s_ax: ks_scalar, j_ax: kj, k_ax: kk}
            g_max = None
            for i in range(4):
                ja, ka, la = OTHER_TRIPLES_4P[i]
                c0, c1, c2, c3, c4, c5, c6, c7 = int_coeffs[i]
                na, nb, nc = ns[ja], ns[ka], ns[la]
                va, vb, vc = k_map[ja], k_map[ka], k_map[la]
                di = (
                    c0 * (na * nb * nc)
                    + (c1 * nb * nc) * va
                    + (c2 * na * nc) * vb
                    + (c3 * na * nb) * vc
                    + (c4 * nc) * va * vb
                    + (c5 * nb) * va * vc
                    + (c6 * na) * vb * vc
                    + c7 * va * vb * vc
                )
                ki_v = k_map[i]
                ri = np.maximum(0, np.maximum((ns[i] - ki_v) * di, -ki_v * di))
                g_max = ri if g_max is None else np.maximum(g_max, ri)
            return g_max

        lo = np.zeros((nj + 1, nk + 1), dtype=dtype)
        hi = np.full((nj + 1, nk + 1), n_imax, dtype=dtype)

        while bool(np.any(lo < hi)):
            mid = (lo + hi) // 2
            g_mid = eval_slice(mid)
            g_next = eval_slice(np.minimum(mid + 1, n_imax))
            go_left = g_mid <= g_next
            hi = np.where(go_left, mid, hi)
            lo = np.where(go_left, lo, mid + 1)

        g_opt = eval_slice(lo)
        slice_min = int(g_opt.min())
        if global_min_int is not None and slice_min > global_min_int:
            continue

        if global_min_int is None or slice_min < global_min_int:
            global_min_int = slice_min
            all_argmin_k = []
            num_ties = 0
            best_lex_k = None
            active_players_first = []

        opt_2d = np.argwhere(g_opt == global_min_int)
        for jj, kk_val in opt_2d:
            jj_i, kk_i = int(jj), int(kk_val)
            ki_cur = int(lo[jj_i, kk_i])
            while ki_cur <= n_imax:
                pt = {i_max: ki_cur, s_ax: ks_i, j_ax: jj_i, k_ax: kk_i}
                k_vec = [pt[0], pt[1], pt[2], pt[3]]
                r0, r1, r2, r3 = eval_single_point(k_vec[0], k_vec[1], k_vec[2], k_vec[3])
                if max(r0, r1, r2, r3) == global_min_int:
                    num_ties += 1
                    if best_lex_k is None or k_vec < best_lex_k:
                        best_lex_k = k_vec
                        active_players_first = [
                            p for p, rv in enumerate((r0, r1, r2, r3)) if rv == global_min_int
                        ]
                    if len(all_argmin_k) < max_ties_save:
                        all_argmin_k.append(k_vec)
                    ki_cur += 1
                else:
                    break

    all_argmin_k.sort()
    if best_lex_k is not None and (not all_argmin_k or all_argmin_k[0] != best_lex_k):
        all_argmin_k = [best_lex_k] + [k for k in all_argmin_k if k != best_lex_k][: max_ties_save - 1]

    r_glob = Fraction(global_min_int if global_min_int is not None else 0, d_lcm * prod_n)
    return {
        "b_tuple": list(b_tuple),
        "used_int64": use_int64,
        "R_glob": {
            "frac": f"{r_glob.numerator}/{r_glob.denominator}",
            "float": round(float(r_glob), 12),
        },
        "num_ties": num_ties,
        "all_argmin_k": all_argmin_k,
        "argmin_k": all_argmin_k[0] if all_argmin_k else [0, 0, 0, 0],
        "active_players": active_players_first,
    }
