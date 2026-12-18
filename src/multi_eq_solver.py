"""
Exp 5A & 5B: Exact Multi-Equilibrium Selection Solver & 3-Box-Excluded Outer Certifier.
100% exact integer / Fraction arithmetic (no float comparisons, AST assert == 0).
"""

from __future__ import annotations

from fractions import Fraction
import heapq
import math
from typing import Any

from experiments.run_cycle1 import build_common_scale_tensors
from src.exact_certifier import (
    RationalInterval,
    _invert_3x3_exact,
    eval_bilinear_interval,
    eval_regret_interval_3p,
)
from src.exact_convex_solver import solve_convex_global
from src.exact_solver import _lcm_list, extract_delta_coeffs
from src.game_families import eval_delta


def _fstr(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


def build_exp5a_game() -> tuple[list[list[list[list[Fraction]]]], dict[str, tuple[Fraction, Fraction, Fraction]]]:
    """
    Exp 5A:
      F1 = y - (1/3 + z/4)
      F2 = 1/3 + z/3 - x
      F3 = -(x - 1/2)*(y - 29/60)
    Equilibria:
      E0 = (1/3, 1/3, 0)       [d=2, boundary]
      E1 = (1/2, 11/24, 1/2)   [d=1, interior]
      E2 = (8/15, 29/60, 3/5)  [d=3, interior]
    """
    tensors = build_common_scale_tensors([
        lambda y, z: y - (Fraction(1, 3) + z / 4),
        lambda x, z: Fraction(1, 3) + z / 3 - x,
        lambda x, y: -(x - Fraction(1, 2)) * (y - Fraction(29, 60)),
    ])
    eqs = {
        "E0": (Fraction(1, 3), Fraction(1, 3), Fraction(0)),
        "E1": (Fraction(1, 2), Fraction(11, 24), Fraction(1, 2)),
        "E2": (Fraction(8, 15), Fraction(29, 60), Fraction(3, 5)),
    }
    return tensors, eqs


def build_exp5b_game() -> tuple[list[list[list[list[Fraction]]]], dict[str, tuple[Fraction, Fraction, Fraction]]]:
    """
    Exp 5B:
      F1 = y - (1/3 + z/4)
      F2 = 1/3 + z/3 - x
      F3 = -(x - 4/9)*(y - 1/2)
    Equilibria:
      E0 = (1/3, 1/3, 0)      [d=2, boundary, period 2]
      E1 = (4/9, 5/12, 1/3)   [d=3, interior]
      E2 = (5/9, 1/2, 2/3)    [d=2, interior, period 6]
    """
    tensors = build_common_scale_tensors([
        lambda y, z: y - (Fraction(1, 3) + z / 4),
        lambda x, z: Fraction(1, 3) + z / 3 - x,
        lambda x, y: -(x - Fraction(4, 9)) * (y - Fraction(1, 2)),
    ])
    eqs = {
        "E0": (Fraction(1, 3), Fraction(1, 3), Fraction(0)),
        "E1": (Fraction(4, 9), Fraction(5, 12), Fraction(1, 3)),
        "E2": (Fraction(5, 9), Fraction(1, 2), Fraction(2, 3)),
    }
    return tensors, eqs


def build_exp6a_game(
    alpha: int | Fraction = 8,
) -> tuple[list[list[list[list[Fraction]]]], dict[str, tuple[Fraction, Fraction, Fraction]]]:
    """
    Exp 6A (alpha in {1, 2, 4, 8}):
      F1 = alpha * (y - (1/3 + z/4))
      F2 = 1/3 + z/3 - x
      F3 = -(x - 4/9)*(y - 1/2)
    Equilibria (invariant for all alpha > 0):
      E0 = (1/3, 1/3, 0)      [d=2, boundary, period 2]
      E1 = (4/9, 5/12, 1/3)   [d=3, interior]
      E2 = (5/9, 1/2, 2/3)    [d=2, interior, period 6]
    """
    a_f = Fraction(alpha)
    tensors = build_common_scale_tensors([
        lambda y, z: a_f * (y - (Fraction(1, 3) + z / 4)),
        lambda x, z: Fraction(1, 3) + z / 3 - x,
        lambda x, y: -(x - Fraction(4, 9)) * (y - Fraction(1, 2)),
    ])
    eqs = {
        "E0": (Fraction(1, 3), Fraction(1, 3), Fraction(0)),
        "E1": (Fraction(4, 9), Fraction(5, 12), Fraction(1, 3)),
        "E2": (Fraction(5, 9), Fraction(1, 2), Fraction(2, 3)),
    }
    return tensors, eqs


def audit_equilibria_exact(
    tensors: list[list[list[list[Fraction]]]],
    eqs: dict[str, tuple[Fraction, Fraction, Fraction]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    one = Fraction(1)
    for name, pt in eqs.items():
        deltas = [eval_delta(tensors[i], i, pt) for i in range(3)]
        regs = [
            max(Fraction(0), (one - pt[i]) * deltas[i], -pt[i] * deltas[i])
            for i in range(3)
        ]
        out[name] = {
            "point": [_fstr(v) for v in pt],
            "deltas": [_fstr(v) for v in deltas],
            "max_regret": _fstr(max(regs)),
            "is_exact_ne": max(regs) == Fraction(0),
        }
    return out


def _subtract_box_3d(
    boxes: list[tuple[RationalInterval, RationalInterval, RationalInterval]],
    hole: tuple[RationalInterval, RationalInterval, RationalInterval],
) -> list[tuple[RationalInterval, RationalInterval, RationalInterval]]:
    """Exact disjoint decomposition of (union of boxes) \\ hole."""
    out: list[tuple[RationalInterval, RationalInterval, RationalInterval]] = []
    for bx in boxes:
        # Check if disjoint
        if any(bx[ax].hi <= hole[ax].lo or hole[ax].hi <= bx[ax].lo for ax in range(3)):
            out.append(bx)
            continue
        # Subtract hole piece by piece along axes 0, 1, 2
        rem = bx
        for ax in range(3):
            lo, hi = rem[ax].lo, rem[ax].hi
            h_lo, h_hi = max(lo, hole[ax].lo), min(hi, hole[ax].hi)
            if lo < h_lo:
                left = list(rem)
                left[ax] = RationalInterval(lo, h_lo)
                out.append((left[0], left[1], left[2]))
            if h_hi < hi:
                right = list(rem)
                right[ax] = RationalInterval(h_hi, hi)
                out.append((right[0], right[1], right[2]))
            mid = list(rem)
            mid[ax] = RationalInterval(h_lo, h_hi)
            rem = (mid[0], mid[1], mid[2])
    return out


def certify_multi_eq_outer_lower_bound(
    tensors: list[list[list[list[Fraction]]]],
    eqs: dict[str, tuple[Fraction, Fraction, Fraction]],
    radii: dict[str, Fraction],
    target_delta: Fraction = Fraction(1, 2000),
    max_splits: int = 8000,
) -> dict[str, Any]:
    """
    Certify max_i regret_i(x) >= delta_out > 0 on [0,1]^3 \\ union_a B_inf(E_a, r_a)
    via exact rational box subtraction + adaptive interval branch-and-bound.
    """
    coeffs = extract_delta_coeffs(tensors)
    zero, one = Fraction(0), Fraction(1)
    unit = RationalInterval(zero, one)
    regions: list[tuple[RationalInterval, RationalInterval, RationalInterval]] = [(unit, unit, unit)]

    for name, pt in eqs.items():
        r = radii[name]
        hole = tuple(
            RationalInterval(max(zero, pt[ax] - r), min(one, pt[ax] + r))
            for ax in range(3)
        )
        regions = _subtract_box_3d(regions, (hole[0], hole[1], hole[2]))

    heap: list[tuple[Fraction, int, tuple[RationalInterval, RationalInterval, RationalInterval]]] = []
    counter = 0
    for box in regions:
        iv, _ = eval_regret_interval_3p(coeffs, box)
        heapq.heappush(heap, (iv.lo, counter, box))
        counter += 1

    splits = 0
    while splits < max_splits and heap and heap[0][0] < target_delta:
        _, _, box = heapq.heappop(heap)
        widths = [box[i].width() for i in range(3)]
        split_ax = 0
        if widths[1] > widths[split_ax]:
            split_ax = 1
        if widths[2] > widths[split_ax]:
            split_ax = 2
        mid = box[split_ax].midpoint()
        for child_iv in (
            RationalInterval(box[split_ax].lo, mid),
            RationalInterval(mid, box[split_ax].hi),
        ):
            c_list = list(box)
            c_list[split_ax] = child_iv
            cbox = (c_list[0], c_list[1], c_list[2])
            civ, _ = eval_regret_interval_3p(coeffs, cbox)
            heapq.heappush(heap, (civ.lo, counter, cbox))
            counter += 1
        splits += 1

    delta_out = heap[0][0] if heap else Fraction(0)
    return {
        "radii": {k: _fstr(v) for k, v in radii.items()},
        "delta_out": _fstr(delta_out),
        "delta_out_frac": delta_out,
        "delta_out_float": round(float(delta_out), 10),
        "splits": splits,
        "num_leaves": len(heap),
        "certified_positive": delta_out > Fraction(0),
    }


def compute_local_linear_lower_bound(
    tensors: list[list[list[list[Fraction]]]],
    eq_pt: tuple[Fraction, Fraction, Fraction],
    r_box: Fraction,
) -> Fraction:
    """
    Certify R(x) >= c_loc * ||x - eq_pt||_inf on B_inf(eq_pt, r_box) intersect [0,1]^3.
    Supports both strictly interior equilibria and boundary equilibria with z == 0, F_3 < 0.
    """
    coeffs = extract_delta_coeffs(tensors)
    zero, one = Fraction(0), Fraction(1)
    other_pairs = ((1, 2), (0, 2), (0, 1))

    # Boundary case: eq_pt[2] == 0 and eq_pt[0], eq_pt[1] in (0, 1)
    if eq_pt[2] == zero:
        box_x = RationalInterval(max(zero, eq_pt[0] - r_box), min(one, eq_pt[0] + r_box))
        box_y = RationalInterval(max(zero, eq_pt[1] - r_box), min(one, eq_pt[1] + r_box))
        f3_iv = eval_bilinear_interval(coeffs[2], box_x, box_y)
        if f3_iv.hi >= zero:
            raise ValueError(f"F3 not strictly negative on boundary box: {f3_iv}")
        gamma = -f3_iv.hi  # regret_3 >= gamma * z => z <= R / gamma
        m0 = min(eq_pt[0] - r_box, one - eq_pt[0] - r_box)
        m1 = min(eq_pt[1] - r_box, one - eq_pt[1] - r_box)
        # F1 = y - (1/3 + z/4) => |y - 1/3| <= |F1| + z/4 <= R/m0 + R/(4*gamma)
        # F2 = 1/3 + z/3 - x   => |x - 1/3| <= |F2| + z/3 <= R/m1 + R/(3*gamma)
        inv_c = max(
            Fraction(1) / gamma,
            Fraction(1) / m0 + Fraction(1, 4) / gamma,
            Fraction(1) / m1 + Fraction(1, 3) / gamma,
        )
        return Fraction(1) / inv_c

    # Interior case
    jac = [[Fraction(0) for _ in range(3)] for _ in range(3)]
    k_quad = Fraction(0)
    for i in range(3):
        j, k = other_pairs[i]
        _, c1, c2, c3 = coeffs[i]
        jac[i][j] = c1 + c3 * eq_pt[k]
        jac[i][k] = c2 + c3 * eq_pt[j]
        if abs(c3) > k_quad:
            k_quad = abs(c3)
    j_inv_inf = max(sum(abs(v) for v in row) for row in _invert_3x3_exact(jac))
    alpha = j_inv_inf * k_quad * r_box
    if alpha >= one:
        raise ValueError(f"Interior contraction alpha={alpha} >= 1 at {eq_pt}")
    m_min = min(min(eq_pt[i] - r_box, one - eq_pt[i] - r_box) for i in range(3))
    if m_min <= zero:
        raise ValueError(f"Interior box hits boundary at {eq_pt}")
    return ((one - alpha) * m_min) / j_inv_inf


def _eval_local_box_best(
    int_coeffs: list[tuple[int, int, int, int]],
    d_lcm: int,
    b_tuple: tuple[int, int, int],
    eq_pt: tuple[Fraction, Fraction, Fraction],
    max_dist: Fraction,
) -> tuple[Fraction | None, list[list[int]]]:
    """
    Exact search over all grid points k in {0..2^b_i} with |k_i/2^b_i - eq_pt[i]| <= max_dist.
    Returns (best_regret_or_None, argmin_k_list).
    """
    n0, n1, n2 = 1 << b_tuple[0], 1 << b_tuple[1], 1 << b_tuple[2]
    ns = (n0, n1, n2)
    ranges: list[range] = []
    for ax in range(3):
        lo_f = max(Fraction(0), eq_pt[ax] - max_dist) * ns[ax]
        hi_f = min(Fraction(1), eq_pt[ax] + max_dist) * ns[ax]
        k_lo = math.ceil(lo_f)
        k_hi = math.floor(hi_f)
        if k_lo > k_hi:
            return None, []
        ranges.append(range(k_lo, k_hi + 1))

    c0_0, c0_1, c0_2, c0_3 = int_coeffs[0]
    c1_0, c1_1, c1_2, c1_3 = int_coeffs[1]
    c2_0, c2_1, c2_2, c2_3 = int_coeffs[2]
    best_int: int | None = None
    best_ks: list[list[int]] = []

    for k0 in ranges[0]:
        for k1 in ranges[1]:
            d2 = c2_0 * (n0 * n1) + c2_1 * n1 * k0 + c2_2 * n0 * k1 + c2_3 * k0 * k1
            for k2 in ranges[2]:
                d0 = c0_0 * (n1 * n2) + c0_1 * n2 * k1 + c0_2 * n1 * k2 + c0_3 * k1 * k2
                r0 = max(0, (n0 - k0) * d0, -k0 * d0)
                d1 = c1_0 * (n0 * n2) + c1_1 * n2 * k0 + c1_2 * n0 * k2 + c1_3 * k0 * k2
                r1 = max(0, (n1 - k1) * d1, -k1 * d1)
                r2 = max(0, (n2 - k2) * d2, -k2 * d2)
                mr = max(r0, r1, r2)
                if best_int is None or mr < best_int:
                    best_int = mr
                    best_ks = [[k0, k1, k2]]
                elif mr == best_int:
                    if len(best_ks) < 16:
                        best_ks.append([k0, k1, k2])

    if best_int is None:
        return None, []
    return Fraction(best_int, d_lcm * n0 * n1 * n2), best_ks


def solve_multi_eq_budget_range(
    tensors: list[list[list[list[Fraction]]]],
    eqs: dict[str, tuple[Fraction, Fraction, Fraction]],
    radii: dict[str, Fraction],
    b_min: int,
    b_max: int,
    direct_global_up_to: int = 18,
    target_delta: Fraction = Fraction(1, 2000),
    max_splits: int = 8000,
) -> dict[str, Any]:
    """
    Exact uncapped budget optimization for B in [b_min, b_max] across multi-equilibrium games.
    Uses direct solve_convex_global for B <= direct_global_up_to, and exact 3-box-pruned
    global search (certified via delta_out and local linear lower bounds c_loc) for larger B.
    Also tracks exact per-equilibrium local optima R_B^(E0), R_B^(E1), R_B^(E2).
    """
    eq_audit = audit_equilibria_exact(tensors, eqs)
    outer = certify_multi_eq_outer_lower_bound(
        tensors, eqs, radii, target_delta=target_delta, max_splits=max_splits
    )
    delta_out: Fraction = outer["delta_out_frac"]
    if delta_out <= 0:
        raise ValueError(f"Failed to certify outer lower bound: {outer}")

    c_locs = {
        name: compute_local_linear_lower_bound(tensors, pt, radii[name])
        for name, pt in eqs.items()
    }

    coeffs = extract_delta_coeffs(tensors)
    d_lcm = _lcm_list([c.denominator for tup in coeffs for c in tup])
    int_coeffs = [tuple(int(c * d_lcm) for c in tup) for tup in coeffs]

    rows: list[dict[str, Any]] = []
    r_by_B: dict[int, Fraction] = {}

    for B in range(b_min, b_max + 1):
        # Step A: Constructive upper bound from nearest grid point to each equilibrium across all allocations
        r_ub: Fraction | None = None
        for b0 in range(B + 1):
            for b1 in range(B - b0 + 1):
                b2 = B - b0 - b1
                ns = (1 << b0, 1 << b1, 1 << b2)
                for pt in eqs.values():
                    k0 = min(ns[0], max(0, round(float(pt[0] * ns[0]))))
                    k1 = min(ns[1], max(0, round(float(pt[1] * ns[1]))))
                    k2 = min(ns[2], max(0, round(float(pt[2] * ns[2]))))
                    c0_0, c0_1, c0_2, c0_3 = int_coeffs[0]
                    c1_0, c1_1, c1_2, c1_3 = int_coeffs[1]
                    c2_0, c2_1, c2_2, c2_3 = int_coeffs[2]
                    d0 = c0_0 * (ns[1] * ns[2]) + c0_1 * ns[2] * k1 + c0_2 * ns[1] * k2 + c0_3 * k1 * k2
                    d1 = c1_0 * (ns[0] * ns[2]) + c1_1 * ns[2] * k0 + c1_2 * ns[0] * k2 + c1_3 * k0 * k2
                    d2 = c2_0 * (ns[0] * ns[1]) + c2_1 * ns[1] * k0 + c2_2 * ns[0] * k1 + c2_3 * k0 * k1
                    mr = max(
                        max(0, (ns[0] - k0) * d0, -k0 * d0),
                        max(0, (ns[1] - k1) * d1, -k1 * d1),
                        max(0, (ns[2] - k2) * d2, -k2 * d2),
                    )
                    rf = Fraction(mr, d_lcm * ns[0] * ns[1] * ns[2])
                    if r_ub is None or rf < r_ub:
                        r_ub = rf

        use_pruned = (B > direct_global_up_to) and (r_ub is not None) and (r_ub < delta_out)

        # Compute per-equilibrium local optima inside B_inf(E_a, r_a)
        per_eq_best: dict[str, Fraction | None] = {name: None for name in eqs}
        per_eq_allocs: dict[str, list[list[int]]] = {name: [] for name in eqs}

        best_glob: Fraction | None = None
        opt_allocs: list[list[int]] = []
        opt_points: list[tuple[list[int], list[int]]] = []

        if use_pruned:
            # Exact global search restricted to union_a B_inf(E_a, min(r_a, r_ub / c_loc_a))
            # For per-eq tracking, also compute each eq's own constructive upper bound
            eq_ub: dict[str, Fraction] = {}
            for name, pt in eqs.items():
                best_e: Fraction | None = None
                for b0 in range(B + 1):
                    for b1 in range(B - b0 + 1):
                        b2 = B - b0 - b1
                        ns = (1 << b0, 1 << b1, 1 << b2)
                        k0 = min(ns[0], max(0, round(float(pt[0] * ns[0]))))
                        k1 = min(ns[1], max(0, round(float(pt[1] * ns[1]))))
                        k2 = min(ns[2], max(0, round(float(pt[2] * ns[2]))))
                        c0_0, c0_1, c0_2, c0_3 = int_coeffs[0]
                        c1_0, c1_1, c1_2, c1_3 = int_coeffs[1]
                        c2_0, c2_1, c2_2, c2_3 = int_coeffs[2]
                        d0 = c0_0 * (ns[1] * ns[2]) + c0_1 * ns[2] * k1 + c0_2 * ns[1] * k2 + c0_3 * k1 * k2
                        d1 = c1_0 * (ns[0] * ns[2]) + c1_1 * ns[2] * k0 + c1_2 * ns[0] * k2 + c1_3 * k0 * k2
                        d2 = c2_0 * (ns[0] * ns[1]) + c2_1 * ns[1] * k0 + c2_2 * ns[0] * k1 + c2_3 * k0 * k1
                        mr = max(
                            max(0, (ns[0] - k0) * d0, -k0 * d0),
                            max(0, (ns[1] - k1) * d1, -k1 * d1),
                            max(0, (ns[2] - k2) * d2, -k2 * d2),
                        )
                        rf = Fraction(mr, d_lcm * ns[0] * ns[1] * ns[2])
                        if best_e is None or rf < best_e:
                            best_e = rf
                eq_ub[name] = best_e if best_e is not None else Fraction(1)

            for b0 in range(B + 1):
                for b1 in range(B - b0 + 1):
                    b2 = B - b0 - b1
                    bt = (b0, b1, b2)
                    for name, pt in eqs.items():
                        # Search radius for per-eq local optimum
                        rad_e = min(radii[name], eq_ub[name] / c_locs[name])
                        rf, ks = _eval_local_box_best(int_coeffs, d_lcm, bt, pt, rad_e)
                        if rf is None:
                            continue
                        if per_eq_best[name] is None or rf < per_eq_best[name]:
                            per_eq_best[name] = rf
                            per_eq_allocs[name] = [list(bt)]
                        elif rf == per_eq_best[name]:
                            if len(per_eq_allocs[name]) < 16:
                                per_eq_allocs[name].append(list(bt))

                        if best_glob is None or rf < best_glob:
                            best_glob = rf
                            opt_allocs = [list(bt)]
                            opt_points = [(list(bt), k) for k in ks[:8]]
                        elif rf == best_glob:
                            if list(bt) not in opt_allocs and len(opt_allocs) < 32:
                                opt_allocs.append(list(bt))
                            for k in ks:
                                if len(opt_points) < 16 and (list(bt), k) not in opt_points:
                                    opt_points.append((list(bt), k))
        else:
            # Direct full convex global search across all allocations
            for b0 in range(B + 1):
                for b1 in range(B - b0 + 1):
                    b2 = B - b0 - b1
                    bt = (b0, b1, b2)
                    res = solve_convex_global(tensors, bt, max_ties_save=16)
                    rf = Fraction(res["R_glob"]["frac"])
                    if best_glob is None or rf < best_glob:
                        best_glob = rf
                        opt_allocs = [list(bt)]
                        opt_points = [(list(bt), k) for k in res["all_argmin_k"][:8]]
                    elif rf == best_glob:
                        if len(opt_allocs) < 32:
                            opt_allocs.append(list(bt))
                        for k in res["all_argmin_k"]:
                            if len(opt_points) < 16:
                                opt_points.append((list(bt), k))
                    # Also update per-eq local optima
                    for name, pt in eqs.items():
                        rf_e, _ = _eval_local_box_best(int_coeffs, d_lcm, bt, pt, radii[name])
                        if rf_e is None:
                            continue
                        if per_eq_best[name] is None or rf_e < per_eq_best[name]:
                            per_eq_best[name] = rf_e
                            per_eq_allocs[name] = [list(bt)]
                        elif rf_e == per_eq_best[name]:
                            if len(per_eq_allocs[name]) < 16:
                                per_eq_allocs[name].append(list(bt))

        if best_glob is None:
            best_glob = Fraction(0)
        r_by_B[B] = best_glob

        # Classify nearest equilibrium for every global optimal point
        winning_eqs: set[str] = set()
        for bt_l, k_l in opt_points:
            x_pt = tuple(Fraction(k_l[i], 1 << bt_l[i]) for i in range(3))
            nearest = min(
                eqs.keys(),
                key=lambda nm: max(abs(x_pt[i] - eqs[nm][i]) for i in range(3)),
            )
            winning_eqs.add(nearest)

        ratio_2 = (
            _fstr(best_glob / r_by_B[B - 2])
            if (B - 2) in r_by_B and r_by_B[B - 2] > 0
            else None
        )
        ratio_4 = (
            _fstr(best_glob / r_by_B[B - 4])
            if (B - 4) in r_by_B and r_by_B[B - 4] > 0
            else None
        )

        rows.append({
            "B": B,
            "method": "exact_pruned_3box" if use_pruned else "exact_direct_convex",
            "R_B_star": _fstr(best_glob),
            "R_B_star_float": round(float(best_glob), 12),
            "winning_eqs": sorted(winning_eqs),
            "optimal_allocations": opt_allocs[:8],
            "per_eq_R": {
                nm: (_fstr(val) if val is not None else None)
                for nm, val in per_eq_best.items()
            },
            "per_eq_allocs": {
                nm: allocs[:4] for nm, allocs in per_eq_allocs.items()
            },
            "ratio_B_over_B_minus_2": ratio_2,
            "ratio_B_over_B_minus_4": ratio_4,
        })

    return {
        "equilibria_audit": eq_audit,
        "outer_bound": {
            "radii": outer["radii"],
            "delta_out": outer["delta_out"],
            "delta_out_float": outer["delta_out_float"],
            "splits": outer["splits"],
            "num_leaves": outer["num_leaves"],
            "certified_positive": outer["certified_positive"],
        },
        "local_c_loc": {k: _fstr(v) for k, v in c_locs.items()},
        "rows": rows,
    }
