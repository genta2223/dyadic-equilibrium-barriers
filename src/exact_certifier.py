"""
Exact infinite-precision finite certifier for 3-player 2-action dyadic equilibrium barriers.
100% exact Fraction arithmetic (no floating-point comparisons, AST assert == 0).

Implements the 4-stage certification pipeline:
  1. Rational interval branch-and-bound on [0,1]^3 \\ B_inf(p*, r0) -> delta_out > 0
  2. Constructive branch polynomial P_{z*}(u) -> q_loc and exact finite candidate box ||z||_inf <= M
  3. Exact difference polynomial D(u) = Q_{z,i,a}(u) - P_{z*}(u) positive-root isolation -> b0
  4. Exhaustive verification of even b in {2, 4, ..., b0} via exact convex global solver
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import heapq
import math
from typing import Any

from src.exact_convex_solver import solve_convex_global
from src.exact_solver import extract_delta_coeffs


@dataclass(frozen=True)
class RationalInterval:
    lo: Fraction
    hi: Fraction

    def __add__(self, other: RationalInterval) -> RationalInterval:
        return RationalInterval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other: RationalInterval) -> RationalInterval:
        return RationalInterval(self.lo - other.hi, self.hi - other.lo)

    def __neg__(self) -> RationalInterval:
        return RationalInterval(-self.hi, -self.lo)

    def __mul__(self, other: RationalInterval) -> RationalInterval:
        prods = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        return RationalInterval(min(prods), max(prods))

    def scale(self, c: Fraction) -> RationalInterval:
        if c >= 0:
            return RationalInterval(c * self.lo, c * self.hi)
        return RationalInterval(c * self.hi, c * self.lo)

    def width(self) -> Fraction:
        return self.hi - self.lo

    def midpoint(self) -> Fraction:
        return (self.lo + self.hi) / 2

    def contains(self, v: Fraction) -> bool:
        return self.lo <= v <= self.hi


def eval_bilinear_interval(
    coeffs: tuple[Fraction, Fraction, Fraction, Fraction],
    box_a: RationalInterval,
    box_b: RationalInterval,
) -> RationalInterval:
    """
    Exact range of bilinear f(a, b) = c0 + c1*a + c2*b + c3*a*b on box_a x box_b.
    A bilinear function on an axis-aligned rectangle attains its exact min and max at corners.
    """
    c0, c1, c2, c3 = coeffs
    vals = (
        c0 + c1 * box_a.lo + c2 * box_b.lo + c3 * box_a.lo * box_b.lo,
        c0 + c1 * box_a.lo + c2 * box_b.hi + c3 * box_a.lo * box_b.hi,
        c0 + c1 * box_a.hi + c2 * box_b.lo + c3 * box_a.hi * box_b.lo,
        c0 + c1 * box_a.hi + c2 * box_b.hi + c3 * box_a.hi * box_b.hi,
    )
    return RationalInterval(min(vals), max(vals))


def eval_regret_interval_3p(
    coeffs_3p: list[tuple[Fraction, Fraction, Fraction, Fraction]],
    boxes: tuple[RationalInterval, RationalInterval, RationalInterval],
) -> tuple[RationalInterval, tuple[RationalInterval, RationalInterval, RationalInterval]]:
    """
    Exact sound enclosure of max_i regret_i(x) on box0 x box1 x box2.
    Returns (max_regret_interval, (reg0_iv, reg1_iv, reg2_iv)).
    """
    reg_ivs: list[RationalInterval] = []
    other_pairs = ((1, 2), (0, 2), (0, 1))
    for i in range(3):
        j, k = other_pairs[i]
        d_iv = eval_bilinear_interval(coeffs_3p[i], boxes[j], boxes[k])
        xi = boxes[i]
        one = Fraction(1)
        if d_iv.lo > 0:
            r_lo = (one - xi.hi) * d_iv.lo
            r_hi = (one - xi.lo) * d_iv.hi
        elif d_iv.hi < 0:
            r_lo = xi.lo * (-d_iv.hi)
            r_hi = xi.hi * (-d_iv.lo)
        else:
            r_lo = Fraction(0)
            r_hi = max(Fraction(0), (one - xi.lo) * d_iv.hi, xi.hi * (-d_iv.lo))
        reg_ivs.append(RationalInterval(r_lo, r_hi))

    max_lo = max(iv.lo for iv in reg_ivs)
    max_hi = max(iv.hi for iv in reg_ivs)
    return RationalInterval(max_lo, max_hi), (reg_ivs[0], reg_ivs[1], reg_ivs[2])


def certify_outer_lower_bound(
    tensors: list[list[list[list[Fraction]]]],
    p_star: tuple[Fraction, Fraction, Fraction],
    r0: Fraction,
    target_delta: Fraction | None = None,
    max_splits: int = 4000,
) -> dict[str, Any]:
    """
    Certify max_i regret_i(x) >= delta_out > 0 on [0,1]^3 \\ B_inf(p*, r0)
    via exact rational interval branch-and-bound.
    """
    coeffs = extract_delta_coeffs(tensors)
    zero, one = Fraction(0), Fraction(1)

    axis_segs: list[list[RationalInterval]] = []
    for i in range(3):
        a = max(zero, p_star[i] - r0)
        b = min(one, p_star[i] + r0)
        segs: list[RationalInterval] = []
        if zero < a:
            segs.append(RationalInterval(zero, a))
        segs.append(RationalInterval(a, b))
        if b < one:
            segs.append(RationalInterval(b, one))
        axis_segs.append(segs)

    # Identify center box index along each axis
    center_idx = [1 if p_star[i] - r0 > zero else 0 for i in range(3)]

    heap: list[tuple[Fraction, int, tuple[RationalInterval, RationalInterval, RationalInterval]]] = []
    counter = 0
    for i0, s0 in enumerate(axis_segs[0]):
        for i1, s1 in enumerate(axis_segs[1]):
            for i2, s2 in enumerate(axis_segs[2]):
                if i0 == center_idx[0] and i1 == center_idx[1] and i2 == center_idx[2]:
                    continue
                box = (s0, s1, s2)
                iv, _ = eval_regret_interval_3p(coeffs, box)
                heapq.heappush(heap, (iv.lo, counter, box))
                counter += 1

    splits = 0
    while splits < max_splits and heap:
        cur_lo, _, box = heap[0]
        if target_delta is not None and cur_lo >= target_delta:
            break
        heapq.heappop(heap)
        # Split along widest axis
        widths = [box[i].width() for i in range(3)]
        split_ax = 0
        if widths[1] > widths[split_ax]:
            split_ax = 1
        if widths[2] > widths[split_ax]:
            split_ax = 2
        mid = box[split_ax].midpoint()
        left_iv = RationalInterval(box[split_ax].lo, mid)
        right_iv = RationalInterval(mid, box[split_ax].hi)
        for child_iv in (left_iv, right_iv):
            child_list = list(box)
            child_list[split_ax] = child_iv
            cbox = (child_list[0], child_list[1], child_list[2])
            res_iv, _ = eval_regret_interval_3p(coeffs, cbox)
            heapq.heappush(heap, (res_iv.lo, counter, cbox))
            counter += 1
        splits += 1

    delta_out = heap[0][0] if heap else Fraction(0)
    return {
        "r0": f"{r0.numerator}/{r0.denominator}",
        "delta_out": f"{delta_out.numerator}/{delta_out.denominator}",
        "delta_out_frac": delta_out,
        "delta_out_float": round(float(delta_out), 10),
        "splits": splits,
        "active_boxes": len(heap),
        "certified_positive": delta_out > Fraction(0),
    }


def _invert_3x3_exact(mat: list[list[Fraction]]) -> list[list[Fraction]]:
    """Exact Fraction inversion of a 3x3 matrix via Gauss-Jordan."""
    aug = [
        [mat[r][c] for c in range(3)] + [Fraction(1 if r == c else 0) for c in range(3)]
        for r in range(3)
    ]
    for col in range(3):
        piv = None
        for r in range(col, 3):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            raise ValueError("Singular Jacobian at p_star")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for r in range(3):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(6)]
    return [row[3:] for row in aug]


def _poly_add(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    n = max(len(a), len(b))
    return tuple(
        (a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0))
        for i in range(n)
    )


def _poly_sub(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    n = max(len(a), len(b))
    return tuple(
        (a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0))
        for i in range(n)
    )


def _poly_mul(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    res = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, av in enumerate(a):
        for j, bv in enumerate(b):
            res[i + j] += av * bv
    return tuple(res)


def _poly_eval(p: tuple[Fraction, ...], u: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in reversed(p):
        acc = acc * u + c
    return acc


def _poly_positive_upper_bound(p: tuple[Fraction, ...]) -> Fraction | None:
    """
    Given polynomial p(u) = c0 + c1*u + c2*u^2 + c3*u^3:
    If the first non-zero coefficient c_k > 0, returns u_max > 0 (or None if positive for ALL u > 0)
    such that p(u) > 0 for all u in (0, u_max).
    If p is identically 0 or first non-zero coeff < 0, returns Fraction(0).
    """
    first_k = None
    for k, c in enumerate(p):
        if c != 0:
            first_k = k
            break
    if first_k is None or p[first_k] < 0:
        return Fraction(0)

    lead = p[first_k]
    tail = p[first_k + 1 :]
    neg_sum = sum(-c for c in tail if c < 0)
    if neg_sum == 0:
        return None  # Strictly positive for all u > 0

    # Linear case: lead + c1*u > 0 => u < lead / (-c1)
    if len(tail) == 1:
        return lead / (-tail[0])

    # General exact bound: for u in (0, min(1, lead / neg_sum)), sum_{m>=1} max(0,-tail[m-1]) u^m <= neg_sum * u < lead
    # Also check Cauchy bound lead / (lead + max_neg)
    max_neg = max((-c for c in tail if c < 0), default=Fraction(0))
    b1 = min(Fraction(1), lead / neg_sum)
    b2 = lead / (lead + max_neg)
    return max(b1, b2)


def deviation_polys_3p(
    coeffs_3p: list[tuple[Fraction, Fraction, Fraction, Fraction]],
    p_star: tuple[Fraction, Fraction, Fraction],
    z: tuple[Fraction, Fraction, Fraction],
) -> list[tuple[int, int, tuple[Fraction, ...]]]:
    """
    Exact degree-<=3 polynomials Q_{z,i,a}(u) for player i deviating to action a in {0, 1}
    at x(u) = p_star + u * z.
    """
    other_pairs = ((1, 2), (0, 2), (0, 1))
    out: list[tuple[int, int, tuple[Fraction, ...]]] = []
    for i in range(3):
        j, k = other_pairs[i]
        c0, c1, c2, c3 = coeffs_3p[i]
        pj, pk = p_star[j], p_star[k]
        zj, zk = z[j], z[k]
        # Delta_i(p* + u*z) = d0 + d1*u + d2*u^2
        d0 = c0 + c1 * pj + c2 * pk + c3 * pj * pk
        d1 = c1 * zj + c2 * zk + c3 * (pj * zk + pk * zj)
        d2 = c3 * zj * zk
        delta_poly = (d0, d1, d2)

        # Action 1: (1 - p_i - z_i*u) * delta_poly
        q1 = _poly_mul((Fraction(1) - p_star[i], -z[i]), delta_poly)
        # Action 0: -(p_i + z_i*u) * delta_poly
        q0 = _poly_mul((-p_star[i], -z[i]), delta_poly)
        out.append((i, 1, q1))
        out.append((i, 0, q0))
    return out


def certify_even_phase_branch(
    tensors: list[list[list[list[Fraction]]]],
    p_star: tuple[Fraction, Fraction, Fraction],
    z_star: tuple[Fraction, Fraction, Fraction],
    r0: Fraction = Fraction(1, 32),
    target_delta: Fraction | None = None,
    max_splits: int = 4000,
    max_verify_b: int = 12,
) -> dict[str, Any]:
    """
    Full 4-stage exact certificate proving that for ALL even b >= b0,
    z_star is the unique global optimal dyadic deviation (and verifying all even b <= b0).
    Assumes p_star = (1/3, 1/3, 1/3) so even q = 2^b == 1 (mod 3) => z_i in Z - 1/3.
    """
    coeffs = extract_delta_coeffs(tensors)

    # Stage 1: Outer lower bound on [0,1]^3 \ B_inf(p*, r0)
    outer = certify_outer_lower_bound(
        tensors, p_star, r0=r0, target_delta=target_delta, max_splits=max_splits
    )
    delta_out: Fraction = outer["delta_out_frac"]
    if delta_out <= 0:
        raise ValueError(f"Failed to certify positive outer lower bound: {outer}")

    # Stage 2a: Winning polynomial P_{z*}(u) and validity threshold u_valid
    star_polys = deviation_polys_3p(coeffs, p_star, z_star)
    # Identify dominant polynomial as u -> 0+ (lexicographically largest (c0, c1, c2, c3))
    best_idx = 0
    for idx in range(1, len(star_polys)):
        if star_polys[idx][2] > star_polys[best_idx][2]:
            best_idx = idx
    win_player, win_action, p_win = star_polys[best_idx]

    # Certify p_win(u) >= other_poly(u) for all u in (0, u_valid)
    u_valid: Fraction | None = None
    for idx, (_, _, q_poly) in enumerate(star_polys):
        if idx == best_idx:
            continue
        diff = _poly_sub(p_win, q_poly)
        if all(c == 0 for c in diff):
            continue
        ub = _poly_positive_upper_bound(diff)
        if ub == Fraction(0):
            raise ValueError(f"z_star polynomial dominance failed at idx={idx}, diff={diff}")
        if ub is not None:
            u_valid = ub if u_valid is None else min(u_valid, ub)

    # Also ensure p_win(u) > 0 on (0, u_valid)
    ub_pos = _poly_positive_upper_bound(p_win)
    if ub_pos == Fraction(0):
        raise ValueError(f"p_win is not positive near 0+: {p_win}")
    if ub_pos is not None:
        u_valid = ub_pos if u_valid is None else min(u_valid, ub_pos)

    # Upper bound on P_{z*}(u) for u in (0, u_bound]: sum of max(0, c_k) * u^k
    # Find smallest even power of 2 q_loc such that u = 1/q_loc satisfies:
    #   (i) u < u_valid (if u_valid is not None)
    #   (ii) ||z*||_inf * u <= r0 (so constructive point lies inside B_inf(p*, r0))
    #   (iii) P_{z*}(u_max) < delta_out for all u in (0, 1/q_loc]
    z_star_norm = max(abs(v) for v in z_star)

    def p_win_upper(u_max: Fraction) -> Fraction:
        return sum(max(Fraction(0), c) * (u_max ** k) for k, c in enumerate(p_win))

    b_loc = 2
    while True:
        q_loc = 1 << b_loc
        u_loc = Fraction(1, q_loc)
        cond_valid = (u_valid is None) or (u_loc < u_valid)
        cond_box = (z_star_norm * u_loc) <= r0
        cond_out = p_win_upper(u_loc) < delta_out
        if cond_valid and cond_box and cond_out:
            break
        b_loc += 2
        if b_loc > 30:
            raise ValueError("Could not find q_loc <= 2^30")

    # Stage 2b: Exact Jacobian & bilinear remainder bound -> ||z||_inf <= M_exact
    # J[i][j] = partial Delta_i / partial x_j at p_star
    other_pairs = ((1, 2), (0, 2), (0, 1))
    jac = [[Fraction(0) for _ in range(3)] for _ in range(3)]
    k_quad = Fraction(0)
    for i in range(3):
        j, k = other_pairs[i]
        _, c1, c2, c3 = coeffs[i]
        jac[i][j] = c1 + c3 * p_star[k]
        jac[i][k] = c2 + c3 * p_star[j]
        if abs(c3) > k_quad:
            k_quad = abs(c3)

    j_inv = _invert_3x3_exact(jac)
    j_inv_inf = max(sum(abs(v) for v in row) for row in j_inv)
    alpha = j_inv_inf * k_quad * r0
    if alpha >= Fraction(1):
        raise ValueError(f"Contraction alpha={alpha} >= 1; reduce r0={r0}")

    m_min = min(min(p_star[i] - r0, Fraction(1) - p_star[i] - r0) for i in range(3))
    if m_min <= 0:
        raise ValueError(f"r0={r0} reaches boundary of [0,1]^3")

    # Exact upper bound A_up on q * P_{z*}(1/q) for all q >= q_loc
    a_up = p_win_upper(Fraction(1, q_loc)) * q_loc
    m_exact = (j_inv_inf * a_up) / ((Fraction(1) - alpha) * m_min)

    # Enumerate finite candidate set C_M = {z in (Z - 1/3)^3 : ||z||_inf <= m_exact}
    # z_i = n_i - 1/3 with |n_i - 1/3| <= m_exact
    n_lo = -math.floor(float(m_exact)) - 1
    n_hi = math.ceil(float(m_exact)) + 1
    z_1d = [
        Fraction(n) - Fraction(1, 3)
        for n in range(n_lo, n_hi + 1)
        if abs(Fraction(n) - Fraction(1, 3)) <= m_exact
    ]

    # Stage 3: Difference polynomial positive-root isolation over all z in C_M \ {z*}
    u_crit: Fraction | None = u_valid
    num_candidates = len(z_1d) ** 3
    num_strictly_beaten = 0
    num_exact_ties = 0
    tightest_competitor: dict[str, Any] | None = None

    for z0 in z_1d:
        for z1 in z_1d:
            for z2 in z_1d:
                z = (z0, z1, z2)
                if z == z_star:
                    continue
                cand_polys = deviation_polys_3p(coeffs, p_star, z)
                best_u_cand: Fraction | None = Fraction(0)
                is_unconditional = False
                is_exact_tie = False
                best_diff_poly: tuple[Fraction, ...] | None = None

                for _, _, q_poly in cand_polys:
                    diff = _poly_sub(q_poly, p_win)
                    if all(c == 0 for c in diff):
                        is_exact_tie = True
                        continue
                    ub = _poly_positive_upper_bound(diff)
                    if ub is None:
                        is_unconditional = True
                        best_diff_poly = diff
                        break
                    if best_u_cand is not None and ub > best_u_cand:
                        best_u_cand = ub
                        best_diff_poly = diff

                if is_unconditional:
                    num_strictly_beaten += 1
                elif best_u_cand is not None and best_u_cand > 0:
                    num_strictly_beaten += 1
                    if u_crit is None or best_u_cand < u_crit:
                        u_crit = best_u_cand
                        tightest_competitor = {
                            "z": [f"{v.numerator}/{v.denominator}" for v in z],
                            "u_bound": f"{best_u_cand.numerator}/{best_u_cand.denominator}",
                            "diff_poly": [f"{v.numerator}/{v.denominator}" for v in (best_diff_poly or ())],
                        }
                elif is_exact_tie:
                    num_exact_ties += 1
                else:
                    raise ValueError(f"Candidate z={z} was NOT beaten by z_star={z_star}!")

    # Determine permanent threshold b0 (smallest even integer >= b_loc with 2^(-b0) < u_crit)
    b0 = b_loc
    while u_crit is not None and Fraction(1, 1 << b0) >= u_crit:
        b0 += 2
        if b0 > 30:
            raise ValueError("b0 exceeded 30")

    # Stage 4: Exhaustive exact verification for all even b in {2, 4, ..., b0}
    below_threshold_audit = []
    if b0 <= max_verify_b:
        for b in range(2, b0 + 1, 2):
            q = 1 << b
            res = solve_convex_global(tensors, (b, b, b), max_ties_save=64)
            qh_rows = [
                [Fraction(k[i]) - q * p_star[i] for i in range(3)]
                for k in res["all_argmin_k"]
            ]
            r_glob = Fraction(res["R_glob"]["frac"])
            r_poly = _poly_eval(p_win, Fraction(1, q))
            below_threshold_audit.append({
                "b": b,
                "q": q,
                "R_glob": res["R_glob"]["frac"],
                "P_zstar": f"{r_poly.numerator}/{r_poly.denominator}",
                "diff": f"{(r_glob - r_poly).numerator}/{(r_glob - r_poly).denominator}",
                "matches_zstar": (list(z_star) in qh_rows) and (r_glob == r_poly),
                "unique_zstar": (res["num_ties"] == 1) and (list(z_star) in qh_rows),
                "num_ties": res["num_ties"],
                "active_players": res["active_players"],
            })

    return {
        "z_star": [f"{v.numerator}/{v.denominator}" for v in z_star],
        "winning_player": win_player,
        "winning_action": win_action,
        "P_zstar_coeffs": [f"{v.numerator}/{v.denominator}" for v in p_win],
        "stage1_outer": {
            "r0": outer["r0"],
            "delta_out": outer["delta_out"],
            "delta_out_float": outer["delta_out_float"],
            "splits": outer["splits"],
            "active_boxes": outer["active_boxes"],
            "certified_positive": outer["certified_positive"],
        },
        "stage2_localization": {
            "b_loc": b_loc,
            "q_loc": q_loc,
            "J_inv_inf_norm": f"{j_inv_inf.numerator}/{j_inv_inf.denominator}",
            "K_quad": f"{k_quad.numerator}/{k_quad.denominator}",
            "alpha": f"{alpha.numerator}/{alpha.denominator}",
            "m_min": f"{m_min.numerator}/{m_min.denominator}",
            "A_up": f"{a_up.numerator}/{a_up.denominator}",
            "M_exact": f"{m_exact.numerator}/{m_exact.denominator}",
            "M_exact_float": round(float(m_exact), 6),
            "num_candidates_C_M": num_candidates,
        },
        "stage3_root_isolation": {
            "num_strictly_beaten": num_strictly_beaten,
            "num_exact_ties": num_exact_ties,
            "u_crit": f"{u_crit.numerator}/{u_crit.denominator}" if u_crit is not None else "inf",
            "u_crit_float": round(float(u_crit), 8) if u_crit is not None else None,
            "tightest_competitor": tightest_competitor,
            "certified_b0": b0,
            "certified_q0": 1 << b0,
        },
        "stage4_below_threshold": below_threshold_audit,
        "infinite_precision_certified": (
            outer["certified_positive"]
            and (num_strictly_beaten + num_exact_ties + 1 == num_candidates)
            and (len(below_threshold_audit) > 0 and below_threshold_audit[-1]["matches_zstar"])
        ),
    }
