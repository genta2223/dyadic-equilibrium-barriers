"""
Exp 4C: Uniform Critical-Point Certifier for Exp 2C over the entire interval t in [1, 2].
100% exact Fraction arithmetic + 4D rational interval B&B + Sturm sequences.
AST assert count: 0 (no assert statements).
"""

from __future__ import annotations

from fractions import Fraction
import heapq
import math
from typing import Any

from src.budget_certifier import (
    certify_poly_positive_on_interval_sturm,
    poly_trim,
)
from src.exact_certifier import (
    RationalInterval,
    _invert_3x3_exact,
    _poly_mul,
    _poly_positive_upper_bound,
    _poly_sub,
)


def _fstr(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


def eval_2c_regret_interval_4d(
    box4: tuple[RationalInterval, RationalInterval, RationalInterval, RationalInterval],
) -> RationalInterval:
    """
    Exact sound enclosure of max_{i in {0,1,2}} regret_i(x0, x1, x2; t)
    for F_t = (-h2 - 3*h3 + t*h2*h3, h3, h1) on box0 x box1 x box2 x box_t.
    Delta_0(x1, x2, t) is trilinear in (x1, x2, t) => exact range from 8 corners.
    """
    x0_iv, x1_iv, x2_iv, t_iv = box4
    p = Fraction(1, 3)
    one = Fraction(1)

    # Player 0: Delta_0(x1, x2, t)
    d0_vals = [
        -(x1 - p) - Fraction(3) * (x2 - p) + tv * (x1 - p) * (x2 - p)
        for x1 in (x1_iv.lo, x1_iv.hi)
        for x2 in (x2_iv.lo, x2_iv.hi)
        for tv in (t_iv.lo, t_iv.hi)
    ]
    d0_iv = RationalInterval(min(d0_vals), max(d0_vals))
    # Player 1: Delta_1 = x2 - 1/3
    d1_iv = RationalInterval(x2_iv.lo - p, x2_iv.hi - p)
    # Player 2: Delta_2 = x0 - 1/3
    d2_iv = RationalInterval(x0_iv.lo - p, x0_iv.hi - p)

    lo_max = Fraction(0)
    hi_max = Fraction(0)
    for xi, di in ((x0_iv, d0_iv), (x1_iv, d1_iv), (x2_iv, d2_iv)):
        if di.lo > 0:
            r_lo = (one - xi.hi) * di.lo
            r_hi = (one - xi.lo) * di.hi
        elif di.hi < 0:
            r_lo = xi.lo * (-di.hi)
            r_hi = xi.hi * (-di.lo)
        else:
            r_lo = Fraction(0)
            r_hi = max(Fraction(0), (one - xi.lo) * di.hi, xi.hi * (-di.lo))
        if r_lo > lo_max:
            lo_max = r_lo
        if r_hi > hi_max:
            hi_max = r_hi
    return RationalInterval(lo_max, hi_max)


def certify_outer_uniform_t_4d(
    r0: Fraction = Fraction(1, 32),
    t_lo: Fraction = Fraction(1),
    t_hi: Fraction = Fraction(2),
    target_delta: Fraction = Fraction(1, 400),
    max_splits: int = 6000,
) -> dict[str, Any]:
    """
    Certify max_i regret_i(x; t) >= delta_out > 0 on ([0,1]^3 \\ B_inf(p*, r0)) x [t_lo, t_hi].
    Exports all disjoint 4D leaves for independent verification.
    """
    p = Fraction(1, 3)
    zero, one = Fraction(0), Fraction(1)
    segs_1d = [
        RationalInterval(zero, p - r0),
        RationalInterval(p - r0, p + r0),
        RationalInterval(p + r0, one),
    ]
    t_iv = RationalInterval(t_lo, t_hi)

    heap: list[tuple[Fraction, int, tuple[RationalInterval, RationalInterval, RationalInterval, RationalInterval]]] = []
    counter = 0
    for i0, s0 in enumerate(segs_1d):
        for i1, s1 in enumerate(segs_1d):
            for i2, s2 in enumerate(segs_1d):
                if i0 == 1 and i1 == 1 and i2 == 1:
                    continue
                box4 = (s0, s1, s2, t_iv)
                iv = eval_2c_regret_interval_4d(box4)
                heapq.heappush(heap, (iv.lo, counter, box4))
                counter += 1

    splits = 0
    while splits < max_splits and heap and heap[0][0] < target_delta:
        _, _, box4 = heapq.heappop(heap)
        # Split along widest spatial/t axis (prefer spatial axes if widths comparable)
        widths = [box4[i].width() for i in range(4)]
        # Normalize t width by 1/2 so spatial axes split well
        eff_widths = [widths[0], widths[1], widths[2], widths[3] / 4]
        split_ax = 0
        for ax in range(1, 4):
            if eff_widths[ax] > eff_widths[split_ax]:
                split_ax = ax
        mid = box4[split_ax].midpoint()
        for child_iv in (
            RationalInterval(box4[split_ax].lo, mid),
            RationalInterval(mid, box4[split_ax].hi),
        ):
            c_list = list(box4)
            c_list[split_ax] = child_iv
            cbox = (c_list[0], c_list[1], c_list[2], c_list[3])
            civ = eval_2c_regret_interval_4d(cbox)
            heapq.heappush(heap, (civ.lo, counter, cbox))
            counter += 1
        splits += 1

    delta_out = heap[0][0] if heap else Fraction(0)
    expected_vol = (one - (Fraction(2) * r0) ** 3) * (t_hi - t_lo)
    leaves = [
        {
            "box": [[_fstr(box4[ax].lo), _fstr(box4[ax].hi)] for ax in range(4)],
            "regret_lo": _fstr(lo_val),
        }
        for lo_val, _, box4 in heap
    ]
    return {
        "r0": _fstr(r0),
        "t_interval": [_fstr(t_lo), _fstr(t_hi)],
        "delta_out": _fstr(delta_out),
        "delta_out_frac": delta_out,
        "delta_out_float": round(float(delta_out), 10),
        "expected_outer_volume_4d": _fstr(expected_vol),
        "splits": splits,
        "num_leaves": len(leaves),
        "leaves": leaves,
        "certified_positive": delta_out > Fraction(0),
    }


def _deviation_polys_2c_at_t(
    z: tuple[Fraction, Fraction, Fraction],
    t_val: Fraction,
) -> list[tuple[int, int, tuple[Fraction, ...]]]:
    """Exact deviation polynomials Q_{z,i,a}(u; t_val) for Exp 2C at x(u) = (1/3,1/3,1/3) + u*z."""
    p = Fraction(1, 3)
    two_thirds = Fraction(2, 3)
    z0, z1, z2 = z
    # Delta_0(u) = (-z1 - 3*z2)*u + t_val*z1*z2*u^2
    d0 = (Fraction(0), -z1 - Fraction(3) * z2, t_val * z1 * z2)
    # Delta_1(u) = z2*u
    d1 = (Fraction(0), z2)
    # Delta_2(u) = z0*u
    d2 = (Fraction(0), z0)
    deltas = (d0, d1, d2)

    out: list[tuple[int, int, tuple[Fraction, ...]]] = []
    for i in range(3):
        q1 = poly_trim(_poly_mul((two_thirds, -z[i]), deltas[i]))
        q0 = poly_trim(_poly_mul((-p, -z[i]), deltas[i]))
        out.append((i, 1, q1))
        out.append((i, 0, q0))
    return out


def certify_uniform_critical_t_1_2(
    r0: Fraction = Fraction(1, 32),
    target_delta: Fraction = Fraction(1, 400),
    max_splits: int = 6000,
) -> dict[str, Any]:
    """
    Certify that for ALL even b >= b0 and ALL t in [1, 2]:
      1. No global minimizer lies outside B_inf(p*, r0)
      2. Every third candidate z in C_M \\ {z_A, z_B} is strictly beaten uniformly over t in [1, 2]
      3. Global minimum regret equals min(R_A(t, q), R_B(t, q)) with exact identity
         R_A - R_B = (3q - (3q - 1)t) / (9 q^3).
    """
    t_lo, t_hi = Fraction(1), Fraction(2)
    outer = certify_outer_uniform_t_4d(
        r0=r0, t_lo=t_lo, t_hi=t_hi, target_delta=target_delta, max_splits=max_splits
    )
    delta_out: Fraction = outer["delta_out_frac"]
    if delta_out <= 0:
        raise ValueError(f"4D outer lower bound not positive: {outer['delta_out']}")

    # Uniform localization constants on B_inf(p*, r0) for all t in [1, 2]
    jac = [
        [Fraction(0), Fraction(-1), Fraction(-3)],
        [Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(1), Fraction(0), Fraction(0)],
    ]
    j_inv = _invert_3x3_exact(jac)
    j_inv_inf = max(sum(abs(v) for v in row) for row in j_inv)  # 4
    k_quad_max = Fraction(2)  # max_{t in [1,2]} |t|
    alpha = j_inv_inf * k_quad_max * r0  # 4 * 2 / 32 = 1/4
    m_min = Fraction(1, 3) - r0  # 29/96
    c_loc = ((Fraction(1) - alpha) * m_min) / j_inv_inf

    z_a = (Fraction(-1, 3), Fraction(2, 3), Fraction(-1, 3))
    z_b = (Fraction(-1, 3), Fraction(5, 3), Fraction(-1, 3))

    # Branch A winning poly: player 0 action 1 at t=1 and t=2
    # Branch B winning poly: player 0 action 0 at t=1 and t=2
    polys_a_t1 = _deviation_polys_2c_at_t(z_a, t_lo)
    polys_a_t2 = _deviation_polys_2c_at_t(z_a, t_hi)
    polys_b_t1 = _deviation_polys_2c_at_t(z_b, t_lo)
    polys_b_t2 = _deviation_polys_2c_at_t(z_b, t_hi)

    # Identify winning (player, action) for A and B
    pa_t1 = [qp for pi, ai, qp in polys_a_t1 if pi == 0 and ai == 1][0]
    pa_t2 = [qp for pi, ai, qp in polys_a_t2 if pi == 0 and ai == 1][0]
    pb_t1 = [qp for pi, ai, qp in polys_b_t1 if pi == 0 and ai == 0][0]
    pb_t2 = [qp for pi, ai, qp in polys_b_t2 if pi == 0 and ai == 0][0]

    # Uniform constructive upper bound: for all t in [1, 2], P_A(u; t) <= (2/9) * u
    k_ub = Fraction(2, 9)
    b_loc = 2
    while True:
        u_loc = Fraction(1, 1 << b_loc)
        cond_box = Fraction(5, 3) * u_loc <= r0
        cond_out = k_ub * u_loc < delta_out
        if cond_box and cond_out:
            break
        b_loc += 2
        if b_loc > 24:
            raise ValueError("b_loc > 24")

    m_exact = k_ub / c_loc  # ||z||_inf <= m_exact
    n_lo = -math.floor(float(m_exact)) - 1
    n_hi = math.ceil(float(m_exact)) + 1
    z_1d = [
        Fraction(n) - Fraction(1, 3)
        for n in range(n_lo, n_hi + 1)
        if abs(Fraction(n) - Fraction(1, 3)) <= m_exact
    ]

    # Collect uniform upper bound u_crit from:
    # (i) internal dominance of A and B at BOTH t=1 and t=2
    # (ii) third-branch exclusion of every z in C_M \ {z_A, z_B} at BOTH t=1 and t=2
    u_crit = Fraction(1, 1 << b_loc)

    def _internal_dom_bounds(
        polys_1: list[tuple[int, int, tuple[Fraction, ...]]],
        polys_2: list[tuple[int, int, tuple[Fraction, ...]]],
        win_p1: tuple[Fraction, ...],
        win_p2: tuple[Fraction, ...],
    ) -> list[dict[str, Any]]:
        nonlocal u_crit
        recs = []
        for (pi, ai, q1), (_, _, q2) in zip(polys_1, polys_2):
            d1 = poly_trim(_poly_sub(win_p1, q1))
            d2 = poly_trim(_poly_sub(win_p2, q2))
            if d1 == (Fraction(0),) and d2 == (Fraction(0),):
                continue
            ub1 = _poly_positive_upper_bound(d1)
            ub2 = _poly_positive_upper_bound(d2)
            if ub1 == Fraction(0) or ub2 == Fraction(0):
                raise ValueError(f"Internal dominance failed at (p={pi}, a={ai}): d1={d1}, d2={d2}")
            if ub1 is not None and ub1 < u_crit:
                u_crit = ub1
            if ub2 is not None and ub2 < u_crit:
                u_crit = ub2
            recs.append({
                "other_player": pi,
                "other_action": ai,
                "diff_t1": [_fstr(v) for v in d1],
                "diff_t2": [_fstr(v) for v in d2],
            })
        return recs

    dom_a = _internal_dom_bounds(polys_a_t1, polys_a_t2, pa_t1, pa_t2)
    dom_b = _internal_dom_bounds(polys_b_t1, polys_b_t2, pb_t1, pb_t2)

    third_proofs = []
    for z0 in z_1d:
        for z1 in z_1d:
            for z2 in z_1d:
                z = (z0, z1, z2)
                if z == z_a or z == z_b:
                    continue
                q_t1 = _deviation_polys_2c_at_t(z, t_lo)
                q_t2 = _deviation_polys_2c_at_t(z, t_hi)

                best_u: Fraction | None = Fraction(0)
                is_uncond = False
                best_wit: dict[str, Any] | None = None

                for ref_name, ref_p1, ref_p2 in (("A", pa_t1, pa_t2), ("B", pb_t1, pb_t2)):
                    for (pi, ai, p1), (_, _, p2) in zip(q_t1, q_t2):
                        d1 = poly_trim(_poly_sub(p1, ref_p1))
                        d2 = poly_trim(_poly_sub(p2, ref_p2))
                        ub1 = _poly_positive_upper_bound(d1)
                        ub2 = _poly_positive_upper_bound(d2)
                        if ub1 == Fraction(0) or ub2 == Fraction(0):
                            continue
                        if ub1 is None and ub2 is None:
                            is_uncond = True
                            best_wit = {
                                "z": [_fstr(v) for v in z],
                                "ref_branch": ref_name,
                                "witness_player": pi,
                                "witness_action": ai,
                                "diff_t1": [_fstr(v) for v in d1],
                                "diff_t2": [_fstr(v) for v in d2],
                                "subintervals": [
                                    {
                                        "t_lo": _fstr(t_lo),
                                        "t_hi": _fstr(t_hi),
                                        "ref_branch": ref_name,
                                        "witness_player": pi,
                                        "witness_action": ai,
                                        "diff_t_lo": [_fstr(v) for v in d1],
                                        "diff_t_hi": [_fstr(v) for v in d2],
                                    }
                                ],
                            }
                            break
                        eff_ub = ub1 if ub2 is None else (ub2 if ub1 is None else min(ub1, ub2))
                        if best_u is not None and eff_ub > best_u:
                            best_u = eff_ub
                            best_wit = {
                                "z": [_fstr(v) for v in z],
                                "ref_branch": ref_name,
                                "witness_player": pi,
                                "witness_action": ai,
                                "diff_t1": [_fstr(v) for v in d1],
                                "diff_t2": [_fstr(v) for v in d2],
                                "subintervals": [
                                    {
                                        "t_lo": _fstr(t_lo),
                                        "t_hi": _fstr(t_hi),
                                        "ref_branch": ref_name,
                                        "witness_player": pi,
                                        "witness_action": ai,
                                        "diff_t_lo": [_fstr(v) for v in d1],
                                        "diff_t_hi": [_fstr(v) for v in d2],
                                    }
                                ],
                            }
                    if is_uncond:
                        break

                if best_wit is None or (not is_uncond and best_u == Fraction(0)):
                    raise ValueError(f"Third branch z={z} NOT uniformly excluded on t in [1,2]")
                if not is_uncond and best_u is not None and best_u < u_crit:
                    u_crit = best_u
                third_proofs.append(best_wit)

    b0 = b_loc
    while Fraction(1, 1 << b0) >= u_crit:
        b0 += 2
        if b0 > 24:
            raise ValueError("b0 > 24")
    u_cert = Fraction(1, 1 << b0)

    # Exact Sturm verification on (0, u_cert] for all internal & third-branch endpoint diffs
    sturm_checks = 0
    for rec in dom_a + dom_b:
        for key in ("diff_t1", "diff_t2"):
            dp = tuple(Fraction(s) for s in rec[key])
            if not certify_poly_positive_on_interval_sturm(dp, u_cert):
                raise ValueError(f"Sturm failed on internal dominance {rec}")
            sturm_checks += 1
    for wit in third_proofs:
        for key in ("diff_t1", "diff_t2"):
            dp = tuple(Fraction(s) for s in wit[key])
            if not certify_poly_positive_on_interval_sturm(dp, u_cert):
                raise ValueError(f"Sturm failed on third-branch witness {wit}")
            sturm_checks += 1

    # Verify exact algebraic identity: P_A(u; t) - P_B(u; t) == ((3 - 3t)u^2 + t*u^3) / 9
    diff_ab_t1 = poly_trim(_poly_sub(pa_t1, pb_t1))
    diff_ab_t2 = poly_trim(_poly_sub(pa_t2, pb_t2))
    exp_ab_t1 = (Fraction(0), Fraction(0), Fraction(0), Fraction(1, 9))
    exp_ab_t2 = (Fraction(0), Fraction(0), Fraction(-1, 3), Fraction(2, 9))
    identity_verified = (diff_ab_t1 == exp_ab_t1) and (diff_ab_t2 == exp_ab_t2)

    return {
        "certificate_type": "uniform_critical_2c_t_1_2",
        "phase_spec": {
            "parity": "even_b",
            "modulus": 2,
            "residue": 0,
            "z_shift": "1/3",
        },
        "game_spec": {
            "p_star": ["1/3", "1/3", "1/3"],
            "t_interval": ["1/1", "2/1"],
            "z_A": [_fstr(v) for v in z_a],
            "z_B": [_fstr(v) for v in z_b],
            "active_branch_A": {"winning_player": 0, "winning_action": 1, "t_lo": "1/1", "t_hi": "2/1"},
            "active_branch_B": {"winning_player": 0, "winning_action": 0, "t_lo": "1/1", "t_hi": "2/1"},
            "P_A_t1": [_fstr(v) for v in pa_t1],
            "P_A_t2": [_fstr(v) for v in pa_t2],
            "P_B_t1": [_fstr(v) for v in pb_t1],
            "P_B_t2": [_fstr(v) for v in pb_t2],
            "R_A_minus_R_B_formula": "(3q - (3q - 1)t) / (9 q^3)",
            "R_A_minus_R_B_identity_verified": identity_verified,
        },
        "stage1_outer_4d": {
            "r0": outer["r0"],
            "t_interval": outer["t_interval"],
            "delta_out": outer["delta_out"],
            "delta_out_float": outer["delta_out_float"],
            "expected_outer_volume_4d": outer["expected_outer_volume_4d"],
            "splits": outer["splits"],
            "num_leaves": outer["num_leaves"],
            "leaves": outer["leaves"],
        },
        "stage2_uniform_localization": {
            "b_loc": b_loc,
            "J_inv_inf_norm": _fstr(j_inv_inf),
            "K_quad_max": _fstr(k_quad_max),
            "alpha": _fstr(alpha),
            "m_min": _fstr(m_min),
            "c_loc": _fstr(c_loc),
            "K_ub": _fstr(k_ub),
            "M_exact": _fstr(m_exact),
            "M_exact_float": round(float(m_exact), 6),
            "num_candidates_C_M": len(z_1d) ** 3,
        },
        "stage3_uniform_infinite_tail": {
            "u_crit": _fstr(u_cert),
            "u_crit_type": "certified_rational_lower_bound",
            "certified_b0": b0,
            "internal_dominance_A": dom_a,
            "internal_dominance_B": dom_b,
            "num_third_branches_excluded": len(third_proofs),
            "third_branch_proofs": third_proofs,
            "sturm_checks_passed": sturm_checks,
            "uniform_infinite_tail_certified": identity_verified and (len(third_proofs) + 2 == len(z_1d) ** 3),
        },
    }
