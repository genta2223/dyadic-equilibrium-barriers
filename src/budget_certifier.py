"""
Exp 4B: Exact Free-Budget Infinite-Tail Certifier (100% Fraction, AST assert == 0).
Certifies uncapped budget optimization:
  - Part 1 (d=3, B=3m, even m >= m0): exact tie of [[m-1,m+1,m], [m,m,m]] via polynomial identity
  - Part 2 (d=2, p3=1/2, B=2m+1, even m >= m0): unique [[m,m,1]] with C = 0/1 (degree drop 3 -> 2)

Exports complete, self-contained JSON certificates with all outer covering leaves,
localization constants, allocation bounds, candidate set, and Sturm root-free proofs.
"""

from __future__ import annotations

from fractions import Fraction
import heapq
import math
from typing import Any

from src.exact_certifier import (
    RationalInterval,
    _invert_3x3_exact,
    _poly_eval,
    _poly_mul,
    _poly_positive_upper_bound,
    _poly_sub,
    eval_regret_interval_3p,
)
from src.exact_convex_solver import solve_convex_global
from src.exact_solver import extract_delta_coeffs


def _fstr(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


# =============================================================================
# Exact Rational Polynomial & Sturm Sequence Utilities
# =============================================================================
def poly_trim(p: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    lst = list(p)
    while len(lst) > 1 and lst[-1] == 0:
        lst.pop()
    return tuple(lst) if lst else (Fraction(0),)


def poly_deriv(p: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    p = poly_trim(p)
    if len(p) <= 1:
        return (Fraction(0),)
    return poly_trim(tuple(p[k] * k for k in range(1, len(p))))


def poly_divmod(
    a: tuple[Fraction, ...],
    b: tuple[Fraction, ...],
) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    a = poly_trim(a)
    b = poly_trim(b)
    if b == (Fraction(0),):
        raise ZeroDivisionError("Polynomial division by zero")
    deg_a = len(a) - 1
    deg_b = len(b) - 1
    if deg_a < deg_b:
        return (Fraction(0),), a
    rem = list(a)
    quot = [Fraction(0)] * (deg_a - deg_b + 1)
    lead_b = b[-1]
    for k in range(deg_a - deg_b, -1, -1):
        coeff = rem[k + deg_b] / lead_b
        quot[k] = coeff
        if coeff != 0:
            for j in range(deg_b + 1):
                rem[k + j] -= coeff * b[j]
    return poly_trim(tuple(quot)), poly_trim(tuple(rem))


def poly_gcd(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    a = poly_trim(a)
    b = poly_trim(b)
    while b != (Fraction(0),):
        _, r = poly_divmod(a, b)
        a, b = b, r
    lead = a[-1]
    if lead != 0:
        a = tuple(c / lead for c in a)
    return poly_trim(a)


def poly_square_free(p: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    p = poly_trim(p)
    if len(p) <= 1:
        return p
    g = poly_gcd(p, poly_deriv(p))
    if len(g) <= 1:
        return p
    sf, _ = poly_divmod(p, g)
    return poly_trim(sf)


def sturm_sequence(p: tuple[Fraction, ...]) -> list[tuple[Fraction, ...]]:
    sf = poly_square_free(p)
    if len(sf) <= 1:
        return [sf]
    seq = [sf, poly_deriv(sf)]
    while len(seq[-1]) > 1:
        _, rem = poly_divmod(seq[-2], seq[-1])
        if rem == (Fraction(0),):
            break
        neg_rem = poly_trim(tuple(-c for c in rem))
        seq.append(neg_rem)
    return seq


def _sign_variations(vals: list[Fraction]) -> int:
    nz = [v for v in vals if v != 0]
    cnt = 0
    for i in range(len(nz) - 1):
        if (nz[i] > 0 and nz[i + 1] < 0) or (nz[i] < 0 and nz[i + 1] > 0):
            cnt += 1
    return cnt


def sturm_count_roots_half_open(
    p: tuple[Fraction, ...],
    lo: Fraction,
    hi: Fraction,
) -> int:
    """
    Exact count of distinct real roots of polynomial p(u) in the half-open interval (lo, hi].
    Assumes p is not identically zero.
    """
    sf = poly_square_free(p)
    if len(sf) <= 1:
        return 0
    # Factor out any root exactly at lo so Sturm's theorem applies cleanly to (lo, hi]
    if _poly_eval(sf, lo) == 0:
        sf, _ = poly_divmod(sf, (-lo, Fraction(1)))
    if len(sf) <= 1:
        return 0
    seq = sturm_sequence(sf)
    v_lo = _sign_variations([_poly_eval(s, lo) for s in seq])
    v_hi = _sign_variations([_poly_eval(s, hi) for s in seq])
    return v_lo - v_hi


def certify_poly_positive_on_interval_sturm(
    p: tuple[Fraction, ...],
    u_hi: Fraction,
) -> bool:
    """
    Certify p(u) > 0 for ALL u in (0, u_hi] using exact rational Sturm sequence:
      1. p is not identically zero
      2. p(u_hi) > 0
      3. p has 0 real roots in (0, u_hi]
    """
    p = poly_trim(p)
    if p == (Fraction(0),):
        return False
    if _poly_eval(p, u_hi) <= 0:
        return False
    return sturm_count_roots_half_open(p, Fraction(0), u_hi) == 0


# =============================================================================
# Outer Branch-and-Bound with Full Disjoint Leaf Export
# =============================================================================
def certify_outer_with_leaves_3p(
    tensors: list[list[list[list[Fraction]]]],
    p_star: tuple[Fraction, Fraction, Fraction],
    r0: Fraction,
    target_delta: Fraction,
    max_splits: int = 3000,
) -> dict[str, Any]:
    coeffs = extract_delta_coeffs(tensors)
    zero, one = Fraction(0), Fraction(1)

    axis_segs: list[list[RationalInterval]] = []
    center_idx: list[int] = []
    for i in range(3):
        a = max(zero, p_star[i] - r0)
        b = min(one, p_star[i] + r0)
        segs: list[RationalInterval] = []
        if zero < a:
            segs.append(RationalInterval(zero, a))
            center_idx.append(1)
        else:
            center_idx.append(0)
        segs.append(RationalInterval(a, b))
        if b < one:
            segs.append(RationalInterval(b, one))
        axis_segs.append(segs)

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
            res_iv, _ = eval_regret_interval_3p(coeffs, cbox)
            heapq.heappush(heap, (res_iv.lo, counter, cbox))
            counter += 1
        splits += 1

    delta_out = heap[0][0] if heap else Fraction(0)
    # Exact outer volume = 1 - prod_i (min(1, p_i+r0) - max(0, p_i-r0))
    inner_vol = Fraction(1)
    for i in range(3):
        inner_vol *= min(one, p_star[i] + r0) - max(zero, p_star[i] - r0)
    expected_outer_vol = one - inner_vol

    leaves = [
        {
            "box": [
                [_fstr(box[ax].lo), _fstr(box[ax].hi)]
                for ax in range(3)
            ],
            "regret_lo": _fstr(lo_val),
        }
        for lo_val, _, box in heap
    ]
    return {
        "r0": _fstr(r0),
        "delta_out": _fstr(delta_out),
        "delta_out_frac": delta_out,
        "delta_out_float": round(float(delta_out), 10),
        "expected_outer_volume": _fstr(expected_outer_vol),
        "splits": splits,
        "num_leaves": len(leaves),
        "leaves": leaves,
        "certified_positive": delta_out > Fraction(0),
    }


def _deviation_polys_from_c(
    coeffs_3p: list[tuple[Fraction, Fraction, Fraction, Fraction]],
    p_star: tuple[Fraction, Fraction, Fraction],
    c_vec: tuple[Fraction, Fraction, Fraction],
) -> list[tuple[int, int, tuple[Fraction, ...]]]:
    """
    Exact degree-<=3 polynomials Q_{c,i,a}(u) at x(u) = p_star + u * c_vec.
    """
    other_pairs = ((1, 2), (0, 2), (0, 1))
    out: list[tuple[int, int, tuple[Fraction, ...]]] = []
    for i in range(3):
        j, k = other_pairs[i]
        c0, c1, c2, c3 = coeffs_3p[i]
        pj, pk = p_star[j], p_star[k]
        cj, ck = c_vec[j], c_vec[k]
        d0 = c0 + c1 * pj + c2 * pk + c3 * pj * pk
        d1 = c1 * cj + c2 * ck + c3 * (pj * ck + pk * cj)
        d2 = c3 * cj * ck
        delta_poly = (d0, d1, d2)
        q1 = poly_trim(_poly_mul((Fraction(1) - p_star[i], -c_vec[i]), delta_poly))
        q0 = poly_trim(_poly_mul((-p_star[i], -c_vec[i]), delta_poly))
        out.append((i, 1, q1))
        out.append((i, 0, q0))
    return out


def _residue_shift_for_third(delta_b: int) -> Fraction:
    """
    For even m and b_i = m + delta_b, 2^{b_i} * (1/3) mod 1:
      - if delta_b is even: 2^{m + delta_b} == 1 (mod 3) => z_i in Z - 1/3
      - if delta_b is odd:  2^{m + delta_b} == 2 (mod 3) => z_i in Z - 2/3 (= Z + 1/3)
    """
    return Fraction(1, 3) if (delta_b % 2 == 0) else Fraction(2, 3)


def certify_free_budget_exp3a(
    tensors: list[list[list[list[Fraction]]]],
    p_star: tuple[Fraction, Fraction, Fraction],
    d_dim: int,
    r0: Fraction = Fraction(1, 16),
    target_delta: Fraction = Fraction(1, 140),
    max_splits: int = 3000,
) -> dict[str, Any]:
    """
    Certify uncapped free-budget optimization for Exp 3A:
      - d_dim = 3: p_star = (1/3, 1/3, 1/3), B = 3m (even m)
      - d_dim = 2: p_star = (1/3, 1/3, 1/2), B = 2m + 1 (even m)
    """
    coeffs = extract_delta_coeffs(tensors)
    outer = certify_outer_with_leaves_3p(
        tensors, p_star, r0=r0, target_delta=target_delta, max_splits=max_splits
    )
    delta_out: Fraction = outer["delta_out_frac"]
    if delta_out <= 0:
        raise ValueError(f"Outer lower bound not positive: {outer['delta_out']}")

    # Constructive benchmark: equal non-dyadic allocation (m, m, m) for d=3 or (m, m, 1) for d=2
    if d_dim == 3:
        bench_c = (Fraction(-1, 3), Fraction(-1, 3), Fraction(-1, 3))
    elif d_dim == 2:
        bench_c = (Fraction(-1, 3), Fraction(-1, 3), Fraction(0))
    else:
        raise ValueError(f"Unsupported d_dim={d_dim}")

    bench_polys = _deviation_polys_from_c(coeffs, p_star, bench_c)
    win_idx = 0
    for idx in range(1, len(bench_polys)):
        if bench_polys[idx][2] > bench_polys[win_idx][2]:
            win_idx = idx
    win_player, win_action, p_win = bench_polys[win_idx]

    # Exact Jacobian & localization constant c_loc on B_inf(p*, r0)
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
        raise ValueError(f"Contraction alpha={alpha} >= 1; reduce r0")
    m_min = min(min(p_star[i] - r0, Fraction(1) - p_star[i] - r0) for i in range(3))
    c_loc = ((Fraction(1) - alpha) * m_min) / j_inv_inf

    # Constructive upper bound K_ub * u for u <= u_loc
    def p_win_upper(u_max: Fraction) -> Fraction:
        return sum(max(Fraction(0), c) * (u_max ** k) for k, c in enumerate(p_win))

    m_loc = 2
    while True:
        u_loc = Fraction(1, 1 << m_loc)
        cond_box = max(abs(v) for v in bench_c) * u_loc <= r0
        cond_out = p_win_upper(u_loc) < delta_out
        if cond_box and cond_out:
            break
        m_loc += 2
        if m_loc > 24:
            raise ValueError("m_loc > 24")

    k_ub = p_win_upper(Fraction(1, 1 << m_loc)) * (1 << m_loc)
    c_dist = k_ub / c_loc  # ||h||_inf <= c_dist * u

    # Allocation deviation lower bound: 1 / (3 * 2^{db_i}) <= c_dist => 2^{-db_i} <= 3 * c_dist
    three_c_dist = Fraction(3) * c_dist
    db_min = 0
    while Fraction(1 << (-(db_min - 1))) <= three_c_dist:
        db_min -= 1

    # Enumerate ALL valid allocation deviations
    alloc_devs: list[tuple[int, int, int]] = []
    if d_dim == 3:
        db_max = -2 * db_min
        for d0 in range(db_min, db_max + 1):
            for d1 in range(db_min, db_max + 1):
                d2 = -(d0 + d1)
                if db_min <= d2 <= db_max:
                    alloc_devs.append((d0, d1, d2))
    else:
        # d_dim == 2: p3 = 1/2, b2 >= 1 strictly forced since b2=0 => |h2|=1/2 > r0
        # d0 + d1 + (b2 - 1) = 0 => d0 + d1 <= 0
        db_max = -db_min
        for d0 in range(db_min, db_max + 1):
            for d1 in range(db_min, db_max + 1):
                b2_fixed = 1 - (d0 + d1)
                if b2_fixed >= 1:
                    alloc_devs.append((d0, d1, b2_fixed))

    # Generate ALL normalized candidates (alloc_dev, z_vec, c_vec)
    # For non-dyadic coord i: |c_i| <= c_dist, c_i = z_i * 2^{-db_i}, z_i in Z - shift(db_i)
    # For dyadic coord 2 (d_dim=2): b2_fixed in {1..1-2*db_min}; if 2^{-b2_fixed} > r0, h2 = 0 is strictly forced!
    dyadic_h2_forced_zero = False
    if d_dim == 2:
        max_b2 = max(a[2] for a in alloc_devs)
        dyadic_h2_forced_zero = Fraction(1, 1 << max_b2) > r0
        if not dyadic_h2_forced_zero:
            raise ValueError("r0 too large to force h2 == 0 for max_b2")

    candidates: list[dict[str, Any]] = []
    for adev in alloc_devs:
        per_coord_zc: list[list[tuple[Fraction, Fraction]]] = []
        for ax in range(3):
            if d_dim == 2 and ax == 2:
                per_coord_zc.append([(Fraction(0), Fraction(0))])
            else:
                db = adev[ax]
                shift = _residue_shift_for_third(db)
                scale_2 = Fraction(1 << db) if db >= 0 else Fraction(1, 1 << (-db))
                z_max = c_dist * scale_2
                n_lo = -math.floor(float(z_max)) - 2
                n_hi = math.ceil(float(z_max)) + 2
                opts: list[tuple[Fraction, Fraction]] = []
                for n_val in range(n_lo, n_hi + 1):
                    z_val = Fraction(n_val) - shift
                    c_val = z_val / scale_2
                    if abs(c_val) <= c_dist:
                        opts.append((z_val, c_val))
                per_coord_zc.append(opts)

        for z0, c0 in per_coord_zc[0]:
            for z1, c1 in per_coord_zc[1]:
                for z2, c2 in per_coord_zc[2]:
                    candidates.append({
                        "alloc_dev": list(adev),
                        "z": (z0, z1, z2),
                        "c": (c0, c1, c2),
                    })

    # Stage 3: Find u_crit via Cauchy bounds, then certify ALL internal & competitor differences via Sturm
    u_crit = Fraction(1, 1 << m_loc)
    winning_candidates: list[dict[str, Any]] = []
    competitor_proofs: list[dict[str, Any]] = []

    for cand in candidates:
        c_vec: tuple[Fraction, Fraction, Fraction] = cand["c"]
        c_polys = _deviation_polys_from_c(coeffs, p_star, c_vec)

        # Check if this candidate achieves exact polynomial tie with p_win
        max_poly = c_polys[0][2]
        max_pa = (c_polys[0][0], c_polys[0][1])
        for p_i, a_i, qp in c_polys[1:]:
            if qp > max_poly:
                max_poly = qp
                max_pa = (p_i, a_i)

        if max_poly == p_win:
            # Verify internal dominance of max_poly over all other 5 deviations
            internal_diffs = []
            for p_i, a_i, qp in c_polys:
                diff = poly_trim(_poly_sub(p_win, qp))
                if diff == (Fraction(0),):
                    continue
                ub = _poly_positive_upper_bound(diff)
                if ub == Fraction(0):
                    raise ValueError(f"Winning tie candidate failed internal dominance: {cand}")
                if ub is not None and ub < u_crit:
                    u_crit = ub
                internal_diffs.append({
                    "other_player": p_i,
                    "other_action": a_i,
                    "diff_poly": [_fstr(v) for v in diff],
                })
            winning_candidates.append({
                "alloc_dev": cand["alloc_dev"],
                "z": [_fstr(v) for v in cand["z"]],
                "c": [_fstr(v) for v in c_vec],
                "winning_player": max_pa[0],
                "winning_action": max_pa[1],
                "poly": [_fstr(v) for v in max_poly],
                "internal_dominance": internal_diffs,
            })
        else:
            # Find a deviation (p_i, a_i) whose difference Q - P_win > 0 on (0, u_cand)
            best_ub: Fraction | None = Fraction(0)
            is_uncond = False
            best_witness: tuple[int, int, tuple[Fraction, ...]] | None = None
            for p_i, a_i, qp in c_polys:
                diff = poly_trim(_poly_sub(qp, p_win))
                if diff == (Fraction(0),):
                    continue
                ub = _poly_positive_upper_bound(diff)
                if ub is None:
                    is_uncond = True
                    best_witness = (p_i, a_i, diff)
                    break
                if best_ub is not None and ub > best_ub:
                    best_ub = ub
                    best_witness = (p_i, a_i, diff)
            if best_witness is None or (not is_uncond and best_ub == Fraction(0)):
                raise ValueError(f"Competitor candidate NOT beaten by P_win: {cand}")
            if not is_uncond and best_ub is not None and best_ub < u_crit:
                u_crit = best_ub
            competitor_proofs.append({
                "alloc_dev": cand["alloc_dev"],
                "z": [_fstr(v) for v in cand["z"]],
                "c": [_fstr(v) for v in c_vec],
                "witness_player": best_witness[0],
                "witness_action": best_witness[1],
                "diff_poly": [_fstr(v) for v in best_witness[2]],
                "diff_poly_tuple": best_witness[2],
            })

    # Choose m0 = smallest even integer >= m_loc with 2^(-m0) < u_crit (strictly inside)
    m0 = m_loc
    while Fraction(1, 1 << m0) >= u_crit:
        m0 += 2
        if m0 > 24:
            raise ValueError("m0 > 24")
    u_cert = Fraction(1, 1 << m0)

    # Exact Sturm certification on (0, u_cert] for ALL winning internal checks & ALL competitors!
    sturm_checks_passed = 0
    for wc in winning_candidates:
        for item in wc["internal_dominance"]:
            dp = tuple(Fraction(s) for s in item["diff_poly"])
            if not certify_poly_positive_on_interval_sturm(dp, u_cert):
                raise ValueError(f"Sturm check failed on winning internal diff {dp}")
            sturm_checks_passed += 1
        # Also verify P_win > 0 on (0, u_cert]
        if not certify_poly_positive_on_interval_sturm(p_win, u_cert):
            raise ValueError("Sturm check failed on P_win > 0")
        sturm_checks_passed += 1

    clean_competitors = []
    for cp in competitor_proofs:
        dp = cp["diff_poly_tuple"]
        if not certify_poly_positive_on_interval_sturm(dp, u_cert):
            raise ValueError(f"Sturm check failed on competitor {cp['alloc_dev']} {cp['z']}")
        sturm_checks_passed += 1
        clean_competitors.append({
            "alloc_dev": cp["alloc_dev"],
            "z": cp["z"],
            "c": cp["c"],
            "witness_player": cp["witness_player"],
            "witness_action": cp["witness_action"],
            "diff_poly": cp["diff_poly"],
        })

    # Stage 4: Separate below-threshold exact global search for even m < m0 (plus m0 itself as cross-check)
    below_threshold = []
    for m_val in range(2, m0 + 1, 2):
        B = (3 * m_val) if d_dim == 3 else (2 * m_val + 1)
        best_r: Fraction | None = None
        opt_allocs: list[list[int]] = []
        for b0 in range(B + 1):
            for b1 in range(B - b0 + 1):
                b2 = B - b0 - b1
                rf = Fraction(solve_convex_global(tensors, (b0, b1, b2), max_ties_save=16)["R_glob"]["frac"])
                if best_r is None or rf < best_r:
                    best_r = rf
                    opt_allocs = [[b0, b1, b2]]
                elif rf == best_r:
                    opt_allocs.append([b0, b1, b2])
        u_m = Fraction(1, 1 << m_val)
        p_val = _poly_eval(p_win, u_m)
        below_threshold.append({
            "m": m_val,
            "B": B,
            "R_B_star": _fstr(best_r if best_r is not None else Fraction(0)),
            "P_win_at_u": _fstr(p_val),
            "matches_P_win": best_r == p_val,
            "optimal_allocations": opt_allocs,
        })

    return {
        "certificate_type": "free_budget_3p",
        "d_dim": d_dim,
        "phase_spec": {
            "parity": "even_m",
            "modulus": 2,
            "residue": 0,
            "non_dyadic_shift_even_db": "1/3",
            "non_dyadic_shift_odd_db": "2/3",
        },
        "game_spec": {
            "p_star": [_fstr(v) for v in p_star],
            "delta_coeffs": [[_fstr(v) for v in tup] for tup in coeffs],
        },
        "stage1_outer": {
            "r0": outer["r0"],
            "delta_out": outer["delta_out"],
            "delta_out_float": outer["delta_out_float"],
            "expected_outer_volume": outer["expected_outer_volume"],
            "splits": outer["splits"],
            "num_leaves": outer["num_leaves"],
            "leaves": outer["leaves"],
        },
        "stage2_localization": {
            "m_loc": m_loc,
            "J_inv_inf_norm": _fstr(j_inv_inf),
            "K_quad": _fstr(k_quad),
            "alpha": _fstr(alpha),
            "m_min": _fstr(m_min),
            "c_loc": _fstr(c_loc),
            "K_ub": _fstr(k_ub),
            "C_dist": _fstr(c_dist),
            "db_min": db_min,
            "db_max": db_max,
            "dyadic_h2_forced_zero": dyadic_h2_forced_zero,
            "num_alloc_devs": len(alloc_devs),
            "alloc_devs": [list(a) for a in alloc_devs],
            "total_candidates": len(candidates),
        },
        "stage3_infinite_tail": {
            "P_win_coeffs": [_fstr(v) for v in p_win],
            "u_crit": _fstr(u_cert),
            "u_crit_type": "certified_rational_lower_bound",
            "certified_m0": m0,
            "num_winning_ties": len(winning_candidates),
            "winning_candidates": winning_candidates,
            "num_competitors_beaten": len(clean_competitors),
            "competitor_proofs": clean_competitors,
            "sturm_checks_passed": sturm_checks_passed,
            "infinite_tail_certified": True,
        },
        "stage4_below_threshold": below_threshold,
    }
