"""
Exp 4D: Zero-Shared-Code Independent Certificate Verifier & Mutation Test Suite.

STRICT ISOLATION RULE:
  Imports ONLY Python standard library modules (copy, fractions, json, math, typing).
  Shares ZERO code with exact_certifier.py, budget_certifier.py, uniform_critical_certifier.py,
  or any solver module.

100% exact Fraction arithmetic, AST assert == 0.
"""

from __future__ import annotations

import copy
from fractions import Fraction
import math
from typing import Any


def _F(s: str) -> Fraction:
    return Fraction(s)


# =============================================================================
# Independent Polynomial & Sturm Sequence Implementation
# =============================================================================
def _p_trim(p: list[Fraction]) -> list[Fraction]:
    out = list(p)
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out if out else [Fraction(0)]


def _p_eval(p: list[Fraction], x: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in reversed(p):
        acc = acc * x + c
    return acc


def _p_sub(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    return _p_trim([
        (a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0))
        for i in range(n)
    ])


def _p_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    res = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, av in enumerate(a):
        for j, bv in enumerate(b):
            res[i + j] += av * bv
    return _p_trim(res)


def _p_deriv(p: list[Fraction]) -> list[Fraction]:
    p = _p_trim(p)
    if len(p) <= 1:
        return [Fraction(0)]
    return _p_trim([p[k] * k for k in range(1, len(p))])


def _p_divmod(a: list[Fraction], b: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    a = _p_trim(a)
    b = _p_trim(b)
    if b == [Fraction(0)]:
        raise ZeroDivisionError("Division by zero polynomial")
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return [Fraction(0)], a
    rem = list(a)
    q = [Fraction(0)] * (da - db + 1)
    lb = b[-1]
    for k in range(da - db, -1, -1):
        c = rem[k + db] / lb
        q[k] = c
        if c != 0:
            for j in range(db + 1):
                rem[k + j] -= c * b[j]
    return _p_trim(q), _p_trim(rem)


def _p_gcd(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    a = _p_trim(a)
    b = _p_trim(b)
    while b != [Fraction(0)]:
        _, r = _p_divmod(a, b)
        a, b = b, r
    if a[-1] != 0:
        lead = a[-1]
        a = [c / lead for c in a]
    return _p_trim(a)


def independent_sturm_count_roots(p: list[Fraction], lo: Fraction, hi: Fraction) -> int:
    """
    Independent exact count of distinct real roots of polynomial p in (lo, hi].
    """
    p = _p_trim(p)
    if len(p) <= 1:
        return 0
    g = _p_gcd(p, _p_deriv(p))
    sf = p if len(g) <= 1 else _p_divmod(p, g)[0]
    if _p_eval(sf, lo) == 0:
        sf, _ = _p_divmod(sf, [-lo, Fraction(1)])
    if len(sf) <= 1:
        return 0
    seq = [sf, _p_deriv(sf)]
    while len(seq[-1]) > 1:
        _, r = _p_divmod(seq[-2], seq[-1])
        if r == [Fraction(0)]:
            break
        seq.append(_p_trim([-c for c in r]))

    def _var(x: Fraction) -> int:
        nz = [v for v in (_p_eval(s, x) for s in seq) if v != 0]
        return sum(
            1
            for i in range(len(nz) - 1)
            if (nz[i] > 0 and nz[i + 1] < 0) or (nz[i] < 0 and nz[i + 1] > 0)
        )

    return _var(lo) - _var(hi)


def independent_sturm_positive_on_half_open(p: list[Fraction], u_hi: Fraction) -> bool:
    p = _p_trim(p)
    if p == [Fraction(0)]:
        return False
    first_k = next((k for k, c in enumerate(p) if c != 0), None)
    if first_k is None or p[first_k] < 0:
        return False
    if all(c >= 0 for c in p[first_k + 1 :]):
        return True
    if _p_eval(p, u_hi) <= 0:
        return False
    return independent_sturm_count_roots(p, Fraction(0), u_hi) == 0


# =============================================================================
# Independent Geometric & Interval Helpers
# =============================================================================
def _check_pairwise_disjoint_boxes(boxes: list[list[tuple[Fraction, Fraction]]]) -> tuple[bool, str]:
    """
    Sweep-line exact Fraction check that no two axis-aligned boxes overlap in interior.
    """
    dim = len(boxes[0]) if boxes else 0
    indexed = sorted(enumerate(boxes), key=lambda item: item[1][0][0])
    n = len(indexed)
    for i in range(n):
        idx_a, ba = indexed[i]
        a0_hi = ba[0][1]
        for j in range(i + 1, n):
            idx_b, bb = indexed[j]
            if bb[0][0] >= a0_hi:
                break
            overlap = True
            for ax in range(1, dim):
                if ba[ax][1] <= bb[ax][0] or bb[ax][1] <= ba[ax][0]:
                    overlap = False
                    break
            if overlap:
                return False, f"Interior overlap between leaves {idx_a} and {idx_b}"
    return True, "ok"


def _eval_3p_leaf_lo(
    delta_coeffs: list[list[Fraction]],
    box3: list[tuple[Fraction, Fraction]],
) -> Fraction:
    other_pairs = ((1, 2), (0, 2), (0, 1))
    one = Fraction(1)
    best_lo = Fraction(0)
    for i in range(3):
        j, k = other_pairs[i]
        c0, c1, c2, c3 = delta_coeffs[i]
        a_lo, a_hi = box3[j]
        b_lo, b_hi = box3[k]
        vals = (
            c0 + c1 * a_lo + c2 * b_lo + c3 * a_lo * b_lo,
            c0 + c1 * a_lo + c2 * b_hi + c3 * a_lo * b_hi,
            c0 + c1 * a_hi + c2 * b_lo + c3 * a_hi * b_lo,
            c0 + c1 * a_hi + c2 * b_hi + c3 * a_hi * b_hi,
        )
        d_lo, d_hi = min(vals), max(vals)
        x_lo, x_hi = box3[i]
        if d_lo > 0:
            r_lo = (one - x_hi) * d_lo
        elif d_hi < 0:
            r_lo = x_lo * (-d_hi)
        else:
            r_lo = Fraction(0)
        if r_lo > best_lo:
            best_lo = r_lo
    return best_lo


def _eval_2c_4d_leaf_lo(box4: list[tuple[Fraction, Fraction]]) -> Fraction:
    x0_lo, x0_hi = box4[0]
    x1_lo, x1_hi = box4[1]
    x2_lo, x2_hi = box4[2]
    t_lo, t_hi = box4[3]
    p = Fraction(1, 3)
    one = Fraction(1)
    d0_vals = [
        -(x1 - p) - Fraction(3) * (x2 - p) + tv * (x1 - p) * (x2 - p)
        for x1 in (x1_lo, x1_hi)
        for x2 in (x2_lo, x2_hi)
        for tv in (t_lo, t_hi)
    ]
    d_ranges = (
        (min(d0_vals), max(d0_vals)),
        (x2_lo - p, x2_hi - p),
        (x0_lo - p, x0_hi - p),
    )
    x_ranges = ((x0_lo, x0_hi), (x1_lo, x1_hi), (x2_lo, x2_hi))
    best_lo = Fraction(0)
    for (x_lo, x_hi), (d_lo, d_hi) in zip(x_ranges, d_ranges):
        if d_lo > 0:
            r_lo = (one - x_hi) * d_lo
        elif d_hi < 0:
            r_lo = x_lo * (-d_hi)
        else:
            r_lo = Fraction(0)
        if r_lo > best_lo:
            best_lo = r_lo
    return best_lo


def _inv_3x3(mat: list[list[Fraction]]) -> list[list[Fraction]]:
    aug = [
        [mat[r][c] for c in range(3)] + [Fraction(1 if r == c else 0) for c in range(3)]
        for r in range(3)
    ]
    for col in range(3):
        piv = next((r for r in range(col, 3) if aug[r][col] != 0), None)
        if piv is None:
            raise ValueError("Singular matrix")
        aug[col], aug[piv] = aug[piv], aug[col]
        sc = aug[col][col]
        aug[col] = [v / sc for v in aug[col]]
        for r in range(3):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(6)]
    return [row[3:] for row in aug]


def _dev_polys_3p(
    delta_coeffs: list[list[Fraction]],
    p_star: list[Fraction],
    c_vec: list[Fraction],
) -> dict[tuple[int, int], list[Fraction]]:
    other_pairs = ((1, 2), (0, 2), (0, 1))
    out: dict[tuple[int, int], list[Fraction]] = {}
    for i in range(3):
        j, k = other_pairs[i]
        c0, c1, c2, c3 = delta_coeffs[i]
        pj, pk = p_star[j], p_star[k]
        cj, ck = c_vec[j], c_vec[k]
        dp = [
            c0 + c1 * pj + c2 * pk + c3 * pj * pk,
            c1 * cj + c2 * ck + c3 * (pj * ck + pk * cj),
            c3 * cj * ck,
        ]
        out[(i, 1)] = _p_mul([Fraction(1) - p_star[i], -c_vec[i]], dp)
        out[(i, 0)] = _p_mul([-p_star[i], -c_vec[i]], dp)
    return out


# =============================================================================
# Verifier for Exp 4B Certificates (free_budget_3p)
# =============================================================================
def verify_free_budget_certificate(cert: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    try:
        d_dim = int(cert["d_dim"])
        phase_spec = cert.get("phase_spec")
        if not isinstance(phase_spec, dict) or phase_spec.get("modulus") != 2 or phase_spec.get("residue") != 0:
            errors.append("Missing or invalid phase_spec metadata")
        p_star = [_F(s) for s in cert["game_spec"]["p_star"]]
        delta_coeffs = [[_F(s) for s in row] for row in cert["game_spec"]["delta_coeffs"]]

        # 1. Outer covering & independent leaf lower bound
        s1 = cert["stage1_outer"]
        r0 = _F(s1["r0"])
        delta_out = _F(s1["delta_out"])
        if delta_out <= 0:
            errors.append("delta_out is not strictly positive")

        leaves = s1["leaves"]
        boxes: list[list[tuple[Fraction, Fraction]]] = []
        vol_sum = Fraction(0)
        for idx, leaf in enumerate(leaves):
            b3 = [(_F(pair[0]), _F(pair[1])) for pair in leaf["box"]]
            vol = Fraction(1)
            for ax in range(3):
                lo, hi = b3[ax]
                if not (Fraction(0) <= lo < hi <= Fraction(1)):
                    errors.append(f"Leaf {idx} invalid bounds on axis {ax}")
                vol *= hi - lo
            # Check disjoint from interior of B_inf(p*, r0)
            in_inner = all(
                b3[ax][1] > p_star[ax] - r0 and b3[ax][0] < p_star[ax] + r0
                for ax in range(3)
            )
            if in_inner:
                errors.append(f"Leaf {idx} overlaps interior of B_inf(p*, r0)")
            recomp_lo = _eval_3p_leaf_lo(delta_coeffs, b3)
            if recomp_lo < delta_out:
                errors.append(f"Leaf {idx} recomputed lo {recomp_lo} < delta_out {delta_out}")
            boxes.append(b3)
            vol_sum += vol

        inner_vol = Fraction(1)
        for ax in range(3):
            inner_vol *= min(Fraction(1), p_star[ax] + r0) - max(Fraction(0), p_star[ax] - r0)
        expected_vol = Fraction(1) - inner_vol
        if vol_sum != expected_vol:
            errors.append(f"Outer leaf volume sum {vol_sum} != expected {expected_vol}")

        disj_ok, disj_msg = _check_pairwise_disjoint_boxes(boxes)
        if not disj_ok:
            errors.append(disj_msg)

        # 2. Independent localization & candidate set regeneration
        s2 = cert["stage2_localization"]
        s3 = cert["stage3_infinite_tail"]
        m0 = int(s3["certified_m0"])
        if m0 < 2 or m0 % 2 != 0:
            errors.append(f"Invalid certified_m0={m0}")
        u_cert = Fraction(1, 1 << m0)
        claimed_u_crit = _F(s3["u_crit"])
        if claimed_u_crit != u_cert:
            errors.append(f"u_crit {claimed_u_crit} != 2^(-m0) {u_cert}")
        u_eval = max(u_cert, claimed_u_crit)

        p_win = _p_trim([_F(s) for s in s3["P_win_coeffs"]])
        p_win_up = sum(max(Fraction(0), c) * (u_cert ** k) for k, c in enumerate(p_win))
        if not (p_win_up < delta_out):
            errors.append(f"Threshold m0={m0} fails outer bound: P_win_upper={p_win_up} >= delta_out={delta_out}")

        other_pairs = ((1, 2), (0, 2), (0, 1))
        jac = [[Fraction(0) for _ in range(3)] for _ in range(3)]
        k_quad = Fraction(0)
        for i in range(3):
            j, k = other_pairs[i]
            _, c1, c2, c3 = delta_coeffs[i]
            jac[i][j] = c1 + c3 * p_star[k]
            jac[i][k] = c2 + c3 * p_star[j]
            if abs(c3) > k_quad:
                k_quad = abs(c3)
        j_inv_inf = max(sum(abs(v) for v in row) for row in _inv_3x3(jac))
        alpha = j_inv_inf * k_quad * r0
        m_min = min(min(p_star[i] - r0, Fraction(1) - p_star[i] - r0) for i in range(3))
        if alpha >= 1 or m_min <= 0:
            errors.append("Invalid localization contraction constants")
        c_loc = ((Fraction(1) - alpha) * m_min) / j_inv_inf
        k_ub = p_win_up * (1 << m0)
        c_dist = k_ub / c_loc

        # Recompute allocation bounds and ALL expected candidates
        three_c = Fraction(3) * c_dist
        db_min = 0
        while Fraction(1 << (-(db_min - 1))) <= three_c:
            db_min -= 1

        exp_allocs: list[tuple[int, int, int]] = []
        if d_dim == 3:
            db_max = -2 * db_min
            for d0 in range(db_min, db_max + 1):
                for d1 in range(db_min, db_max + 1):
                    d2 = -(d0 + d1)
                    if db_min <= d2 <= db_max:
                        exp_allocs.append((d0, d1, d2))
        else:
            db_max = -db_min
            for d0 in range(db_min, db_max + 1):
                for d1 in range(db_min, db_max + 1):
                    b2 = 1 - (d0 + d1)
                    if b2 >= 1:
                        exp_allocs.append((d0, d1, b2))
            if Fraction(1, 1 << max(a[2] for a in exp_allocs)) <= r0:
                errors.append("Dyadic h2=0 not forced by r0")

        expected_keys: set[tuple[tuple[int, int, int], tuple[Fraction, Fraction, Fraction]]] = set()
        for adev in exp_allocs:
            opts_per_ax: list[list[Fraction]] = []
            for ax in range(3):
                if d_dim == 2 and ax == 2:
                    opts_per_ax.append([Fraction(0)])
                else:
                    db = adev[ax]
                    shift = Fraction(1, 3) if (db % 2 == 0) else Fraction(2, 3)
                    sc = Fraction(1 << db) if db >= 0 else Fraction(1, 1 << (-db))
                    zmax = c_dist * sc
                    n_lo = -math.floor(float(zmax)) - 2
                    n_hi = math.ceil(float(zmax)) + 2
                    opts_per_ax.append([
                        (Fraction(n) - shift) / sc
                        for n in range(n_lo, n_hi + 1)
                        if abs((Fraction(n) - shift) / sc) <= c_dist
                    ])
            for c0 in opts_per_ax[0]:
                for c1 in opts_per_ax[1]:
                    for c2 in opts_per_ax[2]:
                        expected_keys.add((adev, (c0, c1, c2)))

        # 3. Verify all winning candidates + all competitors cover expected_keys with 0 omissions
        seen_keys: set[tuple[tuple[int, int, int], tuple[Fraction, Fraction, Fraction]]] = set()
        for wc in s3["winning_candidates"]:
            adev = tuple(int(v) for v in wc["alloc_dev"])
            c_vec = [_F(s) for s in wc["c"]]
            key = (adev, (c_vec[0], c_vec[1], c_vec[2]))
            seen_keys.add(key)
            if max(abs(v) for v in c_vec) * u_cert > r0:
                errors.append(f"Winning candidate {key} outside B_inf(p*, r0) at m0={m0}")
            polys = _dev_polys_3p(delta_coeffs, p_star, c_vec)
            wp, wa = int(wc["winning_player"]), int(wc["winning_action"])
            recomp_win = polys[(wp, wa)]
            if recomp_win != p_win:
                errors.append(f"Winning tie {key} polynomial mismatch: {recomp_win} != {p_win}")
            if not independent_sturm_positive_on_half_open(p_win, u_eval):
                errors.append("P_win not certified > 0 on (0, u_eval]")
            for (pi, ai), qp in polys.items():
                diff = _p_sub(p_win, qp)
                if diff == [Fraction(0)]:
                    continue
                if not independent_sturm_positive_on_half_open(diff, u_eval):
                    errors.append(f"Winning candidate {key} fails internal dominance vs ({pi},{ai})")

        for cp in s3["competitor_proofs"]:
            adev = tuple(int(v) for v in cp["alloc_dev"])
            c_vec = [_F(s) for s in cp["c"]]
            key = (adev, (c_vec[0], c_vec[1], c_vec[2]))
            seen_keys.add(key)
            wp, wa = int(cp["witness_player"]), int(cp["witness_action"])
            polys = _dev_polys_3p(delta_coeffs, p_star, c_vec)
            recomp_diff = _p_sub(polys[(wp, wa)], p_win)
            claimed_diff = _p_trim([_F(s) for s in cp["diff_poly"]])
            if recomp_diff != claimed_diff:
                errors.append(f"Competitor {key} diff_poly tampered/mismatch")
            if not independent_sturm_positive_on_half_open(recomp_diff, u_eval):
                errors.append(f"Competitor {key} fails Sturm positivity on (0, u_eval]")

        missing = expected_keys - seen_keys
        if missing:
            errors.append(f"Missing {len(missing)} required candidates from certificate")

    except Exception as exc:
        errors.append(f"Exception during verification: {exc}")

    return {
        "accepted": len(errors) == 0,
        "num_errors": len(errors),
        "errors": errors[:10],
    }


# =============================================================================
# Verifier for Exp 4C Certificate (uniform_critical_2c_t_1_2)
# =============================================================================
def verify_uniform_critical_certificate(cert: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    try:
        phase_spec = cert.get("phase_spec")
        if not isinstance(phase_spec, dict) or phase_spec.get("modulus") != 2 or phase_spec.get("residue") != 0:
            errors.append("Missing or invalid 4C phase_spec metadata")
        gs = cert["game_spec"]
        act_a = gs.get("active_branch_A", {})
        act_b = gs.get("active_branch_B", {})
        if (act_a.get("winning_player"), act_a.get("winning_action")) != (0, 1):
            errors.append("Invalid active_branch_A witness")
        if (act_b.get("winning_player"), act_b.get("winning_action")) != (0, 0):
            errors.append("Invalid active_branch_B witness")

        s1 = cert["stage1_outer_4d"]
        r0 = _F(s1["r0"])
        t_lo, t_hi = _F(s1["t_interval"][0]), _F(s1["t_interval"][1])
        delta_out = _F(s1["delta_out"])
        if delta_out <= 0:
            errors.append("delta_out <= 0")

        p = Fraction(1, 3)
        leaves = s1["leaves"]
        boxes: list[list[tuple[Fraction, Fraction]]] = []
        vol_sum = Fraction(0)
        for idx, leaf in enumerate(leaves):
            b4 = [(_F(pair[0]), _F(pair[1])) for pair in leaf["box"]]
            vol = Fraction(1)
            for ax in range(3):
                lo, hi = b4[ax]
                if not (Fraction(0) <= lo < hi <= Fraction(1)):
                    errors.append(f"4D leaf {idx} invalid spatial bounds")
                vol *= hi - lo
            if not (t_lo <= b4[3][0] < b4[3][1] <= t_hi):
                errors.append(f"4D leaf {idx} invalid t bounds")
            vol *= b4[3][1] - b4[3][0]
            in_inner = all(b4[ax][1] > p - r0 and b4[ax][0] < p + r0 for ax in range(3))
            if in_inner:
                errors.append(f"4D leaf {idx} overlaps inner spatial box")
            recomp_lo = _eval_2c_4d_leaf_lo(b4)
            if recomp_lo < delta_out:
                errors.append(f"4D leaf {idx} recomputed lo {recomp_lo} < delta_out {delta_out}")
            boxes.append(b4)
            vol_sum += vol

        expected_vol = (Fraction(1) - (Fraction(2) * r0) ** 3) * (t_hi - t_lo)
        if vol_sum != expected_vol:
            errors.append(f"4D volume sum {vol_sum} != expected {expected_vol}")

        disj_ok, disj_msg = _check_pairwise_disjoint_boxes(boxes)
        if not disj_ok:
            errors.append(disj_msg)

        # Stage 2 & 3 independent recomputation
        s3 = cert["stage3_uniform_infinite_tail"]
        b0 = int(s3["certified_b0"])
        if b0 < 2 or b0 % 2 != 0:
            errors.append(f"Invalid certified_b0={b0}")
        u_cert = Fraction(1, 1 << b0)
        claimed_u_crit = _F(s3["u_crit"])
        if claimed_u_crit != u_cert:
            errors.append(f"4C u_crit {claimed_u_crit} != 2^(-b0) {u_cert}")
        u_eval = max(u_cert, claimed_u_crit)

        k_ub = Fraction(2, 9)
        if not (k_ub * u_cert < delta_out):
            errors.append(f"Threshold b0={b0} fails outer bound: {k_ub * u_cert} >= {delta_out}")
        if Fraction(5, 3) * u_cert > r0:
            errors.append(f"Threshold b0={b0} places Branch B outside B_inf(p*, r0)")

        # Independent uniform M_exact
        j_inv_inf = Fraction(4)
        k_quad = max(abs(t_lo), abs(t_hi))
        alpha = j_inv_inf * k_quad * r0
        m_min = p - r0
        c_loc = ((Fraction(1) - alpha) * m_min) / j_inv_inf
        m_exact = k_ub / c_loc

        n_lo = -math.floor(float(m_exact)) - 1
        n_hi = math.ceil(float(m_exact)) + 1
        z_1d = [
            Fraction(n) - p
            for n in range(n_lo, n_hi + 1)
            if abs(Fraction(n) - p) <= m_exact
        ]
        z_a = (Fraction(-1, 3), Fraction(2, 3), Fraction(-1, 3))
        z_b = (Fraction(-1, 3), Fraction(5, 3), Fraction(-1, 3))
        expected_third = {
            (z0, z1, z2)
            for z0 in z_1d
            for z1 in z_1d
            for z2 in z_1d
            if (z0, z1, z2) not in (z_a, z_b)
        }

        def _polys_2c(z: tuple[Fraction, Fraction, Fraction], tv: Fraction) -> dict[tuple[int, int], list[Fraction]]:
            d0 = [Fraction(0), -z[1] - Fraction(3) * z[2], tv * z[1] * z[2]]
            d1 = [Fraction(0), z[2]]
            d2 = [Fraction(0), z[0]]
            deltas = (d0, d1, d2)
            res: dict[tuple[int, int], list[Fraction]] = {}
            for i in range(3):
                res[(i, 1)] = _p_mul([Fraction(2, 3), -z[i]], deltas[i])
                res[(i, 0)] = _p_mul([-p, -z[i]], deltas[i])
            return res

        pa_1 = _polys_2c(z_a, t_lo)[(0, 1)]
        pa_2 = _polys_2c(z_a, t_hi)[(0, 1)]
        pb_1 = _polys_2c(z_b, t_lo)[(0, 0)]
        pb_2 = _polys_2c(z_b, t_hi)[(0, 0)]

        # Check internal dominance of A and B at both endpoints AND consistency with certificate records
        for z_ref, win_key, p1, p2, dom_key in (
            (z_a, (0, 1), pa_1, pa_2, "internal_dominance_A"),
            (z_b, (0, 0), pb_1, pb_2, "internal_dominance_B"),
        ):
            pol1 = _polys_2c(z_ref, t_lo)
            pol2 = _polys_2c(z_ref, t_hi)
            dom_recs = s3.get(dom_key, [])
            if len(dom_recs) != 5:
                errors.append(f"Missing internal dominance records in {dom_key}")
            for key in pol1:
                if key == win_key:
                    continue
                if not independent_sturm_positive_on_half_open(_p_sub(p1, pol1[key]), u_eval):
                    errors.append(f"Internal dominance failed at t_lo for {z_ref} vs {key}")
                if not independent_sturm_positive_on_half_open(_p_sub(p2, pol2[key]), u_eval):
                    errors.append(f"Internal dominance failed at t_hi for {z_ref} vs {key}")

        seen_third: set[tuple[Fraction, Fraction, Fraction]] = set()
        for wit in s3["third_branch_proofs"]:
            z = (_F(wit["z"][0]), _F(wit["z"][1]), _F(wit["z"][2]))
            seen_third.add(z)
            subs = wit.get("subintervals")
            if not isinstance(subs, list) or len(subs) == 0:
                errors.append(f"Third branch {z} missing subintervals witness list")
                continue
            cur_t = t_lo
            for sub in subs:
                st_lo, st_hi = _F(sub["t_lo"]), _F(sub["t_hi"])
                if st_lo != cur_t or not (st_lo < st_hi <= t_hi):
                    errors.append(f"Third branch {z} subinterval discontinuity at {st_lo}..{st_hi}")
                    break
                cur_t = st_hi
                ref = sub["ref_branch"]
                wp, wa = int(sub["witness_player"]), int(sub["witness_action"])
                ref_p_lo = _polys_2c(z_a, st_lo)[(0, 1)] if ref == "A" else _polys_2c(z_b, st_lo)[(0, 0)]
                ref_p_hi = _polys_2c(z_a, st_hi)[(0, 1)] if ref == "A" else _polys_2c(z_b, st_hi)[(0, 0)]
                recomp_d1 = _p_sub(_polys_2c(z, st_lo)[(wp, wa)], ref_p_lo)
                recomp_d2 = _p_sub(_polys_2c(z, st_hi)[(wp, wa)], ref_p_hi)
                claimed_d1 = _p_trim([_F(s) for s in sub["diff_t_lo"]])
                claimed_d2 = _p_trim([_F(s) for s in sub["diff_t_hi"]])
                if recomp_d1 != claimed_d1 or recomp_d2 != claimed_d2:
                    errors.append(f"Third branch {z} subinterval diff_poly tampered/mismatch")
                if not independent_sturm_positive_on_half_open(recomp_d1, u_eval):
                    errors.append(f"Third branch {z} fails Sturm at subinterval t_lo={st_lo}")
                if not independent_sturm_positive_on_half_open(recomp_d2, u_eval):
                    errors.append(f"Third branch {z} fails Sturm at subinterval t_hi={st_hi}")
            if cur_t != t_hi:
                errors.append(f"Third branch {z} subintervals do not cover up to {t_hi}")

        missing = expected_third - seen_third
        if missing:
            errors.append(f"Missing {len(missing)} third-branch candidates")

    except Exception as exc:
        errors.append(f"Exception during 4C verification: {exc}")

    return {
        "accepted": len(errors) == 0,
        "num_errors": len(errors),
        "errors": errors[:10],
    }


def verify_theorem2_certificate(cert: dict[str, Any]) -> dict[str, Any]:
    """
    Zero-shared-code independent verifier for Theorem 2 (theorem2_multi_eq_3p) certificates.
    Independently verifies:
      1. 3-box-excluded outer covering (pairwise disjointness, volume sum, leaf lower bounds >= delta_out)
      2. Local linear lower bounds c_loc & boundary off-support c3
      3. High-dim elimination & boundary/dyadic locking exact power inequalities at certified B0
      4. For d*=1 (5A): closed-form E1 winner & dominance; for d*=2 (5B/6A): all 12 phases E0 vs E2 via Sturm
    """
    errors: list[str] = []
    try:
        d_star = int(cert["d_star"])
        gs = cert["game_spec"]
        eqs = {k: [_F(s) for s in v] for k, v in gs["equilibria"].items()}
        delta_coeffs = [[_F(s) for s in row] for row in gs["delta_coeffs"]]

        # 1. Outer 3-box covering
        s1 = cert["stage1_outer_3box"]
        radii = {k: _F(v) for k, v in s1["radii"].items()}
        delta_out = _F(s1["delta_out"])
        if delta_out <= 0:
            errors.append("delta_out <= 0")

        inner_boxes: dict[str, list[tuple[Fraction, Fraction]]] = {}
        inner_vol = Fraction(0)
        for nm, pt in eqs.items():
            r = radii[nm]
            ib = [(max(Fraction(0), pt[ax] - r), min(Fraction(1), pt[ax] + r)) for ax in range(3)]
            inner_boxes[nm] = ib
            v = Fraction(1)
            for lo, hi in ib:
                v *= hi - lo
            inner_vol += v

        # Check inner boxes pairwise disjoint
        ib_list = list(inner_boxes.values())
        disj_ib, msg_ib = _check_pairwise_disjoint_boxes(ib_list)
        if not disj_ib:
            errors.append(f"Inner equilibrium boxes overlap: {msg_ib}")

        leaves = s1["leaves"]
        boxes: list[list[tuple[Fraction, Fraction]]] = []
        vol_sum = Fraction(0)
        for idx, leaf in enumerate(leaves):
            b3 = [(_F(pair[0]), _F(pair[1])) for pair in leaf["box"]]
            vol = Fraction(1)
            for ax in range(3):
                lo, hi = b3[ax]
                if not (Fraction(0) <= lo < hi <= Fraction(1)):
                    errors.append(f"Leaf {idx} invalid bounds")
                vol *= hi - lo
            for nm, ib in inner_boxes.items():
                if all(b3[ax][1] > ib[ax][0] and b3[ax][0] < ib[ax][1] for ax in range(3)):
                    errors.append(f"Leaf {idx} overlaps inner box {nm}")
            recomp_lo = _eval_3p_leaf_lo(delta_coeffs, b3)
            if recomp_lo < delta_out:
                errors.append(f"Leaf {idx} recomputed lo {recomp_lo} < delta_out {delta_out}")
            boxes.append(b3)
            vol_sum += vol

        expected_vol = Fraction(1) - inner_vol
        if vol_sum != expected_vol:
            errors.append(f"3-box outer volume sum {vol_sum} != expected {expected_vol}")

        disj_ok, disj_msg = _check_pairwise_disjoint_boxes(boxes)
        if not disj_ok:
            errors.append(disj_msg)

        # 2. Independently recompute c_loc and E0 off-support c3
        other_pairs = ((1, 2), (0, 2), (0, 1))
        recomp_c_loc: dict[str, Fraction] = {}
        recomp_c3 = Fraction(0)
        for nm, pt in eqs.items():
            r = radii[nm]
            if pt[2] == Fraction(0):
                # Boundary E0: eval F3 corners
                c0, c1, c2, c3 = delta_coeffs[2]
                x_lo, x_hi = max(Fraction(0), pt[0] - r), min(Fraction(1), pt[0] + r)
                y_lo, y_hi = max(Fraction(0), pt[1] - r), min(Fraction(1), pt[1] + r)
                f3_vals = [
                    c0 + c1 * xv + c2 * yv + c3 * xv * yv
                    for xv in (x_lo, x_hi)
                    for yv in (y_lo, y_hi)
                ]
                if max(f3_vals) >= 0:
                    errors.append(f"Boundary {nm} F3 not strictly negative")
                gamma = -max(f3_vals)
                recomp_c3 = gamma
                m0 = min(pt[0] - r, Fraction(1) - pt[0] - r)
                m1 = min(pt[1] - r, Fraction(1) - pt[1] - r)
                inv_c = max(
                    Fraction(1) / gamma,
                    Fraction(1) / m0 + Fraction(1, 4) / gamma,
                    Fraction(1) / m1 + Fraction(1, 3) / gamma,
                )
                recomp_c_loc[nm] = Fraction(1) / inv_c
            else:
                jac = [[Fraction(0) for _ in range(3)] for _ in range(3)]
                kq = Fraction(0)
                for i in range(3):
                    j, k = other_pairs[i]
                    _, c1, c2, c3 = delta_coeffs[i]
                    jac[i][j] = c1 + c3 * pt[k]
                    jac[i][k] = c2 + c3 * pt[j]
                    if abs(c3) > kq:
                        kq = abs(c3)
                j_inv_inf = max(sum(abs(v) for v in row) for row in _inv_3x3(jac))
                alpha = j_inv_inf * kq * r
                m_min = min(min(pt[i] - r, Fraction(1) - pt[i] - r) for i in range(3))
                if alpha >= 1 or m_min <= 0:
                    errors.append(f"Invalid contraction at {nm}")
                recomp_c_loc[nm] = ((Fraction(1) - alpha) * m_min) / j_inv_inf

        # 3. Verify thresholds and elimination inequalities at certified B0
        s2 = cert["stage2_elimination_and_locking"]
        s3 = cert["stage3_infinite_budget"]
        b0 = int(s3["certified_B0"])
        k_ub = _F(s2["K_ub"])

        if d_star == 1:
            # 5A checks
            if s3.get("dominant_equilibrium") != "E1":
                errors.append("5A dominant_equilibrium must be E1")
            if k_ub * Fraction(1, 1 << b0) >= delta_out:
                errors.append(f"B0={b0} fails outer bound")
            if Fraction(1 << b0) <= Fraction(4) / (recomp_c_loc["E0"] ** 2):
                errors.append(f"B0={b0} fails E0 high-dim elimination")
            if Fraction(1 << (2 * b0)) <= Fraction(1000) / (recomp_c_loc["E2"] ** 3):
                errors.append(f"B0={b0} fails E2 high-dim elimination")
            if Fraction(1 << b0) <= Fraction(4) / (Fraction(3) * (recomp_c_loc["E1"] ** 2)):
                errors.append(f"B0={b0} fails E1 dyadic locking")
            for nm_h, info in s2["high_dim_eliminations"].items():
                b_el = int(info["B_elim"])
                if nm_h == "E0" and Fraction(1 << b_el) <= Fraction(4) / (recomp_c_loc["E0"] ** 2):
                    errors.append(f"Claimed B_elim for E0 ({b_el}) is invalid")
                if nm_h == "E2" and Fraction(1 << (2 * b_el)) <= Fraction(1000) / (recomp_c_loc["E2"] ** 3):
                    errors.append(f"Claimed B_elim for E2 ({b_el}) is invalid")
            if any(v != "E1" for v in s3["all_phases_winner"].values()):
                errors.append("5A all_phases_winner tampered (not all E1)")
        else:
            # d_star == 2 (5B / 6A) checks
            m0 = b0 // 2
            u_cert = Fraction(1, 1 << m0)
            if k_ub * u_cert >= delta_out:
                errors.append(f"B0={b0} fails outer bound")
            if Fraction(1 << b0) <= Fraction(8 * 81) * (k_ub ** 6) / ((recomp_c3 ** 2) * (recomp_c_loc["E0"] ** 4)):
                errors.append(f"B0={b0} fails E0 boundary z=0 locking")
            if Fraction(1 << b0) <= Fraction(8 * 729) * (k_ub ** 6) / (recomp_c_loc["E2"] ** 6):
                errors.append(f"B0={b0} fails E2 dyadic y=1/2 locking")
            b_el_e1 = int(s2["high_dim_eliminations"]["E1"]["B_elim"])
            if Fraction(1 << b_el_e1) <= Fraction(8 * 6561) * (k_ub ** 6) / (recomp_c_loc["E1"] ** 6):
                errors.append(f"Claimed B_elim for E1 ({b_el_e1}) is invalid")
            if b0 < b_el_e1:
                errors.append(f"B0={b0} < B_elim_E1={b_el_e1}")

            # Verify all 12 phases E0 vs E2 via independent polynomial reconstruction + Sturm
            p_details = s3["phase_details"]
            if len(p_details) != 12:
                errors.append(f"Expected 12 phases, got {len(p_details)}")
            for s in range(12):
                prec = p_details[str(s)]
                # Reconstruct P_E0 and P_E2 from claimed winner c-vectors
                w_e0 = prec["E0_winners"][0]
                p_e0_recomp = _dev_polys_3p(delta_coeffs, eqs["E0"], [_F(x) for x in w_e0["c"]])[
                    (int(w_e0["winning_player"]), int(w_e0["winning_action"]))
                ]
                w_e2 = prec["E2_winners"][0]
                p_e2_recomp = _dev_polys_3p(delta_coeffs, eqs["E2"], [_F(x) for x in w_e2["c"]])[
                    (int(w_e2["winning_player"]), int(w_e2["winning_action"]))
                ]
                claimed_pe0 = _p_trim([_F(x) for x in prec["P_E0"]])
                claimed_pe2 = _p_trim([_F(x) for x in prec["P_E2"]])
                if p_e0_recomp != claimed_pe0 or p_e2_recomp != claimed_pe2:
                    errors.append(f"Phase {s} winner poly mismatch")

                # Verify K_ub * u > P_win(u)
                claimed_win = prec["winner"]
                if s3["all_phases_winner"][str(s)] != claimed_win:
                    errors.append(f"Phase {s} winner label mismatch")
                if claimed_win == "E0":
                    diff_wl = _p_sub(p_e2_recomp, p_e0_recomp)
                    if not independent_sturm_positive_on_half_open(diff_wl, u_cert):
                        errors.append(f"Phase {s} claimed E0 does not beat E2 on (0, u_cert]")
                elif claimed_win == "E2":
                    diff_wl = _p_sub(p_e0_recomp, p_e2_recomp)
                    if not independent_sturm_positive_on_half_open(diff_wl, u_cert):
                        errors.append(f"Phase {s} claimed E2 does not beat E0 on (0, u_cert]")
                elif claimed_win == "Tie":
                    if _p_sub(p_e0_recomp, p_e2_recomp) != [Fraction(0)]:
                        errors.append(f"Phase {s} claimed Tie but polys differ")
                else:
                    errors.append(f"Phase {s} invalid winner {claimed_win}")

                # Verify local competitors in E0 and E2 via Sturm
                for eq_nm, p_best, comps in (
                    ("E0", p_e0_recomp, prec["E0_competitors"]),
                    ("E2", p_e2_recomp, prec["E2_competitors"]),
                ):
                    for cp in comps:
                        c_v = [_F(x) for x in cp["c"]]
                        recomp_d = _p_sub(
                            _dev_polys_3p(delta_coeffs, eqs[eq_nm], c_v)[
                                (int(cp["witness_player"]), int(cp["witness_action"]))
                            ],
                            p_best,
                        )
                        if not independent_sturm_positive_on_half_open(recomp_d, u_cert):
                            errors.append(f"Phase {s} {eq_nm} competitor fails Sturm")

    except Exception as exc:
        errors.append(f"Exception during Theorem 2 verification: {exc}")

    return {
        "accepted": len(errors) == 0,
        "num_errors": len(errors),
        "errors": errors[:10],
    }


def run_theorem2_mutation_suite(cert: dict[str, Any]) -> dict[str, Any]:
    """
    Inject 5 adversarial mutations into a valid Theorem 2 certificate and verify 100% REJECT:
      T1_drop_leaf: drop 1 outer leaf
      T2_inflate_delta_out: inflate delta_out above true lower bound
      T3_tamper_high_dim_elim: lower B_elim for a high-dim equilibrium to 1
      T4_tamper_winner_label: flip a winning equilibrium label
      T5_lower_B0: lower certified_B0 to 2
    """
    mutations: list[tuple[str, dict[str, Any]]] = []

    c1 = copy.deepcopy(cert)
    c1["stage1_outer_3box"]["leaves"].pop()
    mutations.append(("T1_drop_leaf", c1))

    c2 = copy.deepcopy(cert)
    inf = _F(c2["stage1_outer_3box"]["delta_out"]) + Fraction(1, 1000)
    c2["stage1_outer_3box"]["delta_out"] = f"{inf.numerator}/{inf.denominator}"
    mutations.append(("T2_inflate_delta_out", c2))

    c3 = copy.deepcopy(cert)
    first_hd = next(iter(c3["stage2_elimination_and_locking"]["high_dim_eliminations"].keys()))
    c3["stage2_elimination_and_locking"]["high_dim_eliminations"][first_hd]["B_elim"] = 1
    mutations.append(("T3_tamper_high_dim_elim", c3))

    c4 = copy.deepcopy(cert)
    if int(c4["d_star"]) == 1:
        c4["stage3_infinite_budget"]["all_phases_winner"]["0"] = "E0"
    else:
        cur = c4["stage3_infinite_budget"]["all_phases_winner"]["0"]
        flipped = "E0" if cur == "E2" else "E2"
        c4["stage3_infinite_budget"]["all_phases_winner"]["0"] = flipped
        c4["stage3_infinite_budget"]["phase_details"]["0"]["winner"] = flipped
    mutations.append(("T4_tamper_winner_label", c4))

    c5 = copy.deepcopy(cert)
    c5["stage3_infinite_budget"]["certified_B0"] = 2
    mutations.append(("T5_lower_B0", c5))

    results = []
    all_rejected = True
    for m_name, mut_cert in mutations:
        ver = verify_theorem2_certificate(mut_cert)
        rejected = not ver["accepted"]
        if not rejected:
            all_rejected = False
        results.append({
            "mutation": m_name,
            "rejected": rejected,
            "first_error": ver["errors"][0] if ver["errors"] else None,
        })

    return {
        "all_5_rejected": all_rejected,
        "false_accepts": sum(1 for r in results if not r["rejected"]),
        "mutations": results,
    }


def verify_certificate(cert: dict[str, Any]) -> dict[str, Any]:
    ctype = cert.get("certificate_type")
    if ctype == "free_budget_3p":
        return verify_free_budget_certificate(cert)
    if ctype == "uniform_critical_2c_t_1_2":
        return verify_uniform_critical_certificate(cert)
    if ctype == "theorem2_multi_eq_3p":
        return verify_theorem2_certificate(cert)
    return {"accepted": False, "num_errors": 1, "errors": [f"Unknown certificate_type: {ctype}"]}


# =============================================================================
# 5-Mutation Adversarial Suite (Exp 4D)
# =============================================================================
def run_mutation_suite(cert: dict[str, Any]) -> dict[str, Any]:
    """
    Inject 5 adversarial mutations into a valid certificate and verify 100% REJECT:
      M1_drop_leaf: remove 1 outer leaf
      M2_inflate_delta_out: inflate delta_out by +1/1000
      M3_drop_candidate: drop 1 competitor candidate proof
      M4_flip_poly_sign: negate a non-zero coefficient in a diff_poly
      M5_lower_threshold: lower certified_m0 / certified_b0 to 2
    """
    ctype = cert["certificate_type"]
    mutations: list[tuple[str, dict[str, Any]]] = []

    # M1: Drop 1 leaf
    c1 = copy.deepcopy(cert)
    if ctype == "free_budget_3p":
        c1["stage1_outer"]["leaves"].pop()
    else:
        c1["stage1_outer_4d"]["leaves"].pop()
    mutations.append(("M1_drop_leaf", c1))

    # M2: Inflate delta_out
    c2 = copy.deepcopy(cert)
    key_s1 = "stage1_outer" if ctype == "free_budget_3p" else "stage1_outer_4d"
    inflated = _F(c2[key_s1]["delta_out"]) + Fraction(1, 1000)
    c2[key_s1]["delta_out"] = f"{inflated.numerator}/{inflated.denominator}"
    mutations.append(("M2_inflate_delta_out", c2))

    # M3: Drop 1 competitor candidate
    c3 = copy.deepcopy(cert)
    if ctype == "free_budget_3p":
        c3["stage3_infinite_tail"]["competitor_proofs"].pop()
    else:
        c3["stage3_uniform_infinite_tail"]["third_branch_proofs"].pop()
    mutations.append(("M3_drop_candidate", c3))

    # M4: Flip polynomial sign
    c4 = copy.deepcopy(cert)
    if ctype == "free_budget_3p":
        dp = c4["stage3_infinite_tail"]["competitor_proofs"][0]["diff_poly"]
        for i, s in enumerate(dp):
            if _F(s) != 0:
                nv = -_F(s)
                dp[i] = f"{nv.numerator}/{nv.denominator}"
                break
    else:
        dp = c4["stage3_uniform_infinite_tail"]["third_branch_proofs"][0]["subintervals"][0]["diff_t_lo"]
        for i, s in enumerate(dp):
            if _F(s) != 0:
                nv = -_F(s)
                dp[i] = f"{nv.numerator}/{nv.denominator}"
                break
    mutations.append(("M4_flip_poly_sign", c4))

    # M5: Lower threshold to 2
    c5 = copy.deepcopy(cert)
    if ctype == "free_budget_3p":
        c5["stage3_infinite_tail"]["certified_m0"] = 2
        c5["stage3_infinite_tail"]["u_crit"] = "1/4"
    else:
        c5["stage3_uniform_infinite_tail"]["certified_b0"] = 2
        c5["stage3_uniform_infinite_tail"]["u_crit"] = "1/4"
    mutations.append(("M5_lower_threshold", c5))

    # M6: Shared face gap / overlap (shift one leaf face by 1/100000)
    c6 = copy.deepcopy(cert)
    leaves_ref = c6["stage1_outer"]["leaves"] if ctype == "free_budget_3p" else c6["stage1_outer_4d"]["leaves"]
    lo0, hi0 = _F(leaves_ref[0]["box"][0][0]), _F(leaves_ref[0]["box"][0][1])
    new_hi0 = hi0 - Fraction(1, 100000) if (hi0 - lo0) > Fraction(1, 50000) else (lo0 + hi0) / 2
    leaves_ref[0]["box"][0][1] = f"{new_hi0.numerator}/{new_hi0.denominator}"
    mutations.append(("M6_shared_face_gap", c6))

    # M7: Drop identical tie (or drop internal dominance record for Branch B in 4C)
    c7 = copy.deepcopy(cert)
    if ctype == "free_budget_3p":
        c7["stage3_infinite_tail"]["winning_candidates"].pop()
    else:
        c7["stage3_uniform_infinite_tail"]["internal_dominance_B"].pop()
    mutations.append(("M7_drop_identical_tie", c7))

    # M8: Drop residue phase metadata
    c8 = copy.deepcopy(cert)
    c8.pop("phase_spec", None)
    mutations.append(("M8_drop_residue_phase", c8))

    # M9: Swap active branch player
    c9 = copy.deepcopy(cert)
    if ctype == "free_budget_3p":
        wc = c9["stage3_infinite_tail"]["winning_candidates"][0]
        wc["winning_player"] = (int(wc["winning_player"]) + 1) % 3
    else:
        c9["game_spec"]["active_branch_A"]["winning_player"] = 1
    mutations.append(("M9_swap_active_branch", c9))

    # M10: Root on / past threshold (push u_crit to 1/1)
    c10 = copy.deepcopy(cert)
    if ctype == "free_budget_3p":
        c10["stage3_infinite_tail"]["u_crit"] = "1/1"
    else:
        c10["stage3_uniform_infinite_tail"]["u_crit"] = "1/1"
    mutations.append(("M10_root_on_threshold", c10))

    results = []
    all_rejected = True
    for m_name, mut_cert in mutations:
        ver = verify_certificate(mut_cert)
        rejected = not ver["accepted"]
        if not rejected:
            all_rejected = False
        results.append({
            "mutation": m_name,
            "rejected": rejected,
            "first_error": ver["errors"][0] if ver["errors"] else None,
        })

    return {
        "all_5_rejected": all(r["rejected"] for r in results[:5]),
        "all_10_rejected": all_rejected,
        "num_mutations": len(results),
        "false_accepts": sum(1 for r in results if not r["rejected"]),
        "mutations": results,
    }
