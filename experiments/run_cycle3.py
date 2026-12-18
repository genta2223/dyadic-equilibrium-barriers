"""
Cycle 3 (PURE DISCOVERY):
  Priority order: [3D, 3A, 3B, 3C]
  - Exp 3D (P34): Infinite-precision finite certification for Exp 2B (even) and Exp 2C (t=0,1,2 even)
  - Exp 3A (P31): Uncapped free-budget 3rd-order survival (d=3) & degree-drop control (d=2, C=0)
  - Exp 3B (P32): Exact critical-point switch at t_c(q) = 3q/(3q-1) for b=4,6,8,10
  - Exp 3C (P33): 4-player 2-action 4th-order expansion (-1/81) at b=2,4,6,8
AST assert count: 0 (no assert statements).
"""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.run_cycle1 import audit_boundary_zero, build_common_scale_tensors
from src.cycle1_solver import solve_3rd_order_expansion
from src.exact_certifier import certify_even_phase_branch
from src.exact_convex_solver import solve_convex_global
from src.exact_convex_solver_4p import audit_boundary_zero_4p, solve_convex_global_4p
from src.game_families import eval_delta


def _fstr(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


def _qh_list(
    all_k: list[list[int]],
    q: int,
    p_star: tuple[Fraction, ...],
    limit: int = 64,
) -> list[list[str]]:
    dim = len(p_star)
    return [
        [_fstr(Fraction(k[i]) - q * p_star[i]) for i in range(dim)]
        for k in all_k[:limit]
    ]


def _classify_2c_branch(qh_rows: list[list[str]]) -> str:
    branch_a = ["-1/3", "2/3", "-1/3"]
    branch_b = ["-1/3", "5/3", "-1/3"]
    has_a = branch_a in qh_rows
    has_b = branch_b in qh_rows
    has_other = any(row not in (branch_a, branch_b) for row in qh_rows)
    if has_other:
        return "Other"
    if has_a and has_b:
        return "Tie A/B"
    if has_a:
        return "Branch A"
    if has_b:
        return "Branch B"
    return "Other"


def _eval_point_regret_3p(
    tensors: list[list[list[list[Fraction]]]],
    x: tuple[Fraction, Fraction, Fraction],
) -> Fraction:
    return max(
        max(
            Fraction(0),
            (Fraction(1) - x[i]) * eval_delta(tensors[i], i, x),
            -x[i] * eval_delta(tensors[i], i, x),
        )
        for i in range(3)
    )


def _make_2b_tensors(p_star: tuple[Fraction, Fraction, Fraction]) -> list[list[list[list[Fraction]]]]:
    return build_common_scale_tensors([
        lambda x1, x2: (x1 - p_star[1]) * (Fraction(1) + (x2 - p_star[2])),
        lambda x0, x2: Fraction(3, 4) * (x2 - p_star[2]),
        lambda x0, x1: Fraction(-2, 5) * (x0 - p_star[0]),
    ])


def _make_2c_tensors(t_val: Fraction) -> list[list[list[list[Fraction]]]]:
    p = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
    return build_common_scale_tensors([
        lambda x1, x2: -(x1 - p[1]) - Fraction(3) * (x2 - p[2]) + t_val * (x1 - p[1]) * (x2 - p[2]),
        lambda x0, x2: x2 - p[2],
        lambda x0, x1: x0 - p[0],
    ])


def run_cycle3() -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent

    # =========================================================================
    # Pre-registered Manifest (data/cycle3_manifest.json)
    # =========================================================================
    manifest = {
        "cycle": "Cycle 3 (PURE DISCOVERY)",
        "execution_order": ["3D", "3A", "3B", "3C"],
        "predictions": {
            "P31": "Exp 3A: Uncapped free-budget B=3m (m=4,6,8) for Exp 2B yields R_{3m}^* = u/9 - 4u^2/27 + u^3/27 (u=2^-m) with exact 0/1 residual (3rd-order 1/27 survives); d=2 control (p3=1/2, B=2m+1) locks b3=1 and drops 3rd-order coeff to 0/1.",
            "P32": "Exp 3B: Near critical point t_c(q)=3q/(3q-1) with t_k = t_c(q) + k/(2(3q-1)) at b=4,6,8,10, k=-1 gives unique Branch B, k=0 gives exact A/B tie, k=+1 gives unique Branch A.",
            "P33": "Exp 3C: 4-player game F=(h2(1+h3)(1+h4), 3/4 h3, 3/4 h4, -2/5 h1) at p=(1/3)^4 matches R_b = u/9 - 5u^2/27 + 7u^3/81 - u^4/81 (4th-order -1/81) with exact 0/1 residual for even b >= 4.",
            "P34": "Exp 3D: Exact Fraction interval B&B + finite candidate localization + difference-polynomial root isolation certifies unique optimal branch for all infinitely many even b >= b0 on Exp 2B and Exp 2C (t=0,1,2).",
        },
    }
    (root / "data" / "cycle3_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    p_third = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))

    # =========================================================================
    # Exp 3D (Priority 1, P34): Infinite-Precision Finite Certification
    # =========================================================================
    t_3d_start = time.perf_counter()
    t_2b = _make_2b_tensors(p_third)
    aud_2b = audit_boundary_zero(t_2b, p_third)
    if aud_2b["total"] != 0:
        raise ValueError(f"Boundary NE in Exp 2B: {aud_2b}")

    exp3d_certs: list[dict[str, Any]] = []
    cert_specs = [
        ("Exp2B_even", t_2b, (Fraction(-1, 3), Fraction(-1, 3), Fraction(-1, 3)), Fraction(1, 16), 2500),
        ("Exp2C_t0_even", _make_2c_tensors(Fraction(0)), (Fraction(-1, 3), Fraction(5, 3), Fraction(-1, 3)), Fraction(1, 32), 4000),
        ("Exp2C_t1_even", _make_2c_tensors(Fraction(1)), (Fraction(-1, 3), Fraction(5, 3), Fraction(-1, 3)), Fraction(1, 32), 4000),
        ("Exp2C_t2_even", _make_2c_tensors(Fraction(2)), (Fraction(-1, 3), Fraction(2, 3), Fraction(-1, 3)), Fraction(1, 32), 4000),
    ]
    for name, tens, z_star, r0_val, m_splits in cert_specs:
        aud = audit_boundary_zero(tens, p_third)
        if aud["total"] != 0:
            raise ValueError(f"Boundary NE in {name}: {aud}")
        cert = certify_even_phase_branch(
            tens, p_third, z_star, r0=r0_val, max_splits=m_splits, max_verify_b=12
        )
        exp3d_certs.append({
            "name": name,
            "boundary_audit": aud,
            "certificate": cert,
        })
    t_3d_elapsed = round(time.perf_counter() - t_3d_start, 3)

    # =========================================================================
    # Exp 3A (Priority 2, P31): Free-Budget 3rd-Order Survival & d=2 Degree Drop
    # =========================================================================
    t_3a_start = time.perf_counter()
    exp3a_part1 = []
    for m_val in [4, 6, 8]:
        B = 3 * m_val
        best_r: Fraction | None = None
        opt_allocs: list[list[int]] = []
        best_res: dict[str, Any] | None = None
        for b0 in range(B + 1):
            for b1 in range(B - b0 + 1):
                b2 = B - b0 - b1
                res = solve_convex_global(t_2b, (b0, b1, b2), max_ties_save=64)
                rf = Fraction(res["R_glob"]["frac"])
                if best_r is None or rf < best_r:
                    best_r = rf
                    opt_allocs = [[b0, b1, b2]]
                    best_res = res
                elif rf == best_r:
                    opt_allocs.append([b0, b1, b2])
        if best_r is None:
            best_r = Fraction(0)
        u = Fraction(1, 1 << m_val)
        r_pred = u / 9 - Fraction(4, 27) * (u ** 2) + Fraction(1, 27) * (u ** 3)
        diff = best_r - r_pred
        exp3a_part1.append({
            "m": m_val,
            "B": B,
            "u": _fstr(u),
            "R_B_star": _fstr(best_r),
            "R_pred": _fstr(r_pred),
            "diff": _fstr(diff),
            "exact_zero": diff == Fraction(0),
            "optimal_allocations": opt_allocs[:64],
            "num_opt_allocs": len(opt_allocs),
            "first_opt_num_ties": best_res["num_ties"] if best_res else 0,
            "first_opt_all_argmin_k": best_res["all_argmin_k"] if best_res else [],
            "first_opt_active_players": best_res["active_players"] if best_res else [],
        })

    # Part 2: d=2 control (p3 = 1/2)
    p_d2 = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 2))
    t_2b_d2 = _make_2b_tensors(p_d2)
    aud_d2 = audit_boundary_zero(t_2b_d2, p_d2)
    if aud_d2["total"] != 0:
        raise ValueError(f"Boundary NE in Exp 3A d=2 control: {aud_d2}")

    exp3a_part2_rows = []
    d2_r_by_m: dict[int, Fraction] = {}
    for m_val in [4, 6, 8]:
        B = 2 * m_val + 1
        best_r = None
        opt_allocs = []
        best_res = None
        for b0 in range(B + 1):
            for b1 in range(B - b0 + 1):
                b2 = B - b0 - b1
                res = solve_convex_global(t_2b_d2, (b0, b1, b2), max_ties_save=64)
                rf = Fraction(res["R_glob"]["frac"])
                if best_r is None or rf < best_r:
                    best_r = rf
                    opt_allocs = [[b0, b1, b2]]
                    best_res = res
                elif rf == best_r:
                    opt_allocs.append([b0, b1, b2])
        if best_r is None:
            best_r = Fraction(0)
        d2_r_by_m[m_val] = best_r
        b3_all_ge1 = all(a[2] >= 1 for a in opt_allocs)
        has_b3_eq1 = any(a[2] == 1 for a in opt_allocs)
        exp3a_part2_rows.append({
            "m": m_val,
            "B": B,
            "R_B_star": _fstr(best_r),
            "optimal_allocations": opt_allocs[:64],
            "num_opt_allocs": len(opt_allocs),
            "has_b3_eq_1": has_b3_eq1,
            "all_b3_ge_1": b3_all_ge1,
            "first_opt_num_ties": best_res["num_ties"] if best_res else 0,
            "first_opt_all_argmin_k": best_res["all_argmin_k"] if best_res else [],
            "first_opt_active_players": best_res["active_players"] if best_res else [],
        })

    a_d2, b_d2, c_d2 = solve_3rd_order_expansion(
        (16, 64, 256), (d2_r_by_m[4], d2_r_by_m[6], d2_r_by_m[8])
    )
    t_3a_elapsed = round(time.perf_counter() - t_3a_start, 3)

    # =========================================================================
    # Exp 3B (Priority 3, P32): Critical-Point Switch at t_c(q) = 3q/(3q-1)
    # =========================================================================
    t_3b_start = time.perf_counter()
    exp3b_rows = []
    for b in [4, 6, 8, 10]:
        q = 1 << b
        t_c = Fraction(3 * q, 3 * q - 1)
        for k_val in [-1, 0, 1]:
            t_param = t_c + Fraction(k_val, 2 * (3 * q - 1))
            t_tens = _make_2c_tensors(t_param)
            aud = audit_boundary_zero(t_tens, p_third)
            if aud["total"] != 0:
                raise ValueError(f"Boundary NE in Exp 3B b={b}, k={k_val}: {aud}")
            res = solve_convex_global(t_tens, (b, b, b), max_ties_save=64)
            qh_rows = _qh_list(res["all_argmin_k"], q, p_third)
            branch = _classify_2c_branch(qh_rows)

            # Direct exact R_A and R_B at x_A = p* + (-1/3, 2/3, -1/3)/q, x_B = p* + (-1/3, 5/3, -1/3)/q
            x_a = (
                p_third[0] + Fraction(-1, 3 * q),
                p_third[1] + Fraction(2, 3 * q),
                p_third[2] + Fraction(-1, 3 * q),
            )
            x_b = (
                p_third[0] + Fraction(-1, 3 * q),
                p_third[1] + Fraction(5, 3 * q),
                p_third[2] + Fraction(-1, 3 * q),
            )
            r_a = _eval_point_regret_3p(t_tens, x_a)
            r_b = _eval_point_regret_3p(t_tens, x_b)
            exp3b_rows.append({
                "b": b,
                "q": q,
                "k": k_val,
                "t_param": _fstr(t_param),
                "boundary_ne": aud["total"],
                "R_glob": res["R_glob"],
                "R_A": _fstr(r_a),
                "R_B": _fstr(r_b),
                "R_A_minus_R_B": _fstr(r_a - r_b),
                "winner_branch": branch,
                "third_branch_intrusion": branch == "Other",
                "num_ties": res["num_ties"],
                "all_argmin_k": res["all_argmin_k"],
                "qh": qh_rows,
                "active_players": res["active_players"],
            })
    t_3b_elapsed = round(time.perf_counter() - t_3b_start, 3)

    # =========================================================================
    # Exp 3C (Priority 4, P33): 4-Player 4th-Order Expansion (-1/81)
    # =========================================================================
    t_3c_start = time.perf_counter()
    p_4p = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
    fns_4p = [
        lambda x1, x2, x3: (x1 - p_4p[1]) * (Fraction(1) + (x2 - p_4p[2])) * (Fraction(1) + (x3 - p_4p[3])),
        lambda x0, x2, x3: Fraction(3, 4) * (x2 - p_4p[2]),
        lambda x0, x1, x3: Fraction(3, 4) * (x3 - p_4p[3]),
        lambda x0, x1, x2: Fraction(-2, 5) * (x0 - p_4p[0]),
    ]
    aud_4p = audit_boundary_zero_4p(fns_4p, p_4p, max_splits_per_facet=1000)
    if aud_4p["total_boundary_ne"] != 0:
        raise ValueError(f"Boundary NE in Exp 3C 4-player game: {aud_4p}")

    exp3c_rows = []
    for b in [2, 4, 6, 8]:
        q = 1 << b
        u = Fraction(1, q)
        res = solve_convex_global_4p(fns_4p, (b, b, b, b), max_ties_save=64)
        r_g = Fraction(res["R_glob"]["frac"])
        r_pred = (u / 9) * (Fraction(1) - u) * ((Fraction(1) - u / 3) ** 2)
        diff = r_g - r_pred
        exp3c_rows.append({
            "b": b,
            "q": q,
            "R_glob": res["R_glob"],
            "R_pred": _fstr(r_pred),
            "diff": _fstr(diff),
            "exact_zero": diff == Fraction(0),
            "num_ties": res["num_ties"],
            "all_argmin_k": res["all_argmin_k"],
            "qh": _qh_list(res["all_argmin_k"], q, p_4p),
            "active_players": res["active_players"],
        })
    t_3c_elapsed = round(time.perf_counter() - t_3c_start, 3)

    elapsed = round(time.perf_counter() - t0, 3)

    results = {
        "cycle": "Cycle 3 (PURE DISCOVERY)",
        "elapsed_seconds": elapsed,
        "stage_timings": {
            "3D": t_3d_elapsed,
            "3A": t_3a_elapsed,
            "3B": t_3b_elapsed,
            "3C": t_3c_elapsed,
        },
        "exp3d": exp3d_certs,
        "exp3a": {
            "part1_d3": exp3a_part1,
            "part2_d2_control": {
                "p_star": [_fstr(v) for v in p_d2],
                "boundary_audit": aud_d2,
                "rows": exp3a_part2_rows,
                "expansion_fit_4_6_8": {
                    "A": _fstr(a_d2),
                    "B": _fstr(b_d2),
                    "C": _fstr(c_d2),
                    "C_is_exact_zero": c_d2 == Fraction(0),
                },
            },
        },
        "exp3b": exp3b_rows,
        "exp3c": {
            "boundary_audit_4p": aud_4p,
            "even_b": exp3c_rows,
        },
    }

    (root / "results" / "cycle3_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # =========================================================================
    # Markdown Report (results/cycle3_report.md)
    # =========================================================================
    rep: list[str] = [
        "# Cycle 3 (PURE DISCOVERY) Report",
        "",
        f"- Total elapsed time: {elapsed} s (`3D`: {t_3d_elapsed}s, `3A`: {t_3a_elapsed}s, `3B`: {t_3b_elapsed}s, `3C`: {t_3c_elapsed}s)",
        "",
        "## Exp 3D (`P34`): Infinite-Precision Finite Certification",
        "",
        "| Game | z* | P_{z*}(u) coeffs | r0 | delta_out | q_loc | |C_M| | u_crit | Certified b0 | Certified? |",
        "|---|---|---|---|---|---:|---:|---|---:|:---:|",
    ]
    for item in exp3d_certs:
        c = item["certificate"]
        s1 = c["stage1_outer"]
        s2 = c["stage2_localization"]
        s3 = c["stage3_root_isolation"]
        rep.append(
            f"| {item['name']} | `{c['z_star']}` | `{c['P_zstar_coeffs']}` | `{s1['r0']}` | `{s1['delta_out']}` ({s1['delta_out_float']}) | {s2['q_loc']} | {s2['num_candidates_C_M']} | `{s3['u_crit']}` | **{s3['certified_b0']}** | {c['infinite_precision_certified']} |"
        )

    rep.extend([
        "",
        "## Exp 3A (`P31`): Free-Budget 3rd-Order Survival (`d=3`) & Degree-Drop Control (`d=2`)",
        "",
        "### Part 1: `d=3`, Uncapped `B = 3m` (`m = 4, 6, 8`)",
        "",
        "| m | B | R_B* | R_pred | diff | exact_zero | optimal_allocations | active |",
        "|---:|---:|---|---|---|:---:|---|---|",
    ])
    for r in exp3a_part1:
        rep.append(
            f"| {r['m']} | {r['B']} | `{r['R_B_star']}` | `{r['R_pred']}` | `{r['diff']}` | {r['exact_zero']} | `{r['optimal_allocations']}` | {r['first_opt_active_players']} |"
        )

    rep.extend([
        "",
        f"### Part 2: `d=2` Control (`p3=1/2`, boundary NE = `{aud_d2['total']}`)",
        "",
        "| m | B=2m+1 | R_B* | optimal_allocations | has b3=1 | active |",
        "|---:|---:|---|---|:---:|---|",
    ])
    for r in exp3a_part2_rows:
        rep.append(
            f"| {r['m']} | {r['B']} | `{r['R_B_star']}` | `{r['optimal_allocations']}` | {r['has_b3_eq_1']} | {r['first_opt_active_players']} |"
        )
    rep.append(
        f"\n- Exact `(m=4,6,8)` 3rd-order fit for `d=2`: `A = {_fstr(a_d2)}`, `B = {_fstr(b_d2)}`, **`C = {_fstr(c_d2)}`** (`C == 0`: **{c_d2 == Fraction(0)}**)."
    )

    rep.extend([
        "",
        "## Exp 3B (`P32`): Critical-Point Switch at `t_c(q) = 3q/(3q-1)`",
        "",
        "| b | k | t_param | bdry NE | winner_branch | num_ties | R_A - R_B | qh | active |",
        "|---:|---:|---|---:|---|---:|---|---|---|",
    ])
    for r in exp3b_rows:
        rep.append(
            f"| {r['b']} | {r['k']:+d} | `{r['t_param']}` | {r['boundary_ne']} | **{r['winner_branch']}** | {r['num_ties']} | `{r['R_A_minus_R_B']}` | `{r['qh']}` | {r['active_players']} |"
        )

    rep.extend([
        "",
        "## Exp 3C (`P33`): 4-Player 4th-Order Expansion (`-1/81`)",
        f"- 4-player boundary NE audit (16 vertices + all 8 3D facets): `{aud_4p}`",
        "",
        "| b | q | R_glob | R_pred | diff | exact_zero | num_ties | active | qh (first) |",
        "|---:|---:|---|---|---|:---:|---:|---|---|",
    ])
    for r in exp3c_rows:
        rep.append(
            f"| {r['b']} | {r['q']} | `{r['R_glob']['frac']}` | `{r['R_pred']}` | `{r['diff']}` | {r['exact_zero']} | {r['num_ties']} | {r['active_players']} | `{r['qh'][0]}` |"
        )

    (root / "results" / "cycle3_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    r = run_cycle3()
    print(f"Cycle 3 complete in {r['elapsed_seconds']}s ({r['stage_timings']}).")
    print("Exp 3D certs:", [(x["name"], x["certificate"]["stage3_root_isolation"]["certified_b0"], x["certificate"]["infinite_precision_certified"]) for x in r["exp3d"]])
    print("Exp 3A part1 exact_zero:", [x["exact_zero"] for x in r["exp3a"]["part1_d3"]], "part2 C:", r["exp3a"]["part2_d2_control"]["expansion_fit_4_6_8"]["C"])
    print("Exp 3B branches:", [(x["b"], x["k"], x["winner_branch"], x["num_ties"]) for x in r["exp3b"]])
    print("Exp 3C exact_zero:", [(x["b"], x["exact_zero"], x["diff"]) for x in r["exp3c"]["even_b"]])
