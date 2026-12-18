"""
Cycle 2 (PURE DISCOVERY):
  Priority order: [2B, 2C, 2D, 2A]
  - Exp 2B: Direct verification of non-zero 3rd-order term 1/27 at b=2,4,6,8,10 (and odd b=3,5,7,9)
  - Exp 2C: Quadratic branch switch from common linear 2/(9q) for t in {0,1,2}
  - Exp 2D: Uncapped budget B=3..24 periodicity, 1/4 ratio, and Pair 1 Bit Tax (B=6..18)
  - Exp 2A: Pair 1 6-phase exact verification at b=2..10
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
from src.cycle1_solver import compute_asymmetric_lattice_distance, solve_3rd_order_expansion
from src.exact_convex_solver import solve_convex_global
from src.game_families import make_linear_delta_fns


def _fstr(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


def _qh_list(
    all_k: list[list[int]],
    q: int,
    p_star: tuple[Fraction, Fraction, Fraction],
    limit: int = 64,
) -> list[list[str]]:
    return [
        [_fstr(Fraction(k[i]) - q * p_star[i]) for i in range(3)]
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


def run_cycle2() -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent

    manifest = {
        "cycle": "Cycle 2 (PURE DISCOVERY)",
        "execution_order": ["2B", "2C", "2D", "2A"],
        "predictions": {
            "P21": "Pair 1 R_b(F+)/R_b(F-) converges to / matches theoretical 6-phase table {0:1, 1:57/28, 2:207/112, 3:1, 4:28/57, 5:112/207} for b=2..10.",
            "P22": "Exp 2B even phase b=2,4,6,8,10 matches 1/(9q) - 4/(27q^2) + 1/(27q^3) with exact Fraction(0, 1) residual for >=3 consecutive phase iterates.",
            "P23": "Exp 2C quadratic term t in {0,1,2} switches optimal branch between A (-1/3,2/3,-1/3) and B (-1/3,5/3,-1/3) and q^2*(R_b - 2/(9q)) approaches (3-4t)/27 vs (-6+5t)/27.",
            "P24": "Exp 2D uncapped budget B=3..24 exhibits R_{B+2d}^*/R_B^* -> 1/4, periodic allocation deviations (b_i^* - m), constant 2^m R_B^* per phase sigma=(m mod 2, r), and Pair 1 Bit Tax.",
        },
    }
    (root / "data" / "cycle2_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # =========================================================================
    # Exp 2B: Non-zero 3rd-order term 1/27
    # =========================================================================
    p_third = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))

    def d0_2b(x1: Fraction, x2: Fraction) -> Fraction:
        h2 = x1 - p_third[1]
        h3 = x2 - p_third[2]
        return h2 * (Fraction(1) + h3)

    def d1_2b(x0: Fraction, x2: Fraction) -> Fraction:
        return Fraction(3, 4) * (x2 - p_third[2])

    def d2_2b(x0: Fraction, x1: Fraction) -> Fraction:
        return Fraction(-2, 5) * (x0 - p_third[0])

    t_2b = build_common_scale_tensors([d0_2b, d1_2b, d2_2b])
    aud_2b = audit_boundary_zero(t_2b, p_third)
    if aud_2b["total"] != 0:
        raise ValueError(f"Boundary NE in Exp 2B: {aud_2b}")

    exp2b_even = []
    for b in [2, 4, 6, 8, 10]:
        q = 1 << b
        res = solve_convex_global(t_2b, (b, b, b), max_ties_save=64)
        r_g = Fraction(res["R_glob"]["frac"])
        r_pred = Fraction(1, 9 * q) - Fraction(4, 27 * q * q) + Fraction(1, 27 * q * q * q)
        diff = r_g - r_pred
        exp2b_even.append({
            "b": b,
            "q": q,
            "R_glob": res["R_glob"],
            "R_pred": _fstr(r_pred),
            "diff": _fstr(diff),
            "exact_zero": diff == Fraction(0),
            "num_ties": res["num_ties"],
            "all_argmin_k": res["all_argmin_k"],
            "qh": _qh_list(res["all_argmin_k"], q, p_third),
            "active_players": res["active_players"],
        })

    exp2b_odd = []
    odd_r: dict[int, Fraction] = {}
    for b in [3, 5, 7, 9]:
        q = 1 << b
        res = solve_convex_global(t_2b, (b, b, b), max_ties_save=64)
        rf = Fraction(res["R_glob"]["frac"])
        odd_r[b] = rf
        exp2b_odd.append({
            "b": b,
            "q": q,
            "R_glob": res["R_glob"],
            "num_ties": res["num_ties"],
            "all_argmin_k": res["all_argmin_k"],
            "qh": _qh_list(res["all_argmin_k"], q, p_third),
            "active_players": res["active_players"],
        })

    a_odd_357, b_odd_357, c_odd_357 = solve_3rd_order_expansion(
        (8, 32, 128), (odd_r[3], odd_r[5], odd_r[7])
    )
    q9 = 512
    pred_9 = a_odd_357 / q9 + b_odd_357 / (q9 * q9) + c_odd_357 / (q9 * q9 * q9)
    err_9 = pred_9 - odd_r[9]

    a_odd_579, b_odd_579, c_odd_579 = solve_3rd_order_expansion(
        (32, 128, 512), (odd_r[5], odd_r[7], odd_r[9])
    )

    # =========================================================================
    # Exp 2C: Quadratic branch switch
    # =========================================================================
    exp2c_results = []
    for t_val in [0, 1, 2]:
        def mk_d0_2c(tv: int):
            def _fn(x1: Fraction, x2: Fraction) -> Fraction:
                h2 = x1 - p_third[1]
                h3 = x2 - p_third[2]
                return -h2 - Fraction(3) * h3 + Fraction(tv) * h2 * h3
            return _fn

        def d1_2c(x0: Fraction, x2: Fraction) -> Fraction:
            return x2 - p_third[2]

        def d2_2c(x0: Fraction, x1: Fraction) -> Fraction:
            return x0 - p_third[0]

        t_2c = build_common_scale_tensors([mk_d0_2c(t_val), d1_2c, d2_2c])
        aud_2c = audit_boundary_zero(t_2c, p_third)

        theo_a = Fraction(3 - 4 * t_val, 27)
        theo_b = Fraction(-6 + 5 * t_val, 27)

        even_rows = []
        for b in [2, 4, 6, 8]:
            q = 1 << b
            res = solve_convex_global(t_2c, (b, b, b), max_ties_save=64)
            rf = Fraction(res["R_glob"]["frac"])
            q2_diff = (q * q) * (rf - Fraction(2, 9 * q))
            qh_rows = _qh_list(res["all_argmin_k"], q, p_third)
            even_rows.append({
                "b": b,
                "q": q,
                "R_glob": res["R_glob"],
                "num_ties": res["num_ties"],
                "all_argmin_k": res["all_argmin_k"],
                "active_players": res["active_players"],
                "qh": qh_rows,
                "branch": _classify_2c_branch(qh_rows),
                "q2_delta_from_2_9q": _fstr(q2_diff),
                "q2_delta_float": round(float(q2_diff), 8),
                "diff_vs_theo_A": _fstr(q2_diff - theo_a),
                "diff_vs_theo_B": _fstr(q2_diff - theo_b),
            })

        odd_rows = []
        for b in [3, 5, 7]:
            q = 1 << b
            res = solve_convex_global(t_2c, (b, b, b), max_ties_save=64)
            odd_rows.append({
                "b": b,
                "q": q,
                "R_glob": res["R_glob"],
                "num_ties": res["num_ties"],
                "all_argmin_k": res["all_argmin_k"],
                "qh": _qh_list(res["all_argmin_k"], q, p_third),
                "active_players": res["active_players"],
            })

        exp2c_results.append({
            "t": t_val,
            "boundary_audit": aud_2c,
            "theo_branch_A_q2": _fstr(theo_a),
            "theo_branch_B_q2": _fstr(theo_b),
            "even_b": even_rows,
            "odd_b": odd_rows,
        })

    # =========================================================================
    # Exp 2D: Uncapped budget B=3..24 (d=1,2,3) + Pair 1 Bit Tax (B=6..18)
    # =========================================================================
    j_base = [
        [Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(-1), Fraction(0), Fraction(0)],
    ]
    exp2d_part1 = []
    for d_dim, p_star in [
        (1, (Fraction(1, 3), Fraction(1, 2), Fraction(1, 2))),
        (2, (Fraction(1, 3), Fraction(1, 3), Fraction(1, 2))),
        (3, (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))),
    ]:
        t_2d = build_common_scale_tensors(make_linear_delta_fns(p_star, j_base))
        aud_2d = audit_boundary_zero(t_2d, p_star)
        if aud_2d["total"] != 0:
            raise ValueError(f"Boundary NE in Exp 2D d={d_dim}: {aud_2d}")

        r_by_B: dict[int, Fraction] = {}
        b_rows = []
        c_const = 3 - d_dim
        for B in range(3, 25):
            best_r: Fraction | None = None
            opt_allocs: list[list[int]] = []
            best_res_first: dict[str, Any] | None = None
            # Truly uncapped: all b0, b1, b2 >= 0 with b0 + b1 + b2 == B
            for b0 in range(B + 1):
                for b1 in range(B - b0 + 1):
                    b2 = B - b0 - b1
                    res = solve_convex_global(t_2d, (b0, b1, b2), max_ties_save=64)
                    rf = Fraction(res["R_glob"]["frac"])
                    if best_r is None or rf < best_r:
                        best_r = rf
                        opt_allocs = [[b0, b1, b2]]
                        best_res_first = res
                    elif rf == best_r:
                        opt_allocs.append([b0, b1, b2])

            if best_r is None:
                best_r = Fraction(0)
            r_by_B[B] = best_r

            m_val = (B - c_const) // d_dim
            r_rem = (B - c_const) % d_dim
            sigma = [m_val % 2, r_rem]
            alloc_devs = [[a[i] - m_val for i in range(d_dim)] + a[d_dim:] for a in opt_allocs[:64]]
            scaled_2m = (Fraction(1 << m_val) * best_r) if m_val >= 0 else (best_r / Fraction(1 << (-m_val)))

            ratio_frac: Fraction | None = None
            if (B - 2 * d_dim) in r_by_B and r_by_B[B - 2 * d_dim] > 0:
                ratio_frac = best_r / r_by_B[B - 2 * d_dim]

            b_rows.append({
                "B": B,
                "m": m_val,
                "r": r_rem,
                "sigma": sigma,
                "R_B_star": _fstr(best_r),
                "R_B_star_float": round(float(best_r), 12),
                "scaled_2m_R": _fstr(scaled_2m),
                "scaled_2m_R_float": round(float(scaled_2m), 10),
                "optimal_allocations": opt_allocs[:64],
                "num_opt_allocs": len(opt_allocs),
                "alloc_devs_non_dyadic_and_tail": alloc_devs[:16],
                "first_opt_num_ties": best_res_first["num_ties"] if best_res_first else 0,
                "first_opt_all_argmin_k": best_res_first["all_argmin_k"] if best_res_first else [],
                "first_opt_active_players": best_res_first["active_players"] if best_res_first else [],
                "ratio_B_over_B_minus_2d_frac": _fstr(ratio_frac) if ratio_frac is not None else None,
                "ratio_B_over_B_minus_2d_float": round(float(ratio_frac), 10) if ratio_frac is not None else None,
            })

        # Add forward ratio R_{B+2d}^* / R_B^*
        for row in b_rows:
            B = row["B"]
            if (B + 2 * d_dim) in r_by_B and r_by_B[B] > 0:
                fwd = r_by_B[B + 2 * d_dim] / r_by_B[B]
                row["ratio_B_plus_2d_over_B_frac"] = _fstr(fwd)
                row["ratio_B_plus_2d_over_B_float"] = round(float(fwd), 10)
            else:
                row["ratio_B_plus_2d_over_B_frac"] = None
                row["ratio_B_plus_2d_over_B_float"] = None

        exp2d_part1.append({
            "d": d_dim,
            "C": c_const,
            "p_star": [_fstr(v) for v in p_star],
            "boundary_audit": aud_2d,
            "rows": b_rows,
        })

    # Part 2: Pair 1 Bit Tax (B=6..18, truly uncapped b_i >= 0)
    p_pair1 = (Fraction(3, 7), Fraction(3, 7), Fraction(4, 9))
    j_p1_plus = [
        [Fraction(0), Fraction(1), Fraction(3, 4)],
        [Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(-1), Fraction(0), Fraction(0)],
    ]
    j_p1_minus = [
        [Fraction(0), Fraction(1), Fraction(-3, 4)],
        [Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(-1), Fraction(0), Fraction(0)],
    ]
    t_p1_plus = build_common_scale_tensors(make_linear_delta_fns(p_pair1, j_p1_plus))
    t_p1_minus = build_common_scale_tensors(make_linear_delta_fns(p_pair1, j_p1_minus))
    aud_p1_plus = audit_boundary_zero(t_p1_plus, p_pair1)
    aud_p1_minus = audit_boundary_zero(t_p1_minus, p_pair1)
    if aud_p1_plus["total"] != 0 or aud_p1_minus["total"] != 0:
        raise ValueError(f"Boundary NE in Pair 1: plus={aud_p1_plus}, minus={aud_p1_minus}")

    exp2d_part2 = []
    for B in range(6, 19):
        best_p: Fraction | None = None
        best_m: Fraction | None = None
        allocs_p: list[list[int]] = []
        allocs_m: list[list[int]] = []
        for b0 in range(B + 1):
            for b1 in range(B - b0 + 1):
                b2 = B - b0 - b1
                rp = Fraction(solve_convex_global(t_p1_plus, (b0, b1, b2), max_ties_save=64)["R_glob"]["frac"])
                rm = Fraction(solve_convex_global(t_p1_minus, (b0, b1, b2), max_ties_save=64)["R_glob"]["frac"])
                if best_p is None or rp < best_p:
                    best_p = rp
                    allocs_p = [[b0, b1, b2]]
                elif rp == best_p:
                    allocs_p.append([b0, b1, b2])
                if best_m is None or rm < best_m:
                    best_m = rm
                    allocs_m = [[b0, b1, b2]]
                elif rm == best_m:
                    allocs_m.append([b0, b1, b2])
        ratio_pm = (best_p / best_m) if (best_p is not None and best_m is not None and best_m > 0) else None
        exp2d_part2.append({
            "B": B,
            "R_plus": _fstr(best_p) if best_p is not None else "0/1",
            "R_minus": _fstr(best_m) if best_m is not None else "0/1",
            "opt_allocs_plus": allocs_p[:16],
            "opt_allocs_minus": allocs_m[:16],
            "bit_tax_ratio_frac": _fstr(ratio_pm) if ratio_pm is not None else None,
            "bit_tax_ratio_float": round(float(ratio_pm), 8) if ratio_pm is not None else None,
        })

    # =========================================================================
    # Exp 2A: Pair 1 6-phase verification (b=2..10)
    # =========================================================================
    theo_table = {
        0: Fraction(1),
        1: Fraction(57, 28),
        2: Fraction(207, 112),
        3: Fraction(1),
        4: Fraction(28, 57),
        5: Fraction(112, 207),
    }
    exp2a_rows = []
    for b in range(2, 11):
        q = 1 << b
        rp = solve_convex_global(t_p1_plus, (b, b, b), max_ties_save=64)
        rm = solve_convex_global(t_p1_minus, (b, b, b), max_ties_save=64)
        lp = compute_asymmetric_lattice_distance(j_p1_plus, p_pair1, q, z_radius=6)
        lm = compute_asymmetric_lattice_distance(j_p1_minus, p_pair1, q, z_radius=6)
        rp_f = Fraction(rp["R_glob"]["frac"])
        rm_f = Fraction(rm["R_glob"]["frac"])
        lp_f = Fraction(lp["L_q"]["frac"])
        lm_f = Fraction(lm["L_q"]["frac"])
        ratio_f = rp_f / rm_f
        s = b % 6
        theo = theo_table[s]
        qr_minus_lq_p = q * rp_f - lp_f
        qr_minus_lq_m = q * rm_f - lm_f
        exp2a_rows.append({
            "b": b,
            "q": q,
            "s_mod_6": s,
            "R_plus": rp["R_glob"],
            "R_minus": rm["R_glob"],
            "L_q_plus": _fstr(lp_f),
            "L_q_minus": _fstr(lm_f),
            "ratio_frac": _fstr(ratio_f),
            "ratio_float": round(float(ratio_f), 8),
            "theo_ratio": _fstr(theo),
            "theo_float": round(float(theo), 8),
            "ratio_diff_frac": _fstr(ratio_f - theo),
            "ratio_diff_float": round(float(ratio_f - theo), 8),
            "exact_match": ratio_f == theo,
            "qR_minus_Lq_plus_frac": _fstr(qr_minus_lq_p),
            "qR_minus_Lq_plus_float": round(float(qr_minus_lq_p), 8),
            "qR_minus_Lq_minus_frac": _fstr(qr_minus_lq_m),
            "qR_minus_Lq_minus_float": round(float(qr_minus_lq_m), 8),
            "num_ties_plus": rp["num_ties"],
            "num_ties_minus": rm["num_ties"],
            "all_argmin_k_plus": rp["all_argmin_k"],
            "all_argmin_k_minus": rm["all_argmin_k"],
            "qh_plus": _qh_list(rp["all_argmin_k"], q, p_pair1),
            "qh_minus": _qh_list(rm["all_argmin_k"], q, p_pair1),
            "active_plus": rp["active_players"],
            "active_minus": rm["active_players"],
        })

    elapsed = round(time.perf_counter() - t0, 3)

    results = {
        "cycle": "Cycle 2 (PURE DISCOVERY)",
        "elapsed_seconds": elapsed,
        "exp2b": {
            "boundary_audit": aud_2b,
            "even": exp2b_even,
            "odd": exp2b_odd,
            "odd_fit_357": {
                "A": _fstr(a_odd_357),
                "B": _fstr(b_odd_357),
                "C": _fstr(c_odd_357),
                "err_b9": _fstr(err_9),
                "exact_zero_b9": err_9 == Fraction(0),
            },
            "odd_fit_579": {
                "A": _fstr(a_odd_579),
                "B": _fstr(b_odd_579),
                "C": _fstr(c_odd_579),
                "C_nonzero": c_odd_579 != Fraction(0),
            },
        },
        "exp2c": exp2c_results,
        "exp2d": {
            "part1_dimensions": exp2d_part1,
            "part2_pair1_boundary_audit": {"plus": aud_p1_plus, "minus": aud_p1_minus},
            "part2_bit_tax": exp2d_part2,
        },
        "exp2a": exp2a_rows,
    }

    (root / "results" / "cycle2_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # =========================================================================
    # Generate Markdown Report
    # =========================================================================
    rep: list[str] = [
        "# Cycle 2 (PURE DISCOVERY) Report",
        "",
        f"- Elapsed time: {elapsed} s",
        "",
        "## Exp 2B: Direct Verification of Non-Zero 3rd-Order Term `1/27`",
        f"- Boundary NE audit: `{aud_2b}`",
        "",
        "| b | q | R_glob | R_pred | diff | exact_zero | num_ties | active | qh (first) |",
        "|---:|---:|---|---|---|:---:|---:|---|---|",
    ]
    for r in exp2b_even:
        rep.append(
            f"| {r['b']} | {r['q']} | `{r['R_glob']['frac']}` | `{r['R_pred']}` | `{r['diff']}` | {r['exact_zero']} | {r['num_ties']} | {r['active_players']} | `{r['qh'][0]}` |"
        )
    rep.extend([
        "",
        f"- Odd phase `(3,5,7)` fit: `A={_fstr(a_odd_357)}, B={_fstr(b_odd_357)}, C={_fstr(c_odd_357)}`, `err(b=9)={_fstr(err_9)}` (`b=3` is pre-asymptotic).",
        f"- Odd phase `(5,7,9)` fit: `A={_fstr(a_odd_579)}, B={_fstr(b_odd_579)}, C={_fstr(c_odd_579)}` (`C != 0`: {c_odd_579 != Fraction(0)}; note `R_{{2m+1}} = R_{{2m}}` for `b=5,7,9`).",
        "",
        "## Exp 2C: Quadratic Branch Switch (`F_t`, `t in {0,1,2}`)",
        "",
        "| t | boundary_NE | b | R_glob | num_ties | active | branch | qh (first) | q^2(R_b - 2/(9q)) | theo A | theo B |",
        "|---:|---:|---:|---|---:|---|---|---|---|---|---|",
    ])
    for item in exp2c_results:
        for r in item["even_b"]:
            rep.append(
                f"| {item['t']} | {item['boundary_audit']['total']} | {r['b']} | `{r['R_glob']['frac']}` | {r['num_ties']} | {r['active_players']} | {r['branch']} | `{r['qh'][0]}` | `{r['q2_delta_from_2_9q']}` ({r['q2_delta_float']}) | `{item['theo_branch_A_q2']}` | `{item['theo_branch_B_q2']}` |"
            )

    rep.extend([
        "",
        "## Exp 2D Part 1: Uncapped Budget `B = 3..24` (`d = 1, 2, 3`)",
    ])
    for item in exp2d_part1:
        d_dim = item["d"]
        rep.extend([
            "",
            f"### d = {d_dim}, p* = {item['p_star']} (C = {item['C']}, boundary NE = {item['boundary_audit']['total']})",
            "",
            "| B | m | r | sigma | R_B* | 2^m R_B* | R_B*/R_{B-2d}* | opt_allocs (up to 4) | devs (b_i-m) |",
            "|---:|---:|---:|---|---|---|---|---|---|",
        ])
        for row in item["rows"]:
            r_str = (
                f"`{row['ratio_B_over_B_minus_2d_frac']}` ({row['ratio_B_over_B_minus_2d_float']})"
                if row["ratio_B_over_B_minus_2d_frac"] is not None
                else "-"
            )
            rep.append(
                f"| {row['B']} | {row['m']} | {row['r']} | {row['sigma']} | `{row['R_B_star']}` | `{row['scaled_2m_R']}` ({row['scaled_2m_R_float']}) | {r_str} | `{row['optimal_allocations'][:4]}` (n={row['num_opt_allocs']}) | `{row['alloc_devs_non_dyadic_and_tail'][:4]}` |"
            )

    rep.extend([
        "",
        "## Exp 2D Part 2: Pair 1 Uncapped Budget Bit Tax (`B = 6..18`)",
        "",
        "| B | R_B*(F+) | R_B*(F-) | Bit Tax R+/R- | opt_allocs(F+) | opt_allocs(F-) |",
        "|---:|---|---|---|---|---|",
    ])
    for row in exp2d_part2:
        rep.append(
            f"| {row['B']} | `{row['R_plus']}` | `{row['R_minus']}` | `{row['bit_tax_ratio_frac']}` ({row['bit_tax_ratio_float']}) | `{row['opt_allocs_plus'][:3]}` | `{row['opt_allocs_minus'][:3]}` |"
        )

    rep.extend([
        "",
        "## Exp 2A: Pair 1 6-Phase Verification (`b = 2..10`)",
        "",
        "| b | s | R(F+)/R(F-) | theo | diff | qR+-Lq+ | qR--Lq- | active+ | active- | qh+ (first) | qh- (first) |",
        "|---:|---:|---|---|---|---|---|---|---|---|---|",
    ])
    for r in exp2a_rows:
        rep.append(
            f"| {r['b']} | {r['s_mod_6']} | `{r['ratio_frac']}` ({r['ratio_float']}) | `{r['theo_ratio']}` ({r['theo_float']}) | `{r['ratio_diff_frac']}` ({r['ratio_diff_float']}) | `{r['qR_minus_Lq_plus_frac']}` ({r['qR_minus_Lq_plus_float']}) | `{r['qR_minus_Lq_minus_frac']}` ({r['qR_minus_Lq_minus_float']}) | {r['active_plus']} | {r['active_minus']} | `{r['qh_plus'][0]}` | `{r['qh_minus'][0]}` |"
        )

    (root / "results" / "cycle2_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    r = run_cycle2()
    print(f"Cycle 2 complete in {r['elapsed_seconds']}s.")
    print("Exp 2B even exact_zero:", [x["exact_zero"] for x in r["exp2b"]["even"]])
    print("Exp 2B odd (3,5,7) err_b9:", r["exp2b"]["odd_fit_357"]["err_b9"], "odd (5,7,9) C:", r["exp2b"]["odd_fit_579"]["C"])
    print("Exp 2C boundary_ne:", [(x["t"], x["boundary_audit"]["total"]) for x in r["exp2c"]])
    print("Exp 2C b=8 branches:", [(x["t"], x["even_b"][-1]["branch"], x["even_b"][-1]["q2_delta_from_2_9q"]) for x in r["exp2c"]])
    print("Exp 2D d=1,2,3 B=24 ratios:", [(x["d"], x["rows"][-1]["ratio_B_over_B_minus_2d_frac"], x["rows"][-1]["ratio_B_over_B_minus_2d_float"]) for x in r["exp2d"]["part1_dimensions"]])
    print("Exp 2A b=2..10 ratio_diff_float:", [(x["b"], x["s_mod_6"], x["ratio_diff_float"]) for x in r["exp2a"]])
