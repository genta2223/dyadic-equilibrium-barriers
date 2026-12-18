"""
Cycle 4 (PROOF PHASE):
  Priority order: [4A, 4B, 4D, 4C] (with 4D verifying both 4B and 4C certificates)
  - Exp 4A (P41): Arbitrary N >= 3 tightness family (N=3,4,5) -> non-zero N-th order coeff A_N != 0
  - Exp 4B (P42): Uncapped free-budget infinite-tail certifier (Part 1 d=3 exact tie, Part 2 d=2 C=0)
  - Exp 4C (P43): Uniform critical-point certifier for all t in [1, 2] and all even b >= b0
  - Exp 4D (P44): Zero-shared-code independent certificate checker + 5-mutation rejection suite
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
from src.budget_certifier import certify_free_budget_exp3a
from src.independent_verifier import run_mutation_suite, verify_certificate
from src.tightness_family import (
    solve_tightness_global_exact,
    solve_tightness_n5_b6_certified_local,
    tightness_branch_polynomial,
    verify_tightness_structural_properties,
)
from src.uniform_critical_certifier import certify_uniform_critical_t_1_2


def _fstr(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


def _poly_eval_f(coeffs: tuple[Fraction, ...], u: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in reversed(coeffs):
        acc = acc * u + c
    return acc


def _make_2b_tensors(p_star: tuple[Fraction, Fraction, Fraction]) -> list[list[list[list[Fraction]]]]:
    return build_common_scale_tensors([
        lambda x1, x2: (x1 - p_star[1]) * (Fraction(1) + (x2 - p_star[2])),
        lambda x0, x2: Fraction(3, 4) * (x2 - p_star[2]),
        lambda x0, x1: Fraction(-2, 5) * (x0 - p_star[0]),
    ])


def run_cycle4() -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    cert_dir = root / "results" / "certificates"
    cert_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Pre-registered Manifest (data/cycle4_manifest.json)
    # =========================================================================
    manifest = {
        "cycle": "Cycle 4 (PROOF PHASE)",
        "execution_order": ["4A", "4B", "4D", "4C"],
        "predictions": {
            "P41": "Exp 4A: Arbitrary N tightness family F_i = s_i h_{i+1}(1 + (1/2) prod_{j!=i,i+1} h_j) has 0 boundary NE, unique interior NE p=(1/3)^N, |det J|=1, and exact non-zero N-th order coefficient A_N != 0 for N=3,4,5.",
            "P42": "Exp 4B: Uncapped free-budget certifier proves for all even m >= m0 that Part 1 (d=3) has exact polynomial-identity tie [[m-1,m+1,m], [m,m,m]] and Part 2 (d=2) has unique [[m,m,1]] with C=0/1.",
            "P43": "Exp 4C: Uniform 4D outer bound + Sturm endpoint certification excludes all third branches for all t in [1,2] and all even b >= b0, certifying R_A - R_B = (3q - (3q-1)t)/(9q^3).",
            "P44": "Exp 4D: Zero-shared-code independent checker accepts 100% of valid certificates (4B Part 1/2, 4C) and rejects 100% of 5 injected mutations (M1..M5) with 0 false accepts.",
        },
    }
    (root / "data" / "cycle4_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # =========================================================================
    # Exp 4A (Priority 1, P41): Arbitrary N >= 3 Tightness Family (N=3, 4, 5)
    # =========================================================================
    t_4a_start = time.perf_counter()
    exp4a_results: list[dict[str, Any]] = []
    n_b_specs = [
        (3, [2, 4, 6, 8]),
        (4, [2, 4, 6]),
        (5, [2, 4]),
    ]
    for n_p, b_list in n_b_specs:
        struct = verify_tightness_structural_properties(n_p)
        if not struct["unique_interior_ne_and_zero_boundary_ne"]:
            raise ValueError(f"Structural check failed for N={n_p}: {struct}")
        rows = []
        for b in b_list:
            rows.append(solve_tightness_global_exact(n_p, b, max_ties_save=64))
        if n_p == 5:
            rows.append(solve_tightness_n5_b6_certified_local(radius_z=4))

        # Extract asymptotic winning z from largest b and compute exact degree-N polynomial
        z_win = tuple(Fraction(s) for s in rows[-1]["qh"][0])
        win_p, poly_coeffs = tightness_branch_polynomial(n_p, z_win)
        a_n = poly_coeffs[n_p] if len(poly_coeffs) > n_p else Fraction(0)

        # Match every b against poly_coeffs
        for row in rows:
            u = Fraction(1, row["q"])
            r_pred = _poly_eval_f(poly_coeffs, u)
            r_glob = Fraction(row["R_glob"]["frac"])
            diff = r_glob - r_pred
            row["R_pred"] = _fstr(r_pred)
            row["diff"] = _fstr(diff)
            row["exact_zero"] = diff == Fraction(0)

        exp4a_results.append({
            "N": n_p,
            "structural_audit": struct,
            "asymptotic_z_win": [_fstr(v) for v in z_win],
            "winning_player": win_p,
            "exact_poly_coeffs": [_fstr(v) for v in poly_coeffs],
            "A_N": _fstr(a_n),
            "A_N_nonzero": a_n != Fraction(0),
            "rows": rows,
        })
    t_4a_elapsed = round(time.perf_counter() - t_4a_start, 3)

    # =========================================================================
    # Exp 4B (Priority 2, P42): Free-Budget Infinite-Tail Certifier
    # =========================================================================
    t_4b_start = time.perf_counter()
    p_d3 = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
    p_d2 = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 2))
    t_d3 = _make_2b_tensors(p_d3)
    t_d2 = _make_2b_tensors(p_d2)
    if audit_boundary_zero(t_d3, p_d3)["total"] != 0:
        raise ValueError("Boundary NE in 4B Part 1")
    if audit_boundary_zero(t_d2, p_d2)["total"] != 0:
        raise ValueError("Boundary NE in 4B Part 2")

    cert_4b_p1 = certify_free_budget_exp3a(
        t_d3, p_d3, d_dim=3, r0=Fraction(1, 16), target_delta=Fraction(1, 140), max_splits=3000
    )
    cert_4b_p2 = certify_free_budget_exp3a(
        t_d2, p_d2, d_dim=2, r0=Fraction(1, 16), target_delta=Fraction(1, 140), max_splits=3000
    )
    (cert_dir / "cert_4B_part1.json").write_text(
        json.dumps(cert_4b_p1, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (cert_dir / "cert_4B_part2.json").write_text(
        json.dumps(cert_4b_p2, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    t_4b_elapsed = round(time.perf_counter() - t_4b_start, 3)

    # =========================================================================
    # Exp 4C (Priority 4, P43): Uniform Critical-Point Certifier (t in [1, 2])
    # =========================================================================
    t_4c_start = time.perf_counter()
    cert_4c = certify_uniform_critical_t_1_2(
        r0=Fraction(1, 32), target_delta=Fraction(1, 400), max_splits=6000
    )
    (cert_dir / "cert_4C_uniform_t.json").write_text(
        json.dumps(cert_4c, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    t_4c_elapsed = round(time.perf_counter() - t_4c_start, 3)

    # =========================================================================
    # Exp 4D (Priority 3, P44): Independent Certificate Checker & Mutations
    # =========================================================================
    t_4d_start = time.perf_counter()
    exp4d_audit = []
    for cname, cpath in [
        ("cert_4B_part1", cert_dir / "cert_4B_part1.json"),
        ("cert_4B_part2", cert_dir / "cert_4B_part2.json"),
        ("cert_4C_uniform_t", cert_dir / "cert_4C_uniform_t.json"),
    ]:
        loaded_cert = json.loads(cpath.read_text(encoding="utf-8"))
        ver_valid = verify_certificate(loaded_cert)
        mut_res = run_mutation_suite(loaded_cert)
        exp4d_audit.append({
            "certificate": cname,
            "valid_accepted": ver_valid["accepted"],
            "valid_errors": ver_valid["errors"],
            "mutations": mut_res,
        })
    t_4d_elapsed = round(time.perf_counter() - t_4d_start, 3)

    elapsed = round(time.perf_counter() - t0, 3)

    # Compact summary for cycle4_results.json (full leaves live in results/certificates/*.json)
    def _strip_leaves(c: dict[str, Any]) -> dict[str, Any]:
        out = json.loads(json.dumps(c))
        if "stage1_outer" in out and "leaves" in out["stage1_outer"]:
            out["stage1_outer"]["leaves"] = f"<{len(out['stage1_outer']['leaves'])} leaves saved in results/certificates/>"
        if "stage1_outer_4d" in out and "leaves" in out["stage1_outer_4d"]:
            out["stage1_outer_4d"]["leaves"] = f"<{len(out['stage1_outer_4d']['leaves'])} leaves saved in results/certificates/>"
        if "stage3_infinite_tail" in out and "competitor_proofs" in out["stage3_infinite_tail"]:
            out["stage3_infinite_tail"]["competitor_proofs"] = f"<{len(out['stage3_infinite_tail']['competitor_proofs'])} proofs saved in results/certificates/>"
        if "stage3_uniform_infinite_tail" in out and "third_branch_proofs" in out["stage3_uniform_infinite_tail"]:
            out["stage3_uniform_infinite_tail"]["third_branch_proofs"] = f"<{len(out['stage3_uniform_infinite_tail']['third_branch_proofs'])} proofs saved in results/certificates/>"
        return out

    results = {
        "cycle": "Cycle 4 (PROOF PHASE)",
        "elapsed_seconds": elapsed,
        "stage_timings": {
            "4A": t_4a_elapsed,
            "4B": t_4b_elapsed,
            "4C": t_4c_elapsed,
            "4D": t_4d_elapsed,
        },
        "exp4a": exp4a_results,
        "exp4b": {
            "part1_d3": _strip_leaves(cert_4b_p1),
            "part2_d2": _strip_leaves(cert_4b_p2),
        },
        "exp4c": _strip_leaves(cert_4c),
        "exp4d": exp4d_audit,
    }

    (root / "results" / "cycle4_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # =========================================================================
    # Markdown Report (results/cycle4_report.md)
    # =========================================================================
    rep: list[str] = [
        "# Cycle 4 (PROOF PHASE) Report",
        "",
        f"- Total elapsed time: {elapsed} s (`4A`: {t_4a_elapsed}s, `4B`: {t_4b_elapsed}s, `4C`: {t_4c_elapsed}s, `4D`: {t_4d_elapsed}s)",
        "",
        "## Exp 4A (`P41`): Arbitrary-$N$ Tightness Family (`N = 3, 4, 5`)",
        "",
        "| N | min_bracket | |det J| | pure_NE | A_N (N-th coeff) | A_N != 0 | exact poly coeffs (u^0..u^N) | b exact_zero |",
        "|---:|---:|---:|---:|---|:---:|---|---|",
    ]
    for item in exp4a_results:
        st = item["structural_audit"]
        ez = [(r["b"], r["exact_zero"]) for r in item["rows"]]
        rep.append(
            f"| {item['N']} | `{st['min_bracket_lower_bound']}` | 1 | {st['pure_ne_vertices']} | **`{item['A_N']}`** | {item['A_N_nonzero']} | `{item['exact_poly_coeffs']}` | `{ez}` |"
        )

    rep.extend([
        "",
        "## Exp 4B (`P42`): Uncapped Free-Budget Infinite-Tail Certification",
        "",
        "| Case | d | delta_out | leaves | db range | total cands | winning ties | P_win(u) | u_crit (type) | Certified m0 |",
        "|---|---:|---|---:|---|---:|---:|---|---|---:|",
    ])
    for label, cert in (("Part 1 (B=3m)", cert_4b_p1), ("Part 2 (B=2m+1)", cert_4b_p2)):
        s1 = cert["stage1_outer"]
        s2 = cert["stage2_localization"]
        s3 = cert["stage3_infinite_tail"]
        ties_allocs = [w["alloc_dev"] for w in s3["winning_candidates"]]
        rep.append(
            f"| {label} | {cert['d_dim']} | `{s1['delta_out']}` ({s1['delta_out_float']}) | {s1['num_leaves']} | `[{s2['db_min']}, {s2['db_max']}]` | {s2['total_candidates']} | {s3['num_winning_ties']} (`{ties_allocs}`) | `{s3['P_win_coeffs']}` | `{s3['u_crit']}` ({s3['u_crit_type']}) | **{s3['certified_m0']}** |"
        )

    rep.extend([
        "",
        "## Exp 4C (`P43`): Uniform Critical-Point Certification (`t in [1, 2]`)",
        "",
        f"- 4D outer bound (`r0 = {cert_4c['stage1_outer_4d']['r0']}`, `t in [1, 2]`): `delta_out = {cert_4c['stage1_outer_4d']['delta_out']}` (`{cert_4c['stage1_outer_4d']['delta_out_float']}`), `{cert_4c['stage1_outer_4d']['num_leaves']}` disjoint 4D leaves.",
        f"- Uniform localization: `M_exact = {cert_4c['stage2_uniform_localization']['M_exact']}` (`{cert_4c['stage2_uniform_localization']['M_exact_float']}`), `|C_M| = {cert_4c['stage2_uniform_localization']['num_candidates_C_M']}` (`{cert_4c['stage3_uniform_infinite_tail']['num_third_branches_excluded']}` third branches uniformly excluded via `{cert_4c['stage3_uniform_infinite_tail']['sturm_checks_passed']}` Sturm checks).",
        f"- Uniform threshold: **`b0 = {cert_4c['stage3_uniform_infinite_tail']['certified_b0']}`** (`u_crit = {cert_4c['stage3_uniform_infinite_tail']['u_crit']}`, `{cert_4c['stage3_uniform_infinite_tail']['u_crit_type']}`).",
        f"- Exact identity `R_A - R_B = (3q - (3q-1)t)/(9q^3)` verified: **{cert_4c['game_spec']['R_A_minus_R_B_identity_verified']}**.",
        "",
        "## Exp 4D (`P44`): Zero-Shared-Code Independent Checker & 5-Mutation Suite",
        "",
        "| Certificate | Valid Accepted | M1_drop_leaf | M2_inflate_delta | M3_drop_cand | M4_flip_sign | M5_lower_thresh | False Accepts |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|---:|",
    ])
    for item in exp4d_audit:
        m_map = {m["mutation"]: ("REJECT" if m["rejected"] else "FAIL") for m in item["mutations"]["mutations"]}
        rep.append(
            f"| `{item['certificate']}` | **{item['valid_accepted']}** | {m_map['M1_drop_leaf']} | {m_map['M2_inflate_delta_out']} | {m_map['M3_drop_candidate']} | {m_map['M4_flip_poly_sign']} | {m_map['M5_lower_threshold']} | **{item['mutations']['false_accepts']}** |"
        )

    (root / "results" / "cycle4_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    r = run_cycle4()
    print(f"Cycle 4 complete in {r['elapsed_seconds']}s ({r['stage_timings']}).")
    print("Exp 4A A_N:", [(x["N"], x["A_N"], x["A_N_nonzero"], [(row["b"], row["exact_zero"]) for row in x["rows"]]) for x in r["exp4a"]])
    print("Exp 4B m0 & ties:", r["exp4b"]["part1_d3"]["stage3_infinite_tail"]["certified_m0"], r["exp4b"]["part1_d3"]["stage3_infinite_tail"]["num_winning_ties"], "|", r["exp4b"]["part2_d2"]["stage3_infinite_tail"]["certified_m0"], r["exp4b"]["part2_d2"]["stage3_infinite_tail"]["P_win_coeffs"])
    print("Exp 4C b0 & delta_out:", r["exp4c"]["stage3_uniform_infinite_tail"]["certified_b0"], r["exp4c"]["stage1_outer_4d"]["delta_out"], r["exp4c"]["stage3_uniform_infinite_tail"]["uniform_infinite_tail_certified"])
    print("Exp 4D audit:", [(x["certificate"], x["valid_accepted"], x["mutations"]["all_5_rejected"], x["mutations"]["false_accepts"]) for x in r["exp4d"]])
