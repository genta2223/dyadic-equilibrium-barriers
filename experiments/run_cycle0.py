"""
Cycle 0 (PURE DISCOVERY): Full 60-game x 6-resolution (360 cells) exact integer grid search,
kill-switch audit (KS-1, KS-2, KS-3), and report generation.
AST assert count: 0 (no assert statements).
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.exact_solver import compute_local_linearized_bound, solve_exact_grid
from src.game_families import eval_delta


def _extract_normalized_jacobian(
    tensors: list[list[list[list[Fraction]]]],
    p_star: tuple[Fraction, Fraction, Fraction],
) -> list[list[Fraction]]:
    """Compute exact Jacobian J[i][j] = d(Delta_i)/d(x_j) at p_star from normalized tensors."""
    jac = [[Fraction(0) for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            x_hi = list(p_star)
            x_lo = list(p_star)
            x_hi[j] = Fraction(1)
            x_lo[j] = Fraction(0)
            jac[i][j] = eval_delta(tensors[i], i, (x_hi[0], x_hi[1], x_hi[2])) - eval_delta(
                tensors[i], i, (x_lo[0], x_lo[1], x_lo[2])
            )
    return jac


def _ord_mod(base: int, mod: int) -> int:
    if math.gcd(base, mod) != 1:
        return 0
    k = 1
    cur = base % mod
    while cur != 1:
        cur = (cur * base) % mod
        k += 1
        if k > mod:
            return 0
    return k


def run_cycle0() -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    manifest_path = root / "data" / "cycle0_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    b_values = manifest["grid_resolutions_b"]
    cells: list[dict[str, Any]] = []

    for g in manifest["games"]:
        p_star = tuple(Fraction(s) for s in g["p_star"])
        tensors = [
            [[[Fraction(s) for s in row] for row in mat] for mat in u]
            for u in g["tensors"]
        ]
        jac_norm = _extract_normalized_jacobian(tensors, (p_star[0], p_star[1], p_star[2]))

        for b in b_values:
            grid_res = solve_exact_grid(tensors, (p_star[0], p_star[1], p_star[2]), b)
            lin_res = compute_local_linearized_bound(
                jac_norm, (p_star[0], p_star[1], p_star[2]), b, radius=3
            )

            r_glob = Fraction(grid_res["R_b_glob"]["frac"])
            r_round = Fraction(grid_res["R_b_round"]["frac"])
            l_lin = Fraction(lin_res["L_b_lin"]["frac"])
            l_abs = Fraction(lin_res["L_b_lin_abs"]["frac"])

            capture_lin = float(l_lin / r_glob) if r_glob > 0 else None
            capture_abs = float(l_abs / r_glob) if r_glob > 0 else None
            round_gap_ratio = float(r_round / r_glob) if r_glob > 0 else (1.0 if r_round == 0 else None)

            cells.append({
                "game_id": g["id"],
                "group": g["group"],
                "variant": g["variant"],
                "p_star": g["p_star"],
                "b": b,
                "used_int64": grid_res["used_int64"],
                "R_b_glob": grid_res["R_b_glob"],
                "R_b_loc": grid_res["R_b_loc"],
                "R_b_round": grid_res["R_b_round"],
                "norm_R_b_glob": grid_res["norm_R_b_glob"],
                "argmin_k": grid_res["argmin_k"],
                "round_k": grid_res["round_k"],
                "L_b_lin": lin_res["L_b_lin"],
                "L_b_lin_abs": lin_res["L_b_lin_abs"],
                "capture_lin": round(capture_lin, 6) if capture_lin is not None else None,
                "capture_abs": round(capture_abs, 6) if capture_abs is not None else None,
                "round_gap_ratio": round(round_gap_ratio, 6) if round_gap_ratio is not None else None,
            })

    # --- KS-1: Group C structural gap (norm_R_b_glob max/min >= 1.5) ---
    ks1_by_b: dict[str, Any] = {}
    group_c_q = [3, 5, 7, 9, 11, 13]
    all_c_ratios: list[dict[str, Any]] = []
    for b in b_values:
        pairs_ge_1_5 = 0
        ratios_b: list[dict[str, Any]] = []
        for q in group_c_q:
            sub = [
                c for c in cells
                if c["group"] == "C" and c["b"] == b and c["game_id"].startswith(f"C_q{q}_")
            ]
            vals = [(c["variant"], Fraction(c["norm_R_b_glob"]["frac"])) for c in sub]
            vals_pos = [v for _, v in vals if v > 0]
            if len(vals_pos) >= 2:
                max_v = max(vals_pos)
                min_v = min(vals_pos)
                ratio = float(max_v / min_v)
            else:
                ratio = 0.0
            if ratio >= 1.5:
                pairs_ge_1_5 += 1
            rec = {"q": q, "b": b, "ratio": round(ratio, 4)}
            ratios_b.append(rec)
            all_c_ratios.append(rec)
        ks1_by_b[str(b)] = {
            "pairs_ge_1_5": pairs_ge_1_5,
            "total_pairs": len(group_c_q),
            "pass": pairs_ge_1_5 >= 3,
            "ratios": ratios_b,
        }
    stable_c_pass = all(ks1_by_b[str(b)]["pass"] for b in [5, 6, 7])
    max_c_gap = max(all_c_ratios, key=lambda x: x["ratio"])

    # --- KS-2: Lower bound capture rate on non-trivial games (Groups A/C/D/E, R_b_glob > 0) ---
    nontrivial = [
        c for c in cells
        if c["group"] in ("A", "C", "D", "E") and Fraction(c["R_b_glob"]["frac"]) > 0
    ]
    ge_50_lin = [c for c in nontrivial if (c["capture_lin"] or 0.0) >= 0.5]
    ge_50_abs = [c for c in nontrivial if (c["capture_abs"] or 0.0) >= 0.5]
    over_lin = [c for c in nontrivial if (c["capture_lin"] or 0.0) > 1.0 + 1e-12]
    over_abs = [c for c in nontrivial if (c["capture_abs"] or 0.0) > 1.0 + 1e-12]
    max_over_lin = max((c["capture_lin"] for c in over_lin), default=0.0)
    max_over_abs = max((c["capture_abs"] for c in over_abs), default=0.0)

    ks2_summary = {
        "nontrivial_cells": len(nontrivial),
        "lin_capture_ge_50_count": len(ge_50_lin),
        "lin_capture_ge_50_rate": round(len(ge_50_lin) / len(nontrivial), 4) if nontrivial else 0.0,
        "abs_capture_ge_50_count": len(ge_50_abs),
        "abs_capture_ge_50_rate": round(len(ge_50_abs) / len(nontrivial), 4) if nontrivial else 0.0,
        "lin_overestimate_count": len(over_lin),
        "lin_overestimate_rate": round(len(over_lin) / len(nontrivial), 4) if nontrivial else 0.0,
        "lin_max_overestimate_ratio": round(max_over_lin, 6),
        "abs_overestimate_count": len(over_abs),
        "abs_overestimate_rate": round(len(over_abs) / len(nontrivial), 4) if nontrivial else 0.0,
        "abs_max_overestimate_ratio": round(max_over_abs, 6),
        "pass": (len(ge_50_lin) / len(nontrivial) >= 0.80) if nontrivial else False,
    }

    # --- KS-3: Periodicity (Group A), Quadratic decay (Group D), Heterogeneous elevation (Group E) ---
    group_a_ord = {}
    for q in [3, 5, 7, 9, 11, 13]:
        ord_q = _ord_mod(2, q)
        gid = f"A_q{q}_n1"
        norms = [
            next(c["norm_R_b_glob"]["float"] for c in cells if c["game_id"] == gid and c["b"] == b)
            for b in b_values
        ]
        group_a_ord[str(q)] = {"ord_q_2": ord_q, "norm_R_b_glob_by_b": norms}

    group_d_decay = {}
    for q in [5, 7, 9, 11]:
        diffs = []
        for b in b_values:
            r0 = Fraction(
                next(c["R_b_glob"]["frac"] for c in cells if c["game_id"] == f"D_q{q}_eta0" and c["b"] == b)
            )
            rp = Fraction(
                next(c["R_b_glob"]["frac"] for c in cells if c["game_id"] == f"D_q{q}_eta_pos1" and c["b"] == b)
            )
            rm = Fraction(
                next(c["R_b_glob"]["frac"] for c in cells if c["game_id"] == f"D_q{q}_eta_neg1" and c["b"] == b)
            )
            diffs.append(round(float(max(abs(rp - r0), abs(rm - r0))), 8))
        group_d_decay[str(q)] = diffs

    group_e_b7 = [c for c in cells if c["group"] == "E" and c["b"] == 7]
    group_a_b7 = [c for c in cells if c["group"] == "A" and c["b"] == 7]
    mean_e_b7 = sum(c["norm_R_b_glob"]["float"] for c in group_e_b7) / len(group_e_b7)
    mean_a_b7 = sum(c["norm_R_b_glob"]["float"] for c in group_a_b7) / len(group_a_b7)

    # Group B sanity check (b >= 3 -> R_b_glob == 0)
    group_b_b3_plus = [c for c in cells if c["group"] == "B" and c["b"] >= 3]
    group_b_all_zero = all(Fraction(c["R_b_glob"]["frac"]) == 0 for c in group_b_b3_plus)

    # Round gap top 5
    round_gaps = sorted(
        [c for c in nontrivial if (c["round_gap_ratio"] or 0.0) > 1.0],
        key=lambda x: x["round_gap_ratio"] or 0.0,
        reverse=True,
    )[:5]

    elapsed = round(time.perf_counter() - t0, 3)

    results = {
        "cycle": "Cycle 0 (PURE DISCOVERY)",
        "elapsed_seconds": elapsed,
        "total_cells": len(cells),
        "all_int64": all(c["used_int64"] for c in cells),
        "group_b_sanity_zero_for_b_ge_3": group_b_all_zero,
        "kill_switches": {
            "KS-1": {
                "by_b": ks1_by_b,
                "stable_b5_to_b7_pass": stable_c_pass,
                "max_gap": max_c_gap,
            },
            "KS-2": ks2_summary,
            "KS-3": {
                "group_a_periodicity": group_a_ord,
                "group_d_quadratic_max_diff": group_d_decay,
                "group_e_b7_mean_norm_R": round(mean_e_b7, 6),
                "group_a_b7_mean_norm_R": round(mean_a_b7, 6),
                "group_e_vs_a_ratio": round(mean_e_b7 / mean_a_b7, 4) if mean_a_b7 > 0 else None,
            },
        },
        "top5_round_gaps": [
            {
                "game_id": c["game_id"],
                "b": c["b"],
                "R_b_glob": c["R_b_glob"]["float"],
                "R_b_round": c["R_b_round"]["float"],
                "round_gap_ratio": c["round_gap_ratio"],
            }
            for c in round_gaps
        ],
        "cells": cells,
    }

    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "cycle0_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report_lines = [
        "# Cycle 0 (PURE DISCOVERY) Report",
        "",
        f"- Total games: {manifest['total_games']} (Zero-boundary-NE: {manifest['boundary_audit_summary']['games_with_zero_boundary_ne']}/60)",
        f"- Total cells: {len(cells)} (all int64 exact: {results['all_int64']})",
        f"- Group B sanity check (b >= 3 => R_b_glob == 0): {group_b_all_zero}",
        f"- Elapsed time: {elapsed} s",
        "",
        "## Kill-Switch Audit",
        f"- **KS-1 (Group C structural gap >= 1.5x in >= 3 pairs, b=5,6,7)**: {'PASS' if stable_c_pass else 'FAIL'} (max gap: {max_c_gap['ratio']}x at q={max_c_gap['q']}, b={max_c_gap['b']})",
        f"- **KS-2 (L_b_lin >= 50% of R_b_glob in >= 80% cells)**: {'PASS' if ks2_summary['pass'] else 'FAIL'} ({ks2_summary['lin_capture_ge_50_rate']*100:.2f}%, overestimate rate: {ks2_summary['lin_overestimate_rate']*100:.2f}%, max overestimate: {ks2_summary['lin_max_overestimate_ratio']})",
        f"- **KS-3**: Group E b=7 mean norm_R = {mean_e_b7:.6f} vs Group A b=7 mean norm_R = {mean_a_b7:.6f} (ratio {results['kill_switches']['KS-3']['group_e_vs_a_ratio']}x)",
        "",
    ]
    (results_dir / "cycle0_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_cycle0()
    print(f"Cycle 0 complete in {res['elapsed_seconds']}s. Cells: {res['total_cells']}. Group B zero: {res['group_b_sanity_zero_for_b_ge_3']}")
    print("KS-1 stable pass:", res["kill_switches"]["KS-1"]["stable_b5_to_b7_pass"], "max gap:", res["kill_switches"]["KS-1"]["max_gap"])
    print("KS-2:", res["kill_switches"]["KS-2"])
    print("KS-3 E/A b=7 ratio:", res["kill_switches"]["KS-3"]["group_e_vs_a_ratio"])
