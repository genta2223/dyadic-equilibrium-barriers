"""
Cycle 5 (PROOF CLOSURE & THEOREM 2):
  Priority order: [5D, 5A, 5B, 5C]
  - Task 5D (P54): 4C common comparison witnesses + 4D 10-mutation independent verifier + Theorem 1 closure
  - Exp 5A (P51): 3-equilibrium arithmetic selection (E0 d=2, E1 d=1, E2 d=3) over B=6..30
  - Exp 5B (P52): Same-dimension d*=2 phase-dependent competition (E0 period 2 vs E2 period 6) over B=6..24
  - Exp 5C (P53): 2-player 3-action zero-sum simplex lattice (A = I_3), B=2..16 vs B'=4..32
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

from experiments.run_cycle1 import build_common_scale_tensors
from src.budget_certifier import certify_free_budget_exp3a
from src.independent_verifier import run_mutation_suite, verify_certificate
from src.multi_eq_solver import (
    build_exp5a_game,
    build_exp5b_game,
    solve_multi_eq_budget_range,
)
from src.simplex_solver import run_simplex_budget_comparison
from src.uniform_critical_certifier import certify_uniform_critical_t_1_2


def _make_2b_tensors(p_star: tuple[Fraction, Fraction, Fraction]) -> list[list[list[list[Fraction]]]]:
    return build_common_scale_tensors([
        lambda x1, x2: (x1 - p_star[1]) * (Fraction(1) + (x2 - p_star[2])),
        lambda x0, x2: Fraction(3, 4) * (x2 - p_star[2]),
        lambda x0, x1: Fraction(-2, 5) * (x0 - p_star[0]),
    ])


def run_cycle5() -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    cert_dir = root / "results" / "certificates"
    cert_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Pre-registered Manifest (data/cycle5_manifest.json)
    # =========================================================================
    manifest = {
        "cycle": "Cycle 5 (PROOF CLOSURE & THEOREM 2)",
        "execution_order": ["5D", "5A", "5B", "5C"],
        "predictions": {
            "P54": "Task 5D: 4C common comparison witnesses (all 510 third branches) + 4D independent checker with 10 mutations (M1..M10) achieve 100% valid accept and 100% mutation reject (0 false accepts); Theorem 1 & 4A proof notes closed.",
            "P51": "Exp 5A: In 3-equilibrium game (E0 d=2, E1 d=1, E2 d=3) over B=6..30, global minimum is completely monopolized by minimal effective dimension E1 (d*=1) for B >= B_dom with R_B^* = Theta(2^-B) and R_{B+2}^*/R_B^* = 1/4.",
            "P52": "Exp 5B: In 3-equilibrium game (E0 d=2 period 2, E1 d=3, E2 d=2 period 6) over B=6..24, d=3 E1 is eliminated and d*=2 E0 vs E2 exhibit phase-dependent switching or permanent dominance.",
            "P53": "Exp 5C: For 2-player 3-action zero-sum A=I_3 on Delta_{2^b1}^2 x Delta_{2^b2}^2, common precision B=b1+b2 gives decay exponent 1/2 (R_{B+4}^*/R_B^* -> 1/4) while independent 2-coord encoding B'=2b1+2b2 gives decay exponent 1/4.",
        },
    }
    (root / "data" / "cycle5_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # =========================================================================
    # Task 5D (Priority 1, P54): Regenerate 4B/4C Certs & Run 10-Mutation Verifier
    # =========================================================================
    t_5d_start = time.perf_counter()
    p_d3 = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
    p_d2 = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 2))
    cert_4b_p1 = certify_free_budget_exp3a(
        _make_2b_tensors(p_d3), p_d3, d_dim=3, r0=Fraction(1, 16), target_delta=Fraction(1, 140), max_splits=3000
    )
    cert_4b_p2 = certify_free_budget_exp3a(
        _make_2b_tensors(p_d2), p_d2, d_dim=2, r0=Fraction(1, 16), target_delta=Fraction(1, 140), max_splits=3000
    )
    cert_4c = certify_uniform_critical_t_1_2(
        r0=Fraction(1, 32), target_delta=Fraction(1, 400), max_splits=6000
    )
    (cert_dir / "cert_4B_part1.json").write_text(json.dumps(cert_4b_p1, indent=2, ensure_ascii=False), encoding="utf-8")
    (cert_dir / "cert_4B_part2.json").write_text(json.dumps(cert_4b_p2, indent=2, ensure_ascii=False), encoding="utf-8")
    (cert_dir / "cert_4C_uniform_t.json").write_text(json.dumps(cert_4c, indent=2, ensure_ascii=False), encoding="utf-8")

    task5d_audit = []
    for cname, cpath in [
        ("cert_4B_part1", cert_dir / "cert_4B_part1.json"),
        ("cert_4B_part2", cert_dir / "cert_4B_part2.json"),
        ("cert_4C_uniform_t", cert_dir / "cert_4C_uniform_t.json"),
    ]:
        loaded = json.loads(cpath.read_text(encoding="utf-8"))
        ver = verify_certificate(loaded)
        mut = run_mutation_suite(loaded)
        task5d_audit.append({
            "certificate": cname,
            "valid_accepted": ver["accepted"],
            "valid_errors": ver["errors"],
            "all_10_rejected": mut["all_10_rejected"],
            "false_accepts": mut["false_accepts"],
            "mutations": mut["mutations"],
        })

    # Count 4C single-interval vs split-interval witnesses
    c4_proofs = cert_4c["stage3_uniform_infinite_tail"]["third_branch_proofs"]
    c4_single_interval = sum(1 for w in c4_proofs if len(w["subintervals"]) == 1)
    t_5d_elapsed = round(time.perf_counter() - t_5d_start, 3)

    # =========================================================================
    # Exp 5A (Priority 2, P51): 3-Equilibrium Selection (B = 6..30)
    # =========================================================================
    t_5a_start = time.perf_counter()
    t_5a, eqs_5a = build_exp5a_game()
    radii_5a = {"E0": Fraction(1, 32), "E1": Fraction(1, 256), "E2": Fraction(1, 256)}
    res_5a = solve_multi_eq_budget_range(
        t_5a, eqs_5a, radii_5a, b_min=6, b_max=30,
        direct_global_up_to=16, target_delta=Fraction(1, 100000), max_splits=10000,
    )
    # Find B_dom: smallest B such that for all B' >= B in [6..30], winning_eqs == ["E1"]
    b_dom_5a = None
    rows_5a = res_5a["rows"]
    for idx in range(len(rows_5a)):
        if all(r["winning_eqs"] == ["E1"] for r in rows_5a[idx:]):
            b_dom_5a = rows_5a[idx]["B"]
            break
    res_5a["B_dom_E1"] = b_dom_5a
    t_5a_elapsed = round(time.perf_counter() - t_5a_start, 3)

    # =========================================================================
    # Exp 5B (Priority 3, P52): Same-Dimension d*=2 Competition (B = 6..24)
    # =========================================================================
    t_5b_start = time.perf_counter()
    t_5b, eqs_5b = build_exp5b_game()
    radii_5b = {"E0": Fraction(1, 32), "E1": Fraction(1, 128), "E2": Fraction(1, 128)}
    res_5b = solve_multi_eq_budget_range(
        t_5b, eqs_5b, radii_5b, b_min=6, b_max=24,
        direct_global_up_to=16, target_delta=Fraction(1, 50000), max_splits=10000,
    )
    # Compare E0 vs E2 across B=6..24
    e0_wins = [r["B"] for r in res_5b["rows"] if r["winning_eqs"] == ["E0"]]
    e2_wins = [r["B"] for r in res_5b["rows"] if r["winning_eqs"] == ["E2"]]
    e1_wins = [r["B"] for r in res_5b["rows"] if "E1" in r["winning_eqs"]]
    res_5b["winner_summary"] = {
        "E0_sole_win_Bs": e0_wins,
        "E2_sole_win_Bs": e2_wins,
        "E1_win_Bs": e1_wins,
    }
    t_5b_elapsed = round(time.perf_counter() - t_5b_start, 3)

    # =========================================================================
    # Exp 5C (Priority 4, P53): 2-Player 3-Action Simplex Lattice (B = 2..16)
    # =========================================================================
    t_5c_start = time.perf_counter()
    res_5c = run_simplex_budget_comparison(b_max=16)
    t_5c_elapsed = round(time.perf_counter() - t_5c_start, 3)

    elapsed = round(time.perf_counter() - t0, 3)

    results = {
        "cycle": "Cycle 5 (PROOF CLOSURE & THEOREM 2)",
        "elapsed_seconds": elapsed,
        "stage_timings": {
            "5D": t_5d_elapsed,
            "5A": t_5a_elapsed,
            "5B": t_5b_elapsed,
            "5C": t_5c_elapsed,
        },
        "task5d": {
            "cert_4c_total_third_branches": len(c4_proofs),
            "cert_4c_single_common_witness_on_1_2": c4_single_interval,
            "verifier_audit": task5d_audit,
        },
        "exp5a": res_5a,
        "exp5b": res_5b,
        "exp5c": res_5c,
    }

    (root / "results" / "cycle5_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # =========================================================================
    # Markdown Report (results/cycle5_report.md)
    # =========================================================================
    rep: list[str] = [
        "# Cycle 5 (PROOF CLOSURE & THEOREM 2) Report",
        "",
        f"- Total elapsed time: {elapsed} s (`5D`: {t_5d_elapsed}s, `5A`: {t_5a_elapsed}s, `5B`: {t_5b_elapsed}s, `5C`: {t_5c_elapsed}s)",
        "",
        "## Task 5D (`P54`): 4C Common Witnesses & 10-Mutation Independent Verifier",
        f"- 4C third-branch common witnesses: `{c4_single_interval}/{len(c4_proofs)}` covered by a single common affine witness across `[1, 2]`.",
        "",
        "| Certificate | Valid Accepted | All 10 Mutations Rejected | False Accepts |",
        "|---|:---:|:---:|---:|",
    ]
    for item in task5d_audit:
        rep.append(
            f"| `{item['certificate']}` | **{item['valid_accepted']}** | **{item['all_10_rejected']}** (10/10) | **{item['false_accepts']}** |"
        )

    rep.extend([
        "",
        "## Exp 5A (`P51`): 3-Equilibrium Selection (`E0 d=2`, `E1 d=1`, `E2 d=3`, `B=6..30`)",
        f"- 3-box-excluded outer bound: `delta_out = {res_5a['outer_bound']['delta_out']}` (`{res_5a['outer_bound']['delta_out_float']}`, `{res_5a['outer_bound']['num_leaves']}` leaves).",
        f"- `E0` off-support `F_3(E0) = {res_5a['equilibria_audit']['E0']['deltas'][2]}`.",
        f"- **`E1` complete monopoly onset: `B_dom = {b_dom_5a}`**.",
        "",
        "| B | method | R_B* | winner | R^(E0) | R^(E1) | R^(E2) | R_B*/R_{B-2}* | opt_allocs |",
        "|---:|---|---|---|---|---|---|---|---|",
    ])
    for r in res_5a["rows"]:
        rep.append(
            f"| {r['B']} | {r['method']} | `{r['R_B_star']}` | `{r['winning_eqs']}` | `{r['per_eq_R']['E0']}` | `{r['per_eq_R']['E1']}` | `{r['per_eq_R']['E2']}` | `{r['ratio_B_over_B_minus_2']}` | `{r['optimal_allocations'][:2]}` |"
        )

    rep.extend([
        "",
        "## Exp 5B (`P52`): Same-Dimension `d*=2` Competition (`E0` period 2 vs `E2` period 6, `B=6..24`)",
        f"- 3-box-excluded outer bound: `delta_out = {res_5b['outer_bound']['delta_out']}` (`{res_5b['outer_bound']['delta_out_float']}`, `{res_5b['outer_bound']['num_leaves']}` leaves).",
        f"- Winner summary: `E0` sole wins = `{e0_wins}`, `E2` sole wins = `{e2_wins}`, `E1` wins = `{e1_wins}`.",
        "",
        "| B | method | R_B* | winner | R^(E0) | R^(E1) | R^(E2) | R_B*/R_{B-4}* | opt_allocs |",
        "|---:|---|---|---|---|---|---|---|---|",
    ])
    for r in res_5b["rows"]:
        rep.append(
            f"| {r['B']} | {r['method']} | `{r['R_B_star']}` | `{r['winning_eqs']}` | `{r['per_eq_R']['E0']}` | `{r['per_eq_R']['E1']}` | `{r['per_eq_R']['E2']}` | `{r['ratio_B_over_B_minus_4']}` | `{r['optimal_allocations'][:2]}` |"
        )

    rep.extend([
        "",
        "## Exp 5C (`P53`): 2-Player 3-Action Simplex Lattice (`A = I_3`, `B=2..16` vs `B'=4..32`)",
        f"- Common precision `B = b1 + b2`: decay exponent `{res_5c['common_precision_decay_exponent']}`.",
        f"- Independent 2-coord encoding `B' = 2b1 + 2b2`: decay exponent `{res_5c['independent_2coord_decay_exponent']}`.",
        f"- Exact phase polynomial fits (`m >= 2`): `{res_5c['phase_polynomial_summary']}`.",
        "",
        "| B | B' | m | r | sigma | R_B* | 2^m R_B* | R_B*/R_{B-4}* | opt_allocs |",
        "|---:|---:|---:|---:|---|---|---|---|---|",
    ])
    for r in res_5c["rows"]:
        rep.append(
            f"| {r['B']} | {r['B_prime']} | {r['m']} | {r['r']} | `{r['sigma']}` | `{r['R_B_star']}` | `{r['scaled_2m_R']}` ({r['scaled_2m_R_float']}) | `{r['ratio_B_over_B_minus_4']}` ({r['ratio_B_over_B_minus_4_float']}) | `{r['optimal_allocations']}` |"
        )

    (root / "results" / "cycle5_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    r = run_cycle5()
    print(f"Cycle 5 complete in {r['elapsed_seconds']}s ({r['stage_timings']}).")
    print("Task 5D:", [(x["certificate"], x["valid_accepted"], x["all_10_rejected"], x["false_accepts"]) for x in r["task5d"]["verifier_audit"]])
    print("Exp 5A B_dom_E1:", r["exp5a"]["B_dom_E1"], "B=30 ratio_2:", r["exp5a"]["rows"][-1]["ratio_B_over_B_minus_2"])
    print("Exp 5B winners:", r["exp5b"]["winner_summary"])
    print("Exp 5C phases:", r["exp5c"]["phase_polynomial_summary"])
