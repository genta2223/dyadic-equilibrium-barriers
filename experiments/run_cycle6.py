"""
Cycle 6 (FINAL DISCOVERY & THEOREM FREEZE):
  Priority order: [6A, 6B, 6C]
  - Exp 6A (P61): True periodic equilibrium switching across B mod 12 for alpha in {1, 2, 4, 8}
  - Exp 6B (P62, P63, P64): Infinite-budget Theorem 2 certificates (5A, 5B_alpha1, 6A_alpha8)
                            + zero-shared-code independent verifier (3/3 ACCEPT, 15/15 REJECT)
  - Task 6C: Theorem 2 proof skeleton & Claim Registry freeze (docs/)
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

from src.independent_verifier import run_theorem2_mutation_suite, verify_certificate
from src.multi_eq_solver import build_exp6a_game, solve_multi_eq_budget_range
from src.theorem2_certifier import certify_theorem2_5a, certify_theorem2_6a_family


def _fstr(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


def run_cycle6() -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    cert_dir = root / "results" / "certificates"
    cert_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Pre-registered Manifest (data/cycle6_manifest.json)
    # =========================================================================
    manifest = {
        "cycle": "Cycle 6 (FINAL DISCOVERY & THEOREM FREEZE)",
        "execution_order": ["6A", "6B", "6C"],
        "predictions": {
            "P61": "Exp 6A: In F1 = alpha*(y - 1/3 - z/4), alpha in {1,2,4,8}, primary hypothesis alpha=8 exhibits permanent periodic winner switching between E2 (e.g. B mod 12 in {0,7}) and E0 (e.g. B mod 12 = 9) across all 12 phases B mod 12.",
            "P62": "Exp 6B-5A: Infinite-budget certifier proves E1 permanently monopolizes all B >= B0 with exact closed form R_B^* = 2^(1-B)/3, verified by independent checker.",
            "P63": "Exp 6B-5B: Completes B=25,26 (all 12 phases) for alpha=1 and certifies exact infinite-budget winners across all 12 phases B mod 12 for B >= B0.",
            "P64": "Task 6B/6C: Zero-shared-code independent verifier accepts 3/3 Theorem 2 certificates (5A, 5B_alpha1, 6A_alpha8) and rejects 15/15 injected mutations (0 false accepts).",
        },
    }
    (root / "data" / "cycle6_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # =========================================================================
    # Exp 6A (Priority 1, P61): alpha in {1, 2, 4, 8} 12-Phase Exploration
    # =========================================================================
    print("[Cycle 6] Starting Exp 6A (alpha in {1, 2, 4, 8})...", flush=True)
    t_6a_start = time.perf_counter()
    exp6a_results: dict[str, Any] = {}
    radii_6a = {"E0": Fraction(1, 32), "E1": Fraction(1, 64), "E2": Fraction(1, 64)}

    for alpha in [1, 2, 4, 8]:
        ta0 = time.perf_counter()
        t_g, eqs_g = build_exp6a_game(alpha)
        b_hi = 30 if alpha == 8 else 26
        res = solve_multi_eq_budget_range(
            t_g, eqs_g, radii_6a,
            b_min=15, b_max=b_hi,
            direct_global_up_to=14,
            target_delta=Fraction(1, 8000),
            max_splits=3000,
        )
        # Augment each row with exact ratio R_{B, E2}^* / R_{B, E0}^* and B mod 12
        for row in res["rows"]:
            row["s_mod_12"] = row["B"] % 12
            r0_s, r2_s = row["per_eq_R"]["E0"], row["per_eq_R"]["E2"]
            if r0_s is not None and r2_s is not None and Fraction(r0_s) > 0:
                rat = Fraction(r2_s) / Fraction(r0_s)
                row["ratio_E2_over_E0"] = _fstr(rat)
                row["ratio_E2_over_E0_float"] = round(float(rat), 8)
            else:
                row["ratio_E2_over_E0"] = None
                row["ratio_E2_over_E0_float"] = None

        e0_bs = [r["B"] for r in res["rows"] if r["winning_eqs"] == ["E0"]]
        e2_bs = [r["B"] for r in res["rows"] if r["winning_eqs"] == ["E2"]]
        res["summary"] = {
            "alpha": alpha,
            "E0_win_Bs": e0_bs,
            "E2_win_Bs": e2_bs,
            "has_switching": (len(e0_bs) > 0 and len(e2_bs) > 0),
        }
        exp6a_results[f"alpha_{alpha}"] = res
        print(
            f"  [6A] alpha={alpha} done in {round(time.perf_counter() - ta0, 2)}s "
            f"(leaves={res['outer_bound']['num_leaves']}, delta_out={res['outer_bound']['delta_out_float']}, "
            f"E0_wins={e0_bs}, E2_wins={e2_bs})",
            flush=True,
        )
    t_6a_elapsed = round(time.perf_counter() - t_6a_start, 3)

    # =========================================================================
    # Exp 6B (Priority 2, P62, P63, P64): Theorem 2 Infinite-Budget Certificates
    # =========================================================================
    print("[Cycle 6] Starting Exp 6B (Theorem 2 infinite-budget certificates + independent verifier)...", flush=True)
    t_6b_start = time.perf_counter()
    tb0 = time.perf_counter()
    cert_5a = certify_theorem2_5a()
    print(f"  [6B] cert_5A built in {round(time.perf_counter() - tb0, 2)}s (B0={cert_5a['stage3_infinite_budget']['certified_B0']}, leaves={cert_5a['stage1_outer_3box']['num_leaves']})", flush=True)
    tb1 = time.perf_counter()
    cert_5b = certify_theorem2_6a_family(alpha=1, game_name="5B_alpha1")
    print(f"  [6B] cert_5B_alpha1 built in {round(time.perf_counter() - tb1, 2)}s (B0={cert_5b['stage3_infinite_budget']['certified_B0']}, leaves={cert_5b['stage1_outer_3box']['num_leaves']})", flush=True)
    tb2 = time.perf_counter()
    cert_6a8 = certify_theorem2_6a_family(alpha=8, game_name="6A_alpha8")
    print(f"  [6B] cert_6A_alpha8 built in {round(time.perf_counter() - tb2, 2)}s (B0={cert_6a8['stage3_infinite_budget']['certified_B0']}, leaves={cert_6a8['stage1_outer_3box']['num_leaves']})", flush=True)

    cert_paths = [
        ("cert_6B_5A", cert_dir / "cert_6B_5A.json", cert_5a),
        ("cert_6B_5B_alpha1", cert_dir / "cert_6B_5B_alpha1.json", cert_5b),
        ("cert_6B_6A_alpha8", cert_dir / "cert_6B_6A_alpha8.json", cert_6a8),
    ]
    exp6b_verifier_audit = []
    for cname, cpath, cobj in cert_paths:
        tv0 = time.perf_counter()
        cpath.write_text(json.dumps(cobj, indent=2, ensure_ascii=False), encoding="utf-8")
        loaded = json.loads(cpath.read_text(encoding="utf-8"))
        ver = verify_certificate(loaded)
        mut = run_theorem2_mutation_suite(loaded)
        print(
            f"  [6B-verify] {cname} done in {round(time.perf_counter() - tv0, 2)}s "
            f"(accepted={ver['accepted']}, 5mut_rejected={mut['all_5_rejected']})",
            flush=True,
        )
        exp6b_verifier_audit.append({
            "certificate": cname,
            "certified_B0": loaded["stage3_infinite_budget"]["certified_B0"],
            "valid_accepted": ver["accepted"],
            "valid_errors": ver["errors"],
            "all_5_mutations_rejected": mut["all_5_rejected"],
            "false_accepts": mut["false_accepts"],
            "mutations": mut["mutations"],
        })
    t_6b_elapsed = round(time.perf_counter() - t_6b_start, 3)

    elapsed = round(time.perf_counter() - t0, 3)

    def _strip_cert(c: dict[str, Any]) -> dict[str, Any]:
        out = json.loads(json.dumps(c))
        out["stage1_outer_3box"]["leaves"] = f"<{len(out['stage1_outer_3box']['leaves'])} leaves saved in results/certificates/>"
        if "phase_details" in out["stage3_infinite_budget"]:
            for s_k, prec in out["stage3_infinite_budget"]["phase_details"].items():
                prec["E0_competitors"] = f"<{len(prec['E0_competitors'])} competitors>"
                prec["E2_competitors"] = f"<{len(prec['E2_competitors'])} competitors>"
        return out

    results = {
        "cycle": "Cycle 6 (FINAL DISCOVERY & THEOREM FREEZE)",
        "elapsed_seconds": elapsed,
        "stage_timings": {"6A": t_6a_elapsed, "6B": t_6b_elapsed},
        "exp6a": exp6a_results,
        "exp6b": {
            "cert_5A_summary": _strip_cert(cert_5a),
            "cert_5B_alpha1_summary": _strip_cert(cert_5b),
            "cert_6A_alpha8_summary": _strip_cert(cert_6a8),
            "independent_verifier_audit": exp6b_verifier_audit,
        },
        "task6c_docs": [
            "docs/theorem2_proof_skeleton.md",
            "docs/claim_registry.md",
        ],
    }
    (root / "results" / "cycle6_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # =========================================================================
    # Markdown Report (results/cycle6_report.md)
    # =========================================================================
    rep: list[str] = [
        "# Cycle 6 (FINAL DISCOVERY & THEOREM FREEZE) Report",
        "",
        f"- Total elapsed time: {elapsed} s (`6A`: {t_6a_elapsed}s, `6B`: {t_6b_elapsed}s)",
        "",
        "## Exp 6A (`P61`): Periodic Equilibrium Switching (`alpha in {1, 2, 4, 8}`, `B = 15..26/30`)",
        "",
        "| alpha | E0 win Bs | E2 win Bs | Switching? | delta_out |",
        "|---:|---|---|:---:|---|",
    ]
    for alpha in [1, 2, 4, 8]:
        d = exp6a_results[f"alpha_{alpha}"]
        s = d["summary"]
        rep.append(
            f"| {alpha} | `{s['E0_win_Bs']}` | `{s['E2_win_Bs']}` | **{s['has_switching']}** | `{d['outer_bound']['delta_out']}` ({d['outer_bound']['delta_out_float']}) |"
        )

    rep.extend([
        "",
        "### Primary Hypothesis `alpha = 8`: All 12 Phases (`B = 15..30`)",
        "",
        "| B | B mod 12 | winner | R_B* | R^(E0) | R^(E2) | R^(E2)/R^(E0) | opt_allocs |",
        "|---:|---:|---|---|---|---|---|---|",
    ])
    for r in exp6a_results["alpha_8"]["rows"]:
        rep.append(
            f"| {r['B']} | {r['s_mod_12']} | **`{r['winning_eqs']}`** | `{r['R_B_star']}` | `{r['per_eq_R']['E0']}` | `{r['per_eq_R']['E2']}` | `{r['ratio_E2_over_E0']}` ({r['ratio_E2_over_E0_float']}) | `{r['optimal_allocations'][:2]}` |"
        )

    rep.extend([
        "",
        "## Exp 6B (`P62, P63, P64`): Theorem 2 Infinite-Budget Certificates & Independent Verifier",
        "",
        "| Certificate | d* | Certified B0 | Valid Accepted | 5 Mutations Rejected | False Accepts | Infinite-Budget Winners (B mod 12) |",
        "|---|---:|---:|:---:|:---:|---:|---|",
    ])
    for aud_item, cobj in zip(exp6b_verifier_audit, (cert_5a, cert_5b, cert_6a8)):
        w_map = cobj["stage3_infinite_budget"]["all_phases_winner"]
        w_str = "".join(f"{s}:{w_map[str(s)]} " for s in range(12)).strip()
        rep.append(
            f"| `{aud_item['certificate']}` | {cobj['d_star']} | **{aud_item['certified_B0']}** | **{aud_item['valid_accepted']}** | **{aud_item['all_5_mutations_rejected']}** (5/5) | **{aud_item['false_accepts']}** | `{w_str}` |"
        )

    rep.extend([
        "",
        "### Exact Infinite-Budget Linear Coefficient Ratios (`alpha = 8`, `E2 / E0` across `B mod 12`)",
        "",
        "| s = B mod 12 | Infinite Winner | P_E0(u) | P_E2(u) | A1(E2) / A1(E0) |",
        "|---:|:---:|---|---|---|",
    ])
    for s in range(12):
        pd = cert_6a8["stage3_infinite_budget"]["phase_details"][str(s)]
        rep.append(
            f"| {s} | **{pd['winner']}** | `{pd['P_E0']}` | `{pd['P_E2']}` | `{pd['linear_ratio_E2_over_E0']}` ({pd['linear_ratio_float']}) |"
        )

    (root / "results" / "cycle6_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    r = run_cycle6()
    print(f"Cycle 6 complete in {r['elapsed_seconds']}s ({r['stage_timings']}).")
    for a in [1, 2, 4, 8]:
        s = r["exp6a"][f"alpha_{a}"]["summary"]
        print(f"Exp 6A alpha={a}: switching={s['has_switching']}, E0_Bs={s['E0_win_Bs']}, E2_Bs={s['E2_win_Bs']}")
    print("Exp 6B audit:", [(x["certificate"], x["certified_B0"], x["valid_accepted"], x["all_5_mutations_rejected"], x["false_accepts"]) for x in r["exp6b"]["independent_verifier_audit"]])
    p6a8 = r["exp6b"]["cert_6A_alpha8_summary"]["stage3_infinite_budget"]
    print("6A alpha=8 infinite winners: E0_phases=", p6a8["E0_winning_phases"], "E2_phases=", p6a8["E2_winning_phases"])
    print("6A alpha=8 linear ratios (s=0,7,9):", {s: p6a8["phase_details"][str(s)]["linear_ratio_E2_over_E0"] for s in (0, 7, 9)})
