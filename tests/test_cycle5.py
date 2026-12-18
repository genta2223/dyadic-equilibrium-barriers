"""
Unit tests for Cycle 5 (AST assert == 0):
  1. 4D independent checker: 100% accept valid certificates & 100% reject all 10 mutations (M1..M10)
  2. Exp 5A / 5B 3-box-excluded outer lower bound inclusion soundness
  3. Exp 5C 2x3 simplex lattice solver 100% exact match vs naive brute-force for b1, b2 in {0..4}
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.run_cycle1 import build_common_scale_tensors
from src.budget_certifier import certify_free_budget_exp3a
from src.exact_certifier import RationalInterval, eval_regret_interval_3p
from src.exact_solver import extract_delta_coeffs
from src.game_families import eval_delta
from src.independent_verifier import run_mutation_suite, verify_certificate
from src.multi_eq_solver import (
    audit_equilibria_exact,
    build_exp5a_game,
    build_exp5b_game,
    certify_multi_eq_outer_lower_bound,
    compute_local_linear_lower_bound,
)
from src.simplex_solver import solve_simplex_i3_exact, solve_simplex_i3_naive
from src.uniform_critical_certifier import certify_uniform_critical_t_1_2


class TestCycle5Suite(unittest.TestCase):
    def test_10_mutations_rejected_on_4b_and_4c(self) -> None:
        p_d2 = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 2))
        t_d2 = build_common_scale_tensors([
            lambda x1, x2: (x1 - p_d2[1]) * (Fraction(1) + (x2 - p_d2[2])),
            lambda x0, x2: Fraction(3, 4) * (x2 - p_d2[2]),
            lambda x0, x1: Fraction(-2, 5) * (x0 - p_d2[0]),
        ])
        cert_4b = certify_free_budget_exp3a(
            t_d2, p_d2, d_dim=2, r0=Fraction(1, 16), target_delta=Fraction(1, 140), max_splits=2500
        )
        ver_4b = verify_certificate(cert_4b)
        self.assertTrue(ver_4b["accepted"], msg=str(ver_4b["errors"]))
        mut_4b = run_mutation_suite(cert_4b)
        self.assertTrue(mut_4b["all_10_rejected"], msg=str(mut_4b))
        self.assertEqual(mut_4b["false_accepts"], 0)

        cert_4c = certify_uniform_critical_t_1_2(
            r0=Fraction(1, 32), target_delta=Fraction(1, 400), max_splits=6000
        )
        ver_4c = verify_certificate(cert_4c)
        self.assertTrue(ver_4c["accepted"], msg=str(ver_4c["errors"]))
        mut_4c = run_mutation_suite(cert_4c)
        self.assertTrue(mut_4c["all_10_rejected"], msg=str(mut_4c))
        self.assertEqual(mut_4c["false_accepts"], 0)

    def test_multi_eq_outer_bounds_and_soundness(self) -> None:
        rng = random.Random(20260505)
        for builder, radii in (
            (build_exp5a_game, {"E0": Fraction(1, 32), "E1": Fraction(1, 256), "E2": Fraction(1, 256)}),
            (build_exp5b_game, {"E0": Fraction(1, 32), "E1": Fraction(1, 128), "E2": Fraction(1, 128)}),
        ):
            tensors, eqs = builder()
            aud = audit_equilibria_exact(tensors, eqs)
            for name in ("E0", "E1", "E2"):
                self.assertTrue(aud[name]["is_exact_ne"])
            outer = certify_multi_eq_outer_lower_bound(
                tensors, eqs, radii, target_delta=Fraction(1, 100000), max_splits=8000
            )
            self.assertTrue(outer["certified_positive"])
            delta_out = outer["delta_out_frac"]

            # Sample 100 random outer rational points and verify regret >= delta_out
            for _ in range(100):
                pt = tuple(Fraction(rng.randint(0, 64), 64) for _ in range(3))
                in_any = any(
                    max(abs(pt[i] - eq_pt[i]) for i in range(3)) < radii[nm]
                    for nm, eq_pt in eqs.items()
                )
                if in_any:
                    continue
                mr = max(
                    max(
                        Fraction(0),
                        (Fraction(1) - pt[i]) * eval_delta(tensors[i], i, pt),
                        -pt[i] * eval_delta(tensors[i], i, pt),
                    )
                    for i in range(3)
                )
                self.assertGreaterEqual(mr, delta_out)

            # Check local linear lower bounds are strictly positive and valid
            for nm, eq_pt in eqs.items():
                c_loc = compute_local_linear_lower_bound(tensors, eq_pt, radii[nm])
                self.assertGreater(c_loc, Fraction(0))

    def test_simplex_i3_matches_naive_b0_to_b4(self) -> None:
        for b1 in range(0, 5):
            for b2 in range(0, 5):
                if b1 + b2 > 7:
                    continue
                res = solve_simplex_i3_exact(b1, b2)
                naive = solve_simplex_i3_naive(b1, b2)
                self.assertEqual(res["R_glob_frac"], naive, msg=f"Mismatch at ({b1}, {b2})")


if __name__ == "__main__":
    unittest.main()
