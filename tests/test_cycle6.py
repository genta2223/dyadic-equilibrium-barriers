"""
Unit tests for Cycle 6 (AST assert == 0):
  1. Exp 6A (alpha=8) small budgets B=6, 9: exact match between naive Fraction brute-force
     and multi-equilibrium solver
  2. Independent verifier on all 3 Theorem 2 certificates (5A, 5B_alpha1, 6A_alpha8):
     3/3 ACCEPT & 15/15 adversarial mutations REJECT (0 false accepts)
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.exact_convex_solver import solve_convex_global
from src.game_families import eval_delta
from src.independent_verifier import run_theorem2_mutation_suite, verify_certificate
from src.multi_eq_solver import build_exp6a_game
from src.theorem2_certifier import certify_theorem2_5a, certify_theorem2_6a_family


class TestCycle6Theorem2(unittest.TestCase):
    def test_exp6a_alpha8_B6_B9_matches_naive(self) -> None:
        tensors, _ = build_exp6a_game(alpha=8)
        for B in (6, 9):
            # Test a representative set of allocations summing to B against naive brute-force
            allocs = [(2, 2, 2), (1, 2, 3), (3, 1, 2)] if B == 6 else [(3, 3, 3), (2, 3, 4), (4, 1, 4)]
            for bt in allocs:
                res = solve_convex_global(tensors, bt)
                n0, n1, n2 = 1 << bt[0], 1 << bt[1], 1 << bt[2]
                best: Fraction | None = None
                for k0 in range(n0 + 1):
                    x0 = Fraction(k0, n0)
                    for k1 in range(n1 + 1):
                        x1 = Fraction(k1, n1)
                        for k2 in range(n2 + 1):
                            x2 = Fraction(k2, n2)
                            x = (x0, x1, x2)
                            mr = max(
                                max(
                                    Fraction(0),
                                    (Fraction(1) - x[i]) * eval_delta(tensors[i], i, x),
                                    -x[i] * eval_delta(tensors[i], i, x),
                                )
                                for i in range(3)
                            )
                            if best is None or mr < best:
                                best = mr
                self.assertEqual(Fraction(res["R_glob"]["frac"]), best)

    def test_theorem2_certificates_3_accept_and_15_mutations_reject(self) -> None:
        certs = [
            certify_theorem2_5a(),
            certify_theorem2_6a_family(alpha=1, game_name="5B_alpha1"),
            certify_theorem2_6a_family(alpha=8, game_name="6A_alpha8"),
        ]
        for cert in certs:
            ver = verify_certificate(cert)
            self.assertTrue(ver["accepted"], msg=f"{cert['game_name']}: {ver['errors']}")
            mut = run_theorem2_mutation_suite(cert)
            self.assertTrue(mut["all_5_rejected"], msg=f"{cert['game_name']}: {mut}")
            self.assertEqual(mut["false_accepts"], 0)


if __name__ == "__main__":
    unittest.main()
