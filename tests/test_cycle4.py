"""
Unit tests for Cycle 4 (AST assert == 0):
  1. Independent Sturm sequence exactness (known positive roots, multiple roots, root-free polys)
  2. Exp 4A tightness family N=3, 4 exact global solver vs naive Fraction brute-force
  3. Exp 4D independent checker: 100% accept valid certificates & 100% reject 5 mutations
"""

from __future__ import annotations

from fractions import Fraction
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.run_cycle1 import build_common_scale_tensors
from src.budget_certifier import certify_free_budget_exp3a, sturm_count_roots_half_open
from src.independent_verifier import (
    independent_sturm_count_roots,
    independent_sturm_positive_on_half_open,
    run_mutation_suite,
    verify_certificate,
)
from src.tightness_family import (
    eval_tightness_regret_exact,
    solve_tightness_global_exact,
    verify_tightness_structural_properties,
)


class TestCycle4ProofTools(unittest.TestCase):
    def test_independent_sturm_exactness(self) -> None:
        # (u - 1/2)(u - 1/4) = 1/8 - 3/4 u + u^2 -> 2 roots in (0, 1], 1 root in (0, 1/3], 0 in (0, 1/5]
        p_two = [Fraction(1, 8), Fraction(-3, 4), Fraction(1)]
        self.assertEqual(independent_sturm_count_roots(p_two, Fraction(0), Fraction(1)), 2)
        self.assertEqual(independent_sturm_count_roots(p_two, Fraction(0), Fraction(1, 3)), 1)
        self.assertEqual(independent_sturm_count_roots(p_two, Fraction(0), Fraction(1, 5)), 0)
        self.assertTrue(independent_sturm_positive_on_half_open(p_two, Fraction(1, 5)))
        self.assertFalse(independent_sturm_positive_on_half_open(p_two, Fraction(1, 3)))

        # Multiple root: (u - 1/2)^2 * u = 1/4 u - u^2 + u^3 -> 1 distinct root in (0, 1], 0 in (0, 1/3]
        p_mult = [Fraction(0), Fraction(1, 4), Fraction(-1), Fraction(1)]
        self.assertEqual(independent_sturm_count_roots(p_mult, Fraction(0), Fraction(1)), 1)
        self.assertEqual(independent_sturm_count_roots(p_mult, Fraction(0), Fraction(1, 3)), 0)
        self.assertTrue(independent_sturm_positive_on_half_open(p_mult, Fraction(1, 3)))

        # Root-free positive poly: 1 + u^2
        p_none = [Fraction(1), Fraction(0), Fraction(1)]
        self.assertEqual(independent_sturm_count_roots(p_none, Fraction(0), Fraction(10)), 0)
        self.assertTrue(independent_sturm_positive_on_half_open(p_none, Fraction(10)))

        # Cross-check independent Sturm vs budget_certifier Sturm
        for poly in (p_two, p_mult, p_none):
            self.assertEqual(
                independent_sturm_count_roots(poly, Fraction(0), Fraction(1)),
                sturm_count_roots_half_open(tuple(poly), Fraction(0), Fraction(1)),
            )

    def test_tightness_family_n3_n4_matches_naive(self) -> None:
        for n_p, b_val in ((3, 2), (3, 3), (4, 2)):
            struct = verify_tightness_structural_properties(n_p)
            self.assertTrue(struct["unique_interior_ne_and_zero_boundary_ne"])
            res = solve_tightness_global_exact(n_p, b_val)
            q = 1 << b_val
            best: Fraction | None = None
            all_k: list[list[int]] = []
            first_active: list[int] = []
            for k_tup in itertools.product(range(q + 1), repeat=n_p):
                x = tuple(Fraction(k, q) for k in k_tup)
                mr, regs = eval_tightness_regret_exact(n_p, x)
                if best is None or mr < best:
                    best = mr
                    all_k = [list(k_tup)]
                    first_active = [i for i, r in enumerate(regs) if r == mr]
                elif mr == best:
                    all_k.append(list(k_tup))
            self.assertEqual(Fraction(res["R_glob"]["frac"]), best)
            self.assertEqual(res["num_ties"], len(all_k))
            self.assertEqual(res["all_argmin_k"], all_k[:64])
            self.assertEqual(res["active_players"], first_active)

    def test_independent_checker_accepts_valid_and_rejects_5_mutations(self) -> None:
        p_d2 = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 2))
        t_d2 = build_common_scale_tensors([
            lambda x1, x2: (x1 - p_d2[1]) * (Fraction(1) + (x2 - p_d2[2])),
            lambda x0, x2: Fraction(3, 4) * (x2 - p_d2[2]),
            lambda x0, x1: Fraction(-2, 5) * (x0 - p_d2[0]),
        ])
        cert = certify_free_budget_exp3a(
            t_d2, p_d2, d_dim=2, r0=Fraction(1, 16), target_delta=Fraction(1, 140), max_splits=2500
        )
        ver = verify_certificate(cert)
        self.assertTrue(ver["accepted"], msg=str(ver["errors"]))
        mut = run_mutation_suite(cert)
        self.assertTrue(mut["all_5_rejected"], msg=str(mut))
        self.assertEqual(mut["false_accepts"], 0)


if __name__ == "__main__":
    unittest.main()
