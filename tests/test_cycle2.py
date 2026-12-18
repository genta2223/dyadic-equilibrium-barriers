"""
Unit tests for exact_convex_solver.py (AST assert == 0).
Verifies 100% exact match against naive Fraction brute-force for R_glob, num_ties, and active_players.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.exact_convex_solver import solve_convex_global
from src.game_families import eval_delta, make_linear_delta_fns
from tests.test_cycle1 import build_unnormalized_tensors


class TestExactConvexSolver(unittest.TestCase):
    def _check_against_naive(
        self,
        tensors: list[list[list[list[Fraction]]]],
        b_tuple: tuple[int, int, int],
    ) -> None:
        res = solve_convex_global(tensors, b_tuple)
        n0, n1, n2 = (1 << b_tuple[0]), (1 << b_tuple[1]), (1 << b_tuple[2])
        best: Fraction | None = None
        ties = 0
        first_active: list[int] = []
        for k0 in range(n0 + 1):
            x0 = Fraction(k0, n0)
            for k1 in range(n1 + 1):
                x1 = Fraction(k1, n1)
                for k2 in range(n2 + 1):
                    x2 = Fraction(k2, n2)
                    x = (x0, x1, x2)
                    regs = [
                        max(
                            Fraction(0),
                            (Fraction(1) - x[i]) * eval_delta(tensors[i], i, x),
                            -x[i] * eval_delta(tensors[i], i, x),
                        )
                        for i in range(3)
                    ]
                    mr = max(regs)
                    if best is None or mr < best:
                        best = mr
                        ties = 1
                        first_active = [i for i, r in enumerate(regs) if r == mr]
                    elif mr == best:
                        ties += 1
        self.assertEqual(Fraction(res["R_glob"]["frac"]), best)
        self.assertEqual(res["num_ties"], ties)
        self.assertEqual(res["active_players"], first_active)

    def test_isotropic_b2_b3_b4(self) -> None:
        p_star = (Fraction(3, 7), Fraction(3, 7), Fraction(4, 9))
        jac = [
            [Fraction(0), Fraction(1), Fraction(3, 4)],
            [Fraction(0), Fraction(0), Fraction(1)],
            [Fraction(-1), Fraction(0), Fraction(0)],
        ]
        tensors = build_unnormalized_tensors(make_linear_delta_fns(p_star, jac))
        for b in (2, 3, 4):
            self._check_against_naive(tensors, (b, b, b))

    def test_anisotropic_B6_B9_B12(self) -> None:
        p_star = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 2))
        jac = [
            [Fraction(0), Fraction(1), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(1)],
            [Fraction(-1), Fraction(0), Fraction(0)],
        ]
        tensors = build_unnormalized_tensors(make_linear_delta_fns(p_star, jac))
        for bt in [(2, 2, 2), (1, 2, 3), (3, 3, 3), (2, 3, 4), (3, 4, 5), (2, 4, 6), (4, 4, 4)]:
            self._check_against_naive(tensors, bt)


if __name__ == "__main__":
    unittest.main()
