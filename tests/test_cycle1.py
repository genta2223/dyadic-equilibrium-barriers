"""
Unit tests for Cycle 1 solver utilities (AST assert == 0).
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cycle1_solver import (
    compute_asymmetric_lattice_distance,
    solve_3rd_order_expansion,
    solve_anisotropic_grid,
)
from src.game_families import eval_delta, make_linear_delta_fns


def build_unnormalized_tensors(
    delta_fns: list,
) -> list[list[list[list[Fraction]]]]:
    tensors = []
    for i in range(3):
        u = [[[Fraction(0) for _ in range(2)] for _ in range(2)] for _ in range(2)]
        for a0 in range(2):
            for a1 in range(2):
                for a2 in range(2):
                    if i == 0 and a0 == 1:
                        u[a0][a1][a2] = delta_fns[0](Fraction(a1), Fraction(a2))
                    elif i == 1 and a1 == 1:
                        u[a0][a1][a2] = delta_fns[1](Fraction(a0), Fraction(a2))
                    elif i == 2 and a2 == 1:
                        u[a0][a1][a2] = delta_fns[2](Fraction(a0), Fraction(a1))
        tensors.append(u)
    return tensors


class TestCycle1Solver(unittest.TestCase):
    def test_anisotropic_grid_matches_naive(self) -> None:
        p_star = (Fraction(1, 3), Fraction(2, 5), Fraction(3, 7))
        jac = [
            [Fraction(0), Fraction(1), Fraction(1, 2)],
            [Fraction(0), Fraction(0), Fraction(1)],
            [Fraction(-1), Fraction(0), Fraction(0)],
        ]
        tensors = build_unnormalized_tensors(make_linear_delta_fns(p_star, jac))
        b_tuple = (2, 3, 2)
        res = solve_anisotropic_grid(tensors, p_star, b_tuple)

        n0, n1, n2 = 4, 8, 4
        best: Fraction | None = None
        ties = 0
        for k0 in range(n0 + 1):
            x0 = Fraction(k0, n0)
            for k1 in range(n1 + 1):
                x1 = Fraction(k1, n1)
                for k2 in range(n2 + 1):
                    x2 = Fraction(k2, n2)
                    x = (x0, x1, x2)
                    mr = max(
                        max(Fraction(0), (Fraction(1) - x[i]) * eval_delta(tensors[i], i, x), -x[i] * eval_delta(tensors[i], i, x))
                        for i in range(3)
                    )
                    if best is None or mr < best:
                        best = mr
                        ties = 1
                    elif mr == best:
                        ties += 1
        self.assertEqual(Fraction(res["R_glob"]["frac"]), best)
        self.assertEqual(res["num_ties"], ties)

    def test_asymmetric_lattice_distance(self) -> None:
        p_star = (Fraction(3, 7), Fraction(3, 7), Fraction(4, 9))
        jac = [
            [Fraction(0), Fraction(1), Fraction(3, 4)],
            [Fraction(0), Fraction(0), Fraction(1)],
            [Fraction(-1), Fraction(0), Fraction(0)],
        ]
        res = compute_asymmetric_lattice_distance(jac, p_star, 16, z_radius=4)
        self.assertGreater(Fraction(res["L_q"]["frac"]), Fraction(0))

    def test_3rd_order_expansion(self) -> None:
        a, b, c = Fraction(1, 3), Fraction(-2, 5), Fraction(4, 7)
        qs = (4, 16, 64)
        rs = tuple(a / q + b / (q * q) + c / (q * q * q) for q in qs)
        solved = solve_3rd_order_expansion(qs, rs)
        self.assertEqual(solved, (a, b, c))
        q4 = 256
        pred4 = solved[0] / q4 + solved[1] / (q4 * q4) + solved[2] / (q4 * q4 * q4)
        exact4 = a / q4 + b / (q4 * q4) + c / (q4 * q4 * q4)
        self.assertEqual(pred4 - exact4, Fraction(0))


if __name__ == "__main__":
    unittest.main()
