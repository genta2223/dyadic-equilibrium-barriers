"""
Unit tests for exact_solver.py: verifies 100% exact match against naive Fraction brute-force
for b=2 and b=3.
AST assert count: 0 (uses unittest.TestCase methods, no assert statements).
"""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.exact_solver import compute_local_linearized_bound, solve_exact_grid
from src.game_families import (
    build_tensor_from_delta_fn,
    eval_delta,
    make_linear_delta_fns,
)


def naive_fraction_grid_search(
    tensors: list[list[list[list[Fraction]]]],
    b: int,
) -> tuple[Fraction, list[int]]:
    n = 1 << b
    best_reg: Fraction | None = None
    best_k = [0, 0, 0]
    for k0 in range(n + 1):
        x0 = Fraction(k0, n)
        for k1 in range(n + 1):
            x1 = Fraction(k1, n)
            for k2 in range(n + 1):
                x2 = Fraction(k2, n)
                x = (x0, x1, x2)
                max_r = Fraction(0)
                for i in range(3):
                    d = eval_delta(tensors[i], i, x)
                    r = max(Fraction(0), (Fraction(1) - x[i]) * d, -x[i] * d)
                    if r > max_r:
                        max_r = r
                if best_reg is None or max_r < best_reg:
                    best_reg = max_r
                    best_k = [k0, k1, k2]
    return (best_reg if best_reg is not None else Fraction(0)), best_k


class TestExactSolver(unittest.TestCase):
    def test_exact_match_b2_b3_cyclic(self) -> None:
        p_star = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
        jac = [
            [Fraction(0), Fraction(1), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(1)],
            [Fraction(-1), Fraction(0), Fraction(0)],
        ]
        tensors = build_tensor_from_delta_fn(make_linear_delta_fns(p_star, jac))
        for b in (2, 3):
            res = solve_exact_grid(tensors, p_star, b)
            naive_r, naive_k = naive_fraction_grid_search(tensors, b)
            self.assertEqual(Fraction(res["R_b_glob"]["frac"]), naive_r)
            self.assertEqual(res["argmin_k"], naive_k)
            self.assertTrue(res["used_int64"])

    def test_exact_match_b2_b3_bilinear(self) -> None:
        p_star = (Fraction(2, 5), Fraction(3, 7), Fraction(4, 11))
        jac = [
            [Fraction(0), Fraction(1), Fraction(-1, 3)],
            [Fraction(-1, 3), Fraction(0), Fraction(1)],
            [Fraction(-1), Fraction(1, 3), Fraction(0)],
        ]
        eta = (Fraction(1), Fraction(-1), Fraction(1))
        tensors = build_tensor_from_delta_fn(make_linear_delta_fns(p_star, jac, eta))
        for b in (2, 3):
            res = solve_exact_grid(tensors, p_star, b)
            naive_r, naive_k = naive_fraction_grid_search(tensors, b)
            self.assertEqual(Fraction(res["R_b_glob"]["frac"]), naive_r)
            self.assertEqual(res["argmin_k"], naive_k)

    def test_dyadic_zero_regret(self) -> None:
        p_star = (Fraction(1, 4), Fraction(3, 8), Fraction(5, 8))
        jac = [
            [Fraction(0), Fraction(1), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(1)],
            [Fraction(-1), Fraction(0), Fraction(0)],
        ]
        tensors = build_tensor_from_delta_fn(make_linear_delta_fns(p_star, jac))
        res = solve_exact_grid(tensors, p_star, 3)
        self.assertEqual(Fraction(res["R_b_glob"]["frac"]), Fraction(0))
        lin = compute_local_linearized_bound(jac, p_star, 3)
        self.assertEqual(Fraction(lin["L_b_lin"]["frac"]), Fraction(0))


if __name__ == "__main__":
    unittest.main()
