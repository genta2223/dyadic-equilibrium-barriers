"""
Unit tests for Cycle 3 (AST assert == 0):
  1. Rational interval arithmetic inclusion soundness (3-player and 4-player, corners & random rational points)
  2. 4-player convex binary-search solver 100% exact match vs naive N^4 Fraction brute-force at b=2, 3
  3. Exact infinite-precision certifier sanity check on Exp 2B
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.run_cycle1 import build_common_scale_tensors
from src.exact_certifier import (
    RationalInterval,
    certify_even_phase_branch,
    eval_regret_interval_3p,
)
from src.exact_convex_solver_4p import (
    OTHER_TRIPLES_4P,
    eval_regret_interval_4p,
    eval_trilinear_exact,
    extract_trilinear_coeffs_4p,
    solve_convex_global_4p,
)
from src.exact_solver import extract_delta_coeffs
from src.game_families import eval_delta


def _make_exp2b_tensors() -> list[list[list[list[Fraction]]]]:
    p = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
    return build_common_scale_tensors([
        lambda x1, x2: (x1 - p[1]) * (Fraction(1) + (x2 - p[2])),
        lambda x0, x2: Fraction(3, 4) * (x2 - p[2]),
        lambda x0, x1: Fraction(-2, 5) * (x0 - p[0]),
    ])


def _make_exp3c_delta_fns():
    p = Fraction(1, 3)
    return [
        lambda x1, x2, x3: (x1 - p) * (Fraction(1) + (x2 - p)) * (Fraction(1) + (x3 - p)),
        lambda x0, x2, x3: Fraction(3, 4) * (x2 - p),
        lambda x0, x1, x3: Fraction(3, 4) * (x3 - p),
        lambda x0, x1, x2: Fraction(-2, 5) * (x0 - p),
    ]


class TestCycle3ExactTools(unittest.TestCase):
    def test_rational_interval_inclusion_3p_and_4p(self) -> None:
        rng = random.Random(20260303)
        tensors = _make_exp2b_tensors()
        coeffs_3p = extract_delta_coeffs(tensors)

        for _ in range(40):
            boxes_3p = []
            for _ax in range(3):
                a = Fraction(rng.randint(0, 15), 16)
                b = Fraction(rng.randint(int(a * 16), 16), 16)
                boxes_3p.append(RationalInterval(a, b))
            box3 = (boxes_3p[0], boxes_3p[1], boxes_3p[2])
            max_iv, reg_ivs = eval_regret_interval_3p(coeffs_3p, box3)

            # Check all 8 corners + 10 random interior rational points
            test_pts = [
                (x0, x1, x2)
                for x0 in (box3[0].lo, box3[0].hi)
                for x1 in (box3[1].lo, box3[1].hi)
                for x2 in (box3[2].lo, box3[2].hi)
            ]
            for _pt in range(10):
                pt = tuple(
                    box3[ax].lo + Fraction(rng.randint(0, 10), 10) * box3[ax].width()
                    for ax in range(3)
                )
                test_pts.append(pt)

            for x in test_pts:
                regs = [
                    max(
                        Fraction(0),
                        (Fraction(1) - x[i]) * eval_delta(tensors[i], i, x),
                        -x[i] * eval_delta(tensors[i], i, x),
                    )
                    for i in range(3)
                ]
                for i in range(3):
                    self.assertTrue(reg_ivs[i].contains(regs[i]))
                self.assertTrue(max_iv.contains(max(regs)))

        # 4-player inclusion check
        fns_4p = _make_exp3c_delta_fns()
        coeffs_4p = extract_trilinear_coeffs_4p(fns_4p)
        for _ in range(25):
            boxes_4p = []
            for _ax in range(4):
                a = Fraction(rng.randint(0, 15), 16)
                b = Fraction(rng.randint(int(a * 16), 16), 16)
                boxes_4p.append(RationalInterval(a, b))
            box4 = (boxes_4p[0], boxes_4p[1], boxes_4p[2], boxes_4p[3])
            iv4 = eval_regret_interval_4p(coeffs_4p, box4)

            for _pt in range(15):
                x = tuple(
                    box4[ax].lo + Fraction(rng.randint(0, 8), 8) * box4[ax].width()
                    for ax in range(4)
                )
                regs = []
                for i in range(4):
                    j, k, l = OTHER_TRIPLES_4P[i]
                    d = eval_trilinear_exact(coeffs_4p[i], x[j], x[k], x[l])
                    regs.append(max(Fraction(0), (Fraction(1) - x[i]) * d, -x[i] * d))
                self.assertTrue(iv4.contains(max(regs)))

    def test_4p_convex_solver_matches_naive_b2_b3(self) -> None:
        fns_4p = _make_exp3c_delta_fns()
        coeffs_4p = extract_trilinear_coeffs_4p(fns_4p)
        for b in (2, 3):
            res = solve_convex_global_4p(fns_4p, (b, b, b, b), max_ties_save=64)
            n = 1 << b
            best: Fraction | None = None
            all_k: list[list[int]] = []
            first_active: list[int] = []
            for k0 in range(n + 1):
                x0 = Fraction(k0, n)
                for k1 in range(n + 1):
                    x1 = Fraction(k1, n)
                    for k2 in range(n + 1):
                        x2 = Fraction(k2, n)
                        for k3 in range(n + 1):
                            x3 = Fraction(k3, n)
                            x = (x0, x1, x2, x3)
                            regs = []
                            for i in range(4):
                                j, k, l = OTHER_TRIPLES_4P[i]
                                d = eval_trilinear_exact(coeffs_4p[i], x[j], x[k], x[l])
                                regs.append(max(Fraction(0), (Fraction(1) - x[i]) * d, -x[i] * d))
                            mr = max(regs)
                            if best is None or mr < best:
                                best = mr
                                all_k = [[k0, k1, k2, k3]]
                                first_active = [i for i, r in enumerate(regs) if r == mr]
                            elif mr == best:
                                all_k.append([k0, k1, k2, k3])
            self.assertEqual(Fraction(res["R_glob"]["frac"]), best)
            self.assertEqual(res["num_ties"], len(all_k))
            self.assertEqual(res["all_argmin_k"], all_k[:64])
            self.assertEqual(res["active_players"], first_active)

    def test_exact_certifier_exp2b(self) -> None:
        tensors = _make_exp2b_tensors()
        p_star = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
        z_star = (Fraction(-1, 3), Fraction(-1, 3), Fraction(-1, 3))
        cert = certify_even_phase_branch(
            tensors, p_star, z_star, r0=Fraction(1, 16), max_splits=2000
        )
        self.assertTrue(cert["infinite_precision_certified"])
        self.assertTrue(cert["stage1_outer"]["certified_positive"])
        self.assertLessEqual(cert["stage3_root_isolation"]["certified_b0"], 10)


if __name__ == "__main__":
    unittest.main()
