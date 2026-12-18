"""
Cycle 0 (PURE DISCOVERY): 60-game family generator & exact boundary equilibrium auditor.
All payoffs are represented as exact fractions.Fraction and normalized to [0, 1].
AST assert count: 0 (no assert statements).
"""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
from typing import Any


def _frac_to_str(val: Fraction) -> str:
    return f"{val.numerator}/{val.denominator}"


def _str_to_frac(s: str) -> Fraction:
    return Fraction(s)


def build_tensor_from_delta_fn(
    delta_fns: list[Any],
) -> list[list[list[list[Fraction]]]]:
    """
    Build 3-player 2-action payoff tensor U[i][a0][a1][a2] from delta_i(x_{-i})
    by setting U[i](0, a_{-i}) = 0 and U[i](1, a_{-i}) = delta_i(a_{-i}),
    then normalizing each player's 8 entries to exact [0, 1].
    """
    tensors: list[list[list[list[Fraction]]]] = []
    for i in range(3):
        u = [
            [[Fraction(0) for _ in range(2)] for _ in range(2)]
            for _ in range(2)
        ]
        for a0 in range(2):
            for a1 in range(2):
                for a2 in range(2):
                    if i == 0:
                        val = delta_fns[0](Fraction(a1), Fraction(a2)) if a0 == 1 else Fraction(0)
                    elif i == 1:
                        val = delta_fns[1](Fraction(a0), Fraction(a2)) if a1 == 1 else Fraction(0)
                    else:
                        val = delta_fns[2](Fraction(a0), Fraction(a1)) if a2 == 1 else Fraction(0)
                    u[a0][a1][a2] = val

        flat = [u[a0][a1][a2] for a0 in range(2) for a1 in range(2) for a2 in range(2)]
        u_min = min(flat)
        u_max = max(flat)
        span = u_max - u_min
        if span == 0:
            raise ValueError(f"Degenerate payoff tensor for player {i}: span is 0")

        u_norm = [
            [
                [(u[a0][a1][a2] - u_min) / span for a2 in range(2)]
                for a1 in range(2)
            ]
            for a0 in range(2)
        ]
        tensors.append(u_norm)
    return tensors


def eval_delta(
    u: list[list[list[Fraction]]],
    player: int,
    x: tuple[Fraction, Fraction, Fraction],
) -> Fraction:
    """Exact expected payoff difference Delta_i(x_{-i}) = u_i(1, x_{-i}) - u_i(0, x_{-i})."""
    x0, x1, x2 = x
    if player == 0:
        w1 = [Fraction(1) - x1, x1]
        w2 = [Fraction(1) - x2, x2]
        total = Fraction(0)
        for a1 in range(2):
            for a2 in range(2):
                total += w1[a1] * w2[a2] * (u[1][a1][a2] - u[0][a1][a2])
        return total
    if player == 1:
        w0 = [Fraction(1) - x0, x0]
        w2 = [Fraction(1) - x2, x2]
        total = Fraction(0)
        for a0 in range(2):
            for a2 in range(2):
                total += w0[a0] * w2[a2] * (u[a0][1][a2] - u[a0][0][a2])
        return total
    w0 = [Fraction(1) - x0, x0]
    w1 = [Fraction(1) - x1, x1]
    total = Fraction(0)
    for a0 in range(2):
        for a1 in range(2):
            total += w0[a0] * w1[a1] * (u[a0][a1][1] - u[a0][a1][0])
    return total


def audit_game_invariants(
    tensors: list[list[list[list[Fraction]]]],
    p_star: tuple[Fraction, Fraction, Fraction],
) -> dict[str, Any]:
    """
    Verify:
      1. Invariant A: min(U_i) == 0 and max(U_i) == 1 for all i.
      2. Invariant B: Delta_i(p_{-i}^*) == 0 for all i.
      3. Boundary audit: count pure-strategy NE (8 vertices) and edge NE (12 edges).
    """
    for i in range(3):
        flat = [
            tensors[i][a0][a1][a2]
            for a0 in range(2)
            for a1 in range(2)
            for a2 in range(2)
        ]
        if min(flat) != Fraction(0) or max(flat) != Fraction(1):
            raise ValueError(f"Invariant A failed for player {i}: min={min(flat)}, max={max(flat)}")

    for i in range(3):
        d = eval_delta(tensors[i], i, p_star)
        if d != Fraction(0):
            raise ValueError(f"Invariant B failed for player {i}: Delta_i(p*)={d}")

    # 8 pure-strategy vertices
    pure_ne: list[tuple[int, int, int]] = []
    for a0 in range(2):
        for a1 in range(2):
            for a2 in range(2):
                x = (Fraction(a0), Fraction(a1), Fraction(a2))
                ok = True
                for i, ai in enumerate((a0, a1, a2)):
                    d = eval_delta(tensors[i], i, x)
                    if ai == 1 and d < 0:
                        ok = False
                        break
                    if ai == 0 and d > 0:
                        ok = False
                        break
                if ok:
                    pure_ne.append((a0, a1, a2))

    # 12 edges: 1 player mixes in (0, 1), 2 players are pure in {0, 1}
    edge_ne_count = 0
    for mix_player in range(3):
        other_players = [p for p in range(3) if p != mix_player]
        for b0 in range(2):
            for b1 in range(2):
                # Construct x(t) for t in (0, 1)
                def make_x(t: Fraction) -> tuple[Fraction, Fraction, Fraction]:
                    vals = [Fraction(0), Fraction(0), Fraction(0)]
                    vals[mix_player] = t
                    vals[other_players[0]] = Fraction(b0)
                    vals[other_players[1]] = Fraction(b1)
                    return (vals[0], vals[1], vals[2])

                # Mixing player must be indifferent
                d_mix = eval_delta(tensors[mix_player], mix_player, make_x(Fraction(1, 2)))
                if d_mix != 0:
                    continue

                # Linear constraints on t in (0, 1) for the other two players
                lo = Fraction(0)
                hi = Fraction(1)
                feasible = True
                for idx, op in enumerate(other_players):
                    fixed_bit = b0 if idx == 0 else b1
                    d_at_0 = eval_delta(tensors[op], op, make_x(Fraction(0)))
                    d_at_1 = eval_delta(tensors[op], op, make_x(Fraction(1)))
                    slope = d_at_1 - d_at_0
                    # Need d(t) >= 0 if fixed_bit == 1 else d(t) <= 0
                    if fixed_bit == 0:
                        d_at_0 = -d_at_0
                        slope = -slope
                    # Now need slope * t + d_at_0 >= 0
                    if slope == 0:
                        if d_at_0 < 0:
                            feasible = False
                            break
                    elif slope > 0:
                        bound = -d_at_0 / slope
                        if bound > lo:
                            lo = bound
                    else:
                        bound = -d_at_0 / slope
                        if bound < hi:
                            hi = bound

                if feasible and lo < hi:
                    # Check open interval (0, 1) intersection with [lo, hi]
                    if max(lo, Fraction(0)) < min(hi, Fraction(1)):
                        edge_ne_count += 1
                    elif lo == hi and Fraction(0) < lo < Fraction(1):
                        edge_ne_count += 1

    return {
        "pure_ne_count": len(pure_ne),
        "edge_ne_count": edge_ne_count,
        "boundary_ne_total": len(pure_ne) + edge_ne_count,
    }


def make_linear_delta_fns(
    p_star: tuple[Fraction, Fraction, Fraction],
    jac: list[list[Fraction]],
    eta: tuple[Fraction, Fraction, Fraction] = (Fraction(0), Fraction(0), Fraction(0)),
) -> list[Any]:
    """
    Create delta_i(x_{-i}) = J[i, j]*(x_j - p_j^*) + J[i, k]*(x_k - p_k^*)
                             + eta[i]*(x_j - p_j^*)*(x_k - p_k^*).
    """
    p0, p1, p2 = p_star

    def d0(x1: Fraction, x2: Fraction) -> Fraction:
        return (
            jac[0][1] * (x1 - p1)
            + jac[0][2] * (x2 - p2)
            + eta[0] * (x1 - p1) * (x2 - p2)
        )

    def d1(x0: Fraction, x2: Fraction) -> Fraction:
        return (
            jac[1][0] * (x0 - p0)
            + jac[1][2] * (x2 - p2)
            + eta[1] * (x0 - p0) * (x2 - p2)
        )

    def d2(x0: Fraction, x1: Fraction) -> Fraction:
        return (
            jac[2][0] * (x0 - p0)
            + jac[2][1] * (x1 - p1)
            + eta[2] * (x0 - p0) * (x1 - p1)
        )

    return [d0, d1, d2]


def generate_all_60_games() -> list[dict[str, Any]]:
    games: list[dict[str, Any]] = []

    j_c1 = [
        [Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(-1), Fraction(0), Fraction(0)],
    ]
    j_c2 = [
        [Fraction(0), Fraction(1), Fraction(-1, 3)],
        [Fraction(-1, 3), Fraction(0), Fraction(1)],
        [Fraction(-1), Fraction(1, 3), Fraction(0)],
    ]
    j_c3 = [
        [Fraction(0), Fraction(1), Fraction(-9, 10)],
        [Fraction(-9, 10), Fraction(0), Fraction(1)],
        [Fraction(-1), Fraction(9, 10), Fraction(0)],
    ]

    # Group A: 12 games (q in {3,5,7,9,11,13}, 2 numerators each)
    for q in [3, 5, 7, 9, 11, 13]:
        for num in [1, q // 2]:
            a = Fraction(num, q)
            p_star = (a, a, a)
            tensors = build_tensor_from_delta_fn(make_linear_delta_fns(p_star, j_c1))
            audit = audit_game_invariants(tensors, p_star)
            games.append({
                "id": f"A_q{q}_n{num}",
                "group": "A",
                "variant": "basic_cyclic",
                "p_star": [_frac_to_str(v) for v in p_star],
                "jacobian": [[_frac_to_str(v) for v in row] for row in j_c1],
                "eta": ["0/1", "0/1", "0/1"],
                "tensors": [
                    [[[_frac_to_str(v) for v in row] for row in mat] for mat in u]
                    for u in tensors
                ],
                "audit": audit,
            })

    # Group B: 6 games (dyadic rational equilibria)
    dyadic_targets = [
        ("B_1_4_sym", (Fraction(1, 4), Fraction(1, 4), Fraction(1, 4))),
        ("B_3_8_sym", (Fraction(3, 8), Fraction(3, 8), Fraction(3, 8))),
        ("B_1_2_sym", (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2))),
        ("B_mixed_1", (Fraction(1, 4), Fraction(3, 8), Fraction(5, 8))),
        ("B_mixed_2", (Fraction(1, 8), Fraction(3, 4), Fraction(5, 8))),
        ("B_mixed_3", (Fraction(3, 4), Fraction(1, 2), Fraction(1, 4))),
    ]
    for gid, p_star in dyadic_targets:
        tensors = build_tensor_from_delta_fn(make_linear_delta_fns(p_star, j_c1))
        audit = audit_game_invariants(tensors, p_star)
        games.append({
            "id": gid,
            "group": "B",
            "variant": "dyadic_control",
            "p_star": [_frac_to_str(v) for v in p_star],
            "jacobian": [[_frac_to_str(v) for v in row] for row in j_c1],
            "eta": ["0/1", "0/1", "0/1"],
            "tensors": [
                [[[_frac_to_str(v) for v in row] for row in mat] for mat in u]
                for u in tensors
            ],
            "audit": audit,
        })

    # Group C: 18 games (q in {3,5,7,9,11,13} x 3 Jacobian structures)
    c_variants = [
        ("C1_unfrustrated", j_c1),
        ("C2_skew_coupled", j_c2),
        ("C3_ill_conditioned", j_c3),
    ]
    for q in [3, 5, 7, 9, 11, 13]:
        a = Fraction(1, q)
        p_star = (a, a, a)
        for vname, jac in c_variants:
            tensors = build_tensor_from_delta_fn(make_linear_delta_fn_safe(p_star, jac))
            audit = audit_game_invariants(tensors, p_star)
            games.append({
                "id": f"C_q{q}_{vname}",
                "group": "C",
                "variant": vname,
                "p_star": [_frac_to_str(v) for v in p_star],
                "jacobian": [[_frac_to_str(v) for v in row] for row in jac],
                "eta": ["0/1", "0/1", "0/1"],
                "tensors": [
                    [[[_frac_to_str(v) for v in row] for row in mat] for mat in u]
                    for u in tensors
                ],
                "audit": audit,
            })

    # Group D: 12 games (q in {5,7,9,11} x eta in {0, +1, -1})
    for q in [5, 7, 9, 11]:
        a = Fraction(1, q)
        p_star = (a, a, a)
        for eta_val, ename in [(0, "eta0"), (1, "eta_pos1"), (-1, "eta_neg1")]:
            eta_vec = (Fraction(eta_val), Fraction(eta_val), Fraction(eta_val))
            tensors = build_tensor_from_delta_fn(make_linear_delta_fns(p_star, j_c1, eta_vec))
            audit = audit_game_invariants(tensors, p_star)
            games.append({
                "id": f"D_q{q}_{ename}",
                "group": "D",
                "variant": ename,
                "p_star": [_frac_to_str(v) for v in p_star],
                "jacobian": [[_frac_to_str(v) for v in row] for row in j_c1],
                "eta": [_frac_to_str(v) for v in eta_vec],
                "tensors": [
                    [[[_frac_to_str(v) for v in row] for row in mat] for mat in u]
                    for u in tensors
                ],
                "audit": audit,
            })

    # Group E: 12 games (6 heterogeneous odd-denominator tuples x 2 variants)
    hetero_tuples = [
        ("E_3_5_7", (Fraction(1, 3), Fraction(2, 5), Fraction(3, 7))),
        ("E_3_5_9", (Fraction(1, 3), Fraction(1, 5), Fraction(2, 9))),
        ("E_5_7_11", (Fraction(2, 5), Fraction(3, 7), Fraction(5, 11))),
        ("E_3_7_13", (Fraction(1, 3), Fraction(3, 7), Fraction(4, 13))),
        ("E_5_9_13", (Fraction(2, 5), Fraction(4, 9), Fraction(6, 13))),
        ("E_3_11_13", (Fraction(1, 3), Fraction(4, 11), Fraction(5, 13))),
    ]
    for eid, p_star in hetero_tuples:
        for vname, jac in [("E1_unfrustrated", j_c1), ("E2_skew_coupled", j_c2)]:
            tensors = build_tensor_from_delta_fn(make_linear_delta_fns(p_star, jac))
            audit = audit_game_invariants(tensors, p_star)
            games.append({
                "id": f"{eid}_{vname}",
                "group": "E",
                "variant": vname,
                "p_star": [_frac_to_str(v) for v in p_star],
                "jacobian": [[_frac_to_str(v) for v in row] for row in jac],
                "eta": ["0/1", "0/1", "0/1"],
                "tensors": [
                    [[[_frac_to_str(v) for v in row] for row in mat] for mat in u]
                    for u in tensors
                ],
                "audit": audit,
            })

    return games


def make_linear_delta_fn_safe(
    p_star: tuple[Fraction, Fraction, Fraction],
    jac: list[list[Fraction]],
) -> list[Any]:
    return make_linear_delta_fns(p_star, jac)


def write_cycle0_manifest(output_path: Path) -> dict[str, Any]:
    games = generate_all_60_games()
    boundary_nonzero = [g["id"] for g in games if g["audit"]["boundary_ne_total"] != 0]
    if len(games) != 60:
        raise ValueError(f"Expected 60 games, got {len(games)}")
    if boundary_nonzero:
        raise ValueError(f"Boundary NE found in games: {boundary_nonzero}")

    manifest = {
        "cycle": "Cycle 0 (PURE DISCOVERY)",
        "total_games": len(games),
        "grid_resolutions_b": [2, 3, 4, 5, 6, 7],
        "predictions": {
            "DEB0-P01": "Dyadic equilibria (Group B) achieve R_b_glob == 0 for b >= 3.",
            "DEB0-P02": "Odd-denominator equilibria (Groups A/C/D/E) exhibit strictly positive R_b_glob = Omega(2^-b) with ord_q(2) periodicity.",
            "DEB0-P03": "Group C shows >= 1.5x structural gap in 2^b * R_b_glob across identical-p* games with different Jacobians.",
            "DEB0-P04": "Local linearized lower bound L_b_lin captures >= 50% of R_b_glob in >= 80% of non-trivial cells.",
            "DEB0-P05": "Group D quadratic terms decay at O(2^-b) relative to linear terms; Group E heterogeneous denominators elevate baseline regret.",
        },
        "boundary_audit_summary": {
            "total_games_audited": len(games),
            "games_with_zero_boundary_ne": len(games) - len(boundary_nonzero),
            "games_with_nonzero_boundary_ne": boundary_nonzero,
        },
        "games": games,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "cycle0_manifest.json"
    m = write_cycle0_manifest(out)
    print(f"Generated {m['total_games']} games. Zero-boundary-NE: {m['boundary_audit_summary']['games_with_zero_boundary_ne']}/{m['total_games']}")
