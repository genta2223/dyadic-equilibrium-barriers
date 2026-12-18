# Theorem 2 (Arithmetic Equilibrium Selection) & Theorem 3 (Persistent Strategy Discontinuity) — Proof Skeleton

> **Status**: FINAL PRE-PAPER GATE A FROZEN (Internal Research Note — `latex_unlock: false`).

## 1. Setting & Regularity Assumptions
Let $\Gamma$ be an $N$-player 2-action normal-form game with **finitely many isolated rational Nash equilibria** $\mathcal{E} = \{E_0, E_1, \dots, E_{K-1}\} \subset [0, 1]^N \cap \mathbb{Q}^N$ such that every $E_a \in \mathcal{E}$ satisfies:
1. **Interior Support Regularity**: On the active mixed support $S_a = \{i : E_{a,i} \in (0, 1)\}$, the restricted Jacobian $J_{S_a, S_a}(E_a)$ is non-singular ($\det J_{S_a, S_a}(E_a) \ne 0$).
2. **Boundary Strict Complementarity (Quasi-Strictness)**: On every boundary coordinate $i \notin S_a$:
   - If $E_{a,i} = 0$, then $F_i(E_a) < 0$ (strictly bounded above by $-c_i < 0$ on $B_\infty(E_a, r_a) \cap [0,1]^N$).
   - If $E_{a,i} = 1$, then $F_i(E_a) > 0$ (strictly bounded below by $+c_i > 0$ on $B_\infty(E_a, r_a) \cap [0,1]^N$).
3. **Effective Non-Dyadic Dimension**: For each $E_a \in \mathcal{E}$, define $d_a = |\{i : E_{a,i} \notin \mathbb{Z}[1/2]\}|$, minimal dimension $d_* = \min_a d_a$, and minimal-dimension equilibrium set $\mathcal{E}_* = \{E_a \in \mathcal{E} : d_a = d_*\}$.

---

## 2. Theorem 2 (Arithmetic Equilibrium Selection)
Under uncapped bit-budget optimization $\sum_{i=0}^{N-1} b_i = B$ ($b_i \ge 0$):
0. **Degenerate case ($d_* = 0$)**: If $\mathcal{E}$ contains a fully dyadic equilibrium ($d_a = 0$), then $R_B^* = 0$ is achieved exactly for all $B \ge C_{\min} := \min_{E_a : d_a = 0} C(E_a)$.
1. **Localization Reduction ($d_* \ge 1$)**: There exists a certified finite sufficient threshold $B_0$ such that for all $B \ge B_0$, $R_B^* = \min_{E_a \in \mathcal{E}} R_{B, E_a}^*$, where $R_{B, E_a}^*$ is the exact minimum over $\mathcal{G}_b \cap B_\infty(E_a, r_a)$.
2. **Cross-Dimension Exponential Selection ($d_* \ge 1$)**: Every $E_a \notin \mathcal{E}_*$ ($d_a > d_*$) is strictly eliminated for all $B \ge B_0$, leaving $R_B^* = \min_{E_a \in \mathcal{E}_*} R_{B, E_a}^* = \Theta(2^{-B/d_*})$. When $|\mathcal{E}_*| = 1$ (e.g., Exp 5A, `cert_6B_5A.json`, $B_0 = 19$), the unique minimal-dimension equilibrium permanently monopolizes all global optima ($R_B^* = 2^{1-B}/3$).
3. **Same-Dimension Phase Selection ($d_* \ge 1$)**: When $|\mathcal{E}_*| \ge 2$, the global winner at budget $B \ge B_0$ depends only on the residue phase $s = B \bmod (d_* L_*)$, where $L_* = \operatorname{lcm}_{E_a \in \mathcal{E}_*} L_a$.

---

## 3. Theorem 3 (Permanent Periodic Switching & Persistent Strategy Discontinuity)
**Statement**: There exists an explicit fixed 3-player 2-action rational game $\Gamma_{\alpha=8}$ (`Exp 6A`, $\alpha = 8$: $F_1 = 8(y - 1/3 - z/4),\ F_2 = 1/3 + z/3 - x,\ F_3 = -(x - 4/9)(y - 1/2)$) with 3 isolated quasi-strictly regular equilibria $E_0 = (1/3, 1/3, 0)$ ($d=2$, boundary, period 2), $E_1 = (4/9, 5/12, 1/3)$ ($d=3$, interior), and $E_2 = (5/9, 1/2, 2/3)$ ($d=2$, interior, period 6), and a certified sufficient threshold $B_0 = 60$ (`cert_6B_6A_alpha8.json`), such that for **every** sequence of global optimal dyadic strategies $\{x_B^*\}_{B \ge 1}$:
1. **Asymptotic Regret Vanishing**: $R_B^* = \Theta(2^{-B/2}) \to 0$ as $B \to \infty$.
2. **Permanent Periodic Winner Switching**: For all $B \ge B_0 = 60$:
   - If $B \equiv 9 \pmod{12}$, every global optimal strategy $x_B^*$ lies exclusively in $B_\infty(E_0, r_0)$ (unique winning equilibrium $E_0$, with $A_1(E_2)/A_1(E_0) = 5/3 > 1$).
   - If $B \not\equiv 9 \pmod{12}$, every global optimal strategy $x_B^*$ lies exclusively in $B_\infty(E_2, r_2)$ (unique winning equilibrium $E_2$; e.g., $A_1(E_2)/A_1(E_0) = 9/32$ at $s=0$, $15/32$ at $s=7$).
3. **Persistent Strategy Discontinuity (Non-Convergence)**:
   Because every global optimal strategy in $B_\infty(E_a, r_a)$ satisfies $\|x_B^* - E_a\|_\infty \le R_B^* / c_{\mathrm{loc}}^{(a)} = O(2^{-B/2}) \to 0$, we have:
   $$\lim_{k \to \infty} x_{12k + 9}^* = E_0 = \left(\frac{1}{3}, \frac{1}{3}, 0\right), \qquad \lim_{k \to \infty} x_{12k + s}^* = E_2 = \left(\frac{5}{9}, \frac{1}{2}, \frac{2}{3}\right) \quad \forall s \ne 9.$$
   In particular, consecutive budgets $B = 12k + 9$ and $B + 1 = 12k + 10$ (as well as $12k + 8$ and $12k + 9$) jump permanently between $E_0$ and $E_2$, yielding:
   $$\limsup_{B \to \infty} \|x_{B+1}^* - x_B^*\|_\infty = \|E_0 - E_2\|_\infty = \max\left(\left|\frac{1}{3}-\frac{5}{9}\right|,\ \left|\frac{1}{3}-\frac{1}{2}\right|,\ \left|0-\frac{2}{3}\right|\right) = \frac{2}{3} > 0.$$
   Thus, **even as total bit budget $B \to \infty$ and exact Nash regret $R_B^* \to 0$, no global optimal strategy sequence converges** — a macroscopic jump of $\ell_\infty$-size $2/3$ recurs infinitely often every 12 bits.

---

## 4. Separated Proof Architecture (Lemmas T2.1–T2.4)
- **Lemma T2.1 (Multi-Box Outer Lower Bound)**: On $K = [0,1]^N \setminus \bigcup_a B_\infty(E_a, r_a)$, exact rational interval branch-and-bound certifies $\delta_{\mathrm{out}} > 0$. For $B \ge B_{\mathrm{outer}}$, $R_{\mathrm{ub}}(B) < \delta_{\mathrm{out}}$, forcing all global optima into $\bigcup_a B_\infty(E_a, r_a)$.
- **Lemma T2.2 (Exact Boundary & Dyadic Coordinate Locking)**: On $B_\infty(E_a, r_a)$ where boundary $E_{a,i} = 0$ has $F_i \le -c_i < 0$, any $x_i > 0$ implies $R(x)^{d_a+1} \ge \frac{c_i (c_{\mathrm{loc}}^{(a)})^{d_a}}{\prod (2^{c_j} q_j)} 2^{-B}$ (valid for all $b_j \ge 0$ via the two-stage lower bound), which strictly exceeds $R_{\mathrm{ub}}(B)^{d_a+1}$ for $B \ge B_{\mathrm{bnd}}$, locking $x_i = 0$ (and symmetrically $h_i = 0$ on dyadic interior coordinates). The optimal allocation set always contains a **minimal-cost representative allocation** giving $c_i$ bits to each locked coordinate (0 for boundary $0/1$) and the full residual budget $B - C_a$ to non-dyadic coordinates (excess bits on locked coordinates can only be optimal in an exact tie).
- **Lemma T2.3 (Cross-Dimension Exponential Elimination — Separate Lemma)**: For any $E_a$ with $d_a > d_*$, multiplying the $d_a$ two-stage lower bounds $R(x) \ge (c_{\mathrm{loc}}^{(a)} / (2^{c_j} q_j)) 2^{-b_j}$ yields $R(x)^{d_a} \ge \frac{(c_{\mathrm{loc}}^{(a)})^{d_a}}{\prod (2^{c_j} q_j)} 2^{-B}$, strictly exceeding $R_{\mathrm{ub}}(B)^{d_a}$ for all $B \ge B_{\mathrm{elim}}$ via exact integer powers (no roots).
- **Lemma T2.4 (Same-Dimension $d_*$ Phase-Wise Coefficient Comparison — Separate Lemma)**: Within each $E_a \in \mathcal{E}_*$, retaining **all $N$ original deviation payoff functions $D_i(x)$ (including locked players)** on the constrained subspace (avoiding singular reduced Jacobians), Lemma T2.1 + local linear lower bounds + two-stage allocation bounds yield a finite candidate set per phase $s = B \bmod (d_* L_*)$, and exact Sturm sequences on $(0, u_{\mathrm{cert}}]$ certify the strict winner between $E_0$ and $E_2$ for each phase $s \in \{0, \dots, 11\}$.

---

## 5. Mandatory Precision & Scope Caveats (記述地雷の封印)
1. **Pre-Asymptotic vs Global Switching ($B = 21$ vs $B \ge 60$)**: At $B = 21$ ($21 \bmod 12 = 9$) in Exp 6A ($\alpha = 8$), $E_0$ already beats $E_2$ locally ($R_{21, E_0}^* = 57/262144 < R_{21, E_2}^* = 569/1572864$, ratio $569/342 \approx 1.6637$), while the pre-asymptotic $d=3$ equilibrium $E_1$ ($3625/18874368$) still barely leads globally. Global sole-winner switching between $E_0$ and $E_2$ is certified for all $B \ge B_0 = 60$ (e.g., $B = 69, 81, 93, \dots$).
2. **Sufficient vs Minimal Thresholds**: The certified thresholds $B_0 = 19$ (`5A`), $B_0 = 53$ (`5B_alpha1`), and $B_0 = 60$ (`6A_alpha8`) are **certified sufficient thresholds** (proof-valid for all $B \ge B_0$), NOT claimed minimal onset thresholds.
3. **Payoff Scaling & Strategic Equivalence**: Multiplying $F_1$ by $\alpha = 8$ preserves the Nash equilibrium set $\mathcal{E}$ while reweighting player 0's regret inside $\max_i \operatorname{regret}_i(x)$. Therefore, Theorem 3 is stated strictly as an **intrinsic property of a fixed single game ($\Gamma_{\alpha=8}$)**, NOT as a strategic-equivalence invariant across arbitrary positive rescalings.
4. **Outer Leaf Count Difference (Exp 6A vs Exp 6B)**: Exp 6A uses `target_delta = 1/8000` (`312–317` leaves, $\delta_{\mathrm{out}} \approx 1.25 \times 10^{-4}$) to trigger fast 3-box pruning during finite-$B$ exploration ($B = 15..30$), whereas Exp 6B uses `target_delta = 1/20000` (`277` leaves) to keep the independently verified JSON certificates compact and fast while still certifying $B \ge B_0$. Both are 100% sound exact lower bounds.
