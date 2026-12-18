# Theorem 2 (Arithmetic Equilibrium Selection) & Permanent Periodic Switching — Proof Skeleton

> **Status**: PROOF FREEZE (Internal Research Note — NOT a paper/LaTeX draft).

## 1. Setting & Regularity Assumptions
Let $\Gamma$ be an $N$-player 2-action normal-form game with finitely many isolated Nash equilibria $\mathcal{E} = \{E_0, E_1, \dots, E_{K-1}\} \subset [0, 1]^N$ such that every $E_a \in \mathcal{E}$ is **quasi-strictly regular**:
1. **Interior Coordinates ($S_a = \{i : E_{a,i} \in (0, 1)\}$)**: The restricted Jacobian $J_{S_a, S_a}(E_a)$ on the active mixed support $S_a$ is non-singular ($\det J_{S_a, S_a}(E_a) \ne 0$).
2. **Boundary Coordinates ($i \notin S_a$, i.e., $E_{a,i} \in \{0, 1\}$)**: The off-support payoff difference is strictly favorable:
   - If $E_{a,i} = 0$, then $F_i(E_a) < 0$ (strictly bounded away from $0$ by $-c_i < 0$ on $B_\infty(E_a, r_a)$).
   - If $E_{a,i} = 1$, then $F_i(E_a) > 0$ (strictly bounded away from $0$ by $+c_i > 0$ on $B_\infty(E_a, r_a)$).
3. **Effective Non-Dyadic Dimension**: For each $E_a \in \mathcal{E}$, let $d_a = |\{i : E_{a,i} \notin \mathbb{Z}[1/2]\}|$ and $d_* = \min_{a} d_a$. Let $\mathcal{E}_* = \{E_a \in \mathcal{E} : d_a = d_*\}$ be the minimal-dimension equilibrium set.

---

## 2. Theorem 2 (Arithmetic Equilibrium Selection)
Under uncapped bit-budget optimization $\sum_{i=0}^{N-1} b_i = B$ ($b_i \ge 0$), there exists a finite threshold $B_0$ such that for all $B \ge B_0$:
1. **Reduction to Local Equilibrium Minima**:
   $$R_B^* = \min_{E_a \in \mathcal{E}} R_{B, E_a}^*,$$
   where $R_{B, E_a}^* = \min_{\sum b_i = B} \min_{x \in \mathcal{G}_b \cap B_\infty(E_a, r_a)} R(x)$.
2. **Exponential Elimination of Higher-Dimension Equilibria**:
   Every equilibrium $E_a \notin \mathcal{E}_*$ ($d_a > d_*$) is strictly eliminated for all $B \ge B_0$:
   $$R_B^* = \min_{E_a \in \mathcal{E}_*} R_{B, E_a}^* = \Theta(2^{-B / d_*}), \qquad R_{B, E_{\mathrm{high}}}^* \ge c_{\mathrm{high}} 2^{-B / d_{\mathrm{high}}} \gg R_B^*.$$
   In particular, if $|\mathcal{E}_*| = 1$ (e.g., Exp 5A where $E_1$ is the unique $d_* = 1$ equilibrium), the unique minimal-dimension equilibrium **permanently monopolizes** the global optimum for all $B \ge B_0$.
3. **Corollary (Permanent Periodic Equilibrium Switching for $|\mathcal{E}_*| \ge 2$)**:
   When two or more equilibria share the minimal effective dimension $d_*$ with distinct arithmetic periods (e.g., Exp 6A $\alpha = 8$: boundary $E_0$ of period 2 vs interior $E_2$ of period 6, both with $d_* = 2$), the global winner is a **non-constant periodic function of $B \bmod L_*$** ($L_* = \operatorname{lcm}_{E_a \in \mathcal{E}_*} L_a$, here $L_* = 12$ in $B$-space) that **permanently alternates** between equilibria for all infinitely many $B \ge B_0$.

---

## 3. Proof Skeleton (4 Lemmas)

### Lemma T2.1 (Multi-Box Outer Compact Lower Bound)
For pairwise disjoint small boxes $B_\infty(E_a, r_a)$, the compact complement $K = [0,1]^N \setminus \bigcup_{a} B_\infty(E_a, r_a)$ contains no Nash equilibria, so $\delta_{\mathrm{out}} := \min_{x \in K} R(x) > 0$. Whenever a constructive upper bound $R_{\mathrm{ub}}(B) \le K_{\mathrm{ub}} 2^{-B/d_*} < \delta_{\mathrm{out}}$ holds ($B \ge B_{\mathrm{outer}}$), every global minimizer lies inside $\bigcup_a B_\infty(E_a, r_a)$, proving $R_B^* = \min_a R_{B, E_a}^*$.

### Lemma T2.2 (Exact Boundary-Coordinate Locking)
For a boundary equilibrium $E_a$ with $E_{a,i} = 0$ and $F_i(x) \le -c_i < 0$ on $B_\infty(E_a, r_a)$, any lattice point $x \in \mathcal{G}_b \cap B_\infty(E_a, r_a)$ with $x_i > 0$ satisfies $x_i \ge 2^{-b_i}$, hence $R(x) \ge \operatorname{regret}_i(x) \ge c_i 2^{-b_i}$. Combining this with the $d_a$ non-dyadic coordinate lower bounds $R(x) \ge (c_{\mathrm{loc}}^{(a)} / q_j) 2^{-b_j}$ yields by multiplication:
$$R(x)^{d_a + 1} \ge \frac{c_i (c_{\mathrm{loc}}^{(a)})^{d_a}}{\prod_{j \in \mathrm{nd}(a)} q_j} 2^{-B} \implies R(x) = \Omega\big(2^{-B / (d_a + 1)}\big).$$
Since $d_a + 1 > d_*$, for all $B \ge B_{\mathrm{bnd}}$ (certified via exact rational integer powers with zero roots), $x_i > 0$ is impossible, locking $x_i = 0$ ($b_i = 0$) identically. The identical argument locks any dyadic interior coordinate $E_{a,i} = a_i / 2^{c_i}$ to $h_i = 0$ ($b_i = c_i$) for all $B \ge B_{\mathrm{dyad}}$.

### Lemma T2.3 (Exponential Elimination of High-Dimension Equilibria)
For any $E_a$ with $d_a > d_*$ non-dyadic coordinates of odd denominators $q_j$, multiplying the $d_a$ local linear lower bounds $R(x) \ge (c_{\mathrm{loc}}^{(a)} / q_j) 2^{-b_j}$ over $j \in \mathrm{nd}(a)$ (using $\sum_{j \in \mathrm{nd}(a)} b_j \le B$) yields:
$$R(x)^{d_a} \ge \frac{(c_{\mathrm{loc}}^{(a)})^{d_a}}{\prod_{j \in \mathrm{nd}(a)} q_j} 2^{-B}.$$
Comparing against $R_{\mathrm{ub}}(B) \le K_{\mathrm{ub}} 2^{-B/d_*}$ by raising both sides to the integer power $d_a d_*$ gives an explicit exact rational threshold $B_{\mathrm{elim}}$ beyond which $R_{B, E_a}^* > R_{\mathrm{ub}}(B)$ holds for all $B \ge B_{\mathrm{elim}}$.

### Lemma T2.4 (All-Phase Sturm Comparison within $\mathcal{E}_*$)
For each residue phase $s = B \bmod (d_* L_*)$, write $m = \lfloor B / d_* \rfloor$, $u = 2^{-m}$. Within each $E_a \in \mathcal{E}_*$, boundary and dyadic coordinates are locked, and Theorem 1's finite candidate localization + Sturm sequence certification determines the exact minimum polynomial $P_{s, E_a}^*(u)$ on $(0, u_{\mathrm{cert}}]$. Comparing $P_{s, E_a}^*(u)$ across $E_a \in \mathcal{E}_*$ via exact Sturm sequences certifies the permanent phase-$s$ winner for all $B \ge B_0$.
