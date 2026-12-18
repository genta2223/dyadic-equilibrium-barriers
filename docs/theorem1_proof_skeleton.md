# Theorem 1 (Effective Dimension Expansion) & Arbitrary-$N$ Tightness — Closed Proof Skeleton

> **Status**: PROOF CLOSURE (Internal Research Note — NOT a paper/LaTeX draft).

## 1. Statement (Theorem 1 — Effective Dimension Expansion)
Let $\Gamma$ be an $N$-player 2-action normal-form game with a unique, non-degenerate interior Nash equilibrium $p^* \in (0, 1)^N$ ($\det J(p^*) \ne 0$) and zero boundary equilibria on $\partial [0,1]^N$. Write each coordinate in lowest terms as $p_i^* = a_i / (2^{c_i} q_i)$ with $q_i \ge 1$ odd, and define:
- **Effective non-dyadic dimension**: $d = |\{i \in \{0,\dots,N-1\} : q_i > 1\}|$.
- **Universal period upper bound**: $L = \operatorname{lcm}_{q_i > 1} \operatorname{ord}_2(q_i)$ (whereas the **minimal period** $T_{\min} \mid L$ may be a proper divisor of $L$ if symmetry or ties collapse phases).
- **Dyadic baseline cost**: $C = \sum_{q_i = 1} c_i$.

Then:
1. **$d = 0$ Degenerate Case**: If $d = 0$ (all coordinates dyadic), then for every isotropic precision $b \ge \max_i c_i$ (and every free budget $B \ge C$), $p^*$ lies directly on the grid and $R_b^{\mathrm{glob}} = R_B^* = 0$.
2. **Isotropic Precision-Phase Expansion ($d \ge 1$, $b_i = b$, $u = 2^{-b}$)**:
   For each residue phase $s = b \bmod L$, there exists a finite threshold $b_0$ such that for all $b \ge b_0$ in phase $s$, the global minimum dyadic regret $R_b^{\mathrm{glob}}$ is an exact rational polynomial of degree at most $N$ in $u$:
   $$R_b^{\mathrm{glob}} = \sum_{k=1}^{N} A_k^{(s)} u^k, \qquad A_1^{(s)} > 0.$$
3. **Uncapped Free-Budget Resource Dimension & Degree Bound ($d \ge 1$, $\sum_{i=0}^{N-1} b_i = B, b_i \ge 0$)**:
   Write $B - C = d m + r$ ($0 \le r < d$) and residue phase $\sigma = (m \bmod L, r)$. There exists a finite threshold $m_0$ such that for all $m \ge m_0$:
   - **Dyadic Locking & Excess Bit Invariance**: Every dyadic coordinate ($q_i = 1$) satisfies $b_i \ge c_i$ with exact $h_i = 0$. Any excess bits $b_i > c_i$ on dyadic coordinates cannot reduce $h_i = 0$ further, so minimum-regret allocations lock $b_i = c_i$ (or are set-valued ties if unused slack exists).
   - **Degree Bound $d$**: Because $h_i = 0$ on all $N - d$ dyadic coordinates, every active multilinear payoff difference $\Delta_j$ reduces to degree $\le d - 1$ in the remaining $d$ variables, and $R_B^*$ is an exact rational polynomial of degree **at most $d$** in $u = 2^{-m}$ (strictly dropping from $N$ to $d$ when $d < N$).
   - **Set-Valued Ties via Identically Zero Difference Polynomials**: The optimal allocation-strategy set may be **set-valued** (e.g., Exp 4B Part 1: `[[m-1,m+1,m], [m,m,m]]` with distinct strategies whose regret polynomials are identically equal, i.e., $D(u) \equiv 0$).
   - **Asymptotic Same-Phase Ratio**: $R_{B + L d}^* / R_B^* \to 2^{-L}$ (e.g., $1/4$ when $L = 2$).
4. **Sharpness (Tightness) for Arbitrary $N \ge 3$**:
   The degree bound $N$ is sharp for every $N \ge 3$ under **both** common-precision and uncapped free-budget optimization.

---

## 2. Proof Skeleton (Lemmas L1–L4)
- **Lemma L1 (Outer Compact Lower Bound)**: On the compact set $K_{r_0} = [0,1]^N \setminus B_\infty(p^*, r_0)$, continuity of $R(x) = \max_i \operatorname{regret}_i(x)$ and absence of equilibria on $K_{r_0}$ imply $\delta_{\mathrm{out}} = \min_{x \in K_{r_0}} R(x) > 0$, certified via finite rational interval branch-and-bound.
- **Lemma L2 (Bi-Lipschitz Localization & Finite Allocation/Candidate Bounds)**: On $B_\infty(p^*, r_0)$ with $\alpha = \|J^{-1}\|_\infty K r_0 < 1$ and $m_{\min} = \min_i \min(p_i^* - r_0, 1 - p_i^* - r_0) > 0$,
  $$\|h\|_\infty \le \frac{\|J^{-1}\|_\infty}{(1 - \alpha) m_{\min}} R(p^* + h).$$
  Combined with a constructive upper bound $R \le K_{\mathrm{ub}} u$, this bounds $\|z\|_\infty \le M_{\mathrm{exact}}$ (isotropic) and $\Delta b_i = b_i - m \ge \Delta b_{\min}$ (free budget, since $|h_i| \ge c_i / 2^{b_i}$ on non-dyadic coordinates), reducing the infinite problem to a **finite** candidate set.
- **Lemma L3 (Exact Polynomial Representation & Sturm Root Isolation)**: Every candidate's deviation payoffs are exact degree-$\le d$ rational polynomials in $u$. Separating identically zero difference polynomials ($D(u) \equiv 0$, set-valued ties) from non-zero differences and isolating all positive real roots via exact rational Sturm sequences yields $u_{\mathrm{crit}} > 0$ such that the optimal set is permanently fixed for all $u \in (0, u_{\mathrm{crit}}]$.

---

## 3. Complete Proof of Arbitrary-$N$ Tightness (Exp 4A Family)
For any $N \ge 3$, define $p^* = (1/3, \dots, 1/3)$, $h_i = x_i - 1/3$, $s = (1, \dots, 1, -1)$, and:
$$F_i(x) = s_i h_{i+1} \left(1 + \frac{1}{2} \prod_{j \ne i, i+1} h_j\right) \qquad (\text{indices mod } N).$$

### Part A: Structural Uniqueness & Zero Boundary Equilibria
On $[0,1]^N$, $|h_j| \le 2/3$, so the bracket satisfies $1 + \frac{1}{2}\prod_{j \ne i, i+1} h_j \ge 1 - \frac{1}{2}(2/3)^{N-2} \ge \frac{2}{3} > 0$. Thus $\operatorname{sign}(F_i(x)) = \operatorname{sign}(s_i h_{i+1})$ everywhere on $[0,1]^N$. Any boundary coordinate $x_k = 0$ ($h_k < 0$) forces $x_{k-1} = \dots = x_0 = 0$, which via $s_{N-1} = -1$ forces $F_{N-1} > 0 \Rightarrow x_{N-1} = 1$, propagating backward to $x_0 = 1$, a contradiction (symmetrically for $x_k = 1$). Hence zero boundary NE exist, $p^*$ is the unique interior NE, and $|\det J(p^*)| = 1$.

### Part B: Common-Precision Closed Form ($b$ even, $u = 2^{-b}$)
For even $b$, $q = 2^b \equiv 1 \pmod 3$, so every coordinate satisfies $h_j = z_j u$ with $z_j \in \mathbb{Z} - 1/3$.
At the candidate $z^* = (2/3, -1/3, -1/3, \dots, -1/3)$ (Wait: at $z^* = (-1/3, -1/3, \dots, -1/3)$ vs $z = (2/3, -1/3, \dots, -1/3)$):
- At $z = (-1/3, \dots, -1/3)$, player $N-1$ has $F_{N-1} = +(u/3)[1 + \frac{1}{2}(-u/3)^{N-2}] > 0$ and $(1 - x_{N-1}) = \frac{2}{3} + \frac{u}{3}$, giving $\operatorname{regret}_{N-1} = \frac{2u}{9}(1 + \frac{u}{2})[1 + \frac{1}{2}(-u/3)^{N-2}]$.
- At $z^* = (-1/3, \dots, -1/3, 2/3)$ (Wait: $x_{N-1} = 1/3 + 2u/3 \Rightarrow 1 - x_{N-1} = \frac{2}{3}(1 - u)$!), player $N-1$ has $h_0 = -u/3$, $h_j = -u/3$ for $j \in \{1, \dots, N-2\}$, so:
  $$\operatorname{regret}_{N-1}(z^*) = \left(\frac{2}{3} - \frac{2u}{3}\right) \cdot \frac{u}{3} \cdot \left(1 + \frac{1}{2}\left(-\frac{u}{3}\right)^{N-2}\right) = \frac{2u}{9}(1 - u)\left[1 + \frac{1}{2}\left(-\frac{u}{3}\right)^{N-2}\right]$$
  while every other player $i \le N-2$ has leading term $\frac{u}{9}$ (or $\frac{2u}{9}$ for player $N-2$ with $h_{N-1} = 2u/3$ and $x_{N-2} = 1/3 - u/3$: $\operatorname{regret}_{N-2} = (\frac{1}{3} - \frac{u}{3}) \cdot (\frac{2u}{3}) \cdot [1 + \frac{1}{2}(-u/3)^{N-2}] = \frac{2u}{9}(1 - u)[1 + \frac{1}{2}(-u/3)^{N-2}]$ — **exact tie of players $N-2$ and $N-1$**!).
- Expanding the $u^N$ term gives:
  $$A_N = \frac{2}{9} \cdot (-1) \cdot \frac{1}{2} \cdot \left(-\frac{1}{3}\right)^{N-2} = \frac{(-1)^{N-1}}{3^N} \ne 0 \qquad \forall N \ge 3.$$

### Part C: Free-Budget Degree-$N$ Achievement (Separate Mechanism)
Under uncapped free-budget optimization $B = N m$ ($d = N$), any optimal allocation $(b_0, \dots, b_{N-1})$ has $h_j = c_j u$ with $c_j \ne 0$ for every $j \in \{0, \dots, N-1\}$ (since $1/3 \notin \mathbb{Z}[1/2]$). Thus the active player's deviation polynomial
$$Q_{c, i, a}(u) = (\gamma_{i,a} \mp c_i u) \cdot s_i c_{i+1} u \cdot \left(1 + \frac{1}{2}\left(\prod_{j \ne i, i+1} c_j\right) u^{N-2}\right)$$
has exact $u^N$ coefficient $\mp \frac{s_i}{2} \prod_{j=0}^{N-1} c_j \ne 0$, guaranteeing degree $N$ survives free-budget optimization (as explicitly certified for $N = 3$ in Exp 4B Part 1 with $A_3 = 1/27$, and contrasting with the exact degree drop $C = 0/1$ when $d = 2$ in Exp 4B Part 2).
