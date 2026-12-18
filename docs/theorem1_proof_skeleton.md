# Theorem 1 (Effective Dimension Expansion) & Arbitrary-$N$ Tightness — Internal Proof Skeleton

> **Status**: PURE DISCOVERY / PROOF PHASE (Internal Research Note — NOT a paper/LaTeX draft).

## Statement (Theorem 1 — Effective Dimension Expansion)
Let $\Gamma$ be an $N$-player 2-action normal-form game with a unique, non-degenerate interior Nash equilibrium $p^* \in (0, 1)^N$ ($\det J(p^*) \ne 0$) and zero boundary equilibria on $\partial [0,1]^N$. Let $d = |\{i \in \{0,\dots,N-1\} : p_i^* \notin \mathbb{Z}[1/2]\}|$ be the **effective non-dyadic dimension** (number of non-dyadic equilibrium coordinates).

1. **Precision-Phase Asymptotic Expansion (Isotropic Grid $b_i = b$, $u = 2^{-b}$)**:
   For each residue phase $s = b \bmod T$ (where $T = \operatorname{lcm}_i \operatorname{ord}_2(\operatorname{odd}(q_i))$ is the multiplicative order of $2$ modulo the odd parts of the denominators of $p_i^*$), there exists a finite threshold $b_0$ such that for all $b \ge b_0$ in phase $s$, the global minimum dyadic regret $R_b^{\mathrm{glob}}$ is an **exact polynomial of degree at most $N$** in $u = 2^{-b}$:
   $$R_b^{\mathrm{glob}} = \sum_{k=1}^{N} A_k^{(s)} u^k, \qquad A_1^{(s)} > 0.$$
2. **Effective Dimension Degree Bound (Uncapped Free-Budget Allocation)**:
   Under uncapped bit-budget optimization $\sum_{i=0}^{N-1} b_i = B$ ($b_i \ge 0$), every dyadic coordinate $p_i^* = a_i / 2^{c_i}$ locks into $b_i \ge c_i$ with $h_i = 0$ for sufficiently large $B$, reducing the active multilinear degree of every payoff difference $\Delta_j$ to at most $d - 1$ (and regret to at most $d$):
   - Optimal regret scales as $R_B^* = \Theta(2^{-B/d})$ with same-phase ratio $R_{B + T d}^* / R_B^* \to 2^{-T}$ (e.g., $1/4$ for $p_i^* = 1/3$ where $T = 2$).
   - The exact expansion degree in $u = 2^{-m}$ ($B - C = d m + r$) is **at most $d$** (strictly dropping from $N$ to $d$ when $d < N$).
3. **Tightness for Arbitrary $N \ge 3$**:
   For every $N \ge 3$, there exists an explicit $N$-player 2-action game with unique non-degenerate interior NE $p^* = (1/3, \dots, 1/3)$ ($d = N$, $|\det J| = 1$, zero boundary NE) whose exact global dyadic regret achieves a **strictly non-zero $N$-th order coefficient $A_N \ne 0$**.

---

## Proof Skeleton (4 Lemmas: L1–L4)

### Lemma L1 (Outer Compact Lower Bound)
Since $\Gamma$ has no Nash equilibrium on the compact set $K_{r_0} = [0,1]^N \setminus B_\infty(p^*, r_0)$ and $x \mapsto R(x) = \max_i \operatorname{regret}_i(x)$ is continuous on $K_{r_0}$, it attains a strictly positive minimum:
$$\delta_{\mathrm{out}} := \min_{x \in K_{r_0}} R(x) > 0.$$
Computationally, $\delta_{\mathrm{out}} > 0$ is certified in finite rational arithmetic by adaptive branch-and-bound on $K_{r_0}$ using exact multilinear corner enclosures for $\Delta_i$.

### Lemma L2 (Local Bi-Lipschitz Equivalence & Finite Candidate Localization)
On $B_\infty(p^*, r_0)$ with $r_0$ chosen so that $m_{\min} = \min_i \min(p_i^* - r_0, 1 - p_i^* - r_0) > 0$ and the multilinear remainder $Q(h) = \Delta(p^* + h) - J h$ satisfies $\|J^{-1}\|_\infty \|Q(h)\|_\infty \le \alpha \|h\|_\infty$ with $\alpha < 1$:
$$\|h\|_\infty \le \frac{\|J^{-1}\|_\infty}{(1 - \alpha) m_{\min}} R(p^* + h).$$
Since any constructive near-equilibrium lattice point $x_{\mathrm{cand}} = p^* + z^* u$ achieves $R(x_{\mathrm{cand}}) \le K_{\mathrm{ub}} u$, for all $u < \delta_{\mathrm{out}} / K_{\mathrm{ub}}$ every global minimizer must lie in $B_\infty(p^*, r_0)$ and satisfy $\|z\|_\infty = \|h\|_\infty / u \le M_{\mathrm{exact}}$, restricting the global search to a **finite, $u$-independent lattice candidate set $\mathcal{C}_M$**.
Under free-budget optimization ($\sum b_i = B$), the non-dyadic lower bound $|h_i| \ge c_i / 2^{b_i}$ further yields an explicit uniform lower bound $\Delta b_i = b_i - m \ge \Delta b_{\min}$, making the set of optimal allocation deviations finite as well.

### Lemma L3 (Exact Polynomial Representation & Sturm Root Isolation)
For every fixed candidate $z \in \mathcal{C}_M$ (or allocation-strategy pair $(\Delta b, z)$) in phase $s$, each player $i$'s deviation payoff to action $a \in \{0, 1\}$ at $x(u) = p^* + z u$ is an exact rational polynomial $Q_{z,i,a}(u)$ of degree at most $N$ (at most $d$ when dyadic coordinates lock to $h_j = 0$).
Because $\mathcal{C}_M$ is finite, the finitely many pairwise difference polynomials $D(u) = Q_{z,i,a}(u) - P_{z^*}(u)$ each have at most $N - 1$ positive real roots. Isolating all positive roots away from $0$ (via Cauchy bounds or exact rational Sturm sequences) yields a strictly positive $u_{\mathrm{crit}} > 0$ such that on $(0, u_{\mathrm{crit}}]$ the winning branch $z^*$ and its active player-action pair remain permanently fixed.

### Lemma L4 (Arbitrary-$N$ Tightness via the Cyclic-Product Family)
For any $N \ge 3$, define $p^* = (1/3, \dots, 1/3)$, $h_i = x_i - 1/3$, $s = (1, \dots, 1, -1)$, and:
$$F_i(x) = s_i h_{i+1} \left(1 + \frac{1}{2} \prod_{j \ne i, i+1} h_j\right) \qquad (\text{indices mod } N).$$
1. **Bracket Positivity**: On $[0,1]^N$, $|h_j| \le 2/3$, so $1 + \frac{1}{2}\prod_{j \ne i, i+1} h_j \ge 1 - \frac{1}{2}(2/3)^{N-2} \ge \frac{2}{3} > 0$.
2. **Sign Equivalence & Zero Boundary NE**: Thus $\operatorname{sign}(F_i(x)) = \operatorname{sign}(s_i h_{i+1})$ everywhere on $[0,1]^N$. Any boundary coordinate $x_k = 0$ ($h_k < 0$) propagates backward via $s_{j} = +1$ ($j < N-1$) to $x_0 = 0$, which via $s_{N-1} = -1$ forces $F_{N-1} > 0 \Rightarrow x_{N-1} = 1$, which propagates backward to $x_0 = 1$, contradiction (and symmetrically for $x_k = 1$). Hence zero boundary NE exist, and $p^*$ is the unique interior NE with $|\det J(p^*)| = 1$.
3. **Non-Vanishing $N$-th Order Coefficient**: On any dyadic grid $q = 2^b$, $h_j = c_j u$ with $c_j \in \mathbb{Z} - (q \bmod 3)/3$, so $c_j \ne 0$ for every $j \in \{0, \dots, N-1\}$. For the active player $i$ (action $a \in \{0,1\}$),
   $$Q_{z,i,a}(u) = \big(\gamma_{i,a} \mp c_i u\big) \cdot s_i c_{i+1} u \cdot \left(1 + \frac{1}{2} \left(\prod_{j \ne i, i+1} c_j\right) u^{N-2}\right),$$
   whose coefficient of $u^N$ is $\mp \frac{s_i}{2} \prod_{j=0}^{N-1} c_j \ne 0$. Hence $A_N \ne 0$ for every $N \ge 3$, establishing sharpness of the degree bound $N$.
