# Gate B: Theorem-Level Novelty & Primary Literature Audit

> **Status**: FROZEN AT PRE-PAPER FINAL GATE (`latex_unlock: false`).
> **Purpose**: Establish precise theorem-level boundaries between our claims (`C1`–`C6`, `C4b`) and the 5 closest primary literature streams, explicitly stating (a) why our results are **not** direct corollaries of prior theorems and (b) what new game-theoretic/arithmetic constructions we introduce.

---

## 1. $k$-Uniform Approximate Nash Equilibria
- **Primary References**: Althöfer (1994); Lipton–Markakis–Mehta (2003); Hémon–Rougemont–Santha (2008); Babichenko–Barman–Peretz (2014 / arXiv:1701.07956).
- **What Prior Work Establishes**: Worst-case upper and lower bounds on the support size $k$ required for a $k$-uniform strategy profile ($x_i \in \frac{1}{k}\mathbb{Z}_{\ge 0}^m$) to achieve $\varepsilon$-Nash regret (typically $k = O(\varepsilon^{-2} \log m)$ via probabilistic rounding, or $k = \Omega(\varepsilon^{-2})$ for large action sets).
- **Why `C1`, `C2`, `C6` Are NOT Direct Corollaries**:
  - Prior bounds are **worst-case existential** over all games and do not characterize the **exact rational asymptotic expansion** of $R_b^{\mathrm{glob}}$ for a fixed game on dyadic grids $q = 2^b$.
  - $k$-uniform theory treats $k$ as an arbitrary integer (so $k = 3$ hits $1/3$ with zero regret!), completely missing the **dyadic arithmetic barrier** ($2^b \not\equiv 0 \pmod{q_i}$ for odd $q_i > 1$), the **residue-phase periodicity** $b \bmod L$, and the **effective non-dyadic dimension** $d$ under uncapped bit-budget allocation $\sum b_i = B$.
- **New Game-Theoretic Construction**: Exact degree-$\le d$ rational polynomial expansion (`C1`), the arbitrary-$N$ cyclic-product tightness family with $A_N = (-1)^{N-1}/3^N \ne 0$ (`C2`), and the simplex encoding contrast $B$ vs $B'$ (`C6`).

---

## 2. Limited Randomness in Games
- **Primary References**: Fortnow–Whang (CoRR 2011, "Games with Limited Randomness").
- **What Prior Work Establishes**: Analyzes how many random bits (or uniform coin flips) players need to approximate Nash equilibria or correlated equilibria, focusing on existence and approximation error bounds when strategies are restricted to $2^{-b}$-multiples.
- **Why `C1`, `C3`, `C4`, `C4b` Are NOT Direct Corollaries**:
  - Limited-randomness bounds give coarse $O(2^{-b})$ upper bounds without determining exact multilinear higher-order coefficients, free-budget bit allocation across players ($\sum b_i = B$), or multi-equilibrium selection.
  - In particular, limited-randomness theory does not predict that an **interior** equilibrium with fewer non-dyadic coordinates ($d_* = 1$) exponentially dominates a **boundary** equilibrium ($d = 2$) (`C3`, Exp 5A), nor that two same-dimension equilibria permanently alternate as $B \to \infty$ (`C4`/`C4b`, Exp 6A).
- **New Game-Theoretic Construction**: Uncapped joint bit-budget optimization $\sum b_i = B$, dyadic/boundary coordinate locking, and exact infinite-budget arithmetic selection (`C3`–`C4b`).

---

## 3. Eventual Quasi-Polynomiality in Parametric Integer Programming (PIP)
- **Primary References**: Eisenbrand–Shmonin (2008); Calegari–Walker (2011); Woods / Nguyen–Pak (arXiv:1510.01343v4).
- **What Prior Work Establishes**: General structural theorems showing that optima or counting functions of linear parametric integer programs (or Presburger-definable families) are eventually quasi-polynomial in the integer parameter $t$ for $t \ge t_0$.
- **Why `C1`, `C2`, `C5` Are NOT Direct Corollaries**:
  - Normal-form Nash regret $R(x) = \max_i \max(0, (1 - x_i)\Delta_i(x_{-i}), -x_i \Delta_i(x_{-i}))$ is **multilinear (non-linear, degree $N$)** in $x$ and **non-convex globally** across $[0,1]^N$, falling outside linear PIP / Presburger arithmetic.
  - Even locally after scaling by $u = 2^{-b}$, general PIP eventual quasi-polynomiality theorems are **non-constructive** (providing no explicit computable threshold $b_0$ or $B_0$) and do not determine the exact degree bound $d$ or prove sharpness for all $N \ge 3$.
- **New Game-Theoretic Construction**: Explicit constructive localization + exact rational Sturm root isolation (`C5`) yielding **independently verifiable finite sufficient thresholds** ($m_0 = 6$, $b_0 = 10$, $B_0 = 19, 53, 60$) for multilinear non-convex games, plus the arbitrary-$N$ degree-$N$ tightness proof (`C2`).

---

## 4. Regular Equilibria & Perturbation Error Bounds
- **Primary References**: Harsanyi (1973, "Oddness of the Number of Equilibrium Points"); regular potential / semidefinite equilibria literature.
- **What Prior Work Establishes**: For regular (non-degenerate, $\det J \ne 0$) equilibria, the implicit function theorem guarantees local uniqueness, structural stability under small payoff perturbations, and first-order bi-Lipschitz equivalence $\|x - p^*\| = \Theta(R(x))$.
- **Why `C1`–`C5` Are NOT Direct Corollaries**:
  - Classical regularity yields only continuous first-order local stability ($O(\varepsilon)$), whereas our results operate on **discrete dyadic lattices** where first-order ties are broken by exact **2nd, 3rd, ..., $N$-th order multilinear terms** (`C1`, `C2`, Exp 2C/3B/4C).
  - Crucially, Harsanyi regularity predicts **convergence** of approximate equilibria under vanishing perturbations; Theorem 3 (`C4b`) demonstrates the opposite under discrete dyadic budgets: **persistent macroscopic non-convergence** ($\limsup \|x_{B+1}^* - x_B^*\|_\infty = 2/3$) despite $R_B^* \to 0$.
- **New Game-Theoretic Construction**: Exact higher-order discrete lattice tie-breaking, uniform critical-point branch certification over $t \in [1, 2]$ (`C5`), and the persistent strategy discontinuity theorem (`C4b`).

---

## 5. Equilibrium Selection
- **Primary References**: Harsanyi–Selten (1988, risk/payoff dominance); optimal transport / Fokker–Planck equilibrium selection (arXiv:1703.08442); solver-dependent equilibrium selection (arXiv:2606.28308v1); grid Nash demand games.
- **What Prior Work Establishes**: Equilibrium selection via payoff perturbations (trembling-hand, properness), stochastic/entropic regularization (FPE / optimal transport), or algorithmic dynamics (solver-dependent basins of attraction).
- **Why `C3`, `C4`, `C4b` Are NOT Direct Corollaries**:
  - All prior selection criteria either select a **fixed equilibrium** in the vanishing-noise limit or depend on **dynamical/algorithmic trajectories** rather than exact global regret minimization.
  - Our **Arithmetic Equilibrium Selection** (`C3`) depends strictly on the **diophantine/dyadic representation dimension $d_a$** of the equilibrium coordinates (selecting interior $d=1$ over boundary $d=2$ in Exp 5A, purely from exact regret minimization).
  - Even more sharply, **Theorem 3 (`C4b`)** proves that under exact global regret minimization in a fixed regular game ($\Gamma_{\alpha=8}$), **no single equilibrium is selected in the limit $B \to \infty$**: the global optimizer oscillates permanently between two distinct equilibria at distance $2/3$ depending on $B \bmod 12$.
- **New Game-Theoretic Construction**: Explicit 3-equilibrium rational games (`Exp 5A`, `Exp 5B`, `Exp 6A`) with certified infinite-budget selection (`cert_6B_5A`, `cert_6B_5B_alpha1`) and certified permanent periodic switching (`cert_6B_6A_alpha8`).
