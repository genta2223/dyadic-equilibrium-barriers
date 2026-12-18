# Gate B: Theorem-Level Novelty & Verified Primary Literature Audit

> **Status**: VERIFIED & ALIGNED WITH `paper/references.bib` (v4).
> **Purpose**: Establish precise theorem-level boundaries between our claims (`C1`–`C6`, `C4b`) and the 5 closest primary literature streams, using only verified primary references with zero author/arXiv-ID mismatches.

---

## 1. $k$-Uniform Approximate Nash Equilibria
- **Primary References**: Althöfer (1994); Lipton–Markakis–Mehta (2003); Hémon–de Rougemont–Santha (2008); Babichenko–Barman–Peretz (2014, ACM EC).
- **What Prior Work Establishes**: Worst-case upper and lower bounds on support size $k$ for $k$-uniform strategy profiles ($x_i \in \frac{1}{k}\mathbb{Z}_{\ge 0}^m$) to achieve $\varepsilon$-Nash regret.
- **Why `C1`, `C2`, `C6` Are NOT Direct Corollaries**:
  - Prior bounds are worst-case existential over arbitrary integer $k$ (so $k = 3$ hits $1/3$ with zero regret), missing the dyadic arithmetic barrier ($2^b \not\equiv 0 \pmod{q_i}$ for odd $q_i > 1$), residue-phase periodicity $b \bmod L$, and effective non-dyadic dimension $d$ under joint budget $\sum b_i = B$.

---

## 2. Limited Randomness in Games
- **Primary References**: Budinich and Fortnow (2011, *Repeated Matching Pennies with Limited Randomness*, arXiv:1102.1096).
- **What Prior Work Establishes**: Characterizes the amount of randomness required to play repeated games (specifically Repeated Matching Pennies).
- **Why `C1`, `C3`, `C4`, `C4b` Are NOT Direct Corollaries**:
  - Studies randomness requirements in repeated games rather than exact one-shot multi-player dyadic lattice regret, multilinear higher-order expansions, joint bit-budget allocation $\sum b_i = B$, or multi-equilibrium selection.

---

## 3. Eventual Quasi-Polynomiality in Parametric Integer Programming (PIP) & Presburger Arithmetic
- **Primary References**: Eisenbrand–Shmonin (2008, *Mathematics of Operations Research* 33(4):839–850); Bobby Shen (2015, *Parametrizing an Integer Linear Program by an Integer*, arXiv:1510.01343).
- **What Prior Work Establishes**: Structural and algorithmic results for linear parametric integer programs and parametric Presburger arithmetic (including eventual quasi-polynomiality in integer parameters).
- **Why `C1`, `C2`, `C5` Are NOT Direct Corollaries**:
  - Normal-form Nash regret $R(x)$ is **piecewise multilinear** (maximum of degree-$N$ multilinear functions), globally non-convex across $[0,1]^N$, minimax, and exponentially scaled ($q = 2^b$), placing it outside linear PIP / Presburger arithmetic.
  - Our framework provides explicit, independently verifiable sufficient thresholds ($m_0, b_0, B_0$) for non-convex multilinear games, the exact degree-$d$ drop bound, and arbitrary-$N$ degree sharpness (`C2`).

---

## 4. Regular Equilibria & Perturbation Error Bounds
- **Primary References**: Harsanyi (1973, *International Journal of Game Theory* 2:235–250).
- **What Prior Work Establishes**: For regular ($\det J \ne 0$) equilibria, continuous first-order local stability and convergence under vanishing smooth perturbations.
- **Why `C1`–`C5` Are NOT Direct Corollaries**:
  - On discrete dyadic lattices, first-order ties are broken by exact 2nd- through $N$-th-order multilinear terms (`C1`, `C2`), and Theorem 3 (`C4b`) demonstrates **persistent macroscopic non-convergence** ($\limsup \|x_{B+1}^* - x_B^*\|_\infty = 2/3$) despite $R_B^* \to 0$.

---

## 5. Equilibrium Selection
- **Primary References**: Harsanyi–Selten (1988, *A General Theory of Equilibrium Selection in Games*, MIT Press).
- **What Prior Work Establishes**: Equilibrium selection via payoff perturbations (trembling-hand, properness, risk/payoff dominance).
- **Why `C3`, `C4`, `C4b` Are NOT Direct Corollaries**:
  - Our **regret-minimizing selection** (`C3`) is driven purely by exact regret minimization and diophantine dimension $d_a$ (selecting interior $d_*=1$ over boundary $d=2$ in Exp 5A), and Theorem 3 (`C4b`) proves permanent periodic oscillation between two equilibria at distance $2/3$ as $B \to \infty$ in a fixed regular game ($\Gamma_{\alpha=8}$).
