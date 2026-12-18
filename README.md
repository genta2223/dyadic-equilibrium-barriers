# `dyadic-equilibrium-barriers`

Public repository: https://github.com/genta2223/dyadic-equilibrium-barriers

Exact integer / rational (`fractions.Fraction`) computer-assisted proof and discovery repository for **Dyadic Equilibrium Barriers in Multi-Player Games**:

- **Theorem 1 (`C1`)**: Effective Non-Dyadic Dimension Expansion ($R_B^* = \Theta(2^{-B/d})$, exact degree-$\le d$ rational polynomial asymptotics, dyadic locking, set-valued ties).
- **Tightness (`C2`)**: Arbitrary-$N \ge 3$ cyclic-product family achieving exact non-vanishing $N$-th order coefficient $A_N = (-1)^{N-1}/3^N \ne 0$.
- **Theorem 2 (`C3`)**: Arithmetic Equilibrium Selection (exponential elimination of higher-$d$ equilibria, boundary/dyadic locking, permanent $E_1$ monopoly $R_B^* = 2^{1-B}/3$ in Exp 5A).
- **Theorem 3 (`C4`, `C4b`)**: Permanent Periodic Equilibrium Switching & Persistent Strategy Discontinuity in a fixed regular game ($\Gamma_{\alpha=8}$: $R_B^* \to 0$ yet $\limsup_{B \to \infty} \|x_{B+1}^* - x_B^*\|_\infty = \|E_0 - E_2\|_\infty = 2/3$).
- **Zero-Shared-Code Independent Verification (`C5`)**: 6 infinite-tail rational certificates (`results/certificates/`) audited by `src/independent_verifier.py` (stdlib-only, zero shared code with certifiers/solvers) with 45/45 adversarial mutation rejections.

## One-Command External Verification

Verify all 19 unit tests, all 6 infinite-tail certificates (6/6 `ACCEPT`), all 45 adversarial mutations (45/45 `REJECT`), SHA-256 artifact manifest, and auto-generated tables:

```bash
python verify_all_artifacts.py
```

To also **regenerate all 6 certificates from scratch** and verify exact equality against the repository's frozen certificates:

```bash
python verify_all_artifacts.py --regenerate
```

## Key Documentation & Artifacts
- Claim Registry & Paper Blueprint: [`docs/claim_registry.md`](docs/claim_registry.md)
- Theorem 1 & Arbitrary-$N$ Proof Skeleton: [`docs/theorem1_proof_skeleton.md`](docs/theorem1_proof_skeleton.md)
- Theorem 2 & Theorem 3 Proof Skeleton: [`docs/theorem2_proof_skeleton.md`](docs/theorem2_proof_skeleton.md)
- Theorem-Level Novelty & Literature Audit: [`docs/novelty_audit.md`](docs/novelty_audit.md)
- Auto-Generated Exact Tables: [`results/paper_tables.md`](results/paper_tables.md)
- SHA-256 Artifact Manifest: [`results/artifact_manifest_sha256.json`](results/artifact_manifest_sha256.json)
