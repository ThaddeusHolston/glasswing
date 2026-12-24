# 5-Stage Exact-Integer Discovery Methodology

Technical reference for the standalone **5-Stage Exact-Integer Discovery Pipeline** (`scripts/precision_crystal_pipeline.py`), grounded in the archived `ALCHEMIST-1000`, `StellaratorNoetherInvariants`, and `ODDGLASS` benchmarks in `../../results/`.

## 1. When to Deploy an Extracted Integer Model vs. Pure Analytic Math

| Problem Class | Reference Benchmark | Observed Behavior | Recommended Deployment |
|---|---|---|---|
| **Continuous Nonlinear Physics** (no exact closed-form solver) | `ALCHEMIST-1000` (`249,179` 3D `QUASR` fusion coils) | Naive synthetic self-training degrades `+8.0%` MSE in 4 generations; recursive residual distillation anchored to ground-truth residuals avoids collapse across `1,000` generations and beats a `174,083`-param Float32 ResNet on `2` of `4` unseen metrics (`Bn/B%`: `0.8191` vs. `0.8074`; MSE: `0.1665` vs. `0.1704`) with `0` neural weights and `0` floats. | **Stages 1–3 Exact-Integer Model + Buckingham-$\Pi$ Coordinates** |
| **Discrete / Closed-Form Regimes** (exact analytic structure exists) | `ODDGLASS-IV` (`150,000` Google Willow shots) & `FREGE-CRYSTAL Phase 2` | Residual mining reaches `100%` of the fixed-proposal ceiling, yet clean analytic solvers (blossom / parity / degree-VSIDS) match or outperform learned rules and run faster. | **Use Distillation as Discovery Aid → Deploy Pure Analytic Formula (Stage 4)** |

## 2. The Five Stages

### Stage 1 — Rotating-Holdout Residual Ratchet (`gear1_rotating_ratchet`)
- **Rotating disjoint validation folds (`K_val = 4`):** Querying one static validation set repeatedly opens an adaptive-validation gap (`val - test` drift). Requiring every accepted residual layer to strictly reduce MSE on the active gate fold *and* avoid regressing a disjoint guard fold prevents validation overfitting.
- **Automatic elbow stopping:** Most structural accuracy arrives in the first `20–70` generations. Stopping when marginal relative improvement drops below `0.2%` for `5` consecutive steps avoids tail noise and saves compute.
- **Temporary teacher erasure (`DelSHA == 0`):** Each compact temporary teacher fitted on immutable ground-truth residuals is SHA-256 hashed before/after read-only inspection (`sha_before == sha_after`), zeroed in place (`zero_buffer_sha256`), and discarded. Only exact fixed-point `int64` oblique-polytope coefficients (`MW = 1_000_000`, `ALPHA_DEN = 16`) are retained.

### Stage 2 — Automated Plateau Diagnostics (`gear2_plateau_forensics`)
Classifies why Stage 1 reached its elbow into one of three measurable regimes:
1. **`REPRESENTATION_BOTTLENECK`** (`residual_explainable_oos_r2 > 0.08`): Structured signal remains in the residuals; increase `--depth` or feature basis richness.
2. **`SYMMETRY_COORDINATE_BOTTLENECK`** (`flat_oracle == false` and low effective Jacobian rank across leaves): Local leaf models share a low-dimensional active subspace; run **Stage 3** to extract invariant coordinates.
3. **`INFORMATION_OR_FORMULATION_WALL`**: Either zero non-flat layers were accepted without explainable quadratic residuals, or full-rank leaves reached the noise/identifiability floor. Stop adding passive layers and improve observables or experimental design.

### Stage 3 — Jacobian-SVD Symmetry & Buckingham-$\Pi$ Discovery (`gear3_reverse_noether_pi`)
- *(Terminology note: finite-difference Jacobian SVD recovers continuous scaling invariances, gauge redundancies, and active dimensionless subspaces directly from data—an empirical analog of symmetry analysis rather than a Lagrangian Noether derivation.)*
- On a non-flat Stage-1 oracle, computes central finite-difference Jacobians $J_f(u)$ scaled by feature standard deviations (making $J_{\text{unitless}}$ scale-free), then runs SVD:
  - **Bottom singular vectors ($\sigma_k \approx 0$):** Continuous scaling invariances / nuisance directions (`noether_nullspace_symmetries`).
  - **Top singular vectors:** Active dimensionless Buckingham-$\Pi$ combinations snapped to small rational exponents `p/q` (`q <= 4`, `active_pi_invariants`).
- Appends discovered $\Pi$-coordinates and runs a fresh Round-2 Stage-1 ratchet to measure whether the upgraded coordinate basis improves both in-distribution and out-of-scale generalization.

### Stage 4 — Mandatory Null Control & Analytic Replacement Gate (`gear4_hostile_referee_crucible`)
Evaluates four models side-by-side on strictly held-out test data (plus an optional out-of-scale extrapolation split):
1. **Shuffled-label null control** (`shuffled_null_r2 ≈ 0.0`, verifying zero leakage).
2. **Clean pure-analytic degree-2 polynomial / $\Pi$-baseline** (zero trees, zero neural networks).
3. **Stage-1 raw-coordinate exact-integer model**.
4. **Stage-3 $\Pi$-augmented (and $\Pi$-only) exact-integer model**.

**Replacement Rule:**
- If the clean pure-analytic formula ties or beats the extracted integer model within tolerance (`analytic_tie_tol`), emit **`KEEP_ANALYTIC_FORMULA`** and prefer pure math.
- If piecewise polytopes win in-distribution while smooth analytic math wins out-of-scale, emit an explicit **`ood_extrapolation_warning`**.

### Stage 5 — Exact-Integer `.gcry`, Zero-Import C99 & Standalone Lean 4 (`gear5_silicon_and_lean4`)
1. **`.gcry` parameter container (`gcry-v1.0`):** Strictly integer parameters (`zero_neural_weights: true`, `deploy_integer: true`) with canonical SHA-256 checksum.
2. **Freestanding zero-header C99 code (`typedef long long int64_t;`):** Zero `#include` headers, zero floating-point instructions, zero OS imports, differentially checked (`mismatches == 0`) against Python across every held-out test sample when `--compile-c` is enabled.
3. **Standalone `Lean 4` proof module (`Init` only):** Compiled with `-DwarningAsError=true` (`0` warnings, `0` `sorry`, `0` custom axioms, `0` Mathlib) certifying validation-ratchet monotonicity, signed `int64` non-overflow bounds, exact rational ratio scale-invariance, and run-receipt arithmetic.
