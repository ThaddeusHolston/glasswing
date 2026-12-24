---
name: precision-crystal-discovery
description: >-
  Run the standalone 5-Stage Exact-Integer Discovery Pipeline (NumPy + Python stdlib)
  on any numeric tabular or physical dataset to perform collapse-free recursive residual
  distillation, diagnose model plateaus, discover continuous scaling symmetries and
  Buckingham-Pi invariants via Jacobian SVD, benchmark against shuffled-null and pure
  analytic baselines, and export zero-float exact-integer `.gcry` models, freestanding
  C99 code, and standalone Lean 4 arithmetic proofs.
---

# Exact-Integer Discovery Pipeline (5-Stage Runbook)

Convert numeric scientific or engineering datasets into **zero-neural-weight, zero-floating-point exact-integer `.gcry` models**, dimensionless physical scaling invariants, freestanding zero-import C99 code, and standalone `Lean 4` (`Init` standard library only, zero Mathlib) proofs.

For full mathematical details on all five stages and replacement criteria, read [`references/methodology.md`](references/methodology.md).

---

## Workflow

1. **Choose the input mode and an isolated output directory:**
   - **Built-in Buckingham-Pi physics benchmark** (with out-of-scale extrapolation split): `--demo-physics`
   - **Any numeric CSV** (with optional leak-free out-of-scale OOD and disjoint group splits):
     ```bash
     --csv <data.csv> --target <col> [--ood-col <col> --ood-thresh <val> --keep-ood-col-as-feature] [--group-col <col>] [--exclude-cols c1,c2] [--log-transform]
     ```
     *(Note: `--ood-col`, `--group-col`, and `--exclude-cols` are automatically excluded from input features to prevent split/metadata leakage; pass `--keep-ood-col-as-feature` only when `--ood-col` is an intentional physical input coordinate. Passing `--group-col` keeps groups disjoint across train/val/test AND Stage-1/Stage-2 validation folds.)*
   - **Generic NPZ** (`X`, `y`, optional `names`): `--npz <data.npz> --target 0`

2. **Run the 5-Stage Engine** (zero PyTorch/GPU required — NumPy + Python stdlib only):
   ```bash
   python -O -B ./scripts/precision_crystal_pipeline.py \
     --demo-physics \
     --out-dir ./crystal_out \
     --run-name my_crystal \
     --max-gens 32 --depth 4 \
     --compile-c --verify-lean
   ```
   *(Omit `--compile-c` or `--verify-lean` if `clang`/`lld` or `lean` are not installed locally. Lean 4 toolchains under `~/.elan/toolchains/leanprover--lean4---*` are auto-discovered.)*

3. **Inspect the JSON Verification Receipt (`<run_name>_receipt.json`) and Act on Each Stage:**
   - **Stage 1 (`gear1_rotating_ratchet` & `gear1_anvil_audit`):**
     Confirm `all_delsha_zero == true`, `all_erasures_verified == true`, and check `stop_reason` (automatic early stop at the validation elbow across `K_val = 4` rotating holdout folds).
   - **Stage 2 (`gear2_plateau_forensics` — Plateau Diagnostics):**
     Read `diagnosis`:
     - `REPRESENTATION_BOTTLENECK` → residuals still contain structured signal; increase `--depth` (e.g. `5` or `6`) or enrich feature interactions.
     - `SYMMETRY_COORDINATE_BOTTLENECK` → local leaf linear models collapse to low effective rank; inspect Stage 3's snapped rational `active_pi_invariants` and `noether_nullspace_symmetries`.
     - `INFORMATION_OR_FORMULATION_WALL` → model is near the noise floor or feature-identifiability ceiling; stop adding passive layers and upgrade input observables or experimental design.
   - **Stage 3 (`gear3_reverse_noether_pi` — Jacobian-SVD Scaling & Buckingham-Pi Discovery):**
     Inspect discovered dimensionless invariants (`active_pi_invariants`) and continuous invariance directions (`noether_nullspace_symmetries`) snapped to small rationals (`q <= 4`), and compare Round-2 performance after appending discovered $\Pi$-coordinates.
   - **Stage 4 (`gear4_hostile_referee_crucible` — Mandatory Null Control & Analytic Replacement Gate):**
     - Verify `shuffled_null_r2` is near `0.0` (zero data leakage).
     - Honor `deployment_verdict`: if `KEEP_ANALYTIC_FORMULA`, deploy the clean degree-2 analytic polynomial / $\Pi$-formula rather than forcing a piecewise-integer tree.
     - Report `ood_extrapolation_warning` openly whenever smooth analytic math outperforms piecewise polytopes out-of-scale.
   - **Stage 5 (`gear5_silicon_and_lean4` — `.gcry`, C99 & Lean 4 Verification):**
     Confirm `mismatches == 0` between Python and compiled C99, `zero_os_imports == true`, valid `.gcry` `payload_sha256`, and `lean4.verified == true` (`-DwarningAsError=true`).

---

## Domain Recipes

- **Physics & Fluid/Plasma Scaling:** Use `--log-transform --ood-col <scale_var>` so multiplicative power laws become linear subspaces for Jacobian-SVD Buckingham-$\Pi$ recovery, and test out-of-scale extrapolation directly.
- **Grouped Biological / Clinical / Experimental Studies:** Pass `--group-col <gene_or_subject_id>` to prevent same-group leakage across train/val/test and rotating validation folds.
- **Materials & Engineering Surrogates:** Compare `analytic_poly2_pi` vs. `gear3_pi_crystal` on both in-distribution and out-of-scale splits; prefer pure analytic laws whenever they tie or win.

---

## Non-Negotiable Verification Rules

- Never deploy neural weights or floating-point parameters inside a `.gcry` artifact (`zero_neural_weights == true`).
- Never skip the shuffled-label null control or the clean pure-analytic competitor.
- Never hide an out-of-scale extrapolation warning or a regime where a simple analytic formula ties or outperforms the extracted model.
- Always state clearly what the generated Lean 4 module proves (monotonicity of the validation ratchet, signed `int64` non-overflow bounds, exact rational scale-invariance, and run-receipt arithmetic) versus what remains empirical (held-out $R^2$ and generalization).
