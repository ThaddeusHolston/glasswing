# Formal Lean 4 Verification Kernel (`21` Modules · `361` Theorem Declarations)

All formal theorems for Project Glasswing are written in **Pure Init `Lean 4.37.0`** (zero external Mathlib dependencies, zero `sorry`, zero custom `axiom`, zero `native_decide`, zero `unsafe`) and compiled live with `-DwarningAsError=true` inside `verify_repo.py`.

## Verified Modules

| Module | Theorems | Scope & Formally Certified Invariants |
|---|---:|---|
| `GlasswingCoreV21.lean` | `40` | Exact-integer `MW-E6` arithmetic & reduction-tree invariance, Alexandrov causal-diamond filtering, `DelSHA == 0` restoration, anytime Ville admission, blind conjugate group-homomorphism frame invariance, two-sided gauge cancellation, tangent probe SNR scaling |
| `GlasswingCoreV3.lean` | `45` | Preserves all `40` v2.1 theorems + `5` cross-paradigm theorems (Sylvester `W_OV` spectrum equivalence, orthogonal null-space 1D fact-wire zero-interference, dual-organ residual decomposition, discrete SSM decay monotonicity) |
| `NeuralOptimalityCalculus.lean` | `28` | Neural optimality calculus & exact-integer crystal invariants |
| `SU4AtlasSafety.lean` | `11` | `SU4-ATLAS` exact-integer microwave pulse DAC rail safety, discrete slew bandwidth bounds, and Lipschitz drift envelopes |
| `CryoAnvil.lean` | `34` | `CRYO-ANVIL` zero-float cryo-FPGA 3-state readout discrimination, crosstalk cancellation, leakage erasure flagging, and calibrated integer cost bounds |
| `OddglassIICascadeCert.lean` | `21` | `ODDGLASS-II` Rank-4 tropical slab duality, ultrametric odd-component matching lower bounds, and robust surface-code acceptance soundness |
| `OddglassIII.lean` | `18` | `ODDGLASS-III` hypergraph odd-cut robustness certificates and IBM Gross `[[144,12,12]]` qLDPC exact-integer gate arithmetic |
| `OddglassIVRecursive.lean` | `28` | `ODDGLASS-IV` recursive certificate ratchet soundness, strict gain under new acceptance, exact fixed-proposal ceiling equivalence (`exact_ceiling`), simultaneous odd-set forest ascent, `int64` overflow absence, and `BitVec 64` RTL priority-gate equivalence |
| `OddglassVIIIBinaryCapKernel.lean` | `21` | `ODDGLASS-VIII` binary-cap windowed hyper-moat duality, cross-sheet coupling-gap closure bounds, bounded branch soundness, and exact integer acceptance arithmetic |
| `TCrystal.lean` | `13` | `T-CRYSTAL` exact $\mathbb{F}_2$ phase-polynomial conservation, Reed–Muller / TODD rewrite soundness, and 32-bit exact word equivalence |
| `HeliosRefereeHardeningCert.lean` | `4` | `Project Helios` State-2 curved-atlas exact-integer Second-Law non-negative flux, MAST empirical coil-slew conservation, and bare-metal silicon invariants |
| `StellaratorNoetherInvariants.lean` | `5` | Universal algebraic Reverse-Noether & Buckingham-$\Pi$ torus period-splitting, Fenchel–Milnor bending, spacing-ratio, and Maxwell iso-force (`I ~ sqrt(L)`) invariances + out-of-scale crucible receipt |
| `RecursiveCrystalMining.lean` | `12` | Project `ALCHEMIST` Lyapunov Non-Collapse Ratchet induction vs. un-ratcheted bias accumulation, `int64` cascade overflow bounds, and `4` zero-axiom instantiations (`v1`, `v3`, `v4`, and `ALCHEMIST-1000`) |
| `FregeCrystalPhase2.lean` | `19` | `FREGE-CRYSTAL Phase 2` bounded extension-rule soundness, GF(2) parity-lane arithmetic, DRAT/RUP replay invariants, and finite-instance OGP certification boundaries |
| `PRISM3LieCrystal.lean` | `11` | `PRISM-III` twisted semidirect `Spin(4)` associativity, trilane orthogonal zero-interference, Q15 rotor norm conservation, and fixed-point readout bounds |
| `CrystalDiffusionFrontier.lean` | `16` | `Crystal-Diffusion II` Q16 ceiling Fenchel–Milnor & torus bounds, $D_4$ quotient-lift exact symmetry preservation, constructive-seed orthogonal training invariance (`A·∇ = 0`), and XC7 lift-gate contracts |
| `SelfOssifyingSafety.lean` | `6` | `Self-Ossifying AI (v34)` exact integer margin deferral gates, fail-closed OOD safety, and weight-preserving steering contracts |
| `SelfOssifyingV35.lean` | `8` | `Self-Ossifying AI II (v35)` zero-header router fail-closed gate, monotone T3 risk–coverage $\tau$-sweep, exact LLM schema crystals (`MOD11`, `XOR6`, `QUASR_SAFE`), and `DelSHA == 0` steering invariance |
| `FiberBundleCrystal.lean` | `9` | `Fiber-Prism (v36)` `Spin(3)` bond-nullspace length preservation, steric barrier equivalence, blind square-parity theorem, semidirect twist associativity, 4-lane orthogonal zero-interference, growing nullspace invariance, nullspace capacity exhaustion bound, and external `.gcry` offload plasticity preservation |
| `NoisySymmetryProteinFrontier.lean` | `6` | `Fiber-Prism II (v37)` associative triangle witness soundness, associative majority poison override, Latin-bijection uniqueness, Best-of-2 steric dominance, chain bond-nullspace preservation, and exact Q16 `3.00 Å` clash threshold |
| `V38FinalGapsClosure.lean` | `6` | `Fiber-Prism III (v38)` Chein `M(G, 2)` Moufang loop identity/inverses AND non-associativity for non-Abelian `G`, Q16 local $i \to i+4$ H-bond capture-well boundary, $K$-step pure-integer torque bond-length preservation, `v35b` router fail-closed gate, and dual-model `DelSHA == 0` |

## Verify All 21 Modules Locally

```bash
python -O -B verify_repo.py
```

Or compile any single file directly:

```bash
lean -DwarningAsError=true lean/V38FinalGapsClosure.lean
```

Every theorem depends only on standard Lean kernel axioms (`propext`, `Classical.choice`, `Quot.sound`) or zero axioms.
