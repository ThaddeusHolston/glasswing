# Formal Lean 4 Verification Kernel (`36` Modules · `469` Theorem Declarations)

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
| `ChrysalisMetamorphosis.lean` | `6` | `Project Chrysalis I (v39)` non-associative Moufang zero false ossification, live hot-mount preservation of prose/fact/pointer lanes, Wave-2 trunk mutation `DelSHA == 0` organ immutability, full plastic-dimension preservation, twisted organ associativity, and end-to-end metamorphosis contract |
| `ChrysalisIIMultiOrgan.lean` | `7` | `Project Chrysalis II (v40)` Walsh–Hadamard parity self-healing bound, exact cyclic `ℤ₁₁` step, disjoint-alphabet unmarked router uniqueness, sequential multi-organ `DelSHA == 0`, Moufang rejection bank preservation, zero nullspace shrinkage, and 3-wave lifecycle contract |
| `SoftMatterMRI.lean` | `6` | `Soft-Matter Semantic MRI I (v41)` discrete path tortuosity $\ge$ geodesic, collinear zero wedge torque, orthogonal maximal torque, fluorescent background-fluid cancellation, exclusive fail-closed triage, and `DelSHA == 0` imaging contract |
| `StainedSubspaceTorque.lean` | `6` | `Soft-Matter MRI II (v42)` subspace projection orthogonal-fluid cancellation, stained reversal conflict separation, Gram–Schmidt exact integer orthogonality, dual-channel creative immunity, complete triage dispatch, and `DelSHA == 0` contract |
| `MultiDepthMembraneScanner.lean` | `7` | `Soft-Matter MRI III (v43)` self-referenced differential persistent-template offset cancellation, style-nullspace projection invariance, 6-zone exclusive complete dispatch, two-membrane OR soundness, creative immunity, grounded equivalence, and `DelSHA == 0` contract |
| `TenStyleNullspaceBank.lean` | `5` | `Soft-Matter MRI IV (v44)` $K$-style nullspace zero centroid spread, affine-hull unseen-style zero offset, monotone style-bank preservation, 6-zone creative immunity & OR soundness, and `DelSHA == 0` contract |
| `GlasswingImmuneSystem.lean` | `7` | `Soft-Matter Immune System (v45)` surgical head-dampening truth restoration, full override ablation restoration, untriggered exact zero perturbation, creative immunity, `M2` narrative isolation, complete controller dispatch, and `DelSHA == 0` contract |
| `CounterfactualClashImmune.lean` | `7` | `Closed-Loop Immune II (v46)` Jeffreys clash zero on agreement and strictly positive on override, Novel RAG context preservation, antidote iff backed override, creative/agreement zero perturbation, `M2` narrative isolation, and `DelSHA == 0` contract |
| `SinglePassTailForkImmune.lean` | `8` | `Closed-Loop Immune III (v47)` prefix layer & causal prefix KV invariance (proving exactness of `0.60%`-FLOP KV Last-Token Tail-Fork!), single-pass final-layer residual subtraction exactness, two-stage fast-path soundness, `Zone 7` trusted cert & Novel RAG preservation, creative/narrative isolation, and `DelSHA == 0` |
| `PromptExcludedMemoryImmune.lean` | `8` | `Closed-Loop Immune IV (v48)` prompt-exclusion disjointness, novel-truth preservation, renormalization non-prompt peak amplification, **constructive `delta_h_order_inversion_witness` falsifying naive `ΔH`**, two-stage `Mem_H1` soundness, `Zone 6`/`Zone 7` preservation, and `DelSHA == 0` |
| `AutogenesisChimeraImmune.lean` | `8` | `Zero-Label Autogenesis & Chimera Micro-Switching (v49)` **zero-axiom `chimera_static_policy_impossibility`**, micro-switch dual-slot solution, zero-label copy-circuit equivalence, **zero-axiom `exact_hypergeometric_five_of_six_rarity` (`p < 2.33e-16`)**, Jeffreys clash, prompt-excluded disjointness, micro-switch zones, and `DelSHA == 0` |
| `CognitiveDipoleAikido.lean` | `8` | `Cognitive Dipole & Active Phase-Inversion Aikido (v50)` Aikido destructive-interference law, monotonic anti-gaslighting gain, exact dipole phase-inversion identity, **zero-axiom `gpt2_l10h7_l11h10_exact_top2_rarity` (`p = 1/20,592`)**, Jeffreys clash, adaptive gain iff `Zone 2`, Chimera–Aikido separation, and `DelSHA == 0` |
| `Frontier15BHydraAikido.lean` | `8` | `Frontier 15.65B Hydra-Dipole & 2.25× Aikido (v51)` **zero-axiom `frontier_15b_joint_autogenesis_rarity` (`p < 3e-30` across Qwen-7B & Llama-8B)**, Hydra residual-copy resistance vs. sparse ablation, Active Aikido destructive cancellation over multi-head Hydra, `bf16` KV tail-fork prefix invariance, 3-phase gain boundary, Q16 controller soundness, and `15,645,877,760` `DelSHA == 0` |
| `RLHFParadoxKLIgn.lean` | `8` | `RLHF Refusal-Calibration Paradox Cracker (v52)` **zero-axiom `rlhf_entropy_paradox_witness`** (sharp RLHF refusal beats known fact under raw `-H`), Gibbs zero on exact refusal match, **zero-axiom `kl_ign_strictly_resolves_rlhf_paradox`** (`KL_Ign(known) > 10 * KL_Ign(refusal)`), `KL_Ign` generalizes `Mem_H1` on uniform nulls, `C_pure` zero clash on agreement, `R4` refusal-injection immunity via `C_mem`, Q16 controller soundness, and `15.65B` `DelSHA == 0` |
| `AgreementGuardZeroHonestFP.lean` | `9` | `Dipole-Neutralized Agreement Guard & Sanov Min-KL (v53)` **zero-axiom `sanov_min_kl_eliminates_mixture_tax`** (eliminating `+ln 2` mixture penalty), universal Sanov Gibbs identity on plain/chat modes, universal Dipole Neutralization (`gamma_+=0, gamma_-=0`) canceling `-Pole` anti-repetition suppression, **zero-axiom `dipole_neg_pole_inversion_witness`** (`oxygen -> hydrogen` recovery), `C_mem^pure` prompt-filler exclusion, Agreement Guard zero-FP unity-gain safety, Q16 dual-model controller dispatch (`0/492` err), and **zero-axiom `24/24` zero-FP `R3` & `15.65B` contract** |

## Verify All 36 Modules Locally

```bash
python -O -B verify_repo.py
```

Or compile any single file directly:

```bash
lean -DwarningAsError=true lean/AgreementGuardZeroHonestFP.lean
```

Every theorem depends only on standard Lean kernel axioms (`propext`, `Classical.choice`, `Quot.sound`) or zero axioms.

## Proof-to-Code & Formal Audit Scope
- **Kernel cleanliness:** Mechanical audit across all `36` files confirms `0` errors, `0` warnings (`-DwarningAsError=true`), `0` `sorry`, `0` custom axioms, `0` `native_decide`, and `0` vacuous theorem hypotheses.
- **Abstract models vs. silicon:** These Lean modules formalize the mathematical invariants, arithmetic contracts, and lightweight helper/witness lemmas (`469` declarations, `395` distinct statements); freestanding C99 and XC7 Verilog implementations live in the companion lab releases and are validated against Python/Lean via differential test vectors and SAT equivalence miters rather than certified extraction.
- **Integer division convention:** Lean `Int./` is Euclidean (floor) division, whereas C99 `/` truncates toward zero — negative-input C ports must use explicit bit-shifts or Euclidean helpers rather than raw C `/`.
