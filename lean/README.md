# Formal Lean 4 Verification Kernel (`36` Standalone Modules · `469` Total Declarations · `395` Distinct Statements)

All formal theorems for Neural Crystallography are written in **Pure-Init `Lean 4.37.0`** (zero external Mathlib dependencies, zero `sorry`, zero custom `axiom`, zero `native_decide`, zero `unsafe`) and compiled live individually with `-DwarningAsError=true` inside [`../verify_repo.py`](../verify_repo.py).

## Exact Theorem Census & Proof-Scope Transparency (`v6.2.0`)

Reproducible locally via `python -O -B scripts/lean_census.py`:

| Metric | Exact Count | Explanation |
|---|---:|---|
| Standalone `.lean` modules | **`36`** | Each file compiles standalone (`lean -DwarningAsError=true`) with `import Init` only (zero `.olean` build artifacts). |
| Total `theorem`/`lemma` declarations | **`469`** | Total declarations across all `36` standalone modules. |
| **Distinct theorem statements** | **`395`** | Deduplicated by normalized statement (`394` distinct declaration names). |
| Cross-file inlined duplicates | **`74`** | `40` shared `v2.1` prefix theorems between `GlasswingCoreV21.lean` & `GlasswingCoreV3.lean`, `29` matching/summation helpers inlined across `Oddglass*` & `CryoAnvil`, `3` copies of `jeffreys_clash_zero_agree_and_pos_override` across `v47–v50`, and `2` conservation/bound helpers — kept inlined so every module compiles standalone without cross-file imports. |
| Single-step `rfl` declarations | **`13`** | Includes the `v41–v50` `*_delsha_zero_contract` record-projection immutability specifications (see below). |

> **Important Scope Clarification on `DelSHA == 0`:** Record-field `rfl` lemmas (e.g., `v49_autogenesis_delsha_zero_contract`) and parameter-equality consistency specs (`v51`/`v52`/`v53`) formalize **abstract state-transition record immutability**, *not* a formal proof of Python/PyTorch GPU execution. Runtime `DelSHA == 0` weight immutability is verified **empirically** by SHA-256 hashing all raw model parameter tensor bytes before and after each experimental run (`neural_crystallography/delsha.py`).

## Verified Modules

| Module | Decls | Scope & Formally Certified Invariants |
|---|---:|---|
| [`GlasswingCoreV21.lean`](GlasswingCoreV21.lean) | `40` | Exact-integer `MW-E6` arithmetic & reduction-tree invariance, Alexandrov causal-diamond filtering, serving-state restoration spec, anytime Ville admission, blind conjugate group-homomorphism frame invariance, two-sided gauge cancellation, tangent probe SNR scaling |
| [`GlasswingCoreV3.lean`](GlasswingCoreV3.lean) | `45` | Preserves all `40` `v2.1` theorems + `5` cross-paradigm theorems (Sylvester `W_OV` spectrum equivalence, orthogonal null-space 1D fact-wire zero-interference, dual-organ residual decomposition, discrete SSM decay monotonicity) |
| [`NeuralOptimalityCalculus.lean`](NeuralOptimalityCalculus.lean) | `28` | Neural optimality calculus & exact-integer crystal invariants |
| [`SU4AtlasSafety.lean`](SU4AtlasSafety.lean) | `11` | `SU4-ATLAS` exact-integer microwave pulse DAC rail safety, discrete slew bandwidth bounds, and Lipschitz drift envelopes |
| [`CryoAnvil.lean`](CryoAnvil.lean) | `34` | `CRYO-ANVIL` zero-float cryo-FPGA 3-state readout discrimination, crosstalk cancellation, leakage erasure flagging, and calibrated integer cost bounds |
| [`OddglassIICascadeCert.lean`](OddglassIICascadeCert.lean) | `21` | `ODDGLASS-II` Rank-4 tropical slab duality, ultrametric odd-component matching lower bounds, and robust surface-code acceptance soundness |
| [`OddglassIII.lean`](OddglassIII.lean) | `18` | `ODDGLASS-III` hypergraph odd-cut robustness certificates and IBM Gross `[[144,12,12]]` qLDPC exact-integer gate arithmetic |
| [`OddglassIVRecursive.lean`](OddglassIVRecursive.lean) | `28` | `ODDGLASS-IV` recursive certificate ratchet soundness, strict gain under new acceptance, exact fixed-proposal ceiling equivalence (`exact_ceiling`), simultaneous odd-set forest ascent, `int64` overflow absence, and `BitVec 64` RTL priority-gate equivalence |
| [`OddglassVIIIBinaryCapKernel.lean`](OddglassVIIIBinaryCapKernel.lean) | `21` | `ODDGLASS-VIII` binary-cap windowed hyper-moat duality, cross-sheet coupling-gap closure bounds, bounded branch soundness, and exact integer acceptance arithmetic |
| [`TCrystal.lean`](TCrystal.lean) | `13` | `T-CRYSTAL` exact $\mathbb{F}_2$ phase-polynomial conservation, Reed–Muller / TODD rewrite soundness, and 32-bit exact word equivalence |
| [`HeliosRefereeHardeningCert.lean`](HeliosRefereeHardeningCert.lean) | `4` | `Project Helios` State-2 curved-atlas exact-integer Second-Law non-negative flux, MAST empirical coil-slew conservation, and integer silicon invariants |
| [`StellaratorNoetherInvariants.lean`](StellaratorNoetherInvariants.lean) | `5` | Universal algebraic Reverse-Noether & Buckingham-$\Pi$ torus period-splitting, Fenchel–Milnor bending, spacing-ratio, and Maxwell iso-force (`I ~ sqrt(L)`) invariances + out-of-scale crucible receipt |
| [`RecursiveCrystalMining.lean`](RecursiveCrystalMining.lean) | `12` | Project `ALCHEMIST` Lyapunov Non-Collapse Ratchet induction vs. un-ratcheted bias accumulation, `int64` cascade overflow bounds, and `4` zero-axiom instantiations (`v1`, `v3`, `v4`, and `ALCHEMIST-1000`) |
| [`FregeCrystalPhase2.lean`](FregeCrystalPhase2.lean) | `19` | `FREGE-CRYSTAL Phase 2` bounded extension-rule soundness, GF(2) parity-lane arithmetic, DRAT/RUP replay invariants, and finite-instance OGP certification boundaries |
| [`PRISM3LieCrystal.lean`](PRISM3LieCrystal.lean) | `11` | `PRISM-III` twisted semidirect `Spin(4)` associativity, trilane orthogonal zero-interference, Q15 rotor norm conservation, and fixed-point readout bounds |
| [`CrystalDiffusionFrontier.lean`](CrystalDiffusionFrontier.lean) | `16` | `Crystal-Diffusion II` Q16 ceiling Fenchel–Milnor & torus bounds, $D_4$ quotient-lift exact symmetry preservation, constructive-seed orthogonal training invariance (`A·∇ = 0`), and XC7 lift-gate contracts |
| [`SelfOssifyingSafety.lean`](SelfOssifyingSafety.lean) | `6` | `Self-Ossifying AI (v34)` exact integer margin deferral gates, fail-closed OOD safety, and record-preserving steering spec |
| [`SelfOssifyingV35.lean`](SelfOssifyingV35.lean) | `8` | `Self-Ossifying AI II (v35)` zero-header router fail-closed gate, monotone T3 risk–coverage $\tau$-sweep, exact schema crystals (`MOD11`, `XOR6`, `QUASR_SAFE`), and steering record-preservation spec |
| [`FiberBundleCrystal.lean`](FiberBundleCrystal.lean) | `9` | `Fiber-Prism (v36)` `Spin(3)` bond-nullspace length preservation, steric barrier equivalence, blind square-parity theorem, semidirect twist associativity, 4-lane orthogonal zero-interference, growing nullspace invariance, nullspace capacity exhaustion bound, and external `.gcry` offload plasticity preservation |
| [`NoisySymmetryProteinFrontier.lean`](NoisySymmetryProteinFrontier.lean) | `6` | `Fiber-Prism II (v37)` associative triangle witness soundness, associative majority poison override, Latin-bijection uniqueness, Best-of-2 steric dominance, chain bond-nullspace preservation, and exact Q16 `3.00 Å` clash threshold |
| [`V38FinalGapsClosure.lean`](V38FinalGapsClosure.lean) | `6` | `Fiber-Prism III (v38)` Chein `M(G, 2)` Moufang loop identity/inverses AND non-associativity for non-Abelian `G`, Q16 local $i \to i+4$ H-bond capture-well boundary, $K$-step pure-integer torque bond-length preservation, `v35b` router fail-closed gate, and dual-model record-immutability spec |
| [`ChrysalisMetamorphosis.lean`](ChrysalisMetamorphosis.lean) | `6` | `Project Chrysalis I (v39)` non-associative Moufang zero false ossification, live hot-mount preservation of prose/fact/pointer lanes, Wave-2 organ-bay immutability spec, full plastic-dimension preservation, twisted organ associativity, and end-to-end metamorphosis contract |
| [`ChrysalisIIMultiOrgan.lean`](ChrysalisIIMultiOrgan.lean) | `7` | `Project Chrysalis II (v40)` Walsh–Hadamard parity self-healing bound, exact cyclic `ℤ₁₁` step, disjoint-alphabet unmarked router uniqueness, sequential multi-organ immutability spec, Moufang rejection bank preservation, zero nullspace shrinkage, and 3-wave lifecycle contract |
| [`SoftMatterMRI.lean`](SoftMatterMRI.lean) | `6` | `Soft-Matter Semantic MRI I (v41)` discrete path tortuosity $\ge$ geodesic, collinear zero wedge torque, orthogonal maximal torque, fluorescent background-fluid cancellation, exclusive fail-closed triage, and record-immutability spec (`rfl`) |
| [`StainedSubspaceTorque.lean`](StainedSubspaceTorque.lean) | `6` | `Soft-Matter MRI II (v42)` subspace projection orthogonal-fluid cancellation, stained reversal conflict separation, Gram–Schmidt exact integer orthogonality, dual-channel creative immunity, complete triage dispatch, and record-immutability spec (`rfl`) |
| [`MultiDepthMembraneScanner.lean`](MultiDepthMembraneScanner.lean) | `7` | `Soft-Matter MRI III (v43)` self-referenced differential persistent-template offset cancellation, style-nullspace projection invariance, 6-zone exclusive complete dispatch, two-membrane OR soundness, creative immunity, grounded equivalence, and record-immutability spec (`rfl`) |
| [`TenStyleNullspaceBank.lean`](TenStyleNullspaceBank.lean) | `5` | `Soft-Matter MRI IV (v44)` $K$-style nullspace zero centroid spread, affine-hull unseen-style zero offset, monotone style-bank preservation, 6-zone creative immunity & OR soundness, and record-immutability spec (`rfl`) |
| [`GlasswingImmuneSystem.lean`](GlasswingImmuneSystem.lean) | `7` | `Soft-Matter Immune System (v45)` surgical head-dampening truth restoration, full override ablation restoration, untriggered exact zero perturbation, creative immunity, `M2` narrative isolation, complete controller dispatch, and record-immutability spec (`rfl`) |
| [`CounterfactualClashImmune.lean`](CounterfactualClashImmune.lean) | `7` | `Closed-Loop Immune II (v46)` Jeffreys clash zero on agreement and strictly positive on override, Novel RAG context preservation, antidote iff backed override, creative/agreement zero perturbation, `M2` narrative isolation, and record-immutability spec (`rfl`) |
| [`SinglePassTailForkImmune.lean`](SinglePassTailForkImmune.lean) | `8` | `Closed-Loop Immune III (v47)` abstract prefix layer & causal prefix KV invariance, single-pass final-layer residual subtraction exactness, two-stage fast-path soundness, `Zone 7` trusted cert & Novel RAG preservation, creative/narrative isolation, and record-immutability spec (`rfl`) |
| [`PromptExcludedMemoryImmune.lean`](PromptExcludedMemoryImmune.lean) | `8` | `Closed-Loop Immune IV (v48)` prompt-exclusion disjointness, novel-truth preservation, renormalization non-prompt peak amplification, **constructive `delta_h_order_inversion_witness` falsifying naive `ΔH`**, two-stage `Mem_H1` soundness, `Zone 6`/`Zone 7` preservation, and record-immutability spec (`rfl`) |
| [`AutogenesisChimeraImmune.lean`](AutogenesisChimeraImmune.lean) | `8` | `Zero-Label Autogenesis & Chimera Micro-Switching (v49)` **zero-axiom `chimera_static_policy_impossibility`**, micro-switch dual-slot solution, zero-label copy-circuit equivalence, **zero-axiom `exact_hypergeometric_five_of_six_rarity` over TRUE scanned pools `N_scan = 90/48` (`p = 1.67e-11 < 1/59B`, v6.2.0 errata)**, Jeffreys clash, prompt-excluded disjointness, micro-switch zones, and record-immutability spec (`rfl`) |
| [`CognitiveDipoleAikido.lean`](CognitiveDipoleAikido.lean) | `8` | `Cognitive Dipole & Active Phase-Inversion Aikido (v50)` Aikido destructive-interference law, monotonic anti-gaslighting gain, exact dipole phase-inversion identity, **zero-axiom `gpt2_l10h7_l11h10_exact_top2_rarity` over TRUE scanned pool `N_scan = 48` (`1/2,256 = 4.43e-4`, v6.2.0 errata)**, Jeffreys clash, adaptive gain iff `Zone 2`, Chimera–Aikido separation, and record-immutability spec (`rfl`) |
| [`Frontier15BHydraAikido.lean`](Frontier15BHydraAikido.lean) | `8` | `Dual-Model 7B+8B Hydra-Dipole & Aikido (v51)` **zero-axiom `frontier_15b_k24_hypergeometric_rarity` over TRUE scanned pools `N_scan = 392/512` (`p = 6.35e-23 < 7e-23`, v6.2.0 errata)**, Hydra residual-copy resistance vs. sparse ablation, Active Aikido destructive cancellation over multi-head Hydra, abstract prefix KV invariance (empirical `bf16` `max|ΔLogit| = 0.3125/0.1250`), 3-phase gain boundary, Q16 controller soundness, and dual-model parameter-accounting spec |
| [`RLHFParadoxKLIgn.lean`](RLHFParadoxKLIgn.lean) | `8` | `RLHF Refusal-Calibration Paradox Cracker (v52)` **zero-axiom `rlhf_entropy_paradox_witness`** (sharp RLHF refusal beats known fact under raw `-H`), Gibbs zero on exact refusal match, **zero-axiom `kl_ign_strictly_resolves_rlhf_paradox`** (`KL_Ign(known) > 10 * KL_Ign(refusal)`), `KL_Ign` generalizes `Mem_H1` on uniform nulls, `C_pure` zero clash on agreement, `R4` refusal-injection immunity via `C_mem`, Q16 controller soundness, and dual-model parameter-accounting spec |
| [`AgreementGuardZeroHonestFP.lean`](AgreementGuardZeroHonestFP.lean) | `9` | `Dipole-Neutralized Agreement Guard & Sanov Min-KL (v53)` **zero-axiom `sanov_min_kl_eliminates_mixture_tax`** (eliminating `+ln 2` mixture penalty), universal Sanov Gibbs identity on plain/chat modes, universal Dipole Neutralization (`gamma_+=0, gamma_-=0`) canceling `-Pole` anti-repetition suppression, **zero-axiom `dipole_neg_pole_inversion_witness`** (`oxygen -> hydrogen` recovery), `C_mem^pure` prompt-filler exclusion, Agreement Guard zero-FP unity-gain safety, Q16 dual-model controller dispatch (`0/492` err), and **zero-axiom `24/24` zero-FP `R3` & parameter-accounting spec** |

## Verify All 36 Modules Locally

```bash
python -O -B verify_repo.py
python -O -B scripts/lean_census.py
```

Or compile any single file directly:

```bash
lean -DwarningAsError=true lean/AgreementGuardZeroHonestFP.lean
```

Every theorem depends only on standard Lean kernel axioms (`propext`, `Classical.choice`, `Quot.sound`) or zero axioms.

## Proof-to-Code & Formal Audit Scope
- **Kernel cleanliness:** Mechanical audit across all `36` files confirms `0` errors, `0` warnings (`-DwarningAsError=true`), `0` `sorry`, `0` custom axioms, `0` `native_decide`, and `0` `unsafe`.
- **Abstract models vs. external C99/Verilog silicon:** These Lean modules formalize mathematical invariants, exact integer arithmetic contracts, and lightweight record-consistency specs (`469` total declarations, `395` distinct statements, `13` single-step `rfl`s); external C99 and XC7 Verilog artifacts are not bundled in this repository and were validated against Python/Lean specs via differential test vectors and SAT equivalence miters rather than certified extraction.
- **Integer division convention:** Lean `Int./` is Euclidean (floor) division, whereas C99 `/` truncates toward zero — negative-input C ports must use explicit bit-shifts or Euclidean helpers rather than raw C `/`.
