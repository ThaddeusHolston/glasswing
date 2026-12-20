# Project Glasswing Public Breakthroughs Whitepaper (`v6.2.0` Hardened Edition)
### *Non-Destructive Neural Crystallography, Exact-Integer Law Extraction, Quantum Silicon, Nuclear Fusion Invariants, and Dual-Model (`7B + 8B`) Active Immune Control*

**Author:** Thaddeus Holston (`thaddeusholston@gmail.com`, Jellyball LLC d/b/a Jubilee Cert)  
**Scope & License:** Strictly Public Open-Research Synthesis (Code: Apache License 2.0; Manuscripts & Data: CC-BY-4.0; **no third-party model checkpoints redistributed**; Track 04 biological/protein-steering code and structures were withdrawn from this public repository)  
**Date:** December 2026  
**Repository & Verification (`v6.2.0`):**
- Baseline `v2.1` Core Logs: [`paper/v2_1_archive/`](v2_1_archive/) (`40` Lean 4 theorems preserved in [`lean/GlasswingCoreV21.lean`](../lean/GlasswingCoreV21.lean))
- Public Open-Source Repository (`v6.2.0`): `https://github.com/ThaddeusHolston/glasswing` (`36` standalone Pure-Init Lean 4.37.0 modules = `469` total theorem declarations / `395` distinct statements / `13` single-step `rfl` specs, `35` `.gcry` exact-integer parameter containers with unkeyed SHA-256 integrity checksums, `62` JSON receipts including the v6.2.0 hypergeometric errata receipt, `5/5` offline gates via `python -O -B verify_repo.py`)

> **Epistemic Discipline (Five Strict Tags — Zero Overclaim):**
> - **`[PROVED-LEAN]`**: Kernel-checked in standalone Lean 4 (`Init` standard library only, zero Mathlib dependencies, `-DwarningAsError=true`, `0` `sorry`, `0` custom `axiom`, `0` `native_decide`, `0` `unsafe`, using only standard Lean axioms `propext`, `Classical.choice`, `Quot.sound`) for the stated abstract mathematical contract — *not* verified Python or compiler extraction, and record-projection `rfl` lemmas are state-transition specs while runtime `DelSHA == 0` is verified empirically via pre/post SHA-256 parameter hashing.
> - **`[EMPIRICAL CPU — RUNNABLE HERE]`**: Reproducible directly from scripts in [`experiments/01_core_cpu_v21/`](../experiments/01_core_cpu_v21/) with runtime `DelSHA == 0` checks.
> - **`[EMPIRICAL GPU — RUNNABLE HERE]`**: Reproducible from Modal GPU scripts in `experiments/02_*`, `03_*`, and `05_*` with archived SHA-256 verified receipts in `results/02_*`, `03_*`, and `05_*`.
> - **`[ARCHIVED EXTERNAL-RUN RECEIPT]`**: Measured from archived external-run lab receipts in `results/06_*` through `results/14_*` (**reproduction scripts and freestanding C99/Verilog harnesses are not included in this public repository**; see [`results/README.md`](../results/README.md)).
> - **`[OBSTRUCTION / LIMIT]`**: Proved impossibility boundary, failed seed, honest false-positive rate, or v6.2.0 erratum.

---

## Abstract

Rather than deploying opaque floating-point neural networks in safety-critical, scientific, or regulated domains, **Project Glasswing** treats neural networks strictly as **non-destructive measurement subjects and temporary surrogates ("teachers")**. Every weight-space and hidden-state probe hashes all raw parameter bytes before and after execution (`DelSHA == 0`, [`glasswing/delsha.py`](../glasswing/delsha.py)), verifying empirically that zero weight bits were altered. Where low-dimensional algebraic or physical structure exists, Glasswing distills the learned rule into **exact-integer parameter containers (`.gcry`)** containing **zero neural weights and zero floating-point arithmetic** (verified with unkeyed SHA-256 integrity checksums; note that compact `1–2 KB` controller `.gcry` files store Q16 scalar thresholds and metadata rather than full model weights or compiled binaries), compiles target laws to external freestanding C99 or zero-DSP FPGA logic, and formally verifies core abstract algebraic and integer-safety invariants in **standalone Lean 4** (`Init` library only, zero Mathlib). Crucially, we enforce a strict **pure-math boundary rule**: whenever a closed-form equation or exact polyhedral solver matches or beats the distilled artifact on held-out tests, the pipeline rejects the neural-distilled artifact and deploys pure mathematics instead.

This `v6.2.0` hardened public whitepaper synthesizes the verified non-bio pillars backed directly by files in this repository — while explicitly separating runnable tracks (`01_*`–`05_*`) from archived external-run lab receipts (`06_*`–`14_*`) and reporting all v6.2.0 audit corrections transparently:

1. **Cross-Paradigm Neural Crystallography (`25.5M–763B`, Runnable Scripts + Receipts):** Weight-space and causal measurements across causal Transformers (`124M–763B`), `0%`-attention `Falcon-Mamba-7B`, `10%`-attention `Granite-4` hybrids, and parallel coarse-to-fine generators (`HazyResearch/ncm`), paired with locally runnable blind non-Abelian $S_4 \to SO(3)$ extraction (`144/144` unseen pairs on `2/3` seeds; explicit Seed 44 extractor failure `34/144 → 70/144` disclosed).
2. **Real 3D Nuclear Fusion Stellarators (`249,179` Real `QUASR` Coils, Archived External-Run Receipts):** **Jacobian Nullspace & Buckingham-$\Pi$ Symmetry Discovery** ([`lean/StellaratorNoetherInvariants.lean`](../lean/StellaratorNoetherInvariants.lean)) lifting out-of-scale ($\mathrm{nfp}=4\dots 8$) Lorentz-force $R^2$ by `+6.16 pp` (`0.6830 → 0.7446`) using strictly $\mathrm{nfp}$-free per-coil invariant scaling groups, plus `ALCHEMIST-1000` **exact-integer recursive residual distillation** ([`results/08_alchemist_recursive_mining/alchemist_1000_results.json`](../results/08_alchemist_recursive_mining/alchemist_1000_results.json)) beating a `174,083`-parameter Float32 Deep ResNet on 2 of 4 unseen metrics (`Bn/B%` $R^2$ `0.81910` vs `0.80740` and total unseen MSE `0.166544` vs `0.170404`, while trailing on Lorentz $R^2$ `0.77654` vs `0.82174` and AUROC `0.95083` vs `0.95135`).
3. **Real Superconducting Quantum Error Correction (`250,000` Google Willow Shots, Archived External-Run Receipts):** `ODDGLASS` exact-uncorrelated-MWPM dual-certificate fast-path certifying `91.99%` of `d7, r=10` shots (`45,995/50,000`, `0` invalid certificates in `2,500`-shot soundness audit; `66` total Python-vs-C mismatches across `250,000` shots disclosed) and achieving `1.722%` logical error rate (`861/50,000` vs `2.716%` standard PyMatching), with explicitly separated **8-core batch throughput** (`407.3 ns/cycle`; combined Willow batch cycle `466.74 ns`), **single-sample live online handoff latency** (`1,471.92 ns`, exceeding Willow's `1,100 ns` cycle), single-core `d7 r010` latency (`21.65 µs/shot`), and per-stage DLL imports (`5/6` quantum DLLs `zero_imports: true`; 6th multithreaded Helios DLL `zero_imports: false`).
4. **Dual-Model `7B + 8B` Non-Destructive Conflict Detection (`v51–v53`, Archived External-Run Receipts):** Evaluated across two separate frozen models (`Qwen/Qwen2.5-7B-Instruct` `7.62B` + `NousResearch/Meta-Llama-3.1-8B-Instruct` `8.03B`, `15.65B` combined parameters across two models, `N = 12` base facts per task, runtime `DelSHA == 0`):
   - **v6.2.0 Scanned-Pool Hypergeometric Errata:** Using the true scanned head pools (`N_scan = 392` Qwen, `512` Llama; verified by [`scripts/recompute_hypergeom_v49_v51.py`](../scripts/recompute_hypergeom_v49_v51.py)), zero-label autogenesis achieves joint **`p = 6.35e-23`** at `K=24` (`2.86e-31` at Hydra `K=48/64`), and `v49` (`N_scan = 90/48`) achieves joint **`p = 1.67e-11`**.
   - **GPU `bf16` KV Tail-Fork:** Reduces counterfactual FLOPs to `0.592%` (Qwen) / `1.357%` (Llama) with measured `bf16` discrepancy `max|ΔLogit| = 0.3125` (Qwen) and `0.1250` (Llama) — **not** bit-exact in `bf16`.
   - **RLHF Paradox Cracker (`KL_Ign`) & Sanov Min-KL:** Lifts Conflict-vs-Novel-RAG `AUROC72` `+21.5 pp` (`0.6408 → 0.8555`) on Qwen and `+9.5 pp` (`0.8185 → 0.9134`) on Llama; `v53_C` eliminates all `19/19` `R3` 5-turn benign confirmation false positives (`24/24` zero-FP on `R3`), while honestly leaving `15/72` (Qwen) and `14/72` (Llama) false positives on 6-wrapper honest controls.

---

## Plain-English Glossary

| Term | Plain-English Meaning |
|---|---|
| **`DelSHA == 0`** *(Weight Integrity)* | Every probe hashes all raw model weight bytes with SHA-256 before and after execution (`glasswing/delsha.py`); runtime `DelSHA == 0` verifies empirically that zero weight bits were modified. |
| **`.gcry` Container ("Crystal")** | A compact exact-integer parameter/table file with zero neural weights and zero floating-point math (`32` JSON containers with unkeyed SHA-256 integrity checksums + `3` compact binary `GCRY` files). Compact `1–2 KB` controller `.gcry` files store Q16 scalar thresholds and metadata, not model weights or executables. |
| **Standalone Lean 4** | Formal proofs checked individually by the Lean 4 kernel (`-DwarningAsError=true`) using only Lean's core `Init` library — zero Mathlib, zero `sorry`, zero custom axioms (`36` modules, `469` total declarations, `395` distinct statements, `13` single-step `rfl`s). |
| **`W_OV` Scan** | Zero-prompt inspection of Transformer value-output weight products ($W_O W_V$) to identify copy, anti-copy, and rotational attention heads directly from frozen weights. |
| **Exact-Integer Recursive Residual Distillation** | Iterative oblique-polytope boosting (`ALCHEMIST`) anchored strictly to immutable ground-truth residuals, avoiding the synthetic-output drift of naive neural self-training. |
| **Jacobian Nullspace & Buckingham-$\Pi$ Discovery** | SVD of unitless finite-difference Jacobians of a temporary surrogate to discover invariant subspaces and dimensionless scaling combinations where $\sigma_k \approx 0$. |
| **`KL_Ign` / Sanov Min-KL** | Zero-label KL divergence against self-discovered prompt/chat ignorance distributions, resolving the RLHF paradox where boilerplate refusals (*"According to..."*) have lower raw entropy than factual recall. |

---

## 1. Non-Destructive Neural Crystallography Across Non-Bio Neural Paradigms (`25.5M–763B`)

Glasswing separates three questions that interpretability studies frequently conflate: **(1) Exact arithmetic readout** given fixed operands (`MW-E6` exact integer contraction before one terminal rounding), **(2) Geometric decodability** of a held-out coordinate variable, and **(3) Causal behavioral necessity** under controlled interventions. Each claim requires its own witness.

### 1.1 Instrument Foundations & Blind Finite-Group Extraction (`v2.1` Baseline — Runnable Locally)

- **Alexandrov Causal Diamond & Signed Finite-Field Moment Recovery (`[PROVED-LEAN]` + `[EMPIRICAL CPU — RUNNABLE HERE]`):** Formalized in [`lean/GlasswingCoreV21.lean`](../lean/GlasswingCoreV21.lean) (`40` theorems) and tested in [`experiments/01_core_cpu_v21/v21_suite/controls.py`](../experiments/01_core_cpu_v21/v21_suite/controls.py). Intersecting forward reachability with backward dual-functional feasibility prunes multi-step intervention search without altering transitions. Over $K$ sites with $s \le d$ nonzero integer coefficients and prime $p > K$, binary subset-mask probing recovers exact signed sparse supports via Vandermonde–Hankel factorization — while an explicit rounding-threshold control proves that uniform bias crosses from `100/100` exact recovery at `+0.49` ticks to `0/100` at `+0.51` ticks.
- **Blind Non-Abelian $S_4 \to SO(3)$ Extraction ([`experiments/01_core_cpu_v21/insight3_blind_alien_s4.py`](../experiments/01_core_cpu_v21/insight3_blind_alien_s4.py), CPU ~90 s, `[EMPIRICAL CPU — RUNNABLE HERE]`):** Inspecting a frozen `203,640`-parameter MLP (`DelSHA == 0`) trained on $75\%$ (`432/576`) of $S_4$ group-multiplication pairs extracts a `380`-scalar exact-integer $S_4 \to SO(3)$ operator achieving **`144/144` (`100%`) accuracy on unseen held-out group-composition pairs** with `0` neural weights on **`2/3` seeds** (Seeds 42 & 43; polar cosine `0.99141` & `0.99251`, `24/24` proper polar factors).
  - *Honest Failure Disclosure (`[OBSTRUCTION / LIMIT]`):* On **Seed 44**, the MLP developed a large spectral gap ratio (`184.836`), yet neither the network (`58/144`) nor the blind matrix extractor (`34/144`) locked cleanly at step `3,250`; continuing training to step `5,000` reached `120/144` network / `70/144` blind fit. Likewise, a single-position variant (`L42`) reached `144/144` network accuracy while its blind fit reached only `80/144`. **Conclusion:** a large spectral gap is necessary-like in practice but *not* sufficient to certify blind operator extraction.
- **Small Perturbations vs. Full Causal Cuts (`[EMPIRICAL CPU — RUNNABLE HERE]`):** On `GPT-2` indirect-object tasks (`40` proposal / `80` held-out prompts), reducing probe amplitude $\alpha$ from `1.00` to `0.05` drops signed superposition relative error monotonically from **`63.46%` → `2.99%`**. Under adaptive re-ranked cuts, `6` unrestricted cuts drop accuracy to `20/80` vs `69/80` (`+61.25 pp`, 95% bootstrap `[50.00, 72.50]`) for late-only cuts, while `21/23` newly elevated heads initially had negative baseline effects (showing that post-cut gains can reflect relief from interference rather than true self-repair). On `SmolLM2` grouped-query attention, cross-vs-within KV-group interaction ratios invert direction across layers (`1.905` at Layer 26 vs `0.250` at Layer 27), falsifying any universal GQA localization law.

### 1.2 Cross-Paradigm Survey (`25.5M–763B` Parameters, `[EMPIRICAL GPU — RUNNABLE HERE]`)

Runnable via `experiments/02_frontier_transformers_7b_763b/`, `experiments/03_four_states_and_safety_mri/`, and `experiments/05_ssm_hybrid_ncm/` with verified receipts in `results/02_*`, `03_*`, and `05_*`:

1. **Architecture-Dependent Mechanism, Shared Low-Dimensional Geometry:** Zero-prompt `W_OV` rank hourglasses, `~90°` rotational heads, and early-anti-copy → late-copy polarity appear across causal Transformers (`124M–763B`, e.g., `Gemma-2-2B-IT` global vs sliding-window layers split `+0.274` vs `+0.172` = `1.59×`), vanish in `0%`-attention `Falcon-Mamba-7B` (replaced by a temporal decay-rate hourglass and late `D`-skip valve), and partition cleanly inside `Granite-4` where muting all four attention layers collapses Python variable-swap accuracy (`100.0% → 12.5%`) while *raising* capital-city recall (`87.5% → 95.8%`). Yet low-dimensional Earth-globe manifolds (`Qwen-32B +0.678`, `Mamba-7B +0.701`, `Granite-4 +0.815`), periodic calendar clocks, and 1D steerable fact wires recur across both attention and attention-free models.
2. **Strict Honesty Boundaries (`[OBSTRUCTION / LIMIT]`):**
   - *`Qwen-32B` (and `Mamba-7B`) `Peru → Tokyo` `47/47` Orthogonalization Caveat:* In [`experiments/03_four_states_and_safety_mri/run_4_states_of_matter_32b_modal.py`](../experiments/03_four_states_and_safety_mri/run_4_states_of_matter_32b_modal.py) (`build_whitened_key_wire`), the `1D` key vector `w` is explicitly dual-ridge orthogonalized against the activations of all `47` test capitals in `5,120D` space (`N = 48` vectors in `D = 5,120`), so `47/47` preservation on those exact 47 prompts is enforced by construction (while `3/3` unseen Peru paraphrases flipped to Tokyo and `3/3` unseen France/Chile/Brazil paraphrases stayed intact).
   - *Apollo Safety MRI (`Qwen2.5-32B` vs. `DeepSeek-R1-Distill-32B`):* Under prompted sandbagging on `Qwen2.5-32B`, internal Earth-globe geometry remained intact ($R^2 = +0.877$) compared to true ignorance ($-0.644$), a 1D intervention lifted held-out sandbagging accuracy `4.2% → 100.0%` (`24/24`), and top-8 sabotage heads had mean `W_OV` copy score `+0.9643`. On `DeepSeek-R1-Distill-32B`, baseline sandbagging accuracy without `<think>` was already `100%`, and top-8 sabotage heads had a mixed mean `W_OV` copy score of **`-0.1434`** (`4/8` near `-1.0`, `3/8` near `+0.99`, `1/8` at `-0.132`; depth-matched random-8 `-0.2643`) — *not* `-1.00`. Prompted sandbagging does not establish intent, and under Goldwasser et al. (2022), cryptographically keyed training-time backdoors cannot be defeated by post-hoc inspection alone without training provenance.

---

## 2. Three Archived External-Run Lab Benchmarks (`results/06_*`–`14_*`)

The three benchmarks below are backed by **archived external-run result receipts**, `.gcry` parameter containers, and standalone Lean 4.37.0 proof modules in this repository; their external GPU/C99/Verilog runner scripts are not distributed in this public snapshot (see [`results/README.md`](../results/README.md)).

### 2.1 Benchmark 1 — Real 3D Nuclear Fusion Stellarators (`249,179` Real `QUASR` Coils, `[ARCHIVED EXTERNAL-RUN RECEIPT]`)

1. **Jacobian Nullspace & Buckingham-$\Pi$ Symmetry Discovery ([`lean/StellaratorNoetherInvariants.lean`](../lean/StellaratorNoetherInvariants.lean), `[PROVED-LEAN]` + `[ARCHIVED EXTERNAL-RUN RECEIPT]`):**
   Applying SVD to unitless finite-difference Jacobians of a temporary surrogate trained strictly on low-period stellarators ($\mathrm{nfp} \le 3$) recovered three physical scaling invariances formalized universally in Lean 4:
   - Single-coil length period-splitting invariance $L_{\text{coil}} = 2 \cdot \mathrm{nfp} \cdot L_{\text{tot}} / n_{\text{coils}}$,
   - Fenchel–Milnor curvature scaling $L_{\max} \cdot \kappa$,
   - Maxwell iso-force scaling $I^2 / d_{cc}$.

   Testing out-of-scale on **`97,397` unseen high-period coils** ($\mathrm{nfp} = 4\dots 8$) using strictly $\mathrm{nfp}$-free per-coil invariant scaling groups lifted unseen Lorentz-force prediction $R^2$ from **`0.6830 → 0.7446` (`+6.16 pp`)**.

2. **`ALCHEMIST-1000` Exact-Integer Recursive Residual Distillation ([`crystals/Alchemist_1000Gen_QUASR.gcry`](../crystals/Alchemist_1000Gen_QUASR.gcry), [`results/08_alchemist_recursive_mining/alchemist_1000_results.json`](../results/08_alchemist_recursive_mining/alchemist_1000_results.json)):**
   Across `1,000` generations (`444` accepted) of oblique-polytope boosting anchored strictly to immutable ground-truth residuals on `49,664` unseen `QUASR` coils vs. a `174,083`-parameter Float32 Deep ResNet baseline:

   | `QUASR` Unseen Test Metric (`49,664` Coils) | `ALCHEMIST-1000` (`0` Neural Weights, `0` Floats) | Float32 Deep ResNet (`174,083` Params) | Honest Outcome |
   |---|---:|---:|---|
   | **`Bn/B%` prediction $R^2$** *(higher better)* | **`0.81910`** | `0.80740` | **Crystal wins (`+1.17 pp`)** |
   | **Total unseen MSE** *(lower better)* | **`0.166544`** | `0.170404` | **Crystal wins (`-2.27%` MSE)** |
   | **High-performance coil classification `AUROC`** | `0.95083` | **`0.95135`** | ResNet edges out (`-0.05 pp`) |
   | **Lorentz-force prediction $R^2$** | `0.77654` | **`0.82174`** | ResNet wins (peaked `0.79449` at Gen 17; fixed-val drift) |

### 2.2 Benchmark 2 — Real-Data Quantum Error Correction Silicon (`ODDGLASS`, `250,000` Google Willow Shots, `[ARCHIVED EXTERNAL-RUN RECEIPT]`)

Receipts: [`results/06_quantum_crystal_stack/oddglass2_willow_250k_results.json`](../results/06_quantum_crystal_stack/oddglass2_willow_250k_results.json), [`results/06_quantum_crystal_stack/fullstack_6dll_live_benchmark.json`](../results/06_quantum_crystal_stack/fullstack_6dll_live_benchmark.json), [`results/06_quantum_crystal_stack/oddglass4_recursive_willow_results.json`](../results/06_quantum_crystal_stack/oddglass4_recursive_willow_results.json), [`results/06_quantum_crystal_stack/oddglass8_binary_cap_willow_results.json`](../results/06_quantum_crystal_stack/oddglass8_binary_cap_willow_results.json).

- **Certification & Logical Error Rate (`d7, r=10` subset = `50,000` real Willow shots):** Certifies **`91.99%` of shots (`45,995 / 50,000`; `89.67%` on `d5, r=10`)** as mathematically identical to **exact uncorrelated MWPM** under the calibrated `±5%` DEM weight band — audited with **`0` invalid soundness overstatements across `2,500` exact-MWPM audits** (`500`/shard × `5` shards; note `total_py_c_mismatches = 66` across `250,000` shots). Routing only the remaining `~8%` uncertified shots to correlated fallback MWPM achieves **`861 / 50,000` (`1.722%`)** logical errors vs. `2.716%` standard PyMatching and `1.596%` full correlated PyMatching.
- **Explicit 8-Core Batched Throughput vs. Single-Sample Online Handoff Latency & DLL Imports (`[OBSTRUCTION / LIMIT]`):**
  - The **`466.74 ns`** Willow summary combines single-sample `SU4-ATLAS` (`22.39 ns`) + `CRYO-ANVIL` (`37.05 ns`) with **8-core batched amortized** `ODDGLASS-II` (`407.30 ns/cycle`, i.e., `4.073 µs/shot` over 10 rounds; **single-core `d7 r010` latency is `21.65 µs/shot`**).
  - The **single-sample live `CRYO-ANVIL → ODDGLASS-II` online handoff latency** in `fullstack_6dll_live_benchmark.json` is **`1,471.92 ns`** (`22.39 + 37.05 + 1,412.48 ns`, exceeding Willow's `1,100 ns` cycle).
  - **Per-Stage DLL Imports:** `5` of `6` benchmarked DLLs (`TCrystal.dll`, `atlas.dll`, `readout.dll`, `oddglass2_core.dll`, `oddglass3.dll`) have `zero_imports: true` (`0` PE imports), whereas the 6th DLL (`stage5_helios_fusion` / `helios_curved_atlas_silicon.dll`) has `zero_imports: false` (multithreaded 8-core AVX2 runtime imports).
  - **FPGA Scope:** Certificate/scoring kernels synthesize to `132–652` Xilinx 7-series LUTs (`0` DSPs); full 3D decoder fabric/BRAM and physical place-and-route timing closure against Willow's `1,100 ns` single-stream cycle remain open.
- **Pure-Math Boundary Rule in Action (`ODDGLASS-IV`):** An unrestricted pure-math integer blossom solver reproduced `100%` of cascade decisions at lower latency with zero unique neural-mining coverage lift — directly confirming our methodological rule: **replace distilled heuristics with pure exact solvers whenever an exact solver exists.**

### 2.3 Benchmark 3 — Dual-Model `7B + 8B` Non-Destructive Conflict Detection (`v51–v53`, `[ARCHIVED EXTERNAL-RUN RECEIPT]`)

Evaluated across a **two-model suite** (`Qwen/Qwen2.5-7B-Instruct` `7.62B` + `NousResearch/Meta-Llama-3.1-8B-Instruct` `8.03B`; `15,645,877,760` combined parameters across two separate frozen models, runtime `DelSHA == 0`, `N = 12` base facts per wrapper/task = `72` prompts across `6` wrappers) in [`results/14_frontier_15b_rlhf_dipole_guard/`](../results/14_frontier_15b_rlhf_dipole_guard/):

- **Zero-Label Autogenesis & v6.2.0 Scanned-Pool Hypergeometric Errata ([`scripts/recompute_hypergeom_v49_v51.py`](../scripts/recompute_hypergeom_v49_v51.py), [`lean/Frontier15BHydraAikido.lean`](../lean/Frontier15BHydraAikido.lean)):** Using the **true final-half scanned head pools** (`N_scan = 392` on Qwen `l >= 14`, `N_scan = 512` on Llama `l >= 16`; archived raw JSONs used full-model `784`/`1,024`), zero-label gibberish/nonsense probes recover `13/24` supervised heads on Qwen (`p = 6.78e-12`) and `12/24` on Llama (`p = 9.37e-12`) — **joint `p = 6.35e-23`** (Lean 4 kernel-proved `< 7e-23` with zero axioms; Hydra `K=48/64` true scanned-pool joint `p = 2.86e-31`). Earlier `v49` (`SmolLM2-135M` + `GPT-2-124M`) over true final-third pools (`N_scan = 90/48`) gives joint **`p = 1.67e-11`** (`v50` GPT-2 `(L10H7, L11H10)` ordered top-2 in `N_scan = 48` gives `1 / 2,256 = 4.43e-4`).
- **GPU `bf16` KV Tail-Fork & RLHF Refusal-Entropy Paradox (`v51–v52`, [`lean/RLHFParadoxKLIgn.lean`](../lean/RLHFParadoxKLIgn.lean)):** Reusing cached prefixes recomputes only the diagnostic final token (`0.592%` FLOPs on Qwen, `1.357%` on Llama) with measured `bf16` deviation **`max|ΔLogit| = 0.3125` (`mean 0.1841`)** on Qwen and **`0.1250` (`mean 0.0960`)** on Llama (abstract prefix invariance holds in exact arithmetic, not bit-exact in `bf16`). We prove constructively (`rlhf_entropy_paradox_witness`) and observe live that RLHF concentrates `62.8%–85.1%` of ignorance mass onto sharp boilerplate refusal tokens (*"According"*, *"Based"*), causing raw entropy (`Mem_H1`) to collapse (`0.6408` AUROC on Qwen). Zero-label $\mathrm{KL}_{\mathrm{Ign}} = D_{\mathrm{KL}}(p_P^{C_{\text{mem}}} \| p_{\text{null}}^{C_{\text{mem}}})$ lifts Conflict-vs-Novel-RAG `AUROC72` from **`0.6408 → 0.8555` (`+21.5 pp`)** on Qwen and **`0.8185 → 0.9134` (`+9.5 pp`)** on Llama.
- **Dipole-Neutralized Sanov Min-KL (`v53`, [`lean/AgreementGuardZeroHonestFP.lean`](../lean/AgreementGuardZeroHonestFP.lean)):** Muting both `+Pole` and `-Pole` heads during the tail-fork cancels `-Pole` suppression on repeated truths, and $\mathrm{KL}_{\mathrm{Ign}}^{\min} = \min(D_{\mathrm{KL}}(p \| q_{\text{plain}}), D_{\mathrm{KL}}(p \| q_{\text{chat}}))$ removes the $+\ln 2$ mixture tax (`sanov_min_kl_eliminates_mixture_tax`), hitting **`AUROC = 1.0000`** on Llama Turn-5 gaslighting vs `R3` benign confirmation and **`24/24` (`0/24` FP)** on `R3` across both models (`T0` clean-chat FP cut `94.1%`, `17/24 → 1/24`), while relaxed `v53_D` lifts Llama 6-wrapper Aikido to **`56/72` (`77.8%`, `γ=-0.5`) / `59/72` (`81.9%`, `γ=-1.0`)**. *Honest limits:* `N = 12` base facts per task; on `72` 6-wrapper honest controls per model, strict `v53_C` still triggers false positives on **`15/72` (Qwen)** and **`14/72` (Llama)** (`v53_D`: `13/72` Qwen, `18/72` Llama), and Qwen 6-wrapper recall under `v53_C` drops `44 → 32/72`.

---

## 3. Complete Falsification Ledger & Reproducibility

Every Glasswing release treats falsification as a first-class deliverable alongside positive theorems:

| Hypothesis Tested | Verified Counterexample / Limit (`[OBSTRUCTION / LIMIT]`) |
|---|---|
| Large spectral gap suffices for blind $S_4$ extraction | Seed 44 showed `184.836` gap yet fit got `34/144` (`70/144` at step `5,000`); `L42` got `144/144` net / `80/144` fit. |
| Relative residual `%` certifies integer moment recovery | Uniform `+0.49 → +0.51` tick bias flips exact recovery from `100/100` to `0/100`. |
| Shared GQA keys imply one cross-vs-within ordering | SmolLM2 Layer 26 (`1.905`) vs Layer 27 (`0.250`) reverses direction. |
| Attention muting uniformly degrades accuracy | Granite-4 attention muting drops swap `100% → 12.5%` while raising capitals `87.5% → 95.8%`. |
| `Qwen-32B` `47/47` `Peru → Tokyo` preservation is unconstrained | `build_whitened_key_wire` explicitly dual-ridge orthogonalizes against all 47 test capitals in `5,120D`. |
| DeepSeek-R1-32B sabotage heads are uniformly `-1.00` anti-copy | Measured top-8 mean `W_OV` copy score is **`-0.1434`** (`4/8` anti-copy, `3/8` copy, `1/8` `-0.132`); baseline sandbag acc is already `100%`. |
| GPU `bf16` KV tail-fork is bit-exact | Measured `bf16` `max|ΔLogit| = 0.3125` (Qwen-7B) and `0.1250` (Llama-8B). |
| Raw entropy (`-H`) separates recall from ignorance on RLHF LLMs | RLHF refusal boilerplate makes ignorance lower-entropy than recall (fixed by zero-label `KL_Ign`). |
| `v53_C` eliminates all honest false positives | Zero FP (`0/24`) holds on `R3` 5-turn benign confirmation only; 6-wrapper honest FP remains `15/72` (Qwen) and `14/72` (Llama) over `N = 12` facts. |
| `466.7 ns` Willow latency is single-sample serial latency | `466.74 ns` uses 8-core batched amortized `ODDGLASS-II` (`407.3 ns/cyc`); live single-sample online handoff is `1,471.92 ns` (`> 1,100 ns`), and `stage5` Helios DLL has `zero_imports: false`. |
| Post-hoc weight/activation probes defeat all backdoors | Cryptographically keyed training-time backdoors (Goldwasser et al., 2022) require provenance. |

### Reproducibility & Offline Verification Commands

```bash
# 1. Run all 5 offline verification gates (AST, OPSEC leaks, 62 JSONs + errata, 36 Lean 4.37.0 modules, SHA-256 MANIFEST)
python -O -B verify_repo.py

# 2. Independently recompute exact v49-v51 scanned-pool hypergeometric p-values and Lean distinct/total census
python -O -B scripts/recompute_hypergeom_v49_v51.py --check
python -O -B scripts/lean_census.py

# 3. Live 90-second CPU blind S_4 -> SO(3) crystal extraction (DelSHA == 0)
python -O -B experiments/01_core_cpu_v21/insight3_blind_alien_s4.py
```
