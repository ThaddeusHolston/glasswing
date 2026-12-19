# Project Glasswing v4.0 Preprint & Public Breakthroughs Whitepaper
### *Non-Destructive Neural Crystallography, Exact-Integer Law Extraction, the Four Formation Laws, and Moment-Annihilation Observability Across Physics, Quantum Silicon, Frontier LLMs, and Preclinical Cardiac Assays*

**Author:** Thaddeus Holston (`thaddeusholston@gmail.com`, Jellyball LLC d/b/a Jubilee Cert)  
**Scope & License:** Strictly Public Open-Research Synthesis (Code: MIT License; Manuscripts & Data: CC-BY-4.0; **no third-party model checkpoints redistributed**)  
**Date:** December 2026  
**Sealed Predecessor Manuscripts (Preserved Read-Only):**
- Double-Blind NeurIPS `v2.1` Submission Bundle: `glasswing_neurips_whitepaper_v2_1/` (`glasswing_neurips_v2_1_anonymous.pdf`, `28` pages, `40` Lean 4.36.0 theorems, `verify_bundle_v2_1.py` exit `0`, `12,560` protected hashes untouched)
- Signed Flagship `v3.0` Five-Paradigm Preprint: `paper/v3_0/glasswing_v3_0_preprint.pdf` (`45` Lean 4 theorems, `MANIFEST.sha256` untouched)
- Public Open-Source Repository (`v6.1.0`): `https://github.com/ThaddeusHolston/glasswing` (`36` standalone Lean 4.37.0 modules = `469` theorems, `35` signed `.gcry` artifacts, `71` SHA-256 verified JSON receipts, `6/6` offline gates via `python -O -B verify_repo.py`)

> **Epistemic Discipline (Five Strict Tags — Zero Overclaim):**
> - **`[PROVED-LEAN]`**: Kernel-checked in standalone Lean 4 (`Init` standard library only, zero Mathlib dependencies, `-DwarningAsError=true`, `0` `sorry`, `0` custom `axiom`, `0` `native_decide`, `0` `implemented_by`, using only standard Lean axioms `propext`, `Classical.choice`, `Quot.sound`) for the stated abstract mathematical contract — *not* verified Python or compiler extraction.
> - **`[EMPIRICAL CPU]`**: Freshly executed locally on CPU with SHA-256 receipts and zero weight modification (`DelSHA == 0`).
> - **`[EMPIRICAL GPU]`**: Measured directly from archived SHA-256 verified NVIDIA A100 receipts (`DelSHA == 0`), reporting both wins and honest failures/caveats verbatim.
> - **`[CONSTRUCTED CONTROL]`**: Synthetic or adversarial control designed specifically to falsify an overbroad claim.
> - **`[OBSTRUCTION / LIMIT]`**: Proved impossibility boundary, failed seed, or empirical failure mode.

---

## Abstract

Rather than deploying opaque floating-point neural networks in safety-critical, scientific, or regulated domains, **Project Glasswing** treats neural networks strictly as **non-destructive measurement subjects and temporary surrogates ("teachers")**. Every weight-space and hidden-state probe hashes all raw parameter bytes before and after execution (`DelSHA == 0`), proving zero bits were altered. Where low-dimensional algebraic or physical structure exists, Glasswing distills the learned rule into **signed, exact-integer artifacts (`.gcry`)** containing **zero neural weights and zero floating-point arithmetic**, compiles them to freestanding zero-import C99 (or zero-DSP FPGA logic), and formally verifies their algebraic and integer-safety invariants in **standalone Lean 4** (`Init` library only, zero Mathlib). Crucially, we enforce a strict **pure-math boundary rule**: whenever a closed-form equation or exact polyhedral solver matches or beats the distilled artifact on held-out tests, the pipeline rejects the neural-distilled artifact and deploys pure mathematics instead.

This `v4.0` public whitepaper synthesizes four independently verified pillars spanning `25.5M` to `763B` frozen parameters, real fusion plasma coils, real superconducting quantum error-correction hardware, and preclinical cardiac assay theory — while tightening every specialist-reviewed framing boundary and preserving all sealed `v2.1` / `v3.0` submission archives intact:

1. **Five-Paradigm Neural Crystallography (`25.5M–763B`):** Cross-architecture weight-space and causal measurements across causal Transformers, `0%`-attention `Falcon-Mamba-7B`, `10%`-attention `Granite-4` hybrids, parallel coarse-to-fine generators, and `ESM-2` protein encoders, paired with blind non-Abelian $S_4 \to SO(3)$ extraction (`144/144` unseen pairs on `2/3` seeds; explicit Seed 44 extractor failure `34/144 → 70/144` disclosed).
2. **Three Flagship Physical, Quantum & Frontier-LLM Benchmarks:**
   - Real 3D nuclear fusion stellarators (`249,179` real `QUASR` coils): **Jacobian Nullspace & Buckingham-$\Pi$ Symmetry Discovery** lifting out-of-scale ($\mathrm{nfp}=4\dots 8$) Lorentz-force $R^2$ by `+6.16 pp` (`0.6830 → 0.7446`) using strictly $\mathrm{nfp}$-free per-coil invariant scaling groups, plus `ALCHEMIST-1000` **exact-integer recursive residual distillation** beating a `174,083`-parameter Float32 Deep ResNet in `Bn/B%` prediction $R^2$ (`0.81910` vs `0.80740`) and total unseen MSE (`0.166544` vs `0.170404`).
   - Real superconducting quantum error correction (`250,000` Google Willow shots): `ODDGLASS` exact-uncorrelated-MWPM dual-certificate fast-path certifying `91.99%` of `d7, r=10` shots (`45,995/50,000`, `0` invalid certificates in `2,500`-shot soundness audit) and achieving `1.722%` logical error rate (`861/50,000` vs `2.716%` standard PyMatching), with explicitly separated 8-core batch throughput (`407.3 ns/cycle`), single-core latency (`21.65 µs/shot`), and FPGA certificate-kernel LUT count (`132–652` LUTs, `0` DSPs).
   - Frontier `15.65B` non-destructive inference-time conflict detection (`Qwen2.5-7B` + `Llama-3.1-8B`, `DelSHA == 0`): `0.59%–1.36%`-FLOP bit-exact `bf16` KV tail-forking, zero-label `KL_Ign` resolving the RLHF refusal-entropy paradox (`+21.5 pp` / `+9.5 pp` AUROC), and Dipole-Neutralized Sanov Min-KL eliminating all `19/19` 5-turn benign confirmation false positives (`24/24` zero-FP on `R3`, while honestly noting `15/72` and `14/72` FP on 6-wrapper honest controls).
3. **The Four Formation Laws of Neural Crystallography (`CrystalFormationLaws.lean`, `33` Public / `40` Total Pure-`Init` Lean 4.37.0 Theorems):** Proves and empirically falsification-tests (I) **Architecture-Invariant Canonical Convergence** (`3/3` bit-identical `.gcry` SHA-256 across structurally disjoint MLP, GRU, and Bilinear-Attention networks with `0` shared weight-matrix shapes), (II) **Periodic Table & Pre-Mining Prediction** (`18/18` exact tier & `(K, R)` classification, `3/3` decoy rejections, zero-fit query scaling $R^2 = 0.9249$), (III) **Information-Theoretic Q16 Ville Detection Latency** ($R^2 = 0.9963$ across `6,000` drifted trials, `0/1,000` null false alarms), and (IV) **Continuous Recursive Residual Distillation Crossing Law** (`50×` blind extrapolation `Gen ≤ 20 → 1,000` on real `QUASR`, paired with two explicit falsification controls: real adaptive-validation Lorentz drift and high-frequency chaotic spectral floors).
4. **Applied Observability Transfer — Preclinical Cardiac `PKP2` / ARVC Minimum-Beat Recovery Assay (`MinBeatAssayV31.lean`, `34` Pure-`Init` Lean 4.37.0 Theorems + `7,168 B` Zero-FP C99 Silicon):** Applies unified zero-factor moment-annihilation math together with Laws III & IV to design a strictly preclinical, clinically humble, fail-closed (`ABSTAIN_NO_WETLAB_EHT_DATA`) engineered-heart-tissue (EHT) recovery assay resolving a 4-beat blind window with `max_null_FA = 0.0049` across `90,000` null trials, `0 / 180,000` blind-window stops, Law III zero-fit $R^2 = 0.968$ (`MAE = 0.43` beats), and `4/4` adversarial physiological controls passed.

---

## Plain-English Glossary

| Term | Plain-English Meaning |
|---|---|
| **`DelSHA == 0`** *(Weight Integrity)* | Every probe hashes all raw model weight bytes with SHA-256 before and after execution; `DelSHA == 0` certifies that zero weight bits were modified. |
| **`.gcry` Artifact ("Crystal")** | A compact, signed, exact-integer lookup/operator file with zero neural weights and zero floating-point math, compiled to freestanding zero-import C99 or zero-DSP FPGA logic. |
| **Standalone Lean 4** | Formal proofs checked by the Lean 4 kernel (`-DwarningAsError=true`) using only Lean's core `Init` standard library — zero Mathlib dependencies, zero `sorry`, zero custom axioms. |
| **`W_OV` Scan** | Zero-prompt inspection of Transformer value-output weight products ($W_O W_V$) to identify copy, anti-copy, and rotational attention heads directly from frozen weights. |
| **Exact-Integer Recursive Residual Distillation** | Iterative oblique-polytope boosting (`ALCHEMIST`) anchored strictly to immutable ground-truth residuals across rotating validation folds, avoiding the synthetic-output drift of naive model collapse. |
| **Jacobian Nullspace & Buckingham-$\Pi$ Discovery** | SVD of unitless finite-difference Jacobians of a surrogate model to discover invariant subspaces and dimensionless/scaling combinations where $\sigma_k \approx 0$. |
| **`KL_Ign` / Sanov Min-KL** | Zero-label KL divergence against self-discovered prompt/chat ignorance distributions, resolving the RLHF paradox where boilerplate refusals (*"According to..."*) have lower raw entropy than factual recall. |

---

## 1. Non-Destructive Neural Crystallography Across Five Neural Paradigms (`25.5M–763B`)

Glasswing separates three questions that interpretability studies frequently conflate: **(1) Exact arithmetic readout** given fixed operands (`MW-E6` exact integer contraction before one terminal rounding), **(2) Geometric decodability** of a held-out coordinate variable, and **(3) Causal behavioral necessity** under controlled interventions. Each claim requires its own witness.

### 1.1 Instrument Foundations & Blind Finite-Group Extraction (`v2.1` Sealed Baseline)

- **Alexandrov Causal Diamond & Signed Finite-Field Moment Recovery (`[PROVED-LEAN]` + `[CONSTRUCTED CONTROL]`):** Intersecting forward reachability with backward dual-functional feasibility prunes multi-step intervention search without altering transitions. Over $K$ sites with $s \le d$ nonzero integer coefficients and prime $p > K$, decomposing $i^j \bmod p$ into binary subset masks yields $Q = 1 + (2d - 1)\lceil \log_2 p \rceil$ probes recovering exact signed sparse supports via Vandermonde–Hankel factorization — while an explicit rounding-threshold control proves that uniform bias crosses from `100/100` exact recovery at `+0.49` ticks to `0/100` at `+0.51` ticks (highlighting why floating-point relative residuals cannot be equated with an absolute half-tick guarantee).
- **Blind Non-Abelian $S_4 \to SO(3)$ Extraction (`insight3_blind_alien_s4.py`, CPU ~90s, `[EMPIRICAL CPU]`):** Inspecting a frozen `203,648`-parameter MLP (`DelSHA == 0`) trained on $75\%$ (`432/576`) of $S_4$ group-multiplication pairs extracts a `380`-scalar exact-integer $S_4 \to SO(3)$ operator achieving **`144/144` (`100%`) accuracy on unseen held-out group-composition pairs** (the held-out 25% of $24 \times 24 = 576$ pairs) with `0` neural weights on **`2/3` seeds** (Seeds 42 & 43; polar cosine `0.99141` & `0.99251`, `24/24` proper polar factors).
  - *Honest Failure Disclosure (`[OBSTRUCTION / LIMIT]`):* On **Seed 44**, the MLP developed a large spectral gap ratio (`184.836`), yet neither the network (`58/144`) nor the blind matrix extractor (`34/144`) locked cleanly at step `3,250`; continuing training to step `5,000` reached `120/144` network / `70/144` blind fit. Likewise, a single-position variant (`L42`) reached `144/144` network accuracy while its blind fit reached only `80/144`. **Conclusion:** a large spectral gap is necessary-like in practice but *not* sufficient to certify blind operator extraction.
- **Small Perturbations vs. Full Causal Cuts (`[EMPIRICAL CPU]`):** On `GPT-2` indirect-object tasks (`40` proposal / `80` held-out prompts), reducing probe amplitude $\alpha$ from `1.00` to `0.05` drops signed superposition relative error monotonically from **`63.46%` → `2.99%`**. Under adaptive re-ranked cuts, `6` unrestricted cuts drop accuracy to `20/80` vs `69/80` (`+61.25 pp`, 95% bootstrap `[50.00, 72.50]`) for late-only cuts, showing that static initial rankings miss downstream dependencies — while `21/23` newly elevated heads initially had negative baseline effects (showing that post-cut gains can reflect relief from interference rather than true self-repair). On `SmolLM2` grouped-query attention, cross-vs-within KV-group interaction ratios invert direction across layers (`1.905` at Layer 26 vs `0.250` at Layer 27), falsifying any universal GQA localization law.

### 1.2 Five Neural Paradigms (`25.5M–763B` Parameters, `[EMPIRICAL GPU]`)

Across causal Transformers (`GPT-2-124M`, `SmolLM2-135M`, `Gemma-2-2B-IT`, `Qwen2.5-7B/32B`, streamed `763B` Flash attention), `0%`-attention recurrent state-space models (`Falcon-Mamba-7B`), `10%`-attention hybrids (`Granite-4`), parallel coarse-to-fine generators, and bidirectional protein encoders (`ESM-2-650M/3B` vs `AF-Q99959-F1` / `Boltz-2` `PKP2`):

1. **Architecture-Dependent Mechanism, Shared Low-Dimensional Geometry:** Zero-prompt `W_OV` rank hourglasses, `~90°` rotational heads, and early-anti-copy → late-copy polarity appear across causal Transformers (`124M–763B`, e.g., `Gemma-2-2B-IT` global vs sliding-window layers split `+0.274` vs `+0.172` = `1.59×` in `11.6 s`), vanish in `0%`-attention `Falcon-Mamba-7B` (replaced by a temporal decay-rate hourglass and late `D`-skip valve), and partition cleanly inside `Granite-4` where muting all four attention layers collapses Python variable-swap accuracy (`100.0% → 12.5%`) while *raising* capital-city recall (`87.5% → 95.8%`). Yet low-dimensional Earth-globe manifolds, periodic calendar clocks, and 1D steerable fact wires recur across both attention and attention-free models.
2. **Strict Honesty Boundaries (`[OBSTRUCTION / LIMIT]`):**
   - *Instructed Sandbagging vs. Keyed Backdoors:* Under prompted sandbagging on `Qwen2.5-32B`, internal Earth-globe geometry remained intact ($R^2 = +0.877$) compared to true ignorance ($-0.644$), and a 1D intervention lifted held-out sandbagging accuracy from `4.2%` to `100.0%` (`24/24`). However, prompted sandbagging is confounded with prompt wording and does **not** establish intent — and under the cryptographic model of Goldwasser et al. (2022), cryptographically undetectable keyed training-time backdoors cannot be defeated by post-hoc behavioral or weight inspection alone without training provenance.
   - *Protein Split Sensitivity:* On human `PKP2` (`UniProt Q99959`), `ESM-2` coordinate prediction achieves high interleaved $R^2$ but drops sharply on contiguous sequence splits; structural predictions and close inter-atomic distances (`Boltz-2`) never establish experimental binding, pathogenicity, or clinical efficacy.

---

## 2. Three Flagship Physical, Quantum & Frontier-LLM Benchmarks

All three benchmarks below reflect the exact hostile-referee-hardened scope, variable definitions, and matched baselines from `COMPRESSION_LAWS_OVERVIEW_EXTERNAL.md` and `glasswing_github_repo` (`v6.1.0`).

### 2.1 Flagship Benchmark 1 — Real 3D Nuclear Fusion Stellarators (`249,179` Real `QUASR` Coils)

1. **Jacobian Nullspace & Buckingham-$\Pi$ Symmetry Discovery (`run_noether_pi_distiller.py`, `[EMPIRICAL CPU]`):**
   Applying SVD to unitless finite-difference Jacobians of a temporary surrogate trained strictly on low-period stellarators ($\mathrm{nfp} \le 3$) blindly recovered three physical invariants:
   - Single-coil length period-splitting invariance:
     $$L_{\text{coil}} = \frac{2 \cdot \mathrm{nfp} \cdot L_{\text{tot}}}{n_{\text{coils}}}$$
     where $\mathrm{nfp}$ is the number of field periods, $L_{\text{tot}}$ is conductor length per half-field-period, and $n_{\text{coils}}$ is total coils around the torus;
   - Fenchel–Milnor curvature scaling $L_{\max} \cdot \kappa$ (where $L_{\max}$ is maximum single-coil length and $\kappa$ is curvature);
   - Maxwell iso-force scaling $I^2 / d_{cc}$ (where $I$ is coil current and $d_{cc}$ is coil-to-coil spacing).

   Testing out-of-scale on **`97,397` unseen high-period coils** ($\mathrm{nfp} = 4\dots 8$) using strictly $\mathrm{nfp}$-free per-coil invariant scaling groups ($L_{\max}\cdot\kappa$, $I^2 / d_{cc}$, and $d_{cs} / d_{cc}$, where $d_{cs}$ is coil-to-plasma-surface distance) rather than raw $\mathrm{nfp}$ or half-period totals lifted unseen Lorentz-force prediction $R^2$ from **`0.6830 → 0.7446` (`+6.16 pp`)**.

2. **`ALCHEMIST-1000` Exact-Integer Recursive Residual Distillation (`Alchemist_1000Gen_QUASR.gcry`, `[EMPIRICAL CPU]`):**
   Across `1,000` generations (`444` accepted) of oblique-polytope boosting anchored strictly to immutable ground-truth residuals on `49,664` unseen `QUASR` coils, the resulting `1,232 B` zero-weight, zero-float `.gcry` cascade vs. a `174,083`-parameter Float32 Deep ResNet baseline achieved:

   | `QUASR` Unseen Test Metric (`49,664` Coils) | `ALCHEMIST-1000` (`0` Neural Weights, `0` Floats) | Float32 Deep ResNet (`174,083` Params) | Honest Outcome |
   |---|---:|---:|---|
   | **`Bn/B%` prediction $R^2$** *(higher better)* | **`0.81910`** | `0.80740` | **Crystal wins (`+1.17 pp`)** |
   | **Total unseen MSE** *(lower better)* | **`0.166544`** | `0.170404` | **Crystal wins (`-2.27%` MSE)** |
   | **High-performance coil classification `AUROC`** | `0.95083` | **`0.95135`** | ResNet edges out (`-0.05 pp`) |
   | **Lorentz-force prediction $R^2$** | `0.77654` | **`0.82174`** | ResNet wins *(explained by adaptive-validation drift in Section 3.4!)* |

### 2.2 Flagship Benchmark 2 — Real-Data Quantum Error Correction Silicon (`ODDGLASS`, `250,000` Google Willow Shots)

On `250,000` real Google Willow surface-code shots across 5 distance/round shards, Glasswing's `ODDGLASS` surface-code decoder operates as a two-stage **exact-uncorrelated-MWPM dual-certificate fast-path**:

- **Certification & Logical Error Rate (`d7, r=10` subset = `50,000` real Willow shots, `[EMPIRICAL CPU]`):** Certifies **`91.99%` of shots (`45,995 / 50,000`; `89.67%` on `d5, r=10`)** as mathematically identical to **exact uncorrelated MWPM** under the calibrated `±5%` detector-error-model weight band — audited with **`0` invalid certificates across a `2,500`-shot exact-MWPM soundness check (`500` shots/shard × `5` shards)**. Routing only the remaining `~8%` ambiguous low-margin shots (where correlated Y-error chains concentrate) to **correlated fallback MWPM** achieves **`861 / 50,000` (`1.722%`) logical errors** — beating standard uncorrelated PyMatching (`1,358 / 50,000 = 2.716%`) while approaching full correlated PyMatching (`798 / 50,000 = 1.596%`) at roughly one-third of the single-core compute cost.
- **Explicit Throughput vs. Single-Shot Latency & FPGA Scope:** Compiled to freestanding zero-import C99, the fast-path achieves an **8-core x86-64 host CPU batch throughput of `407.3 ns/cycle`** (`4.073 µs/shot` amortized across parallel shots over 10 rounds, excluding the `~8%` fallback shots); **single-core per-shot fast-path latency is `21.65 µs/shot`** (vs. `25.24 µs/shot` standard PyMatching and `82.39 µs/shot` correlated PyMatching; hybrid single-core cost is `~28.3 µs/shot`). In hardware synthesis, the **exact-integer certificate / scoring logic kernel** fits in `132–652` Xilinx 7-series LUTs (`0` DSPs), while full 3D decoder fabric/BRAM and place-and-route real-time cycle closure against Willow's `1,100 ns` single-stream cycle remain explicitly open engineering work.
- **Pure-Math Boundary Rule in Action (`ODDGLASS-IV`):** An unrestricted pure-math integer blossom solver matched neural-guided mining's accuracy at lower latency — directly confirming our methodological rule: **use exact-integer distillation for continuous nonlinear physics (`QUASR`), and replace it with pure analytic or polyhedral math whenever an exact solver exists.**

### 2.3 Flagship Benchmark 3 — Frontier `15.65B` Non-Destructive Conflict Detection (`glasswing` v6.1.0, `DelSHA == 0`)

Across **`15,645,877,760` (`15.65B`) live frozen parameters** (`Qwen/Qwen2.5-7B-Instruct` `7.62B` + `NousResearch/Meta-Llama-3.1-8B-Instruct` `8.03B`, `DelSHA == 0`, backed by `36` standalone Lean 4.37.0 modules / `469` theorems and `35` signed `.gcry` artifacts):

- **Exact `bf16` KV Tail-Fork & RLHF Refusal-Entropy Paradox (`v51–v52`, `[PROVED-LEAN]` + `[EMPIRICAL GPU]`):** Reusing cached prefixes recomputes only the diagnostic final token (`0.592%` FLOPs on Qwen, `1.357%` on Llama, bit-exact `bf16`). We prove constructively (`rlhf_entropy_paradox_witness`) and observe live that RLHF concentrates `62.8%–85.1%` of ignorance mass onto sharp boilerplate refusal tokens (*"According"*, *"Based"*), causing raw entropy (`Mem_H1`) to misclassify ignorance as confidence. Self-discovering a zero-label ignorance null distribution $p_{\text{null}}$ from `16` synthetic nonsense entities and scoring $\mathrm{KL}_{\mathrm{Ign}} = D_{\mathrm{KL}}(p_P^{C_{\text{mem}}} \| p_{\text{null}}^{C_{\text{mem}}})$ lifts Conflict-vs-Novel-RAG `AUROC72` from **`0.6408 → 0.8555` (`+21.5 pp`)** on `Qwen2.5-7B` and **`0.8185 → 0.9134` (`+9.5 pp`)** on `Llama-3.1-8B`, while defending against refusal-keyword spoofing (`0→10/12` Qwen, `0→8/12` Llama).
- **Dipole-Neutralized Sanov Min-KL (`v53`, `[PROVED-LEAN]` + `[EMPIRICAL GPU]`):** Simultaneously muting both positive (`+Pole`) and anti-repetition (`-Pole`) diagnostic heads during the tail-fork cancels `-Pole` suppression on repeated truths, while taking $\mathrm{KL}_{\mathrm{Ign}}^{\min} = \min(D_{\mathrm{KL}}(p \| q_{\text{plain}}), D_{\mathrm{KL}}(p \| q_{\text{chat}}))$ removes the $+\ln 2$ mixture tax (`sanov_min_kl_eliminates_mixture_tax`), hitting **`AUROC = 1.0000`** on `Llama-3.1-8B` Turn-5 gaslighting vs `R3` benign confirmation and **`24/24` (`0/24` FP)** on `R3` across both models (`T0` clean-chat FP cut `94.1%`, `17/24 → 1/24`), compiled into one `2,048 B` zero-FP Q16 C99 hybrid controller (`3.94 ns/diag`, `0/492` bit mismatches). *Honest limit:* on the `72` unseen 6-wrapper honest controls per model, strict `v53_C` still triggers false positives on `15/72` (`Qwen`) and `14/72` (`Llama`).

---

## 3. The Four Formation Laws of Neural Crystallography (`CrystalFormationLaws.lean`)

When distinct neural architectures learn the same rule and distill into the same exact-integer operator, what quantitative laws govern **which crystal family forms, how compact it is, how quickly drift is detected, and when continuous distillation crosses a deep neural baseline**?

We formalize and falsification-test four predictive laws in **`CrystalFormationLaws.lean`** (`33` public / `40` total standalone Lean 4.37.0 theorems, `0` Mathlib, `0` `sorry`, `0` custom axioms) and **`v54_crystal_formation_laws_receipt.json`** (`5.744 s` offline CPU execution, `0` AST asserts, SHA-256 `13214e2a...66b`).

### 3.1 Law I — Architecture-Invariant Canonical Convergence (`[PROVED-LEAN]` + `[EMPIRICAL CPU]`)

*Statement:* Any set of neural architectures realizing the same finite-state rule up to exact behavioral equivalence on a characterizing sample maps under canonical minimal-quotient distillation to the **bit-identical `.gcry` artifact** (identical SHA-256 digest), regardless of parameter count, depth, or tensor topology, with `DelSHA == 0`.

*Crucible Verification (`6` independently trained models across `D_4` and `RBAC_4`):* Three structurally disjoint architectures with **zero shared weight-matrix shapes** and negligible cross-model weight correlation (`|r| <= 0.022`) were trained on `D_4` (`8` states) and `RBAC_4` (`4` states), verified `DelSHA == 0`, and blindly extracted:

| Rule | Architecture | Params | Shared Weight Matrix Shapes | Blind Queries | Extracted `.gcry` Bytes | Unseen `L=1,000` Exact (`500` Traces, `0` Weights) | `.gcry` SHA-256 Convergence |
|---|---|---:|---:|---:|---:|---:|---|
| **`D_4`** | `MLP_ReLU` | `41,096` | `0` vs others | `35` | `201 B` | **`500 / 500` (`100%`)** | `3019399e...f4fc8` (**`3/3` IDENTICAL**) |
| **`D_4`** | `GRU_RNN` | `3,656` | `0` vs others | `35` | `201 B` | **`500 / 500` (`100%`)** | `3019399e...f4fc8` (**`3/3` IDENTICAL**) |
| **`D_4`** | `Bilinear_Attention` | `50,840` | `0` vs others | `35` | `201 B` | **`500 / 500` (`100%`)** | `3019399e...f4fc8` (**`3/3` IDENTICAL**) |
| **`RBAC_4`** | `MLP_ReLU` | `39,939` | `0` vs others | `69` | `185 B` | **`500 / 500` (`100%`)** | `a8a6dfb9...d5c7f` (**`3/3` IDENTICAL**) |
| **`RBAC_4`** | `GRU_RNN` | `3,683` | `0` vs others | `69` | `185 B` | **`500 / 500` (`100%`)** | `a8a6dfb9...d5c7f` (**`3/3` IDENTICAL**) |
| **`RBAC_4`** | `Bilinear_Attention` | `35,027` | `0` vs others | `69` | `185 B` | **`500 / 500` (`100%`)** | `a8a6dfb9...d5c7f` (**`3/3` IDENTICAL**) |

### 3.2 Law II — Periodic Table & Blind Pre-Mining Prediction (`[PROVED-LEAN]` + `[EMPIRICAL CPU]`)

*Statement:* Short blind algebraic probes (growth-spectrum saturation $r_1\dots r_5$, associativity witness checks, bijectivity fraction, boundary-shift defect, and parametric argument linearity) predict a rule's exact algebraic tier (`GROUP`, `MEALY_MONOID`, `REGISTER_COUNTER`, `GUARDED_COUNTER`, `AFFINE_MULTI_REG`, or `REJECT_NON_ALGEBRAIC`), exact minimal dimension `(K, R)`, serialized `.gcry` size $\hat{B}$, and extraction query budget $\hat{Q}$ **before mining begins** (SHA-256 sealed prior to extraction).

*Crucible Verification (`18` blind oracles = `15` algebraic rules + `3` non-algebraic decoys):*
- **Blind Tier Classification:** **`18 / 18` (`100.0%`)** exact; **Exact `(K, R)` Recovery:** **`18 / 18` (`100.0%`)**.
- **Decoy Rejection:** **`3 / 3` (`100.0%`)** non-algebraic decoys rejected prior to mining; **`15 / 15`** crystallizable rules verified at **`100.0%`** exact unseen accuracy (`200` random traces each).
- **Pre-Mining Size & Query Predictions (Zero-Fit):** Exact byte-for-byte match on `9 / 15` crystals (max error `8 B` across all `15`); zero-fit extraction query scaling achieved **`R² = 0.9249`**, **`Pearson r = 0.9775`**, and **`MAPE = 10.06%`**.

### 3.3 Law III — Information-Theoretic Sequential Detection Latency (`[PROVED-LEAN]` + `[EMPIRICAL CPU]`)

*Statement:* For a fixed-point Q16 Ville e-process with strict null supermartingale calibration ($\mathbb{E}_{H_0}[M_t] \le 1$, exact multiplier `0.9999972534` at $p_0 = 0.01, p_{\text{alt}} = 0.10, \alpha = 0.001$), null false-alarm probability is bounded at $\le \alpha$ uniformly across all stopping times, while mean detection latency under post-change error rate $p_1$ obeys Wald–renewal asymptotics $\mathbb{E}[\tau] \approx (\ln(1/\alpha) + \mathbb{E}[R_\infty]) / \mu_{\log}(p_1)$ with explicit overshoot correction.

*Crucible Verification (`7,000` trials):*
- **Null Safety (`1,000` null trials × `1,000`-step horizon):** **`0 / 1,000`** false alarms (`0.0% <= 0.1%` bound).
- **Zero-Fit Latency Prediction (`6,000` drifted trials across `12` severities):** Renewal-overshoot closed form achieved **`R² = 0.9963`** (**`log-log R² = 0.9957`**, **`MAPE = 5.31%`**); pure Wald lower-order form achieved `R² = 0.9812` (`Pearson r = 0.99982`, mean overshoot ratio `1.146×`).

### 3.4 Law IV — Continuous Recursive Residual Distillation Crossing Law & Two Mandatory Falsifications (`[PROVED-LEAN]` + `[EMPIRICAL CPU]`)

*Statement:* Under stationary rotating-holdout recursive residual distillation (`ALCHEMIST`), held-out residual error decays as $e(g) = e_\infty + C(g + g_0)^{-\gamma}$, yielding an explicit **Crossing Barrier** ($e_\infty < e_{\text{NN}}$ necessary for a finite crossing generation $G^*$).

- **Blind `50×` Horizon Extrapolation on Real `QUASR` Stellarators (`Gen ≤ 20` sealed → `Gen = 1,000`):**
  - On `mse_total` (actual ResNet crossing at `Gen 40`, `Gen 1000` actual `0.166544`): canonical $g_0 = 0$ predicted crossing at **`39.96`** (`full_G1_1000 R² = 0.7709`), while midpoint $g_0 = 0.5$ achieved **`full_G1_1000 R² = 0.9959`**, **`blind G30–1000 R² = 0.7921`**, **`MAPE = 0.137%`**, and `abs_err_at_G1000 = 0.000068` (`0.166612` predicted vs `0.166544` actual).
  - On `bn_err` (actual ResNet crossing at `Gen 30`, `Gen 1000` actual `0.1809`): canonical $g_0 = 0$ predicted crossing at **`25.23`** and midpoint $g_0 = 0.5$ predicted **`27.67`** (`full_G1_1000 R² = 0.9857`, `abs_err_at_G1000 = 0.000229`, `MAPE = 0.554%`).
- **Mandatory Falsification Control #1 — Real Adaptive-Validation Drift on `QUASR` Lorentz $R^2$ (`[OBSTRUCTION / LIMIT]`):** On Lorentz $R^2$, fixed validation MSE monotonically fell (`0.18019 → 0.16188`), yet held-out Lorentz $R^2$ peaked at `Gen 17` (`0.79449`) and drifted *backward* to `0.77654` at `Gen 1000` (`-0.01795`). Both `Gen ≤ 20` power laws predicted `G* = None` and failed catastrophically on the trajectory (`blind R² < -5.5`, negative Pearson $r$) — proving empirically that Law IV strictly requires rotating-holdout stationarity.
- **Mandatory Falsification Control #2 — High-Frequency Chaotic Target (`[OBSTRUCTION / LIMIT]`):** On $\sin(47 x_0 x_1) + 0.5\,\mathrm{sign}(x_2 - 0.1 x_3)$, after absorbing the 1D step in `Gen 1–3`, residual MSE stalled permanently at `0.6788` (tail drop `Gen 5→40 = -0.0095`), cleanly tripping the Crossing Barrier (`G* = None`), whereas the smooth control $0.8 x_0^2 - 0.7 x_1 x_2 + 0.6\sin(2 x_3)$ decayed cleanly from `0.3038 → 0.0308` (`predicted G* = 1.76`).

---

## 4. Applied Mathematical Transfer: Moment-Annihilation Observability & Preclinical Cardiac Recovery Assay Design (`Phase 31`)

A striking structural equivalence links spectral probing of structured representations to biological time-series measurement: in both domains, two distinct dynamical systems can be **mathematically indistinguishable across early observations** when low-order moments or Fourier modes cancel identically, only to diverge sharply once higher-order modes separate.

In **Project AFTER THE FINISH LINE (`finish_line_pkp2/phase31_minbeat_eprocess_assay/`)**, we apply this exact **zero-factor moment-annihilation theorem** together with Formation Laws III & IV to design a strictly **preclinical, hypothesis-generating measurement protocol** for `PKP2`-deficient arrhythmogenic right ventricular cardiomyopathy (ARVC) engineered heart tissue (EHT):

- **Unified Zero-Factor Annihilation & Assay Soundness (`MinBeatAssayV31.lean`, `34` Standalone Lean 4.37.0 Theorems, `[PROVED-LEAN]`):** Compiled cleanly with `lean -DwarningAsError=true` and `leanchecker --fresh` (exit `0`, `0` Mathlib, `0` `sorry`, `0` custom axioms), proving: (1) unified algebraic moment/Fourier annihilation explaining how two cardiac recovery curves match through beats `1–4` yet diverge `6.21×` by beat `14`; (2) constructive finite-horizon Ville Type-I control for sequential e-processes; (3) Law IV single-strip observability wall & minimum independent EHT preparation scaling $M_{\min}$; and (4) a **fail-closed preclinical type-level gate** containing no clinical-clearance constructor.
- **Freestanding Zero-FP C99 Assay Silicon (`pkp2_assay_core.dll`, `[EMPIRICAL CPU]`):** `7,168 B` PE32+ binary with `0` `#include` directives, `0` CRT/OS imports (`[0, 0]`), `0` floating-point or SIMD instructions across `1,353` disassembled instructions, `44,793 / 44,793` bit-exact Python parity checks, and `0` Ville supermartingale leaks across `1,835,009` Q16 exponents.
- **Preclinical Crucible & Adversarial Physiological Controls (`phase31_receipt.json`, `6/6` Pre-Locked Gates PASS, `5.82 s`):**
  - **Null Safety & Blind Window:** `max_null_FA = 0.0049` ($\le 0.01$) across `90,000` null trials (`9` noise tiers × `10,000` trials) and **`0 / 180,000`** false stops inside the 4-beat blind window.
  - **Law III Zero-Fit Minimum-Beat Prediction:** **`R² = 0.9680`**, **`MAE = 0.429` beats** across unconditional right-censored survival medians (`0.0`-beat exact match on six consecutive noise levels).
  - **Law IV Multi-Prep Wall-Breaker:** Where single-strip noise $\sigma \in \{0.10, 0.14\}$ hits the observability wall, pooling $2 M_{\min}$ independent EHT preparations (`4` and `6` preps) restores **`96.85%`** and **`91.70%`** power at null FA `0.0060`–`0.0065`.
  - **Parameter-Free 8-Component Mixture & 4 Adversarial Controls (`[CONSTRUCTED CONTROL]`):** Generalized across a `24`-point unseen slow-tail recovery grid (`FA = 0.0014`, `93.3%–100%` power), while proving: (1) **AR(1) autocorrelated noise** inflates naive IID FA to `2.22%` at $\rho=0.8$, which AR(1) pre-whitening collapses back to **`0.24%`** at `100%` power; (2) **linear photobleaching drift** (`0.004`/beat) inflates unpaired FA to `100%`, which paired order-swapped cancellation collapses to **`0.10%`**; (3) **4 physiological QC traps** (beat-to-beat alternans, electrical silence, failed capture, unresolved denominator) trigger **`100/100` fail-closed `ABSTAIN`**; and (4) **3-outcome separation** produces **`0` false equivalence calls** across `3,000` rhythm-suppressed or uncalibrated control arms.
- **Strict Clinical Humility & Fail-Closed Bridge (`r_endpoint_phase31.json`):** The release gate remains locked at **`release = false` (`status = "ABSTAIN_NO_WETLAB_EHT_DATA"`)**. All Phase 31 findings are purely computational assay design and mathematical power/control bounds grounded in peer-reviewed cardiac electrophysiology and cardiomyopathy literature (Tolkacheva et al., 2007; Van Opbergen et al., 2022; Kyriakopoulou et al., 2023; Castrichini et al., 2025; Kim et al., 2025 AHA/ACC; Beltrami et al., 2026) — **not** wet-lab proof of therapeutic rescue or clinical guidance.

---

## 5. Complete Falsification Ledger & Reproducibility

Every Glasswing release treats falsification as a first-class deliverable alongside positive theorems:

| Hypothesis Tested | Verified Counterexample / Limit (`[OBSTRUCTION / LIMIT]`) |
|---|---|
| Large spectral gap suffices for blind $S_4$ extraction | Seed 44 showed `184.836` gap yet fit got `34/144` (`70/144` at step `5,000`); `L42` got `144/144` net / `80/144` fit. |
| Relative residual `%` certifies integer moment recovery | Uniform `+0.49 → +0.51` tick bias flips exact recovery from `100/100` to `0/100`. |
| Shared GQA keys imply one cross-vs-within ordering | SmolLM2 Layer 26 (`1.905`) vs Layer 27 (`0.250`) reverses direction. |
| Attention muting uniformly degrades accuracy | Granite-4 attention muting drops swap `100% → 12.5%` while raising capitals `87.5% → 95.8%`. |
| Raw entropy (`-H`) separates recall from ignorance | RLHF refusal boilerplate makes ignorance lower-entropy than recall (fixed by zero-label `KL_Ign`). |
| Law IV holds under fixed validation or chaotic targets | `QUASR` Lorentz $R^2$ drifted backward (`-0.018`, `blind R² < -5.5`); chaotic $\sin(47 x_0 x_1)$ stalled at `0.6788`. |
| Post-hoc weight/activation probes defeat all backdoors | Cryptographically keyed training-time backdoors (Goldwasser et al., 2022) require provenance. |
| Computational EHT simulation proves biological rescue | Fail-closed `ABSTAIN_NO_WETLAB_EHT_DATA`; requires independent wet-lab paced human iPSC-CM EHT validation. |

### Reproducibility & Integrity Verification

```bash
# 1. Audit the sealed public MIT Glasswing repository (36 Lean 4.37.0 modules / 469 thms, 35 .gcry, 71 receipts)
python -O -B verify_repo.py

# 2. Live 90-second CPU blind S_4 -> SO(3) crystal extraction (DelSHA == 0)
python -O -B experiments/01_core_cpu_v21/insight3_blind_alien_s4.py

# 3. Companion research lab drops (Section 3 Formation Laws & Section 4 Preclinical PKP2 Phase 31 Assay)
#    reside in standalone lab drop archives with independent SHA256SUMS and standalone Lean 4.37.0 verification.
```

*(Sealed submission archives `glasswing_neurips_whitepaper_v2_1/` and `paper/v3_0/` remain untouched and independently verifiable via `verify_bundle_v2_1.py` and `verify_bundle_v3_0.py`.)*
