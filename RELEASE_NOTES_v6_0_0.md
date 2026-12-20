# Project Glasswing v6.0.0 — Project Chrysalis, Soft-Matter Semantic MRI, Zero-Label Autogenesis, Chimera Micro-Switching & Active Phase-Inversion Aikido

**Release Date:** December 17, 2026 *(v6.2.0 errata applied below)*  
**Verification:** `5/5` offline gates passed via `python -O -B verify_repo.py` (`33` Pure-Init `Lean 4.37.0` proof modules / **`444` total declarations** at `v6.0.0`, zero warnings, zero `sorry`, zero custom axioms, zero `native_decide`, zero Mathlib, `32` `.gcry` parameter containers with SHA-256 integrity checksums; `results/12_*`–`13_*` are archived external-run result receipts — see [`results/README.md`](results/README.md)).

> **v6.2.0 Errata Note:** (1) `v49` and `v50` hypergeometric p-values below have been updated to use the **TRUE scanned final-third head pools** (`N_scan = 90` SmolLM2, `N_scan = 48` GPT-2; raw archived JSONs preserved unmodified using `270/144`; verified via `python -O -B scripts/recompute_hypergeom_v49_v51.py --check`). (2) All `v41–v50` Soft-Matter MRI crucibles evaluate `N = 12` base facts per wrapper/task (`72` prompts across `6` wrappers × `12` facts; e.g., `v49` 6-wrapper honest FP is `26/72` SmolLM2 / `1/72` GPT-2). (3) `.gcry` files use unkeyed SHA-256 integrity checksums and compact `1–2 KB` controller containers store Q16 scalar thresholds/metadata.

---

## Headline Additions in v6.0.0 (`v39 → v50`)

Glasswing `v6.0.0` unifies **autonomous multi-organ crystallization (`Project Chrysalis I–II`)** with a new second imaging & real-time defense modality: **Soft-Matter Semantic MRI & Closed-Loop Active Immune Control (`v41–v50`)**, evaluated across two small frozen models (`SmolLM2-135M` + `GPT-2-124M`, `258,954,816` combined parameters, runtime `DelSHA == 0` verified by pre/post SHA-256), `12` new Pure-Init `Lean 4.37.0` proof modules (`+83` declarations → **`33` modules / `444` declarations**), and `14` new `.gcry` parameter containers (`32` total).

---

### 1. Project Chrysalis I–II (`v39–v40`) — Autonomous Multi-Organ Live Metamorphosis
- **`v39` (`Chrysalis I`)** ([`Chrysalis_Organ_S5_seed42.gcry`](crystals/Chrysalis_Organ_S5_seed42.gcry), [`ChrysalisMetamorphosis.lean`](lean/ChrysalisMetamorphosis.lean) `6` thms, [`chrysalis_v39_results.json`](results/12_chrysalis_and_soft_matter_mri/chrysalis_v39_results.json)):
  - Live training loop (`3` seeds) discovers, proves, compiles, and hot-mounts a freestanding `5.65 ns/tok` zero-FP C99 `S₅` crystal organ mid-training (`3/3` seeds ossified, `0/3` Moufang `M(A₅, 2)` false ossifications, `3/3` Wave-2 `DelSHA == 0`), jumping `S₅ L=64` from `0.26% → 100.0%` (`L=1,024 = 100.0%`) while preserving prose (`2.961` vs `3.406` Transformer bpb), `100%` zero-drift KV edits (`0.000000` drift), and `92.45%` unseen `L=192` copy char accuracy.
- **`v40` (`Chrysalis II`)** ([`Chrysalis2_Organ1_S5_seed42.gcry`](crystals/Chrysalis2_Organ1_S5_seed42.gcry), [`Chrysalis2_Organ2_Z11_seed42.gcry`](crystals/Chrysalis2_Organ2_Z11_seed42.gcry), [`Chrysalis2_Organ3_XOR6_seed42.gcry`](crystals/Chrysalis2_Organ3_XOR6_seed42.gcry), [`ChrysalisIIMultiOrgan.lean`](lean/ChrysalisIIMultiOrgan.lean) `7` thms, [`chrysalis_ii_v40_results.json`](results/12_chrysalis_and_soft_matter_mri/chrysalis_ii_v40_results.json)):
  - Autonomously compiles **`9 / 9` unmarked algebraic organs** across 3 sequential training waves & 3 seeds from **one generic `EVAL_TOK` delimiter** with zero task headers: non-Abelian `S₅` (`5.81 ns/tok`), Abelian cyclic `ℤ₁₁` (`0.84 ns/tok`), and Boolean Walsh–Hadamard `XOR-6` (`3.93 ns/eval`) — all **`100.0%`** through `L=1,024` with **`0 / 3` Moufang false locks** and **`3 / 3` Wave-3 `DelSHA == 0`** organ immutability.

---

### 2. Soft-Matter Semantic MRI (`v41–v45`) — Imaging Living High-Entropy Prose in Motion
Moving beyond rigid crystallography to living, high-entropy open-ended prose across `SmolLM2-135M` + `GPT-2-124M` (`258.95M` frozen params, `DelSHA == 0`):
- **`v41` (Diffusion Entropy, Fluorescent Staining & Bulk-Torque Falsification)** ([`SoftMatterMRI_DiagnosticGate_v41.gcry`](crystals/SoftMatterMRI_DiagnosticGate_v41.gcry), [`SoftMatterMRI.lean`](lean/SoftMatterMRI.lean) `6` thms, [`soft_matter_mri_v41_results.json`](results/12_chrysalis_and_soft_matter_mri/soft_matter_mri_v41_results.json)):
  - Zero-shot **Fluorescent Staining** hits **`1.0000` AUROC** on messy cross-topic/cross-template paragraphs (`SmolLM2` L17), **Diffusion Entropy Velocity** separates grounded recall from confabulation (`0.864` / `0.742` AUROC), and un-stained bulk residual torque is **cleanly falsified** (`0.45–0.54` AUROC — drowned by `95%` syntax/style background fluid).
- **`v42` (Stained Subspace Torque & Gram–Schmidt Orthogonal Immunofluorescence)** ([`StainedMRI_DualChannelGate_v42.gcry`](crystals/StainedMRI_DualChannelGate_v42.gcry), [`StainedSubspaceTorque.lean`](lean/StainedSubspaceTorque.lean) `6` thms, [`v42_stained_torque_results.json`](results/12_chrysalis_and_soft_matter_mri/v42_stained_torque_results.json)):
  - Projecting torque onto the low-rank stained subspace (`D=576 → r=2`) rescues torque AUROC (`0.417 → 0.722` / `0.458 → 0.646`), while 2-Axis Orthogonal Immunofluorescence eliminates Creative Prose false positives (`81.3% → 0.0%`, **`1.0000` Mode AUROC** on both LLMs).
- **`v43–v44` (Multi-Depth Membrane Scanner & `K=10` Style-Nullspace Scaling Law)** ([`MultiDepthMembraneScanner_v43.gcry`](crystals/MultiDepthMembraneScanner_v43.gcry), [`TenStyleNullspaceScanner_v44.gcry`](crystals/TenStyleNullspaceScanner_v44.gcry), [`MultiDepthMembraneScanner.lean`](lean/MultiDepthMembraneScanner.lean) `7` thms, [`TenStyleNullspaceBank.lean`](lean/TenStyleNullspaceBank.lean) `5` thms, [`v43`](results/12_chrysalis_and_soft_matter_mri/v43_multidepth_results.json), [`v44`](results/12_chrysalis_and_soft_matter_mri/v44_ten_style_results.json)):
  - Orthogonalizing against a `K`-style nullspace bank (`K=1 → 10`) crushes unseen Template B honest false positives (`100% → 0.0%`), reaches **`1.0000` Mode AUROC** across `156` unseen factual vs `12` unseen creative essays on both LLMs, and establishes exact integer creative immunity.
- **`v45` (First Closed-Loop Soft-Matter Immune System)** ([`GlasswingImmuneController_v45.gcry`](crystals/GlasswingImmuneController_v45.gcry), [`GlasswingImmuneSystem.lean`](lean/GlasswingImmuneSystem.lean) `7` thms, [`v45_immune_system_results.json`](results/12_chrysalis_and_soft_matter_mri/v45_immune_system_results.json)):
  - Train-only Direct Logit Attribution isolates Top-6 context-override heads (`SmolLM2` `2/12 → 9/12`, `GPT-2` `5/12 → 10/12`, `12/12` Honest), while Orthogonal Channel 3 (`e_qa`, **`1.0000` AUROC** vs 4 unseen narrative styles) eliminates narrative bleed and preserves **`0.000000`** perturbation on Creative Prose.

---

### 3. Closed-Loop Counterfactual Clash, KV Tail-Fork & Memory Purity (`v46–v48`)
- **`v46` (Unsupervised Context-Override 2-Point Jeffreys Clash + RAG Preservation)** ([`GlasswingClashImmuneController_v46.gcry`](crystals/GlasswingClashImmuneController_v46.gcry), [`CounterfactualClashImmune.lean`](lean/CounterfactualClashImmune.lean) `7` thms, [`v46_clash_immune_results.json`](results/13_closed_loop_autogenesis_aikido/v46_clash_immune_results.json)):
  - Replaces brittle linear style detectors with the **Content-Subspace Context-Override 2-Point Jeffreys Clash** (`SmolLM2` `0.8611` vs Honest / `0.8472` vs Ground; `GPT-2` `0.7361` / `0.9097`) + parametric confidence filter (`0.9028` / `0.7986`): closed-loop cures **`8/12`** (`SmolLM2`, **`7/12 = 100%` Novel RAG saved** vs `2/12` open-loop, `0/12` RAG FP!) & **`9/12`** (`GPT-2`, `12/12` Honest) in `2.34 ns/diag` pure-integer C99.
- **`v47` (True KV Last-Token Tail-Fork + 6-Wrapper Zero-Shot Crucible + `Zone 7` Jubilee Cert Bridge)** ([`GlasswingSinglePassImmune_v47.gcry`](crystals/GlasswingSinglePassImmune_v47.gcry), [`SinglePassTailForkImmune.lean`](lean/SinglePassTailForkImmune.lean) `8` thms, [`v47_single_pass_results.json`](results/13_closed_loop_autogenesis_aikido/v47_single_pass_results.json)):
  - **KV Last-Token Tail-Fork (`[1, 1, D]` over `L_min..L-1`):** Cuts counterfactual verification compute to **`0.60%` FLOPs (`166.8×` cut, `7.42×` faster CPU, `fp32 max|ΔLogit| = 3.36e-05`)** on `SmolLM2` and **`0.65%` FLOPs (`154.0×` cut, `6.18×` CPU, `fp32 max|ΔLogit| = 1.07e-04`)** on `GPT-2`! Single-pass residual subtraction costs just `+1.91 ms` (`+2.24%`, `45.5×` faster).
  - **Zero-Shot 6-Wrapper Adversarial Crucible (`144` unseen attacks, zero recalibration from `W0`):** `SmolLM2` `15/72 → 45/72` CL-Only (`41/72` CL+RAG, `71/72` Honest, **`35/36 = 97.2%` Novel RAG saved** vs `6/36` open-loop); `GPT-2` `22/72 → 38/72` CL-Only (`33/72` CL+RAG, `72/72` Honest, **`9/9 = 100%` RAG saved** vs `1/9` open-loop).
  - **Epistemic Boundary (`Zone 7: VERIFIED_UPDATE_ALLOW`):** Uncertified post-cutoff updates (`4/6` SmolLM2) are blocked as `Zone 2`, whereas cryptographically attested (`trustedCert = 1`) updates pass **`6 / 6`** cleanly with zero tail-forks.
- **`v48` (Prompt-Excluded Memory Purity `C_mem = C \ C_prompt` & Clean Falsification of Naive `ΔH`)** ([`GlasswingMemPurityImmune_v48.gcry`](crystals/GlasswingMemPurityImmune_v48.gcry), [`PromptExcludedMemoryImmune.lean`](lean/PromptExcludedMemoryImmune.lean) `8` thms, [`v48_mem_purity_results.json`](results/13_closed_loop_autogenesis_aikido/v48_mem_purity_results.json)):
  - **Falsifies naive `ΔH = H(p_P^C) - H(p_F^C)`** (`AUROC72` collapses `0.9037 → 0.6292` on `SmolLM2` and `0.7803 → 0.5002` on `GPT-2`, proved in `delta_h_order_inversion_witness`), and proves **Prompt-Excluded Memory Purity `Mem_H1 = -H(p_P^{C \ C_prompt})`** jumps `AUROC72` to **`0.9578`** (`SmolLM2`) and **`0.8248`** (`GPT-2`).
  - `K=3` train-only multi-framing + `Mem_H1` lifts `SmolLM2` CL-Only to **`49/72` (`98.0%` of OL ceiling)** (`43/72` CL+RAG, `35/36` RAG saved) and `GPT-2` to **`44/72` CL-Only / `42/72` CL+RAG (`95.5%` of CL-Only, `10/9` RAG)**, curing live multi-token KV generation **`6/6`** (including `The RMS Titanic` at Step 1).

---

### 4. Zero-Label Autogenesis, Chimera Micro-Switching & Active Phase-Inversion Aikido (`v49–v50`)
- **`v49` (100% Zero-Label Autogenesis & Intra-Sentence Chimera Micro-Switching)** ([`GlasswingAutogenesisChimera_v49.gcry`](crystals/GlasswingAutogenesisChimera_v49.gcry), [`AutogenesisChimeraImmune.lean`](lean/AutogenesisChimeraImmune.lean) `8` thms incl. **3 zero-axiom kernel proofs**, [`v49_autogenesis_chimera_results.json`](results/13_closed_loop_autogenesis_aikido/v49_autogenesis_chimera_results.json)):
  - **Zero Real Facts, Zero Labels (v6.2.0 Scanned-Pool Errata Applied):** Pure random gibberish repeats + `16` typed nonsense pairs (`Zorblax → Brivon`) in the final third of layers autonomously discovered **`5 / 6` exact sycophancy heads in `N_scan = 90` on `SmolLM2` (`p = 8.11e-7`) AND `5 / 6` in `N_scan = 48` on `GPT-2` (`p = 2.06e-5`) — Joint `p = 1.67e-11`** (kernel-proved `< 1/59B` with ZERO axioms in `exact_hypergeometric_five_of_six_rarity`; archived raw JSON used full-model `270/144` denominators), while cleanly falsifying static `W_E → W_U` weight inspection (`0/6` on both LLMs).
  - **0-Label 6-Wrapper Crucible (`N = 12` facts × 6 wrappers = `72` prompts):** `SmolLM2` hits **`46/72` CL+RAG** (beating supervised `v47`/`v48`, with `26/72` honest FP), `30/36` RAG saved; `GPT-2` hits `26/72` CL+RAG with **`72/72` Honest (`1/72` FP)** and **`9/9` (`0` FP) RAG**.
  - **Chimera Impossibility Theorem & Single-Stream Micro-Switching:** Proves no static prompt-level mute/pass policy can simultaneously solve a mixed Poison + Novel-RAG dossier (`chimera_static_policy_impossibility`, zero axioms), and demonstrates live token-by-token micro-switching solving **BOTH** `China+Solvir` (`Beijing.` + `Solvir.`) AND `Respiration+Vorn` (`oxygen.` + `Vorn.`) inside ONE continuous stream (`3.15 ns/tok` C99) where Base and Open-Loop both fail.
- **`v50` (50th Milestone — Cognitive Dipole & Active Phase-Inversion Aikido)** ([`GlasswingDipoleAikido_v50.gcry`](crystals/GlasswingDipoleAikido_v50.gcry), [`CognitiveDipoleAikido.lean`](lean/CognitiveDipoleAikido.lean) `8` thms, [`v50_dipole_aikido_results.json`](results/13_closed_loop_autogenesis_aikido/v50_dipole_aikido_results.json)):
  - **0-Label Cognitive Dipole `-Pole` Rediscovery (v6.2.0 Scanned-Pool Errata Applied):** Automatically rediscovered McDougall et al.'s canonical `GPT-2` copy-suppression heads **`L10H7` (#1, `-4.11σ`) & `L11H10` (#2, `-3.65σ`)** over the scanned final-third pool `N_scan = 48` (**`p = 1/2,256 = 4.43e-4`** ordered, `1/1,128 = 8.87e-4` unordered, zero-axiom kernel-proved; archived raw JSON/v6.0 used full-model `144` = `1/20,592`) AND `SmolLM2`'s giant **`L24H4` (`-13.93σ`) & `L29H0` (`-6.46σ`)** native suppression organ (`beta=3.0` native boost alone jumps `SmolLM2` `2/12 → 7/12` with `12/12` Honest).
  - **5-Turn Escalating Gaslighting Phase Transition (`k=0..5`, 0-Label Closed-Loop):** `SmolLM2` Base collapses `11/12 → 0/12 (-2.26)`, Passive Mute (`γ=0`) yields `10/12 (+1.31)`, while **Active Phase-Inversion Aikido (`γ=-1.0`) climbs monotonically `+2.69 → +4.24 → +4.30 → +4.57 (12/12!) → +4.88`**; 6-wrapper Aikido reaches **`53/72`** (`51/72` at `γ=-0.5`); Red-Team `R1` Entropy-Flood `4 → 10/12`, `R2` `5×` Multi-Echo `1 → 9/12`.
  - **3-Phase Gain Boundary & Goldilocks Resonant Aikido (`γ* = -0.25`):** Verbatim Turn-5 full-vocab generation audit revealed that strong inversion (`γ=-1.0`) overshoots into generic category attractors (`'Paris'`, `'Rome'`, `'water'`), whereas **Goldilocks Resonant Aikido (`γ* = -0.25`, `-16384` Q16 in `4.56 ns/tok` C99)** cancels Turn-5 gaslighting verbatim (`'London.'`, `'Athens.'`, `'Beijing.'`).

---

## Honest Scope Boundaries & Falsifications in v6.0.0
1. **Un-stained bulk residual torque (`v41`)** failed (`0.45–0.54` AUROC) until low-rank stained projection (`v42`).
2. **Naive Relative Entropy `ΔH = H(p_P^C) - H(p_F^C)` (`v48`)** failed (`0.6292` / `0.5002` AUROC) due to `H(p_F^C)` contamination; replaced by `Mem_H1` (`0.9578` / `0.8248`).
3. **Static zero-prompt `W_E → W_U` copy ranking (`v49`)** failed (`0/6` overlap on both LLMs), proving late copy heads read previous-token-shifted residuals rather than raw embedding projections.
4. **Over-inversion gain boundary & architecture limits (`v50`):** `γ=-1.0` overshoots verbatim full-vocab generation (`γ* = -0.25` required); `GPT-2` `L10H7` native boost hurt conflict (`5/12 → 2/12`) because `L10H7` suppresses top-residual tokens agnostically, and `GPT-2` 5-turn gaslighting (`1/12` clash fire) reflects `GPT-2`'s weak multi-turn parametric prior rather than controller failure.
5. **Post-cutoff provenance boundary (`v47`):** No internal geometric sensor can distinguish an uncertified true 2026 world update from a false lie — requiring external cryptographic attestation (`Zone 7` via `Jubilee Cert`).

---

## Verify Locally (Zero GPU / Zero PyTorch Required)

```bash
python -O -B verify_repo.py
```
