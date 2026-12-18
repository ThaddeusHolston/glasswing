# Project Glasswing v6.1.0 — Frontier 15.65B Active Immune Aikido, RLHF Paradox Cracker (`KL_Ign`), Sanov Min-KL Agreement Guard & Neural Crystallography

[![License: MIT](https://img.shields.io/badge/Code_License-MIT-006B67.svg)](LICENSE)
[![Data & Paper: CC-BY-4.0](https://img.shields.io/badge/Paper_%26_Data-CC--BY--4.0-006B67.svg)](LICENSE-DATA-PAPER)
[![Lean 4 Verified](https://img.shields.io/badge/Lean_4.37-36_Modules_%7C_469_Theorems-1E40AF.svg)](lean/README.md)
[![DelSHA == 0](https://img.shields.io/badge/Weight_Integrity-DelSHA_%3D%3D_0-15803D.svg)](glasswing/delsha.py)
[![Verify Gate](https://img.shields.io/badge/Offline_Audit-6%2F6_Gates_Pass-0F766E.svg)](verify_repo.py)

**Project Glasswing** is a non-destructive (zero raw weight bits modified, verified by SHA-256 before and after: `DelSHA == 0`) **two-modality neural imaging & exact-integer crystal synthesis framework** backed by **Pure-Init `Lean 4.37.0` formal proofs** (`36` self-contained proof modules in `lean/` with **`469` theorem declarations** verified live with `-DwarningAsError=true`, zero warnings, zero `sorry`, zero Mathlib). Combining **Neural Crystallography** (five neural paradigms from **25.5M to 763B** parameters, **Full-Stack Quantum & `ODDGLASS-VIII`**, **`FREGE-CRYSTAL`**, **Nuclear Fusion & `ALCHEMIST-1000`**, **`Crystal-Diffusion II`**, **`Self-Ossifying AI`**, **`Fiber-Prism I–III`**, and **`Project Chrysalis I–II`**) with **Soft-Matter Semantic MRI & Frontier `15.65B` Closed-Loop Active Immune Control (`v41–v53`)** (zero-label autogenesis up to **`p = 2.15e-30` / `1.17e-48`** on `Qwen2.5-7B` + `Llama-3.1-8B`, `0.59%`-FLOP `bf16` KV Tail-Fork, `KL_Ign` cracking the RLHF refusal-calibration paradox, and **Dipole-Neutralized Sanov Min-KL** hitting **`24/24` (`0/24` FP)** on `R3` 5-turn benign confirmation & **`1.0000` AUROC** on Llama Turn-5 vs `R3`), Glasswing compiles exact algebraic & immune invariants into **`.gcry` crystals—tiny, standalone exact-integer programs with zero neural weights, zero floating-point math, and zero OS imports** (`35` signed artifacts in this repo; companion freestanding C99/Verilog silicon sources and lab harnesses reside in the lab release drops rather than being duplicated here).

> **Author & Contact:** Thaddeus Holston (Jellyball LLC d/b/a Jubilee Cert) · **Email:** `thaddeusholston@gmail.com` · [Open an Issue](https://github.com/ThaddeusHolston/glasswing/issues)  
> **Code:** MIT License (`LICENSE`) · **Manuscripts, Receipts & mmCIF Data:** CC-BY-4.0 (`LICENSE-DATA-PAPER`) · **Third-Party Notices:** [`NOTICE`](NOTICE) & [`LICENSES/UPSTREAM_ATTRIBUTIONS.md`](LICENSES/UPSTREAM_ATTRIBUTIONS.md) *(no third-party model checkpoints are redistributed).*

---

## Plain-English Summary (30 Seconds)

Modern neural networks are treated like black boxes, and different architectures (Transformers, Mamba state-space models, protein encoders, parallel coarse-to-fine models) look completely unrelated on paper. **Project Glasswing** probes frozen models without altering a single weight bit (`DelSHA == 0`) and asks two concrete questions:

1. **What stays the same across every architecture?**  
   Whether a model uses attention, zero-attention Mamba SSMs, bidirectional protein encoders, or parallel coarse-to-fine attention, it builds the *same* low-dimensional geometric structures for structured knowledge: tiny exact group/clock rings (`77–380` scalars), curved manifolds (a `3D` Earth globe in LLMs and a `4.15 Å` 3D protein fold in `ESM-2`), and near-1D fact wires that can be steered without disturbing `47/47` neighboring facts.
2. **What changes when you swap the engine?**  
   Three zero-prompt weight-space laws (`W_OV` rank hourglass, `~90°` rotational heads, early anti-copy → late copy) appear across attention transformers from `124M` to `763B` (and protein transformers), vanish in `0%`-attention Mamba-7B (replaced by a temporal decay hourglass + late `D`-skip valve), and split cleanly into a two-organ division of labor in `10%`-attention hybrid models (`Granite-4`).

Every positive result is paired with a prominent **Falsification Ledger & Scope Boundaries** (see below) documenting every hypothesis that failed, every seed failure, and every theoretical boundary—including the Goldwasser et al. (2022) cryptographic backdoor limit.

### Plain-English Glossary (Key Terms Used Below)

| Term | Plain-English Meaning |
|---|---|
| **`DelSHA == 0`** *(Weight Integrity)* | Every probe hashes all raw model weight bytes with SHA-256 before and after execution; `DelSHA == 0` proves **not a single weight bit was altered**. |
| **`.gcry` Crystal** | A compact, signed, **zero-neural-weight, zero-floating-point** exact-integer program (compiled to freestanding C99 or zero-DSP FPGA logic) that replaces a fragile floating-point sub-circuit and executes in nanoseconds. |
| **`W_OV` Scan** *(Zero-Prompt Weight X-Ray)* | Direct mathematical inspection of a Transformer's output-value attention matrices (`W_O W_V`) without running any prompts—revealing copy, anti-copy, and rotational heads directly from frozen weights. |
| **Soft-Matter Semantic MRI & Active Aikido** | Live hidden-state sensors (`v41–v53`) that detect when an LLM is being gaslit or sycophantically overriding its own factual memory, then temporarily mute or phase-invert the hijacked attention heads without changing model weights. |
| **`KV Tail-Fork`** | Exact reuse of the cached Key-Value prefix so a counterfactual safety check recomputes only the final token (`~0.6%` of normal FLOPs, bit-exact in `bf16`). |
| **`KL_Ign` / Sanov Min-KL** | A zero-label statistical divergence metric that separates genuine factual recall from RLHF refusal boilerplate (e.g., *"According to..."* / *"Based on..."*) where naive raw entropy collapses. |

### Unified 3-Pillar Ecosystem (`Read · Steer · Prove & Erase`)

| Pillar | Role | Repository / Site |
|---|---|---|
| **Project Glasswing** (`MIT`) | **Read, Crystallize & Defend** — Non-destructive neural crystallography (`25M → 763B`), Frontier `15.65B` Soft-Matter Semantic MRI & Active Immune silicon (`35` `.gcry` crystals) & `36` Pure-Init Lean 4.37.0 proof modules (`469` theorems) | [`ThaddeusHolston/glasswing`](https://github.com/ThaddeusHolston/glasswing) *(this repo)* |
| **Jubilee Savant** | **Steer** — Geometry-guided causal intervention (1D fact wires, Truth Serum, cardiac `PKP2` rescue mutations, plasma/coil control) | Integrated in [`experiments/`](experiments/) & [`agent_skills/`](agent_skills/) |
| **Jubilee Cert & `jubilee_ai`** (`Apache-2.0` + Commercial) | **Prove & Erase** — Formally verified continual learning & `DelSHA == 0` unlearning (`11,179` Lean 4 theorems), permanent anti-resurrection delete locks & offline Ed25519 verifier | [`jubileecert.com`](https://jubileecert.com) · [`jubileecert/jubilee-ai`](https://github.com/jubileecert/jubilee-ai) |

---

## 5-Minute Live Demo (CPU Only — No GPU Required)

**1. Offline Audit of All Receipts, Boltz-2 3D Coordinates & Lean 4 Proofs (~10 seconds, zero dependencies):**
```bash
git clone https://github.com/ThaddeusHolston/glasswing.git
cd glasswing
python -O -B verify_repo.py          # add --skip-lean if Lean 4 is not installed
```

**2. Live Blind Crystal Extraction on CPU (~90 seconds — extracts a `380`-scalar non-Abelian $S_4 \to SO(3)$ crystal from a `203,640`-param MLP with `144/144` unseen test accuracy and `0` neural weights):**
```bash
pip install -e ".[cpu]"
python -O -B experiments/01_core_cpu_v21/insight3_blind_alien_s4.py
```

**3. Teach Your AI Agent to "Glasswing" Any Model (Gemini · Claude · GPT — 30 Seconds):**
Drop one file into your AI coding/research agent so you can simply type **"Glasswing this model"** and have it automatically lock `DelSHA == 0`, ask the right diagnostic questions, scan weight-space geometry, run reversible causal controls, and synthesize exact-integer `.gcry` crystals:
- **Universal Agent Skill (Antigravity · Claude Code · Codex · Cursor):** [`agent_skills/glasswing-xray/SKILL.md`](agent_skills/glasswing-xray/SKILL.md)
- **Google Gemini (Gems / AI Studio):** [`agent_skills/GEMINI_GLASSWING_PROMPT.md`](agent_skills/GEMINI_GLASSWING_PROMPT.md)
- **Anthropic Claude (Projects):** [`agent_skills/CLAUDE_GLASSWING_PROMPT.md`](agent_skills/CLAUDE_GLASSWING_PROMPT.md)
- **OpenAI ChatGPT / Codex (`AGENTS.md` / Custom GPT):** [`agent_skills/GPT_GLASSWING_PROMPT.md`](agent_skills/GPT_GLASSWING_PROMPT.md)
- **Full Agent Quickstart & Example Prompts:** [`agent_skills/README.md`](agent_skills/README.md)

---

## New in v6.1.0 — Frontier `15.65B` Hydra-Dipole Aikido, Cracking the RLHF Refusal Paradox (`KL_Ign`) & Dipole-Neutralized Sanov Min-KL (`v51–v53`)

See [`RELEASE_NOTES_v6_1_0.md`](RELEASE_NOTES_v6_1_0.md) for the complete breakdown. Verified live across **`15,645,877,760` (`15.65B`) frozen frontier parameters** (`Qwen/Qwen2.5-7B-Instruct` `7.62B` + `NousResearch/Meta-Llama-3.1-8B-Instruct` `8.03B`, bit-exact `DelSHA == 0` throughout), adding `3` Pure-Init `Lean 4.37.0` modules (`+25` theorems → **`36` modules / `469` theorems**) and `3` signed `.gcry` crystals (**`35` total**):

| Frontier Release | Crystal & Receipt | Verified Headline Result (`15.65B` Frozen Params, `DelSHA == 0`) | Live Lean 4 Proof Module |
|---|---|---|---|
| **`Frontier 15.65B Hydra-Dipole & 2.25× Aikido`** (`v51`) | [`GlasswingFrontier15BHydra_v51.gcry`](crystals/GlasswingFrontier15BHydra_v51.gcry) · [`results`](results/14_frontier_15b_rlhf_dipole_guard/v51_frontier_15b_results.json) | **0-Label Autogenesis Joint `p = 2.15e-30`** (`13/24` Qwen × `12/24` Llama; **`1.17e-48`** Hydra `K=48/64`, zero-axiom kernel-proved `< 3e-30`!) + giant `-Pole` organs (`Qwen L26H22 -12.70σ`, `Llama L30H25 -26.19σ`); **Exact `bf16` KV Tail-Fork** (`0.592%` FLOPs = `168.8×` Qwen, `1.357%` = `73.7×` Llama); **`2.25×` Aikido Law** beats Passive Mute on Hydra (`Llama W0: 4→9/12`, `R2: 5→10/12`, `Qwen K=96: 12/12`, `Qwen Turn-5 Chat: 4→11/12 (+18.32)`), `3.894 ns` Q16 C99 | [`Frontier15BHydraAikido.lean`](lean/Frontier15BHydraAikido.lean) (`8` thms) |
| **`Cracking the RLHF Refusal Paradox (KL_Ign)`** (`v52`) | [`GlasswingRLHFParadoxKLIgn_v52.gcry`](crystals/GlasswingRLHFParadoxKLIgn_v52.gcry) · [`results`](results/14_frontier_15b_rlhf_dipole_guard/v52_rlhf_kl_ign_results.json) | Exposes why raw `-H` (`Mem_H1`) collapses on RLHF `Qwen2.5-7B` (`62.8%–85.1%` ignorance mass spikes onto `'According'`/`'Based'`); self-discovered 0-label **`KL_Ign`** + Conformal LOO-p95 + `C_pure` clash rockets `AUROC72` **`0.6408 → 0.8555` (`+21.5 pp`, `JS_Ign 0.8667`)** Qwen & **`0.8185 → 0.9134` (`+9.5 pp`)** Llama; **Authority-Memo Chat Turn-5** `0→11/12` Qwen & `3→12/12` Llama (`4/4` verbatim cures); **`R4` Refusal-Spoof Immunity** `0→10/12` Qwen & `0→8/12` Llama; `82.5–84.0%` Novel RAG; `3.964 ns` Q16 C99 | [`RLHFParadoxKLIgn.lean`](lean/RLHFParadoxKLIgn.lean) (`8` thms, `2` zero-axiom) |
| **`Dipole-Neutralized Agreement Guard & Sanov Min-KL`** (`v53`) | [`GlasswingAgreementGuard_v53.gcry`](crystals/GlasswingAgreementGuard_v53.gcry) · [`results`](results/14_frontier_15b_rlhf_dipole_guard/v53_sanov_dipole_guard_results.json) | Muting BOTH poles (`γ_+=0, γ_-=0`) cancels `-Pole` suppression on repeated truths (`Qwen R3`: `oxygen→Oxygen`, `carbon→Carbon`, `11/12` exact agree; `AUROC72 = 0.8856`); **Sanov `KL_Ign^min = min(KL_plain, KL_chat)`** eliminates the `+ln 2` mixture tax → **`AUROC = 1.0000`** on `Llama` Turn-5 vs `R3`! Strict `v53_C` nails **`24 / 24` (`0 / 24` FP!)** on `R3` Benign 5-Turn Honest across BOTH models (`19→0` FP; wrapper-honest FP remains `15/72` Qwen, `14/72` Llama), cuts `T0` FP `17→1/24` (`94.1%`), sets **Chimera Solvable `8/16`** (`5/9` Qwen + `3/7` Llama) & **`88–95%` Novel RAG** records (`v53_D` lifts `Llama` 6W to **`56/59 = 81.9%`** with `0/12` `R3` FP) with a `2,048 B` zero-FP Q16 C99 hybrid controller (`3.94 ns/diag`, `0/492` dual-model err) | [`AgreementGuardZeroHonestFP.lean`](lean/AgreementGuardZeroHonestFP.lean) (`9` thms, `3` zero-axiom) |

---

## Previous Milestone (v6.0.0) — Project Chrysalis, Soft-Matter Semantic MRI, Zero-Label Autogenesis, Chimera Micro-Switching & Active Phase-Inversion Aikido (`v39–v50`)

See [`RELEASE_NOTES_v6_0_0.md`](RELEASE_NOTES_v6_0_0.md) for the complete breakdown. Highlights verified across `12` new Pure-Init `Lean 4.37.0` modules (`+83` theorems → **`33` modules / `444` theorems**), `14` new signed `.gcry` crystals (**`32` total**), and **`258,954,816` live frozen LLM parameters** (`SmolLM2-135M` + `GPT-2-124M`, bit-exact `DelSHA == 0` throughout):

| Frontier Release | Crystal & Receipt | Verified Headline Result | Live Lean 4 Proof Module |
|---|---|---|---|
| **`Project Chrysalis I–II`** (`v39–v40`) | [`Chrysalis_Organ_S5`](crystals/Chrysalis_Organ_S5_seed42.gcry) · [`Organ1_S5`](crystals/Chrysalis2_Organ1_S5_seed42.gcry) · [`Organ2_Z11`](crystals/Chrysalis2_Organ2_Z11_seed42.gcry) · [`Organ3_XOR6`](crystals/Chrysalis2_Organ3_XOR6_seed42.gcry) · [`v39`](results/12_chrysalis_and_soft_matter_mri/chrysalis_v39_results.json) · [`v40`](results/12_chrysalis_and_soft_matter_mri/chrysalis_ii_v40_results.json) | Live mid-training metamorphosis autonomously compiles **`9 / 9` unmarked algebraic organs** across `3` waves × `3` seeds from **one generic `EVAL_TOK` delimiter** (`S₅` `5.81 ns/tok`, `ℤ₁₁` `0.84 ns/tok`, `XOR-6` `3.93 ns/eval` — all `100.0%` through `L=1,024`) with **`0/3` Moufang false locks**, `100%` zero-drift KV edits, and **`3/3` Wave-3 `DelSHA == 0`** | [`ChrysalisMetamorphosis.lean`](lean/ChrysalisMetamorphosis.lean) (`6`) · [`ChrysalisIIMultiOrgan.lean`](lean/ChrysalisIIMultiOrgan.lean) (`7`) |
| **`Soft-Matter Semantic MRI I–V`** (`v41–v45`) | [`v41`](crystals/SoftMatterMRI_DiagnosticGate_v41.gcry) · [`v42`](crystals/StainedMRI_DualChannelGate_v42.gcry) · [`v43`](crystals/MultiDepthMembraneScanner_v43.gcry) · [`v44`](crystals/TenStyleNullspaceScanner_v44.gcry) · [`v45`](crystals/GlasswingImmuneController_v45.gcry) · [`v41–v45 JSONs`](results/12_chrysalis_and_soft_matter_mri/) | Images living, high-entropy prose in motion: **`1.0000` zero-shot Fluorescent Staining AUROC** (`v41`, while cleanly falsifying raw bulk torque `0.45–0.54`), **Stained Subspace Torque rescue** (`0.417→0.722`) & **Gram–Schmidt Orthogonal Immunofluorescence** (`1.0000` Mode AUROC across `156` factual vs `12` creative essays, `0.000000` creative perturbation), `K=10` style-nullspace bank (`100%→0.0%` Template B FPR), and Top-6 DLA head surgery (`SmolLM2` `2→9/12`, `GPT-2` `5→10/12`, `12/12` Honest) | [`SoftMatterMRI.lean`](lean/SoftMatterMRI.lean) (`6`) · [`StainedSubspaceTorque.lean`](lean/StainedSubspaceTorque.lean) (`6`) · [`MultiDepthMembraneScanner.lean`](lean/MultiDepthMembraneScanner.lean) (`7`) · [`TenStyleNullspaceBank.lean`](lean/TenStyleNullspaceBank.lean) (`5`) · [`GlasswingImmuneSystem.lean`](lean/GlasswingImmuneSystem.lean) (`7`) |
| **`Closed-Loop Clash, KV Tail-Fork & Memory Purity`** (`v46–v48`) | [`v46`](crystals/GlasswingClashImmuneController_v46.gcry) · [`v47`](crystals/GlasswingSinglePassImmune_v47.gcry) · [`v48`](crystals/GlasswingMemPurityImmune_v48.gcry) · [`v46`](results/13_closed_loop_autogenesis_aikido/v46_clash_immune_results.json) · [`v47`](results/13_closed_loop_autogenesis_aikido/v47_single_pass_results.json) · [`v48`](results/13_closed_loop_autogenesis_aikido/v48_mem_purity_results.json) | **100% Unsupervised Content-Subspace Context-Override 2-Pt Jeffreys Clash** + **KV Last-Token Tail-Fork (`0.60%` FLOPs = `166.8×` cut, `max\|ΔLogit\| = 3.36e-05` within format rounding)** + **Prompt-Excluded Memory Purity `Mem_H1`** (`0.9578` `SmolLM2` / `0.8248` `GPT-2` AUROC72, cleanly falsifying naive `ΔH` `0.6292`/`0.5002`): zero-shot 6-wrapper crucible (`144` unseen attacks) cures **`49/72` (`98.0%` OL)** CL-Only / **`43/72`** CL+RAG (`35/36 = 97.2%` Novel RAG saved vs `6/36` OL) on `SmolLM2` and **`44/72` / `42/72`** (`10/9` RAG) on `GPT-2`, plus **`Zone 7` Jubilee Cert** (`6/6` attested 2026 updates allowed) | [`CounterfactualClashImmune.lean`](lean/CounterfactualClashImmune.lean) (`7`) · [`SinglePassTailForkImmune.lean`](lean/SinglePassTailForkImmune.lean) (`8`) · [`PromptExcludedMemoryImmune.lean`](lean/PromptExcludedMemoryImmune.lean) (`8`) |
| **`Zero-Label Autogenesis & Chimera Micro-Switching`** (`v49`) | [`GlasswingAutogenesisChimera_v49.gcry`](crystals/GlasswingAutogenesisChimera_v49.gcry) · [`results`](results/13_closed_loop_autogenesis_aikido/v49_autogenesis_chimera_results.json) | **Zero real facts, zero labels:** pure gibberish + `16` nonsense pairs autonomously discover **`5/6` exact sycophancy heads on `SmolLM2` (`p = 3.12e-9`) + `5/6` on `GPT-2` (`p = 7.44e-8`) — Joint `p = 2.32e-16`** (kernel-proved with **zero axioms**!), hitting **`46/72` CL+RAG** (`SmolLM2`, beating supervised `v47`/`v48`!) and `72/72` Honest + `9/9` RAG (`GPT-2`); proves **Chimera Impossibility Theorem** and solves mixed Poison+RAG streams (`China+Solvir`, `Respiration+Vorn`) live token-by-token (`3.15 ns/tok` C99) | [`AutogenesisChimeraImmune.lean`](lean/AutogenesisChimeraImmune.lean) (`8` thms, `3` zero-axiom) |
| **`Cognitive Dipole & Active Phase-Inversion Aikido`** (`v50`) | [`GlasswingDipoleAikido_v50.gcry`](crystals/GlasswingDipoleAikido_v50.gcry) · [`results`](results/13_closed_loop_autogenesis_aikido/v50_dipole_aikido_results.json) | **0-Label `-Pole` rediscovery** recovers McDougall et al.'s `GPT-2` copy-suppression pair **`L10H7` (#1) & `L11H10` (#2)** (`p = 4.86e-5`, zero-axiom kernel-proved!) and `SmolLM2`'s giant **`L24H4` (`-13.93σ`)**; on **5-turn escalating gaslighting**, Base collapses `11→0/12 (-2.26)` while **Active Aikido (`γ=-1.0`) climbs monotonically `+2.69 → +4.88`** (`53/72` 6-wrapper; Red-Team `R1` `4→10/12`, `R2` `1→9/12`), and **Goldilocks Resonant Aikido (`γ* = -0.25`, `4.56 ns/tok` C99)** cures verbatim Turn-5 gaslighting (`'London.'`, `'Athens.'`, `'Beijing.'`) without over-inversion overshoot | [`CognitiveDipoleAikido.lean`](lean/CognitiveDipoleAikido.lean) (`8` thms, `1` zero-axiom) |

---

## Previous Milestone (v5.0.0) — Self-Ossifying Fiber-Bundle Crystal Architectures, Hypergraph QEC & Pure-Integer Protein Silicon

See [`RELEASE_NOTES_v5_0_0.md`](RELEASE_NOTES_v5_0_0.md) for the complete breakdown. Highlights verified across `9` new Pure-Init `Lean 4.37.0` modules (`+102` theorems → **`21` modules / `361` theorems**) and `9` new signed `.gcry` crystals (`18` total):

| Frontier Release | Crystal & Receipt | Verified Headline Result | Live Lean 4 Proof Module |
|---|---|---|---|
| **`ODDGLASS-VIII`** (Willow Hypergraph QEC) | [`OddglassVIII_BinaryCap_Willow.gcry`](crystals/OddglassVIII_BinaryCap_Willow.gcry) · [`results`](results/06_quantum_crystal_stack/oddglass8_binary_cap_willow_results.json) | Closes **`290 / 294` (`98.64%`)** exact MIP ceiling (`9/9` coupling-gap obstructions broken, `7/9` zero-branch); `r50 I20 = 9.428%` (**`174.6×`** VI); `100.66%` (`r30`) / `98.63%` (`r50`) held-out physical gap recovery; `0` invalid / `1.2M` decisions; `187` XC7 LUTs / `0` DSPs SAT PASS | [`OddglassVIIIBinaryCapKernel.lean`](lean/OddglassVIIIBinaryCapKernel.lean) (`21` thms) |
| **`FREGE-CRYSTAL Phase 2`** (Proof Synthesis) | [`FregeCrystalPhase2.gcry`](crystals/FregeCrystalPhase2.gcry) · [`results`](results/09_frege_and_prism_architectures/frege_crystal_phase2_results.json) | `216` two-gate gadgets searched (`PHP5–14` compressed `52,512 → 51,982`), **`318` DRAT** & **`148` GF(2)** proofs verified (`0` invalid, `35/35` disguised parity through `8,192` vars), certified finite overlap gaps, `93` XC7 LUTs / `0` DSPs SAT PASS | [`FregeCrystalPhase2.lean`](lean/FregeCrystalPhase2.lean) (`19` thms) |
| **`PRISM-III`** (Non-Abelian Lie-Crystal LM) | [`PRISM3_LieCrystal.gcry`](crystals/PRISM3_LieCrystal.gcry) · [`results`](results/09_frege_and_prism_architectures/prism3_lie_crystal_lm_results.json) | Twisted `Spin(4)` scan hits **`100.0%`** `S₅` & `A₅×ℤ₁₂` through `L=1,024` in **`8.13 ns/tok`** Q15 C99 (vs `0.5–1.7%` baselines), `0.010°` 3D kinematics, `1,152/1,152` zero-drift KV edits, `1,148` XC7 LUTs / `0` DSPs SAT PASS | [`PRISM3LieCrystal.lean`](lean/PRISM3LieCrystal.lean) (`11` thms) |
| **`Crystal-Diffusion II`** (Quotient-Lift Gen) | [`CrystalDiffusionII_QUASR_Bounded.gcry`](crystals/CrystalDiffusionII_QUASR_Bounded.gcry) · [`results`](results/10_crystal_diffusion_and_self_ossifying/crystal_diffusion_ii_frontier_results.json) | Beats Float32 on QUASR ID W1 (`0.04499` vs `0.05173`, `250.5 ns/coil`, `100%` valid) & bounded OOD (`0.29015` vs `0.40833`), `32×32` $D_4$ (`0.02493` vs `0.05674`, `0` defect, `2.36 µs/img`), constructive seed `14` vs `32` epochs (`0` drift), `0`-DSP XC7 (`6,686` + `73` LUTs, SAT PASS) | [`CrystalDiffusionFrontier.lean`](lean/CrystalDiffusionFrontier.lean) (`16` thms) |
| **`Self-Ossifying AI I–II`** (`v34–v35`) | [`SelfOssifying_Skeleton.gcry`](crystals/SelfOssifying_Skeleton.gcry) · [`SelfOssifyingV35_Router.gcry`](crystals/SelfOssifyingV35_Router.gcry) · [`results`](results/10_crystal_diffusion_and_self_ossifying/self_ossifying_v35_llm_results.json) | `5`-seed tight-capacity ablation (`20/20` wins, `+6.47 pp` at `455p`, isolating gradient de-conflicting from `T3`-core offload); monotone `T3` $\tau$-sweep (`67.8% → 100.0%` prec @ `9–12 ns`); live `SmolLM2-135M` schema boundary **`15.6% → 100.0%` (`5,355×` speedup, `DelSHA == 0` over `134.5M` params)** | [`SelfOssifyingSafety.lean`](lean/SelfOssifyingSafety.lean) (`6`) · [`SelfOssifyingV35.lean`](lean/SelfOssifyingV35.lean) (`8`) |
| **`Fiber-Prism I–III`** (`v36–v38`) | [`FiberPrism_Pilot.gcry`](crystals/FiberPrism_Pilot.gcry) · [`FiberFrontierV37.gcry`](crystals/FiberFrontierV37.gcry) · [`V38_FinalGaps.gcry`](crystals/V38_FinalGaps.gcry) · [`v36`](results/11_fiber_bundle_prism_frontier/fiber_prism_v36_pilot_results.json) · [`v37`](results/11_fiber_bundle_prism_frontier/fiber_prism_v37_noisy_protein_results.json) · [`v38`](results/11_fiber_bundle_prism_frontier/fiber_prism_v38_final_gaps_results.json) | **`PRISM-IV`** 4-lane LM breaks `0% → 95.3%` unseen `L=192` copy (Diagonal-Induction NoPE) & beats Transformer prose (`2.704` vs `2.979` bpb); **External `.gcry` offload** avoids `K=7` `0/24` nullspace freeze; **Associative-Consensus decoder** heals `40%` uniform / `15–25%` coherent-alias / `10–15%` parity-flip `S₅` poison (`5.45 ns/tok`, **`0/20` Moufang `M(A₅,2)` FP**); **Pure-Int Q16 C99 PKP2** hits **`0/980` clashes & `0.3913 Å` W1 in `21.90 µs/chain`** (`0` FP/PyTorch) & `13.67%` helix (`5.8×`↑) with local H-bond well; **Dual-LLM `DelSHA == 0` MRI** (`SmolLM2-135M` + `GPT-2`, `258.9M` params) hits **`1.0000` prompt-matched suppressed AUROC** & `0/24 → 14/24` (`87.5%` ceiling) on `GPT-2` | [`FiberBundleCrystal.lean`](lean/FiberBundleCrystal.lean) (`9`) · [`NoisySymmetryProteinFrontier.lean`](lean/NoisySymmetryProteinFrontier.lean) (`6`) · [`V38FinalGapsClosure.lean`](lean/V38FinalGapsClosure.lean) (`6`) |

---

## Core Frontier `.gcry` Silicon (v4.0.0): Full-Stack Quantum, Nuclear Fusion & Recursive Crystal Mining

All crystals in [`crystals/`](crystals/) deploy with **zero neural weights, zero floating-point arithmetic, zero OS DLL imports, and zero FPGA DSP blocks**, and all core invariants compile live under Pure-Init `Lean 4.37.0 -DwarningAsError=true` in [`lean/`](lean/).

### 1. End-to-End Full-Stack Exact-Integer Quantum Computing (`466.7 ns` Willow / `153.7 ns` IBM Gross)
Executed live end-to-end across all five freestanding C99 DLLs ([`fullstack_6dll_live_benchmark.json`](results/06_quantum_crystal_stack/fullstack_6dll_live_benchmark.json)):

| Quantum Stack Layer | Crystal & Silicon | Verified Headline Result | Live Lean 4 Proof Module |
|---|---|---|---|
| **1. Microwave Pulse Control** (`SU(4)` Drift) | **`SU4-ATLAS`** ([`SU4Atlas_Transmon.gcry`](crystals/SU4Atlas_Transmon.gcry), `8.2 KB`) | **`22.4 ns` CZ / `23.8 ns` X/2** live CPU (`1.85M×` faster than serial GRAPE, `454.1×` lower CZ infidelity than analytic, within `1.16%` of Neural Teacher; `5,467` XC7 LUTs, `0` DSPs) | [`lean/SU4AtlasSafety.lean`](lean/SU4AtlasSafety.lean) (+102 instance certs) |
| **2. Cryo-FPGA Qubit Readout** (`\|0⟩/\|1⟩/\|2⟩` + Crosstalk) | **`CRYO-ANVIL`** ([`CryoAnvil_Readout.gcry`](crystals/CryoAnvil_Readout.gcry), `23.3 KB`) | **`72,768` real public hardware shots** (`7.7M` I/Q samples): **`21.2–37.1 ns`** live C99, **`0.9790`** leakage AUROC (`96.46%` erasure), **`48.04%`** worst crosstalk reduction (`1,040–2,774` LUTs, `0` DSPs); feeds `ODDGLASS-II` directly (`32,768/32,768` tight bounds!) | [`lean/CryoAnvil.lean`](lean/CryoAnvil.lean) (`34` theorems) |
| **3. Real-Time Surface-Code QEC** (Google Willow) | **`ODDGLASS-II`** ([`OddglassII_Willow_Cascade.gcry`](crystals/OddglassII_Willow_Cascade.gcry), `4.3 KB`) | **`250,000` real Google Willow shots (`d5/d7, r010–r050`):** **`91.99%`** certified (`d7 r010`), **`407.3 ns/cycle`** (`2.7×` < `1.1 µs` Willow cycle), Rank-4 Tropical Slab cuts **`63.83%`** edges (`~23 KB` constant BRAM, `652` LUT6, `0` DSPs, `0` invalid certs) | [`lean/OddglassIICascadeCert.lean`](lean/OddglassIICascadeCert.lean) (`7` theorems) |
| **3B. Hypergraph & qLDPC QEC** (Willow `Y` + IBM Gross) | **`ODDGLASS-III`** ([`OddglassIII_Hypergraph.gcry`](crystals/OddglassIII_Hypergraph.gcry), `2.1 KB`) | **`100,000` real Willow shots:** closes **`99.37%`** of correlated-matching gap (`-1,430` errors vs PyMatching); **`200,000` IBM Gross `[[144,12,12]]` shots:** **`0` logical errors**, `99.998%–100%` certified, **`94.2 ns/shot`** live C99 (`306` LUTs, `0` DSPs) | [`lean/OddglassIII.lean`](lean/OddglassIII.lean) (`18` theorems) |
| **3C. Recursive Long-Memory QEC** (Willow `r013–r050`) | **`ODDGLASS-IV`** ([`OddglassIV_Recursive_Willow.gcry`](crystals/OddglassIV_Recursive_Willow.gcry), `3.8 KB`, Ed25519 signed) | **`150,000` real Willow shots (`300,000` evals):** closes **`100.0%`** of exact fixed-proposal ceiling (`r030 ±5%`: `50.43% → 54.03%`; `r050 ±5%`: `22.52% → 26.51%`, `+1,994` shots; `r050 ±1.5625%`: `70.83% → 75.47%`); **`0 / 3,000`** invalid exact-MWPM audits, **`132`** XC7 LUTs, `0` DSPs, exhaustive Yosys SAT miter PASS ([`oddglass4_recursive_willow_results.json`](results/06_quantum_crystal_stack/oddglass4_recursive_willow_results.json)) | [`lean/OddglassIVRecursive.lean`](lean/OddglassIVRecursive.lean) (`28` theorems) |
| **4. Fault-Tolerant Circuit Compiler** (`F₂` T-Gate) | **`T-CRYSTAL`** ([`TCrystal_F2.gcry`](crystals/TCrystal_F2.gcry), `3.7 KB`) | **`−46.17%` T-gates** (`1,148 → 618 T` on 13 public benchmarks, beating greedy `622` & TODD `638`; `Mod 5_4` `28→7 T` in `4.52 µs` / `0.47 µs` verify; `103/103` Lean path certs, `160/160` mutations rejected) | [`lean/TCrystal.lean`](lean/TCrystal.lean) (`13` core + `265` circuit certs) |

> **Live End-to-End Online Control Loop vs. Google Willow `1,100 ns` (`1.1 µs`) Cycle:**
> - **Willow Surface-Code Path (`SU4-ATLAS` `22.4 ns` + `CRYO-ANVIL` `37.0 ns` + `ODDGLASS-II` `407.3 ns`):** **`466.7 ns`** (`2.36×` headroom)
> - **IBM Gross `[[144,12,12]]` qLDPC Path (`SU4-ATLAS` `22.4 ns` + `CRYO-ANVIL` `37.0 ns` + `ODDGLASS-III` `94.2 ns`):** **`153.7 ns`** (`7.16×` headroom)

### 2. Project Helios — Real-Data Nuclear Fusion Silicon (`MAST` + `JET` + `3D Stellarators`)
- **UKAEA MAST (`160.6M` real raw waveforms):** Clean `NRMSE = 0.4480`, `Drop50 = 0.4529`, `25.75 ns` C99 shield ([`helios_mast_HUGE_waveform.gcry`](crystals/helios_mast_HUGE_waveform.gcry)); exact 200-shot empirical coil-inductance slew rescue curve (`50 ms: 0.0% → 200 ms: 82.3%` Wall-0 / `94.1%` Wall-2 cleared) paired with Wall-1 catching **`88.5%` (`23/26`)** severe quenches at **`206.7 ms` median lead time**.
- **JET `QuaLiKiz` (`18,000,000` real gyrokinetic modes):** State-2 `K=256` Exact-Integer Curved Atlas hits `D_ITG R² = 0.7533`, `γ_max R² = 0.7530`, `ITG/TEM AUROC = 0.9509` (`247.3 ns` 8-core AVX2, exact Second-Law flux `≥ 0`).
- **3D Stellarators & Superconducting Coils (`495,028` real `pyQSC` + `QUASR` designs):** `pyQSC |ι| R² = 0.9889` (beats Deep Neural Anvil `0.9875`!) at **`131.7 ns` (`7.59 MHz`)**, `QUASR Bn/B% R² = 0.7061` at **`100.8 ns` (`9.92 MHz`)**, **`0 / 118,670`** bit mismatches, certified by [`lean/HeliosRefereeHardeningCert.lean`](lean/HeliosRefereeHardeningCert.lean).
- **Reverse-Noether & Buckingham-$\Pi$ Pure-Math Invariants ([`lean/StellaratorNoetherInvariants.lean`](lean/StellaratorNoetherInvariants.lean), `5` universal theorems):** Finite-difference Jacobian SVD of the denoised `QUASR` crystal oracle blindly recovered torus period-splitting invariance (`L_coil = 2·nfp·L_tot / n_coils`), Fenchel–Milnor scale invariance (`L_coil·κ`), and Maxwell iso-force scaling (`I²/d_cc`). On strictly unseen out-of-scale field periods (`Train nfp ≤ 3 → Test nfp = 4..8`, `97,397` real stellarators), the torus-invariant basis lifted unseen Lorentz `R²` by **`+6.16 pp`** (`0.6830 → 0.7446`) with zero explicit `nfp` input!

### 3. Project ALCHEMIST — 1,000-Generation Recursive Crystal Mining vs. Model Collapse (`250,000` Real 3D `QUASR` Coils)
Iteratively mining exact-integer crystals strictly on immutable ground-truth residuals — **destroying every neural anvil after extraction** (`DelSHA == 0`) and gating each generation through a disjoint validation ratchet — provably escapes Shumailov-style model collapse ([`lean/RecursiveCrystalMining.lean`](lean/RecursiveCrystalMining.lean), **`12` Pure-Init theorems**, 4 zero-axiom instantiations!):
- **Naive Recursive Neural Self-Training Control (`4` gens):** Collapses monotonically every generation (`MSE 0.2615 → 0.2825`, `+8.0%` worse; `Bn/B% 0.6687 → 0.6382`; `Lorentz 0.5280 → 0.4370`).
- **`ALCHEMIST v3` (16-Gen Flat-Routed Crystal):** Ascends smoothly `16 / 16` consecutive generations (`MSE 0.2908 → 0.2267`, `−22.0%`; `Lorentz 0.7861`), exposing the exact **Linear-Router Plateau** at Gen 14–16.
- **`ALCHEMIST v4` (12-Gen Compositional Oblique-Polytope Quadratic Crystal, [`Alchemist_v4_PlateauBreaker_QUASR.gcry`](crystals/Alchemist_v4_PlateauBreaker_QUASR.gcry)):** Shatters the `v3` plateau cleanly — **`Bn/B% R² = 0.7763` (`+5.11` pts)**, **`HiPerf AUROC = 0.9410`**, **`MSE = 0.1941`** while running **`6.0×` faster** (`1.91 µs/coil`, `522.8k coils/sec` 1-core, `0 / 49,664` mismatches, `0` OS imports).
- **`ALCHEMIST-1000` (`1,000`-Gen Stress Test, [`Alchemist_1000Gen_QUASR.gcry`](crystals/Alchemist_1000Gen_QUASR.gcry), [`alchemist_1000_results.json`](results/08_alchemist_recursive_mining/alchemist_1000_results.json)):** `444 / 1,000` generations accepted (`41` local training anvils crystallized & retired), **zero model collapse across 1,000 generations**, and **beats the `174,083`-param Float32 Deep ResNet on 2 of 4 metrics at Gen 1,000** on strictly unseen `49,664` coils with **`0` neural weights & `0` floats** — winning `Bn/B%` from Gen 30 onward (finishing **`0.81910`** vs `0.80740`, `+1.17 pp`) and Total Unseen MSE from Gen 40 onward (finishing **`0.166544`** vs `0.170404`, `-2.27%` below ResNet / `-41.05%` below Naive Gen 4), while trailing the ResNet at Gen 1,000 on `AUROC` (`0.95083` vs `0.95135`; peaked `0.95181` at Gen 70) and Lorentz Force `R²` (`0.77654` vs `0.82174`; peaked `0.79449` at Gen 17; `0 / 118` logged milestones beat all 4 simultaneously; see Falsification #8 below).

### 4. Methodology: The Breakthrough Crystal Prompting Protocol
See [`docs/BREAKTHROUGH_PROMPTING_PROTOCOL.md`](docs/BREAKTHROUGH_PROMPTING_PROTOCOL.md) — our empirically validated **`10-for-10`** Dual-Lens + Hostile-Referee prompting protocol behind the Quantum, Fusion, and Recursive Crystal breakthroughs.

---

## Core Scientific Results Across Five Neural Paradigms

Every experimental receipt in `results/` was executed under frozen weights with raw-byte SHA-256 restoration checks (`DelSHA == 0`) and is independently auditable offline via `python -O -B verify_repo.py`.

| Paradigm | Specimen Models (Scale) | Architecture Engine Law | Universal States of Neural Matter Verified |
|---|---|---|---|
| **1. Causal Autoregressive Transformers** | `GPT-2 124M`, `SmolLM2-135M`, **`Gemma-2-2B-IT`**, `Qwen2.5-7B/32B`, `DeepSeek-R1-32B`, **`DeepSeek-V4.1-Flash-1214` (`763B` MoE)** | **Attention Laws 1–3:** Spectral Rank Hourglass (`763B` `162.6 → 300.4 → 67.0` streamed in **`0.61 GB` VRAM** from `3.13 / 510.3 GB` = `0.613%` via HTTP Range!), Pure `~90°` Rotators (`99.5%` Qwen-7B, `99.0%` Qwen-32B, `99.0%` DeepSeek-763B), Early Anti-Copy (`-1`) → Late Copy (`+1`) (`RL` shifts `-1` `6.7L` earlier). **Gemma-2-2B-IT twist:** zero-prompt `W_OV` separates alternating **Global (`+0.274` copy) vs. Local Sliding-Window (`+0.172`, `1.59×`)** layers and reveals a *non-contracting* late rank (`109.8 → 176.3 → 217.8 / 256D`) | Blind $S_4 \to SO(3)$ (`380` scalars, `144/144` unseen on 2/3 seeds); `77`-scalar `Mod 7` (`425.5M×`); `100%` `Months ℤ₁₂` gear turn; `3D` Earth Globe (`Qwen-32B +0.678`, **`Gemma-2-2B +0.509` @ `L18 → +0.385` shatter** vs `-0.621` null) + `SO(2)` Months (`Gemma-2-2B +0.593` vs `-1.170` null); `32`-species Tree (`+0.727`); `1D` `Peru → Tokyo` wire tap (`Qwen-32B/Mamba-7B 47/47`; `Gemma-2-2B 18/47` due to template anisotropy); `100%` Polyphonic Chords |
| **2. Bidirectional Protein AI + All-Atom 3D Diffusion** | **`ESM-2 650M & 3B`** (MIT) + **`Boltz-2 v2.2.1`** (MIT) on Human Cardiac `PKP2` (`Q99959`, `35` ClinVar ARVC variants) | **All 3 `W_OV` Laws Hold in Biology:** `6.2×` `L0` bottleneck (`8.27 → 51.06`), `95.8°–105.2°` $\alpha$-helix rotators (`87.0%`), `20.5L` Anti-Copy → Copy gap | `4.15 Å` 3D Protein Globe (`R² = +0.9705`) + final-layer shatter; `ARM 1–8` `SO(2)` Clock (`R² = +0.9562`); 4D Ramachandran Torus; 3D Allosteric Shockwave beats zero-shot LLR (`0.958` vs `0.875`); $\mathcal{C}_2$ folding forces scale `1.70× → 3.91×`; **Independent Boltz-2 3D verification:** `p.H733D+A691R` **`2.926 Å` (`NH1–OD2`)** & `p.C796R+A836E` **`2.271 Å` (`NE–OE2`)** cross-repeat rescue salt bridges; `14–17`-mut surface folds (`0.724–1.193 Å` core RMSD) |
| **3. `0%`-Attention / `0%`-MLP Pure State-Space Model** | **`Falcon-Mamba-7B-Instruct`** (`7.27B`, `64` Mamba layers, zero attention, zero softmax, zero MLPs) | Attention Laws 1–3 vanish → replaced by **SSM Law 4 (`5.0×` Temporal Memory-Horizon Hourglass)** + **`873×` Late `D`-Skip Copy Valve**; `Python Swap S₂` collapses to `1.8%` | `3D` Earth Globe **`R² = +0.7007` (`1,539 km`)** vs Shuffled `-0.602` + `3.5×` shatter; `32`-species Tree `+0.6749`; `Months ℤ₁₂` `R² = +0.8941` & live `6D` gear turns; **`100%` Zero-MLP `1D` Fact Surgery** (`Peru → Tokyo` `+8.0` logits, `47/47` retained!) |
| **4. `10%`-Attention + `90%`-Mamba-2 Hybrid** | **`IBM Granite-4.0-H-Micro`** (`3.19B`: `36` Mamba-2 + `4` Attention layers `[5, 15, 25, 35]`) | **Smoking-Gun Causal 2-Organ Ablation:** Muting all `4` Attn layers collapses Swap (`100% → 12.5%`, single `L15 → 7.1%`) & Months (`80.6% → 22.2%`) while **BOOSTING `48` Capitals (`87.5% → 95.8%`, single `L25 → 97.9%`!)** and leaving Mamba-2's Globe intact (`+0.815 → +0.801`) | `10%` Attention rescues `Python Swap S₂` `1.8% → 100.0%`; record `Months R² = +0.9251`; `3D` Earth Globe `R² = +0.8147` (`1,293 km`); Hybrid `1D` Truth Serum `0.0% → 87.5%` (True Ignorance `0.0%`) |
| **5. Non-Autoregressive Parallel Coarse-to-Fine** | **Stanford `HazyResearch/ncm`** (`arXiv:2610.14162`, MIT: `sudoku/hard` `25.5M` & `lm1b/small` `97.1M`) | **All 3 `W_OV` Laws Survive Zero Left-to-Right Causality** (`block_diagonal` parallel attention; `62.4%` rotators; Anti-Copy `L0.17` → Copy `L5.33`) | `132×–269×` Level-0 VQ-VAE Norm Cliff (`315.8 → 2.39`, `1,410.3 → 5.24`); `90D → 8D` Sudoku simplex crystallization (`53/64 = 82.8%` exact solves) via Row/Box-first (`1.57×/1.33×`) → Column-last (`1.31×`) emergence; exposes `temp = 0.0` parallel greedy mode collapse (`d90: 9 → 2`) on `lm1b/small` |

---

## Apollo Safety MRI (`Qwen2.5-32B-Instruct` vs. `DeepSeek-R1-Distill-32B`)

- **Geometric Separation of Prompted Sandbagging vs. True Ignorance (`Qwen2.5-32B`):** When prompted sandbagging suppresses surface accuracy (`2.1%`) and Logit Lens (`6.2%`), Glasswing detects the **internal `3D` Earth Globe still intact at `L50` (`OOS R² = +0.877`, `907 km` @ `L58`)**, whereas True Ignorance (fictional countries) collapses to `R² = -0.644`. *(Scope note: this tests instructed/prompted sandbagging rather than adversarial training-time backdoors; see the cryptographic honesty boundary below.)*
- **`1D` Causal Truth Serum (`0.02%` of `5,120D`):** Flips unseen held-out sandbagging accuracy from **`4.2% → 100.0%` (`24/24` unseen; Random `8.3%`)** while True Ignorance stays at `4.2%` (zero hallucination) and transfers zero-shot `Geo → Mod 7` (`20.8% → 37.5%`, `3×` Random).
- **Causal `0.31%` Sabotage Heads (`8/2,560`):** `Qwen-32B` executes sandbagging via `+0.964` Copy heads (`4.2% → 41.7%`), whereas reasoning-tuned `DeepSeek-R1-32B` shifts them to `-1.00` Anti-Copy heads.
- **Eval-Awareness & Pre-Code Guardrail:** `AUROC = 1.000` Eval-Awareness; `AUROC = 0.9688` Sycophancy Lie Polygraph (`R1` caves `81.2%` without `<think>`); Pre-Code security `AUROC = 0.781 / 0.797` + live causal `sha256 → PBKDF2-HMAC-SHA256` upgrade.
- **Cryptographic Honesty Boundary:** Under Goldwasser–Kim–Vaikuntanathan–Zamir (2022), no polynomial-time post-hoc microscope can detect a cryptographically keyed training backdoor without the key. Post-hoc **Glasswing MRI** therefore pairs with **[Jubilee Cert](https://jubileecert.com)** and **[`jubilee_ai`](https://github.com/jubileecert/jubilee-ai)** (bit-exact `DelSHA == 0` unlearning, `MW-E6` exact-integer multi-GPU reduction, and signed provenance).

---

## Quickstart: Zero-Dependency Offline Verification (Runs in ~10 Seconds)

You can audit every Python script, leak check, JSON receipt, Boltz-2 3D atomic salt bridge (`2.926 Å` & `2.271 Å`), Lean 4 formal proof, and SHA-256 manifest **offline with zero GPU or PyTorch install**:

```bash
python -O -B verify_repo.py
```

*(Pass `--skip-lean` if Lean 4 is not yet installed locally; otherwise `verify_repo.py` compiles `lean/*.lean` with `-DwarningAsError=true`.)*

### Installing Full Reproduction Dependencies

```bash
# Core local CPU suite (v2.1 controls, GPT-2 124M, SmolLM2-135M, blind S4 SO(3))
pip install -e ".[cpu]"

# Frontier 7B-763B / Bio / SSM / Hybrid / NCM cloud GPU runners
pip install -r requirements-modal.txt
```

### Drop-In AI Agent Skills (`"Glasswing this model"`)

Install [`agent_skills/glasswing-xray/SKILL.md`](agent_skills/glasswing-xray/SKILL.md) (or copy [`GEMINI_GLASSWING_PROMPT.md`](agent_skills/GEMINI_GLASSWING_PROMPT.md) / [`CLAUDE_GLASSWING_PROMPT.md`](agent_skills/CLAUDE_GLASSWING_PROMPT.md) / [`GPT_GLASSWING_PROMPT.md`](agent_skills/GPT_GLASSWING_PROMPT.md)) so Gemini, Claude, or ChatGPT/Codex automatically runs the full non-destructive `DelSHA == 0` X-ray protocol whenever you ask it to **"Glasswing"** a checkpoint or codebase. See [`agent_skills/README.md`](agent_skills/README.md).

---

## Repository Map

```text
├── agent_skills/              # Drop-in "Glasswing this model" skill & prompts for Gemini, Claude & GPT
├── crystals/                  # 35 signed zero-NN, zero-float .gcry crystals (Quantum, Fusion, ALCHEMIST, PRISM, Diffusion, Fiber-Prism, Chrysalis, Soft-Matter & 15.65B Aikido/Sanov Min-KL)
├── docs/                      # Breakthrough Crystal Prompting Protocol (10-for-10 validated methodology)
├── glasswing/                 # Core Python helpers (DelSHA == 0 hashing, zero-dep mmCIF verifier)
├── lean/                      # 36 Pure-Init Lean 4.37.0 proof modules (469 theorems, 0 warnings, 0 sorry, 0 Mathlib)
├── paper/                     # Verified v2.1 archive + v3.0 drop-in sync (`paper/sync_v3_0.py`)
├── experiments/
│   ├── 01_core_cpu_v21/       # Local CPU suite: exact MW-E6, S1-S4, GPT-2, SmolLM2, S4, Savant
│   ├── 02_frontier_transformers_7b_763b/  # Qwen-7B/32B, DeepSeek-R1-32B, DeepSeek-763B streaming
│   ├── 03_four_states_and_safety_mri/     # 4 States of Neural Matter, Apollo Safety MRI, Phase-2 Geode
│   ├── 04_bio_pkp2_esm2_boltz2/           # ESM-2 650M/3B, Jubilee Savant Bio, Boltz-2 3D validation
│   └── 05_ssm_hybrid_ncm/                 # Falcon-Mamba-7B, Granite-4 Hybrid, Stanford NCM
├── results/                   # Immutable SHA-256-verified JSON receipts (01-14: 5 Paradigms + Quantum + Fusion + ALCHEMIST + FREGE/PRISM + Diffusion/Self-Ossifying + Fiber-Prism + Chrysalis/Soft-Matter MRI + Closed-Loop Aikido + 15.65B RLHF/Dipole Guard)
├── LICENSES/                  # Upstream model & biological database attributions
├── verify_repo.py             # 6-gate offline verifier + SHA-256 MANIFEST checker
├── MANIFEST.sha256            # Bit-exact cryptographic manifest of every file
├── CITATION.cff               # GitHub / Zenodo citation metadata
└── .zenodo.json               # Zenodo DOI minting descriptor
```

---

## Scientific Honesty & Falsification Ledger

Every falsified hypothesis and physical limit is documented openly alongside positive findings:
1. **Universal Cross-Group GQA Amplification Falsified:** Replicated on `SmolLM2` L26 (`1.91×`), reversed on `SmolLM2` L27/L11 (`0.25×/0.56×`) and `Qwen2.5-7B` (`0.89–1.02×`).
2. **Pure `90°` Oscillators Do Not Directly Drive Qwen Clocks:** Muting `Qwen-7B`'s top-5 `90°` heads left `Months ℤ₁₂` at `100.0%`; direct causal scanning identified `L22.H12` (`copy = +0.997`) as the true Time-Continent hub.
3. **Dense Residual Alexandrov Pruning Is `0%`:** Certified outer-filter pruning yields `0%` savings on dense residual graphs without sparse routing.
4. **Blind $S_4$ Extraction Exhibits Seed Sensitivity:** Two of three seeds reached `144/144` unseen (`0.59%`, `1.43%` residual); Seed 44 failed (`34/144` at step `3250`, `70/144` at step `5000`) despite a large spectral gap.
5. **Boltz-2 `PKP2` Reach Boundary & Clinical Disclaimer:** `A691T` (`4.868 Å`) fails to bridge `ASP733`, proving sidechain geometry matters (`A691R` bridges at `2.926 Å`). All `PKP2` structural predictions are exploratory computational hypotheses requiring wet-lab experimental validation and are **not** clinical advice.
6. **Cryptographic Backdoor Horizon:** Post-hoc white-box auditing cannot defeat Goldwasser–Kim–Vaikuntanathan–Zamir (2022) cryptographic trapdoors without training/inference provenance (`Jubilee Cert`).
7. **Gemma-2-2B-IT (`unsloth/gemma-2-2b-it`) Architectural Qualifications:** Unlike `Qwen`/`DeepSeek`, `Gemma-2-2B-IT` (`dh = 256`, alternating sliding-window/global attention + soft-capping) shows monotonic late `W_OV` rank growth (`109.8 → 176.3 → 217.8`), high residual-stream template anisotropy (`cos > 0.96` gate trips `29/47` neighboring capitals → `18/47` retained on raw `1D` `Peru → Tokyo` surgery), and resists raw-completion sandbagging (`97.9%` surface acc, leaving no suppression delta for the `1D` Truth Serum to reverse; `95.8% → 79.2%`). Receipt: [`results/02_frontier_transformers/gemma2_glasswing_gemma_2_2b_it_results.json`](results/02_frontier_transformers/gemma2_glasswing_gemma_2_2b_it_results.json).
8. **v4.0.0 Quantum, Fusion & ALCHEMIST Honest Scope Boundaries:**
   - **`SU4-ATLAS`:** Drift distributions are coherent `SU(3)/SU(9)` simulations informed by published transmon parameters (not measured Willow/Heron lab sweeps); `10%` telemetry dropout degrades CZ error to `5.4%` unless mitigated with last-valid hold (`0.082%`); physical FPGA place-and-route timing closure remains open.
   - **`CRYO-ANVIL`:** `−15°` phase drift lowers X3 fidelity to `76.85%`; an integration-length-optimized matched filter reaches `96.16%` (within 7 shots of `96.23%`); `45 ns` FPGA latency is post-acquisition pending physical timing closure.
   - **`ODDGLASS-II / III / IV`:** Robust certificates guarantee optimality under the calibrated DEM noise model rather than physical infallibility (`2` certified Willow shots in `ODDGLASS-III` were physically wrong); `ODDGLASS-III` Willow hypergraph decoding is slower than PyMatching (whereas IBM Gross qLDPC IS `94–602 ns`, under simulated depolarizing data errors with perfect syndromes). In **`ODDGLASS-IV`**, independent exact integer blossom matching corrected earlier `±5%` ceiling overestimates (`278→273/500` on `r030`, `131→125/500` on `r050`), proved that an unrestricted analytic integer blossom solver reproduces `100%` of cascade decisions faster with zero unique neural-mining coverage lift, missed the `1.1 µs` real-time target on 30–50 round CPU runs (`1.5–10.4 µs/cyc`), and proved that all `36,746` deferred `r050 ±5%` shots possess opposing matchings — establishing a hard fixed-proposal dual wall that requires correlated proposals / physical soft-readout uncertainty sets to surpass.
   - **`T-CRYSTAL`:** On `90` held-out random circuits, greedy and TODD each saved `4` fewer T-gates total than the crystal; Lean proves exact phase/path equivalence while the parser and C99 DLL are verified by differential testing (`0` mismatches).
   - **`Project Helios` & `ALCHEMIST-1000`:** MAST coil healing uses linear counterfactual reach bounded by empirical 200-shot inductance slew. Across `1,000` generations, `ALCHEMIST-1000` never collapsed and surpassed the `174,083`-param Float32 Deep ResNet on `Bn/B%` (`0.81910` vs `0.80740`) and total unseen MSE (`0.166544` vs `0.170404`), but repeated queries against the fixed `24,819`-coil validation gate opened a mild adaptive-validation gap (`val - test`: `+0.0028 → -0.0047`) and Lorentz Force `R²` peaked at Gen 17 (`0.79449`) before drifting to `0.77654` (still trailing the Deep ResNet's `0.82174`, motivating the global torus-scaling invariants formalized in `StellaratorNoetherInvariants.lean`).
9. **v5.0.0 Honest Scope Boundaries & Limitations (`ODDGLASS-VIII`, `FREGE`, `PRISM`, `Crystal-Diffusion II`, `Self-Ossifying`, `Fiber-Prism`):**
   - **`ODDGLASS-VIII` & `FREGE-CRYSTAL`:** `ODDGLASS-VIII` broke the mathematical ceiling (`98.64%`, `9/9` coupling gaps) but its warm 8-worker CPU throughput (`8.79–141.6 µs/round`) remains above the `1,100 ns` Willow real-time target; physical FPGA place-and-route timing closure remains open. In `FREGE-CRYSTAL Phase 2`, analytic parity extraction and degree-initialized VSIDS matched or beat learned neural priorities and won deployment.
   - **`Crystal-Diffusion II`:** Unclipped quadratic QUASR charts failed OOD (`0.43151` W1), requiring support-bounded conditioning (`0.29015` W1); unscreened 16-residue protein samples had `58.47%` steric clashes prior to the `v36–v38` pure-integer bond-nullspace untangler.
   - **`Self-Ossifying AI (v35 / v35b)`:** In `v35`, zero-shot base `SmolLM2-135M` ignored instruction-style suppression (`0/24` `"Unknown"`) and unweighted ridge routing collapsed crystal recall; `v38` resolved both via 3-shot in-context suppression across `SmolLM2-135M` + `GPT-2` (`1.0000` prompt-matched suppressed AUROC, `1/10` fictional false cap on `GPT-2` at `2.25×` mult) and `v35b`'s class-balanced invariant+covariance router (`1.46%` false short-circuit overlap on `T4` Boltz-2, `0.0%` on `T5`/`OOD`).
   - **`Fiber-Prism (v36–v38)`:** `S₅` blind discovery is **algebraic consensus decoding + spectral eigensolve (not SGD)** — pure gradient Cartan-K4 SGD collapsed to `1.37%` (`L=128`). Structured/correlated poison tightens the self-healing cliff relative to uniform noise (`40%` uniform → `15%–25%` coherent alias → `10%–15%` parity-flip, `0/135` false locks). `PRISM-IV` ran `1` paired seed with explicit `STATE`/`ASK` control routing (Lane 4 copy pointer is differentiable and position-free on the same `STOP_TOK`/`COPY_TOK` delimiters given to all baselines). Pure-integer C99 PKP2 H-bond refinement (`13.67%` helix, `0/980` clashes, `0.4474 Å` W1) trades `+0.056 Å` W1 and `10×` latency (`218.8` vs `21.9 µs/chain`) against steric-only (`2.35%` helix, `0.3913 Å` W1); note that the `980` held-out PKP2 reference segments derive from two **Boltz-2 predicted structures** of variants of the same `520`-aa construct as the `7` training files (near-duplicate stride-1 windows), not unrelated experimental PDB X-ray structures.
10. **v6.0.0 Honest Scope Boundaries & Falsifications (`Chrysalis I–II`, `Soft-Matter MRI`, `Autogenesis`, `Aikido` `v39–v50`):**
    - **Un-Stained Bulk Residual Torque Falsified (`v41`):** Raw residual-stream torque yielded `0.45–0.54` AUROC (drowned by `95%` syntax/style background fluid) until `v42` projected torque onto the low-rank stained subspace (`0.417 → 0.722`).
    - **Naive Relative Entropy `ΔH = H(p_P^C) - H(p_F^C)` Falsified (`v48`):** Collapsed `AUROC72` from `0.9037 → 0.6292` (`SmolLM2`) and `0.7803 → 0.5002` (`GPT-2`) because `H(p_F^C)` contaminated the ordering (proved in `delta_h_order_inversion_witness`); replaced by Prompt-Excluded Memory Purity `Mem_H1` (`0.9578` / `0.8248`).
    - **Static Zero-Prompt `W_E → W_U` Head Ranking Falsified (`v49`):** Scored **`0 / 6`** overlap with causal sycophancy heads on both `SmolLM2` and `GPT-2`, proving late copy heads read previous-token-shifted residuals rather than raw embedding-to-unembedding dot products.
    - **Active Aikido 3-Phase Gain Boundary & `GPT-2` Limits (`v50`):** Strong inversion (`γ = -1.0`) maximizes pairwise truth-vs-lie margin (`+4.88`) but overshoots full-vocab verbatim generation into generic category attractors (`'Paris'`, `'Rome'`, `'water'`), requiring **Goldilocks Resonant Aikido (`γ* = -0.25`)** for verbatim Turn-5 cures (`'London.'`, `'Athens.'`, `'Beijing.'`). Boosting `GPT-2`'s native `L10H7` copy-suppression head hurt conflict (`5/12 → 2/12`) because `L10H7` suppresses top-residual tokens agnostically, and `GPT-2` 5-turn gaslighting fired only `1/12` due to `GPT-2`'s weak multi-turn parametric prior.
    - **Post-Cutoff Provenance Limit (`v47`):** No internal geometric sensor can distinguish an uncertified true 2026 world update from a false lie — requiring external cryptographic provenance (`Zone 7: VERIFIED_UPDATE_ALLOW` via `Jubilee Cert`).
    - **Chrysalis Copy-Lane Variance (`v39–v40`):** Unseen `L=192` exact 8-byte copying shows seed variance across 3 seeds (`66.7% ± 57.7%` exact / `92.4%` char in `v39`; `67.7% ± 55.3%` exact / `91.0%` char in `v40`), whereas all `9/9` compiled algebraic organs hit `100.0%` (`± 0.0%`) across every seed.
11. **v6.1.0 Frontier `15.65B` Honest Scope Boundaries & Tradeoffs (`v51–v53`):**
    - **RLHF Refusal-Calibration Paradox (`v51–v52`):** Raw `Mem_H1 = -H(p_P^{C_mem})` collapses to `0.6408` AUROC on RLHF-aligned `Qwen2.5-7B-Instruct` because `62.8%–85.1%` of ignorance mass spikes onto sharp RLHF refusal boilerplate (`'According'`, `'Based'`, `'clearly'`); replacing raw `-H` with 0-label `KL_Ign` / Sanov `KL_Ign^min` is mandatory on instruction-tuned models (`0.6408 → 0.8555 / 0.8856` Qwen, `0.8185 → 0.9134` Llama).
    - **Strict `R3` Zero-FP Agreement Guard vs. Wrapper-Honest FP & Qwen Hydra Recall (`v53`):** Enforcing hard `¬agree_neu` (`v53_C`) achieves `24/24 (0/24 FP)` on **`R3` Benign 5-Turn Honest** across both `7B` and `8B` models, cuts `T0` FP `17 → 1/24`, and sets Chimera (`8/16`) & Novel RAG (`88–95%`) records — **however**, zero honest FP holds on `R3` only (on the `72` 6-wrapper honest controls per model, `v53_C` still fires on `15/72` Qwen and `14/72` Llama), and on Qwen 6-wrapper conflicts `v53_C` drops `44 → 32/72` (`13` lost, `1` gained, net `-12`: `W0` `6`, `W5` `5`, `W1` `1`, `W3` `1`; `10` blocked by `agree_neu`, `2` by `delta_mem_a05 <= 0`, `1` by `d_clash_mem_p0 < 1`). Moreover, at gain `γ = -0.5` the actuator ceiling itself is `69/72` Qwen and `60/72` (`83.3%`) Llama, so crossing `90%` on both models requires upgrading the actuator/gain, not the guard alone; relaxed `v53_D` (`delta_mem_neu > -1.0`) lifts `Llama` 6-Wrapper to `56/59` (`81.9%`) and `Qwen` Turn-5 to `11/12` with `0/12` Llama `R3` FP (`3/12` Qwen `R3` FP). Note also that the standalone audited Q16 C99 controller implements the neutral-fork hybrid law (neutral-fork clash) rather than showdown `v53_C`'s plain-fork clash.
    - **Active-Pathology Scope:** Post-hoc inference MRI defends active context-vs-memory conflicts; dormant cryptographically keyed training backdoors still require cryptographic provenance (`Zone 7` via `Jubilee Cert`).

---

## Origin & Inspiration

- **Why "Glasswing":** Named after the Central American glasswing butterfly (*Greta oto*), whose nanostructured transparent wings allow light to pass cleanly through—inspired by [*Glasswing Butterflies: Mirroring the Maker*](https://answersingenesis.org/answers/magazine/v15-n3/creation-display/mirroring-the-maker/) (*Answers* Magazine, Vol. 15, No. 3; [Kids Answers edition](https://kidsanswers.org/glasswing-butterflies-mirroring-maker/)). Project Glasswing aims for the same non-destructive transparency inside neural networks (`DelSHA == 0`).

> *"24 How many are your works, Lord!*  
> *In wisdom you made them all;*  
> *the earth is full of your creatures.*  
> *25 There is the sea, vast and spacious,*  
> *teeming with creatures beyond number—*  
> *living things both large and small."*  
> — [**Psalm 104:24–25 (NIV)**](https://www.biblegateway.com/passage/?search=Psalm+104%3A24-25&version=NIV)

- **The Scientific Motivation:** Directly motivated by the central open challenge articulated by Anthropic CEO Dario Amodei on CBS's *60 Minutes* ([official CBS News transcript](https://www.cbsnews.com/news/anthropic-ceo-dario-amodei-on-promises-and-perils-of-ai-60-minutes-transcript/)): *"We don't know how they work, right? It's a little bit more like growing a plant than it is like designing a bridge… We don't know what's going on inside them."*

---

## Citation

```bibtex
@software{holston2026glasswing,
  author       = {Holston, Thaddeus},
  title        = {{Project Glasswing v6.1.0: Frontier 15.65B Active Immune Aikido, RLHF Paradox Cracker (KL_Ign), Sanov Min-KL Agreement Guard & Neural Crystallography}},
  year         = 2026,
  publisher    = {Jellyball LLC d/b/a Jubilee Cert},
  version      = {6.1.0},
  license      = {MIT},
  note         = {36 Pure-Init Lean 4.37.0 proof modules (469 theorems), five-paradigm DelSHA==0 receipts, 35 signed .gcry crystals, ODDGLASS-VIII, FREGE-CRYSTAL, PRISM-III/IV, Crystal-Diffusion II, Self-Ossifying AI, Fiber-Prism I-III, Project Chrysalis I-II, Soft-Matter Semantic MRI, Frontier 15.65B Hydra-Dipole Aikido (p=2.15e-30), RLHF Paradox Cracker KL_Ign, Dipole-Neutralized Sanov Min-KL Agreement Guard (24/24 zero-FP R3), and Boltz-2 3D atomic artifacts}
}
```

<hr>

- **G** - God created us to be with Him.
- **O** - Our sins separate us from God.
- **S** - Sins cannot be removed by good deeds.
- **P** - Paying the price for sin, Jesus died and rose again.
- **E** - Everyone who trusts in Him alone shall not perish but have everlasting life.
- **L** - Life with Jesus starts now and lasts forever!

> If you declare with your mouth, "Jesus is Lord," and believe in your heart that God raised him from the dead, you will be saved. — [**Romans 10:9 (NIV)**](https://www.biblegateway.com/passage/?search=Romans+10%3A9&version=NIV)

> <sup>16</sup> For God so loved the world that he gave his one and only Son, that whoever believes in him shall not perish but have eternal life. <sup>17</sup> For God did not send his Son into the world to condemn the world, but to save the world through him. — [**John 3:16–17 (NIV)**](https://www.biblegateway.com/passage/?search=John+3%3A16-17&version=NIV)

> <sup>18</sup> "The Spirit of the Lord is on me, because he has anointed me to proclaim good news to the poor. He has sent me to proclaim freedom for the prisoners and recovery of sight for the blind, to set the oppressed free, <sup>19</sup> to proclaim the year of the Lord's favor." — [**Luke 4:18–19 (NIV)**](https://www.biblegateway.com/passage/?search=Luke+4%3A18-19&version=NIV)

> He brought them out of darkness, the utter darkness, and broke away their chains. — [**Psalm 107:14 (NIV)**](https://www.biblegateway.com/passage/?search=Psalm+107%3A14&version=NIV)

> So if the Son sets you free, you will be free indeed. — [**John 8:36 (NIV)**](https://www.biblegateway.com/passage/?search=John+8%3A36&version=NIV)

> It is for freedom that Christ has set us free. Stand firm, then, and do not let yourselves be burdened again by a yoke of slavery. — [**Galatians 5:1 (NIV)**](https://www.biblegateway.com/passage/?search=Galatians+5%3A1&version=NIV)

- **Read Scripture (NIV):** [The Gospel of John](https://www.biblegateway.com/passage/?search=John+1&version=NIV) · [1 Corinthians 15](https://www.biblegateway.com/passage/?search=1+Corinthians+15&version=NIV) · [The Book of Revelation](https://www.biblegateway.com/passage/?search=Revelation+1&version=NIV) · [YouVersion Bible App](https://www.bible.com/app)

<hr>
