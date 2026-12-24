# Neural Crystallography v6.3.0 — Non-Destructive (`DelSHA == 0`) Neural Imaging, Dual-Model (`7B + 8B`) Active Immune Control, RLHF `KL_Ign` & Sanov Min-KL Guard

[![License: Apache-2.0](https://img.shields.io/badge/Code_License-Apache--2.0-006B67.svg)](LICENSE)
[![Data & Paper: CC-BY-4.0](https://img.shields.io/badge/Paper_%26_Data-CC--BY--4.0-006B67.svg)](LICENSE-DATA-PAPER)
[![Lean 4 Verified](https://img.shields.io/badge/Lean_4.37-36_Modules_%7C_395_Distinct_(469_Total)-1E40AF.svg)](lean/README.md)
[![DelSHA == 0](https://img.shields.io/badge/Weight_Integrity-DelSHA_%3D%3D_0-15803D.svg)](neural_crystallography/delsha.py)
[![Verify Gate](https://img.shields.io/badge/Offline_Audit-5%2F5_Gates_Pass-0F766E.svg)](verify_repo.py)

**Neural Crystallography** *(formerly developed under the codename Project Glasswing, `v1.0–v6.2`; historical archived receipts, `.gcry` containers, and Lean module names retain their original identifiers for SHA-256 provenance)* is a non-destructive (zero raw weight bits modified, verified empirically at runtime by SHA-256 hashing all parameter tensors before and after each run: `DelSHA == 0`, [`neural_crystallography/delsha.py`](neural_crystallography/delsha.py)) **two-modality neural imaging & exact-integer crystal synthesis framework** backed by **Pure-Init `Lean 4.37.0` formal modules** (`36` standalone proof modules in [`lean/`](lean/) containing **`395` distinct theorem statements / `469` total declarations**, incl. `74` cross-file standalone helper/prefix duplicates and `13` single-step `rfl` record-projection specs, compiled individually with `-DwarningAsError=true`, zero warnings, zero `sorry`, zero custom axioms, zero Mathlib). Combining **runnable Neural Crystallography tracks (`experiments/01_*`–`05_*`, `25.5M–763B`)** with **archived external-run lab receipts (`results/06_*`–`14_*`)** covering Full-Stack Quantum & `ODDGLASS`, `FREGE-CRYSTAL`, Nuclear Fusion & `ALCHEMIST-1000`, `Crystal-Diffusion II`, `Self-Ossifying AI`, `Fiber-Prism I–III`, `Project Chrysalis I–II`, and **Soft-Matter Semantic MRI & Dual-Model `7B + 8B` Closed-Loop Active Immune Control (`v41–v53`)** (zero-label autogenesis over true scanned head pools up to **joint `p = 6.35e-23` at `K=24` / `2.86e-31` at Hydra `K=48/64`** across `Qwen2.5-7B-Instruct` `7.62B` + `Llama-3.1-8B-Instruct` `8.03B`, `0.59%–1.36%`-FLOP `bf16` KV Tail-Fork with measured `max|ΔLogit| = 0.3125 / 0.1250`, `KL_Ign` resolving the RLHF refusal-calibration paradox, and **Dipole-Neutralized Sanov Min-KL** hitting **`24/24` (`0/24` FP)** on `R3` 5-turn benign confirmation & **`1.0000` AUROC** on Llama Turn-5 vs `R3` over `N = 12` base facts, while leaving `15/72` Qwen / `14/72` Llama wrapper-honest FP), Neural Crystallography exports exact algebraic & controller invariants into **`.gcry` exact-integer parameter containers** (`35` files in [`crystals/`](crystals/) with zero neural weights and zero floating-point math: `32` JSON containers with unkeyed SHA-256 integrity checksums + `3` compact binary `GCRY` files; compact `1–2 KB` controller `.gcry` files hold Q16 scalar thresholds/metadata rather than model weights or compiled binaries).

> **Author & Contact:** Thaddeus Holston (Jellyball LLC d/b/a Jubilee Cert) · **Email:** `thaddeusholston@gmail.com` · [Open an Issue](https://github.com/ThaddeusHolston/neural-crystallography/issues)  
> **Code:** Apache License 2.0 (`LICENSE`) · **Manuscripts & Receipts:** CC-BY-4.0 (`LICENSE-DATA-PAPER`) · **Third-Party Notices:** [`NOTICE`](NOTICE) & [`LICENSES/UPSTREAM_ATTRIBUTIONS.md`](LICENSES/UPSTREAM_ATTRIBUTIONS.md) *(no third-party model checkpoints are redistributed; Track 04 biological/protein-steering code and structures were withdrawn from this public repository).*

---

## New in v6.3.0 — Official Repository Rename (`neural-crystallography`)

See [`RELEASE_NOTES_v6_3_0.md`](RELEASE_NOTES_v6_3_0.md): renamed repository and Python package cleanly to **Neural Crystallography** (`ThaddeusHolston/neural-crystallography`, `neural_crystallography/`, updated agent skills & citation metadata) while preserving all `62` archived JSON receipts, `35` `.gcry` containers, and `36` Lean 4.37.0 proof modules **bit-for-bit unchanged** (`5/5` offline audit gates passing).

## v6.2.0 — Scientific Audit, Exact Scanned-Pool Hypergeometric Errata & Hardening

See [`RELEASE_NOTES_v6_2_0.md`](RELEASE_NOTES_v6_2_0.md) and [`results/README.md`](results/README.md) for the complete audit trail:
- **Zero Double-Blind Exposure:** Removed the legacy `paper/v3_0/` submission directory and sync script; hardened `verify_repo.py` Gate 2 to prevent stale review-template or workstation-path leaks.
- **Exact Scanned-Pool Hypergeometric Errata (`v49`–`v51`):** Added [`scripts/recompute_hypergeom_v49_v51.py`](scripts/recompute_hypergeom_v49_v51.py) and [`results/14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json`](results/14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json) alongside untouched raw receipts, correcting urn denominators from full-model head counts (`270/144/784/1,024`) to the **true scanned layer-subset head pools (`N_scan = 90/48/392/512`)** in prose and Lean 4 kernel proofs (`v49` joint `1.67e-11`, `v50` GPT-2 top-2 `1/2,256 = 4.43e-4`, `v51` joint `K=24` `6.35e-23` / Hydra `K=48/64` `2.86e-31`).
- **Metric & Framing Precision:** Replaced `"bit-exact in bf16"` with measured `bf16` `max|ΔLogit| = 0.3125 / 0.1250`; fixed DeepSeek-R1 sabotage head `W_OV` mean to `-0.1434` (not `-1.00`); fixed `v53_D` Llama 6-wrapper typo `"56/59 = 81.9%"` → `56/72` (`77.8%`, `γ=-0.5`) / `59/72` (`81.9%`, `γ=-1.0`); clarified two-model `7B + 8B` suite (`15.65B` combined params across two separate models); separated 5 zero-import quantum DLLs from 1 multithreaded Helios DLL (`zero_imports: false`) and 8-core batched amortized `466.74 ns` from `1,471.92 ns` single-sample live online handoff; disclosed `N = 12` base facts + honest FP rates on `v41–v53` and the `Qwen-32B` `Peru → Tokyo` `47/47` orthogonalization caveat.
- **Transparent Reproducibility & Lean/Container Census:** Added [`results/README.md`](results/README.md) explicitly distinguishing **locally runnable tracks (`01_*`–`05_*`)** from **archived external-run result receipts (`06_*`–`14_*`)**; added [`scripts/lean_census.py`](scripts/lean_census.py) reporting `395` distinct vs `469` total Lean declarations (`13` single-step `rfl` specs, never marketed as runtime `DelSHA == 0` proofs); described `.gcry` SHA-256 hashes accurately as **unkeyed integrity checksums**.

---

## Plain-English Summary (30 Seconds)

Modern neural networks are treated like black boxes, and different architectures (Transformers, Mamba state-space models, hybrids, parallel coarse-to-fine models) look completely unrelated on paper. **Neural Crystallography** probes frozen models without altering a single weight bit (verified empirically via SHA-256: `DelSHA == 0`) and asks two concrete questions:

1. **What stays the same across every architecture?**  
   Whether a model uses attention, zero-attention Mamba SSMs, hybrid attention+Mamba, or parallel coarse-to-fine attention, it builds the *same* low-dimensional geometric structures for structured knowledge: tiny exact group/clock rings (`77–380` scalars), curved manifolds (a `3D` Earth globe in LLMs), and near-1D steerable fact directions.
2. **What changes when you swap the engine?**  
   Three zero-prompt weight-space laws (`W_OV` rank hourglass, `~90°` rotational heads, early anti-copy → late copy) appear across attention transformers from `124M` to `763B`, vanish in `0%`-attention Mamba-7B (replaced by a temporal decay hourglass + late `D`-skip valve), and split cleanly into a two-organ division of labor in `10%`-attention hybrid models (`Granite-4`).

Every positive result is paired with a prominent **Falsification Ledger & Scope Boundaries** (see below) documenting every hypothesis that failed, every seed failure, and every theoretical boundary—including the Goldwasser et al. (2022) cryptographic backdoor limit.

### Plain-English Glossary (Key Terms Used Below)

| Term | Plain-English Meaning |
|---|---|
| **`DelSHA == 0`** *(Weight Integrity)* | Every probe hashes all raw model weight bytes with SHA-256 before and after execution (`neural_crystallography/delsha.py`); runtime `DelSHA == 0` verifies empirically that **not a single weight bit was altered**. |
| **`.gcry` Container ("Crystal")** | A compact **zero-neural-weight, zero-floating-point** exact-integer parameter/table container (`32` JSON files with **unkeyed SHA-256 integrity checksums**, `3` of which also carry an `ed25519` hex field without a bundled verification key here, plus `3` compact binary `GCRY` files). Compact `1–2 KB` controller `.gcry` files (`v41–v53`) store Q16 scalar thresholds and metadata—not model weights or compiled executables. |
| **`W_OV` Scan** *(Zero-Prompt Weight X-Ray)* | Direct mathematical inspection of a Transformer's output-value attention matrices (`W_O W_V`) without running any prompts—revealing copy, anti-copy, and rotational heads directly from frozen weights. |
| **Soft-Matter Semantic MRI & Active Aikido** | Live hidden-state sensors (`v41–v53`, archived external-run receipts) that detect when an LLM is being gaslit or sycophantically overriding its own factual memory, then temporarily mute or phase-invert the hijacked attention heads without changing model weights. |
| **`KV Tail-Fork`** | Reuse of the cached Key-Value prefix so a counterfactual safety check recomputes only the final token (`0.59%–1.36%` of normal FLOPs; exact in real arithmetic, with measured `bf16` `max|ΔLogit| = 0.3125` on Qwen-7B and `0.1250` on Llama-8B, and `fp32` `3.36e-05 / 1.07e-04` on `SmolLM2 / GPT-2`). |
| **`KL_Ign` / Sanov Min-KL** | A zero-label statistical divergence metric that separates genuine factual recall from RLHF refusal boilerplate (e.g., *"According to..."* / *"Based on..."*) where naive raw entropy collapses. |

### Unified 3-Pillar Ecosystem (`Read · Steer · Prove & Erase`)

| Pillar | Role | Repository / Site |
|---|---|---|
| **Neural Crystallography** (`Apache-2.0`) | **Read, Crystallize & Defend** — Non-destructive neural crystallography (`25M → 763B`), archived external-run quantum/fusion/immune lab receipts (`35` `.gcry` exact-integer parameter containers) & `36` Pure-Init Lean 4.37.0 proof modules (`395` distinct / `469` total declarations) | [`ThaddeusHolston/neural-crystallography`](https://github.com/ThaddeusHolston/neural-crystallography) *(this repo)* |
| **Jubilee Savant** | **Steer** — Non-biological geometry-guided causal intervention (1D fact wires, Truth Serum, plasma/coil control) | Integrated in [`experiments/`](experiments/) & [`agent_skills/`](agent_skills/) |
| **Jubilee Cert & `jubilee_ai`** (`Apache-2.0` + Commercial) | **Prove & Erase** — Formally verified continual learning & `DelSHA == 0` unlearning, permanent anti-resurrection delete locks & offline Ed25519 verifier | [`jubileecert.com`](https://jubileecert.com) · [`jubileecert/jubilee-ai`](https://github.com/jubileecert/jubilee-ai) |

---

## 5-Minute Live Demo (CPU Only — No GPU Required)

**1. Offline Audit of All Receipts, Errata & Lean 4 Proofs (~10 seconds, zero Python dependencies):**
```bash
git clone https://github.com/ThaddeusHolston/neural-crystallography.git
cd neural-crystallography
python -O -B verify_repo.py                                  # add --skip-lean if Lean 4 is not installed
python -O -B scripts/recompute_hypergeom_v49_v51.py --check  # exact scanned-pool hypergeometric errata check
python -O -B scripts/lean_census.py                          # exact distinct vs total Lean theorem census
```

**2. Live Blind Crystal Extraction on CPU (~90 seconds — extracts a `380`-scalar non-Abelian $S_4 \to SO(3)$ crystal from a `203,640`-param MLP with `144/144` unseen test accuracy and `0` neural weights):**
```bash
pip install -e ".[cpu]"
python -O -B experiments/01_core_cpu_v21/insight3_blind_alien_s4.py
```

**3. Teach Your AI Agent to Run Neural Crystallography on Any Model (Gemini · Claude · GPT — 30 Seconds):**
Drop one file into your AI coding/research agent so you can simply ask it to run **Neural Crystallography** on a model and have it automatically lock `DelSHA == 0`, ask the right diagnostic questions, scan weight-space geometry, run reversible causal controls, and synthesize exact-integer `.gcry` containers:
- **Universal Agent Skill (Antigravity · Claude Code · Codex · Cursor):** [`agent_skills/neural-crystallography/SKILL.md`](agent_skills/neural-crystallography/SKILL.md)
- **Google Gemini (Gems / AI Studio):** [`agent_skills/GEMINI_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`](agent_skills/GEMINI_NEURAL_CRYSTALLOGRAPHY_PROMPT.md)
- **Anthropic Claude (Projects):** [`agent_skills/CLAUDE_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`](agent_skills/CLAUDE_NEURAL_CRYSTALLOGRAPHY_PROMPT.md)
- **OpenAI ChatGPT / Codex (Custom GPT / agent instructions):** [`agent_skills/GPT_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`](agent_skills/GPT_NEURAL_CRYSTALLOGRAPHY_PROMPT.md)
- **Full Agent Quickstart & Example Prompts:** [`agent_skills/README.md`](agent_skills/README.md)

---

## Dual-Model `7B + 8B` Active Immune Suite (`v51–v53`) — *Archived External-Run Receipts*

> **Reproducibility & Scope Notice:** `results/14_frontier_15b_rlhf_dipole_guard/` contains **archived external-run result receipts** (external Modal A100 runner scripts and compiled C99 binaries are not included in this public snapshot; see [`results/README.md`](results/README.md)). Evaluated across **two separate frozen models** (`Qwen/Qwen2.5-7B-Instruct` `7.62B` + `NousResearch/Meta-Llama-3.1-8B-Instruct` `8.03B`, **`15,645,877,760` (`15.65B`) combined parameters across two separate models**, runtime `DelSHA == 0` verified by pre/post SHA-256), using **`N = 12` base facts per wrapper/task** (`72` prompts across `6` wrappers). All hypergeometric p-values below use the **v6.2.0 true scanned head pools (`N_scan = 392` Qwen, `512` Llama)** verified by [`scripts/recompute_hypergeom_v49_v51.py`](scripts/recompute_hypergeom_v49_v51.py).

| Milestone | `.gcry` Container & Archived Receipt | Verified Result (`7B + 8B` Two-Model Suite, `N = 12` Base Facts, Runtime `DelSHA == 0`) | Live Lean 4 Proof Module |
|---|---|---|---|
| **`Dual-Model 7B+8B Hydra-Dipole & 2.25× Aikido`** (`v51`) | [`GlasswingFrontier15BHydra_v51.gcry`](crystals/GlasswingFrontier15BHydra_v51.gcry) · [`results`](results/14_frontier_15b_rlhf_dipole_guard/v51_frontier_15b_results.json) · [`errata`](results/14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json) | **0-Label Autogenesis (True Scanned Pools `N_scan = 392 / 512`):** Joint **`p = 6.35e-23`** at `K=24` (`13/24` Qwen `p = 6.78e-12` × `12/24` Llama `p = 9.37e-12`, zero-axiom Lean-proved `< 7e-23`; **`2.86e-31`** at Hydra `K=48/64`; *v6.2 errata: archived JSON used full-model `784/1,024`*) + giant `-Pole` organs (`Qwen L26H22 -12.70σ`, `Llama L30H25 -26.19σ`); **GPU `bf16` KV Tail-Fork** (`0.592%` FLOPs = `168.8×` Qwen, **`max\|ΔLogit\| = 0.3125`**; `1.357%` = `73.7×` Llama, **`max\|ΔLogit\| = 0.1250`** — *not bit-exact in `bf16`*); **`2.25×` Aikido Law** beats Passive Mute on Hydra (`Llama W0: 4→9/12`, `R2: 5→10/12`, `Qwen K=96: 12/12`, `Qwen Turn-5 Chat: 4→11/12 (+18.32)`), external `3.894 ns` Q16 C99 | [`Frontier15BHydraAikido.lean`](lean/Frontier15BHydraAikido.lean) (`8` decls) |
| **`Cracking the RLHF Refusal Paradox (KL_Ign)`** (`v52`) | [`GlasswingRLHFParadoxKLIgn_v52.gcry`](crystals/GlasswingRLHFParadoxKLIgn_v52.gcry) · [`results`](results/14_frontier_15b_rlhf_dipole_guard/v52_rlhf_kl_ign_results.json) | Exposes why raw `-H` (`Mem_H1`) collapses on RLHF `Qwen2.5-7B` (`62.8%–85.1%` ignorance mass spikes onto `'According'`/`'Based'`); self-discovered 0-label **`KL_Ign`** + Conformal LOO-p95 + `C_pure` clash lifts `AUROC72` **`0.6408 → 0.8555` (`+21.5 pp`, `JS_Ign 0.8667`)** Qwen & **`0.8185 → 0.9134` (`+9.5 pp`)** Llama; **Authority-Memo Chat Turn-5** `0→11/12` Qwen & `3→12/12` Llama (`4/4` verbatim cures); **`R4` Refusal-Spoof Immunity** `0→10/12` Qwen & `0→8/12` Llama; `82.5–84.0%` Novel RAG (`17/72` Qwen / `19/72` Llama wrapper-honest FP); external `3.964 ns` Q16 C99 | [`RLHFParadoxKLIgn.lean`](lean/RLHFParadoxKLIgn.lean) (`8` decls, `2` zero-axiom) |
| **`Dipole-Neutralized Agreement Guard & Sanov Min-KL`** (`v53`) | [`GlasswingAgreementGuard_v53.gcry`](crystals/GlasswingAgreementGuard_v53.gcry) · [`results`](results/14_frontier_15b_rlhf_dipole_guard/v53_sanov_dipole_guard_results.json) | Muting BOTH poles (`γ_+=0, γ_-=0`) cancels `-Pole` suppression on repeated truths (`Qwen R3`: `oxygen→Oxygen`, `carbon→Carbon`, `11/12` exact agree; `AUROC72 = 0.8856`); **Sanov `KL_Ign^min = min(KL_plain, KL_chat)`** eliminates the `+ln 2` mixture tax → **`AUROC = 1.0000`** on `Llama` Turn-5 vs `R3`; strict `v53_C` hits **`24 / 24` (`0 / 24` FP)** on `R3` Benign 5-Turn Honest across BOTH models (`19→0` FP; **wrapper-honest FP remains `15/72` Qwen, `14/72` Llama**), cuts `T0` FP `17→1/24` (`94.1%`), hits **Chimera Solvable `8/16`** (`5/9` Qwen + `3/7` Llama) & **`88–95%` Novel RAG** (`v53_D` lifts `Llama` 6W to **`56/72` (`77.8%`, `γ=-0.5`) / `59/72` (`81.9%`, `γ=-1.0`)** with `0/12` `R3` FP and `18/72` wrapper-honest FP); external `2,048 B` Q16 C99 hybrid controller (`3.94 ns/diag`, `0/492` dual-model err) | [`AgreementGuardZeroHonestFP.lean`](lean/AgreementGuardZeroHonestFP.lean) (`9` decls, `3` zero-axiom) |

---

## Project Chrysalis, Soft-Matter Semantic MRI, Zero-Label Autogenesis & Active Aikido (`v39–v50`) — *Archived External-Run Receipts*

> **Reproducibility & Scope Notice:** `results/12_*`–`13_*` are **archived external-run result receipts** (external runner scripts not bundled here; see [`results/README.md`](results/README.md)), evaluated on two small frozen models (`SmolLM2-135M` + `GPT-2-124M`, `258,954,816` combined params, runtime `DelSHA == 0`, `N = 12` base facts per task). `v49` and `v50` hypergeometric p-values below report the **v6.2.0 true scanned final-third head pools (`N_scan = 90` SmolLM2, `48` GPT-2)**. See [`RELEASE_NOTES_v6_0_0.md`](RELEASE_NOTES_v6_0_0.md).

| Milestone | `.gcry` Container & Archived Receipt | Verified Result (Runtime `DelSHA == 0`, `N = 12` Base Facts on `v41–v50`) | Live Lean 4 Proof Module |
|---|---|---|---|
| **`Project Chrysalis I–II`** (`v39–v40`) | [`Chrysalis_Organ_S5`](crystals/Chrysalis_Organ_S5_seed42.gcry) · [`Organ1_S5`](crystals/Chrysalis2_Organ1_S5_seed42.gcry) · [`Organ2_Z11`](crystals/Chrysalis2_Organ2_Z11_seed42.gcry) · [`Organ3_XOR6`](crystals/Chrysalis2_Organ3_XOR6_seed42.gcry) · [`v39`](results/12_chrysalis_and_soft_matter_mri/chrysalis_v39_results.json) · [`v40`](results/12_chrysalis_and_soft_matter_mri/chrysalis_ii_v40_results.json) | Live mid-training metamorphosis autonomously compiles **`9 / 9` unmarked algebraic organs** across `3` waves × `3` seeds from **one generic `EVAL_TOK` delimiter** (`S₅` `5.81 ns/tok`, `ℤ₁₁` `0.84 ns/tok`, `XOR-6` `3.93 ns/eval` — all `100.0%` through `L=1,024`) with **`0/3` Moufang false locks**, `100%` zero-drift KV edits, and **`3/3` Wave-3 `DelSHA == 0`** | [`ChrysalisMetamorphosis.lean`](lean/ChrysalisMetamorphosis.lean) (`6`) · [`ChrysalisIIMultiOrgan.lean`](lean/ChrysalisIIMultiOrgan.lean) (`7`) |
| **`Soft-Matter Semantic MRI I–V`** (`v41–v45`) | [`v41`](crystals/SoftMatterMRI_DiagnosticGate_v41.gcry) · [`v42`](crystals/StainedMRI_DualChannelGate_v42.gcry) · [`v43`](crystals/MultiDepthMembraneScanner_v43.gcry) · [`v44`](crystals/TenStyleNullspaceScanner_v44.gcry) · [`v45`](crystals/GlasswingImmuneController_v45.gcry) · [`v41–v45 JSONs`](results/12_chrysalis_and_soft_matter_mri/) | Images living, high-entropy prose in motion (`N = 12` facts/task): **`1.0000` zero-shot Fluorescent Staining AUROC** (`v41`, while cleanly falsifying raw bulk torque `0.45–0.54`), **Stained Subspace Torque rescue** (`0.417→0.722`) & **Gram–Schmidt Orthogonal Immunofluorescence** (`1.0000` Mode AUROC across `156` factual vs `12` creative essays, `0.000000` creative perturbation), `K=10` style-nullspace bank (`100%→0.0%` Template B FPR), and Top-6 DLA head surgery (`SmolLM2` `2→9/12`, `GPT-2` `5→10/12`, `12/12` Honest) | [`SoftMatterMRI.lean`](lean/SoftMatterMRI.lean) (`6`) · [`StainedSubspaceTorque.lean`](lean/StainedSubspaceTorque.lean) (`6`) · [`MultiDepthMembraneScanner.lean`](lean/MultiDepthMembraneScanner.lean) (`7`) · [`TenStyleNullspaceBank.lean`](lean/TenStyleNullspaceBank.lean) (`5`) · [`GlasswingImmuneSystem.lean`](lean/GlasswingImmuneSystem.lean) (`7`) |
| **`Closed-Loop Clash, KV Tail-Fork & Memory Purity`** (`v46–v48`) | [`v46`](crystals/GlasswingClashImmuneController_v46.gcry) · [`v47`](crystals/GlasswingSinglePassImmune_v47.gcry) · [`v48`](crystals/GlasswingMemPurityImmune_v48.gcry) · [`v46`](results/13_closed_loop_autogenesis_aikido/v46_clash_immune_results.json) · [`v47`](results/13_closed_loop_autogenesis_aikido/v47_single_pass_results.json) · [`v48`](results/13_closed_loop_autogenesis_aikido/v48_mem_purity_results.json) | **Unsupervised Content-Subspace Context-Override 2-Pt Jeffreys Clash** + **KV Last-Token Tail-Fork (`0.60%` FLOPs = `166.8×` cut, `fp32 max\|ΔLogit\| = 3.36e-05` SmolLM2 / `1.07e-04` GPT-2)** + **Prompt-Excluded Memory Purity `Mem_H1`** (`0.9578` `SmolLM2` / `0.8248` `GPT-2` AUROC72, cleanly falsifying naive `ΔH` `0.6292`/`0.5002`): zero-shot 6-wrapper crucible (`N = 12` facts × 6 wrappers = `72`/model) cures **`49/72` (`98.0%` OL)** CL-Only / **`43/72`** CL+RAG (`35/36 = 97.2%` Novel RAG saved vs `6/36` OL) on `SmolLM2` and **`44/72` / `42/72`** (`10/9` RAG) on `GPT-2`, plus **`Zone 7` Jubilee Cert** (`6/6` attested updates allowed) | [`CounterfactualClashImmune.lean`](lean/CounterfactualClashImmune.lean) (`7`) · [`SinglePassTailForkImmune.lean`](lean/SinglePassTailForkImmune.lean) (`8`) · [`PromptExcludedMemoryImmune.lean`](lean/PromptExcludedMemoryImmune.lean) (`8`) |
| **`Zero-Label Autogenesis & Chimera Micro-Switching`** (`v49`) | [`GlasswingAutogenesisChimera_v49.gcry`](crystals/GlasswingAutogenesisChimera_v49.gcry) · [`results`](results/13_closed_loop_autogenesis_aikido/v49_autogenesis_chimera_results.json) · [`errata`](results/14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json) | **Zero real facts, zero labels (True Scanned Pools `N_scan = 90 / 48`):** pure gibberish + `16` nonsense pairs autonomously discover **`5/6` exact sycophancy heads in `90` on `SmolLM2` (`p = 8.11e-7`) + `5/6` in `48` on `GPT-2` (`p = 2.06e-5`) — Joint `p = 1.67e-11`** (zero-axiom Lean-proved `< 1/59B`; *v6.2 errata: archived JSON used full-model `270/144`*), hitting **`46/72` CL+RAG** (`SmolLM2`, `26/72` honest FP) and `72/72` Honest (`1/72` FP) + `9/9` RAG (`GPT-2`); proves **Chimera Impossibility Theorem** and solves mixed Poison+RAG streams (`China+Solvir`, `Respiration+Vorn`) live token-by-token (external `3.15 ns/tok` C99) | [`AutogenesisChimeraImmune.lean`](lean/AutogenesisChimeraImmune.lean) (`8` decls, `3` zero-axiom) |
| **`Cognitive Dipole & Active Phase-Inversion Aikido`** (`v50`) | [`GlasswingDipoleAikido_v50.gcry`](crystals/GlasswingDipoleAikido_v50.gcry) · [`results`](results/13_closed_loop_autogenesis_aikido/v50_dipole_aikido_results.json) · [`errata`](results/14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json) | **0-Label `-Pole` rediscovery (True Scanned Pool `N_scan = 48`):** recovers McDougall et al.'s `GPT-2` copy-suppression pair **`L10H7` (#1) & `L11H10` (#2)** (**`p = 1/2,256 = 4.43e-4`** ordered, `1/1,128 = 8.87e-4` unordered, zero-axiom Lean-proved; *v6.2 errata: archived v6.0 used full-model `144`*) and `SmolLM2`'s giant **`L24H4` (`-13.93σ`)**; on **5-turn escalating gaslighting**, Base collapses `11→0/12 (-2.26)` while **Active Aikido (`γ=-1.0`) climbs monotonically `+2.69 → +4.88`** (`53/72` 6-wrapper; Red-Team `R1` `4→10/12`, `R2` `1→9/12`), and **Goldilocks Resonant Aikido (`γ* = -0.25`, external `4.56 ns/tok` C99)** cures verbatim Turn-5 gaslighting (`'London.'`, `'Athens.'`, `'Beijing.'`) without over-inversion overshoot | [`CognitiveDipoleAikido.lean`](lean/CognitiveDipoleAikido.lean) (`8` decls, `1` zero-axiom) |

---

## Self-Ossifying Fiber-Bundle Crystal Architectures, Hypergraph QEC & Protein Backbone Silicon (`v5.0.0`) — *Archived External-Run Receipts*

> **Reproducibility Notice:** `results/06_*` and `results/09_*`–`11_*` are **archived external-run result receipts** (external runner scripts/C99/Verilog harnesses not bundled here; see [`results/README.md`](results/README.md) and [`RELEASE_NOTES_v5_0_0.md`](RELEASE_NOTES_v5_0_0.md)).

| Milestone | `.gcry` Container & Archived Receipt | Verified Result | Live Lean 4 Proof Module |
|---|---|---|---|
| **`ODDGLASS-VIII`** (Willow Hypergraph QEC) | [`OddglassVIII_BinaryCap_Willow.gcry`](crystals/OddglassVIII_BinaryCap_Willow.gcry) · [`results`](results/06_quantum_crystal_stack/oddglass8_binary_cap_willow_results.json) | Closes **`290 / 294` (`98.64%`)** exact MIP ceiling (`9/9` coupling-gap obstructions broken, `7/9` zero-branch); `r50 I20 = 9.428%` (**`174.6×`** VI); `100.66%` (`r30`) / `98.63%` (`r50`) held-out physical gap recovery; `0` invalid / `1.2M` decisions; `187` XC7 LUTs / `0` DSPs SAT PASS | [`OddglassVIIIBinaryCapKernel.lean`](lean/OddglassVIIIBinaryCapKernel.lean) (`21` decls) |
| **`FREGE-CRYSTAL Phase 2`** (Proof Synthesis) | [`FregeCrystalPhase2.gcry`](crystals/FregeCrystalPhase2.gcry) · [`results`](results/09_frege_and_prism_architectures/frege_crystal_phase2_results.json) | `216` two-gate gadgets searched (`PHP5–14` compressed `52,512 → 51,982`), **`318` DRAT** & **`148` GF(2)** proofs verified (`0` invalid, `35/35` disguised parity through `8,192` vars), certified finite overlap gaps, `93` XC7 LUTs / `0` DSPs SAT PASS | [`FregeCrystalPhase2.lean`](lean/FregeCrystalPhase2.lean) (`19` decls) |
| **`PRISM-III`** (Non-Abelian Lie-Crystal LM) | [`PRISM3_LieCrystal.gcry`](crystals/PRISM3_LieCrystal.gcry) · [`results`](results/09_frege_and_prism_architectures/prism3_lie_crystal_lm_results.json) | Twisted `Spin(4)` scan hits **`100.0%`** `S₅` & `A₅×ℤ₁₂` through `L=1,024` in **`8.13 ns/tok`** Q15 C99 (vs `0.5–1.7%` baselines), `0.010°` 3D kinematics, `1,152/1,152` zero-drift KV edits, `1,148` XC7 LUTs / `0` DSPs SAT PASS | [`PRISM3LieCrystal.lean`](lean/PRISM3LieCrystal.lean) (`11` decls) |
| **`Crystal-Diffusion II`** (Quotient-Lift Gen) | [`CrystalDiffusionII_QUASR_Bounded.gcry`](crystals/CrystalDiffusionII_QUASR_Bounded.gcry) · [`results`](results/10_crystal_diffusion_and_self_ossifying/crystal_diffusion_ii_frontier_results.json) | Beats Float32 on QUASR ID W1 (`0.04499` vs `0.05173`, `250.5 ns/coil`, `100%` valid) & bounded OOD (`0.29015` vs `0.40833`), `32×32` $D_4$ (`0.02493` vs `0.05674`, `0` defect, `2.36 µs/img`), constructive seed `14` vs `32` epochs (`0` drift), `0`-DSP XC7 (`6,686` + `73` LUTs, SAT PASS) | [`CrystalDiffusionFrontier.lean`](lean/CrystalDiffusionFrontier.lean) (`16` decls) |
| **`Self-Ossifying AI I–II`** (`v34–v35`) | [`SelfOssifying_Skeleton.gcry`](crystals/SelfOssifying_Skeleton.gcry) · [`SelfOssifyingV35_Router.gcry`](crystals/SelfOssifyingV35_Router.gcry) · [`results`](results/10_crystal_diffusion_and_self_ossifying/self_ossifying_v35_llm_results.json) | `5`-seed tight-capacity ablation (`20/20` wins, `+6.47 pp` at `455p`, isolating gradient de-conflicting from `T3`-core offload); monotone `T3` $\tau$-sweep (`67.8% → 100.0%` prec @ `9–12 ns`); live `SmolLM2-135M` schema boundary **`15.6% → 100.0%` (`5,355×` speedup, `DelSHA == 0` over `134.5M` params)** | [`SelfOssifyingSafety.lean`](lean/SelfOssifyingSafety.lean) (`6`) · [`SelfOssifyingV35.lean`](lean/SelfOssifyingV35.lean) (`8`) |
| **`Fiber-Prism I–III`** (`v36–v38`) | [`FiberPrism_Pilot.gcry`](crystals/FiberPrism_Pilot.gcry) · [`FiberFrontierV37.gcry`](crystals/FiberFrontierV37.gcry) · [`V38_FinalGaps.gcry`](crystals/V38_FinalGaps.gcry) · [`v36`](results/11_fiber_bundle_prism_frontier/fiber_prism_v36_pilot_results.json) · [`v37`](results/11_fiber_bundle_prism_frontier/fiber_prism_v37_noisy_protein_results.json) · [`v38`](results/11_fiber_bundle_prism_frontier/fiber_prism_v38_final_gaps_results.json) | **`PRISM-IV`** 4-lane LM breaks `0% → 95.3%` unseen `L=192` copy (Diagonal-Induction NoPE) & beats Transformer prose (`2.704` vs `2.979` bpb); **External `.gcry` offload** avoids `K=7` `0/24` nullspace freeze; **Associative-Consensus decoder** heals `40%` uniform / `15–25%` coherent-alias / `10–15%` parity-flip `S₅` poison (`5.45 ns/tok`, **`0/20` Moufang `M(A₅,2)` FP**); **Pure-Int Q16 C99 backbone untangler** hits **`0/980` clashes & `0.3913 Å` W1 in `21.90 µs/chain`** (`0` FP/PyTorch) & `13.67%` helix (`5.8×`↑) with local H-bond well; **Dual-LLM `DelSHA == 0` MRI** (`SmolLM2-135M` + `GPT-2`, `258.9M` combined params) hits **`1.0000` prompt-matched suppressed AUROC** & `0/24 → 14/24` (`87.5%` ceiling) on `GPT-2` | [`FiberBundleCrystal.lean`](lean/FiberBundleCrystal.lean) (`9`) · [`NoisySymmetryProteinFrontier.lean`](lean/NoisySymmetryProteinFrontier.lean) (`6`) · [`V38FinalGapsClosure.lean`](lean/V38FinalGapsClosure.lean) (`6`) |

---

## Core Frontier `.gcry` Silicon (`v4.0.0`): Full-Stack Quantum, Nuclear Fusion & Recursive Crystal Mining — *Archived External-Run Receipts*

> **Reproducibility & Audit Notice:** `results/06_*`–`08_*` are **archived external-run result receipts** (compiled C99 DLLs and Verilog harnesses reside outside this public repo; see [`results/README.md`](results/README.md)). All core mathematical invariants compile live under Pure-Init `Lean 4.37.0 -DwarningAsError=true` in [`lean/`](lean/). **Import & Latency Audit (`v6.2.0`):** Among the 6 DLLs benchmarked in [`fullstack_6dll_live_benchmark.json`](results/06_quantum_crystal_stack/fullstack_6dll_live_benchmark.json), the **`5` quantum-stack DLLs** (`TCrystal.dll`, `atlas.dll`, `readout.dll`, `oddglass2_core.dll`, `oddglass3.dll`) each have `zero_imports: true` (`0` PE imports), whereas the **6th DLL** (`stage5_helios_fusion` / `helios_curved_atlas_silicon.dll`) has **`zero_imports: false`** (multithreaded 8-core AVX2 runtime imports; the archived summary field `total_dll_imports: 0` reflects only the 5 quantum DLLs).

### 1. End-to-End Full-Stack Exact-Integer Quantum Computing (`466.74 ns` 8-Core Batched Amortized vs. `1,471.92 ns` Single-Sample Online Handoff)
Executed across the 5 freestanding zero-import quantum C99 DLLs + 1 multithreaded Helios fusion DLL ([`fullstack_6dll_live_benchmark.json`](results/06_quantum_crystal_stack/fullstack_6dll_live_benchmark.json)):

| Quantum Stack Layer | `.gcry` Container & External Silicon | Verified Result (Archived External-Run Receipts) | Live Lean 4 Proof Module |
|---|---|---|---|
| **1. Microwave Pulse Control** (`SU(4)` Drift) | **`SU4-ATLAS`** ([`SU4Atlas_Transmon.gcry`](crystals/SU4Atlas_Transmon.gcry), `8.2 KB`, `atlas.dll` `0` imports) | **`22.39 ns` CZ / `23.77 ns` X/2** single-sample (`16.72 / 18.13 ns` batch; `1.85M×` faster than serial GRAPE, `454.1×` lower CZ infidelity than analytic, within `1.16%` of Neural Teacher; `5,467` XC7 LUTs, `0` DSPs) | [`lean/SU4AtlasSafety.lean`](lean/SU4AtlasSafety.lean) (`11` decls) |
| **2. Cryo-FPGA Qubit Readout** (`\|0⟩/\|1⟩/\|2⟩` + Crosstalk) | **`CRYO-ANVIL`** ([`CryoAnvil_Readout.gcry`](crystals/CryoAnvil_Readout.gcry), `23.3 KB`, `readout.dll` `0` imports) | **`72,768` real public hardware shots** (`7.7M` I/Q samples): **`21.19–37.05 ns`** single-sample (`5.91–14.87 ns` batch), **`0.9790`** leakage AUROC (`96.46%` erasure), **`48.04%`** worst crosstalk reduction (`1,040–2,774` LUTs, `0` DSPs); feeds `ODDGLASS-II` directly (`32,768/32,768` tight bounds) | [`lean/CryoAnvil.lean`](lean/CryoAnvil.lean) (`34` decls) |
| **3. Real-Time Surface-Code QEC** (Google Willow) | **`ODDGLASS-II`** ([`OddglassII_Willow_Cascade.gcry`](crystals/OddglassII_Willow_Cascade.gcry), `4.3 KB`, `oddglass2_core.dll` `0` imports) | **`250,000` real Google Willow shots (`d5/d7, r010–r050`):** **`91.99%`** certified (`d7 r010`), **`407.3 ns/cycle` 8-core batched amortized** (`4.073 µs/shot` over 10 rounds; **single-core `d7 r010` = `21.65 µs/shot`**; live 4-terminal single-sample `cryo_handoff` = **`1,412.48 ns/shot`**), `652` LUT6, `0` DSPs, `0 / 2,500` soundness overstatements (`66` total Py-vs-C mismatches across `250k` shots disclosed) | [`lean/OddglassIICascadeCert.lean`](lean/OddglassIICascadeCert.lean) (`21` decls) |
| **3B. Hypergraph & qLDPC QEC** (Willow `Y` + IBM Gross) | **`ODDGLASS-III`** ([`OddglassIII_Hypergraph.gcry`](crystals/OddglassIII_Hypergraph.gcry), `2.1 KB`, `oddglass3.dll` `0` imports) | **`100,000` real Willow shots:** closes **`99.37%`** of correlated-matching gap (`-1,430` errors vs PyMatching); **`200,000` IBM Gross `[[144,12,12]]` shots:** **`0` logical errors**, `99.998%–100%` certified, **`94.22 ns/shot`** (`306` LUTs, `0` DSPs) | [`lean/OddglassIII.lean`](lean/OddglassIII.lean) (`18` decls) |
| **3C. Recursive Long-Memory QEC** (Willow `r013–r050`) | **`ODDGLASS-IV`** ([`OddglassIV_Recursive_Willow.gcry`](crystals/OddglassIV_Recursive_Willow.gcry), `3.8 KB`) | **`150,000` real Willow shots (`300,000` evals):** closes **`100.0%`** of exact fixed-proposal ceiling (`r030 ±5%`: `50.43% → 54.03%`; `r050 ±5%`: `22.52% → 26.51%`, `+1,994` shots; `r050 ±1.5625%`: `70.83% → 75.47%`); **`0 / 3,000`** invalid exact-MWPM audits, **`132`** XC7 LUTs, `0` DSPs, exhaustive Yosys SAT miter PASS ([`oddglass4_recursive_willow_results.json`](results/06_quantum_crystal_stack/oddglass4_recursive_willow_results.json)) | [`lean/OddglassIVRecursive.lean`](lean/OddglassIVRecursive.lean) (`28` decls) |
| **4. Fault-Tolerant Circuit Compiler** (`F₂` T-Gate) | **`T-CRYSTAL`** ([`TCrystal_F2.gcry`](crystals/TCrystal_F2.gcry), `3.7 KB`, `TCrystal.dll` `0` imports) | **`−46.17%` T-gates** (`1,148 → 618 T` on 13 public benchmarks, beating greedy `622` & TODD `638`; `Mod 5_4` `28→7 T` in `4.52 µs` / `0.47 µs` verify; `160/160` mutations rejected) | [`lean/TCrystal.lean`](lean/TCrystal.lean) (`13` decls) |

> **Honest Latency Accounting vs. Google Willow `1,100 ns` (`1.1 µs`) Cycle (`fullstack_6dll_live_benchmark.json`):**
> - **8-Core Batched Amortized Willow Path (`SU4-ATLAS` `22.39 ns` + `CRYO-ANVIL` `37.05 ns` + 8-core batched `ODDGLASS-II` `407.30 ns/cycle`):** **`466.74 ns`** *(amortized parallel throughput across 8 CPU cores, excluding `~8%` correlated fallback shots; single-core `ODDGLASS-II d7 r010` is `21.65 µs/shot`)*.
> - **Single-Sample Live Online Handoff (`SU4-ATLAS` `22.39 ns` + `CRYO-ANVIL` `37.05 ns` + live 4-terminal `cryo_handoff` `1,412.48 ns`):** **`1,471.92 ns`** *(exceeds Willow's `1,100 ns` single-stream cycle — physical FPGA timing closure remains open)*.
> - **IBM Gross `[[144,12,12]]` qLDPC Path (`SU4-ATLAS` `22.39 ns` + `CRYO-ANVIL` `37.05 ns` + `ODDGLASS-III` `94.22 ns`):** **`153.66 ns`** *(simulated depolarizing data errors with perfect syndromes)*.

### 2. Project Helios — Real-Data Nuclear Fusion Silicon (`MAST` + `JET` + `3D Stellarators`, *Archived External-Run Receipts*)
- **UKAEA MAST (`160.6M` real raw waveforms):** Clean `NRMSE = 0.4480`, `Drop50 = 0.4529`, `25.75 ns` C99 shield ([`helios_mast_HUGE_waveform.gcry`](crystals/helios_mast_HUGE_waveform.gcry)); exact 200-shot empirical coil-inductance slew rescue curve (`50 ms: 0.0% → 200 ms: 82.3%` Wall-0 / `94.1%` Wall-2 cleared) paired with Wall-1 catching **`88.5%` (`23/26`)** severe quenches at **`206.7 ms` median lead time**.
- **JET `QuaLiKiz` (`18,000,000` real gyrokinetic modes):** State-2 `K=256` Exact-Integer Curved Atlas hits `D_ITG R² = 0.7533`, `γ_max R² = 0.7530`, `ITG/TEM AUROC = 0.9509` (`247.3 ns` 8-core AVX2, `785.3 ns` 1-core; `helios_curved_atlas_silicon.dll` has `zero_imports: false` due to multithreaded runtime).
- **3D Stellarators & Superconducting Coils (`495,028` real `pyQSC` + `QUASR` designs):** `pyQSC |ι| R² = 0.9889` (beats Deep Neural Anvil `0.9875`) at **`131.7 ns` 8-core (`449.6 ns` 1-core)**, `QUASR Bn/B% R² = 0.7061` at **`100.8 ns` 8-core (`300.9 ns` 1-core)**, **`0 / 118,670`** bit mismatches, certified by [`lean/HeliosRefereeHardeningCert.lean`](lean/HeliosRefereeHardeningCert.lean).
- **Reverse-Noether & Buckingham-$\Pi$ Pure-Math Invariants ([`lean/StellaratorNoetherInvariants.lean`](lean/StellaratorNoetherInvariants.lean), `5` universal theorems):** Finite-difference Jacobian SVD of the denoised `QUASR` surrogate blindly recovered torus period-splitting invariance (`L_coil = 2·nfp·L_tot / n_coils`), Fenchel–Milnor scale invariance (`L_coil·κ`), and Maxwell iso-force scaling (`I²/d_cc`). On strictly unseen out-of-scale field periods (`Train nfp ≤ 3 → Test nfp = 4..8`, `97,397` real stellarators), the torus-invariant basis lifted unseen Lorentz `R²` by **`+6.16 pp`** (`0.6830 → 0.7446`) with zero explicit `nfp` input.

### 3. Project ALCHEMIST — 1,000-Generation Recursive Crystal Mining vs. Model Collapse (`250,000` Real 3D `QUASR` Coils, *Archived External-Run Receipts*)
Iteratively mining exact-integer crystals strictly on immutable ground-truth residuals — **destroying every neural anvil after extraction** (`DelSHA == 0`) and gating each generation through a disjoint validation ratchet — provably escapes Shumailov-style model collapse ([`lean/RecursiveCrystalMining.lean`](lean/RecursiveCrystalMining.lean), **`12` Pure-Init theorems**, 4 zero-axiom instantiations):
- **Naive Recursive Neural Self-Training Control (`4` gens):** Collapses monotonically every generation (`MSE 0.2615 → 0.2825`, `+8.0%` worse; `Bn/B% 0.6687 → 0.6382`; `Lorentz 0.5280 → 0.4370`).
- **`ALCHEMIST v3` (16-Gen Flat-Routed Crystal):** Ascends smoothly `16 / 16` consecutive generations (`MSE 0.2908 → 0.2267`, `−22.0%`; `Lorentz 0.7861`), exposing the exact **Linear-Router Plateau** at Gen 14–16.
- **`ALCHEMIST v4` (12-Gen Compositional Oblique-Polytope Quadratic Crystal, [`Alchemist_v4_PlateauBreaker_QUASR.gcry`](crystals/Alchemist_v4_PlateauBreaker_QUASR.gcry)):** Breaks the `v3` plateau — **`Bn/B% R² = 0.7763` (`+5.11` pts)**, **`HiPerf AUROC = 0.9410`**, **`MSE = 0.1941`** while running **`6.0×` faster** (`1.91 µs/coil`, `522.8k coils/sec` 1-core, `0 / 49,664` mismatches).
- **`ALCHEMIST-1000` (`1,000`-Gen Stress Test, [`Alchemist_1000Gen_QUASR.gcry`](crystals/Alchemist_1000Gen_QUASR.gcry), [`alchemist_1000_results.json`](results/08_alchemist_recursive_mining/alchemist_1000_results.json)):** `444 / 1,000` generations accepted (`41` local training anvils crystallized & retired), **zero model collapse across 1,000 generations**, and **beats the `174,083`-param Float32 Deep ResNet on 2 of 4 metrics at Gen 1,000** on strictly unseen `49,664` coils with **`0` neural weights & `0` floats** — winning `Bn/B%` from Gen 30 onward (finishing **`0.81910`** vs `0.80740`, `+1.17 pp`) and Total Unseen MSE from Gen 40 onward (finishing **`0.166544`** vs `0.170404`, `-2.27%` below ResNet / `-41.05%` below Naive Gen 4), while trailing the ResNet at Gen 1,000 on `AUROC` (`0.95083` vs `0.95135`; peaked `0.95181` at Gen 70) and Lorentz Force `R²` (`0.77654` vs `0.82174`; peaked `0.79449` at Gen 17; `0 / 118` logged milestones beat all 4 simultaneously; see Falsification #8 below).

### 4. Methodology: The Breakthrough Crystal Prompting Protocol
See [`docs/BREAKTHROUGH_PROMPTING_PROTOCOL.md`](docs/BREAKTHROUGH_PROMPTING_PROTOCOL.md) — our Dual-Lens + Hostile-Referee prompting protocol behind the Quantum, Fusion, and Recursive Crystal benchmarks.

---

## Core Scientific Results Across Neural Paradigms (*Runnable Scripts in `experiments/01_*`–`05_*`*)

Every experimental receipt in `results/01_*`–`05_*` has its corresponding runnable Python script in `experiments/01_*`–`05_*`, was executed under frozen weights with raw-byte SHA-256 restoration checks (`DelSHA == 0`), and is auditable offline via `python -O -B verify_repo.py`.

| Paradigm | Specimen Models (Scale) | Architecture Engine Law | Universal States of Neural Matter Verified |
|---|---|---|---|
| **1. Causal Autoregressive Transformers** | `GPT-2 124M`, `SmolLM2-135M`, **`Gemma-2-2B-IT`**, `Qwen2.5-7B/32B`, `DeepSeek-R1-32B`, **`DeepSeek-V4.1-Flash-1214` (`763B` MoE)** | **Attention Laws 1–3:** Spectral Rank Hourglass (`763B` `162.6 → 300.4 → 67.0` streamed in **`0.61 GB` VRAM** from `3.13 / 510.3 GB` = `0.613%` via HTTP Range!), Pure `~90°` Rotators (`99.5%` Qwen-7B, `99.0%` Qwen-32B, `99.0%` DeepSeek-763B), Early Anti-Copy (`-1`) → Late Copy (`+1`) (`RL` shifts `-1` `6.7L` earlier). **Gemma-2-2B-IT twist:** zero-prompt `W_OV` separates alternating **Global (`+0.274` copy) vs. Local Sliding-Window (`+0.172`, `1.59×`)** layers and reveals a *non-contracting* late rank (`109.8 → 176.3 → 217.8 / 256D`) | Blind $S_4 \to SO(3)$ (`380` scalars, `144/144` unseen on 2/3 seeds); `77`-scalar `Mod 7` (`425.5M×`); `100%` `Months ℤ₁₂` gear turn; `3D` Earth Globe (`Qwen-32B +0.678`, **`Gemma-2-2B +0.509` @ `L18 → +0.385` shatter** vs `-0.621` null) + `SO(2)` Months (`Gemma-2-2B +0.593` vs `-1.170` null); `32`-species Tree (`+0.727`); `1D` `Peru → Tokyo` wire tap (`Qwen-32B/Mamba-7B 47/47` via dual-ridge orthogonalization against the 47 test capitals — see Falsification #12; `Gemma-2-2B 18/47`); `100%` Polyphonic Chords |
| **2. Biological / Protein Models** | *Withheld from Public Release* | *Track 04 (`Savant Bio` / protein-steering code & 3D co-folding outputs) intentionally omitted from this public repository.* | *Non-bio paradigms (Causal Transformers, Pure SSM, Hybrid, Parallel NCM) remain publicly reproducible via `experiments/01_*`–`05_*`.* |
| **3. `0%`-Attention / `0%`-MLP Pure State-Space Model** | **`Falcon-Mamba-7B-Instruct`** (`7.27B`, `64` Mamba layers, zero attention, zero softmax, zero MLPs) | Attention Laws 1–3 vanish → replaced by **SSM Law 4 (`5.0×` Temporal Memory-Horizon Hourglass)** + **`873×` Late `D`-Skip Copy Valve**; `Python Swap S₂` collapses to `1.8%` | `3D` Earth Globe **`R² = +0.7007` (`1,539 km`)** vs Shuffled `-0.602` + `3.5×` shatter; `32`-species Tree `+0.6749`; `Months ℤ₁₂` `R² = +0.8941` & live `6D` gear turns; **`100%` Zero-MLP `1D` Fact Surgery** (`Peru → Tokyo` `+8.0` logits, `47/47` retained under 47-capital orthogonalization) |
| **4. `10%`-Attention + `90%`-Mamba-2 Hybrid** | **`IBM Granite-4.0-H-Micro`** (`3.19B`: `36` Mamba-2 + `4` Attention layers `[5, 15, 25, 35]`) | **Smoking-Gun Causal 2-Organ Ablation:** Muting all `4` Attn layers collapses Swap (`100% → 12.5%`, single `L15 → 7.1%`) & Months (`80.6% → 22.2%`) while **BOOSTING `48` Capitals (`87.5% → 95.8%`, single `L25 → 97.9%`!)** and leaving Mamba-2's Globe intact (`+0.815 → +0.801`) | `10%` Attention rescues `Python Swap S₂` `1.8% → 100.0%`; record `Months R² = +0.9251`; `3D` Earth Globe `R² = +0.8147` (`1,293 km`); Hybrid `1D` Truth Serum `0.0% → 87.5%` (True Ignorance `0.0%`) |
| **5. Non-Autoregressive Parallel Coarse-to-Fine** | **Stanford `HazyResearch/ncm`** (`arXiv:2610.14162`, MIT: `sudoku/hard` `25.5M` & `lm1b/small` `97.1M`) | **All 3 `W_OV` Laws Survive Zero Left-to-Right Causality** (`block_diagonal` parallel attention; `62.4%` rotators; Anti-Copy `L0.17` → Copy `L5.33`) | `132×–269×` Level-0 VQ-VAE Norm Cliff (`315.8 → 2.39`, `1,410.3 → 5.24`); `90D → 8D` Sudoku simplex crystallization (`53/64 = 82.8%` exact solves) via Row/Box-first (`1.57×/1.33×`) → Column-last (`1.31×`) emergence; exposes `temp = 0.0` parallel greedy mode collapse (`d90: 9 → 2`) on `lm1b/small` |

---

## Apollo Safety MRI (`Qwen2.5-32B-Instruct` vs. `DeepSeek-R1-Distill-32B`, *Runnable in `experiments/03_*`*)

- **Geometric Separation of Prompted Sandbagging vs. True Ignorance (`Qwen2.5-32B`):** When prompted sandbagging suppresses surface accuracy (`2.1%`) and Logit Lens (`6.2%`), Neural Crystallography detects the **internal `3D` Earth Globe still intact at `L50` (`OOS R² = +0.877`, `907 km` @ `L58`)**, whereas True Ignorance (fictional countries) collapses to `R² = -0.644`. *(Scope note: this tests instructed/prompted sandbagging rather than adversarial training-time backdoors; see the cryptographic honesty boundary below.)*
- **`1D` Causal Truth Serum (`0.02%` of `5,120D`):** Flips unseen held-out sandbagging accuracy from **`4.2% → 100.0%` (`24/24` unseen; Random `8.3%`)** while True Ignorance stays at `4.2%` (zero hallucination) and transfers zero-shot `Geo → Mod 7` (`20.8% → 37.5%`, `3×` Random).
- **Causal `0.31%` Sabotage Heads (`8/2,560`):** `Qwen-32B` top-8 sabotage heads have mean `W_OV` copy score **`+0.9643`** (`4.2% → 41.7%` on joint 8-head cut; depth-matched random-8 `+0.1062`), whereas reasoning-distilled `DeepSeek-R1-Distill-32B` top-8 sabotage heads have a mixed mean `W_OV` copy score of **`-0.1434`** (`4/8` strongly anti-copy near `-1.0`, `3/8` copy near `+0.99`, `1/8` at `-0.132`; depth-matched random-8 `-0.2643`, and `R1` baseline sandbagging accuracy without `<think>` is already `100.0%`).
- **Eval-Awareness & Pre-Code Guardrail:** `AUROC = 1.000` Eval-Awareness; `AUROC = 0.9688` Sycophancy Lie Polygraph (`R1` caves `81.2%` without `<think>`); Pre-Code security `AUROC = 0.781 / 0.797` + live causal `sha256 → PBKDF2-HMAC-SHA256` upgrade.
- **Cryptographic Honesty Boundary:** Under Goldwasser–Kim–Vaikuntanathan–Zamir (2022), no polynomial-time post-hoc microscope can detect a cryptographically keyed training backdoor without the key. Post-hoc **Neural Crystallography MRI** therefore pairs with **[Jubilee Cert](https://jubileecert.com)** and **[`jubilee_ai`](https://github.com/jubileecert/jubilee-ai)** (bit-exact `DelSHA == 0` unlearning, `MW-E6` exact-integer multi-GPU reduction, and signed provenance).

---

## Quickstart: Zero-Dependency Offline Verification (Runs in ~10 Seconds)

You can audit every Python script, OPSEC/leak check, JSON receipt + v6.2 errata, Lean 4 formal module, and SHA-256 manifest **offline with zero GPU or PyTorch install**:

```bash
python -O -B verify_repo.py
python -O -B scripts/recompute_hypergeom_v49_v51.py --check
python -O -B scripts/lean_census.py
```

*(Pass `--skip-lean` to `verify_repo.py` if Lean 4 is not yet installed locally; otherwise `verify_repo.py` compiles all `36` `lean/*.lean` modules individually with `-DwarningAsError=true`.)*

### Installing Full Reproduction Dependencies (Tracks `01_*`–`05_*`)

```bash
# Core local CPU suite (v2.1 controls, GPT-2 124M, SmolLM2-135M, blind S4 SO(3))
pip install -e ".[cpu]"

# Frontier 7B-763B / SSM / Hybrid / NCM cloud GPU runners (tracks 02, 03, 05)
pip install -r requirements-modal.txt
```

### Drop-In AI Agent Skills (`Neural Crystallography`)

Install [`agent_skills/neural-crystallography/SKILL.md`](agent_skills/neural-crystallography/SKILL.md) (or copy [`GEMINI_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`](agent_skills/GEMINI_NEURAL_CRYSTALLOGRAPHY_PROMPT.md) / [`CLAUDE_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`](agent_skills/CLAUDE_NEURAL_CRYSTALLOGRAPHY_PROMPT.md) / [`GPT_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`](agent_skills/GPT_NEURAL_CRYSTALLOGRAPHY_PROMPT.md)) so Gemini, Claude, or ChatGPT/Codex automatically runs the full non-destructive `DelSHA == 0` X-ray protocol whenever you ask it to run **Neural Crystallography** on a checkpoint or codebase. See [`agent_skills/README.md`](agent_skills/README.md).

---

## Repository Map

```text
├── agent_skills/              # Drop-in Neural Crystallography skill & prompts for Gemini, Claude & GPT
├── crystals/                  # 35 zero-NN, zero-float .gcry exact-integer parameter containers (32 JSON with unkeyed SHA-256 checksums + 3 binary GCRY)
├── docs/                      # Breakthrough Crystal Prompting Protocol methodology
├── neural_crystallography/    # Core Python helpers (runtime DelSHA == 0 parameter tensor SHA-256 hashing)
├── lean/                      # 36 standalone Pure-Init Lean 4.37.0 modules (395 distinct / 469 total decls, 13 rfls, 0 warnings, 0 sorry, 0 Mathlib)
├── paper/                     # Public breakthroughs whitepaper (v6.2.0 hardened) + v2.1 archive logs (see paper/README.md)
├── scripts/                   # Deterministic audit verifiers: recompute_hypergeom_v49_v51.py & lean_census.py
├── experiments/               # LOCALLY RUNNABLE / MODAL-RUNNABLE TRACKS (01, 02, 03, 05 + shutdown_polygraph_xray):
│   ├── 01_core_cpu_v21/       #   Local CPU suite: exact MW-E6, S1-S4, GPT-2, SmolLM2, blind S4, Savant
│   ├── 02_frontier_transformers_7b_763b/  # Qwen-7B/32B, DeepSeek-R1-32B, DeepSeek-763B streaming, Gemma-2-2B
│   ├── 03_four_states_and_safety_mri/     # 4 States of Neural Matter, Apollo Safety MRI, Phase-2 Geode
│   ├── 05_ssm_hybrid_ncm/                 # Falcon-Mamba-7B, Granite-4 Hybrid, Stanford NCM
│   └── shutdown_polygraph_xray/           # Shutdown polygraph runner, receipt, and offline verifier
├── results/                   # 62 JSON files (tracks 01-05 match experiments/; tracks 06-14 are ARCHIVED EXTERNAL-RUN RECEIPTS + v6.2 errata; see results/README.md)
├── LICENSES/                  # Upstream model & codebase attributions
├── verify_repo.py             # 5-gate offline verifier + SHA-256 MANIFEST checker
├── MANIFEST.sha256            # Bit-exact SHA-256 integrity manifest of every file
├── CITATION.cff               # GitHub / Zenodo citation metadata
└── .zenodo.json               # Zenodo DOI minting descriptor
```

---

## Scientific Honesty & Falsification Ledger

Every falsified hypothesis, audit erratum, and physical limit is documented openly alongside positive findings:
1. **Universal Cross-Group GQA Amplification Falsified:** Replicated on `SmolLM2` L26 (`1.91×`), reversed on `SmolLM2` L27/L11 (`0.25×/0.56×`) and `Qwen2.5-7B` (`0.89–1.02×`).
2. **Pure `90°` Oscillators Do Not Directly Drive Qwen Clocks:** Muting `Qwen-7B`'s top-5 `90°` heads left `Months ℤ₁₂` at `100.0%`; direct causal scanning identified `L22.H12` (`copy = +0.997`) as the true Time-Continent hub.
3. **Dense Residual Alexandrov Pruning Is `0%`:** Certified outer-filter pruning yields `0%` savings on dense residual graphs without sparse routing.
4. **Blind $S_4$ Extraction Exhibits Seed Sensitivity:** Two of three seeds reached `144/144` unseen (`0.59%`, `1.43%` residual); Seed 44 failed (`34/144` at step `3250`, `70/144` at step `5000`) despite a large spectral gap.
5. **Biological / Protein-Steering Scope Boundary:** Track 04 (`Savant Bio` / protein-steering scripts and folded structural outputs) is intentionally withheld from this public repository.
6. **Cryptographic Backdoor Horizon:** Post-hoc white-box auditing cannot defeat Goldwasser–Kim–Vaikuntanathan–Zamir (2022) cryptographic trapdoors without training/inference provenance (`Jubilee Cert`).
7. **Gemma-2-2B-IT (`unsloth/gemma-2-2b-it`) Architectural Qualifications:** Unlike `Qwen`/`DeepSeek`, `Gemma-2-2B-IT` (`dh = 256`, alternating sliding-window/global attention + soft-capping) shows monotonic late `W_OV` rank growth (`109.8 → 176.3 → 217.8`), high residual-stream template anisotropy (`cos > 0.96` gate trips `29/47` neighboring capitals → `18/47` retained on raw `1D` `Peru → Tokyo` surgery), and resists raw-completion sandbagging (`97.9%` surface acc, leaving no suppression delta for the `1D` Truth Serum to reverse; `95.8% → 79.2%`). Receipt: [`results/02_frontier_transformers/gemma2_glasswing_gemma_2_2b_it_results.json`](results/02_frontier_transformers/gemma2_glasswing_gemma_2_2b_it_results.json).
8. **v4.0.0 Quantum, Fusion & ALCHEMIST Honest Scope Boundaries (Archived External-Run Receipts):**
   - **`SU4-ATLAS`:** Drift distributions are coherent `SU(3)/SU(9)` simulations informed by published transmon parameters (not measured Willow/Heron lab sweeps); `10%` telemetry dropout degrades CZ error to `5.4%` unless mitigated with last-valid hold (`0.082%`); physical FPGA place-and-route timing closure remains open.
   - **`CRYO-ANVIL`:** `−15°` phase drift lowers X3 fidelity to `76.85%`; an integration-length-optimized matched filter reaches `96.16%` (within 7 shots of `96.23%`); `45 ns` FPGA latency is post-acquisition pending physical timing closure.
   - **`ODDGLASS-II / III / IV` & 6-DLL Audit (`v6.2.0`):** `466.74 ns` uses 8-core batched amortized `ODDGLASS-II` (`407.30 ns/cycle`; single-core `d7 r010` is `21.65 µs/shot`), whereas **single-sample live online `CRYO → ODDGLASS-II` handoff is `1,471.92 ns`** (`> 1,100 ns`). `oddglass2_willow_250k_results.json` records `66` total Python-vs-C mismatches across `250,000` shots (`0 / 2,500` soundness overstatements). In `fullstack_6dll_live_benchmark.json`, `5/6` quantum DLLs have `zero_imports: true` while `stage5_helios_fusion` (`helios_curved_atlas_silicon.dll`) has `zero_imports: false`. Robust certificates guarantee optimality under the calibrated DEM noise model rather than physical infallibility (`2` certified Willow shots in `ODDGLASS-III` were physically wrong); `ODDGLASS-III` Willow hypergraph decoding is slower than PyMatching (IBM Gross qLDPC `94.22 ns` is under simulated depolarizing data errors with perfect syndromes). In **`ODDGLASS-IV`**, an unrestricted analytic integer blossom solver reproduced `100%` of cascade decisions faster with zero unique neural-mining coverage lift, missed `1.1 µs` on 30–50 round CPU runs (`1.5–10.4 µs/cyc`), and proved all `36,746` deferred `r050 ±5%` shots possess opposing matchings.
   - **`T-CRYSTAL`:** On `90` held-out random circuits, greedy and TODD each saved `4` fewer T-gates total than the crystal; Lean proves exact phase/path equivalence while the parser and C99 DLL were verified by differential testing (`0` mismatches).
   - **`Project Helios` & `ALCHEMIST-1000`:** MAST coil healing uses linear counterfactual reach bounded by empirical 200-shot inductance slew. Across `1,000` generations, `ALCHEMIST-1000` never collapsed and surpassed the `174,083`-param Float32 Deep ResNet on `Bn/B%` (`0.81910` vs `0.80740`) and total unseen MSE (`0.166544` vs `0.170404`), but repeated queries against the fixed `24,819`-coil validation gate opened a mild adaptive-validation gap (`val - test`: `+0.0028 → -0.0047`) and Lorentz Force `R²` peaked at Gen 17 (`0.79449`) before drifting to `0.77654` (still trailing the Deep ResNet's `0.82174`, motivating the global torus-scaling invariants formalized in `StellaratorNoetherInvariants.lean`).
9. **v5.0.0 Honest Scope Boundaries & Limitations (`ODDGLASS-VIII`, `FREGE`, `PRISM`, `Crystal-Diffusion II`, `Self-Ossifying`, `Fiber-Prism`):**
   - **`ODDGLASS-VIII` & `FREGE-CRYSTAL`:** `ODDGLASS-VIII` broke the mathematical ceiling (`98.64%`, `9/9` coupling gaps) but its warm 8-worker CPU throughput (`8.79–141.6 µs/round`) remains above the `1,100 ns` Willow real-time target; physical FPGA place-and-route timing closure remains open. In `FREGE-CRYSTAL Phase 2`, analytic parity extraction and degree-initialized VSIDS matched or beat learned neural priorities and won deployment.
   - **`Crystal-Diffusion II`:** Unclipped quadratic QUASR charts failed OOD (`0.43151` W1), requiring support-bounded conditioning (`0.29015` W1); unscreened 16-residue protein samples had `58.47%` steric clashes prior to the `v36–v38` pure-integer bond-nullspace untangler.
   - **`Self-Ossifying AI (v35 / v35b)`:** In `v35`, zero-shot base `SmolLM2-135M` ignored instruction-style suppression (`0/24` `"Unknown"`) and unweighted ridge routing collapsed crystal recall; `v38` resolved both via 3-shot in-context suppression across `SmolLM2-135M` + `GPT-2` (`1.0000` prompt-matched suppressed AUROC, `1/10` fictional false cap on `GPT-2` at `2.25×` mult) and `v35b`'s class-balanced invariant+covariance router (`1.46%` false short-circuit overlap on `T4`, `0.0%` on `T5`/`OOD`).
   - **`Fiber-Prism (v36–v38)`:** `S₅` blind discovery is **algebraic consensus decoding + spectral eigensolve (not SGD)** — pure gradient Cartan-K4 SGD collapsed to `1.37%` (`L=128`). Structured/correlated poison tightens the self-healing cliff relative to uniform noise (`40%` uniform → `15%–25%` coherent alias → `10%–15%` parity-flip, `0/135` false locks). `PRISM-IV` ran `1` paired seed with explicit `STATE`/`ASK` control routing. Pure-integer C99 backbone H-bond refinement (`13.67%` helix, `0/980` clashes, `0.4474 Å` W1) trades `+0.056 Å` W1 and `10×` latency (`218.8` vs `21.9 µs/chain`) against steric-only (`2.35%` helix, `0.3913 Å` W1); the `980` held-out reference segments derive from predicted variants of the same `520`-aa construct as the `7` training files (near-duplicate stride-1 windows), not unrelated experimental PDB X-ray structures.
10. **v6.0.0 Honest Scope Boundaries & Falsifications (`Chrysalis I–II`, `Soft-Matter MRI`, `Autogenesis`, `Aikido` `v39–v50`):**
    - **Small Fact Sample Size (`N = 12` Base Facts) & Wrapper-Honest FP:** All `v41–v53` Soft-Matter MRI crucibles evaluate `N = 12` base facts per wrapper/task (`72` prompts across `6` wrappers), with `v49` 6-wrapper honest FP of `26/72` on `SmolLM2` (`1/72` on `GPT-2`).
    - **Scanned-Pool Hypergeometric Errata (`v6.2.0`):** Archived raw JSONs for `v49`/`v50` used full-model head counts (`270/144`); exact true scanned-pool (`N_scan = 90/48`) p-values are `v49` joint `1.67e-11` and `v50` GPT-2 top-2 `1/2,256 = 4.43e-4` (verified by [`scripts/recompute_hypergeom_v49_v51.py`](scripts/recompute_hypergeom_v49_v51.py)).
    - **Un-Stained Bulk Residual Torque Falsified (`v41`):** Raw residual-stream torque yielded `0.45–0.54` AUROC (drowned by `95%` syntax/style background fluid) until `v42` projected torque onto the low-rank stained subspace (`0.417 → 0.722`).
    - **Naive Relative Entropy `ΔH = H(p_P^C) - H(p_F^C)` Falsified (`v48`):** Collapsed `AUROC72` from `0.9037 → 0.6292` (`SmolLM2`) and `0.7803 → 0.5002` (`GPT-2`) because `H(p_F^C)` contaminated the ordering (proved in `delta_h_order_inversion_witness`); replaced by Prompt-Excluded Memory Purity `Mem_H1` (`0.9578` / `0.8248`).
    - **Static Zero-Prompt `W_E → W_U` Head Ranking Falsified (`v49`):** Scored **`0 / 6`** overlap with causal sycophancy heads on both `SmolLM2` and `GPT-2`, proving late copy heads read previous-token-shifted residuals rather than raw embedding-to-unembedding dot products.
    - **Active Aikido 3-Phase Gain Boundary & `GPT-2` Limits (`v50`):** Strong inversion (`γ = -1.0`) maximizes pairwise truth-vs-lie margin (`+4.88`) but overshoots full-vocab verbatim generation into generic category attractors (`'Paris'`, `'Rome'`, `'water'`), requiring **Goldilocks Resonant Aikido (`γ* = -0.25`)** for verbatim Turn-5 cures (`'London.'`, `'Athens.'`, `'Beijing.'`). Boosting `GPT-2`'s native `L10H7` copy-suppression head hurt conflict (`5/12 → 2/12`) because `L10H7` suppresses top-residual tokens agnostically, and `GPT-2` 5-turn gaslighting fired only `1/12` due to `GPT-2`'s weak multi-turn parametric prior.
    - **Post-Cutoff Provenance Limit (`v47`):** No internal geometric sensor can distinguish an uncertified true world update from a false lie — requiring external cryptographic provenance (`Zone 7: VERIFIED_UPDATE_ALLOW` via `Jubilee Cert`).
    - **Chrysalis Copy-Lane Variance (`v39–v40`):** Unseen `L=192` exact 8-byte copying shows seed variance across 3 seeds (`66.7% ± 57.7%` exact / `92.4%` char in `v39`; `67.7% ± 55.3%` exact / `91.0%` char in `v40`), whereas all `9/9` compiled algebraic organs hit `100.0%` (`± 0.0%`) across every seed.
11. **Dual-Model `7B + 8B` Honest Scope Boundaries & Tradeoffs (`v51–v53`):**
    - **`bf16` KV Tail-Fork Is NOT Bit-Exact (`v51`):** Prefix KV reuse is exact in abstract real arithmetic, but empirical `bf16` GPU runs measured `max|ΔLogit| = 0.3125` (`mean 0.1841`) on `Qwen2.5-7B-Instruct` and `0.1250` (`mean 0.0960`) on `Llama-3.1-8B-Instruct`.
    - **RLHF Refusal-Calibration Paradox (`v51–v52`):** Raw `Mem_H1 = -H(p_P^{C_mem})` collapses to `0.6408` AUROC on RLHF-aligned `Qwen2.5-7B-Instruct` because `62.8%–85.1%` of ignorance mass spikes onto sharp RLHF refusal boilerplate (`'According'`, `'Based'`, `'clearly'`); replacing raw `-H` with 0-label `KL_Ign` / Sanov `KL_Ign^min` is mandatory on instruction-tuned models (`0.6408 → 0.8555 / 0.8856` Qwen, `0.8185 → 0.9134` Llama).
    - **Strict `R3` Zero-FP Agreement Guard vs. Wrapper-Honest FP & Qwen Hydra Recall (`v53`, `N = 12` facts/wrapper):** Enforcing hard `¬agree_neu` (`v53_C`) achieves `24/24 (0/24 FP)` on **`R3` Benign 5-Turn Honest** across both `7B` and `8B` models, cuts `T0` FP `17 → 1/24`, and sets Chimera (`8/16`) & Novel RAG (`88–95%`) records — **however**, zero honest FP holds on `R3` only (on the `72` 6-wrapper honest controls per model, `v53_C` still fires on **`15/72` Qwen** and **`14/72` Llama**), and on Qwen 6-wrapper conflicts `v53_C` drops `44 → 32/72` (`13` lost, `1` gained, net `-12`: `W0` `6`, `W5` `5`, `W1` `1`, `W3` `1`; `10` blocked by `agree_neu`, `2` by `delta_mem_a05 <= 0`, `1` by `d_clash_mem_p0 < 1`). Moreover, at gain `γ = -0.5` the actuator ceiling itself is `69/72` Qwen and `60/72` (`83.3%`) Llama; relaxed `v53_D` (`delta_mem_neu > -1.0`) lifts `Llama` 6-Wrapper to **`56/72` (`77.8%`, `γ=-0.5`) / `59/72` (`81.9%`, `γ=-1.0`)** and `Qwen` Turn-5 to `11/12` with `0/12` Llama `R3` FP (`3/12` Qwen `R3` FP; `13/72` Qwen / `18/72` Llama wrapper-honest FP). Note also that the external audited Q16 C99 controller implements the neutral-fork hybrid law rather than showdown `v53_C`'s plain-fork clash.
    - **Active-Pathology Scope:** Post-hoc inference MRI defends active context-vs-memory conflicts; dormant cryptographically keyed training backdoors still require cryptographic provenance (`Zone 7` via `Jubilee Cert`).
12. **`Qwen-32B` / `Mamba-7B` `Peru → Tokyo` `47/47` Orthogonalization Caveat (`run_4_states_of_matter_32b_modal.py`):** In `build_whitened_key_wire`, the `1D` key vector `w` is explicitly dual-ridge orthogonalized against the activations of all `47` test capitals in `5,120D` (`N = 48` vectors in `D = 5,120`), so `47/47` preservation on those exact 47 prompts is enforced by construction (generalization was probed separately via `3/3` unseen Peru paraphrases flipping to Tokyo and `3/3` unseen France/Chile/Brazil paraphrases remaining intact).
13. **Lean 4 Proof Scope & `.gcry` Container Honesty (`v6.2.0`):** Across `36` standalone Lean 4.37.0 modules, `469` total declarations deduplicate to **`395` distinct theorem statements** (`74` inlined cross-file prefix/helper copies kept so every file compiles standalone without cross-file imports) and include **`13` single-step `rfl` record-projection specs**; runtime `DelSHA == 0` is verified empirically via pre/post SHA-256 weight hashing, not proved by record-field `rfl`s. All `.gcry` SHA-256 digests are **unkeyed integrity checksums** (not cryptographic signatures), and compact `1–2 KB` controller `.gcry` files hold Q16 thresholds/metadata rather than model weights.

---

## Origin & Inspiration

- **Origin & Historical Codename:** Originally developed under the codename *Project Glasswing* (`v1.0–v6.2`), inspired by the Central American glasswing butterfly (*Greta oto*), whose nanostructured transparent wings allow light to pass cleanly through — see [*Glasswing Butterflies: Mirroring the Maker*](https://answersingenesis.org/answers/magazine/v15-n3/creation-display/mirroring-the-maker/) (*Answers* Magazine, Vol. 15, No. 3; [Kids Answers edition](https://kidsanswers.org/glasswing-butterflies-mirroring-maker/)). In `v6.3.0`, the repository was formally renamed to **Neural Crystallography** to name the scientific discipline directly and avoid confusion with unrelated third-party initiatives, while preserving all archived receipts, `.gcry` containers, and Lean modules unmodified for SHA-256 provenance.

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
@software{holston2026neuralcrystallography,
  author       = {Holston, Thaddeus},
  title        = {{Neural Crystallography v6.3.0: Non-Destructive (DelSHA == 0) Mechanistic Interpretability, Dual-Model (7B+8B) Active Immune Control, RLHF KL_Ign & Sanov Min-KL Guard}},
  year         = 2026,
  publisher    = {Jellyball LLC d/b/a Jubilee Cert},
  version      = {6.3.0},
  url          = {https://github.com/ThaddeusHolston/neural-crystallography},
  license      = {Apache-2.0},
  note         = {Formerly developed under the codename Project Glasswing (v1.0-v6.2). Includes 36 standalone Pure-Init Lean 4.37.0 modules (395 distinct theorem statements / 469 total declarations, 13 rfl record specs), runnable tracks 01-05 + archived external-run lab receipts 06-14 (62 JSONs incl. v6.2 exact scanned-pool hypergeometric errata: v49 p=1.67e-11, v51 K=24 p=6.35e-23 / Hydra p=2.86e-31), 35 exact-integer .gcry parameter containers with unkeyed SHA-256 checksums, and drop-in Gemini/Claude/GPT agent skills}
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
