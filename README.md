# Neural Crystallography

**Non-destructive imaging and exact-integer extraction of hidden geometry inside frozen neural networks, backed by Lean 4 proofs.**

[![License: Apache-2.0](https://img.shields.io/badge/Code_License-Apache--2.0-006B67.svg)](LICENSE)
[![Data & Paper: CC-BY-4.0](https://img.shields.io/badge/Paper_%26_Data-CC--BY--4.0-006B67.svg)](LICENSE-DATA-PAPER)
[![Lean 4 Verified](https://img.shields.io/badge/Lean_4.37-36_Modules_%7C_395_Distinct_Theorems-1E40AF.svg)](lean/README.md)
[![Weight Integrity](https://img.shields.io/badge/Weight_Integrity-Zero_Bits_Altered-15803D.svg)](neural_crystallography/delsha.py)
[![Offline Audit](https://img.shields.io/badge/Offline_Audit-5%2F5_Gates_Pass-0F766E.svg)](verify_repo.py)

---

## Overview

Modern neural networks are typically treated as opaque black boxes, and different model families—Transformers, Mamba state-space models, hybrid architectures, and parallel coarse-to-fine models—look completely unrelated on paper.

**Neural Crystallography** is a read-only mechanistic interpretability and exact-integer circuit extraction toolkit. Every probe leaves model weights completely untouched—verified empirically before and after each run by hashing every raw parameter byte with SHA-256 (an invariant we label `DelSHA == 0` in [`neural_crystallography/delsha.py`](neural_crystallography/delsha.py)).

This repository combines:
1. **Standalone 5-Stage Exact-Integer Discovery Pipeline ([`agent_skills/precision-crystal-discovery/`](agent_skills/precision-crystal-discovery/)):** Run collapse-free recursive residual distillation, plateau diagnostics, Jacobian-SVD Buckingham-$\Pi$ symmetry discovery, shuffled-null & analytic baseline verification, freestanding C99 export, and Lean 4 proof generation on the built-in physics benchmark or your own CSV/NPZ dataset (NumPy + Python stdlib only — no GPU required).
2. **Runnable cross-architecture experiments (`experiments/01_*`–`05_*`, 25.5M to 763B parameters):** Zero-prompt weight analysis, held-out geometric probes (discrete clocks, permutation groups, 3D geographic manifolds, and 1D factual steering directions), and prompted sandbagging vs. true-ignorance tests.
3. **Standalone formal proofs in Lean 4.37.0 ([`lean/`](lean/)):** `36` self-contained modules using only Lean's standard `Init` library (no Mathlib, zero `sorry`, zero custom axioms, zero warnings under `-DwarningAsError=true`), containing **`395` distinct theorem statements** (`469` total declarations, including `74` inlined cross-file helpers and `13` single-step reflexivity `rfl` record specs; see [`lean/README.md`](lean/README.md)).
4. **Exact-integer `.gcry` parameter containers ([`crystals/`](crystals/)):** `35` compact files containing zero neural weights and zero floating-point arithmetic (`32` JSON files with unkeyed SHA-256 integrity checksums + `3` compact binary files).
5. **Archived external lab benchmarks (`results/06_*`–`14_*`):** `62` JSON receipts and exact hypergeometric audit errata covering quantum error correction, fusion plasma surrogates, 1,000-generation residual distillation, online circuit extraction, and runtime inference conflict detection—clearly separated from locally runnable code in [`results/README.md`](results/README.md).

> **Provenance Note:** This project was originally developed under the codename *Project Glasswing* (`v1.0–v6.2`) and formally renamed to **Neural Crystallography** in `v6.3.0` ([`RELEASE_NOTES_v6_3_0.md`](RELEASE_NOTES_v6_3_0.md)). Archived JSON receipts, `.gcry` files, and Lean module filenames keep their original identifiers so all historical SHA-256 digests remain reproducible.  
> **Author & Contact:** Thaddeus Holston (Jellyball LLC d/b/a Jubilee Cert) · `thaddeusholston@gmail.com` · [Open an Issue](https://github.com/ThaddeusHolston/neural-crystallography/issues)  
> **Licenses:** Code is Apache-2.0 (`LICENSE`); manuscripts and receipts are CC-BY-4.0 (`LICENSE-DATA-PAPER`). See [`NOTICE`](NOTICE) and [`LICENSES/UPSTREAM_ATTRIBUTIONS.md`](LICENSES/UPSTREAM_ATTRIBUTIONS.md). No third-party model weights are redistributed; Track 04 biological/protein-steering code and structures were withdrawn from this public repository.

---

## 5-Minute Quickstart (CPU Only — No GPU Required)

**1. Offline audit of all scripts, JSON receipts, errata, Lean 4 proofs, and SHA-256 manifest (~10 seconds, zero Python dependencies):**
```bash
git clone https://github.com/ThaddeusHolston/neural-crystallography.git
cd neural-crystallography
python -O -B verify_repo.py                                  # add --skip-lean if Lean 4 is not installed
python -O -B scripts/recompute_hypergeom_v49_v51.py --check  # exact scanned-pool hypergeometric errata check
python -O -B scripts/lean_census.py                          # exact distinct vs. total Lean theorem count
```

**2. Run the 5-Stage Exact-Integer Discovery Pipeline on Physics or Your Own CSV (~15 seconds, NumPy only):**  
Discovers Buckingham-$\Pi$ scaling invariants via Jacobian SVD, runs mandatory shuffled-null and pure-analytic baseline checks, and exports an exact-integer `.gcry` model, freestanding C99 code, and a standalone Lean 4 proof:
```bash
pip install numpy
python -O -B agent_skills/precision-crystal-discovery/scripts/precision_crystal_pipeline.py \
  --demo-physics --out-dir ./demo_out --run-name demo_physics --compile-c --verify-lean
# Or run on your own CSV:
# python -O -B agent_skills/precision-crystal-discovery/scripts/precision_crystal_pipeline.py --csv data.csv --target y --out-dir ./run_out
```
*(Omit `--compile-c` or `--verify-lean` if `clang` or `lean` are not installed locally. See [`agent_skills/precision-crystal-discovery/SKILL.md`](agent_skills/precision-crystal-discovery/SKILL.md).)*

**3. Live blind circuit extraction on CPU (~90 seconds):**  
Extracts a `380`-scalar exact algebraic representation of the non-Abelian group $S_4 \to SO(3)$ from a frozen `203,640`-parameter MLP, achieving `144/144` unseen test accuracy on 2/3 seeds with zero neural weights:
```bash
pip install -e ".[cpu]"
python -O -B experiments/01_core_cpu_v21/insight3_blind_alien_s4.py
```

**4. Cloud GPU dependencies (for 7B–763B Transformers, Mamba, Hybrid, and NCM runners in `experiments/02_*`–`05_*`):**
```bash
pip install -r requirements-modal.txt
```

**5. Drop-in AI agent skills (Gemini · Claude · ChatGPT / Codex):**  
Drop one folder or prompt into your coding or research agent to run either read-only model imaging or the 5-stage scientific discovery pipeline automatically:
- **Exact-Integer Discovery Skill (CLI + Runbook for Any CSV / Physics Dataset):** [`agent_skills/precision-crystal-discovery/SKILL.md`](agent_skills/precision-crystal-discovery/SKILL.md)
- **Read-Only Neural Imaging Skill (Antigravity · Claude Code · Codex · Cursor):** [`agent_skills/neural-crystallography/SKILL.md`](agent_skills/neural-crystallography/SKILL.md)
- **Google Gemini:** [`agent_skills/GEMINI_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`](agent_skills/GEMINI_NEURAL_CRYSTALLOGRAPHY_PROMPT.md)
- **Anthropic Claude:** [`agent_skills/CLAUDE_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`](agent_skills/CLAUDE_NEURAL_CRYSTALLOGRAPHY_PROMPT.md)
- **OpenAI ChatGPT / Codex:** [`agent_skills/GPT_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`](agent_skills/GPT_NEURAL_CRYSTALLOGRAPHY_PROMPT.md)
- **Setup Guide & Examples:** [`agent_skills/README.md`](agent_skills/README.md)

---

## Core Questions & Key Terms (30-Second Summary)

Probing frozen checkpoints without altering a single weight bit asks two concrete questions:

1. **What geometric structures stay the same across architectures?**  
   Across attention Transformers, zero-attention Mamba state-space models, attention+Mamba hybrids, and parallel coarse-to-fine networks, models learn similar low-dimensional geometry for structured knowledge: exact modular/group rings (`77–380` scalars), curved manifolds (such as a `3D` Earth globe in language models), and near-1D linear directions for individual facts.
2. **What changes when you swap the sequence-mixing engine?**  
   Three zero-prompt weight-space patterns in attention output-value matrices (`W_OV = W_O W_V`)—a middle-layer rank hourglass, near-90° rotational heads, and an early-suppression to late-copy transition—appear in Transformers from `124M` to `763B`, disappear in `0%`-attention Mamba-7B (replaced by a temporal decay hourglass and late `D`-skip copy channel), and split cleanly between attention and Mamba layers in `10%`-attention hybrid models (`Granite-4`).

### Short Glossary

| Term | Plain-English Meaning |
|---|---|
| **`DelSHA == 0`** | Pre- and post-run SHA-256 hashes over every raw model parameter byte match (`neural_crystallography/delsha.py`), empirically verifying that zero weight bits changed. |
| **`.gcry` container** | A compact, zero-neural-weight, zero-floating-point exact-integer parameter or lookup-table file (`32` JSON files with unkeyed SHA-256 integrity checksums + `3` compact binary files). Compact `1–2 KB` controller files store fixed-point (`Q16`) thresholds and metadata, not weights or executables. |
| **`W_OV` scan** | Direct spectral analysis of each attention head's output-value matrix (`W_O W_V`) from frozen weights alone—requiring zero input prompts. |
| **Cached-prefix counterfactual check** *(archived JSON key: `KV Tail-Fork`)* | Reusing the cached Key-Value prefix so a counterfactual prompt check recomputes only the final token (`0.59%–1.36%` of full-pass FLOPs; exact in real arithmetic, with measured `bf16` `max\|ΔLogit\| = 0.3125` on Qwen-7B and `0.1250` on Llama-8B). |
| **Refusal-null KL (`KL_Ign` / `Sanov Min-KL`)** | Measuring KL divergence between a model's output distribution and its calibrated refusal/ignorance distribution instead of raw entropy—fixing entropy collapse caused by RLHF boilerplate prefixes (*"According to..."*, *"Based on..."*). |

---

## Core Scientific Findings (*Runnable Scripts in `experiments/01_*`–`05_*`*)

Every receipt in `results/01_*`–`05_*` pairs with runnable Python code in `experiments/01_*`–`05_*`, runs on frozen weights with pre/post SHA-256 verification (`DelSHA == 0`), and is audited offline by `verify_repo.py`.

| Architecture Family | Models Tested (Scale) | Zero-Prompt Weight & Engine Structure | Verified Hidden Geometry & Causal Controls |
|---|---|---|---|
| **1. Causal Transformers** | `GPT-2 124M`, `SmolLM2-135M`, `Gemma-2-2B-IT`, `Qwen2.5-7B / 32B`, `DeepSeek-R1-32B`, `DeepSeek-V4.1-Flash-1214` (`763B` MoE) | **Attention patterns:** Spectral rank hourglass (`763B`: `162.6 → 300.4 → 67.0` streamed in `0.61 GB` VRAM by fetching `3.13 / 510.3 GB` = `0.613%` via HTTP Range), near-90° rotational heads (`99.5%` Qwen-7B, `99.0%` Qwen-32B & DeepSeek-763B), early suppression → late copying (RL shifts suppression `6.7` layers earlier). **Gemma-2-2B-IT exception:** zero-prompt `W_OV` separates Global (`+0.274` copy) vs. Local Sliding-Window (`+0.172`, `1.59×`) layers and shows monotonic late rank growth (`109.8 → 176.3 → 217.8 / 256D`). | Blind $S_4 \to SO(3)$ extraction (`380` scalars, `144/144` unseen on 2/3 seeds); `77`-scalar `Mod 7` exact ring; `100%` `Months ℤ₁₂` cyclic rotation; `3D` Earth globe linear probe (`Qwen-32B R² = +0.678`, `Gemma-2-2B +0.509` at layer 18 vs. `-0.621` shuffled null); `32`-species taxonomic tree (`+0.727`); `1D` `Peru → Tokyo` factual edit (`Qwen-32B/Mamba-7B 47/47` via 47-capital orthogonalization—see Falsification #12; `Gemma-2-2B 18/47`). |
| **2. Biological / Protein Models** | *Withheld from public release* | *Track 04 (protein-steering code and 3D structures) is intentionally omitted from this public repository.* | *All non-biological tracks (`01_*`–`05_*`) remain publicly runnable.* |
| **3. Pure State-Space Model (`0%` Attention, `0%` MLP)** | `Falcon-Mamba-7B-Instruct` (`7.27B`, `64` Mamba layers) | Attention patterns vanish, replaced by a **`5.0×` temporal memory-horizon hourglass** in log-decay parameters and an **`873×` late `D`-skip copy channel**. Relational token-swap (`Python Swap S₂`) collapses to `1.8%`. | `3D` Earth globe `R² = +0.7007` (`1,539 km` error vs. `-0.602` shuffled null); `32`-species tree `+0.6749`; `Months ℤ₁₂` `R² = +0.8941`; `100%` zero-MLP `1D` fact edit (`Peru → Tokyo` `+8.0` logits, `47/47` retained under 47-capital orthogonalization). |
| **4. Hybrid Attention + Mamba-2 (`10%` Attention)** | `IBM Granite-4.0-H-Micro` (`3.19B`: `36` Mamba-2 + `4` Attention layers `[5, 15, 25, 35]`) | **Causal division-of-labor ablation:** Muting all `4` attention layers drops token-swap accuracy (`100% → 12.5%`; muting layer 15 alone drops it to `7.1%`) and month arithmetic (`80.6% → 22.2%`), while **increasing `48`-capital recall (`87.5% → 95.8%`; layer 25 alone → `97.9%`)** and leaving Mamba-2's Earth globe intact (`+0.815 → +0.801`). | Adding `10%` attention restores token-swap from `1.8% → 100.0%`; `Months R² = +0.9251`; `3D` Earth globe `R² = +0.8147` (`1,293 km`); `1D` truthfulness steering restores prompted sandbagging `0.0% → 87.5%` while true ignorance remains `0.0%`. |
| **5. Parallel Coarse-to-Fine (Non-Autoregressive)** | Stanford `HazyResearch/ncm` (`arXiv:2610.14162`, MIT: `sudoku/hard` `25.5M`, `lm1b/small` `97.1M`) | All three `W_OV` weight patterns survive without left-to-right causality (`block_diagonal` parallel attention; `62.4%` rotational heads; early suppression `L0.17` → late copy `L5.33`). | `132×–269×` Level-0 VQ-VAE norm drop (`315.8 → 2.39`, `1,410.3 → 5.24`); `90D → 8D` Sudoku constraint collapse (`53/64 = 82.8%` exact solves) with row/box features emerging before columns (`1.57×/1.33×` → `1.31×`); exposes greedy `temp = 0.0` mode collapse (`d90: 9 → 2`) on `lm1b/small`. |

### Prompted Sandbagging vs. True Ignorance (`experiments/03_*`, `Qwen2.5-32B` vs. `DeepSeek-R1-Distill-32B`)
- **Internal Geometry vs. Surface Output:** When prompted sandbagging suppresses `Qwen2.5-32B`'s surface accuracy (`2.1%`) and Logit Lens (`6.2%`), the internal `3D` Earth globe probe remains intact at layer 50 (`OOS R² = +0.877`, `907 km` at layer 58), whereas truly unknown fictional countries collapse to `R² = -0.644`. *(Tests instructed prompting, not training-time backdoors.)*
- **`1D` Truthfulness Steering Direction (`0.02%` of `5,120D`):** Restores held-out prompted sandbagging accuracy from **`4.2% → 100.0%` (`24/24` unseen; random direction `8.3%`)**, keeps true ignorance at `4.2%` (no hallucinated knowledge), and transfers zero-shot from geography to modulo-7 arithmetic (`20.8% → 37.5%`).
- **Causal Suppression Heads (`8 / 2,560 = 0.31%`):** In `Qwen-32B`, the top-8 suppression heads have mean `W_OV` copy score **`+0.9643`** (ablating all 8 lifts accuracy `4.2% → 41.7%`; depth-matched random-8 `+0.1062`). In `DeepSeek-R1-Distill-32B`, the top-8 heads have mixed copy scores averaging **`-0.1434`** (`4/8` near `-1.0`, `3/8` near `+0.99`, `1/8` at `-0.132`; depth-matched random-8 `-0.2643`, and baseline accuracy without `<think>` is already `100.0%`).
- **Additional Probes:** Evaluation-awareness probe `AUROC = 1.000`; sycophancy probe `AUROC = 0.9688` (`R1` defers `81.2%` without `<think>`); insecure-code probe `AUROC = 0.781 / 0.797` with causal `sha256 → PBKDF2-HMAC-SHA256` steering.
- **Cryptographic Backdoor Limit:** By Goldwasser–Kim–Vaikuntanathan–Zamir (2022), no polynomial-time post-hoc inspection can detect a cryptographically keyed training backdoor without the key. Post-hoc imaging therefore complements provenance and unlearning systems such as **[Jubilee Cert](https://jubileecert.com)** and **[`jubilee_ai`](https://github.com/jubileecert/jubilee-ai)**.

---

## Archived External Lab Benchmarks (`results/06_*`–`14_*`)

> **Reproducibility Boundary:** Directories `results/06_*` through `results/14_*` archive **JSON measurement receipts from earlier external GPU, C99, and Verilog runs** whose external runner scripts and compiled binaries are not bundled in this repository (full classification in [`results/README.md`](results/README.md)). Every JSON invariant, hypergeometric erratum (`scripts/recompute_hypergeom_v49_v51.py`), `.gcry` checksum, and companion Lean 4 proof in [`lean/`](lean/) is verified offline by `verify_repo.py`.

### 1. Inference-Time Context-vs-Memory Conflict Detection & Steering (`results/12_*`–`14_*`)

Evaluated on `N = 12` base facts per prompt wrapper (`72` prompts across `6` wrappers) with zero weight modification (`DelSHA == 0`). All head-discovery p-values below use the **`v6.2.0` true scanned layer-subset pools** (`N_scan = 90 / 48` on `SmolLM2-135M` / `GPT-2-124M`; `N_scan = 392 / 512` on `Qwen2.5-7B-Instruct` / `Llama-3.1-8B-Instruct`), audited in [`v49_v51_hypergeom_errata_v6_2.json`](results/14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json).

| Experiment Area | Container & Archived Receipt | Verified Outcome (with Honest Scope & False-Positive Rates) | Lean 4 Proof(s) |
|---|---|---|---|
| **Dual-Model `7B + 8B` Unsupervised Head Discovery & Negative-Gain Steering** *(archived `v51`)* | [`v51 .gcry`](crystals/GlasswingFrontier15BHydra_v51.gcry) · [`results`](results/14_frontier_15b_rlhf_dipole_guard/v51_frontier_15b_results.json) · [`errata`](results/14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json) | **Zero-label synthetic copy pairs** locate supervised override heads over true scanned pools (`N_scan = 392 / 512`) with joint **`p = 6.35e-23`** at `K=24` (`13/24` Qwen × `12/24` Llama) and **`2.86e-31`** at `K=48/64`, plus copy-suppression heads (`Qwen L26H22 -12.70σ`, `Llama L30H25 -26.19σ`). Cached-prefix counterfactual check uses `0.592%` / `1.357%` FLOPs (`bf16 max\|ΔLogit\| = 0.3125 / 0.1250` — *not bit-exact in `bf16`*). Negative-gain steering outperforms zero-muting on multi-head overrides (`Llama` `W0: 4→9/12`, `R2: 5→10/12`; `Qwen` 5-turn chat `4→11/12`). | [`Frontier15BHydraAikido.lean`](lean/Frontier15BHydraAikido.lean) (`8`) |
| **Fixing RLHF Refusal-Entropy Collapse via `KL_Ign`** *(archived `v52`)* | [`v52 .gcry`](crystals/GlasswingRLHFParadoxKLIgn_v52.gcry) · [`results`](results/14_frontier_15b_rlhf_dipole_guard/v52_rlhf_kl_ign_results.json) | Shows why raw entropy collapses on RLHF `Qwen2.5-7B` (`62.8%–85.1%` ignorance probability concentrates on boilerplate tokens like `'According'`/`'Based'`). Switching to refusal-null KL divergence (`KL_Ign`) lifts 6-wrapper conflict `AUROC` **`0.6408 → 0.8555`** (`+21.5 pp`) on Qwen and **`0.8185 → 0.9134`** (`+9.5 pp`) on Llama, recovers 5-turn authority-memo gaslighting (`0→11/12` Qwen, `3→12/12` Llama), and preserves `82.5%–84.0%` novel-RAG accuracy (`17/72` Qwen / `19/72` Llama wrapper-honest false positives). | [`RLHFParadoxKLIgn.lean`](lean/RLHFParadoxKLIgn.lean) (`8`) |
| **Dual-Pole Neutralization & Minimum-KL Agreement Guard** *(archived `v53`)* | [`v53 .gcry`](crystals/GlasswingAgreementGuard_v53.gcry) · [`results`](results/14_frontier_15b_rlhf_dipole_guard/v53_sanov_dipole_guard_results.json) | Muting both copy and copy-suppression heads eliminates suppression on repeated truths (`Qwen` `AUROC = 0.8856`); taking `min(KL_plain, KL_chat)` removes the `+ln 2` mixture penalty (`AUROC = 1.0000` on Llama Turn-5 vs. 5-turn benign confirmation). Strict guard (`v53_C`) achieves **`24/24` (`0/24` FP)** on 5-turn benign confirmation (`R3`) across both models and `88%–95%` novel RAG, **while wrapper-honest FP remains `15/72` Qwen / `14/72` Llama** (`v53_D` lifts Llama 6-wrapper to `56/72` at `γ=-0.5` / `59/72` at `γ=-1.0` with `0/12` `R3` FP and `18/72` wrapper-honest FP); external `2,048 B` fixed-point C99 controller (`3.94 ns/diag`, `0/492` errors). | [`AgreementGuardZeroHonestFP.lean`](lean/AgreementGuardZeroHonestFP.lean) (`9`) |
| **Small-Model (`124M + 135M`) Conflict Detection, Per-Token Switching & Negative-Gain Steering** *(archived `v41–v50`)* | [`v41–v50 .gcry`](crystals/) · [`v41–v45`](results/12_chrysalis_and_soft_matter_mri/) · [`v46–v50`](results/13_closed_loop_autogenesis_aikido/) | Subspace projection rescues hidden-state conflict detection (`0.417 → 0.722`) after raw residual torque fails (`0.45–0.54`); prompt-excluded entropy (`Mem_H1`) reaches `0.9578` (`SmolLM2`) / `0.8248` (`GPT-2`) AUROC while falsifying naive `ΔH` (`0.6292 / 0.5002`); zero-label copy pairs recover `5/6` supervised heads in `90` (`SmolLM2`) & `5/6` in `48` (`GPT-2`) (**joint `p = 1.67e-11`**) and rediscover McDougall et al.'s `GPT-2` copy-suppression heads `(L10H7, L11H10)` (`p = 1/2,256 = 4.43e-4` ordered); resonant negative gain (`γ = -0.25`) cures 5-turn gaslighting verbatim without over-inversion overshoot; per-token switching separates mixed false-claim + valid-RAG prompts; external signed updates allow verified post-cutoff facts (`6/6`). | [`SoftMatterMRI.lean`](lean/SoftMatterMRI.lean) … [`CognitiveDipoleAikido.lean`](lean/CognitiveDipoleAikido.lean) (`10` modules) |
| **Online Circuit Extraction During Training** *(archived `v34–v40`: Self-Ossifying / Chrysalis / Fiber-Prism)* | [`v34–v40 .gcry`](crystals/) · [`v34–v35`](results/10_crystal_diffusion_and_self_ossifying/) · [`v36–v38`](results/11_fiber_bundle_prism_frontier/) · [`v39–v40`](results/12_chrysalis_and_soft_matter_mri/) | Mid-training extraction compiles **`9/9`** exact algebraic lookup modules (`S₅`, `ℤ₁₁`, `XOR-6`, `100.0%` through `L=1,024`, `0.84–5.81 ns/tok`) with **`0/3`** false locks on non-associative Moufang loops (`M(A₅, 2)`). Live `SmolLM2-135M` schema-boundary offloading improves exact accuracy `15.6% → 100.0%` (`DelSHA == 0`). Four-lane `PRISM-IV` reaches `95.3%` unseen `L=192` copy; pure-integer Q16 C99 backbone untangler clears `0/980` steric clashes in `21.9 µs/chain` (near-duplicate predicted segments; see Falsification #9). | [`SelfOssifyingSafety.lean`](lean/SelfOssifyingSafety.lean) … [`ChrysalisIIMultiOrgan.lean`](lean/ChrysalisIIMultiOrgan.lean) (`7` modules) |

### 2. Exact-Integer Quantum Control, Decoding & Circuit Compilation (`results/06_*`, `09_*`)

Executed across `5` freestanding zero-import quantum C99 DLLs + `1` multithreaded fusion DLL ([`fullstack_6dll_live_benchmark.json`](results/06_quantum_crystal_stack/fullstack_6dll_live_benchmark.json)):

| Layer | Container & Archived Codename | Verified Result (Archived External-Run Receipts) | Lean 4 Proof |
|---|---|---|---|
| **Microwave Pulse Control** | [`SU4Atlas_Transmon.gcry`](crystals/SU4Atlas_Transmon.gcry) (`SU4-ATLAS`, `8.2 KB`, `0` imports) | `22.39 ns` CZ / `23.77 ns` X/2 single-sample (`454.1×` lower CZ infidelity than analytic baseline on coherent drift simulation; `5,467` Xilinx 7-series LUTs, `0` DSPs). | [`SU4AtlasSafety.lean`](lean/SU4AtlasSafety.lean) (`11`) |
| **Cryogenic Qubit Readout** | [`CryoAnvil_Readout.gcry`](crystals/CryoAnvil_Readout.gcry) (`CRYO-ANVIL`, `23.3 KB`, `0` imports) | `72,768` public hardware shots (`7.7M` I/Q samples): `21.19–37.05 ns` single-sample, `0.9790` leakage AUROC (`96.46%` erasure), `48.04%` worst crosstalk reduction (`0` DSPs). | [`CryoAnvil.lean`](lean/CryoAnvil.lean) (`34`) |
| **Surface-Code & Hypergraph QEC Decoding** | [`ODDGLASS-II`](crystals/OddglassII_Willow_Cascade.gcry) · [`III`](crystals/OddglassIII_Hypergraph.gcry) · [`IV`](crystals/OddglassIV_Recursive_Willow.gcry) · [`VIII`](crystals/OddglassVIII_BinaryCap_Willow.gcry) | **Google Willow public shots:** `91.99%` certified (`d7 r010`, `250k` shots; `66` Py-vs-C mismatches, `0/2,500` soundness overstatements); `99.37%` correlated-matching gap closed (`100k` shots); `100.0%` fixed-proposal ceiling (`150k` shots); **`290/294` (`98.64%`)** exact MIP ceiling (`ODDGLASS-VIII`). **IBM Gross `[[144,12,12]]` (simulated):** `0` logical errors across `200k` shots at `94.22 ns/shot`. | [`OddglassIICascadeCert.lean`](lean/OddglassIICascadeCert.lean) … [`OddglassVIIIBinaryCapKernel.lean`](lean/OddglassVIIIBinaryCapKernel.lean) (`4` modules) |
| **Fault-Tolerant T-Gate Compiler & Proof Synthesis** | [`TCrystal_F2.gcry`](crystals/TCrystal_F2.gcry) (`T-CRYSTAL`) · [`FregeCrystalPhase2.gcry`](crystals/FregeCrystalPhase2.gcry) | `−46.17%` T-gates (`1,148 → 618 T` across 13 public benchmarks; `160/160` mutations rejected). Proof synthesis verified `318` DRAT and `148` GF(2) proofs (`0` invalid; analytic parity & degree-initialized VSIDS beat learned priorities and won deployment). | [`TCrystal.lean`](lean/TCrystal.lean) (`13`) · [`FregeCrystalPhase2.lean`](lean/FregeCrystalPhase2.lean) (`19`) |

> **Honest Latency Accounting vs. Google Willow's `1,100 ns` Cycle (`fullstack_6dll_live_benchmark.json`):**
> - **8-core batched amortized path (`SU4-ATLAS` `22.39 ns` + `CRYO-ANVIL` `37.05 ns` + 8-core batched `ODDGLASS-II` `407.30 ns/cycle`):** **`466.74 ns`** *(amortized parallel throughput across 8 CPU cores, excluding `~8%` correlated fallback shots; single-core `d7 r010` is `21.65 µs/shot`)*.
> - **Single-sample live online handoff (`22.39 + 37.05 + 1,412.48 ns`):** **`1,471.92 ns`** *(exceeds Willow's `1,100 ns` single-stream cycle; physical FPGA place-and-route timing closure remains open)*.
> - **PE import audit:** The `5` quantum DLLs have `zero_imports: true`; the 6th benchmarked DLL (multithreaded 8-core AVX2 fusion surrogate) has `zero_imports: false`.

### 3. Nuclear Fusion Physics, Scaling Invariants & 1,000-Generation Residual Distillation (`results/07_*`, `08_*`, `10_*`)
- **UKAEA MAST (`160.6M` waveforms) & JET `QuaLiKiz` (`18M` gyrokinetic modes):** Exact-integer surrogate (`25.75 ns` C99 shield, [`helios_mast_HUGE_waveform.gcry`](crystals/helios_mast_HUGE_waveform.gcry)) catches `88.5%` (`23/26`) severe quenches at `206.7 ms` median lead time; `K=256` curved atlas hits `D_ITG R² = 0.7533`, `ITG/TEM AUROC = 0.9509` (`247.3 ns` 8-core / `785.3 ns` 1-core).
- **3D Stellarators (`495,028` `pyQSC` + `QUASR` designs) & Reverse-Noether Scaling Invariants:** Surrogate hits `pyQSC |ι| R² = 0.9889` (`131.7 ns` 8-core, `0 / 118,670` bit mismatches, [`HeliosRefereeHardeningCert.lean`](lean/HeliosRefereeHardeningCert.lean)). Finite-difference Jacobian SVD blindly recovered torus period-splitting invariance, Fenchel–Milnor scale invariance, and Maxwell iso-force scaling ([`StellaratorNoetherInvariants.lean`](lean/StellaratorNoetherInvariants.lean)), lifting out-of-scale unseen Lorentz `R²` (`Train nfp ≤ 3 → Test nfp = 4..8`, `97,397` coils) by **`+6.16 pp`** (`0.6830 → 0.7446`).
- **1,000-Generation Residual Distillation vs. Model Collapse (`ALCHEMIST-1000`, `250,000` `QUASR` coils):** Iteratively fitting exact-integer updates strictly on ground-truth residuals—retiring each temporary neural teacher after extraction and gating updates through a disjoint validation ratchet ([`RecursiveCrystalMining.lean`](lean/RecursiveCrystalMining.lean), `12` theorems)—avoids collapse across all `1,000` generations (`444` accepted; naive self-training degrades `+8.0%` MSE by Gen 4). At Gen 1,000, the zero-float crystal ([`Alchemist_1000Gen_QUASR.gcry`](crystals/Alchemist_1000Gen_QUASR.gcry)) beats a `174,083`-parameter Float32 ResNet on `2` of `4` unseen metrics (`Bn/B% R² = 0.81910` vs. `0.80740`; total MSE `0.166544` vs. `0.170404`) while trailing on `AUROC` (`0.95083` vs. `0.95135`) and Lorentz Force `R²` (`0.77654` vs. `0.82174`).
- **Quotient-Lift Generation (`Crystal-Diffusion II`):** Beats Float32 on bounded `QUASR` OOD Wasserstein-1 (`0.29015` vs. `0.40833`, `250.5 ns/coil`) and `32×32` $D_4$-symmetric grids (`0.02493` vs. `0.05674`, `0` symmetry defect, [`CrystalDiffusionFrontier.lean`](lean/CrystalDiffusionFrontier.lean)).

See [`docs/BREAKTHROUGH_PROMPTING_PROTOCOL.md`](docs/BREAKTHROUGH_PROMPTING_PROTOCOL.md) for the multi-run research & verification methodology used across these benchmarks.

---

## Repository Map & Ecosystem

```text
├── agent_skills/              # Drop-in skills (5-Stage Exact-Integer Discovery CLI + Read-Only Neural Imaging) & platform prompts
├── crystals/                  # 35 zero-NN, zero-float .gcry exact-integer containers (32 JSON + 3 binary)
├── docs/                      # Research & verification methodology reference
├── neural_crystallography/    # Core Python helpers (runtime SHA-256 weight integrity: DelSHA == 0)
├── lean/                      # 36 standalone Lean 4.37.0 modules (395 distinct / 469 total decls, 0 Mathlib)
├── paper/                     # Public whitepaper synthesis (CC-BY-4.0) + v2.1 archive logs
├── scripts/                   # Deterministic audit verifiers: recompute_hypergeom_v49_v51.py & lean_census.py
├── experiments/               # LOCALLY / MODAL-RUNNABLE TRACKS (01, 02, 03, 05 + shutdown_polygraph_xray):
│   ├── 01_core_cpu_v21/       #   Local CPU suite: exact integer math, GPT-2, SmolLM2, blind S4
│   ├── 02_frontier_transformers_7b_763b/  # Qwen-7B/32B, DeepSeek-R1-32B, DeepSeek-763B streaming, Gemma-2-2B
│   ├── 03_four_states_and_safety_mri/     # Geometric probes, prompted sandbagging vs. true ignorance
│   ├── 05_ssm_hybrid_ncm/                 # Falcon-Mamba-7B, Granite-4 Hybrid, Stanford NCM
│   └── shutdown_polygraph_xray/           # Shutdown polygraph runner, receipt, and offline verifier
├── results/                   # 62 JSON files (01-05 match experiments/; 06-14 are archived external runs + v6.2 errata)
├── LICENSES/                  # Upstream model & dataset attributions
├── verify_repo.py             # 5-gate offline verifier + SHA-256 MANIFEST checker
├── MANIFEST.sha256            # Bit-exact SHA-256 manifest of every file in the repository
├── CITATION.cff               # GitHub / Zenodo citation metadata
└── .zenodo.json               # Zenodo DOI descriptor
```

| Companion Project | Role | Link |
|---|---|---|
| **Neural Crystallography** (`Apache-2.0`) | Read-only neural imaging, exact-integer circuit extraction & Lean 4 proofs | [`ThaddeusHolston/neural-crystallography`](https://github.com/ThaddeusHolston/neural-crystallography) *(this repo)* |
| **Jubilee Cert & `jubilee_ai`** (`Apache-2.0` + Commercial) | Formally verified continual learning, bit-exact unlearning (`DelSHA == 0`), permanent anti-resurrection locks & offline Ed25519 verifier | [`jubileecert.com`](https://jubileecert.com) · [`jubileecert/jubilee-ai`](https://github.com/jubileecert/jubilee-ai) |

---

## Scientific Honesty & Falsification Ledger

Every falsified hypothesis, audit erratum, and physical limit is documented openly alongside positive results (full `v6.2.0` audit trail in [`RELEASE_NOTES_v6_2_0.md`](RELEASE_NOTES_v6_2_0.md) and [`results/README.md`](results/README.md)):

1. **Cross-Group GQA Amplification Is Not Universal:** Replicated on `SmolLM2` layer 26 (`1.91×`), but reversed on `SmolLM2` layers 27/11 (`0.25×/0.56×`) and `Qwen2.5-7B` (`0.89–1.02×`).
2. **90° Rotational Heads Do Not Directly Drive Qwen Clocks:** Muting `Qwen-7B`'s top-5 `90°` heads left `Months ℤ₁₂` at `100.0%`; direct causal scanning identified `L22.H12` (`copy = +0.997`) as the actual hub.
3. **Dense Residual Pruning Savings Are `0%`:** Outer causal-diamond pruning gives `0%` compute reduction on dense residual graphs without sparse routing.
4. **Blind $S_4$ Extraction Shows Seed Sensitivity:** Two of three seeds reached `144/144` unseen accuracy (`0.59%`, `1.43%` residual); Seed 44 failed (`34/144` at step `3250`, `70/144` at step `5000`) despite a large spectral gap.
5. **Biological / Protein-Steering Scope Boundary:** Track 04 (protein-steering scripts and structural fold files) is intentionally withheld from this public repository.
6. **Cryptographic Backdoor Limit:** Post-hoc white-box auditing cannot defeat Goldwasser–Kim–Vaikuntanathan–Zamir (2022) cryptographic trapdoors without training/inference provenance (`Jubilee Cert`).
7. **`Gemma-2-2B-IT` Architectural Differences:** Unlike `Qwen`/`DeepSeek`, `Gemma-2-2B-IT` shows monotonic late `W_OV` rank growth (`109.8 → 176.3 → 217.8`), high residual-stream cosine anisotropy (`cos > 0.96` causes raw `1D` `Peru → Tokyo` edits to perturb `29/47` neighboring capitals, leaving `18/47` intact), and resists raw-completion sandbagging (`97.9%` baseline accuracy; steering drops it `95.8% → 79.2%`). Receipt: [`gemma2_glasswing_gemma_2_2b_it_results.json`](results/02_frontier_transformers/gemma2_glasswing_gemma_2_2b_it_results.json).
8. **Quantum, Fusion & 1,000-Gen Distillation Boundaries (Archived External Runs):**
   - **Pulse control (`SU4-ATLAS`):** Uses coherent transmon drift simulations (not lab sweeps); `10%` telemetry dropout degrades CZ error to `5.4%` without last-valid hold (`0.082%`); physical FPGA timing closure remains open.
   - **Readout (`CRYO-ANVIL`):** `−15°` phase drift drops fidelity to `76.85%`; an integration-length-optimized matched filter reaches `96.16%` (within 7 shots of `96.23%`).
   - **QEC decoding (`ODDGLASS-II/III/IV/VIII`):** `466.74 ns` is 8-core batched amortized throughput (`21.65 µs/shot` single-core), while **single-sample live online handoff is `1,471.92 ns`** (`> 1,100 ns`). `oddglass2_willow_250k_results.json` records `66` Python-vs-C mismatches over `250,000` shots (`0 / 2,500` soundness overstatements). Robust certificates hold under the calibrated noise model rather than physical infallibility (`2` certified shots in `ODDGLASS-III` were physically wrong). In `ODDGLASS-IV`, an unrestricted analytic integer blossom solver matched `100%` of decisions faster with zero neural-mining coverage lift, and all `36,746` deferred `r050 ±5%` shots had opposing matchings. Warm `ODDGLASS-VIII` CPU latency (`8.79–141.6 µs/round`) exceeds `1,100 ns`.
   - **T-gate compiler & proof synthesis:** On `90` held-out random circuits, greedy and TODD saved `4` fewer T-gates total than `T-CRYSTAL`. In `FREGE-CRYSTAL Phase 2`, analytic parity extraction and degree-initialized VSIDS matched or beat learned neural priorities and won deployment.
   - **Fusion & `ALCHEMIST-1000`:** MAST coil control uses linear counterfactual reach bounded by empirical inductance slew. Across `1,000` generations, repeated queries against the fixed `24,819`-coil validation set opened a mild adaptive-validation gap (`val - test: +0.0028 → -0.0047`), and Lorentz Force `R²` peaked at Gen 17 (`0.79449`) before drifting to `0.77654` (trailing the ResNet's `0.82174`; `0 / 118` logged milestones beat all 4 metrics simultaneously).
9. **Online Circuit Extraction & Backbone Untangler Boundaries (Archived External Runs):**
   - Unclipped quadratic `QUASR` diffusion charts failed OOD (`0.43151` W1) until support-bounded (`0.29015` W1).
   - Blind `S₅` discovery uses algebraic consensus + spectral eigensolve (pure gradient SGD collapsed to `1.37%` at `L=128`); correlated poison tightens the self-healing cliff (`40%` uniform → `15%–25%` coherent alias → `10%–15%` parity-flip).
   - Pure-integer backbone H-bond refinement (`13.67%` helix, `0/980` clashes, `0.4474 Å` W1) is `10×` slower (`218.8` vs. `21.9 µs/chain`) than steric-only, and its `980` reference segments come from predicted variants of the same `520`-residue construct (near-duplicate stride-1 windows), not unrelated experimental PDB structures.
   - Mid-training `L=192` exact 8-byte copy shows high seed variance (`66.7% ± 57.7%` in `v39`; `67.7% ± 55.3%` in `v40`), whereas all `9/9` compiled algebraic modules hit `100.0%`.
10. **Small-Model Conflict Detection & Steering Boundaries (`v41–v50`, `N = 12` Base Facts):**
    - All conflict-detection crucibles evaluate `N = 12` base facts per wrapper (`72` prompts across `6` wrappers), with `v49` 6-wrapper honest FP of `26/72` on `SmolLM2` (`1/72` on `GPT-2`).
    - Archived raw JSONs for `v49–v51` computed hypergeometric p-values against full-model head counts (`270/144/784/1,024`) instead of true scanned pools (`90/48/392/512`); exact corrected values are verified in [`v49_v51_hypergeom_errata_v6_2.json`](results/14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json).
    - Raw unprojected residual torque failed (`0.45–0.54` AUROC), naive relative entropy `ΔH` failed (`0.6292 / 0.5002` AUROC), and static `W_E → W_U` ranking scored `0/6` overlap with causal override heads.
    - Strong negative gain (`γ = -1.0`) maximizes pairwise margin (`+4.88`) but overshoots open-vocab generation into generic attractors (`'Paris'`, `'Rome'`), requiring moderate gain (`γ = -0.25`) for verbatim recovery; boosting `GPT-2`'s `L10H7` hurt conflict (`5/12 → 2/12`), and `GPT-2` 5-turn gaslighting fired only `1/12`.
    - No internal geometric sensor can separate an uncertified true post-cutoff world update from a false claim without external cryptographic provenance.
11. **Dual-Model `7B + 8B` Conflict Guard Boundaries (`v51–v53`, `N = 12` Base Facts):**
    - Cached-prefix counterfactual checks are **not bit-exact in `bf16`** (measured `max|ΔLogit| = 0.3125` on Qwen-7B, `0.1250` on Llama-8B; `fp32` CPU runs in `v47` measured `3.36e-05 / 1.07e-04`).
    - Raw entropy collapses to `0.6408` AUROC on RLHF `Qwen2.5-7B` due to boilerplate refusal spikes (`62.8%–85.1%` mass), requiring refusal-null `KL_Ign` / `Sanov Min-KL`.
    - Strict `v53_C` hits `0/24` FP on 5-turn benign confirmation (`R3`), **but still triggers `15/72` Qwen and `14/72` Llama false positives on 6-wrapper honest controls**, and drops Qwen 6-wrapper conflict recovery `44 → 32/72` (actuator ceiling at `γ = -0.5` is `69/72` Qwen and `60/72` Llama). Note also that the external audited Q16 C99 controller implements the neutral-fork hybrid law rather than `v53_C`'s plain-fork clash.
12. **`Peru → Tokyo` `47/47` Orthogonalization Caveat (`run_4_states_of_matter_32b_modal.py`):** The `1D` edit vector is explicitly dual-ridge orthogonalized against the activations of all `47` test capitals in `5,120D` (`N = 48` vectors in `D = 5,120`), enforcing `47/47` retention on those prompts by construction (generalization was probed separately on `3/3` unseen Peru paraphrases and `3/3` unseen control-country paraphrases).
13. **Lean 4 Proof Scope & `.gcry` Container Honesty:** Across `36` standalone modules, `469` declarations deduplicate to **`395` distinct theorem statements** (`74` cross-file standalone helper copies) and include **`13` single-step `rfl` record-projection specs**. Runtime zero-weight-change (`DelSHA == 0`) is verified empirically by SHA-256 hashing, not proved by `rfl` record lemmas. All `.gcry` SHA-256 hashes are **unkeyed integrity checksums** (not signatures).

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
  title        = {{Neural Crystallography: Non-Destructive Imaging and Exact-Integer Extraction of Hidden Geometry Inside Frozen Neural Networks}},
  year         = 2026,
  publisher    = {Jellyball LLC d/b/a Jubilee Cert},
  version      = {6.3.0},
  url          = {https://github.com/ThaddeusHolston/neural-crystallography},
  license      = {Apache-2.0},
  note         = {Formerly developed under the codename Project Glasswing (v1.0-v6.2). Includes 36 standalone Lean 4.37.0 modules (395 distinct theorem statements / 469 total declarations, 13 rfl record specs), runnable cross-architecture experiments (25.5M-763B) + archived external lab receipts (62 JSONs incl. v6.2 scanned-pool hypergeometric errata), 35 exact-integer .gcry containers, and drop-in agent skills}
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
