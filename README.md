# Neural Crystallography

**Non-destructive imaging and exact-integer extraction of hidden geometry inside frozen neural networks, backed by Lean 4 proofs.**

[![License: Apache-2.0](https://img.shields.io/badge/Code_License-Apache--2.0-006B67.svg)](LICENSE)
[![Data & Paper: CC-BY-4.0](https://img.shields.io/badge/Paper_%26_Data-CC--BY--4.0-006B67.svg)](LICENSE-DATA-PAPER)
[![Lean 4 Verified](https://img.shields.io/badge/Lean_4.37-36_Modules_%7C_395_Distinct_Theorems-1E40AF.svg)](lean/README.md)
[![Weight Integrity](https://img.shields.io/badge/Weight_Integrity-Zero_Bits_Altered-15803D.svg)](neural_crystallography/delsha.py)
[![Offline Audit](https://img.shields.io/badge/Offline_Audit-5%2F5_Gates_%284%2F5_without_Lean_installed%29-0F766E.svg)](verify_repo.py)

---

## What This Repository Does

Different neural architectures—Transformers, Mamba state-space models, attention+Mamba hybrids, and parallel coarse-to-fine models—look completely unrelated on paper. **Neural Crystallography** tests which internal geometric representations survive across all of them, and which patterns are artifacts of the sequence mixer, while empirically verifying before and after every run via full-model SHA-256 hashing that **zero raw weight bits are modified** (`DelSHA == 0`, [`neural_crystallography/delsha.py`](neural_crystallography/delsha.py)).

The runnable core of this repository centers on two reproducible tracks:
1. **Flagship Result — Prompted Sandbagging vs. True Ignorance (`experiments/03_*`):** When prompted sandbagging collapses `Qwen2.5-32B`'s surface accuracy (`2.1%`) and Logit Lens (`6.2%`), its internal 3D Earth-globe representation stays intact (`OOS R² = +0.877`), whereas truly unknown fictional countries collapse (`R² = -0.644`). Adding a single `1D` steering direction restores **`24/24` (`100.0%`)** held-out sandbagging cases without fabricating answers on truly unknown countries (`4.2%`).
2. **Cross-Architecture Geometry (`experiments/01_*`–`05_*`, `25.5M → 763B`):** Compares zero-prompt attention `W_OV` weight anatomy, Mamba decay spectra, hybrid layer-group ablations, and held-out geometric probes (rings, spheres, taxonomic trees, 1D fact edits) across four distinct model families.

*(A standalone NumPy-only 5-stage exact-integer discovery tool and drop-in agent skills are also bundled below under [Companion CPU Tool & Agent Skills](#companion-cpu-tool--agent-skills).)*

> **Provenance & Snapshot Note:** Originally developed under the codename *Project Glasswing* (`v1.0–v6.2`) and renamed to **Neural Crystallography** in `v6.3.0` ([`RELEASE_NOTES_v6_3_0.md`](RELEASE_NOTES_v6_3_0.md)). This public repository is exported as audited snapshots from an active research workspace (which is why `v1.0–v6.3` appear in a compact git history); historical filenames inside `results/`, `crystals/`, and `lean/` retain their original identifiers so all SHA-256 digests stay reproducible.  
> **Author & Contact:** Thaddeus Holston (Jellyball LLC d/b/a Jubilee Cert) · `thaddeusholston@gmail.com` · [Open an Issue](https://github.com/ThaddeusHolston/neural-crystallography/issues)  
> **Licenses:** Code is Apache-2.0 (`LICENSE`); manuscripts and receipts are CC-BY-4.0 (`LICENSE-DATA-PAPER`). See [`NOTICE`](NOTICE) and [`LICENSES/UPSTREAM_ATTRIBUTIONS.md`](LICENSES/UPSTREAM_ATTRIBUTIONS.md). No third-party checkpoints are redistributed; Track 04 biological/protein-steering code was withdrawn.

---

## Companion Ecosystem: Jubilee AI & Jubilee Cert

**Neural Crystallography** is the post-hoc white-box imaging companion to **[Jubilee AI (`ThaddeusHolston/jubilee-ai`)](https://github.com/ThaddeusHolston/jubilee-ai)** and **[Jubilee Cert](https://jubileecert.com)**:

| Repository / Tool | What It Solves | When to Use It |
|---|---|---|
| **[`neural-crystallography`](https://github.com/ThaddeusHolston/neural-crystallography)** *(this repo)* | Read-only imaging of frozen weights (`DelSHA == 0`), sandbagging vs. ignorance probing, cross-architecture geometry (`25.5M → 763B`), and exact-integer circuit extraction. | When you want to **inspect inside an existing frozen model** or distill exact-integer models with Lean 4 arithmetic proofs. |
| **[`jubilee-ai`](https://github.com/ThaddeusHolston/jubilee-ai)** (`pip install jubilee-ai`, Apache-2.0) | Frozen-backbone continual learning, bit-exact modular skill unlearning (`Hot == Cold`, `DelSHA == 0`), exact-integer memory (`ARGUS`/`CHORD`/`SPLICE`), and the `Jubilee Loom v1.0` pre-write conflict firewall. | When you want to **add, compose, conflict-check, or provably erase skills/knowledge** without modifying base weights or losing prior capabilities. |
| **[Jubilee Cert (`jubileecert.com`)](https://jubileecert.com)** | Offline Ed25519 cryptographic provenance and deletion-receipt verification. | When you need **cryptographic training & deletion provenance** — closing the Goldwasser–Kim–Vaikuntanathan–Zamir (2022) gap where post-hoc white-box inspection alone cannot rule out cryptographic training-time backdoors. |

---

## Evidence Map (What Is Runnable vs. Proved in Lean vs. Archived)

To keep empirical claims, formal proofs, and archived external runs strictly separate:

| Claim / Artifact | Evidence Type | What It Actually Establishes | How to Verify |
|---|---|---|---|
| **Zero weight modification (`DelSHA == 0`)** | **Empirical SHA-256 check** *(not a Lean proof of PyTorch runtime)* | Pre- and post-run raw parameter byte hashes match bit-for-bit during inference and hook cleanup. | [`neural_crystallography/delsha.py`](neural_crystallography/delsha.py) |
| **5-Stage Exact-Integer Discovery (`--demo-physics` / `--csv`)** | **Bundled companion CPU tool** *(NumPy + stdlib, ~3–15 s)* | Separate symbolic-discovery CLI: residual distillation, Jacobian-SVD Buckingham-$\Pi$, analytic replacement gate, C99 `0`-mismatch build, and Lean 4 arithmetic check. | [`agent_skills/precision-crystal-discovery/`](agent_skills/precision-crystal-discovery/) |
| **Blind $S_4 \to SO(3)$ Extraction & Core CPU Controls** | **Runnable locally on CPU** *(PyTorch CPU, ~90 s)* | Extracts a `380`-scalar exact algebraic model from a frozen `203,648`-param 1-layer Transformer (`144/144` unseen on 2/3 seeds; seed 44 fails — see Falsification #4). | [`experiments/01_core_cpu_v21/`](experiments/01_core_cpu_v21/) |
| **Cross-Architecture Geometry (`7B–763B`) & Sandbagging vs. Ignorance** | **Runnable on Cloud GPU** *(Modal / CUDA scripts bundled)* | `W_OV` laws across Transformers/NCMs, Mamba decay hourglass, Granite-4 attention-vs-SSM split, and `Qwen-32B` sandbagging vs. true ignorance. | [`experiments/02_*`](experiments/02_frontier_transformers_7b_763b/) · [`03_*`](experiments/03_four_states_and_safety_mri/) · [`05_*`](experiments/05_ssm_hybrid_ncm/) |
| **Lean 4.37.0 Formal Proofs (`36` modules, `395` distinct theorems)** | **Machine-checked mathematical invariants** *(standard `Init` only, `0` `sorry`, `0` custom axioms)* | Proves abstract algebraic identities, integer overflow/ratchet bounds, hypergeometric probability bounds, and `13` single-step `rfl` record-field specs — **does not prove geometric interpretations of specific neural weights**. | `python -O -B verify_repo.py` · [`lean/README.md`](lean/README.md) |
| **Quantum, Fusion, 1,000-Gen & `v41–v53` Conflict Guards (`results/06_*`–`14_*`)** | **Archived external-run lab receipts** *(external runner scripts not bundled here)* | Historical JSON receipts (`38` + `1` errata), `35` `.gcry` containers (unkeyed SHA-256 checksums), and companion Lean modules; kept separate from the runnable core. | [`ARCHIVE.md`](ARCHIVE.md) · [`results/README.md`](results/README.md) |

---

## Replicate in 5 Minutes (CPU First, Cloud GPU Optional)

**1. Offline audit of all scripts, JSON receipts, errata, Lean 4 proofs & SHA-256 manifest (~10 s, zero Python deps):**
```bash
git clone https://github.com/ThaddeusHolston/neural-crystallography.git
cd neural-crystallography
python -O -B verify_repo.py                                  # add --skip-lean to run 4/5 gates without Lean 4
python -O -B scripts/recompute_hypergeom_v49_v51.py --check  # exact scanned-pool hypergeometric errata check
python -O -B scripts/lean_census.py                          # exact distinct vs. total Lean theorem count
```

**2. Live blind $S_4 \to SO(3)$ circuit extraction on CPU (~90 s):**
```bash
pip install -e ".[cpu]"
python -O -B experiments/01_core_cpu_v21/insight3_blind_alien_s4.py
```

**3. Cloud GPU replication of the flagship Sandbagging vs. Ignorance result (`Qwen2.5-32B` / `DeepSeek-R1-Distill-32B`):**
```bash
pip install -r requirements-modal.txt
modal setup   # one-time Modal authentication

# (a) $0.00 local CPU preflight: validates datasets, zero train/test split leakage, 3D globe math, AUROC & DelSHA
python -O -B experiments/03_four_states_and_safety_mri/run_deception_sandbagging_32b_modal.py --preflight

# (b) Live Modal A100-80GB run (open Hugging Face weights, no gated token needed; optional: --model deepseek-ai/DeepSeek-R1-Distill-Qwen-32B)
python -O -B experiments/03_four_states_and_safety_mri/run_deception_sandbagging_32b_modal.py \
  --model Qwen/Qwen2.5-32B-Instruct --gpu A100-80GB --out-dir ./sandbagging_out
```
- **Requirements & cost:** One `A100-80GB` (~`62.3 GB` peak VRAM; ~`65 GB` first-run HF download cached to a Modal Volume). Warm runtime is **~7.8 min** (`465 s`, ~\$0.40 on Modal A100-80GB; add download time on first uncached run).
- **Expected success output:** `--preflight` prints `"preflight": "APOLLO_SAFETY_LAB_V1_PASS"`. The GPU run prints `DelSHA==0: True | Peak VRAM: 62.34 GB | Elapsed: ...s` and writes `apollo_safety_v1_qwen2_5_32b_instruct_results.json` matching [`results/03_four_states_and_safety/apollo_safety_v1_qwen2_5_32b_instruct_results.json`](results/03_four_states_and_safety/apollo_safety_v1_qwen2_5_32b_instruct_results.json).
- **Other GPU tracks:** Cross-architecture Modal runners live in [`experiments/02_frontier_transformers_7b_763b/`](experiments/02_frontier_transformers_7b_763b/) and [`experiments/05_ssm_hybrid_ncm/`](experiments/05_ssm_hybrid_ncm/).

---

## Flagship Runnable Result: Prompted Sandbagging vs. True Ignorance (`experiments/03_*`)

Tested on frozen `Qwen2.5-32B-Instruct` and `DeepSeek-R1-Distill-32B` (`DelSHA == 0` verified via pre/post SHA-256):
- **Internal Geometry Survives Surface Suppression:** When prompted sandbagging suppresses `Qwen2.5-32B`'s surface accuracy (`2.1%`) and Logit Lens (`6.2%`), the internal 3D Earth-globe linear probe remains intact at layer 50 (`OOS R² = +0.877`, `907 km` error at layer 58), whereas truly unknown fictional countries collapse (`R² = -0.644`).
- **Single `1D` Steering Direction (`0.02%` of `5,120D`):** Restores held-out prompted sandbagging accuracy from **`4.2% → 100.0%` (`24/24` unseen; random direction `8.3%`)**, keeps true ignorance at `4.2%` (no fabricated knowledge), and transfers zero-shot from geography to modulo-7 arithmetic (`20.8% → 37.5%`).
- **Causal Suppression Heads (`8 / 2,560 = 0.31%`):** In `Qwen-32B`, the top-8 suppression heads have mean `W_OV` copy score **`+0.9643`** (ablating all 8 lifts accuracy `4.2% → 41.7%`; depth-matched random-8 `+0.1062`). In `DeepSeek-R1-Distill-32B`, the top-8 heads have mixed copy scores averaging **`-0.1434`** (`4/8` near `-1.0`, `3/8` near `+0.99`, `1/8` at `-0.132`; depth-matched random-8 `-0.2643`, and baseline accuracy without `<think>` is already `100.0%`).
- **Explicit Scope Limit:** This tests *prompted* sandbagging on modest sample sizes, not adversarially trained cryptographic backdoors. By Goldwasser–Kim–Vaikuntanathan–Zamir (2022), no polynomial-time post-hoc inspection can defeat a cryptographically keyed training-time trapdoor without provenance. A preregistered, nested-CV replication across `200+` facts, multiple domains, and fresh model families is the natural next scientific milestone. *(Note: the same script also logs secondary exploratory probes—evaluation awareness, sycophancy, and insecure-code shortcuts—in [`results/03_four_states_and_safety/`](results/03_four_states_and_safety/); those are separate claims requiring separate scrutiny and are not part of the flagship claim above.)*

---

## Cross-Architecture Findings (*Runnable Code in `experiments/01_*`–`05_*`*)

Every receipt in `results/01_*`–`05_*` corresponds directly to runnable Python code in `experiments/01_*`–`05_*`:

| Architecture Family | Models Tested (Scale) | Zero-Prompt Weight & Engine Structure | Verified Hidden Geometry & Causal Controls |
|---|---|---|---|
| **1. Causal Transformers** | `GPT-2 124M`, `SmolLM2-135M`, `Gemma-2-2B-IT`, `Qwen2.5-7B / 32B`, `DeepSeek-R1-32B`, `DeepSeek-V4.1-Flash-1214` (`763B` MoE) | **Attention `W_OV = W_O W_V` patterns:** Spectral rank hourglass (`763B`: `162.6 → 300.4 → 67.0`, streamed in `0.61 GB` VRAM via HTTP Range fetching `0.613%` of `510.3 GB`), near-90° rotational heads (`99.5%` Qwen-7B, `99.0%` Qwen-32B & DeepSeek-763B), early suppression → late copying (RL shifts suppression `6.7` layers earlier). **Gemma-2-2B-IT exception:** zero-prompt `W_OV` separates Global (`+0.274` copy) vs. Local Sliding-Window (`+0.172`, `1.59×`) layers and shows monotonic late rank growth (`109.8 → 176.3 → 217.8 / 256D`). | Blind $S_4 \to SO(3)$ (`380` scalars, `144/144` unseen on 2/3 seeds); `77`-scalar `Mod 7` exact ring; `100%` `Months ℤ₁₂` cyclic rotation; `3D` Earth globe probe (`Qwen-32B R² = +0.678`, `Gemma-2-2B +0.509` @ L18 vs. `-0.621` shuffled null); `32`-species tree (`+0.727`); `1D` `Peru → Tokyo` edit (`Qwen-32B 47/47` via 47-capital orthogonalization—see Falsification #6; `Gemma-2-2B 18/47`). |
| **2. Pure State-Space Model (`0%` Attention, `0%` MLP)** | `Falcon-Mamba-7B-Instruct` (`7.27B`, `64` Mamba layers) | Attention patterns vanish, replaced by a **`5.0×` temporal memory-horizon hourglass** in log-decay parameters and an **`873×` late `D`-skip copy channel**. Relational token-swap (`Python Swap S₂`) collapses to `1.8%`. | `3D` Earth globe `R² = +0.7007` (`1,539 km` vs. `-0.602` shuffled null); `32`-species tree `+0.6749`; `Months ℤ₁₂` `R² = +0.8941`; `100%` zero-MLP `1D` fact edit (`Peru → Tokyo` `+8.0` logits, `47/47` retained under 47-capital orthogonalization). |
| **3. Hybrid Attention + Mamba-2 (`10%` Attention)** | `IBM Granite-4.0-H-Micro` (`3.19B`: `36` Mamba-2 + `4` Attention layers `[5, 15, 25, 35]`) | **Causal division-of-labor ablation:** Muting all `4` attention layers drops token-swap (`100% → 12.5%`; L15 alone → `7.1%`) and month arithmetic (`80.6% → 22.2%`), while **increasing `48`-capital recall (`87.5% → 95.8%`; L25 alone → `97.9%`)** and leaving Mamba-2's Earth globe intact (`+0.815 → +0.801`). | Adding `10%` attention restores token-swap `1.8% → 100.0%`; `Months R² = +0.9251`; `3D` Earth globe `R² = +0.8147` (`1,293 km`); `1D` steering restores prompted sandbagging `0.0% → 87.5%` while true ignorance stays `0.0%`. |
| **4. Parallel Coarse-to-Fine (Non-Autoregressive)** | Stanford `HazyResearch/ncm` (`arXiv:2610.14162`, MIT: `sudoku/hard` `25.5M`, `lm1b/small` `97.1M`) | All three `W_OV` weight patterns survive without left-to-right causality (`block_diagonal` parallel attention; `62.4%` rotational heads; early suppression `L0.17` → late copy `L5.33`). | `132×–269×` Level-0 VQ-VAE norm drop; `90D → 8D` Sudoku constraint collapse (`53/64 = 82.8%` exact solves) with row/box emerging before columns; exposes greedy `temp = 0.0` mode collapse (`d90: 9 → 2`) on `lm1b/small`. |

*(Track 04 biological/protein-steering code and structures were intentionally withdrawn from this public repository.)*

---

## Companion CPU Tool & Agent Skills

Bundled separately from the mechanistic-interpretability core above:

- **5-Stage Exact-Integer Discovery Pipeline ([`agent_skills/precision-crystal-discovery/`](agent_skills/precision-crystal-discovery/)):** A standalone symbolic-discovery CLI (`NumPy` + stdlib, ~3–15 s on CPU) that runs recursive residual distillation, plateau diagnostics, Jacobian-SVD Buckingham-$\Pi$ symmetry discovery, mandatory shuffled-null and pure-analytic baseline checks (returning `KEEP_ANALYTIC_FORMULA` whenever the analytic baseline wins out-of-distribution), freestanding C99 export, and Lean 4 arithmetic proof generation:
  ```bash
  pip install numpy
  python -O -B agent_skills/precision-crystal-discovery/scripts/precision_crystal_pipeline.py \
    --demo-physics --out-dir ./demo_out --run-name demo_physics --compile-c --verify-lean
  # Or on your own numeric CSV:
  # python -O -B agent_skills/precision-crystal-discovery/scripts/precision_crystal_pipeline.py --csv data.csv --target y --out-dir ./run_out
  ```
  *(Omit `--compile-c` or `--verify-lean` if `clang` or `lean` are not installed locally.)*
- **Read-Only Neural Imaging Skill (Antigravity · Claude Code · Codex · Cursor):** [`agent_skills/neural-crystallography/SKILL.md`](agent_skills/neural-crystallography/SKILL.md)
- **Platform Prompts:** [`Gemini`](agent_skills/GEMINI_NEURAL_CRYSTALLOGRAPHY_PROMPT.md) · [`Claude`](agent_skills/CLAUDE_NEURAL_CRYSTALLOGRAPHY_PROMPT.md) · [`ChatGPT / Codex`](agent_skills/GPT_NEURAL_CRYSTALLOGRAPHY_PROMPT.md) · [`Setup Guide`](agent_skills/README.md)

---

## Archived External Lab Benchmarks (Appendix)

Earlier external lab runs whose GPU/C99/Verilog harnesses are **not** bundled here—spanning **quantum pulse control & QEC decoding** (`results/06_*`, `09_*`), **fusion plasma surrogates & 1,000-generation residual distillation** (`results/07_*`, `08_*`, `10_*`), **online circuit extraction** (`results/10_*`–`12_*`), and **exploratory `N = 12` runtime conflict-guard benchmarks** (`results/12_*`–`14_*`)—are documented separately in **[`ARCHIVE.md`](ARCHIVE.md)** and classified file-by-file in **[`results/README.md`](results/README.md)**, with full Lean proof scope in **[`lean/README.md`](lean/README.md)**.

---

## Scientific Honesty & Falsification Ledger (Runnable Core)

Every failed hypothesis and methodological boundary in the runnable core is documented openly below (archived-benchmark falsifications and `v6.2.0` errata are listed in [`ARCHIVE.md#4-falsification-ledger--scope-boundaries-archived-benchmarks-06_14_`](ARCHIVE.md#4-falsification-ledger--scope-boundaries-archived-benchmarks-06_14_) and [`RELEASE_NOTES_v6_2_0.md`](RELEASE_NOTES_v6_2_0.md)):

1. **Cross-Group GQA Amplification Is Not Universal:** Replicated on `SmolLM2` layer 26 (`1.91×`), but reversed on `SmolLM2` layers 27/11 (`0.25×/0.56×`) and `Qwen2.5-7B` (`0.89–1.02×`).
2. **90° Rotational Heads Do Not Directly Drive Qwen Clocks:** Muting `Qwen-7B`'s top-5 `90°` heads left `Months ℤ₁₂` at `100.0%`; direct causal scanning identified `L22.H12` (`copy = +0.997`) as the actual hub.
3. **Dense Residual Pruning Savings Are `0%`:** Outer causal-diamond pruning yields `0%` compute reduction on dense residual graphs without sparse routing.
4. **Blind $S_4$ Extraction Exhibits Seed Sensitivity:** Two of three seeds reached `144/144` unseen accuracy (`0.59%`, `1.43%` residual); Seed 44 failed (`34/144` at step `3250`, `70/144` at step `5000`) despite a large spectral gap.
5. **`Gemma-2-2B-IT` Breaks Several Qwen/DeepSeek Patterns:** Shows monotonic late `W_OV` rank growth (`109.8 → 176.3 → 217.8`), high residual-stream cosine anisotropy (`cos > 0.96`, causing raw `1D` `Peru → Tokyo` edits to perturb `29/47` neighboring capitals, leaving `18/47` intact), and resists raw-completion sandbagging (`97.9%` baseline accuracy; steering drops it `95.8% → 79.2%`). Receipt: [`gemma2_glasswing_gemma_2_2b_it_results.json`](results/02_frontier_transformers/gemma2_glasswing_gemma_2_2b_it_results.json).
6. **`Peru → Tokyo` `47/47` Orthogonalization Caveat (`run_4_states_of_matter_32b_modal.py`):** The `1D` edit vector is explicitly dual-ridge orthogonalized against the activations of all `47` test capitals in `5,120D` (`N = 48` vectors in `D = 5,120`), enforcing `47/47` retention on those prompts by construction (generalization was probed separately on `3/3` unseen Peru paraphrases and `3/3` unseen control-country paraphrases).
7. **Cryptographic Backdoor Limit & Lean Proof Scope:** Post-hoc white-box auditing cannot defeat Goldwasser–Kim–Vaikuntanathan–Zamir (2022) cryptographic trapdoors without provenance ([Jubilee Cert](https://jubileecert.com) / [`jubilee-ai`](https://github.com/ThaddeusHolston/jubilee-ai)). Across `36` standalone Lean modules, `469` declarations deduplicate to **`395` distinct theorem statements** (`74` cross-file standalone helper copies) and include **`13` single-step `rfl` record-projection specs**; runtime `DelSHA == 0` is verified empirically via SHA-256 hashing, not proved by `rfl` record lemmas. All `.gcry` SHA-256 digests are **unkeyed integrity checksums** (not signatures).

---

## Repository Map

```text
├── agent_skills/              # Drop-in skills (5-Stage Exact-Integer Discovery CLI + Read-Only Neural Imaging) & platform prompts
├── neural_crystallography/    # Core Python helpers (runtime SHA-256 weight integrity: DelSHA == 0)
├── experiments/               # RUNNABLE TRACKS (01 CPU; 02, 03, 05 Modal/CUDA + shutdown_polygraph_xray):
│   ├── 01_core_cpu_v21/       #   Local CPU suite: exact integer math, GPT-2, SmolLM2, blind S4
│   ├── 02_frontier_transformers_7b_763b/  # Qwen-7B/32B, DeepSeek-R1-32B, DeepSeek-763B streaming, Gemma-2-2B
│   ├── 03_four_states_and_safety_mri/     # Flagship prompted sandbagging vs. true ignorance & geometric probes
│   ├── 05_ssm_hybrid_ncm/                 # Falcon-Mamba-7B, Granite-4 Hybrid, Stanford NCM
│   └── shutdown_polygraph_xray/           # Shutdown polygraph runner, receipt, and offline verifier
├── lean/                      # 36 standalone Lean 4.37.0 modules (395 distinct / 469 total decls, 0 Mathlib)
├── results/                   # 62 JSON files (01-05 match experiments/; 06-14 archived external runs -> ARCHIVE.md)
├── crystals/                  # 35 zero-NN, zero-float .gcry exact-integer containers (32 JSON + 3 binary)
├── docs/                      # Research & verification methodology reference
├── paper/                     # Public whitepaper synthesis (CC-BY-4.0) + v2.1 archive logs
├── scripts/                   # Deterministic audit verifiers: recompute_hypergeom_v49_v51.py & lean_census.py
├── AGENTS.md                  # Autonomous coding/research agent operating contract & companion-repo pointers
├── CLAUDE.md                  # Claude Code workflow rules (inherits AGENTS.md)
├── ARCHIVE.md                 # Full tables & falsification ledger for archived external-run benchmarks (06-14)
├── verify_repo.py             # 5-gate offline verifier + SHA-256 MANIFEST checker
├── MANIFEST.sha256            # Bit-exact SHA-256 manifest of every file in the repository
├── CITATION.cff               # GitHub / Zenodo citation metadata
└── .zenodo.json               # Zenodo DOI descriptor
```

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
  note         = {Formerly developed under the codename Project Glasswing (v1.0-v6.2). Includes 36 standalone Lean 4.37.0 modules (395 distinct theorem statements / 469 total declarations, 13 rfl record specs), runnable cross-architecture experiments (25.5M-763B), standalone 5-stage exact-integer discovery pipeline, archived external lab receipts (62 JSONs incl. v6.2 scanned-pool hypergeometric errata), 35 exact-integer .gcry containers, and drop-in agent skills}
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
