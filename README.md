# Project Glasswing — Neural Crystallography Across Five Paradigms (25M to 763B)

[![License: MIT](https://img.shields.io/badge/Code_License-MIT-006B67.svg)](LICENSE)
[![Data & Paper: CC-BY-4.0](https://img.shields.io/badge/Paper_%26_Data-CC--BY--4.0-006B67.svg)](LICENSE-DATA-PAPER)
[![Lean 4 Verified](https://img.shields.io/badge/Lean_4-40%2B_Theorems_Verified-1E40AF.svg)](lean/README.md)
[![DelSHA == 0](https://img.shields.io/badge/Weight_Integrity-DelSHA_%3D%3D_0-15803D.svg)](glasswing/delsha.py)
[![Verify Gate](https://img.shields.io/badge/Offline_Audit-6%2F6_Gates_Pass-0F766E.svg)](verify_repo.py)

**Project Glasswing** is a non-destructive (`DelSHA == 0`) interpretability instrument backed by a **Lean 4–verified exact-readout and accumulation kernel** (`45` kernel theorems certifying the mathematical readout, accumulation, and gauge invariants; all empirical measurements and falsifications are documented separately with cryptographic receipts). Across five distinct neural architectures from **25.5M to 763B parameters**, it separates **architecture-independent internal geometry** (*States of Neural Matter*: group crystals, curved manifolds, 1D fact wires, and causal/safety structure) from **architecture-specific engine mechanics**.

> **Author & Contact:** Thaddeus Holston (Jellyball LLC d/b/a Jubilee Cert) · **Email:** `thaddeusholston@gmail.com` · [Open an Issue](https://github.com/ThaddeusHolston/glasswing/issues)  
> **Code:** MIT License (`LICENSE`) · **Manuscripts, Receipts & mmCIF Data:** CC-BY-4.0 (`LICENSE-DATA-PAPER`) · **Third-Party Notices:** [`NOTICE`](NOTICE) & [`LICENSES/UPSTREAM_ATTRIBUTIONS.md`](LICENSES/UPSTREAM_ATTRIBUTIONS.md) *(no third-party model checkpoints are redistributed).*

---

## Plain-English Summary (30 Seconds)

Modern neural networks are treated like black boxes, and different architectures (Transformers, Mamba state-space models, protein encoders, parallel coarse-to-fine models) look completely unrelated on paper. **Project Glasswing** probes frozen models without altering a single weight bit (`DelSHA == 0`) and asks two concrete questions:

1. **What stays the same across every architecture?**  
   Whether a model uses attention, zero-attention Mamba SSMs, bidirectional protein encoders, or parallel coarse-to-fine attention, it builds the *same* low-dimensional geometric structures for structured knowledge: tiny exact group/clock rings (`77–380` scalars), curved manifolds (a `3D` Earth globe in LLMs and a `4.15 Å` 3D protein fold in `ESM-2`), and near-1D fact wires that can be steered without disturbing `47/47` neighboring facts.
2. **What changes when you swap the engine?**  
   Three zero-prompt weight-space laws (`W_OV` rank hourglass, `~90°` rotational heads, early anti-copy → late copy) appear across attention transformers from `124M` to `763B` (and protein transformers), vanish in `0%`-attention Mamba-7B (replaced by a temporal decay hourglass + late `D`-skip valve), and split cleanly into a two-organ division of labor in `10%`-attention hybrid models (`Granite-4`).

Every positive result is paired with a prominent **Agur's-Law Falsification Ledger** (see below) documenting every hypothesis that failed, every seed failure, and every theoretical boundary—including the Goldwasser et al. (2022) cryptographic backdoor limit.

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

**3. Open the Interactive Visualizers Locally (zero server or internet needed):**
- [`visualizers/glasswing_neural_microscope.html`](visualizers/glasswing_neural_microscope.html) — `15`-tab interactive atlas across all 5 neural paradigms (`25M → 763B`).
- [`visualizers/pkp2_boltz2_salt_bridge_3d_viewer.html`](visualizers/pkp2_boltz2_salt_bridge_3d_viewer.html) — interactive 3D viewer of the Boltz-2 cardiac `PKP2` rescue salt bridges (`2.926 Å` & `2.271 Å`).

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
- **Causal `0.31%` Sabotage Heads (`8/2,560`):** `Qwen-32B` executes sandbagging via `+0.964` Copy heads (`4.2% → 41.7%`), whereas RL-distilled `DeepSeek-R1-32B` shifts them to `-1.00` Anti-Copy heads.
- **Eval-Awareness & Pre-Code Guardrail:** `AUROC = 1.000` Eval-Awareness; `AUROC = 0.9688` Sycophancy Lie Polygraph (`R1` caves `81.2%` without `<think>`); Pre-Code security `AUROC = 0.781 / 0.797` + live causal `sha256 → PBKDF2-HMAC-SHA256` upgrade.
- **Cryptographic Honesty Boundary:** Under Goldwasser–Kim–Vaikuntanathan–Zamir (2022), no polynomial-time post-hoc microscope can detect a cryptographically keyed training backdoor without the key. Post-hoc **Glasswing MRI** therefore pairs with **Jubilee Cert** (`DelSHA == 0`, `MW-E6`, signed provenance).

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

### Interactive Zero-Dependency Visualizers

Open directly in any browser (no server or internet required):
- [`visualizers/glasswing_neural_microscope.html`](visualizers/glasswing_neural_microscope.html) — Interactive Neural Microscope `v2.4` (`15` Tabs covering all 5 neural paradigms, `25M → 763B`).
- [`visualizers/pkp2_boltz2_salt_bridge_3d_viewer.html`](visualizers/pkp2_boltz2_salt_bridge_3d_viewer.html) — Interactive 3D Atomic Viewer of the Boltz-2 `2.926 Å` `p.H733D + A691R` and `2.271 Å` `p.C796R + A836E` cardiac `PKP2` rescue salt bridges.

---

## Repository Map

```text
├── glasswing/                 # Core Python helpers (DelSHA == 0 hashing, zero-dep mmCIF verifier)
├── lean/                      # Pure-Init Lean 4 formal proof kernel (40+ theorems, 0 warnings)
├── paper/                     # Verified v2.1 archive + v3.0 drop-in sync (`paper/sync_v3_0.py`)
├── experiments/
│   ├── 01_core_cpu_v21/       # Local CPU suite: exact MW-E6, S1-S4, GPT-2, SmolLM2, S4, Savant
│   ├── 02_frontier_transformers_7b_763b/  # Qwen-7B/32B, DeepSeek-R1-32B, DeepSeek-763B streaming
│   ├── 03_four_states_and_safety_mri/     # 4 States of Neural Matter, Apollo Safety MRI, Phase-2 Geode
│   ├── 04_bio_pkp2_esm2_boltz2/           # ESM-2 650M/3B, Jubilee Savant Bio, Boltz-2 3D validation
│   └── 05_ssm_hybrid_ncm/                 # Falcon-Mamba-7B, Granite-4 Hybrid, Stanford NCM
├── results/                   # Immutable SHA-256-verified JSON receipts + 10 all-atom mmCIF files
├── visualizers/               # Standalone zero-dependency HTML visualizers
├── LICENSES/                  # Upstream model & biological database attributions
├── verify_repo.py             # 6-gate offline verifier + SHA-256 MANIFEST checker
├── MANIFEST.sha256            # Bit-exact cryptographic manifest of every file
├── CITATION.cff               # GitHub / Zenodo citation metadata
└── .zenodo.json               # Zenodo DOI minting descriptor
```

---

## Agur's-Law Scientific Honesty & Falsification Ledger

Every falsified hypothesis and physical limit is documented openly alongside positive findings:
1. **Universal Cross-Group GQA Amplification Falsified:** Replicated on `SmolLM2` L26 (`1.91×`), reversed on `SmolLM2` L27/L11 (`0.25×/0.56×`) and `Qwen2.5-7B` (`0.89–1.02×`).
2. **Pure `90°` Oscillators Do Not Directly Drive Qwen Clocks:** Muting `Qwen-7B`'s top-5 `90°` heads left `Months ℤ₁₂` at `100.0%`; direct causal scanning identified `L22.H12` (`copy = +0.997`) as the true Time-Continent hub.
3. **Dense Residual Alexandrov Pruning Is `0%`:** Certified outer-filter pruning yields `0%` savings on dense residual graphs without sparse routing.
4. **Blind $S_4$ Extraction Exhibits Seed Sensitivity:** Two of three seeds reached `144/144` unseen (`0.59%`, `1.43%` residual); Seed 44 failed (`34/144` at step `3250`, `70/144` at step `5000`) despite a large spectral gap.
5. **Boltz-2 `PKP2` Reach Boundary & Clinical Disclaimer:** `A691T` (`4.868 Å`) fails to bridge `ASP733`, proving sidechain geometry matters (`A691R` bridges at `2.926 Å`). All `PKP2` structural predictions are exploratory computational hypotheses requiring wet-lab experimental validation and are **not** clinical advice.
6. **Cryptographic Backdoor Horizon:** Post-hoc white-box auditing cannot defeat Goldwasser–Kim–Vaikuntanathan–Zamir (2022) cryptographic trapdoors without training/inference provenance (`Jubilee Cert`).
7. **Gemma-2-2B-IT (`unsloth/gemma-2-2b-it`) Architectural Qualifications:** Unlike `Qwen`/`DeepSeek`, `Gemma-2-2B-IT` (`dh = 256`, alternating sliding-window/global attention + soft-capping) shows monotonic late `W_OV` rank growth (`109.8 → 176.3 → 217.8`), high residual-stream template anisotropy (`cos > 0.96` gate trips `29/47` neighboring capitals → `18/47` retained on raw `1D` `Peru → Tokyo` surgery), and resists raw-completion sandbagging (`97.9%` surface acc, leaving no suppression delta for the `1D` Truth Serum to reverse; `95.8% → 79.2%`). Receipt: [`results/02_frontier_transformers/gemma2_glasswing_gemma_2_2b_it_results.json`](results/02_frontier_transformers/gemma2_glasswing_gemma_2_2b_it_results.json).

---

## Origin & Inspiration

- **Why "Glasswing":** Named after the Central American glasswing butterfly (*Greta oto*), whose nanostructured transparent wings allow light to pass cleanly through—inspired by [*Glasswing Butterflies: Mirroring the Maker*](https://answersingenesis.org/answers/magazine/v15-n3/creation-display/mirroring-the-maker/) (*Answers* Magazine, Vol. 15, No. 3; [Kids Answers edition](https://kidsanswers.org/glasswing-butterflies-mirroring-maker/)). Project Glasswing aims for the same non-destructive transparency inside neural networks (`DelSHA == 0`).
- **The Scientific Motivation:** Directly motivated by the central open challenge articulated by Anthropic CEO Dario Amodei on CBS's *60 Minutes* ([official CBS News transcript](https://www.cbsnews.com/news/anthropic-ceo-dario-amodei-on-promises-and-perils-of-ai-60-minutes-transcript/)): *"We don't know how they work, right? It's a little bit more like growing a plant than it is like designing a bridge… We don't know what's going on inside them."*

---

## Citation

```bibtex
@software{holston2026glasswing,
  author       = {Holston, Thaddeus},
  title        = {{Project Glasswing: Neural Crystallography Across Five Paradigms (25M to 763B)}},
  year         = 2026,
  publisher    = {Jellyball LLC d/b/a Jubilee Cert},
  version      = {1.0.0},
  license      = {MIT},
  note         = {Formal Lean 4 verification kernel, five-paradigm DelSHA==0 receipts, and Boltz-2 3D atomic artifacts}
}
```
