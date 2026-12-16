# Project Glasswing v1.0.0 — First Public Release & Evidence Ledger

**Author:** Thaddeus Holston (Jellyball LLC d/b/a Jubilee Cert)  
**Release Date:** December 16, 2026  
**Code License:** MIT (`LICENSE`) · **Paper, Receipts & mmCIF Data:** CC-BY-4.0 (`LICENSE-DATA-PAPER`)

---

## Release Highlights

1. **Signed Flagship Preprint (`paper/v3_0/glasswing_v3_0_preprint.pdf` + complete LaTeX sources):**
   Unifies formal exact-readout theory, CPU-replayed dissection and blind non-Abelian crystallization, and five-paradigm Neural Crystallography from `25.5M` to `763B` parameters—with `100%` auto-generated `\obs{...}` numerical macros (`numbers_v3_0.tex`, zero hand-typed drift).
2. **Formal Lean 4 Kernel (`45` Verified Theorems, Zero Warnings, Standard Axioms Only):**
   - [`lean/GlasswingCoreV21.lean`](lean/GlasswingCoreV21.lean): `40` verified theorems (exact integer `MW-E6` accumulation, Alexandrov causal-diamond filtering, `DelSHA == 0` serving projection, Ville anytime admission, oracle-alphabet separation, blind group-homomorphism gauge invariance, and tangent SNR scaling).
   - [`lean/GlasswingCoreV3.lean`](lean/GlasswingCoreV3.lean): Byte-identical `40`-theorem `v2.1` prefix + `5` new Pure-Init theorems (`factor_transfer`, `gram_isometry`, `protected_shift`, `residual_transport`, `decay_denominator`), kernel-checked under `lean -DwarningAsError=true` (`leanprover/lean4:v4.36.0`).
3. **Five Neural Paradigms Verified (`32` JSON Receipts + `10` All-Atom mmCIF Files):**
   - **Paradigm 1 — Causal Transformers (`124M → 763B`):** `GPT-2 124M`, `SmolLM2-135M`, `Qwen2.5-7B/32B`, `DeepSeek-R1-Distill-32B`, and `DeepSeek-V4.1-Flash-1214` (`763B` MoE streamed via HTTP Range at `3.1279 / 510.29 GB` = `0.613%` in `0.61 GB` VRAM).
   - **Paradigm 2 — Bidirectional Protein AI + All-Atom 3D Diffusion:** `ESM-2 650M/3B` + `Boltz-2 v2.2.1` (MIT) on human cardiac `PKP2` (`Q99959`, `AF-Q99959-F1`, `35` ClinVar ARVC variants). Independent 6-decimal coordinate verification confirms cross-repeat rescue salt bridges (`p.H733D+A691R`: `2.926176 Å NH1–OD2`; `p.C796R+A836E`: `2.271161 Å NE–OE2`) versus non-bridging reach control (`p.H733D+A691T`: `4.867637 Å OG1–OD1`).
   - **Paradigm 3 — `0%`-Attention / `0%`-MLP Pure SSM (`Falcon-Mamba-7B`):** SSM Law 4 (`4.98×` temporal decay extrema ratio), `872.79×` late `D`-skip ratio, `3D` Earth Globe `R² = 0.7007` (`1,539.0 km`), and `100%` zero-MLP `1D` fact surgery (`47/47` retained), while `Python Swap S₂` drops to `1.8%`.
   - **Paradigm 4 — `10%`-Attention + `90%`-Mamba-2 Hybrid (`IBM Granite-4.0-H-Micro`):** Causal 2-Organ Ablation: muting all `4` attention layers `[5, 15, 25, 35]` collapses `Python Swap` (`100.0% → 12.5%`) and `Months ℤ₁₂` (`80.6% → 22.2%`), while raising `48` World Capitals (`87.5% → 95.8%`) and preserving Mamba-2's `3D` Earth Globe (`0.8147 → 0.8007`), contrasted against depth-matched 4-Mamba-2 removal (`37.5% / 62.5% / 87.5%`).
   - **Paradigm 5 — Non-Autoregressive Parallel NCM (`Stanford HazyResearch/ncm`, MIT):** Parallel `W_OV` laws survive zero left-to-right causality; `132.3×` / `269.3×` Level-0 VQ-VAE norm cliffs; `sudoku/hard` solves `53/64` (`82.8%`) with cell `d₉₀` collapsing `90 → 8`; `lm1b/small` `d₉₀` collapses `9 → 2`.
   - **Apollo Safety MRI (`32.8B` Instruct vs. `DeepSeek-R1-32B` & `Granite-4`):** Hidden `3D` Earth Globe `R² = 0.8772` at `L50` inside sandbagging prompts; `1D` Truth Serum flips held-out accuracy `4.2% → 100.0%` (`Granite-4`: `0.0% → 87.5%`) while Random stays `8.3%` and True Ignorance stays `4.2%` (`0.0%` in `Granite-4`).
4. **Standalone Zero-Dependency Visualizers:**
   - [`visualizers/glasswing_neural_microscope.html`](visualizers/glasswing_neural_microscope.html) (`v2.4`, `15` tabs across all 5 paradigms).
   - [`visualizers/pkp2_boltz2_salt_bridge_3d_viewer.html`](visualizers/pkp2_boltz2_salt_bridge_3d_viewer.html) (interactive 3D atomic viewer for the Boltz-2 `PKP2` rescue bridges).

---

## Independent Atomic Coordinate Verification (Boltz-2 mmCIF)

| Fold Structure | Atom Pair | Polar Distance (Å) | Cα–Cα (Å) | WT Cα–Cα (Å) |
|---|---|---:|---:|---:|
| `06_RESCUE_H733D_A691R_boltz2.cif` | `NH1–OD2` | `2.926176` | `6.263922` | `5.705820` |
| `07_RESCUE_H733D_A691T_boltz2.cif` | `OG1–OD1` | `4.867637` | `6.179443` | `5.705820` |
| `09_RESCUE_C796R_A836E_boltz2.cif` | `NE–OE2` | `2.271161` | `8.513829` | `7.554696` |

---

## Agur's-Law Scientific Honesty & Limitations Summary

All falsifications, seed failures, and formal boundaries are reported prominently in the manuscript and preserved in this release:

- **S3 Noise Boundary:** Exact Hankel–Vandermonde moment recovery drops from `100/100` at `+0.49` ticks to `0/100` at `+0.51` ticks; signed hit splitting retains `100/100` at `+0.51` ticks.
- **GQA Non-Universality:** Cross-vs-within KV-group interaction ratios (`1.905`, `0.250`, `0.559` across SmolLM2 layers `26, 27, 11`) falsify a uniform query-group ordering law.
- **Blind `S₄` Extraction Seed Sensitivity:** Seeds `42` and `43` achieved `144/144` unseen accuracy; Seed `44` scored `34/144` at step `3250` (`70/144` at step `5000`) despite a large spectral gap.
- **Granite-4 Double-Cut Cell & R1 Safety Ceiling:** Missing joint attention+Mamba double-cut cells leave cross-organ interaction unisolated; `DeepSeek-R1-32B` starts at `100%` on instructed geo sandbagging without `<think>`, and prompt-classifier AUROCs do not establish general intent detection.
- **Biological Research Disclaimer:** All `PKP2` / ARVC analyses and Boltz-2 3D structural predictions (`4.757 / 2.249 / 6.169 Å` full-chain RMSD; `1.091 / 1.193 / 0.724 Å` core RMSD) are exploratory computational hypotheses requiring wet-lab experimental validation and are **not** clinical or medical advice.
- **Cryptographic Backdoor Boundary:** Under Goldwasser–Kim–Vaikuntanathan–Zamir (2022), no polynomial-time post-hoc auditor can rule out cryptographically keyed training backdoors without end-to-end provenance (`Jubilee Cert`).

---

## Origin & Inspiration

- **Naming (*Greta oto*):** Inspired by [*Glasswing Butterflies: Mirroring the Maker*](https://answersingenesis.org/answers/magazine/v15-n3/creation-display/mirroring-the-maker/) (*Answers* Magazine, Vol. 15, No. 3) — transparent nanostructured wings as an emblem for non-destructive (`DelSHA == 0`) neural transparency.
- **Motivation:** Answering the challenge highlighted by Anthropic CEO Dario Amodei on CBS's *60 Minutes* ([official CBS News transcript](https://www.cbsnews.com/news/anthropic-ceo-dario-amodei-on-promises-and-perils-of-ai-60-minutes-transcript/)): moving AI from *"growing a plant"* toward measurable, formally verified engineering.

---

## Offline Verification Command

```bash
python -O -B verify_repo.py
```

Checks Python AST syntax, zero credential/local-path leaks, all `32` JSON receipts (`DelSHA == 0` & 5-paradigm invariants), independent Boltz-2 mmCIF distances, live Lean 4 `-DwarningAsError=true` compilation on both kernels, and bit-exact SHA-256 `MANIFEST.sha256` verification.
