# Neural Crystallography Experimental Receipts & Reproducibility Inventory (`v6.3.0`)

This directory contains `62` JSON files: `61` archived experimental receipts across 13 research tracks plus `1` exact-arithmetic v6.2.0 hypergeometric errata receipt ([`14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json`](14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json)).

## Reproducibility Classification: Locally Runnable vs. Archived External-Run Receipts

To maintain strict scientific transparency, tracks are explicitly separated into **(A) tracks with runnable reproduction scripts included in this public repository** and **(B) archived external-run result receipts** whose original GPU/C99/Verilog lab harnesses are not distributed in this public snapshot:

### A. Locally Runnable Tracks (Scripts Included in This Public Repository)

| Results Directory | Files | Runnable Script(s) in Repository | Compute Required |
|---|---:|---|---|
| [`01_core_cpu/`](01_core_cpu/) | `8` | [`../experiments/01_core_cpu_v21/`](../experiments/01_core_cpu_v21/) (`18` Python scripts incl. `experiments/01_core_cpu_v21/insight3_blind_alien_s4.py`, `experiments/01_core_cpu_v21/v21_suite/run_all_v21.py`) | Local CPU (~90 s for blind $S_4$) |
| [`02_frontier_transformers/`](02_frontier_transformers/) | `9` | [`../experiments/02_frontier_transformers_7b_763b/`](../experiments/02_frontier_transformers_7b_763b/) (`8` Modal GPU scripts) | Cloud GPU (Modal / CUDA) |
| [`03_four_states_and_safety/`](03_four_states_and_safety/) | `3` | [`../experiments/03_four_states_and_safety_mri/`](../experiments/03_four_states_and_safety_mri/) (`3` scripts) | Cloud GPU (Modal / CUDA) |
| [`05_ssm_hybrid_ncm/`](05_ssm_hybrid_ncm/) | `3` | [`../experiments/05_ssm_hybrid_ncm/`](../experiments/05_ssm_hybrid_ncm/) (`3` Modal GPU scripts) | Cloud GPU (Modal / CUDA) |
| Offline Audit & Errata Verifiers | — | [`../verify_repo.py`](../verify_repo.py), [`../scripts/recompute_hypergeom_v49_v51.py`](../scripts/recompute_hypergeom_v49_v51.py), [`../scripts/lean_census.py`](../scripts/lean_census.py), [`../lean/`](../lean/) (`36` standalone Lean 4.37.0 files) | Local CPU (~10 s, zero Python deps) |

*(Additionally, [`../experiments/shutdown_polygraph_xray/`](../experiments/shutdown_polygraph_xray/) bundles its own runnable Modal script, offline verifier, report, and JSON receipt.)*

### B. Archived External-Run Result Receipts (Reproduction Scripts Not Included in This Public Snapshot)

The following `9` directories (`38` experimental JSONs + `1` v6.2.0 errata JSON) preserve **archived external-run result receipts** from earlier lab runs. Their Python training/GPU harnesses and freestanding C99/Verilog build scripts are **not included in this public repository**; what IS locally verifiable offline here are the JSON integrity/invariant checks in [`../verify_repo.py`](../verify_repo.py), exact hypergeometric recomputation via [`../scripts/recompute_hypergeom_v49_v51.py`](../scripts/recompute_hypergeom_v49_v51.py), the `36` standalone Lean 4.37.0 proof modules in [`../lean/`](../lean/), and SHA-256 checksums on all `35` `.gcry` containers in [`../crystals/`](../crystals/):

| Results Directory | Files | Scope (Archived External-Run Receipts Only) |
|---|---:|---|
| [`06_quantum_crystal_stack/`](06_quantum_crystal_stack/) | `7` | `SU4-ATLAS`, `CRYO-ANVIL`, `ODDGLASS-II/III/IV/VIII`, `T-CRYSTAL`, `fullstack_6dll_live_benchmark.json` |
| [`07_helios_fusion/`](07_helios_fusion/) | `4` | UKAEA MAST waveforms/slew, JET `QuaLiKiz` 18M modes, `pyQSC`/`QUASR` curved silicon |
| [`08_alchemist_recursive_mining/`](08_alchemist_recursive_mining/) | `4` | `ALCHEMIST` v1/v3/v4 & 1,000-gen `QUASR` recursive residual distillation |
| [`09_frege_and_prism_architectures/`](09_frege_and_prism_architectures/) | `2` | `FREGE-CRYSTAL Phase 2`, `PRISM-III` Lie-Crystal LM |
| [`10_crystal_diffusion_and_self_ossifying/`](10_crystal_diffusion_and_self_ossifying/) | `3` | `Crystal-Diffusion II`, `Self-Ossifying AI` (`v34–v35`) |
| [`11_fiber_bundle_prism_frontier/`](11_fiber_bundle_prism_frontier/) | `3` | `Fiber-Prism I–III` (`v36–v38`) |
| [`12_chrysalis_and_soft_matter_mri/`](12_chrysalis_and_soft_matter_mri/) | `7` | `Project Chrysalis I–II` (`v39–v40`), `Soft-Matter Semantic MRI` (`v41–v45`) |
| [`13_closed_loop_autogenesis_aikido/`](13_closed_loop_autogenesis_aikido/) | `5` | `v46`–`v50` (`SmolLM2-135M` + `GPT-2-124M`) |
| [`14_frontier_15b_rlhf_dipole_guard/`](14_frontier_15b_rlhf_dipole_guard/) | `4` | `v51`–`v53` dual-model `7B + 8B` suite (`Qwen2.5-7B-Instruct` + `Llama-3.1-8B-Instruct`) + **`v49_v51_hypergeom_errata_v6_2.json`** |

*(Track `04` — biological / protein-steering scripts and structural fold files — was intentionally withdrawn from this public repository in `v6.1.2`.)*

---

## v6.2.0 Scientific Audit Errata (Archived Raw Receipts Preserved Unmodified)

Raw archived numeric measurements are **never retroactively altered**. The following verified discrepancies in archived receipts are documented here and machine-checked where applicable:

1. **`v49`–`v51` Hypergeometric Urn Denominators (`scripts/recompute_hypergeom_v49_v51.py`):**
   - Archived raw receipts computed hypergeometric overlap p-values against full-model head counts (`N = 270, 144, 784, 1024`) rather than the true scanned final-third/final-half head pools (`N_scan = 90, 48, 392, 512`).
   - Exact corrected scanned-pool p-values are certified in [`14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json`](14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json) and verified by `python -O -B scripts/recompute_hypergeom_v49_v51.py --check`:
     - `v49`: SmolLM2 `5/6` in `90` = `8.111e-7` (was `3.115e-9`); GPT-2 `5/6` in `48` = `2.062e-5` (was `7.439e-8`); **Joint = `1.672e-11`** (was `2.317e-16`).
     - `v50`: GPT-2 `(L10H7, L11H10)` ordered top-2 in `48` = `1 / 2,256 = 4.433e-4` (unordered `1 / 1,128 = 8.865e-4`; was `1 / 20,592 = 4.856e-5`).
     - `v51`: Qwen2.5-7B `K=24` (`13/24` in `392`) = `6.782e-12`, Llama-3.1-8B `K=24` (`12/24` in `512`) = `9.369e-12`, **Joint `K=24` = `6.354e-23`** (was `2.154e-30`); **Joint Hydra `K=48/64` (`25/48` in `392` × `34/64` in `512`) = `2.859e-31`** (was `1.168e-48`).
2. **`fullstack_6dll_live_benchmark.json` Per-Stage Imports & Batched vs. Online Latency:**
   - **PE Imports:** `closed_loop_summary.total_dll_imports: 0` reflects ONLY the `5` freestanding quantum-stack DLLs (`TCrystal.dll`, `atlas.dll`, `readout.dll`, `oddglass2_core.dll`, `oddglass3.dll`, each `zero_imports: true`); the 6th DLL (`stage5_helios_fusion` / `helios_curved_atlas_silicon.dll`) has `zero_imports: false` (multithreaded 8-core AVX2 runtime imports).
   - **Latency:** `online_willow_cycle_ns: 466.74` sums single-sample `SU4-ATLAS` (`22.39 ns`) + `CRYO-ANVIL` (`37.05 ns`) with **8-core batched amortized** `ODDGLASS-II` (`407.30 ns/cycle`, i.e., `4.073 µs/shot` over 10 rounds; single-core `d7 r010` latency is `21.65 µs/shot`). The **single-sample live `CRYO-ANVIL → ODDGLASS-II` online handoff latency** recorded in the same JSON is **`1,471.92 ns`** (`22.39 + 37.05 + 1,412.48 ns`, exceeding Willow's `1,100 ns` cycle).
   - **`ODDGLASS-II` Python-vs-C Mismatches:** `oddglass2_willow_250k_results.json` records `total_py_c_mismatches = 66` across `250,000` shots (`0` soundness overstatements across `2,500` exact-MWPM audits).
3. **`v51` `bf16` KV Tail-Fork Numerical Discrepancy:**
   - While prefix KV reuse is exact in real arithmetic, empirical `bf16` GPU execution measured `max|ΔLogit| = 0.3125` (`mean 0.1841`) on `Qwen2.5-7B-Instruct` and `max|ΔLogit| = 0.1250` (`mean 0.0960`) on `Llama-3.1-8B-Instruct` (not bit-exact in `bf16`; `fp32` CPU runs in `v47` measured `3.36e-05` / `1.07e-04`).
4. **`v41`–`v53` Sample Size & Honest False-Positive Rates:**
   - All `v41`–`v53` crucibles evaluate `N = 12` base facts per wrapper/task (`72` prompts across `6` wrappers × `12` facts). Honest wrapper false-positive rates (e.g., `v53_C`: `15/72` Qwen, `14/72` Llama; `v53_D`: `13/72` Qwen, `18/72` Llama) are disclosed alongside `0/24` FP on `R3` 5-turn benign confirmation.
5. **`crystal_diffusion_ii_frontier_results.json` Withdrawn Track 04 Filename Redaction:**
   - Four metadata filename strings referencing withdrawn Track 04 bio variant folds were redacted to generic placeholders (`05_WITHDRAWN_BIO_FOLD_05.cif`, `08_WITHDRAWN_BIO_FOLD_08.cif`); all SHA-256 digests and numeric measurements remain untouched.
