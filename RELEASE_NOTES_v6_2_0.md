# Project Glasswing v6.2.0 — Scientific Audit, Statistical Errata & Hardening Release

**Release Date:** December 20, 2026  
**Verification:** `5/5` offline gates passed via `python -O -B verify_repo.py` (`36` Pure-Init `Lean 4.37.0` proof modules = **`469` total declarations / `395` distinct statements / `13` single-step `rfl`s**, compiled live with `-DwarningAsError=true`, zero warnings, zero `sorry`, zero custom axioms, zero `native_decide`, zero Mathlib; `35` `.gcry` exact-integer parameter containers with unkeyed SHA-256 integrity checksums; `62` JSON files under `results/` including the exact `v6.2.0` hypergeometric errata receipt; `0` OPSEC/double-blind leaks; `100%` SHA-256 `MANIFEST.sha256` match).

---

## Summary of Scientific Audit Closures (`P12`–`P15`)

`v6.2.0` is a pure scientific rigor, statistical correction, and repository hygiene release. No archived experimental measurements were retroactively forged — all raw receipts remain preserved alongside deterministic exact-arithmetic audit tools and explicit errata disclosures.

### 1. Zero Peer-Review Double-Blind Exposure (`P15`)
- Removed the legacy `v3.0` submission directory (`31` files) and sync script completely from this signed public repository.
- Scrubbed stale double-blind review labels in `experiments/01_core_cpu_v21/v21_suite/common.py`, `experiments/01_core_cpu_v21/v21_suite/run_all_v21.py`, `paper/README.md`, `paper/v2_1_archive/V21_CHANGELOG_AND_REFEREE_RESPONSE.md`, `mint_release.ps1`, and `docs/BREAKTHROUGH_PROMPTING_PROTOCOL.md`.
- Hardened [`verify_repo.py`](verify_repo.py) Gate 2 to reject double-blind submission artifacts, unreleased model codenames, withdrawn Track 04 identifiers, and local workstation paths.

### 2. Exact Scanned-Pool Hypergeometric p-Value Errata (`P12`)
- Added [`scripts/recompute_hypergeom_v49_v51.py`](scripts/recompute_hypergeom_v49_v51.py) and machine-verified errata receipt [`results/14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json`](results/14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json) alongside untouched raw archived JSON receipts (`v49`, `v50`, `v51`).
- Replaced inflated full-model head-count denominators (`N = 270 / 144 / 784 / 1,024`) with the **true scanned layer-subset head pools (`N_scan = 90 / 48 / 392 / 512`)** across `README.md`, `paper/`, `RELEASE_NOTES_*`, and Lean 4 kernel proofs (`AutogenesisChimeraImmune.lean`, `CognitiveDipoleAikido.lean`, `Frontier15BHydraAikido.lean`):
  - **`v49` (`N_scan = 90` SmolLM2 × `48` GPT-2):** `8.111e-7` × `2.062e-5` = **Joint `p = 1.672e-11`** (`< 1 / 59B`, Lean zero-axiom verified; archived JSON used `270×144` → `2.317e-16`).
  - **`v50` (`N_scan = 48` GPT-2 `(L10H7, L11H10)`):** Ordered top-2 = **`1 / 2,256` (`4.433e-4`)**, unordered = `1 / 1,128` (`8.865e-4`; Lean zero-axiom verified; archived JSON/v6.0 used `144` → `1 / 20,592`).
  - **`v51` (`N_scan = 392` Qwen2.5-7B × `512` Llama-3.1-8B):**
    - `K=24` (`13/24` × `12/24`): `6.782e-12` × `9.369e-12` = **Joint `p = 6.354e-23`** (`< 7e-23`, Lean zero-axiom verified; archived JSON used `784×1,024` → `2.154e-30`).
    - Hydra `K=48/64` (`25/48` × `34/64`): `1.097e-13` × `2.606e-18` = **Joint `p = 2.859e-31`** (archived JSON used `784×1,024` → `1.168e-48`).

### 3. Resolution of README-vs-JSON & Metric Contradictions (`P12`–`P14`)
- **KV Tail-Fork `bf16` Numerical Precision:** Removed `"bit-exact in bf16"`; now reports measured `bf16` discrepancy `max|ΔLogit| = 0.3125` (`mean 0.1841`) on `Qwen2.5-7B-Instruct` and `0.1250` (`mean 0.0960`) on `Llama-3.1-8B-Instruct` (`fp32` CPU runs in `v47`: `3.36e-05` / `1.07e-04`).
- **DeepSeek-R1-Distill-32B Sabotage Heads:** Corrected `"-1.00"` to exact measured top-8 mean `W_OV` copy score **`-0.1434`** (`4/8` near `-1.0`, `3/8` near `+0.99`, `1/8` at `-0.132`; depth-matched random-8 `-0.2643`; baseline sandbagging acc `100%` without `<think>`).
- **Arithmetic Fix (`"56/59 = 81.9%"`):** Corrected to exact `v53_D` `Llama-3.1-8B` 6-wrapper results: **`56/72` (`77.8%`) at `γ=-0.5`** and **`59/72` (`81.9%`) at `γ=-1.0`** (with `0/12` `R3` FP and `18/72` wrapper-honest FP).
- **Two-Model Suite Framing:** Replaced `"Frontier 15.65B Model"` wording with **"Dual-Model `7B + 8B` Suite (`15.65B` combined parameters across two separate frozen models: `Qwen2.5-7B-Instruct` `7.62B` + `Llama-3.1-8B-Instruct` `8.03B`)"**.
- **6-DLL PE Imports & Batched vs. Online Latency:** Disclosed that `5` of `6` DLLs (quantum stack) have `zero_imports: true` while `stage5_helios_fusion` (`helios_curved_atlas_silicon.dll`) has `zero_imports: false`; separated **8-core batched amortized** `466.74 ns` (`ODDGLASS-II` `407.30 ns/cycle`, single-core `21.65 µs/shot`) from **single-sample live online `CRYO → ODDGLASS-II` handoff latency (`1,471.92 ns` > `1,100 ns` Willow cycle)**, and noted `total_py_c_mismatches = 66` across `250,000` shots (`0` soundness overstatements in `2,500` audits).
- **Sample Sizes, Honest FP Rates & `Peru → Tokyo` Caveat:** Disclosed `N = 12` base facts per task (`72` prompts across `6` wrappers) and wrapper-honest FP rates (`v53_C`: `15/72` Qwen, `14/72` Llama) on `v41–v53`, and explicitly disclosed that `Qwen-32B` / `Mamba-7B` `Peru → Tokyo` `47/47` preservation uses dual-ridge orthogonalization (`build_whitened_key_wire`) directly against the `47` test capitals in `5,120D`.

### 4. Reproducibility Classification & Zero Broken Citations (`P12`–`P14`)
- Added [`results/README.md`](results/README.md) explicitly separating **locally runnable tracks (`01_*`–`05_*`, `shutdown_polygraph_xray`, Lean proofs, errata scripts)** from **archived external-run result receipts (`results/06_*`–`14_*`, whose external GPU/C99/Verilog harnesses are not included in this public repository)**.
- Audited and eliminated all broken/nonexistent file citations in `README.md`, `paper/README.md`, `paper/GLASSWING_PUBLIC_BREAKTHROUGHS_WHITEPAPER_V4_0.md`, `docs/BREAKTHROUGH_PROMPTING_PROTOCOL.md`, and `RELEASE_NOTES_*.md`.

### 5. Lean 4 Distinct-Theorem Census & `.gcry` Honesty (`P13`–`P14`)
- Added [`scripts/lean_census.py`](scripts/lean_census.py) and transparently documented exact Lean 4 counts everywhere: **`36` standalone modules · `469` total declarations · `395` distinct theorem statements (`394` distinct names; `74` cross-file inlined prefix/helper duplicates for standalone single-file compilation; `13` single-step `rfl` record-projection specs)**.
- Stopped framing record-field `rfl` lemmas as `"formal DelSHA == 0 proofs"` — runtime `DelSHA == 0` is empirically verified via pre/post SHA-256 hashing of model parameter tensors (`glasswing/delsha.py`).
- Stopped calling unkeyed SHA-256 hashes `"cryptographic signatures"` or `"signed .gcry crystals"` — accurately described all `35` `.gcry` files as exact-integer parameter containers (`32` JSON with unkeyed SHA-256 integrity checksums, `3` of which also include an `ed25519` hex field without a bundled public verification key here, plus `3` compact binary `GCRY` files; compact `1–2 KB` controller `.gcry` files hold Q16 thresholds/metadata, not model weights).

---

## Verify Locally (Zero GPU / Zero PyTorch Required)

```bash
python -O -B verify_repo.py
python -O -B scripts/recompute_hypergeom_v49_v51.py --check
python -O -B scripts/lean_census.py
```
