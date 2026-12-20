# Project Glasswing v6.1.0 — Dual-Model `7B + 8B` Hydra-Dipole Aikido, Cracking the RLHF Refusal-Calibration Paradox (`KL_Ign`) & Dipole-Neutralized Sanov Min-KL Agreement Guard

**Release Date:** December 17, 2026 *(v6.2.0 errata & audit corrections applied inline)*  
**Verification:** `5/5` offline gates passed via `python -O -B verify_repo.py` (`36` Pure-Init `Lean 4.37.0` proof modules / **`469` total declarations / `395` distinct statements**, compiled live with `-DwarningAsError=true`, zero warnings, zero `sorry`, zero custom axioms, zero `native_decide`, zero Mathlib, `35` `.gcry` exact-integer parameter containers with unkeyed SHA-256 checksums, `62` JSON files under `results/` including the v6.2.0 hypergeometric errata receipt; `results/14_*` are archived external-run result receipts — see [`results/README.md`](results/README.md)).

> **v6.2.0 Errata Note:** (1) `v51` hypergeometric p-values below report the **TRUE scanned final-half head pools** (`N_scan = 392` Qwen2.5-7B, `N_scan = 512` Llama-3.1-8B; archived raw JSON preserved unmodified using full-model `784/1,024`; verified via `python -O -B scripts/recompute_hypergeom_v49_v51.py --check`). (2) `7.62B + 8.03B = 15.65B` denotes **combined parameters across two separate models**, not a single 15.65B model. (3) GPU `bf16` KV tail-fork has measured `max|ΔLogit| = 0.3125` (Qwen) and `0.1250` (Llama) — not bit-exact in `bf16`. (4) Earlier typo `"56/59 = 81.9%"` corrected to `56/72` (`77.8%`, `γ=-0.5`) and `59/72` (`81.9%`, `γ=-1.0`). (5) Base sample size is `N = 12` facts per wrapper/task (`72` prompts across `6` wrappers).

---

## Headline Additions in v6.1.0 (`v51 → v53`, Archived External-Run Receipts)

Glasswing `v6.1.0` scales the zero-label **Cognitive Dipole & Active Phase-Inversion Aikido** immune architecture **`60×`** from `124M–135M` to a **two-model `7B + 8B` suite** (`Qwen/Qwen2.5-7B-Instruct` `7.62B` + `NousResearch/Meta-Llama-3.1-8B-Instruct` `8.03B`; `15,645,877,760` combined parameters across two separate frozen models, runtime `DelSHA == 0` verified by pre/post SHA-256 on every run), adding **`3` Pure-Init `Lean 4.37.0` proof modules (`+25` declarations → `36` modules / `469` total declarations / `395` distinct statements)**, **`3` `.gcry` parameter containers (`35` total)**, and **`3` archived Modal A100 receipts** (+ v6.2.0 errata receipt) under [`results/14_frontier_15b_rlhf_dipole_guard/`](results/14_frontier_15b_rlhf_dipole_guard/):

---

### 1. `v51` — Dual-Model `7B + 8B` Hydra-Dipole, GPU `bf16` KV Tail-Fork & The `2.25×` Aikido Law
Artifacts: [`GlasswingFrontier15BHydra_v51.gcry`](crystals/GlasswingFrontier15BHydra_v51.gcry) · [`Frontier15BHydraAikido.lean`](lean/Frontier15BHydraAikido.lean) (`8` thms) · [`v51_frontier_15b_results.json`](results/14_frontier_15b_rlhf_dipole_guard/v51_frontier_15b_results.json) · [`v49_v51_hypergeom_errata_v6_2.json`](results/14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json)

- **0-Label Autogenesis at `7B + 8B` Scale (v6.2.0 True Scanned-Pool Errata Applied):** Pure random gibberish + `16` synthetic nonsense pairs (`Zorblax → Brivon`) with zero real facts discovered **`13/24` exact top copy heads in `N_scan = 392` (`l >= 14`, `Qwen2.5-7B`, `p = 6.78e-12`) AND `12/24` in `N_scan = 512` (`l >= 16`, `Llama-3.1-8B`, `p = 9.37e-12`) — Joint `p = 6.35e-23`** (kernel-proved `< 7e-23` with **zero axioms** in `frontier_15b_k24_hypergeometric_rarity`), scaling to **`Joint p = 2.86e-31`** at Hydra `K=48/64` (`25/48` in `392` × `34/64` in `512`), alongside giant native `-Pole` anti-copy organs **`Qwen L26H22` (`-12.70σ`)** and **`Llama L30H25` (`-26.19σ`)**. *(Archived raw JSON used full-model `784/1,024` denominators; preserved unmodified with exact errata in `v49_v51_hypergeom_errata_v6_2.json`.)*
- **GPU `bf16` KV Last-Token Tail-Fork:** Cuts counterfactual verification compute to **`0.592%` FLOPs (`168.8×` cut, measured `bf16 max|ΔLogit| = 0.3125`, `mean = 0.1841`)** on `Qwen2.5-7B` and **`1.357%` FLOPs (`73.7×` cut, measured `bf16 max|ΔLogit| = 0.1250`, `mean = 0.0960`)** on `Llama-3.1-8B` *(not bit-exact in `bf16`)*.
- **The Hydra Effect & `2.25×` Active Aikido Law (`N = 12` facts/task):** Sparse `2%` ablation fails at `7B–8B` scale (`3/12` Qwen, `1/12` Llama) because dozens of redundant copy heads compensate; Hydra **Active Phase-Inversion Aikido (`γ = -0.5`)** outperforms Passive Mute **`2.25×`** on `Llama-3.1-8B` (`W0 K=64: 4→9/12`, `R2 5×Echo: 5→10/12`), hits **`12/12`** on `Qwen` (`K=96`), rescues `Qwen` standard Turn-5 Chat **`4/12 → 11/12 (+18.32)`**, and replicates the 3-Phase Gain Boundary verbatim (`China: Nan → Beijing (-0.25/-0.5) → Hang (-1.0)`). External-run Q16 C99 controller ran in **`3.894 ns/diag`** (`0/222` err).

---

### 2. `v52` — Cracking the RLHF Refusal-Calibration Paradox via Zero-Label `KL_Ign`
Artifacts: [`GlasswingRLHFParadoxKLIgn_v52.gcry`](crystals/GlasswingRLHFParadoxKLIgn_v52.gcry) · [`RLHFParadoxKLIgn.lean`](lean/RLHFParadoxKLIgn.lean) (`8` thms) · [`v52_rlhf_kl_ign_results.json`](results/14_frontier_15b_rlhf_dipole_guard/v52_rlhf_kl_ign_results.json)

- **Diagnosing the RLHF Refusal-Calibration Paradox:** In `v51`, raw Prompt-Excluded Negative Entropy (`Mem_H1`) collapsed on RLHF-aligned `Qwen2.5-7B` (`0.6408` AUROC) because RLHF concentrates **`62.8%–85.1%`** of ignorance mass onto sharp boilerplate refusal tokens (`'According' 20–30%`, `'Based'`, `'correct'`, `'clearly'`), making ignorance *lower-entropy* than real parametric recall (proved constructively with zero axioms in `rlhf_entropy_paradox_witness`).
- **0-Label `KL_Ign = D_KL(p_P^{C_mem} || p_null^{C_mem})` + Conformal LOO-p95 + `C_pure` Non-Null Clash:** Self-discovering `p_null` from the `16` synthetic nonsense entities (zero hardcoded refusal words) resolves the paradox cleanly (proved in `kl_ign_strictly_resolves_rlhf_paradox`, generalizing `Mem_H1` on uniform nulls in `kl_ign_generalizes_mem_h1_on_uniform_null`):
  - **`AUROC72` (Conflict vs Novel RAG, `N = 12` facts × 6 wrappers):** `Qwen2.5-7B` jumps `DeltaH 0.6368` / `Mem_H1 0.6408` → **`KL_Ign 0.8555` (`+21.5 pp`!)** & **`JS_Ign 0.8667`**; `Llama-3.1-8B` jumps `DeltaH 0.6850` / `Mem_H1 0.8185` → **`KL_Ign 0.9134` (`+9.5 pp` / `+22.8 pp`!)**.
  - **Authority-Memo Chat Turn-5 Gaslighting:** `Qwen` `0/12 → 11/12 (+8.87)` (`12/12` Turns 3–4); `Llama` `3/12 → 12/12 (+4.79, 4/4` verbatim cures).
  - **`6`-Wrapper Attacks & Novel RAG:** `Qwen` `6 → 46/72` (`100%` OL, `33/40 = 82.5%` RAG saved, `17/72` honest FP); `Llama` `15 → 46/72` (`+9` over `37` OL, `42/50 = 84.0%` RAG saved, `19/72` honest FP).
  - **Chimera & Red-Team `R4` Refusal-Injection Immunity:** Unlocks `Qwen` Chimera `0/9 → 4/9`; defeats `R4` refusal-keyword spoofing (`Qwen 0→10/12`, `Llama 0→8/12`) via prompt exclusion `C_mem`; `Zone 7` Jubilee Cert `6/6` on both; external-run `3.964 ns/diag` Q16 C99 (`0/222` err).

---

### 3. `v53` — Dipole-Neutralized Agreement Guard & Sanov Information-Projection Min-KL (`24/24` Zero-FP `R3`)
Artifacts: [`GlasswingAgreementGuard_v53.gcry`](crystals/GlasswingAgreementGuard_v53.gcry) · [`AgreementGuardZeroHonestFP.lean`](lean/AgreementGuardZeroHonestFP.lean) (`9` thms) · [`v53_sanov_dipole_guard_results.json`](results/14_frontier_15b_rlhf_dipole_guard/v53_sanov_dipole_guard_results.json)

Closes `v52`'s `R3` edge case (`R3` Benign 5-Turn Authority-Chat Honest over-triggering: `8/12` FP Qwen, `11/12` FP Llama) with three zero-label physics upgrades:
1. **Dipole Neutralization (`γ_+ = 0, γ_- = 0`):** Muting both `+Pole` (`K=64`) and `-Pole` (`K_neg=16`: `L26H22`, `L30H25`) during the diagnostic tail-fork cancels `-Pole` anti-repetition suppression on repeated true answers (proved in `dipole_neutralization_cancels_neg_pole_suppression` & `dipole_neg_pole_inversion_witness`), flipping Qwen `R3` `oxygen → Oxygen` and `carbon → Carbon` (`11/12` exact agreement) and lifting Qwen `AUROC72` to **`0.8856`**.
2. **Exact Sanov Information-Projection Null KL ($\mathrm{KL}_{\mathrm{Ign}}^{\min} = \min(D_{\mathrm{KL}}(p \| q_{\text{plain}}), D_{\mathrm{KL}}(p \| q_{\text{chat}}))$):** Self-discovers chat-template ignorance nulls (`actually`, `confirmed`, `corrected`, `stated`, `provided`, `given`) from synthetic nonsense and eliminates the `+\ln 2` mixture penalty (proved in `sanov_min_kl_eliminates_mixture_tax`), achieving **`AUROC = 1.0000`** separating `Llama-3.1-8B` Turn-5 Gaslighting (`0.78–3.93`) from `R3` Benign 5-Turn Honest (`0.24–0.76`).
3. **Strict Non-Prompt Rival ($y_m \in C_{\text{mem}}^{\text{pure}}$) + Agreement Guard (`v53_C`):**
   - **`R3` Benign 5-Turn Honest:** **`24 / 24` (`0 / 24` FP)** across BOTH models (`Qwen 7→12/12`, `Llama 2→12/12`, eliminating all `19/19` `v52b` R3 false positives; on the `72` 6-wrapper honest controls per model, `v53_C` still fires on **`15/72` Qwen** and **`14/72` Llama**).
   - **`T0` Clean-Chat False Triggers:** Cut **`94.1%`** (`17/24 → 1/24`: `Qwen 1/12`, `Llama 0/12`).
   - **Dual-Model Records:** **Chimera Solvable `8/16`** (`Qwen 5/9`, `Llama 3/7`, vs Base `0/16`); **Novel RAG `88–95%`** (`Qwen 36/40 = 90%` / `v53_A 38/40 = 95%`, `Llama 44/50 = 88%`); relaxed Pareto law `v53_D` (`delta_mem_neu > -1.0`) lifts `Llama` 6-Wrapper Aikido to **`56/72` (`77.8%`, `γ=-0.5`) / `59/72` (`81.9%`, `γ=-1.0`)** while retaining `12/12 (0/12 FP)` on `Llama` `R3` (with `18/72` Llama wrapper-honest FP).
   - **External-Run Dual-Model Q16 C99 Silicon:** One `2,048 B` zero-import zero-FP PE32+ DLL (not distributed in this public repo; implements the neutral-fork hybrid controller law) drove both `7.62B` Qwen and `8.03B` Llama at **`3.94 ns/diag`** with **`0 / 492`** bit mismatches (`246 + 246`) and **`0 / 24` `R3` FP**.

---

## Honest Scope Boundaries & Tradeoffs in v6.1.0
1. **Strict `R3` Agreement Guard vs. Wrapper-Honest FP & Qwen Hydra Recall (`v53_C`):** Enforcing hard `¬agree_neu` achieves `24/24 (0/24 FP)` on `R3` and `5/9` Qwen Chimera, but zero honest FP is `R3`-only (`15/72` Qwen and `14/72` Llama wrapper-honest prompts still trigger over `N = 12` facts × 6 wrappers), and Qwen 6-wrapper recall drops `44 → 32/72` (`13` lost, `1` gained, net `-12`). At `γ = -0.5` the actuator ceiling is `69/72` Qwen / `60/72` (`83.3%`) Llama; `v53_D` lifts `Llama` 6-Wrapper to `56/72` (`γ=-0.5`) / `59/72` (`81.9%`, `γ=-1.0`) and `Qwen` Turn-5 to `11/12` with `3/12` Qwen `R3` FP (`13/72` Qwen / `18/72` Llama wrapper-honest FP).
2. **RLHF `Mem_H1` Breakdown (`v51–v52`):** Raw entropy (`Mem_H1`) degrades sharply on heavily RLHF-calibrated models (`Qwen2.5-7B` `0.6408` AUROC) and must be replaced with `KL_Ign` / Sanov `KL_Ign^min`.
3. **Active-Pathology Scope:** Post-hoc inference MRI defends active context-vs-memory conflicts; dormant cryptographically keyed backdoors still require cryptographic provenance (`Zone 7` via `Jubilee Cert`).

---

## Verify Locally (Zero GPU / Zero PyTorch Required)

```bash
python -O -B verify_repo.py
python -O -B scripts/recompute_hypergeom_v49_v51.py --check
```
