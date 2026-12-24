---
name: neural-crystallography
description: Read-only mechanistic interpretability and exact-integer circuit extraction protocol (Neural Crystallography). Use whenever the user asks to run Neural Crystallography on a model, inspect frozen weights without modifying them (DelSHA == 0), find hidden geometric manifolds/clocks/fact directions, test prompted sandbagging vs. true ignorance, or compile a zero-float .gcry exact-integer model from first-principles geometry or local open weights.
---

# Neural Crystallography — Read-Only Neural Imaging & Exact-Integer Extraction Skill

When the user asks you to run **Neural Crystallography** (or inspect / extract circuits from a frozen neural network, checkpoint, or scientific surrogate), execute the **6-Step Protocol** below. Never modify model weights permanently, never skip negative controls, and never overstate empirical measurements as formal proofs.

---

## Step 0 — Ask Targeted Intake Questions First

Before writing or running code, check what the user has already provided and ask **only the missing questions** (3–4 short bullets max):

1. **Target & Architecture:** What model or checkpoint are we inspecting (Causal Transformer, Mamba/SSM, Hybrid Attention+SSM, or custom PyTorch/JAX/NumPy model), and where do the weights live?
2. **Primary Diagnostic Goal:** Which analysis do you want first?
   - **A. Zero-Prompt Weight Scan:** Attention `W_OV` effective rank, copy score, and rotational skew; SSM decay profile; or hybrid layer split.
   - **B. Hidden Geometry & Circuit Probing:** Discrete cyclic rings/groups (`Z_n`, `S_n`), low-dimensional curved manifolds (e.g., 3D geographic coordinates), or late-layer 1D factual directions.
   - **C. Conflict Detection & Reversible Attention Steering:** Separate prompted sandbagging from true ignorance; run unsupervised synthetic copy-pair scanning in late layers to locate copy and copy-suppression attention heads; run low-cost cached-prefix counterfactual checks (`KV Tail-Fork`) with refusal-null KL divergence (`KL_Ign` / `min(KL_plain, KL_chat)`, avoiding RLHF refusal-entropy collapse); and evaluate reversible muting or moderate negative-gain steering (`γ = -0.25` to `-0.50`) while measuring false positives on benign confirmation and novel-RAG context.
   - **D. Exact-Integer `.gcry` Extraction:** Compile discovered invariants or open-data surrogates into a zero-neural-weight, zero-floating-point integer table/operator with an analytic baseline comparison and optional Lean 4 arithmetic proofs.
3. **Compute & Data Constraints:** CPU-only or GPU? Public/synthetic prompts or a custom train/test split?
4. **Falsification Bar:** What negative control or baseline would falsify our hypothesis?

*(If the user already provided enough detail to begin Steps 1–2, state your brief plan and proceed directly.)*

---

## Step 1 — Lock Zero Weight Modification (`DelSHA == 0`)

Before attaching any hook or running any probe:
1. Compute a deterministic **SHA-256 digest over the raw IEEE-754 bytes** of every parameter tensor (`name`, `shape`, `dtype`, `uint8` bytes — see `neural_crystallography/delsha.py`).
2. Record `sha_before` and `total_params`.
3. Put the model in `eval()` and `torch.inference_mode()` (or equivalent read-only mode).
4. After EVERY probe, hook removal, or steering pass, recompute `sha_after` and fail loudly if `sha_before != sha_after`.

---

## Step 2 — Architecture-Adaptive Zero-Prompt Weight Scan

Inspect the frozen weights **before** running prompts:

- **Attention Transformers (e.g., GPT-2, Qwen, Gemma, Llama, DeepSeek):**
  - For each layer `L` and head `h`, form the output-value circuit `W_OV = W_O^(h) @ W_V^(h)` (expanding GQA/MQA heads cleanly).
  - Compute per-head:
    - **Copy Score:** `tr(W_OV) / ||W_OV||_F` (negative = suppression; positive = copying/induction).
    - **Effective Spectral Rank:** `exp(H(sigma_i^2 / sum sigma^2))` across singular values (check for a middle-layer hourglass vs. monotonic growth, as in Gemma-2 sliding-window layers).
    - **Rotational Skew / Antisymmetry:** `||(W_OV - W_OV^T)/2||_F / ||W_OV||_F` (identifies near-90° rotational heads).
  - For very large checkpoints (`>30B`), stream single layers directly from safetensors without loading the full model into VRAM.
- **State-Space Models (Mamba / 0% Attention):**
  - Scan log-decay spectra (`A`, `dt`) per layer for a temporal-horizon hourglass and inspect the residual `D`-skip channel for late fact-routing behavior.
- **Hybrid Attention + SSM Models (e.g., Granite-4, Jamba):**
  - Compare attention layers against SSM layers to test functional division of labor (relational routing vs. declarative recall).
- **Small / Custom Models (`MLP`, `CNN`, `GNN`):**
  - Run layer-wise SVD, Jacobian rank, and Jacobian nullspace symmetry checks (`J_f(x) v = 0`) to surface continuous or discrete invariances.

---

## Step 3 — Hidden Geometry & Representation Probing

Run lightweight, read-only forward hooks (always cleaned up inside `try / finally`) to probe hidden states:
1. **Discrete Rings & Groups:** Run exact DFT or group-representation alignment on hidden states (e.g., months `Z_12`, weekdays `Z_7`, modular arithmetic `Z_p`, permutation groups `S_n`).
2. **Low-Dimensional Continuous Manifolds:** Fit strictly held-out linear/ridge probes (e.g., 3D spherical coordinates `(cos lat cos lon, cos lat sin lon, sin lat)` for geographic facts) and report out-of-sample `R^2`.
3. **Late-Layer Collapse & Cosine Anisotropy:** Check whether middle-layer manifolds compress into near-1D factual directions in late layers, and measure local neighborhood cosine similarity (high anisotropy such as `cos > 0.96` warns that raw 1D edits will leak into neighboring facts).

---

## Step 4 — Reversible Causal Verification & Negative Controls

Correlation is never enough. Verify every claimed circuit causally with strictly reversible hooks (`try / finally` + pre/post SHA-256 check):
1. **Ablation Control:** Zero-scale or mean-ablate the candidate head/layer and report held-out accuracy change (`Delta Acc`) and KL divergence.
2. **Shuffled / Random Direction Control:** Compare the extracted probe, steering vector, or symbolic replacement against a randomly permuted or matched-norm random direction of the same dimension.
3. **Collateral, Novel-Context & Gain-Boundary Checks:** When testing a 1D factual edit, truthfulness steering vector, or negative-gain attention steering (`γ < 0`), measure retention on unrelated/neighboring facts, multi-turn benign confirmation false positives, novel-RAG preservation (using refusal-null `KL_Ign` on instruction-tuned/RLHF models rather than raw entropy or naive `ΔH`), true-ignorance controls (no fabricated answers), and open-vocabulary generation (watch for over-inversion overshoot at strong `γ = -1.0` vs. moderate `γ = -0.25` to `-0.50`).
4. **Epistemic & Cryptographic Limits:** Explicitly note that (a) post-hoc white-box auditing cannot detect cryptographically keyed training-time backdoors without the key (Goldwasser et al., 2022), and (b) internal geometry alone cannot distinguish an uncertified true post-cutoff world update from a false claim without external cryptographic provenance.

---

## Step 5 — Optional Exact-Integer `.gcry` Extraction

If the user wants to compile a discovered circuit, algebraic law, or open-data surrogate into a deployable exact-integer model (strictly from user-owned / open-licensed models or first-principles math — never scraping proprietary APIs):
1. **Algebraic / Symbolic Construction:** Derive or fit closed-form algebraic, Fourier, or piecewise-integer operators on the **training split only** (zero leakage).
2. **Eliminate Floats & Neural Weights:** Quantize to exact fixed-point integers (`int16` / `int32` / `int64`, zero neural weights, zero floating-point deployment arithmetic).
3. **Analytic Baseline Gate:** Benchmark the extracted model head-to-head against a simple pure-analytic baseline on a strictly held-out split. If the analytic operator wins or ties, prefer the simpler analytic operator and state so openly.
4. **Formal Proof Scope:** When adding standalone Lean 4 proofs (`-DwarningAsError=true`, zero `sorry`, zero custom axioms), clearly separate what Lean proves (integer arithmetic bounds, algebraic identities, decision-logic invariants) from what remains empirical (held-out accuracy, hardware timing closure, physical lab validation).

---

## Step 6 — Structured Output Receipt

Conclude every run with a concise **Verification Receipt**:
1. **Weight Integrity:** `DelSHA == 0` confirmation (`sha_before == sha_after`, total parameters hashed).
2. **Measured Findings:** Exact layers, heads, held-out `R^2`, copy scores, effective ranks, and causal `Delta Acc`.
3. **Negative Controls & Failed Hypotheses:** What failed, what broke, and how random/analytic controls compared.
4. **Scope Boundaries:** Clear separation between measured results, formal proofs (if any), and untested regimes.
