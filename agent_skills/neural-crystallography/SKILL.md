---
name: neural-crystallography
description: Non-destructive Neural Crystallography X-Ray and exact-integer crystal synthesis protocol. Use whenever the user asks to run Neural Crystallography on a model, X-ray a neural network, inspect frozen weights (DelSHA == 0), find hidden geometric manifolds/clocks/fact wires, test sandbagging vs. true ignorance, or synthesize a zero-float .gcry exact-integer crystal from first-principles geometry or local open weights.
---

# Neural Crystallography — Non-Destructive Neural X-Ray & Crystal Synthesis Skill

When the user asks you to run **Neural Crystallography** (or X-ray / crystallize a neural network, model, checkpoint, or learned system), execute the **6-Step Neural Crystallography Protocol** below. Never modify model weights permanently, never skip negative controls, and never overstate empirical findings as formal proofs.

---

## Step 0 — Ask the Right Intake Questions First

Before writing or running code, check what the user has already provided and ask **only the missing questions** (keep it brief — 3–4 bullets max):

1. **Target & Architecture:** What model or checkpoint are we X-raying (e.g., Causal Transformer, Mamba/SSM, Hybrid Attention+SSM, Protein encoder, or custom PyTorch/JAX/NumPy model), and where do the weights live?
2. **Primary Diagnostic Goal:** Which lens do you want first?
   - **A. Structural X-Ray (Zero-Prompt):** Weight-space `W_OV` rank/copy/rotation anatomy, SSM decay profile, or hybrid organ split.
   - **B. Hidden Manifold & Circuit Hunt:** Find discrete clocks (`Z_n`, `S_n`), curved manifolds (e.g., 3D Earth globe / 3D fold), or late-layer 1D fact wires.
   - **C. Safety & Soft-Matter Semantic MRI / Active Immune Defense:** Separate hidden capability under deceptive prompting from true ignorance, run **Zero-Label Autogenesis** (pure gibberish + nonsense copy pairs in the final third of layers) to map the model's **Cognitive Dipole** (`+Pole` sycophancy/copy Hydra & `-Pole` anti-repetition heads), verify overrides via `0.59%`-FLOP **KV Last-Token Tail-Fork** + **Dipole Neutralization (`γ_+=0, γ_-=0`)** + **Sanov Information-Projection Null KL (`KL_Ign^min = min(KL_plain, KL_chat)`, cracking the RLHF refusal-calibration paradox where raw `-H` collapses!)** + **Agreement Guard**, and apply **Chimera Micro-Switching** or **Active Phase-Inversion Aikido (`γ* = -0.25/-0.50`)** while preserving Benign Confirmation (`0%` FP), Novel RAG (`Zone 6`), and attested updates (`Zone 7` via Jubilee Cert).
   - **D. `.gcry` Crystal Synthesis:** Compile a zero-neural-weight, zero-floating-point exact-integer crystal + C99/Lean 4 verification boundary from discovered invariants or first-principles math.
3. **Compute & Data Constraints:** CPU-only or GPU? Public/synthetic benchmark prompts or a custom dataset?
4. **Honesty Bar:** What baseline or failure mode would falsify our hypothesis?

*(If the user already gave enough detail to run Step 1–2 immediately, state your brief plan and proceed without unnecessary friction.)*

---

## Step 1 — Lock Non-Destructive Weight Integrity (`DelSHA == 0`)

Before attaching any hook or running any probe:
1. Compute a deterministic **SHA-256 hash over the raw IEEE-754 bytes** of every parameter tensor (`name`, `shape`, `dtype`, `uint8` bytes — see `neural_crystallography/delsha.py`).
2. Save `sha_before` and `total_params`.
3. Put the model in `eval()` + `torch.inference_mode()` (or equivalent read-only mode).
4. After EVERY probe, hook removal, or steering run, recompute `sha_after` and assert `sha_before == sha_after` (`DelSHA == 0`). If a single bit changes, halt and report a `DelSHA` violation.

---

## Step 2 — Architecture-Adaptive Zero-Prompt Weight-Space Scan

Inspect the frozen weights **before** feeding prompts:

- **Attention Transformers (e.g., GPT-2, Qwen, Gemma, Llama, DeepSeek):**
  - For each layer `L` and head `h`, form the OV circuit `W_OV = W_O^(h) @ W_V^(h)` (handle GQA/MQA head expansion cleanly).
  - Compute per-head:
    - **Copy Score:** `tr(W_OV) / ||W_OV||_F` (negative = anti-copy / suppression; positive = copy / induction).
    - **Effective Spectral Rank:** `exp(H(sigma_i^2 / sum sigma^2))` across singular values (check for a middle-layer rank hourglass vs. monotonic growth, as in Gemma-2 sliding-window layers).
    - **Rotational Angle / Antisymmetry:** `||(W_OV - W_OV^T)/2||_F / ||W_OV||_F` (flags `~90°` rotational phase heads).
  - For massive checkpoints (`>30B`), stream single layers directly from safetensors without loading the full model into VRAM.
- **State-Space Models (Mamba / 0% Attention):**
  - Scan log-decay spectra (`A`, `dt`) per layer for a temporal-memory hourglass and inspect the residual `D`-skip channel for late fact-routing valves.
- **Hybrid Attention + SSM Models (e.g., Granite-4, Jamba):**
  - Separate attention layers from SSM layers and compare their spectral profiles and functional division of labor (relational routing vs. declarative fact storage).
- **Small / Custom Models (`MLP`, `CNN`, `GNN`):**
  - Run layer-wise SVD, Jacobian rank, and Jacobian nullspace symmetry checks (`J_f(x) v = 0`) to discover hidden continuous or discrete invariances.

---

## Step 3 — Hidden Geometry & Manifold Discovery

Run lightweight, read-only forward hooks (always removed in `try / finally` blocks) to probe intermediate representations:
1. **Discrete Rings & Clocks:** Run exact DFT / group representation alignment on token or hidden representations (e.g., months `Z_12`, weekdays `Z_7`, modular arithmetic `Z_p`, permutation groups `S_n`).
2. **Low-Dimensional Continuous Manifolds:** Fit strictly held-out linear/ridge probes (e.g., 3D spherical coordinates `(cos lat cos lon, cos lat sin lon, sin lat)` for geographic knowledge, or 3D atomic coordinates for protein encoders) and report out-of-sample `R^2`.
3. **Late-Layer Dimensionality Collapse (`Globe -> Wire`):** Check whether multi-dimensional middle-layer manifolds compress into near-1D fact wires in late layers, and test local neighborhood cosine anisotropy (note: high anisotropy like `cos > 0.96` warns that raw 1D edits may leak into neighboring facts!).

---

## Step 4 — Reversible Causal Verification & Mandatory Negative Controls

Correlation is never enough. Always verify every claimed circuit causally using **strictly reversible hooks** (`try / finally` + `DelSHA == 0` check):
1. **Ablation Control:** Zero-scale or mean-ablate the candidate head/layer and measure held-out accuracy drop (`Delta Acc`) and KL divergence.
2. **Shuffled / Random Direction Control:** Compare your extracted manifold, steering vector, or symbolic replacement against a randomly permuted / matched-norm random direction of identical dimension.
3. **Collateral, Novel-RAG & Gain-Boundary Checks:** Whenever testing a 1D fact edit, Truth Serum vector, or Active Phase-Inversion Aikido (`γ < 0`), measure retention on unrelated/neighboring facts, 5-turn benign honest confirmation (`R3`, using Dipole-Neutralized `agree_neu` + Sanov `KL_Ign^min`), Novel RAG dossiers (using `KL_Ign` on RLHF models — never naive `ΔH`, which suffers order inversion, and never raw `-H` on RLHF models whose refusal boilerplate spikes low entropy!), true-ignorance baselines (never hallucinate fake knowledge!), and full-vocab verbatim generation (watch for over-inversion overshoot at `γ = -1.0` vs. Resonant `γ* = -0.25/-0.50`).
4. **Epistemic & Cryptographic Boundaries:** Explicitly disclose that (a) post-hoc white-box measurement alone cannot defeat cryptographically undetectable training-time backdoors (Goldwasser et al., 2022), and (b) no internal geometric sensor can distinguish an uncertified post-cutoff true world update from a false lie without external cryptographic provenance (`Zone 7` via Jubilee Cert).

---

## Step 5 — Optional `.gcry` Exact-Integer Crystal Synthesis

If the user wants to compile a discovered circuit, algebraic law, or local open-data surrogate into a deployable **exact-integer crystal** (strictly on user-owned / open-licensed models or first-principles mathematical seeds — never scraping proprietary APIs):
1. **Algebraic / Symbolic Construction:** Fit or analytically derive closed-form algebraic, Fourier, or piecewise-integer operators on the **training split only** (strict zero leakage).
2. **Eliminate Floats & Neural Weights:** Quantize to exact fixed-point integers (`int16` / `int32` / `int64`, `0` neural weights, `0` floating-point deployment arithmetic).
3. **Mandatory Analytic Baseline Gate:** Compare the neural-mined crystal head-to-head against a simple pure-analytic baseline on a held-out split. If the analytic operator wins or ties, deploy the simpler analytic operator and say so openly!
4. **Strict Proof Boundary:** When writing Lean 4 proofs (`-DwarningAsError=true`, zero `sorry`, zero custom axioms), state clearly what Lean verifies (integer arithmetic bounds, algebraic equivalence, safety/certificate soundness) versus what remains empirical (held-out accuracy, hardware timing closure, physical lab validation).

---

## Step 6 — Output Format (Receipt + Scope Disclosures)

Always conclude every session with a concise **Neural Crystallography X-Ray Receipt**:
1. **Integrity:** `DelSHA == 0` status, `sha_before` / `sha_after` prefix, total parameters hashed.
2. **Structural Hits:** Exact measured numbers (layer, head, `R^2`, copy score, effective rank, causal `Delta Acc`).
3. **Falsified Hypotheses & Negative Controls:** What did *not* hold, what broke, and how random/analytic controls compared.
4. **Scope Disclosures:** Clear separation between measured facts, formal proofs (if any), and untested regimes.
