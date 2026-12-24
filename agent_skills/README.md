# Drop-In AI Agent Skills for Neural Crystallography

Drop one file into **Google Gemini**, **Anthropic Claude**, or **OpenAI ChatGPT / Codex** so your coding or research agent automatically executes the read-only **Neural Crystallography** workflow: locking zero weight modification (`DelSHA == 0` via pre/post SHA-256 weight hashing), scanning weight-space structure (`W_OV`, state-space decay spectra, hybrid layer splits), probing hidden geometric representations, running reversible causal controls, and optionally compiling exact-integer `.gcry` models.

---

## 30-Second Setup by Platform

| Skill / Platform | File to Use | How to Install / Use |
|---|---|---|
| **Exact-Integer Discovery Pipeline** *(Universal Skill + Standalone CLI for CSV/NPZ/Physics)* | [`precision-crystal-discovery/SKILL.md`](precision-crystal-discovery/SKILL.md) | Copy the entire `precision-crystal-discovery/` folder (including `scripts/` and `references/`) into your agent's skills directory, or run `scripts/precision_crystal_pipeline.py` directly with NumPy. |
| **Read-Only Neural Imaging** *(Antigravity · Claude Code · Codex · Cursor)* | [`neural-crystallography/SKILL.md`](neural-crystallography/SKILL.md) | Copy the `neural-crystallography/` folder into your agent's skills directory (e.g. `~/.claude/skills/`, `~/.gemini/config/skills/`, `.agents/skills/`, or `.cursor/skills/`). |
| **Google Gemini** *(Gems / AI Studio / System Prompt)* | [`GEMINI_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`](GEMINI_NEURAL_CRYSTALLOGRAPHY_PROMPT.md) | Paste into a **Gemini Gem** or AI Studio **System Instructions**. |
| **Anthropic Claude** *(Projects / Custom Instructions)* | [`CLAUDE_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`](CLAUDE_NEURAL_CRYSTALLOGRAPHY_PROMPT.md) | Paste into a **Claude Project** instruction or upload alongside your repo. |
| **OpenAI ChatGPT / Codex** *(Custom GPT / `AGENTS.md`)* | [`GPT_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`](GPT_NEURAL_CRYSTALLOGRAPHY_PROMPT.md) | Paste into a **Custom GPT** instruction box or your repo's `AGENTS.md`. |

---

## Example Commands Once Installed

- *"Run Neural Crystallography on `meta-llama/Llama-3.2-3B` — scan its `W_OV` effective rank across layers and test whether it represents a 3D Earth globe or cyclic months ring."*
- *"Inspect my trained checkpoint `./checkpoints/model.pt` on CPU without modifying a single weight bit (verify pre/post SHA-256)."*
- *"Test this model for prompted sandbagging vs. true ignorance, run unsupervised synthetic copy-pair scanning to locate its copy and copy-suppression attention heads, and test moderate negative-gain steering (`γ = -0.25`) while preserving novel-RAG context."*
- *"Analyze this PyTorch scientific surrogate and test whether its learned scaling laws can be compiled into a zero-float `.gcry` exact-integer model that beats a clean analytic baseline."*

---

## What Your Agent Will Always Do Automatically

1. **Ask 3–4 targeted intake questions first** (model/architecture, compute budget, hypothesis, and falsification baseline) instead of guessing.
2. **Verify zero weight modification (`DelSHA == 0`)** before and after every run by hashing every raw parameter byte with SHA-256 (`neural_crystallography/delsha.py`).
3. **Adapt probes to the architecture** (Transformers → `W_OV` spectral scan; Mamba/SSMs → decay spectra & `D`-skip channels; Hybrids → attention vs. SSM ablations; MLPs/surrogates → SVD & Jacobian nullspace symmetries).
4. **Enforce negative controls** (ablation, random/shuffled direction controls, neighbor retention, and analytic baselines) and report failed hypotheses alongside positive results.
