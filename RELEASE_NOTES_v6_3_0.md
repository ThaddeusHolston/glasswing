# Neural Crystallography v6.3.0 — Official Rename & Repository Rebrand Release

**Release Date:** 2026-12-24  
**Repository:** [`https://github.com/ThaddeusHolston/neural-crystallography`](https://github.com/ThaddeusHolston/neural-crystallography)  
**License:** Apache-2.0 (code) · CC-BY-4.0 (manuscripts & receipts)

## Summary of Changes

To align the repository directly with the scientific discipline it introduces — and to eliminate naming collisions with unrelated third-party projects — the repository formerly developed under the codename **Project Glasswing (`v1.0.0–v6.2.0`)** is formally renamed to **Neural Crystallography (`v6.3.0`)**:

1. **Repository & Distribution Metadata:**
   - GitHub repository renamed from `ThaddeusHolston/glasswing` to **`ThaddeusHolston/neural-crystallography`** (GitHub maintains an automatic redirect from the legacy URL).
   - Python distribution renamed in [`pyproject.toml`](pyproject.toml) from `glasswing-crystallography` to **`neural-crystallography`** (`v6.3.0`), with clean package folder [`neural_crystallography/`](neural_crystallography/) (`hash_model_parameters`, `verify_delsha_zero`).
   - Updated [`README.md`](README.md), [`CITATION.cff`](CITATION.cff), [`.zenodo.json`](.zenodo.json), [`NOTICE`](NOTICE), [`environment.yml`](environment.yml), [`verify_repo.py`](verify_repo.py), [`.github/workflows/verify.yml`](.github/workflows/verify.yml), [`mint_release.ps1`](mint_release.ps1), [`docs/BREAKTHROUGH_PROMPTING_PROTOCOL.md`](docs/BREAKTHROUGH_PROMPTING_PROTOCOL.md), [`results/README.md`](results/README.md), [`lean/README.md`](lean/README.md), [`paper/README.md`](paper/README.md), and [`scripts/lean_census.py`](scripts/lean_census.py).
2. **Drop-In Agent Skills Updated:**
   - Renamed [`agent_skills/neural-crystallography/SKILL.md`](agent_skills/neural-crystallography/SKILL.md) and platform prompts (`CLAUDE_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`, `GEMINI_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`, `GPT_NEURAL_CRYSTALLOGRAPHY_PROMPT.md`).
3. **100% Bit-Exact Provenance Preserved:**
   - All **`62` JSON receipts & errata** under [`results/`](results/), all **`35` exact-integer `.gcry` containers** under [`crystals/`](crystals/), all **`36` Pure-Init Lean 4.37.0 proof modules** under [`lean/`](lean/) (`395` distinct theorem statements / `469` total declarations, `0` warnings, `0` `sorry`, `0` custom axioms), and all historical `v1.0–v6.2` release notes remain **bit-for-bit unmodified**.
   - Re-sealed [`MANIFEST.sha256`](MANIFEST.sha256) and passed all `5 / 5` offline verification gates via `python -O -B verify_repo.py`.
