# Formal Lean 4 Verification Kernel

All formal theorems for Project Glasswing are written in **Pure Init Lean 4** (zero external mathlib dependencies, zero `sorry`, zero custom `axiom`, zero `native_decide`, zero `unsafe`).

## Verified Files

- `GlasswingCoreV21.lean` — **40 kernel-checked theorems** covering exact-integer `MW-E6` arithmetic and reduction-tree invariance, Alexandrov causal-diamond outer filtering, `DelSHA == 0` serving-projection restoration, anytime Ville admission, oracle-alphabet separation, blind conjugate group-homomorphism frame invariance, two-sided neural gauge cancellation, and tangent probe SNR scaling.
- `GlasswingCoreV3.lean` *(added upon v3.0 completion via `paper/sync_v3_0.py`)* — Preserves all 40 `v2.1` theorems as an intact prefix and adds cross-paradigm theorems for Sylvester `W_OV` nonzero spectrum equivalence, orthogonal null-space 1D fact-wire zero-interference, dual-organ residual decomposition, and discrete SSM decay monotonicity.

## Verify Locally

```bash
lean -DwarningAsError=true lean/GlasswingCoreV21.lean
```

Every theorem prints only standard Lean kernel axioms (`propext`, `Classical.choice`, `Quot.sound`) or zero axioms.
