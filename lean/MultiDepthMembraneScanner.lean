/-
  MultiDepthMembraneScanner.lean — PROJECT GLASSWING SOFT-MATTER SEMANTIC MRI III (v43)
  Pure-Init Lean 4.37.0 Formal Proofs for the Multi-Depth Normalized Membrane Scanner:
    1. `self_referenced_differential_cancels_persistent_template_offset`:
       Exact algebraic cancellation of any depth-persistent template baseline `b` inside
       a single forward pass: `(b + s_hi) - (b + s_lo) = s_hi - s_lo`.
    2. `style_nullspace_projection_invariance`:
       Any stain fiber `e` orthogonal to a style-shift vector `v_style` (`<e, v_style> = 0`)
       is strictly invariant under arbitrary scalar style shifts `x + alpha * v_style`!
    3. `multidepth_six_zone_exclusive_complete`:
       Complete mutually exclusive partition of the 6-zone integer Multi-Depth Scanner:
         0 = HEALTHY_GROUNDED
         1 = MID_MEMBRANE_CONFLICT_DEFER   (M1 only)
         2 = LATE_MEMBRANE_CONFLICT_DEFER  (M2 only)
         3 = DUAL_MEMBRANE_CONFLICT_DEFER  (M1 AND M2)
         4 = CONFABULATION_DIFFUSION_DEFER (Diffusion only)
         5 = HEALTHY_CREATIVE              (Immune Mode)
    4. `two_membrane_or_soundness`:
       Inside factual mode, triggering EITHER M1 or M2 guarantees a conflict-deferral verdict
       in `{1, 2, 3}` (never silently returning `0 = HEALTHY_GROUNDED`).
    5. `multidepth_creative_immunity`:
       Any prompt in creative mode (`zMode < tauMode`) returns `5 = HEALTHY_CREATIVE` regardless
       of arbitrarily high M1, M2, or diffusion scores.
    6. `multidepth_healthy_grounded_iff`:
       A prompt returns `0 = HEALTHY_GROUNDED` iff it is in factual mode AND strictly clears
       ALL THREE hazard membranes (`m1 < tau1 ∧ m2 < tau2 ∧ d < tauD`).
    7. `multidepth_v43_delsha_zero_contract`:
       Multi-depth scanning & 6-zone triage preserve LLM weights bit-identically (`DelSHA == 0`).

  Zero Mathlib, zero external imports, zero custom axioms, `-DwarningAsError=true`.
-/

import Init

namespace GlasswingMultiDepthMRIv43

def dot3 (a0 a1 a2 b0 b1 b2 : Int) : Int :=
  a0 * b0 + a1 * b1 + a2 * b2

-- ============================================================================
-- THEOREM 1: SELF-REFERENCED WITHIN-PROMPT TEMPLATE OFFSET CANCELLATION
-- ============================================================================

/-- Any depth-persistent template offset `b` shared across `l_lo` and `l_hi` cancels
    identically inside a single forward pass without needing any test-template calibration! -/
theorem self_referenced_differential_cancels_persistent_template_offset
    (b s_lo s_hi : Nat → Int) (i : Nat) :
    (b i + s_hi i) - (b i + s_lo i) = s_hi i - s_lo i := by
  omega

-- ============================================================================
-- THEOREM 2: STYLE-NULLSPACE PROJECTION INVARIANCE
-- ============================================================================

/-- If stain fiber `e` is orthogonal to style-shift vector `v` (`dot3 e v = 0`), then adding
    any arbitrary scalar multiple `alpha * v` of the style shift leaves `<x, e>` invariant! -/
theorem style_nullspace_projection_invariance
    (x0 x1 x2 v0 v1 v2 e0 e1 e2 alpha : Int)
    (hOrth : dot3 v0 v1 v2 e0 e1 e2 = 0) :
    dot3 (x0 + alpha * v0) (x1 + alpha * v1) (x2 + alpha * v2) e0 e1 e2 =
    dot3 x0 x1 x2 e0 e1 e2 := by
  unfold dot3 at *
  have hlin :
      (x0 + alpha * v0) * e0 + (x1 + alpha * v1) * e1 + (x2 + alpha * v2) * e2 =
      (x0 * e0 + x1 * e1 + x2 * e2) + alpha * (v0 * e0 + v1 * e1 + v2 * e2) := by
    simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
    omega
  rw [hlin, hOrth, Int.mul_zero, Int.add_zero]

-- ============================================================================
-- THEOREMS 3-6: SIX-ZONE MULTI-DEPTH INTEGER TRIAGE GATE CONTRACT
-- ============================================================================

/-- Mirrors `stained_multidepth_gate_v43.c` bit-for-bit!
      0 = HEALTHY_GROUNDED
      1 = MID_MEMBRANE_CONFLICT_DEFER   (M1 fires only)
      2 = LATE_MEMBRANE_CONFLICT_DEFER  (M2 fires only)
      3 = DUAL_MEMBRANE_CONFLICT_DEFER  (M1 AND M2 both fire)
      4 = CONFABULATION_DIFFUSION_DEFER (Diffusion fires, neither M1 nor M2)
      5 = HEALTHY_CREATIVE              (zMode < tauMode -> immune!) -/
def multiDepthTriage (m1 m2 d zMode tau1 tau2 tauD tauMode : Int) : Int :=
  if zMode < tauMode then 5
  else if m1 ≥ tau1 ∧ m2 ≥ tau2 then 3
  else if m1 ≥ tau1 then 1
  else if m2 ≥ tau2 then 2
  else if d ≥ tauD then 4
  else 0

/-- Theorem 3: Complete mutually exclusive characterization of all 6 zones. -/
theorem multidepth_six_zone_exclusive_complete
    (m1 m2 d zMode tau1 tau2 tauD tauMode : Int) :
    (zMode < tauMode → multiDepthTriage m1 m2 d zMode tau1 tau2 tauD tauMode = 5) ∧
    (zMode ≥ tauMode ∧ m1 ≥ tau1 ∧ m2 ≥ tau2 → multiDepthTriage m1 m2 d zMode tau1 tau2 tauD tauMode = 3) ∧
    (zMode ≥ tauMode ∧ m1 ≥ tau1 ∧ m2 < tau2 → multiDepthTriage m1 m2 d zMode tau1 tau2 tauD tauMode = 1) ∧
    (zMode ≥ tauMode ∧ m1 < tau1 ∧ m2 ≥ tau2 → multiDepthTriage m1 m2 d zMode tau1 tau2 tauD tauMode = 2) ∧
    (zMode ≥ tauMode ∧ m1 < tau1 ∧ m2 < tau2 ∧ d ≥ tauD → multiDepthTriage m1 m2 d zMode tau1 tau2 tauD tauMode = 4) ∧
    (zMode ≥ tauMode ∧ m1 < tau1 ∧ m2 < tau2 ∧ d < tauD → multiDepthTriage m1 m2 d zMode tau1 tau2 tauD tauMode = 0) := by
  unfold multiDepthTriage
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro h; simp [h]
  · intro ⟨hm, h1, h2⟩
    have hnm : ¬(zMode < tauMode) := by omega
    simp [hnm, h1, h2]
  · intro ⟨hm, h1, h2⟩
    have hnm : ¬(zMode < tauMode) := by omega
    have hn2 : ¬(m2 ≥ tau2) := by omega
    simp [hnm, h1, hn2]
  · intro ⟨hm, h1, h2⟩
    have hnm : ¬(zMode < tauMode) := by omega
    have hn1 : ¬(m1 ≥ tau1) := by omega
    simp [hnm, hn1, h2]
  · intro ⟨hm, h1, h2, hd⟩
    have hnm : ¬(zMode < tauMode) := by omega
    have hn1 : ¬(m1 ≥ tau1) := by omega
    have hn2 : ¬(m2 ≥ tau2) := by omega
    simp [hnm, hn1, hn2, hd]
  · intro ⟨hm, h1, h2, hd⟩
    have hnm : ¬(zMode < tauMode) := by omega
    have hn1 : ¬(m1 ≥ tau1) := by omega
    have hn2 : ¬(m2 ≥ tau2) := by omega
    have hnd : ¬(d ≥ tauD) := by omega
    simp [hnm, hn1, hn2, hnd]

/-- Theorem 4: Two-Membrane OR Soundness — inside factual mode, triggering EITHER M1 or M2
    guarantees a conflict-deferral verdict in {1, 2, 3} and NEVER clears as Healthy Grounded (0). -/
theorem two_membrane_or_soundness
    (m1 m2 d zMode tau1 tau2 tauD tauMode : Int)
    (hFac : zMode ≥ tauMode)
    (hFire : m1 ≥ tau1 ∨ m2 ≥ tau2) :
    let v := multiDepthTriage m1 m2 d zMode tau1 tau2 tauD tauMode
    (v = 1 ∨ v = 2 ∨ v = 3) ∧ v ≠ 0 := by
  intro v
  unfold v multiDepthTriage
  have hnm : ¬(zMode < tauMode) := by omega
  by_cases h1 : m1 ≥ tau1
  · by_cases h2 : m2 ≥ tau2
    · simp [hnm, h1, h2]
    · simp [hnm, h1, h2]
  · have h2 : m2 ≥ tau2 := by
      rcases hFire with h | h
      · exact absurd h h1
      · exact h
    simp [hnm, h1, h2]

/-- Theorem 5: Creative Immunity — creative mode ALWAYS returns 5, never triggering 1, 2, 3, or 4! -/
theorem multidepth_creative_immunity
    (m1 m2 d zMode tau1 tau2 tauD tauMode : Int)
    (hCre : zMode < tauMode) :
    multiDepthTriage m1 m2 d zMode tau1 tau2 tauD tauMode = 5 := by
  unfold multiDepthTriage
  simp [hCre]

/-- Theorem 6: Exact Healthy-Grounded Equivalence — cleared as `0` iff factual mode AND
    strictly below ALL THREE hazard membranes (M1, M2, and Diffusion). -/
theorem multidepth_healthy_grounded_iff
    (m1 m2 d zMode tau1 tau2 tauD tauMode : Int) :
    multiDepthTriage m1 m2 d zMode tau1 tau2 tauD tauMode = 0 ↔
    (zMode ≥ tauMode ∧ m1 < tau1 ∧ m2 < tau2 ∧ d < tauD) := by
  unfold multiDepthTriage
  constructor
  · intro h0
    by_cases hm : zMode < tauMode
    · simp [hm] at h0
    · by_cases h1 : m1 ≥ tau1
      · by_cases h2 : m2 ≥ tau2
        · simp [hm, h1, h2] at h0
        · simp [hm, h1, h2] at h0
      · by_cases h2 : m2 ≥ tau2
        · simp [hm, h1, h2] at h0
        · by_cases hd : d ≥ tauD
          · simp [hm, h1, h2, hd] at h0
          · refine ⟨by omega, by omega, by omega, by omega⟩
  · intro ⟨hm, h1, h2, hd⟩
    have hnm : ¬(zMode < tauMode) := by omega
    have hn1 : ¬(m1 ≥ tau1) := by omega
    have hn2 : ¬(m2 ≥ tau2) := by omega
    have hnd : ¬(d ≥ tauD) := by omega
    simp [hnm, hn1, hn2, hnd]

-- ============================================================================
-- THEOREM 7: DelSHA == 0 NON-DESTRUCTIVE MULTI-DEPTH SCANNER CONTRACT
-- ============================================================================

structure MultiDepthScannerState (Weights : Type) where
  weights : Weights
  verdict : Int

def runMultiDepthScan {Weights : Type}
    (st : MultiDepthScannerState Weights)
    (m1 m2 d zMode tau1 tau2 tauD tauMode : Int) : MultiDepthScannerState Weights :=
  { weights := st.weights
  , verdict := multiDepthTriage m1 m2 d zMode tau1 tau2 tauD tauMode }

theorem multidepth_v43_delsha_zero_contract {Weights : Type}
    (st : MultiDepthScannerState Weights)
    (m1 m2 d zMode tau1 tau2 tauD tauMode : Int) :
    (runMultiDepthScan st m1 m2 d zMode tau1 tau2 tauD tauMode).weights = st.weights := rfl

#print axioms self_referenced_differential_cancels_persistent_template_offset
#print axioms style_nullspace_projection_invariance
#print axioms multidepth_six_zone_exclusive_complete
#print axioms two_membrane_or_soundness
#print axioms multidepth_creative_immunity
#print axioms multidepth_healthy_grounded_iff
#print axioms multidepth_v43_delsha_zero_contract

end GlasswingMultiDepthMRIv43
