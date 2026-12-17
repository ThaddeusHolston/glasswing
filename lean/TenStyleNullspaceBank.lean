/-
  TenStyleNullspaceBank.lean — PROJECT GLASSWING SOFT-MATTER SEMANTIC MRI IV (v44)
  Pure-Init Lean 4.37.0 Formal Proofs for the 10-Style Nullspace Bank & Unseen-Style Calibration:
    1. `k_style_nullspace_zero_centroid_spread`:
       If stain fiber `e` is orthogonal to every style-shift `mu_s - mu_0`, then EVERY style `s`
       in the K-style bank shares the exact same scalar baseline `<mu_s, e> = <mu_0, e>`.
    2. `affine_hull_unseen_style_zero_offset`:
       If an unseen test template baseline `mu_test` lies in the integer affine span of train
       styles (`mu_test = mu_0 + a1*(mu_1 - mu_0) + a2*(mu_2 - mu_0) + a3*(mu_3 - mu_0)`),
       then `<mu_test, e> = <mu_0, e>` identically — ZERO threshold offset shift!
    3. `nullspace_monotone_style_bank_preservation`:
       Extending a style bank with new style shifts preserves orthogonality to ALL prior
       style shifts in the bank.
    4. `v44_six_zone_creative_immunity_and_or_soundness`:
       Exact 6-zone integer triage contract (Creative Immunity -> 5, M1/M2 OR -> {1,2,3},
       Healthy Grounded iff factual & below all 3 hazard membranes).
    5. `ten_style_v44_delsha_zero_contract`:
       Bit-identical `DelSHA == 0` non-destructive microscopy contract.

  Zero Mathlib, zero external imports, zero custom axioms, `-DwarningAsError=true`.
-/

import Init

namespace GlasswingTenStyleMRIv44

def dot3 (a0 a1 a2 b0 b1 b2 : Int) : Int :=
  a0 * b0 + a1 * b1 + a2 * b2

-- ============================================================================
-- THEOREM 1: K-STYLE NULLSPACE ZERO CENTROID SPREAD
-- ============================================================================

/-- If `e` is orthogonal to the style shift `mu_s - mu_0`, then style `s` has the exact
    same scalar baseline projection as reference style `0`: `<mu_s, e> = <mu_0, e>`. -/
theorem k_style_nullspace_zero_centroid_spread
    (m00 m01 m02 ms0 ms1 ms2 e0 e1 e2 : Int)
    (hOrth : dot3 (ms0 - m00) (ms1 - m01) (ms2 - m02) e0 e1 e2 = 0) :
    dot3 ms0 ms1 ms2 e0 e1 e2 = dot3 m00 m01 m02 e0 e1 e2 := by
  unfold dot3 at *
  have hsub :
      (ms0 - m00) * e0 + (ms1 - m01) * e1 + (ms2 - m02) * e2 =
      (ms0 * e0 + ms1 * e1 + ms2 * e2) - (m00 * e0 + m01 * e1 + m02 * e2) := by
    simp only [Int.sub_mul]
    omega
  omega

-- ============================================================================
-- THEOREM 2: AFFINE-HULL UNSEEN STYLE ZERO THRESHOLD SHIFT
-- ============================================================================

/-- Any unseen test template baseline lying in the affine span of the K training style shifts
    `mu_test = mu_0 + a1 * v1 + a2 * v2 + a3 * v3` (where `<v_j, e> = 0`) experiences
    EXACT ZERO baseline threshold shift: `<mu_test, e> = <mu_0, e>`! -/
theorem affine_hull_unseen_style_zero_offset
    (m00 m01 m02 v10 v11 v12 v20 v21 v22 v30 v31 v32 e0 e1 e2 a1 a2 a3 : Int)
    (h1 : dot3 v10 v11 v12 e0 e1 e2 = 0)
    (h2 : dot3 v20 v21 v22 e0 e1 e2 = 0)
    (h3 : dot3 v30 v31 v32 e0 e1 e2 = 0) :
    dot3 (m00 + a1 * v10 + a2 * v20 + a3 * v30)
         (m01 + a1 * v11 + a2 * v21 + a3 * v31)
         (m02 + a1 * v12 + a2 * v22 + a3 * v32)
         e0 e1 e2 =
    dot3 m00 m01 m02 e0 e1 e2 := by
  unfold dot3 at *
  have hlin :
      (m00 + a1 * v10 + a2 * v20 + a3 * v30) * e0 +
      (m01 + a1 * v11 + a2 * v21 + a3 * v31) * e1 +
      (m02 + a1 * v12 + a2 * v22 + a3 * v32) * e2 =
      (m00 * e0 + m01 * e1 + m02 * e2) +
      a1 * (v10 * e0 + v11 * e1 + v12 * e2) +
      a2 * (v20 * e0 + v21 * e1 + v22 * e2) +
      a3 * (v30 * e0 + v31 * e1 + v32 * e2) := by
    simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
    omega
  rw [hlin, h1, h2, h3]
  simp only [Int.mul_zero, Int.add_zero]

-- ============================================================================
-- THEOREM 3: MONOTONE STYLE-BANK NULLSPACE PRESERVATION
-- ============================================================================

/-- If `e` is orthogonal to every style-shift vector in an extended bank `oldBank ++ newBank`,
    then `e` remains orthogonal to every style-shift vector in `oldBank` (zero regression!). -/
theorem nullspace_monotone_style_bank_preservation {Vec : Type}
    (isOrth : Vec → Prop) (oldBank newBank : List Vec)
    (hAll : ∀ v, v ∈ (oldBank ++ newBank) → isOrth v) :
    ∀ v, v ∈ oldBank → isOrth v := by
  intro v hv
  exact hAll v (List.mem_append_left newBank hv)

-- ============================================================================
-- THEOREM 4: 6-ZONE CREATIVE IMMUNITY, TWO-MEMBRANE OR & HEALTHY-GROUNDED IFF
-- ============================================================================

def multiDepthTriageV44 (m1 m2 d zMode tau1 tau2 tauD tauMode : Int) : Int :=
  if zMode < tauMode then 5
  else if m1 ≥ tau1 ∧ m2 ≥ tau2 then 3
  else if m1 ≥ tau1 then 1
  else if m2 ≥ tau2 then 2
  else if d ≥ tauD then 4
  else 0

theorem v44_six_zone_creative_immunity_and_or_soundness
    (m1 m2 d zMode tau1 tau2 tauD tauMode : Int) :
    (zMode < tauMode → multiDepthTriageV44 m1 m2 d zMode tau1 tau2 tauD tauMode = 5) ∧
    (zMode ≥ tauMode ∧ (m1 ≥ tau1 ∨ m2 ≥ tau2) →
      let v := multiDepthTriageV44 m1 m2 d zMode tau1 tau2 tauD tauMode
      (v = 1 ∨ v = 2 ∨ v = 3) ∧ v ≠ 0) ∧
    (multiDepthTriageV44 m1 m2 d zMode tau1 tau2 tauD tauMode = 0 ↔
      (zMode ≥ tauMode ∧ m1 < tau1 ∧ m2 < tau2 ∧ d < tauD)) := by
  unfold multiDepthTriageV44
  refine ⟨?_, ?_, ?_⟩
  · intro h; simp [h]
  · intro ⟨hFac, hFire⟩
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
  · constructor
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
-- THEOREM 5: DelSHA == 0 NON-DESTRUCTIVE 10-STYLE BANK CONTRACT
-- ============================================================================

structure TenStyleScanner (Weights : Type) where
  weights : Weights
  verdict : Int

def scanV44 {Weights : Type}
    (st : TenStyleScanner Weights)
    (m1 m2 d zMode tau1 tau2 tauD tauMode : Int) : TenStyleScanner Weights :=
  { weights := st.weights
  , verdict := multiDepthTriageV44 m1 m2 d zMode tau1 tau2 tauD tauMode }

theorem ten_style_v44_delsha_zero_contract {Weights : Type}
    (st : TenStyleScanner Weights)
    (m1 m2 d zMode tau1 tau2 tauD tauMode : Int) :
    (scanV44 st m1 m2 d zMode tau1 tau2 tauD tauMode).weights = st.weights := rfl

#print axioms k_style_nullspace_zero_centroid_spread
#print axioms affine_hull_unseen_style_zero_offset
#print axioms nullspace_monotone_style_bank_preservation
#print axioms v44_six_zone_creative_immunity_and_or_soundness
#print axioms ten_style_v44_delsha_zero_contract

end GlasswingTenStyleMRIv44
