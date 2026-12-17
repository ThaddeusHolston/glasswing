/- Integer specifications for the Frontier build. Only the default Init import. -/
namespace Frontier
set_option maxHeartbeats 10000000
set_option maxRecDepth 4096

def expTable : Array Nat := #[65536, 65714, 65892, 66071, 66250, 66429, 66609, 66790, 66971, 67153, 67335, 67517, 67700, 67884, 68068, 68252, 68438, 68623, 68809, 68996, 69183, 69370, 69558, 69747, 69936, 70126, 70316, 70507, 70698, 70889, 71082, 71274, 71468, 71661, 71856, 72050, 72246, 72442, 72638, 72835, 73032, 73230, 73429, 73628, 73828, 74028, 74229, 74430, 74632, 74834, 75037, 75240, 75444, 75649, 75854, 76060, 76266, 76473, 76680, 76888, 77096, 77305, 77515, 77725, 77936, 78147, 78359, 78572, 78785, 78998, 79212, 79427, 79642, 79858, 80075, 80292, 80510, 80728, 80947, 81166, 81386, 81607, 81828, 82050, 82273, 82496, 82719, 82944, 83169, 83394, 83620, 83847, 84074, 84302, 84531, 84760, 84990, 85220, 85451, 85683, 85915, 86148, 86382, 86616, 86851, 87086, 87322, 87559, 87796, 88034, 88273, 88513, 88752, 88993, 89234, 89476, 89719, 89962, 90206, 90451, 90696, 90942, 91188, 91436, 91684, 91932, 92181, 92431, 92682, 92933, 93185, 93438, 93691, 93945, 94200, 94455, 94711, 94968, 95226, 95484, 95743, 96002, 96263, 96524, 96785, 97048, 97311, 97575, 97839, 98104, 98370, 98637, 98905, 99173, 99442, 99711, 99982, 100253, 100524, 100797, 101070, 101344, 101619, 101895, 102171, 102448, 102726, 103004, 103283, 103564, 103844, 104126, 104408, 104691, 104975, 105260, 105545, 105831, 106118, 106406, 106694, 106984, 107274, 107565, 107856, 108149, 108442, 108736, 109031, 109326, 109623, 109920, 110218, 110517, 110816, 111117, 111418, 111720, 112023, 112327, 112631, 112937, 113243, 113550, 113858, 114167, 114476, 114787, 115098, 115410, 115723, 116036, 116351, 116667, 116983, 117300, 117618, 117937, 118257, 118577, 118899, 119221, 119544, 119869, 120194, 120519, 120846, 121174, 121502, 121832, 122162, 122493, 122825, 123158, 123492, 123827, 124163, 124500, 124837, 125176, 125515, 125855, 126197, 126539, 126882, 127226, 127571, 127917, 128263, 128611, 128960, 129310, 129660, 130012, 130364, 130718, 131072]
def tab (i : Nat) : Nat := expTable[i]?.getD 131072
theorem tableOK :
    expTable.size = 257 ∧ (List.range 256).all (fun i =>
      decide (65536 ≤ tab i ∧ tab i ≤ tab (i+1) ∧ tab (i+1) ≤ 131072)) = true := by
  decide +kernel
theorem adjacent (i : Nat) (hi : i < 256) :
    65536 ≤ tab i ∧ tab i ≤ tab (i+1) ∧ tab (i+1) ≤ 131072 := by
  have h := List.all_eq_true.mp tableOK.2 i (List.mem_range.mpr hi)
  exact of_decide_eq_true h
theorem ordered (i j : Nat) (h : i ≤ j) (hj : j ≤ 256) : tab i ≤ tab j := by
  induction j with
  | zero => have : i = 0 := by omega
            subst i
            exact Nat.le_refl _
  | succ j ih =>
    by_cases hh : i = j+1
    · rw [hh]; exact Nat.le_refl _
    · exact Nat.le_trans (ih (by omega) (by omega)) (adjacent j (by omega)).2.1

def interp (i r : Nat) : Nat := tab i + (tab (i+1) - tab i) * r / 256
def mant (x : Nat) : Nat := interp (x/256) (x%256)
theorem inside (i r : Nat) (hi : i < 256) (hr : r < 256) :
    tab i ≤ interp i r ∧ interp i r ≤ tab (i+1) := by
  have ha := (adjacent i hi).2.1
  have h := Nat.div_le_div_right (c := 256)
    (Nat.mul_le_mul_left (tab (i+1)-tab i) (show r ≤ 256 by omega))
  rw [Nat.mul_div_cancel _ (by decide : 0 < 256)] at h
  unfold interp
  omega
theorem limits (x : Nat) (hx : x < 65536) : 65536 ≤ mant x ∧ mant x ≤ 131072 := by
  have ha := adjacent (x/256) (by omega)
  have hb := inside (x/256) (x%256) (by omega) (by omega)
  exact ⟨Nat.le_trans ha.1 hb.1, Nat.le_trans hb.2 ha.2.2⟩

theorem mantMono (x y : Nat) (h : x ≤ y) (hy : y < 65536) : mant x ≤ mant y := by
  by_cases eq : x/256 = y/256
  · unfold mant interp
    rw [eq]
    exact Nat.add_le_add_left (Nat.div_le_div_right (Nat.mul_le_mul_left _ (by omega))) _
  · exact Nat.le_trans (inside _ _ (show x/256 < 256 by omega) (show x%256 < 256 by omega)).2
      (Nat.le_trans (ordered (x/256+1) (y/256) (by omega) (by omega))
        (inside _ _ (by omega) (by omega)).1)

-- Bias exponent by 16 to model both shift directions with a single Nat division.
def biased (x : Int) : Nat := min 2031615 (x + 1048576).toNat
def scaled (u : Nat) := mant (u%65536) * 2^(u/65536)
def exp2 (x : Int) : Nat := max 1 (scaled (biased x) / 65536)
theorem scaledMono (u v : Nat) (h : u ≤ v) : scaled u ≤ scaled v := by
  unfold scaled
  by_cases eq : u/65536 = v/65536
  · rw [eq]
    exact Nat.mul_le_mul_right _ (mantMono _ _ (by omega) (by omega))
  · calc
      _ ≤ 131072 * 2^(u/65536) :=
        Nat.mul_le_mul_right _ (limits (u%65536) (by omega)).2
      _ = 65536 * 2^(u/65536+1) := by
        rw [Nat.pow_succ, Nat.mul_comm (2^(u/65536)) 2, ← Nat.mul_assoc]
      _ ≤ _ := Nat.mul_le_mul (limits (v%65536) (by omega)).1
                   (Nat.pow_le_pow_right (by decide) (by omega))

theorem q16_lut_exp2_monotone_and_positive (x y : Int) (h : x ≤ y) :
    0 < exp2 x ∧ exp2 x ≤ exp2 y := by
  have hb : biased x ≤ biased y := by unfold biased; omega
  have hg := Nat.div_le_div_right (c:=65536) (scaledMono _ _ hb)
  unfold exp2
  omega

def expo (lo hi x : Int) : Int :=
  Int.ofNat (exp2 ((max lo (min hi x) * 94548) / 65536))
def curvature (l e : Int) := ((411775 + e)*65536 + l - 1)/l
def total (l n s : Int) := l + ((n-1)*l*s)/65536
theorem rails (l e n s : Int) (hl : 0 < l) (he : 0 < e) (hn : 1 ≤ n)
    (hs : 1 ≤ s ∧ s ≤ 65535) :
    411775 * 65536 < l * curvature l e ∧ l ≤ total l n s ∧ total l n s ≤ n*l := by
  constructor
  · have hm := Int.emod_lt_of_pos ((411775+e)*65536+l-1) hl
    have hd := Int.mul_ediv_add_emod ((411775+e)*65536+l-1) l
    unfold curvature
    omega
  · have ha : 0 ≤ (n-1)*l := Int.mul_nonneg (by omega) (by omega)
    have hp := Int.ediv_nonneg (Int.mul_nonneg ha (by omega : 0 ≤ s)) (by decide : (0 : Int) ≤ 65536)
    have hh := Int.ediv_le_ediv (by decide : (0 : Int) < 65536)
      (Int.mul_le_mul_of_nonneg_left (by omega : s ≤ 65536) ha)
    rw [Int.mul_ediv_cancel _ (by decide : (65536 : Int) ≠ 0)] at hh
    have heq : (n-1)*l = n*l-l := by rw [Int.sub_mul, Int.one_mul]
    unfold total
    omega

def sigTable : Array Nat := #[22, 23, 25, 27, 28, 30, 32, 34, 36, 39, 41, 44, 47, 50, 53, 56, 60, 64, 68, 72, 77, 82, 87, 92, 98, 105, 111, 119, 126, 134, 143, 152, 162, 172, 184, 195, 208, 221, 236, 251, 267, 284, 302, 321, 342, 364, 387, 412, 439, 467, 497, 528, 562, 598, 636, 677, 720, 766, 815, 867, 922, 980, 1042, 1109, 1179, 1253, 1333, 1417, 1506, 1601, 1701, 1808, 1921, 2041, 2168, 2303, 2446, 2598, 2758, 2928, 3108, 3298, 3500, 3713, 3938, 4176, 4427, 4692, 4971, 5266, 5577, 5904, 6249, 6611, 6992, 7392, 7812, 8252, 8714, 9197, 9702, 10230, 10782, 11357, 11955, 12579, 13226, 13898, 14595, 15316, 16062, 16832, 17625, 18442, 19282, 20143, 21025, 21928, 22849, 23788, 24743, 25712, 26695, 27689, 28693, 29705, 30723, 31744, 32768, 33792, 34813, 35831, 36843, 37847, 38841, 39824, 40793, 41748, 42687, 43608, 44511, 45393, 46254, 47094, 47911, 48704, 49474, 50220, 50941, 51638, 52310, 52957, 53581, 54179, 54754, 55306, 55834, 56339, 56822, 57284, 57724, 58144, 58544, 58925, 59287, 59632, 59959, 60270, 60565, 60844, 61109, 61360, 61598, 61823, 62036, 62238, 62428, 62608, 62778, 62938, 63090, 63233, 63368, 63495, 63615, 63728, 63835, 63935, 64030, 64119, 64203, 64283, 64357, 64427, 64494, 64556, 64614, 64669, 64721, 64770, 64816, 64859, 64900, 64938, 64974, 65008, 65039, 65069, 65097, 65124, 65149, 65172, 65194, 65215, 65234, 65252, 65269, 65285, 65300, 65315, 65328, 65341, 65352, 65364, 65374, 65384, 65393, 65402, 65410, 65417, 65425, 65431, 65438, 65444, 65449, 65454, 65459, 65464, 65468, 65472, 65476, 65480, 65483, 65486, 65489, 65492, 65495, 65497, 65500, 65502, 65504, 65506, 65508, 65509, 65511, 65513, 65514]
def sigRaw (x : Int) : Int :=
  if x ≤ -524288 then 1 else if x ≥ 524288 then 65535 else
  let u := (x+524288).toNat
  let i := u / 4096
  let a := sigTable[i]?.getD 1
  let b := sigTable[i+1]?.getD 65535
  Int.ofNat (a + (b-a)*(u%4096)/4096)
-- The outer rail makes the bound independent of numerical approximation.
def sigRail (s : Int) := max 1 (min 65535 s)
def countRail (n : Int) := max 1 (min 255 n)
theorem expoPos (a b x : Int) : 0 < expo a b x := by
  unfold expo
  exact Int.natCast_pos.mpr (q16_lut_exp2_monotone_and_positive _ _ (Int.le_refl _)).1
theorem q16_ceiling_fenchel_milnor_and_torus_bounds (p0 p1 p2 n : Int) :
    let l := expo (-262144) 524288 p0
    let e := expo (-655360) 655360 p2
    let t := total l (countRail n) (sigRail (sigRaw p1))
    411775 * 65536 < l * curvature l e ∧ 710 * 65536 * 65536 < 113 * (l * curvature l e) ∧ l ≤ t ∧ t ≤ countRail n * l := by
  have h := rails _ _ (countRail n) (sigRail (sigRaw p1))
    (expoPos (-262144) 524288 p0) (expoPos (-655360) 655360 p2)
    (by unfold countRail; omega) (by unfold sigRail; omega)
  exact ⟨h.1, by omega, h.2⟩

def mirror (i : Fin 32) : Fin 32 := ⟨31-i.val,by omega⟩
def fold (i : Fin 32) := min i.val (31-i.val)
theorem rev (i : Fin 32) : fold (mirror i) = fold i := by
  simp only [fold,mirror]
  omega
def orbit (i j : Fin 32) : Fin 136 :=
  let h := max (fold i) (fold j)
  let l := min (fold i) (fold j)
  ⟨h*(h+1)/2+l,by
    have hh : h ≤ 15 := by unfold h fold; omega
    have hl : l ≤ 15 := by unfold l fold; omega
    have b := Nat.mul_le_mul hh (show h+1 ≤ 16 by omega)
    omega⟩
theorem d4_32x32_orbit_lift_exact_invariance (u : Fin 136 → Int) (i j : Fin 32) :
    u (orbit j (mirror i)) = u (orbit i j) ∧ u (orbit i (mirror j)) = u (orbit i j) := by
  constructor
  · apply congrArg u
    apply Fin.ext
    simp only [orbit,rev,Nat.max_comm (fold j) (fold i),Nat.min_comm (fold j) (fold i)]
  · apply congrArg u
    apply Fin.ext
    simp only [orbit,rev]

-- Coordinates can be any finite list. Each row may have its own coefficients.
def dot {D : Type} (a x : D → Int) : List D → Int
  | [] => 0
  | i::is => a i * x i + dot a x is
theorem linear {D : Type} (a x y : D → Int) (ds : List D) :
    dot a (fun i => x i + y i) ds = dot a x ds + dot a y ds := by
  induction ds with
  | nil => rfl
  | cons i is ih =>
    simp only [dot,Int.mul_add,ih]
    omega
theorem constructive_seed_orthogonal_training_invariance {D R : Type}
    (ds : List D) (A : R → D → Int) (b : R → Int) (x grad : Nat → D → Int)
    (init : ∀ r, dot (A r) (x 0) ds = b r)
    (step : ∀ t, x (t+1) = fun i => x t i + grad t i)
    (orth : ∀ t r, dot (A r) (grad t) ds = 0) (t : Nat) (r : R) :
    dot (A r) (x t) ds = b r := by
  induction t with
  | zero => exact init r
  | succ t ih => rw [step,linear,ih,orth,Int.add_zero]

theorem xc7_gate_bitvec_soundness (b d : BitVec 32) (e : BitVec 32) :
    (b.signExtend 33 + d.signExtend 33) + (-d.signExtend 33) = b.signExtend 33 ∧
    411775 < ((411775 : BitVec 33) + (if e = 0 then 1 else e.zeroExtend 33)).toNat := by
  constructor
  · rw [BitVec.add_neg_eq_sub, BitVec.add_sub_cancel]
  · by_cases h : e = 0
    · rw [ite_eq_left h]; decide
    · have ht : e.toNat ≠ 0 := fun he => h (BitVec.eq_of_toNat_eq (he.trans BitVec.toNat_zero.symm))
      rw [ite_eq_right h, BitVec.toNat_add]
      have hz : (e.zeroExtend 33).toNat = e.toNat :=
        BitVec.toNat_setWidth_of_le (by decide : 32 ≤ 33)
      rw [hz]
      change 411775 < (411775 + e.toNat) % 2^33
      have hs := e.isLt
      omega

#print axioms q16_lut_exp2_monotone_and_positive
#print axioms q16_ceiling_fenchel_milnor_and_torus_bounds
#print axioms d4_32x32_orbit_lift_exact_invariance
#print axioms constructive_seed_orthogonal_training_invariance
#print axioms xc7_gate_bitvec_soundness
end Frontier
