import Init

/- All numbers refer to the integer interface in REPORT.md. No real-valued
   transfer function or leakage assumption enters these safety results. -/
namespace SU4

def clip (l h x : Int) := min h (max l x)
def fits (x : Int) : Prop := -9223372036854775808 ≤ x ∧ x ≤ 9223372036854775807
def near (x y r : Int) : Prop := -r ≤ x - y ∧ x - y ≤ r
def bound (x r : Int) : Prop := -r ≤ x ∧ x ≤ r

theorem clip_range {l h x : Int} (ok : l ≤ h) : l ≤ clip l h x ∧ clip l h x ≤ h := by
  unfold clip
  omega

theorem clip_close {x y r : Int} (l h : Int) (p : near x y r) :
    near (clip l h x) (clip l h y) r := by
  unfold near clip at *
  omega

theorem product {x y : Int} (a : bound x 32768) (b : 0 ≤ y) :
    bound (x*y) (32768*y) := by
  have t := Int.mul_le_mul_of_nonneg_right a.1 b
  have u := Int.mul_le_mul_of_nonneg_right a.2 b
  unfold bound
  omega

theorem term_safe {m x : Int} (hm : bound m 32768) (hx : bound x 2048) :
    bound (m*x) 67108864 := by
  by_cases h : 0 ≤ x
  · have t := product hm h
    unfold bound at *
    omega
  · have t := product hm (show 0 ≤ -x by omega)
    rw [Int.mul_neg] at t
    unfold bound at *
    omega

-- Explicit range of every partial sum in an arbitrary flattened ROM row.
def safeRow (b p q r s : Int) : Prop :=
  fits p ∧ fits q ∧ fits r ∧ fits s ∧ fits (p+q) ∧ fits (r+s) ∧
  fits (b+512) ∧ fits (p+q+(r+s)) ∧ fits (b+p) ∧ fits (b+p+q) ∧
  fits (b+p+q+r) ∧ fits (b+p+q+r+s) ∧ fits (b+p+q+r+s+512) ∧
  bound (b+p+q+r+s+512) 402653696

theorem dot_safe {b m n o p x y z w : Int}
    (hb : bound b 134217728)
    (hm : bound m 32768) (hn : bound n 32768)
    (ho : bound o 32768) (hp : bound p 32768)
    (hx : bound x 2048) (hy : bound y 2048)
    (hz : bound z 2048) (hw : bound w 2048) :
    safeRow b (m*x) (n*y) (o*z) (p*w) := by
  have a := term_safe hm hx
  have c := term_safe hn hy
  have d := term_safe ho hz
  have e := term_safe hp hw
  unfold safeRow fits
  unfold bound at *
  omega

-- Round half away from zero, then rail limit and slew limit in DAC counts.
def sample (v u : Int) := (v*u + (if v*u < 0 then 16383 else 16384)) / 32768
def drive (prev raw : Int) :=
  clip (prev - 5000) (prev + 5000) (clip (-32000) 32000 raw)

theorem su4_atlas_slew_bandwidth_bound {prev : Int} (raw : Int)
    (hp : bound prev 32000) :
    bound (drive prev raw) 32000 ∧ near (drive prev raw) prev 5000 := by
  unfold drive clip near bound at *
  omega

theorem sample_safe {u v : Int} (hu : bound u 32768) (hv : bound v 32000) :
    fits (v*u) ∧ fits (v*u+16383) ∧ fits (v*u+16384) ∧ bound (sample v u) 32000 := by
  have h : bound (v*u) 1048576000 := by
    rw [Int.mul_comm]
    by_cases k : 0 ≤ v
    · have t := product hu k
      unfold bound at *
      omega
    · have t := product hu (show 0 ≤ -v by omega)
      rw [Int.mul_neg] at t
      unfold bound at *
      omega
  unfold fits sample bound at *
  split <;> omega

theorem su4_atlas_dac_rail_safety {b m n o p x y z w prev u lo hi : Int}
    (hb : bound b 134217728)
    (hm : bound m 32768) (hn : bound n 32768)
    (ho : bound o 32768) (hp : bound p 32768)
    (hx : bound x 2048) (hy : bound y 2048)
    (hz : bound z 2048) (hw : bound w 2048)
    (hpv : bound prev 32000) (hu : bound u 32768)
    (hl : -32000 ≤ lo) (hh : hi ≤ 32000) (hok : lo ≤ hi) :
    let v := clip lo hi ((b+m*x+n*y+o*z+p*w+512)/1024)
    safeRow b (m*x) (n*y) (o*z) (p*w) ∧
    fits (v*u) ∧ fits (v*u+16383) ∧ fits (v*u+16384) ∧
    bound (drive prev (sample v u)) 32000 ∧ near (drive prev (sample v u)) prev 5000 := by
  intro v
  have hv : bound v 32000 := by
    unfold bound
    dsimp [v, clip]
    omega
  obtain ⟨a,c,d,_⟩ := sample_safe hu hv
  exact ⟨dot_safe hb hm hn ho hp hx hy hz hw, a,c,d,
    su4_atlas_slew_bandwidth_bound _ hpv⟩

-- A column of a continuous atlas is an integral of bounded, piecewise
-- constant slopes. The residual after each interval is nonnegative.
def spline : List Int → Int → Int → Int
  | [], _, _ => 0
  | m :: ms, w, x => m * min w x + spline ms w (max 0 (x-w))

def good (ms : List Int) := ∀ m ∈ ms, bound m 32768

theorem spline_inc (ms : List Int) (h : good ms) (w x y : Int)
    (h1 : 0 ≤ y) (h2 : y ≤ x) :
    near (spline ms w x) (spline ms w y) (32768*(x-y)) := by
  induction ms generalizing x y with
  | nil =>
    simp only [spline, near]
    omega
  | cons m ms ih =>
    have hm := h m (List.mem_cons_self ..)
    have ht : good ms := fun a ha => h a (List.mem_cons_of_mem m ha)
    have t := ih ht (max 0 (x-w)) (max 0 (y-w)) (by omega) (by omega)
    have u := product hm (show 0 ≤ min w x - min w y by omega)
    rw [Int.mul_sub] at u
    simp only [spline]
    unfold near at *
    unfold bound at u
    omega

def axis (ms : List Int) (w x : Int) := spline ms w (clip (-2048) 2048 x + 2048)
theorem axis_close {x y r : Int} {ms : List Int} (w : Int)
    (h : good ms) (s : near x y r) :
    near (axis ms w x) (axis ms w y) (32768*r) := by
  have e := clip_close (-2048) 2048 s
  have a := clip_range (x := x) (show (-2048:Int) ≤ 2048 by decide)
  have b := clip_range (x := y) (show (-2048:Int) ≤ 2048 by decide)
  unfold axis
  by_cases k : clip (-2048) 2048 y ≤ clip (-2048) 2048 x
  · have t := spline_inc ms h w (clip (-2048) 2048 x + 2048)
      (clip (-2048) 2048 y + 2048) (by omega) (by omega)
    unfold near at *
    omega
  · have t := spline_inc ms h w (clip (-2048) 2048 y + 2048)
      (clip (-2048) 2048 x + 2048) (by omega) (by omega)
    unfold near at *
    omega

def word (a b c d : List Int) (bias lo hi x y z t : Int) :=
  clip lo hi ((bias + axis a 4096 x + axis b 512 y +
    axis c 1024 z + axis d 1024 t + 512) / 1024)

theorem su4_atlas_lipschitz_drift_envelope {a b c d : List Int}
    (ha : good a) (hb : good b) (hc : good c) (hd : good d)
    (bias lo hi : Int) {x y z t x' y' z' t' i j k l : Int}
    (f : near x x' i) (gain : near y y' j)
    (alpha : near z z' k) (zz : near t t' l) :
    near (word a b c d bias lo hi x y z t)
      (word a b c d bias lo hi x' y' z' t') (32*(i+j+k+l)) := by
  have u := axis_close 4096 ha f
  have v := axis_close 512 hb gain
  have w := axis_close 1024 hc alpha
  have s := axis_close 1024 hd zz
  unfold word
  apply clip_close
  unfold near at *
  omega

end SU4
#print axioms SU4.su4_atlas_dac_rail_safety
#print axioms SU4.su4_atlas_slew_bandwidth_bound
#print axioms SU4.su4_atlas_lipschitz_drift_envelope
