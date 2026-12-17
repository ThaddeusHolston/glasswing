import Init
set_option autoImplicit false
set_option maxRecDepth 20000
set_option maxHeartbeats 8000000
namespace Cryo

def bit (a t : Int) : Int := if a ≥ t then 1 else 0
theorem bit_bound (a t : Int) : 0 ≤ bit a t ∧ bit a t ≤ 1 := by
  unfold bit
  split <;> omega

def orthant (a b c d i j k l : Int) : Int :=
  8 * bit a i + 4 * bit b j + 2 * bit c k + bit d l

theorem orthant_address (a b c d i j k l : Int) :
    0 ≤ orthant a b c d i j k l ∧ orthant a b c d i j k l < 16 := by
  have := bit_bound a i
  have h := bit_bound b j
  have h' := bit_bound c k
  have h'' := bit_bound d l
  unfold orthant
  omega

def rank3 (a x y z : Int) := bit a x + bit a y + bit a z
theorem rank_bound (a x y z : Int) : 0 ≤ rank3 a x y z ∧ rank3 a x y z ≤ 3 := by
  have := bit_bound a x
  have h := bit_bound a y
  have k := bit_bound a z
  unfold rank3
  omega

theorem grid_address (a b i j k l m n : Int) :
    0 ≤ 4 * rank3 a i j k + rank3 b l m n ∧
    4 * rank3 a i j k + rank3 b l m n < 16 := by
  have := rank_bound a i j k
  have h := rank_bound b l m n
  omega

def fits (lo hi x : Int) : Prop := lo ≤ x ∧ x ≤ hi
def sample := fits (-2048) 2047
def weight := fits (-127) 127
def bias := fits (-1048575) 1048575
def word := fits (-8388608) 8388607
def sat (x : Int) := if x < -2048 then -2048 else if x > 2047 then 2047 else x

theorem saturated (x : Int) : sample (sat x) := by
  unfold sample fits sat
  split <;> try split
  all_goals omega

theorem sum_bound (xs : List Int) (h : ∀ a ∈ xs, fits (-32768) 32767 a) :
    -32768 * (xs.length : Int) ≤ xs.sum ∧ xs.sum ≤ 32767 * (xs.length : Int) := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    have ha := h a (by simp)
    have ht := ih (fun b hb => h b (by simp [hb]))
    unfold fits at ha
    simp only [List.sum_cons, List.length_cons, Int.natCast_add, Int.natCast_one]
    omega

theorem raw_prefix_safe (xs : List Int) (n : xs.length ≤ 514)
    (h : ∀ a ∈ xs, fits (-32768) 32767 a) :
    fits (-33554432) 33554431 xs.sum := by
  have := sum_bound xs h
  unfold fits
  omega

theorem product_bound (x w : Int) (hx : sample x) (hw : weight w) :
    -260096 ≤ x*w ∧ x*w ≤ 260096 := by
  unfold sample fits at hx
  unfold weight fits at hw
  have a : x.natAbs ≤ 2048 := by omega
  have b : w.natAbs ≤ 127 := by omega
  have c : (x*w).natAbs ≤ 2048 * 127 := by
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul a b
  omega

def plane (x y z t a b c d e : Int) := e + x*a + y*b + z*c + t*d

theorem all_partials (x y z t a b c d e : Int)
    (hx : sample x) (hy : sample y) (hz : sample z) (ht : sample t)
    (ha : weight a) (hb : weight b) (hc : weight c) (hd : weight d) (he : bias e) :
    word (e+x*a) ∧ word (e+x*a+y*b) ∧ word (e+x*a+y*b+z*c) ∧
    word (x*a+y*b) ∧ word (z*c+t*d) ∧ word (x*a+y*b+(z*c+t*d)) ∧
    fits (-2088959) 2088959 (plane x y z t a b c d e) := by
  have i := product_bound x a hx ha
  have j := product_bound y b hy hb
  have k := product_bound z c hz hc
  have l := product_bound t d ht hd
  unfold bias fits at he
  unfold plane word fits
  omega

theorem split_product (x hi lo : Int) (hx : sample x)
    (hh : fits (-8) 7 hi) (hl : fits 0 15 lo) :
    fits (-65536) 65535 (x*hi) ∧ fits (-65536) 65535 (x*lo) ∧
    word (x*hi*16) ∧ x*(lo+hi*16) = x*lo+x*hi*16 := by
  unfold sample fits at hx
  unfold fits at hh hl
  have a : x.natAbs ≤ 2048 := by omega
  have b : hi.natAbs ≤ 8 := by omega
  have c : lo.natAbs ≤ 15 := by omega
  have d : (x*hi).natAbs ≤ 2048*8 := by rw [Int.natAbs_mul]; exact Nat.mul_le_mul a b
  have e : (x*lo).natAbs ≤ 2048*15 := by rw [Int.natAbs_mul]; exact Nat.mul_le_mul a c
  rw [Int.mul_add, ← Int.mul_assoc x hi 16]
  unfold word fits
  omega

def win (a b c : Int) : Nat :=
  if c > max a b then 2 else if a ≥ b then 0 else 1
def gap (a b c : Int) :=
  if c > max a b then c - max a b else max a b - max (min a b) c
theorem top_two (a b c : Int) :
    (win a b c = 0 ∧ gap a b c = a - max b c ∧ a ≥ max b c) ∨
    (win a b c = 1 ∧ gap a b c = b - max a c ∧ b ≥ max a c) ∨
    (win a b c = 2 ∧ gap a b c = c - max a b ∧ c > max a b) := by
  unfold win gap
  split <;> try split
  all_goals omega

theorem gap_safe (a b c : Int) (ha : fits (-2088959) 2088959 a)
    (hb : fits (-2088959) 2088959 b) (hc : fits (-2088959) 2088959 c) :
    0 ≤ gap a b c ∧ gap a b c ≤ 4177918 ∧ word (gap a b c) := by
  have := top_two a b c
  unfold fits at ha hb hc
  unfold word fits
  omega

theorem binary_safe (a : Int) (ha : fits (-2088959) 2088959 a) :
    word (if a ≥ 0 then a else -a) := by
  unfold fits at ha
  unfold word fits
  split <;> omega

def bucket (g : Nat) := min 31 (g / 2048)
theorem lut_address (g : Nat) : bucket g < 32 := by unfold bucket; omega

def send (winner : Nat) (conf : Int) : Int :=
  if winner = 2 ∨ conf < 36 then 0 else if winner = 1 then conf else -conf
theorem soft_erasure (y : Nat) (q : Int) (hq : 0 ≤ q ∧ q ≤ 127) :
    (send y q = 0 ↔ y = 2 ∨ q < 36) ∧
    fits (-127) 127 (send y q) ∧
    (send y q ≠ 0 → 36 ≤ q ∧ y ≠ 2 ∧ (send y q > 0 ↔ y = 1)) := by
  unfold send fits
  split <;> try split
  all_goals omega

theorem stable_winner (a b c a' b' c' eps : Int)
    (h : gap a b c > 2*eps) (ha : fits (-eps) eps (a'-a))
    (hb : fits (-eps) eps (b'-b)) (hc : fits (-eps) eps (c'-c)) :
    win a' b' c' = win a b c := by
  have t := top_two a b c
  have u := top_two a' b' c'
  unfold fits at ha hb hc
  omega

-- The erasure proof is about threshold policy. It does not assert a probability model.

def weightsOk (w : List Int) : Bool := w.all fun x => decide (-127 ≤ x ∧ x ≤ 127)
def biasOk (w : List Int) : Bool := w.all fun x => decide (-1048575 ≤ x ∧ x ≤ 1048575)
def lutOk (w : List Nat) : Bool :=
  w.length == 32 && w.all (fun x => x ≤ 127) &&
  (w.zip (w.drop 1)).all (fun p => p.1 ≤ p.2)

-- Input SHA256 80522043f9cb13b2400771e0126409fb02f7d4c6c52eec735fd562ec7502ba89
theorem mux_constants_0 : weightsOk [61, 1, 1, 3, 4, 36, -1, 4, 1, -5, 45, -1, 5, 5, -4, 11, 59, 5, 3, 3, 7, 13, -1, -1, 1, -13, 45, -5, 6, -7, 3, 20, 50, -2, 71, 18, 1, 18, -1, 0, 1, 0, 29, 2, 8, 6, 39, 44, 50, -10, 65, -26, 4, -3, -10, 0, -1, 7, 25, -2, 4, 1, 5, 21, 63, 5, -5, 0, 3, 5, 7, 3, 2, 3, 42, -2, 1, 11, -6, 16, 56, 7, -3, 7, 2, 13, 2, -1, 7, 6, 48, -3, 6, -1, 4, 17, 54, 10, 79, 20, 0, 9, 6, 0, -5, -3, 35, -1, 6, 8, 44, 44, 52, 9, 71, -24, -1, 22, 6, -1, -6, -5, 27, -3, 13, -5, 3, 11, 123, 5, -9, -4, -1, 22, -6, 9, -6, -2, 31, 2, 1, -1, -7, 17, 127, 8, -10, -5, 2, 9, 0, 5, -3, 0, 21, -5, -1, 5, -8, 20, 104, -2, 14, 2, 0, 18, 4, 3, -5, -3, 28, 5, -13, 3, 20, 42, 105, -4, 32, -29, 2, 7, -10, 2, -7, 9, 15, -9, -11, 16, 8, 33, 126, 9, -12, 0, 5, -11, 4, 2, -3, -1, 31, -2, 1, 11, -5, 22, 126, 2, -15, -9, 0, -2, 4, -2, -4, 1, 22, 0, 2, -3, 0, 22, 100, 13, 12, 8, 5, -3, 6, 3, -6, -14, 29, -2, -14, 11, 25, 40, 98, 0, 28, -37, 4, 22, 1, -5, -12, -17, 16, -6, -10, -4, 6, 30] = true := by decide +kernel
theorem mux_constants_1 : biasOk [-53742, -55046, -20539, -33918, -58251, -34985, -10211, 14604, -76568, -36962, 12424, -62909, -37301, -19828, 13364, 7518, -57341, 14645, -28253, -41569, -63937, 13078, -31865, 11806, -92362, 14385, 16057, -67789, -57793, 3833, 25230, 17126, -80482, -42541, -19012, -29438, -84301, -33896, -16803, 10652, -70607, -40242, 18344, -37512, -51827, -28072, 27357, -6355, -88524, 30029, -21408, -44446, -75018, 31586, -22486, 12366, -80766, 22417, 30844, -47773, -38558, 7050, 48654, 13053] = true := by decide +kernel
theorem mux_constants_2 : lutOk [1, 6, 13, 16, 24, 24, 26, 32, 39, 39, 50, 50, 50, 57, 62, 62, 62, 70, 70, 70, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83] = true := by decide +kernel
theorem mux_constants_3 : lutOk [0, 0, 0, 0, 0, 0, 0, 0, 18, 44, 44, 46, 51, 54, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60] = true := by decide +kernel
theorem mux_constants_4 : lutOk [0, 0, 0, 0, 0, 0, 6, 20, 27, 36, 41, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51] = true := by decide +kernel
theorem mux_constants_5 : lutOk [0, 0, 0, 0, 17, 17, 21, 36, 36, 44, 44, 44, 44, 53, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61] = true := by decide +kernel

def mux_q0 (i : Nat) : Int := (([1, 6, 13, 16, 24, 24, 26, 32, 39, 39, 50, 50, 50, 57, 62, 62, 62, 70, 70, 70, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83] : List Int)[i]?).getD 0

theorem mux_q0_threshold (g winner : Nat) :
    send winner (mux_q0 (bucket g)) = 0 ↔ winner = 2 ∨ g < 16384 := by
  have table : ∀ i : Fin 32, (0 ≤ mux_q0 i.val ∧ mux_q0 i.val ≤ 127) ∧
      (mux_q0 i.val < 36 ↔ i.val < 8) := by decide +kernel
  have t := table ⟨bucket g, lut_address g⟩
  change (0 ≤ mux_q0 (bucket g) ∧ mux_q0 (bucket g) ≤ 127) ∧
      (mux_q0 (bucket g) < 36 ↔ bucket g < 8) at t
  rw [(soft_erasure winner _ t.1).1, t.2]
  unfold bucket
  omega

def mux_q1 (i : Nat) : Int := (([0, 0, 0, 0, 0, 0, 0, 0, 18, 44, 44, 46, 51, 54, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60] : List Int)[i]?).getD 0

theorem mux_q1_threshold (g winner : Nat) :
    send winner (mux_q1 (bucket g)) = 0 ↔ winner = 2 ∨ g < 18432 := by
  have table : ∀ i : Fin 32, (0 ≤ mux_q1 i.val ∧ mux_q1 i.val ≤ 127) ∧
      (mux_q1 i.val < 36 ↔ i.val < 9) := by decide +kernel
  have t := table ⟨bucket g, lut_address g⟩
  change (0 ≤ mux_q1 (bucket g) ∧ mux_q1 (bucket g) ≤ 127) ∧
      (mux_q1 (bucket g) < 36 ↔ bucket g < 9) at t
  rw [(soft_erasure winner _ t.1).1, t.2]
  unfold bucket
  omega

def mux_q2 (i : Nat) : Int := (([0, 0, 0, 0, 0, 0, 6, 20, 27, 36, 41, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51] : List Int)[i]?).getD 0

theorem mux_q2_threshold (g winner : Nat) :
    send winner (mux_q2 (bucket g)) = 0 ↔ winner = 2 ∨ g < 18432 := by
  have table : ∀ i : Fin 32, (0 ≤ mux_q2 i.val ∧ mux_q2 i.val ≤ 127) ∧
      (mux_q2 i.val < 36 ↔ i.val < 9) := by decide +kernel
  have t := table ⟨bucket g, lut_address g⟩
  change (0 ≤ mux_q2 (bucket g) ∧ mux_q2 (bucket g) ≤ 127) ∧
      (mux_q2 (bucket g) < 36 ↔ bucket g < 9) at t
  rw [(soft_erasure winner _ t.1).1, t.2]
  unfold bucket
  omega

def mux_q3 (i : Nat) : Int := (([0, 0, 0, 0, 17, 17, 21, 36, 36, 44, 44, 44, 44, 53, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61] : List Int)[i]?).getD 0

theorem mux_q3_threshold (g winner : Nat) :
    send winner (mux_q3 (bucket g)) = 0 ↔ winner = 2 ∨ g < 14336 := by
  have table : ∀ i : Fin 32, (0 ≤ mux_q3 i.val ∧ mux_q3 i.val ≤ 127) ∧
      (mux_q3 i.val < 36 ↔ i.val < 7) := by decide +kernel
  have t := table ⟨bucket g, lut_address g⟩
  change (0 ≤ mux_q3 (bucket g) ∧ mux_q3 (bucket g) ≤ 127) ∧
      (mux_q3 (bucket g) < 36 ↔ bucket g < 7) at t
  rw [(soft_erasure winner _ t.1).1, t.2]
  unfold bucket
  omega
theorem qick_constants_0 : weightsOk [65, -73, 84, -40, 37, -83, 27, -28, 11, -12, 15, -22, 50, -110, 74, -72, 37, -56, 47, -33, 11, -21, 9, -2, 40, -83, 73, -66, 12, -32, 38, -24, 27, -43, 37, -24, 58, -127, 46, -56, -17, 5, -26, -10, 28, -97, 35, -68, 49, -107, 79, -73, 13, -34, 8, -13, 3, -57, 24, -52, 23, -59, 47, -43] = true := by decide +kernel
theorem qick_constants_1 : biasOk [1630, -10782, 29894, -413, -11433, -25390, 4548, -17648, 19048, -4682, 52876, 13662, 39, -19297, 26710, -8061] = true := by decide +kernel
theorem qick_constants_2 : lutOk [0, 0, 8, 8, 21, 21, 21, 21, 21, 30, 30, 37, 37, 37, 51, 51, 51, 51, 59, 65, 65, 77, 77, 77, 77, 77, 77, 77, 77, 77, 77, 77] = true := by decide +kernel

def qick_q0 (i : Nat) : Int := (([0, 0, 8, 8, 21, 21, 21, 21, 21, 30, 30, 37, 37, 37, 51, 51, 51, 51, 59, 65, 65, 77, 77, 77, 77, 77, 77, 77, 77, 77, 77, 77] : List Int)[i]?).getD 0

theorem qick_q0_threshold (g winner : Nat) :
    send winner (qick_q0 (bucket g)) = 0 ↔ winner = 2 ∨ g < 22528 := by
  have table : ∀ i : Fin 32, (0 ≤ qick_q0 i.val ∧ qick_q0 i.val ≤ 127) ∧
      (qick_q0 i.val < 36 ↔ i.val < 11) := by decide +kernel
  have t := table ⟨bucket g, lut_address g⟩
  change (0 ≤ qick_q0 (bucket g) ∧ qick_q0 (bucket g) ≤ 127) ∧
      (qick_q0 (bucket g) < 36 ↔ bucket g < 11) at t
  rw [(soft_erasure winner _ t.1).1, t.2]
  unfold bucket
  omega
theorem x3_constants_0 : weightsOk [1, -8, 0, 0, -6, -5, 0, 0, 5, 13, 0, 0, 18, -64, 0, 0, 3, -56, 0, 0, -21, 120, 0, 0, 60, -26, 0, 0, 19, -80, 0, 0, -79, 107, 0, 0, 81, -3, 0, 0, 29, -65, 0, 0, -110, 67, 0, 0, -2, -9, 0, 0, -4, -2, 0, 0, 6, 12, 0, 0, 11, -38, 0, 0, -2, -29, 0, 0, -9, 68, 0, 0, 78, -3, 0, 0, 18, -69, 0, 0, -96, 72, 0, 0, 95, 14, 0, 0, 32, -52, 0, 0, -127, 38, 0, 0, -4, -10, 0, 0, -3, 0, 0, 0, 7, 9, 0, 0, 25, -6, 0, 0, -12, -31, 0, 0, -13, 36, 0, 0, 58, 22, 0, 0, 11, -26, 0, 0, -69, 4, 0, 0, 40, 10, 0, 0, 25, -9, 0, 0, -65, -1, 0, 0, 62, 12, 0, 0, -6, -52, 0, 0, -56, 41, 0, 0, 6, 4, 0, 0, -8, -9, 0, 0, 2, 5, 0, 0, -2, -6, 0, 0, -3, -2, 0, 0, 5, 8, 0, 0, -6, -11, 0, 0, -1, 3, 0, 0, 7, 7, 0, 0] = true := by decide +kernel
theorem x3_constants_1 : biasOk [-4872, 4007, 865, -1778, 5897, -4119, 19670, 15966, -35807, 27550, 18756, -46044, -6793, 5855, 1188, -4716, 4015, 764, 25895, 13523, -39418, 31038, 17019, -48057, -7984, 6797, 935, 3547, -533, -3081, 15759, 3545, -19304, 13265, 3884, -17149, 17462, 1185, -18707, 7383, -2787, -4595, 8085, -3324, -4761, 8878, -4229, -4383] = true := by decide +kernel
theorem x3_constants_2 : lutOk [0, 7, 18, 44, 47, 53, 59, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92] = true := by decide +kernel

def x3_q0 (i : Nat) : Int := (([0, 7, 18, 44, 47, 53, 59, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92] : List Int)[i]?).getD 0

theorem x3_q0_threshold (g winner : Nat) :
    send winner (x3_q0 (bucket g)) = 0 ↔ winner = 2 ∨ g < 6144 := by
  have table : ∀ i : Fin 32, (0 ≤ x3_q0 i.val ∧ x3_q0 i.val ≤ 127) ∧
      (x3_q0 i.val < 36 ↔ i.val < 3) := by decide +kernel
  have t := table ⟨bucket g, lut_address g⟩
  change (0 ≤ x3_q0 (bucket g) ∧ x3_q0 (bucket g) ≤ 127) ∧
      (x3_q0 (bucket g) < 36 ↔ bucket g < 3) at t
  rw [(soft_erasure winner _ t.1).1, t.2]
  unfold bucket
  omega

#print axioms all_partials
#print axioms stable_winner
#print axioms soft_erasure
end Cryo
