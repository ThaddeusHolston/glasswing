/- ODDGLASS-IV. The list, parity, and common-edge lemmas through oddRobustSector
   are inherited from the frozen v16 certificate. All definitions are local. -/
import Init

namespace OddglassIVRecursive

abbrev Edge := Nat × Nat
abbrev Weight := Edge → Int
abbrev Cut := (Nat → Bool) × Int

abbrev total {α : Type} (f : α → Int) (xs : List α) : Int := (xs.map f).sum
def ends (es : List Edge) : List Nat := es.flatMap (fun e => [e.1, e.2])

structure Perfect (v : List Nat) (es : List Edge) : Prop where
  distinct : v.Nodup
  simple : es.Nodup
  order : ∀ e ∈ es, e.1 < e.2
  cover : (ends es).Perm v

def extreme (lo hi : Weight) (p : List Edge) : Weight :=
  fun e => if e ∈ p then hi e else lo e

def point (c : Cut) (i : Nat) : Int := if c.1 i then 1 else 0
def crosses (c : Cut) (e : Edge) : Bool := c.1 e.1 != c.1 e.2
def pay (c : Cut) (e : Edge) : Int := if crosses c e then c.2 else 0
def charge (cs : List Cut) (e : Edge) : Int := total (fun c => pay c e) cs

theorem reindex {α : Type} (f : α → Int) {xs ys : List α} (h : xs.Perm ys) :
    total f xs = total f ys := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [total, List.map_cons, List.sum_cons] at *; omega
  | swap => simp only [total, List.map_cons, List.sum_cons]; omega
  | trans _ _ h1 h2 => exact h1.trans h2

theorem monotone_total (f g : Weight) (es : List Edge)
    (h : ∀ e ∈ es, f e ≤ g e) : total f es ≤ total g es := by
  induction es with
  | nil => exact Int.le_refl _
  | cons e es ih =>
    have a := h e (by simp)
    have b := ih (fun x hx => h x (by simp [hx]))
    simp only [total, List.map_cons, List.sum_cons] at *
    omega

def common (p q : List Edge) : List Edge := p.filter (fun e => decide (e ∈ q))
def excl (p q : List Edge) : List Edge := p.filter (fun e => !decide (e ∈ q))

theorem splitTotal (f : Weight) (p q : List Edge) :
    total f p = total f (common p q) + total f (excl p q) := by
  have h := reindex f (List.filter_append_perm (fun e => decide (e ∈ q)) p)
  simpa only [total, common, excl, List.map_append, List.sum_append] using h.symm

theorem cancel_shared (f : Weight) (p q : List Edge) (hp : p.Nodup) (hq : q.Nodup) :
    total f q - total f p = total f (excl q p) - total f (excl p q) := by
  have perm : (common p q).Perm (common q p) := by
    apply (List.perm_ext_iff_of_nodup (hp.sublist List.filter_sublist)
      (hq.sublist List.filter_sublist)).mpr
    intro a; simp [and_comm]
  have h := reindex f perm
  have a := splitTotal f p q
  have b := splitTotal f q p
  omega

theorem worstCase_box (lo hi w : Weight) (p q : List Edge) (hp : p.Nodup) (hq : q.Nodup)
    (box : ∀ e, lo e ≤ w e ∧ w e ≤ hi e) :
    total (extreme lo hi p) q - total hi p ≤ total w q - total w p := by
  have hiP : total (extreme lo hi p) p = total hi p := by
    unfold total
    exact congrArg List.sum (List.map_congr_left (fun e he => by simp [extreme, he]))
  have a := monotone_total (extreme lo hi p) w (excl q p) (by
    intro e he
    have hn : e ∉ p := by simpa [excl] using (List.mem_filter.mp he).2
    simpa [extreme, hn] using (box e).1)
  have b := monotone_total w (extreme lo hi p) (excl p q) (by
    intro e he
    have hm : e ∈ p := (List.mem_filter.mp he).1
    simpa [extreme, hm] using (box e).2)
  have c := cancel_shared (extreme lo hi p) p q hp hq
  have d := cancel_shared w p q hp hq
  omega

theorem cutParity (c : Cut) (q : List Edge) :
    (total (point c) (ends q)) % 2 =
      (total (fun e => if crosses c e then (1 : Int) else 0) q) % 2 := by
  induction q with
  | nil => rfl
  | cons e q ih =>
    have he : ends (e :: q) = e.1 :: e.2 :: ends q := by simp [ends]
    rw [he]
    simp only [total, List.map_cons, List.sum_cons] at ih ⊢
    have hp : point c e.1 + point c e.2 =
        (if crosses c e then (1 : Int) else 0) + (if c.1 e.1 && c.1 e.2 then 2 else 0) := by
      cases a : c.1 e.1 <;> cases b : c.1 e.2 <;> simp [point, crosses, a, b]
    rw [← Int.add_assoc, hp]
    split <;> split <;> omega

theorem oneCut (c : Cut) (q : List Edge) (hn : 0 ≤ c.2)
    (ho : total (point c) (ends q) % 2 = 1) : c.2 ≤ total (pay c) q := by
  rw [cutParity] at ho
  let f := fun e => if crosses c e then (1 : Int) else 0
  have main : ∀ es : List Edge, 0 ≤ total f es ∧ total f es * c.2 = total (pay c) es := by
    intro es
    induction es with
    | nil => simp [total]
    | cons e es ih =>
      simp only [total, List.map_cons, List.sum_cons, Int.add_mul] at *
      rw [ih.2]
      cases a : crosses c e <;> simp [pay, f, a] at * <;> omega
  have u := main q
  change total f q % 2 = 1 at ho
  rw [← u.2]
  have h1 : 1 ≤ total f q := by omega
  simpa using Int.mul_le_mul_of_nonneg_right h1 hn

theorem addTotal (f g : Weight) (q : List Edge) :
    total (fun e => f e + g e) q = total f q + total g q := by
  induction q with
  | nil => rfl
  | cons e q ih => simp only [total, List.map_cons, List.sum_cons] at *; omega

theorem pack_cuts (cs : List Cut) (q : List Edge)
    (ok : ∀ c ∈ cs, 0 ≤ c.2 ∧ total (point c) (ends q) % 2 = 1) :
    total Prod.snd cs ≤ total (charge cs) q := by
  induction cs with
  | nil =>
    have z : charge [] = (fun _ => 0) := rfl
    rw [z]; clear ok; induction q <;> simp_all [total]
  | cons c cs ih =>
    have h := ok c (by simp)
    have h1 := oneCut c q h.1 h.2
    have h2 := ih (fun x hx => ok x (by simp [hx]))
    have z : charge (c :: cs) = (fun e => pay c e + charge cs e) := rfl
    rw [z, addTotal]
    exact Int.add_le_add h1 h2

theorem packedBound (f : Weight) (cs : List Cut) (y : Nat → Int)
    (v : List Nat) (q : List Edge)
    (feas : ∀ i ∈ v, ∀ j ∈ v, i < j → y i + y j + charge cs (i, j) ≤ 4 * f (i, j))
    (order : ∀ e ∈ q, e.1 < e.2) (inside : ∀ i ∈ ends q, i ∈ v) :
    total y (ends q) + total (charge cs) q ≤ 4 * total f q := by
  induction q with
  | nil => simp [total, ends]
  | cons e q ih =>
    have he : ends (e :: q) = e.1 :: e.2 :: ends q := by simp [ends]
    rw [he] at inside ⊢
    have t := feas e.1 (inside _ (by simp)) e.2 (inside _ (by simp)) (order e (by simp))
    have u := ih (fun z hz => order z (by simp [hz])) (fun i hi => inside i (by simp [hi]))
    simp only [total, List.map_cons, List.sum_cons, Prod.eta] at *
    omega

theorem oddRobustSector (lo hi : Weight) (a b : List Nat) (p : List Edge)
    (hp : Perfect a p) (y : Nat → Int) (cs : List Cut) (margin : Int) (hm : 0 ≤ margin)
    (odd : ∀ c ∈ cs, 0 ≤ c.2 ∧ total (point c) b % 2 = 1)
    (feas : ∀ i ∈ b, ∀ j ∈ b, i < j → y i + y j + charge cs (i, j) ≤ 4 * extreme lo hi p (i, j))
    (accept : 4 * (total hi p + margin) < total y b + total Prod.snd cs) :
    ∀ w : Weight, (∀ e, lo e ≤ w e ∧ w e ≤ hi e) →
    ∀ q : List Edge, Perfect b q →
      total w p < total w q ∧ margin < total w q - total w p := by
  intro w box q hq
  have u := packedBound _ cs y b q feas hq.order (fun _ hi => hq.cover.mem_iff.mp hi)
  have v := pack_cuts cs q (by intro c hc; rw [reindex (point c) hq.cover]; exact odd c hc)
  have z := reindex y hq.cover
  have t := worstCase_box lo hi w p q hp.simple hq.simple box
  omega


structure Witness (lo hi : Weight) (p : List Edge) (v : List Nat) where
  y : Nat → Int
  cuts : List Cut
  odd : ∀ c ∈ cuts, 0 ≤ c.2 ∧ total (point c) v % 2 = 1
  cap : ∀ i ∈ v, ∀ j ∈ v, i < j → y i + y j + charge cuts (i,j) ≤ 4 * extreme lo hi p (i,j)

variable {lo hi : Weight} {p : List Edge} {v a : List Nat}
def score (w : Witness lo hi p v) := total w.y v + total Prod.snd w.cuts

theorem lower (w : Witness lo hi p v) (q : List Edge) (hq : Perfect v q) :
    score w ≤ 4 * total (extreme lo hi p) q := by
  have u := packedBound _ w.cuts w.y v q w.cap hq.order (fun _ h => hq.cover.mem_iff.mp h)
  have b := pack_cuts w.cuts q (by
    intro c hc
    rw [reindex (point c) hq.cover]
    exact w.odd c hc)
  rw [reindex w.y hq.cover] at u
  unfold score
  omega

def robust (lo hi : Weight) (p : List Edge) (v : List Nat) : Prop :=
  ∀ w : Weight, (∀ e, lo e ≤ w e ∧ w e ≤ hi e) →
  ∀ q : List Edge, Perfect v q → total w p < total w q

theorem ratchet_sound (hp : Perfect a p) (x y z : Witness lo hi p v)
    (accept : 4 * total hi p < max (max (score x) (score y)) (score z)) :
    robust lo hi p v := by
  intro w box q hq
  have x1 := lower x q hq
  have x2 := lower y q hq
  have x3 := lower z q hq
  have u := worstCase_box lo hi w p q hp.simple hq.simple box
  omega

theorem ratchet_monotone (u x y z : Int) :
    (u < x → u < max x y) ∧ (u < max x y → u < max (max x y) z) := by omega

theorem ratchet_strict_gain (u x y z : Int) (h : max x y ≤ u) (hz : u < z) :
    ¬ u < max x y ∧ u < max (max x y) z := by omega

/- Fixed P, independent edge box. The adverse corner itself is admissible.
   A dual and equal-cost opposite perfect matching decide this property. -/
theorem exact_ceiling (hp : Perfect a p) (box : ∀ e, lo e ≤ hi e)
    (x : Witness lo hi p v) (q : List Edge) (hq : Perfect v q)
    (tight : score x = 4 * total (extreme lo hi p) q) :
    robust lo hi p v ↔ 4 * total hi p < score x := by
  constructor
  · intro h
    have hf : ∀ e, lo e ≤ extreme lo hi p e ∧ extreme lo hi p e ≤ hi e := by
      intro e
      have hh := box e
      unfold extreme
      split <;> omega
    have t := h _ hf _ hq
    have eq : total (extreme lo hi p) p = total hi p := by
      unfold total
      exact congrArg List.sum (List.map_congr_left (fun e he => by simp [extreme, he]))
    omega
  · intro h
    exact ratchet_sound hp x x x (by omega)

/- Opposing edge loads under simultaneous odd-set ascent.
   On one top-level component an edge is internal and its increment is zero.
   Distinct components contribute the sum of their signed rates. -/
def drift (same : Bool) (s t d : Int) : Int := if same then 0 else (s+t)*d
theorem forest_step (load cost s t d : Int) (same : Bool)
    (feas : load ≤ 4*cost) (ds : 0 ≤ d) (hs : -1 ≤ s ∧ s ≤ 1) (ht : -1 ≤ t ∧ t ≤ 1)
    (pair : same = false → s+t=2 → d ≤ (4*cost-load)/2)
    (single : same = false → s+t=1 → d ≤ 4*cost-load) :
    load + drift same s t d ≤ 4*cost := by
  cases same with
  | true => simp [drift, feas]
  | false =>
    have u := pair rfl
    have b := single rfl
    simp only [drift, Bool.false_eq_true, ite_false]
    have cases5 : s+t = -2 ∨ s+t = -1 ∨ s+t = 0 ∨ s+t = 1 ∨ s+t = 2 := by omega
    rcases cases5 with h|h|h|h|h <;> rw [h] <;> omega

theorem forest_gain (outer inner roots delta : Int) (balance : outer=inner+roots)
    (free : 0 ≤ roots) (d : 0 ≤ delta) :
    0 ≤ outer*delta - inner*delta ∧ outer*delta-inner*delta = roots*delta := by
  rw [balance, Int.add_mul]
  have h := Int.mul_nonneg free d
  omega

theorem odd_circuit_contract (sizes : List Int) (odds : ∀ k ∈ sizes, k%2=1) :
    sizes.sum % 2 = (sizes.length : Int) % 2 := by
  induction sizes with
  | nil => rfl
  | cons k ks ih =>
    have h := odds k (by simp)
    have t := ih (fun j hj => odds j (by simp [hj]))
    simp only [List.sum_cons,List.length_cons,Int.natCast_succ]
    omega

theorem release_zero_cut (set : Nat → Bool) (cs : List Cut) (e : Edge) :
    charge ((set,0)::cs) e = charge cs e ∧
    total Prod.snd ((set,0)::cs) = total Prod.snd cs := by
  simp [charge,total,pay]

theorem restore_wall (s c y z w : Int) (wall : s ≤ c) (feas : y+z+w ≤ 4*s) :
    y+z+w ≤ 4*c ∧ 4*c-(y+z+w) = (4*s-(y+z+w))+4*(c-s) := by omega

def fits (x : Int) := -9223372036854775808 ≤ x ∧ x < 9223372036854775808
theorem sum_bound (xs : List Int) (h : ∀ x ∈ xs, -1000000000000 ≤ x ∧ x ≤ 1000000000000) :
    -1000000000000*(xs.length : Int) ≤ xs.sum ∧ xs.sum ≤ 1000000000000*(xs.length : Int) := by
  induction xs with
  | nil => decide
  | cons k ks ih =>
    have r := h k (by simp)
    have t := ih (fun x hx => h x (by simp [hx]))
    simp only [List.sum_cons,List.length_cons,Int.natCast_succ]
    omega

theorem signed64_load (xs : List Int) (n : xs.length ≤ 384)
    (h : ∀ x ∈ xs, -1000000000000 ≤ x ∧ x ≤ 1000000000000)
    (c : Int) (hc : 0 ≤ c ∧ c ≤ 100000000) :
    fits xs.sum ∧ fits (4*c-xs.sum) ∧ fits (4*c) := by
  have t := sum_bound xs h
  unfold fits
  omega

theorem signed64_update (y slack d : Int) (hy : -1000000000000 ≤ y ∧ y ≤ 1000000000000)
    (hs : 0 ≤ slack ∧ slack ≤ 385000000000000) (hd : 0 ≤ d ∧ d ≤ 1000000000000) :
    fits (y+d) ∧ fits (y-d) ∧ fits (slack-2*d) ∧ fits (slack+2*d) := by
  unfold fits
  omega

def word (x : Int) := BitVec.ofInt 64 x
def domain (x : Int) := 0 ≤ x ∧ x < 9223372036854775808
theorem word_exact (x : Int) (hx : domain x) : (word x).toNat = x.toNat := by
  unfold word
  rw [BitVec.toNat_ofInt]
  unfold domain at hx
  rw [Int.emod_eq_of_lt hx.1 (by omega)]

theorem word_lt (x y : Int) (hx : domain x) (hy : domain y) :
    word x < word y ↔ x < y := by
  rw [BitVec.lt_def, word_exact x hx, word_exact y hy]
  unfold domain at *
  omega

def rtl (u x y z : BitVec 64) (a b c : Bool) : Nat :=
  if a = true ∧ u < x then 1 else if b = true ∧ u < y then 2 else if c = true ∧ u < z then 3 else 0
def selectStage (u x y z : Int) (a b c : Bool) : Nat :=
  if a = true ∧ u < x then 1 else if b = true ∧ u < y then 2 else if c = true ∧ u < z then 3 else 0

theorem gate_equivalence (u x y z : Int) (a b c : Bool)
    (hu : domain u) (hx : domain x) (hy : domain y) (hz : domain z) :
    rtl (word u) (word x) (word y) (word z) a b c = selectStage u x y z a b c := by
  simp only [rtl,selectStage,word_lt u x hu hx,word_lt u y hu hy,word_lt u z hu hz]

theorem gate_accept (u x y z : Int) :
    selectStage u x y z true true true ≠ 0 ↔ u < max (max x y) z := by
  simp only [selectStage, true_and]
  split <;> first | omega | (split <;> first | omega | (split <;> omega))

#print axioms ratchet_sound
#print axioms exact_ceiling
#print axioms forest_step
#print axioms gate_equivalence
#print axioms signed64_load

end OddglassIVRecursive
