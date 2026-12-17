/- ODDGLASS-III. Finite adversarial dual. Generic list cancellation and cut
   summation lemmas adapted from the local OddglassIICascadeCert.
   An index distinguishes parallel mechanisms with identical endpoint lists. -/
import Init
namespace OddglassIII
abbrev Edge := Nat × List Nat
abbrev Weight := Edge → Int
abbrev Cut := (Nat → Bool) × Int
abbrev total {α : Type} (f : α → Int) (xs : List α) : Int := (xs.map f).sum
def ends (es : List Edge) : List Nat := es.flatMap Prod.snd

def extreme (lo hi : Weight) (p : List Edge) : Weight :=
  fun e => if e ∈ p then hi e else lo e

def point (c : Cut) (i : Nat) : Int := if c.1 i then 1 else 0
def crosses (c : Cut) (e : Edge) : Bool :=
  decide (total (point c) e.2 % 2 = 1)
def hyperpay (c : Cut) (e : Edge) : Int := if crosses c e then c.2 else 0
def charge (cs : List Cut) (e : Edge) : Int := total (fun c => hyperpay c e) cs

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
    have he : ends (e :: q) = e.2 ++ ends q := by simp [ends]
    rw [he]
    simp only [total, List.map_append, List.sum_append, List.map_cons, List.sum_cons] at ih ⊢
    simp only [crosses, total, decide_eq_true_eq] at ih ⊢
    split <;> omega

theorem oneCut (c : Cut) (q : List Edge) (hn : 0 ≤ c.2)
    (ho : total (point c) (ends q) % 2 = 1) : c.2 ≤ total (hyperpay c) q := by
  rw [cutParity] at ho
  let f := fun e => if crosses c e then (1 : Int) else 0
  have main : ∀ es : List Edge, 0 ≤ total f es ∧ total f es * c.2 = total (hyperpay c) es := by
    intro es
    induction es with
    | nil => simp [total]
    | cons e es ih =>
      simp only [total, List.map_cons, List.sum_cons, Int.add_mul] at *
      rw [ih.2]
      cases a : crosses c e <;> simp [hyperpay, f, a] at * <;> omega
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
    have z : charge (c :: cs) = (fun e => hyperpay c e + charge cs e) := rfl
    rw [z, addTotal]
    exact Int.add_le_add h1 h2


-- A target specifies the parity of every linear test on the vertex rows.
-- Adding derived checks (logical cuts or redundant syndrome rows) is allowed.
def Represents (q : List Edge) (b : List Nat) : Prop :=
  ∀ c : Cut, total (point c) (ends q) % 2 = total (point c) b % 2

def singleton (y : Nat → Int) (i : Nat) : Cut := (fun j => decide (j = i), y i)
def witnesses (active : List Nat) (y : Nat → Int) (cs : List Cut) : List Cut :=
  active.map (singleton y) ++ cs

theorem single_count (y : Nat → Int) (i : Nat) (vs : List Nat) (h : vs.Nodup) :
    total (point (singleton y i)) vs = if i ∈ vs then (1 : Int) else 0 := by
  induction vs with
  | nil => simp [total]
  | cons j js ih =>
    have hj := List.nodup_cons.mp h
    have htail := ih hj.2
    change point (singleton y i) j + total (point (singleton y i)) js = _
    rw [htail]
    by_cases e : j = i
    · subst j
      simp [point, singleton, hj.1]
    · simp [point, singleton, e, Ne.symm e]

theorem singleton_fee (y : Nat → Int) (i : Nat) (e : Edge) (h : e.2.Nodup) :
    hyperpay (singleton y i) e = if i ∈ e.2 then y i else 0 := by
  unfold hyperpay crosses
  rw [single_count y i e.2 h]
  by_cases a : i ∈ e.2 <;> simp [a, singleton]

theorem price_identity (a : List Nat) (y : Nat → Int) (cs : List Cut) :
    total Prod.snd (witnesses a y cs) = total y a + total Prod.snd cs := by
  simp [total, witnesses, List.map_map, Function.comp_def, singleton]

theorem column_sum (f : Weight) (cs : List Cut) (q : List Edge) (k : Int)
    (feas : ∀ e ∈ q, charge cs e ≤ k * f e) :
    total (charge cs) q ≤ k * total f q := by
  induction q with
  | nil => simp [total]
  | cons e q ih =>
    have h := feas e (by simp)
    have a := ih (fun j hj => feas j (by simp [hj]))
    simp only [total, List.map_cons, List.sum_cons, Int.mul_add] at *
    omega

theorem oddHypergraphRobust (lo hi : Weight) (p q : List Edge)
    (hp : p.Nodup) (hq : q.Nodup) (k : Int) (hk : 0 < k)
    (b a : List Nat) (hrep : Represents q b)
    (y : Nat → Int) (cs : List Cut)
    (odd : ∀ c ∈ witnesses a y cs, 0 ≤ c.2 ∧ total (point c) b % 2 = 1)
    (feas : ∀ e ∈ q, charge (witnesses a y cs) e ≤ k * extreme lo hi p e)
    (accept : k * total hi p < total y a + total Prod.snd cs)
    (w : Weight) (box : ∀ e, lo e ≤ w e ∧ w e ≤ hi e) :
    total w p < total w q := by
  have t := pack_cuts (witnesses a y cs) q (by
    intro c hc
    exact ⟨(odd c hc).1, (hrep c).trans (odd c hc).2⟩)
  rw [price_identity] at t
  have u := column_sum (extreme lo hi p) _ q k feas
  have v := worstCase_box lo hi w p q hp hq box
  have lt : total hi p < total (extreme lo hi p) q := by
    apply Int.lt_of_not_ge
    intro h
    have le := Int.mul_le_mul_of_nonneg_left h (Int.le_of_lt hk)
    omega
  omega

-- Sector is any logical label. Each alternative may choose different odd rows.
theorem hypergraph_robust_sector (lo hi : Weight) (domain p : List Edge)
    (hp : p.Nodup) (target : Nat → List Nat) (chosen : Nat)
    (primal : Represents p (target chosen))
    (proofs : ∀ j, j ≠ chosen →
      ∃ (k : Int) (a : List Nat) (y : Nat → Int) (cs : List Cut),
      0 < k ∧
      (∀ c ∈ witnesses a y cs, 0 ≤ c.2 ∧ total (point c) (target j) % 2 = 1) ∧
      (∀ e ∈ domain, charge (witnesses a y cs) e ≤ k * extreme lo hi p e) ∧
      k * total hi p < total y a + total Prod.snd cs) :
    Represents p (target chosen) ∧
    ∀ w : Weight, (∀ e, lo e ≤ w e ∧ w e ≤ hi e) →
    ∀ j, j ≠ chosen → ∀ q : List Edge, q.Nodup → (∀ e ∈ q, e ∈ domain) →
      Represents q (target j) → total w p < total w q := by
  refine ⟨primal, ?_⟩
  intro w box j hj q hq sub rep
  obtain ⟨k,a,y,cs,hk,odd,feas,acc⟩ := proofs j hj
  exact oddHypergraphRobust lo hi p q hp hq k hk _ a rep y cs odd
    (fun e he => feas e (sub e he)) acc w box

-- Fixed gross-code strategy uses the measured distance hypothesis.
theorem gross_distance_margin (p q lo hi : Int)
    (hp : 0 ≤ p ∧ p ≤ 5) (hd : 12 ≤ p+q)
    (hl : 0 ≤ lo) (hs : 5*hi < 7*lo) (hh : 0 ≤ hi) : p*hi < q*lo := by
  have a := Int.mul_le_mul_of_nonneg_right hp.2 hh
  have b := Int.mul_le_mul_of_nonneg_right (show 7 ≤ q by omega) hl
  omega

def gate64 (upper dual load budget : BitVec 64) (bad : Bool) : Bool :=
  !bad && decide (load ≤ budget) && decide (upper < dual)

theorem bitvec64_gate_equivalence (u d x c : Nat) (bad : Bool)
    (hu : u < 2^64) (hd : d < 2^64) (hx : x < 2^64) (hc : c < 2^64) :
    gate64 (BitVec.ofNat 64 u) (BitVec.ofNat 64 d)
      (BitVec.ofNat 64 x) (BitVec.ofNat 64 c) bad = true ↔
    bad = false ∧ x ≤ c ∧ u < d := by
  simp [gate64, BitVec.lt_def, BitVec.le_def, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hu,
    Nat.mod_eq_of_lt hd, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hc, and_assoc]

theorem six_lane_width (a b c d e f : BitVec 28) (z : BitVec 32) :
    a.toNat+b.toNat+c.toNat+d.toNat+e.toNat+f.toNat+z.toNat < 2^33 := by
  have ha := a.isLt
  have hb := b.isLt
  have hc := c.isLt
  have hd := d.isLt
  have he := e.isLt
  have hf := f.isLt
  have hz := z.isLt
  omega

#print axioms oddHypergraphRobust
#print axioms hypergraph_robust_sector
#print axioms gross_distance_margin
#print axioms bitvec64_gate_equivalence
#print axioms six_lane_width
end OddglassIII
