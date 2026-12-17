-- Finite sum, parity and drift lemmas adapted from ODDGLASS VI and VII.
import Init
namespace VIII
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


abbrev Family := Fin 4
abbrev Drift := Family → Int
abbrev Exposure := Family → Weight

def signCorner (a : Exposure) (p q : List Edge) (r : Drift) : Drift :=
  fun j => if total (a j) p ≤ total (a j) q then -r j else r j

def shift (a : Exposure) (d : Drift) (fs : List Family) : Weight :=
  fun e => total (fun j => d j * a j e) fs

theorem factor (z : Int) (a : Weight) (p : List Edge) :
    total (fun e => z * a e) p = z * total a p := by
  induction p with
  | nil => simp [total]
  | cons e es ih =>
    change z * a e + total (fun j => z * a j) es = z * (a e + total a es)
    rw [ih, Int.mul_add]

theorem drift_cancellation (a : Exposure) (d : Drift) (fs : List Family) (p q : List Edge) :
    total (shift a d fs) q - total (shift a d fs) p =
      total (fun j => d j * (total (a j) q - total (a j) p)) fs := by
  induction fs with
  | nil =>
    have h : ∀ l : List Edge, total (shift a d []) l = 0 := by
      intro l
      induction l with
      | nil => rfl
      | cons e es ih =>
        change (0 : Int) + total (shift a d []) es = 0
        omega
    rw [h,h]; simp [total]
  | cons j js ih =>
    have h : shift a d (j::js) = fun e => d j * a j e + shift a d js e := rfl
    rw [h,addTotal,addTotal,factor,factor]
    change _ = d j * (total (a j) q - total (a j) p) +
      total (fun i => d i * (total (a i) q - total (a i) p)) js
    rw [Int.mul_sub]
    omega

theorem corner_min (a : Exposure) (d r : Drift) (fs : List Family) (p q : List Edge)
    (box : ∀ j, -r j ≤ d j ∧ d j ≤ r j) :
    total (shift a (signCorner a p q r) fs) q - total (shift a (signCorner a p q r) fs) p ≤
    total (shift a d fs) q - total (shift a d fs) p := by
  rw [drift_cancellation, drift_cancellation]
  induction fs with
  | nil => exact Int.le_refl _
  | cons j js ih =>
    apply Int.add_le_add _ ih
    simp only [signCorner]
    split
    · exact Int.mul_le_mul_of_nonneg_right (box j).1 (by omega)
    · have v := Int.mul_le_mul_of_nonneg_right (box j).2
        (show 0 ≤ total (a j) p - total (a j) q by omega)
      rw [Int.mul_sub,Int.mul_sub] at v
      rw [Int.mul_sub,Int.mul_sub]
      omega

def moved (base : Weight) (a : Exposure) (d : Drift) (fs : List Family) : Weight :=
  fun e => base e + shift a d fs e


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

def word (x : Int) := BitVec.ofInt 64 x
-- Price and target are independent of the rival.
def OddPack (cs : List Cut) (b : List Nat) : Prop :=
  ∀ c ∈ cs, 0 ≤ c.2 ∧ total (point c) b % 2 = 1

def rc (C : Weight) (cs : List Cut) (e : Edge) : Int := C e - charge cs e
def lower (C : Weight) (E : List Edge) (cs : List Cut) : Int :=
  total Prod.snd cs + total (fun e => min 0 (rc C cs e)) E

def paid (q : List Edge) (f : Weight) (e : Edge) : Int :=
  if e ∈ q then f e else 0

theorem selectTotal (f : Weight) (E q : List Edge) (ne : E.Nodup) (nq : q.Nodup)
    (sub : ∀ e ∈ q, e ∈ E) : total (paid q f) E = total f q := by
  have perm : (common E q).Perm q := by
    apply (List.perm_ext_iff_of_nodup (ne.sublist List.filter_sublist) nq).mpr
    intro a
    simp
    exact fun h => sub a h
  rw [← reindex f perm]
  clear perm ne sub
  induction E with
  | nil => simp [total, common]
  | cons e es ih =>
    simp only [common, List.filter_cons, decide_eq_true_eq] at *
    by_cases h : e ∈ q <;> simp [h, paid, total] at ih ⊢ <;> omega

theorem residual_sum (C : Weight) (E q : List Edge) (cs : List Cut) (b : List Nat)
    (ne : E.Nodup) (nq : q.Nodup) (sub : ∀ e ∈ q, e ∈ E)
    (rep : Represents q b) (odd : OddPack cs b) :
    total Prod.snd cs + total (paid q (rc C cs)) E ≤ total C q := by
  have h := pack_cuts cs q (by intro c hc; rw [rep c]; exact odd c hc)
  rw [selectTotal _ _ _ ne nq sub]
  have k := addTotal (charge cs) (rc C cs) q
  have eq : (fun e => charge cs e + rc C cs e) = C := by
    funext e; unfold rc; omega
  rw [eq] at k
  omega

theorem capBound (C : Weight) (E q : List Edge) (cs : List Cut) (b : List Nat)
    (ne : E.Nodup) (nq : q.Nodup) (sub : ∀ e ∈ q, e ∈ E)
    (rep : Represents q b) (odd : OddPack cs b) : lower C E cs ≤ total C q := by
  apply Int.le_trans _ (residual_sum C E q cs b ne nq sub rep odd)
  apply Int.add_le_add (Int.le_refl _)
  apply monotone_total
  intro e _
  unfold paid
  split <;> omega

theorem binary_cap_coupled_xor_sound (C : Weight) (E q : List Edge)
    (cs : List Cut) (b : List Nat) (D : Int) (pos : 0 < D)
    (ne : E.Nodup) (nq : q.Nodup) (sub : ∀ e ∈ q, e ∈ E)
    (rep : Represents q b) (odd : OddPack cs b) :
    let L := lower (fun e => D * C e) E cs
    L ≤ D * total C q ∧ (L + D - 1) / D ≤ total C q := by
  have t := capBound (fun e => D * C e) E q cs b ne nq sub rep odd
  rw [factor] at t
  refine ⟨t, ?_⟩
  apply Int.le_of_lt_add_one
  rw [Int.ediv_lt_iff_lt_mul pos, Int.add_mul, Int.one_mul, Int.mul_comm (total C q)]
  omega

theorem reduced_cost_fixing_sound (C : Weight) (E q : List Edge)
    (cs : List Cut) (b : List Nat) (U : Int) (e : Edge) (he : e ∈ E)
    (ne : E.Nodup) (nq : q.Nodup) (sub : ∀ j ∈ q, j ∈ E)
    (rep : Represents q b) (odd : OddPack cs b) :
    let gap := U - lower C E cs
    (total C q ≤ U → (gap < rc C cs e → e ∉ q) ∧ (rc C cs e < -gap → e ∈ q)) ∧
    (total C q < U → (gap ≤ rc C cs e → e ∉ q) ∧ (rc C cs e ≤ -gap → e ∈ q)) := by
  have a := residual_sum C E q cs b ne nq sub rep odd
  have perm : E.Perm (e :: E.erase e) := List.perm_cons_erase he
  have z := reindex (fun j => min 0 (rc C cs j)) perm
  have w := reindex (paid q (rc C cs)) perm
  have t := monotone_total (fun j => min 0 (rc C cs j)) (paid q (rc C cs)) (E.erase e)
    (by intro j _; unfold paid; split <;> omega)
  dsimp only [lower]
  simp only [total, List.map_cons, List.sum_cons] at *
  have bound : (List.map Prod.snd cs).sum +
      (List.map (fun j => min 0 (rc C cs j)) E).sum +
      (paid q (rc C cs) e - min 0 (rc C cs e)) ≤ (List.map C q).sum := by omega
  by_cases h : e ∈ q <;> simp [paid,h] at bound ⊢ <;> omega

inductive ProofTree (C : Weight) : List Edge → List Nat → Int → Prop
  | dual {E b u} (cs : List Cut) (odd : OddPack cs b)
      (close : u < lower C E cs) :
      ProofTree C E b u
  | rank {E b u} (s : Cut) (sep : total (point s) b % 2 = 1)
      (zero : ∀ e ∈ E, crosses s e = false) : ProofTree C E b u
  | branch {E b u} (e : Edge) (absent : e ∉ E)
      (off : (∀ cs, OddPack cs b → -(u - lower C (e :: E) cs) ≤ rc C cs e) → ProofTree C E b u)
      (onBranch : (∀ cs, OddPack cs b → rc C cs e ≤ u - lower C (e :: E) cs) → ProofTree C E (e.2 ++ b) (u - C e)) :
      ProofTree C (e :: E) b u

theorem iterated_kernel_and_disjunction_sound {C : Weight} {E : List Edge}
    {b : List Nat} {u : Int} (tree : ProofTree C E b u) :
    E.Nodup → ∀ q : List Edge, q.Nodup → (∀ e ∈ q, e ∈ E) → Represents q b → u < total C q := by
  induction tree with
  | dual cs odd close =>
    intro ne q nq h rep
    exact Int.lt_of_lt_of_le close (capBound _ _ _ _ _ ne nq h rep odd)
  | rank s sep zero =>
    intro _ q _ h rep
    have a := rep s
    rw [cutParity,sep] at a
    have nil : total (fun e => if crosses s e then (1 : Int) else 0) q = 0 := by
      have z := List.map_congr_left (l := q)
        (f := fun e => if crosses s e then (1 : Int) else 0) (g := fun _ => (0 : Int))
        (fun e he => by simp [zero e (h e he)])
      unfold total
      rw [z]
      clear z rep h a
      induction q <;> simp_all
    omega
  | @branch E b u e _ _ _ ih0 ih1 =>
    intro ne q nq h rep
    by_cases pass : u < total C q
    · exact pass
    have affordable : total C q ≤ u := by omega
    have rem := (List.nodup_cons.mp ne).2
    have test := fun cs (odd : OddPack cs b) =>
      (reduced_cost_fixing_sound C (e :: E) q cs b u e (by simp) ne nq h rep odd).1 affordable
    by_cases he : e ∈ q
    · let r := q.erase e
      have perm : q.Perm (e :: r) := List.perm_cons_erase he
      have nr := perm.nodup_iff.mp nq
      have sub : ∀ f ∈ r, f ∈ E := by
        intro f hf
        have ne : f ≠ e := by
          intro eq
          exact (List.nodup_cons.mp nr).1 (eq ▸ hf)
        exact (List.mem_cons.mp (h f (perm.mem_iff.mpr (by simp [hf])))).resolve_left ne
      have rr : Represents r (e.2 ++ b) := by
        intro c
        have z := rep c
        have w := reindex (fun f : Edge => total (point c) f.2) perm
        have lin : ∀ l : List Edge, total (fun f : Edge => total (point c) f.2) l = total (point c) (ends l) := by
          intro l
          induction l with
          | nil => rfl
          | cons e1 l ih =>
            change total (point c) e1.2 + total (fun f : Edge => total (point c) f.2) l = total (point c) (e1.2 ++ ends l)
            rw [ih]
            simp [total]
        rw [lin, lin] at w
        change total (point c) (ends q) = total (point c) (e.2 ++ ends r) at w
        simp only [total,List.map_append,List.sum_append] at w z ⊢
        omega
      have ready : ∀ cs, OddPack cs b → rc C cs e ≤ u - lower C (e :: E) cs := by
        intro cs odd; exact Int.le_of_not_gt (fun bad => (test cs odd).1 bad he)
      have a := ih1 ready rem r (List.nodup_cons.mp nr).2 sub rr
      have v := reindex C perm
      change total C q = C e + total C r at v
      omega
    · have ready : ∀ cs, OddPack cs b → -(u - lower C (e :: E) cs) ≤ rc C cs e := by
        intro cs odd; exact Int.le_of_not_gt (fun bad => he ((test cs odd).2 bad))
      exact ih0 ready rem q nq (fun f hf => (List.mem_cons.mp (h f hf)).resolve_left
        (fun eq => he (eq ▸ hf))) rep
def xor5 (p : BitVec 5) : Bool :=
  p[0] ^^ p[1] ^^ p[2] ^^ p[3] ^^ p[4]

def rtl (u x y z : BitVec 64) (parity : BitVec 5) (done : BitVec 16) : Bool :=
  (done == 65535#16) && (xor5 parity) && u.slt ((x + y) + (if z.slt 0 then z else 0))

theorem signedExact (x : Int) (hx : fits x) : (word x).toInt = x := by
  exact BitVec.toInt_ofInt_eq_self (by decide) hx.1 hx.2

theorem binary_cap_16corner_and_rtl_gate_equiv
    (lo hi : Weight) (a : Exposure) (r : Drift)
    (E p q : List Edge) (ne : E.Nodup) (hp : p.Nodup) (hq : q.Nodup)
    (sub : ∀ e ∈ q, e ∈ E) (b : List Nat) (rep : Represents q b)
    (cert : ∀ v : Drift, (∀ j, v j = -r j ∨ v j = r j) →
      ∃ cs : List Cut, OddPack cs b ∧
        total (moved hi a v [0,1,2,3]) p < lower
          (extreme (moved lo a v [0,1,2,3]) (moved hi a v [0,1,2,3]) p) E cs)
    (w : Weight) (d : Drift) (box : ∀ e, lo e ≤ w e ∧ w e ≤ hi e)
    (db : ∀ j, -r j ≤ d j ∧ d j ≤ r j) :
    total (moved w a d [0,1,2,3]) p < total (moved w a d [0,1,2,3]) q ∧
    ∀ (u x y z : Int) (parity : BitVec 5) (done : BitVec 16),
      fits u → fits x → fits y → fits z → fits (x+y) → fits (x+y+min 0 z) →
      (word x + word y).toInt = x+y ∧
      (word x + word y + (if (word z).slt 0 then word z else 0)).toInt = x+y+min 0 z ∧
      (rtl (word u) (word x) (word y) (word z) parity done = true ↔
       done = 65535#16 ∧ (xor5 parity) = true ∧ u < x+y+min 0 z) := by
  constructor
  · let v := signCorner a p q r
    have hv : ∀ j, v j = -r j ∨ v j = r j := by
      intro j; unfold v signCorner; split <;> simp
    obtain ⟨cs,odd,acc⟩ := cert v hv
    have lb := capBound (extreme (moved lo a v [0,1,2,3]) (moved hi a v [0,1,2,3]) p) E q cs b ne hq sub rep odd
    have c := worstCase_box (moved lo a v [0,1,2,3]) (moved hi a v [0,1,2,3])
      (moved w a v [0,1,2,3]) p q hp hq (by intro e; unfold moved; have t := box e; omega)
    have j : total (moved w a v [0,1,2,3]) p < total (moved w a v [0,1,2,3]) q := by omega
    have k := corner_min a d r [0,1,2,3] p q db
    unfold moved v at j
    unfold moved
    rw [addTotal, addTotal] at j ⊢
    omega
  · intro u x y z parity done hu _ _ hz hs ht
    have add : word x + word y = word (x+y) := by unfold word; rw [BitVec.ofInt_add]
    have neg : (if (word z).slt 0 then word z else 0) = word (min 0 z) := by
      simp only [BitVec.slt_eq_decide, signedExact _ hz, show (0 : BitVec 64).toInt = 0 by decide, decide_eq_true_eq]
      split
      · rw [show min 0 z = z by omega]
      · rw [show min 0 z = 0 by omega]; rfl
    have finalAdd : word (x+y) + word (min 0 z) = word (x+y+min 0 z) := by
      unfold word; simp only [BitVec.ofInt_add]
    unfold rtl
    rw [add,neg,finalAdd]
    simp only [signedExact _ hs,signedExact _ ht,BitVec.slt_eq_decide,
      signedExact _ hu,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq,and_assoc,true_and]

#print axioms binary_cap_coupled_xor_sound
#print axioms reduced_cost_fixing_sound
#print axioms iterated_kernel_and_disjunction_sound
#print axioms binary_cap_16corner_and_rtl_gate_equiv
end VIII

