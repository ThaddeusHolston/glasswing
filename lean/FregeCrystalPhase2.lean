import Init

namespace FregeCrystalPhase2
abbrev Val := Nat → Bool
abbrev Lit := Nat × Bool
abbrev Clause := List Lit
abbrev CNF := List Clause
def Holds (v : Val) (l : Lit) := v l.1 = l.2
def SatC (v : Val) (c : Clause) := ∃ l ∈ c, Holds v l
def Sat (v : Val) (d : CNF) := ∀ c ∈ d, SatC v c
def Fresh (d : CNF) (z : Nat) := ∀ c ∈ d, ∀ l ∈ c, l.1 ≠ z
def neg (l : Lit) : Lit := (l.1, !l.2)

-- An actual CNF truth table. Each clause excludes one incorrect output.
def line (f : Bool → Bool → Bool) (z a b : Nat) (x y : Bool) : Clause :=
  [(a,!x), (b,!y), (z,f x y)]
def gate (f : Bool → Bool → Bool) (z a b : Nat) : CNF :=
  [line f z a b false false, line f z a b false true,
   line f z a b true false, line f z a b true true]

theorem sat_cons (v : Val) (p : Lit) (c : Clause) :
    SatC v (p :: c) ↔ Holds v p ∨ SatC v c := by
  constructor
  · rintro ⟨l,m,h⟩
    rcases List.mem_cons.mp m with rfl | t
    · exact .inl h
    · exact .inr ⟨l,t,h⟩
  · rintro (h|⟨l,t,h⟩)
    · exact ⟨p,by simp,h⟩
    · exact ⟨l,List.mem_cons_of_mem _ t,h⟩

theorem sat_nil (v : Val) : ¬ SatC v [] := by simp [SatC]

theorem gate_spec (v : Val) (f : Bool → Bool → Bool) (z a b : Nat) :
    Sat v (gate f z a b) ↔ v z = f (v a) (v b) := by
  cases ha : v a <;> cases hb : v b <;>
    simp [Sat, gate, line, sat_cons,sat_nil, Holds, ha, hb]

def andCNF (z a b : Nat) : CNF :=
  [[(z,false),(a,true)],[(z,false),(b,true)],[(z,true),(a,false),(b,false)]]
def orCNF (z a b : Nat) : CNF :=
  [[(z,true),(a,false)],[(z,true),(b,false)],[(z,false),(a,true),(b,true)]]
theorem short_and (v : Val) (z a b : Nat) :
    Sat v (andCNF z a b) ↔ Sat v (gate Bool.and z a b) := by
  rw [gate_spec]
  cases ha : v a <;> cases hb : v b <;> cases hz : v z <;>
    simp [Sat, andCNF, sat_cons, sat_nil, Holds, ha, hb, hz]
theorem short_or (v : Val) (z a b : Nat) :
    Sat v (orCNF z a b) ↔ Sat v (gate Bool.or z a b) := by
  rw [gate_spec]
  cases ha : v a <;> cases hb : v b <;> cases hz : v z <;>
    simp [Sat, orCNF, sat_cons, sat_nil, Holds, ha, hb, hz]

theorem conservative (d : CNF) (f : Bool → Bool → Bool) (z a b : Nat)
    (hz : Fresh d z) (ha : a ≠ z) (hb : b ≠ z) :
    (∃ v, Sat v d) ↔ (∃ w, Sat w (gate f z a b ++ d)) := by
  constructor
  · rintro ⟨v,hv⟩
    let w : Val := fun i => if i = z then f (v a) (v b) else v i
    refine ⟨w, ?_⟩
    intro c hc
    rcases List.mem_append.mp hc with h | h
    · have g : Sat w (gate f z a b) := (gate_spec w f z a b).mpr (by simp [w,ha,hb])
      exact g c h
    · obtain ⟨l,hl,ht⟩ := hv c h
      exact ⟨l,hl,by simpa [Holds,w,hz c h l hl] using ht⟩
  · rintro ⟨v,h⟩
    exact ⟨v, fun c hc => h c (List.mem_append.mpr (.inr hc))⟩

theorem extended_frege_xor_conservativity (d : CNF) (z a b : Nat)
    (hz : Fresh d z) (ha : a ≠ z) (hb : b ≠ z) :
    (∃ v, Sat v d) ↔ (∃ w, Sat w (gate Bool.xor z a b ++ d)) :=
  conservative d Bool.xor z a b hz ha hb

-- s lists literals already falsified. Unit propagation adds the opposite
-- of a forced literal to s. Conflict requires an entirely falsified clause.
inductive UP (d : CNF) : Clause → Prop
  | conflict {s c} : c ∈ d → (∀ l ∈ c, l ∈ s) → UP d s
  | unit {s c p} : c ∈ d → p ∈ c → (∀ l ∈ c, l = p ∨ l ∈ s) →
      UP d (neg p :: s) → UP d s

theorem up_impossible {d : CNF} {s : Clause} (u : UP d s)
    (v : Val) (h : Sat v d) (hs : ∀ l ∈ s, ¬ Holds v l) : False := by
  induction u with
  | conflict hc sub =>
    obtain ⟨l,m,t⟩ := h _ hc
    exact hs l (sub l m) t
  | @unit s c p hc _ sub _ ih =>
    obtain ⟨l,m,t⟩ := h c hc
    rcases sub l m with rfl | k
    · apply ih
      intro q hq
      rcases List.mem_cons.mp hq with rfl | r
      · simp [Holds, neg, show v l.1 = l.2 from t]
      · exact hs q r
    · exact hs l k t

theorem rup_step_sound (d : CNF) (c : Clause) (u : UP d c)
    (v : Val) (h : Sat v d) : SatC v c := by
  apply Classical.byContradiction
  intro bad
  exact up_impossible u v h (fun l hl t => bad ⟨l,hl,t⟩)

inductive Chain : CNF → CNF → Prop
  | done (d) : Chain d d
  | rup {d e c} : UP d c → Chain (c :: d) e → Chain d e
  | ext {d e z a b} (f : Bool → Bool → Bool) : Fresh d z → a ≠ z → b ≠ z →
      Chain (gate f z a b ++ d) e → Chain d e

theorem chain_preserves {d e : CNF} (p : Chain d e) :
    (∃ v, Sat v d) → (∃ v, Sat v e) := by
  induction p with
  | done => exact id
  | rup u _ ih =>
    rintro ⟨v,hv⟩
    apply ih
    refine ⟨v,?_⟩
    intro c hc
    rcases List.mem_cons.mp hc with rfl | h
    · exact rup_step_sound _ _ u v hv
    · exact hv _ h
  | ext f hz ha hb _ ih => exact fun h => ih ((conservative _ f _ _ _ hz ha hb).mp h)

theorem multi_step_er_chain_sound {d e : CNF} (p : Chain d e) (last : [] ∈ e) :
    ¬ ∃ v, Sat v d := by
  intro h
  obtain ⟨v,hv⟩ := chain_preserves p h
  obtain ⟨l,hl,_⟩ := hv [] last
  exact List.not_mem_nil hl

abbrev Word := BitVec 64
abbrev Row (w : Nat) := (Fin w → Word) × Bool
variable {w : Nat}
def packSum : List (Row w) → Row w
  | [] => (fun _ => 0, false)
  | r :: rs => (fun j => r.1 j ^^^ (packSum rs).1 j, r.2 ^^ (packSum rs).2)
def parity : List Bool → Bool
  | [] => false
  | x :: xs => x ^^ parity xs
def bit (j : Fin w) (i : Nat) (r : Row w) := (r.1 j).getLsbD i
def kernelOdd (rs : List (Row w)) : Prop :=
  (∀ j : Fin w, ∀ i < 64, parity (rs.map (bit j i)) = false) ∧
  parity (rs.map Prod.snd) = true
-- The row transition also admits a masked word implementation.
theorem masked_step (acc row : Word) (take : Bool) :
    (acc ^^^ (if take then row else 0)) = (if take then acc ^^^ row else acc) := by
  cases take <;> simp

def accepts (rs : List (Row w)) : Prop :=
  (∀ j, (packSum rs).1 j = 0) ∧ (packSum rs).2 = true

theorem unpack (rs : List (Row w)) (j : Fin w) (i : Nat) :
    bit j i (packSum rs) = parity (rs.map (bit j i)) := by
  induction rs with
  | nil => simp [packSum,bit,parity]
  | cons r rs ih =>
    simp only [bit] at *
    simp [packSum,parity,ih]
    rfl

theorem rhs_sum (rs : List (Row w)) :
    (packSum rs).2 = parity (rs.map Prod.snd) := by
  induction rs with
  | nil => rfl
  | cons r rs ih => simp [packSum, parity, ih]

theorem bitword_f2_parity_checker_equiv (rs : List (Row w)) :
    accepts rs ↔ kernelOdd rs := by
  unfold accepts kernelOdd
  rw [rhs_sum]
  apply and_congr_left
  intro _
  constructor
  · intro h j i _
    rw [← unpack]
    simp [bit,h j]
  · intro h j
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    have t := h j i hi
    rw [← unpack] at t
    simpa [bit] using t

-- A Boolean assignment is represented by the list of columns set to one.
abbrev Col (k : Nat) := Fin k × Fin 64
def dot (r : Row w) : List (Col w) → Bool
  | [] => false
  | c :: cs => bit c.1 c.2.val r ^^ dot r cs

theorem shuffle (a b c d : Bool) : ((a ^^ b) ^^ (c ^^ d)) = ((a ^^ c) ^^ (b ^^ d)) := by
  cases a <;> cases b <;> cases c <;> cases d <;> rfl

theorem dot_add (r : Row w) (rs : List (Row w)) (xs : List (Col w)) :
    dot (packSum (r :: rs)) xs = (dot r xs ^^ dot (packSum rs) xs) := by
  induction xs with
  | nil => rfl
  | cons c cs ih =>
    simp only [dot,ih]
    have hb : bit c.1 c.2.val (packSum (r :: rs)) =
        (bit c.1 c.2.val r ^^ bit c.1 c.2.val (packSum rs)) := by
      simp [bit,packSum]
    rw [hb, shuffle]

theorem dot_zero (r : Row w) (h : ∀ j, r.1 j = 0) (xs : List (Col w)) : dot r xs = false := by
  induction xs with
  | nil => rfl
  | cons c cs ih => simp [dot,bit,h,ih]

theorem no_model (rs : List (Row w)) (cert : accepts rs) :
    ¬ ∃ xs, ∀ r ∈ rs, dot r xs = r.2 := by
  rintro ⟨xs,h⟩
  have aux : ∀ t : List (Row w), (∀ r ∈ t, dot r xs = r.2) →
      dot (packSum t) xs = (packSum t).2 := by
    intro t
    induction t with
    | nil => exact fun _ => dot_zero _ (fun _ => rfl) xs
    | cons r t ih =>
      intro ht
      rw [dot_add,ht r (by simp),ih (fun q hq => ht q (List.mem_cons_of_mem _ hq))]
      rfl
  have bad := aux rs h
  rw [dot_zero _ cert.1,cert.2] at bad
  contradiction
#print axioms extended_frege_xor_conservativity
#print axioms rup_step_sound
#print axioms multi_step_er_chain_sound
#print axioms bitword_f2_parity_checker_equiv
#print axioms no_model
end FregeCrystalPhase2
