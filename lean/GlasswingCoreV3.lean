import Init
set_option autoImplicit false
namespace Tomography

section Paths
variable {X : Type} (step : Nat → X → X) (ok : Nat → X → Prop)

def run (s : X) (xs : List Nat) := xs.foldl (fun x i => step i x) s
def legal (s : X) : List Nat → Prop
  | [] => True
  | i :: is => ok i s ∧ legal (step i s) is

theorem run_join (x : X) (a b : List Nat) :
    run step x (a ++ b) = run step (run step x a) b := by
  simp [run, List.foldl_append]

theorem legal_join (x : X) (a b : List Nat) :
    legal step ok x (a ++ b) ↔ legal step ok x a ∧ legal step ok (run step x a) b := by
  induction a generalizing x with
  | nil => simp [run, legal]
  | cons i tail ih =>
    simp only [List.cons_append, legal, ih, run, List.foldl_cons, and_assoc]

def inD (x : X) (goal : X → Prop) (H k : Nat) : Prop :=
  ∃ (a b : List Nat) (y : X), a.length + 1 + b.length ≤ H ∧
    legal step ok x a ∧ y = run step x a ∧ ok k y ∧
    legal step ok (step k y) b ∧ goal (run step (step k y) b)

theorem alexandrov_causal_diamond_kernel_sound (x : X) (goal : X → Prop)
    (H : Nat) (w : List Nat) (len : w.length ≤ H) (path : legal step ok x w)
    (done : goal (run step x w)) : ∀ i ∈ w, inD step ok x goal H i := by
  intro i hi
  obtain ⟨a,b,rfl⟩ := List.append_of_mem hi
  rw [run_join] at done
  rw [legal_join] at path
  refine ⟨a,b,run step x a,?_,path.1,rfl,path.2.1,path.2.2,done⟩
  simp only [List.length_append,List.length_cons] at len
  omega

theorem causal_diamond_excise_commutes (S : List Nat) (D : Nat → Bool) (k : Nat) :
    (S.filter (· != k)).filter D = (S.filter D).filter (· != k) := by
  simp only [List.filter_filter]
  congr 1
  funext i
  exact Bool.and_comm _ _

theorem diamond_reduces_search_domain (S : List Nat) (D : Nat → Bool)
    (k : Nat) (mem : k ∈ S) (reject : D k = false) :
    (S.filter D).length < S.length := by
  obtain ⟨a,b,rfl⟩ := List.append_of_mem mem
  have ha := List.length_filter_le D a
  have hb := List.length_filter_le D b
  simp [List.filter_append, reject]
  omega

theorem dual_telescope (p : X → Int) (M : Int)
    (bound : ∀ k x, p (step k x) - p x ≤ M) (x : X) (w : List Nat) :
    p (run step x w) - p x ≤ (w.length : Int) * M := by
  induction w generalizing x with
  | nil => simp [run]
  | cons k t ih =>
    have h := ih (step k x)
    have e := bound k x
    change p (run step (step k x) t) - p x ≤ _
    have z : ((k :: t).length : Int) = (t.length : Int) + 1 := by simp
    rw [z, Int.add_mul, Int.one_mul]
    omega
end Paths

/- The coefficient table is the full Walsh expansion, low branch A and high
   branch B represent A + sign * B. A zero leaf is an absent coefficient. -/
inductive Table : Nat → Type
  | atom : Int → Table 0
  | fork {n : Nat} : Table n → Table n → Table (n+1)

def bit (a : Int) : Nat := if a = 0 then 0 else 1
def weight {n : Nat} : Table n → Nat
  | .atom z => bit z
  | .fork a b => weight a + weight b

def degree {n : Nat} : Table n → Nat
  | .atom _ => 0
  | .fork a b => max (degree a) (if weight b = 0 then 0 else degree b + 1)

def value {n : Nat} : Table n → List Bool → Int
  | .atom z, _ => z
  | .fork a b, s =>
    value a s.tail + (if s.headD false then value b s.tail else -value b s.tail)

def cube : Nat → List (List Bool)
  | 0 => [[]]
  | n+1 => (cube n).map (false :: ·) ++ (cube n).map (true :: ·)

theorem cube_size (n : Nat) : (cube n).length = 2^n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [cube,ih,Nat.pow_succ,Nat.mul_two]

def tally (s : List (List Bool)) (f : List Bool → Nat) := (s.map f).sum
def hits {n : Nat} (a : Table n) := tally (cube n) (fun x => bit (value a x))

theorem tally_add (s : List (List Bool)) (f g : List Bool → Nat) :
    tally s (fun x => f x + g x) = tally s f + tally s g := by
  induction s with
  | nil => rfl
  | cons a s ih =>
    simp only [tally,List.map_cons,List.sum_cons] at *
    omega
theorem tally_le (s : List (List Bool)) (f g : List Bool → Nat)
    (h : ∀ x, f x ≤ g x) : tally s f ≤ tally s g := by
  induction s with
  | nil => exact Nat.le_refl _
  | cons a s ih =>
    simp only [tally,List.map_cons,List.sum_cons] at *
    exact Nat.add_le_add (h _) ih

theorem fork_sum {n : Nat} (a b : Table n) :
    hits (.fork a b) = tally (cube n) (fun x =>
    bit (value a x + -value b x) + bit (value a x + value b x)) := by
  rw [tally_add]
  simp [hits,tally,cube,List.map_append,List.map_map,Function.comp_def,value,List.headD]

theorem zero_value {n : Nat} (a : Table n) (h : weight a = 0) (s : List Bool) :
    value a s = 0 := by
  induction a generalizing s with
  | atom z => simp [weight,bit] at h; exact h
  | fork a b ia ib =>
    simp only [weight,Nat.add_eq_zero_iff] at h
    simp [value,ia h.1,ib h.2]

theorem fork_hit {n : Nat} (a b : Table n) :
    hits a ≤ hits (.fork a b) ∧ hits b ≤ hits (.fork a b) ∧
    (weight a = 0 → hits (.fork a b) = hits b + hits b) ∧
    (weight b = 0 → hits (.fork a b) = hits a + hits a) := by
  rw [fork_sum]
  refine ⟨tally_le _ _ _ ?_,tally_le _ _ _ ?_,?_,?_⟩
  · intro x
    simp only [bit]
    split <;> split <;> split <;> omega
  · intro x
    simp only [bit]
    split <;> split <;> split <;> omega
  · intro h
    rw [tally_add]
    simp [zero_value a h,hits,bit]
  · intro h
    rw [tally_add]
    simp [zero_value b h,hits]

theorem twice_budget {n m x y : Nat} (le : x ≤ y) (h : 2^n ≤ 2^m*x) :
    2^(n+1) ≤ 2^(m+1)*y := by
  have z := Nat.mul_le_mul_left (2^m) le
  rw [Nat.pow_succ,Nat.pow_succ,Nat.mul_right_comm (2^m) 2]
  omega

theorem by_size {n : Nat} (a : Table n) (m : Nat)
    (nz : 0 < weight a) (cap : weight a < 2^(m+1)) : 2^n ≤ 2^m * hits a := by
  induction a generalizing m with
  | atom z =>
    change 0 < bit z at nz
    change 1 ≤ 2^m * bit z
    exact Nat.mul_pos (Nat.two_pow_pos _) nz
  | @fork n a b ia ib =>
    obtain ⟨l,r,za,zb⟩ := fork_hit a b
    simp only [weight] at cap nz
    by_cases ha : weight a = 0
    · rw [za ha,Nat.mul_add,Nat.pow_succ]
      have t := ib m (by omega) (by omega)
      omega
    by_cases hb : weight b = 0
    · rw [zb hb,Nat.mul_add,Nat.pow_succ]
      have t := ia m (by omega) (by omega)
      omega
    cases m with
    | zero => simp at cap; omega
    | succ m =>
      rw [Nat.pow_succ _ (m+1)] at cap
      by_cases small : weight a < 2^(m+1)
      · exact twice_budget l (ia m (by omega) small)
      · exact twice_budget r (ib m (by omega) (by omega))

theorem by_degree {n : Nat} (a : Table n) (u : Nat)
    (nz : 0 < weight a) (lim : degree a ≤ u) : 2^n ≤ 2^u * hits a := by
  induction a generalizing u with
  | atom z => exact Nat.mul_pos (Nat.two_pow_pos u) nz
  | @fork n a b ia ib =>
    obtain ⟨_,r,_,zb⟩ := fork_hit a b
    simp only [degree,Nat.max_le] at lim
    by_cases hb : weight b = 0
    · rw [zb hb,Nat.mul_add,Nat.pow_succ]
      simp [weight,hb] at nz
      have t := ia u nz lim.1
      omega
    rw [ite_eq_right hb] at lim
    cases u with
    | zero => omega
    | succ u => exact twice_budget r (ib u (by omega) (by omega))

theorem signed_multilinear_count {n : Nat} (a : Table n) (d u : Nat)
    (nz : 0 < weight a) (cap : weight a ≤ d) (slots : degree a ≤ u) :
    (cube n).length ≤ 2^(min u d.log2) * hits a := by
  rw [cube_size]
  by_cases h : u ≤ d.log2
  · rw [Nat.min_eq_left h]
    exact by_degree a u nz slots
  · rw [Nat.min_eq_right (by omega)]
    exact by_size a _ nz (Nat.lt_of_le_of_lt cap (Nat.log2_lt (by omega) |>.mp (Nat.lt_succ_self _)))

def witness : (n : Nat) → Table n
  | 0 => .atom 1
  | n+1 => .fork (witness n) (witness n)

theorem fixed_width_converse (n : Nat) :
    weight (witness n) = 2^n ∧ degree (witness n) = n ∧ hits (witness n) = 1 := by
  induction n with
  | zero => exact ⟨rfl,rfl,rfl⟩
  | succ n ih =>
    rw [witness,weight,degree,ih.1,ih.2.1,fork_sum,tally_add]
    have p := Nat.two_pow_pos n
    have h1 : ∀ x : Int, bit (x + -x) = 0 := by intro x; simp [bit]; omega
    have h2 : ∀ x : Int, bit (x + x) = bit x := by intro x; simp only [bit]; split <;> split <;> omega
    have emp (s : List (List Bool)) : tally s (fun _ => 0) = 0 := by
      induction s with
      | nil => rfl
      | cons x s hh => simp [tally] at hh ⊢; exact hh
    simp only [h1,h2,emp,Nat.zero_add,ite_eq_right (Nat.ne_of_gt p)]
    exact ⟨by rw [Nat.pow_succ,Nat.mul_two],by omega,ih.2.2⟩

def Additive (P : Int → Int) := ∀ a b, P (a + b) = P a + P b
def rect (f : Int → Int) (x a b : Int) :=
  f (x+a+b) - f (x+a) - f (x+b) + f x

theorem add_sub {P : Int → Int} (h : Additive P) (x y : Int) :
    P (x-y) = P x - P y := by
  have e := h (x-y) y
  rw [Int.sub_add_cancel] at e
  omega

/- A layer package exposes a uniform local defect and a gain. -/
structure Layer where
  A : Int → Int
  B : Int → Int
  port : Int → Int
  k : Int
  eps : Int

def valid (P : Int → Int) : List Layer → Prop
  | [] => True
  | l :: ls => 0 ≤ l.k ∧
    (∀ x y e : Int, -e ≤ x-y → x-y ≤ e →
      -(l.k*e) ≤ l.B x - l.B y ∧ l.B x - l.B y ≤ l.k*e) ∧
    (∀ x, -l.eps ≤ l.B (P x) - l.port (l.A x) ∧
           l.B (P x) - l.port (l.A x) ≤ l.eps) ∧ valid l.port ls

def goA (x : Int) (ls : List Layer) := ls.foldl (fun y l => l.A y) x
def goB (x : Int) (ls : List Layer) := ls.foldl (fun y l => l.B y) x
def lastP (P : Int → Int) (ls : List Layer) := ls.foldl (fun _ l => l.port) P
def budget (e : Int) (ls : List Layer) := ls.foldl (fun t l => l.k*t + l.eps) e

theorem propagation (ls : List Layer) (P : Int → Int) (h : valid P ls)
    (x y e : Int) (lo : -e ≤ y-P x) (hi : y-P x ≤ e) :
    -budget e ls ≤ goB y ls - lastP P ls (goA x ls) ∧
    goB y ls - lastP P ls (goA x ls) ≤ budget e ls := by
  induction ls generalizing P x y e with
  | nil => exact ⟨lo,hi⟩
  | cons l ls ih =>
    have a := h.2.1 y (P x) e lo hi
    have b := h.2.2.1 x
    exact ih l.port h.2.2.2 (l.A x) (l.B y) (l.k * e + l.eps) (by omega) (by omega)

theorem additive_boundary_transport (ls : List Layer) (P : Int → Int)
    (h : valid P ls) (pin : Additive P) (pout : Additive (lastP P ls))
    (x a b : Int) :
    let E := rect (fun t => goB t ls) (P x) (P a) (P b) -
      lastP P ls (rect (fun t => goA t ls) x a b);
    -4 * budget 0 ls ≤ E ∧ E ≤ 4 * budget 0 ls := by
  have f (z : Int) := propagation ls P h z (P z) 0 (by omega) (by omega)
  have f0 := f x
  have f1 := f (x+a)
  have f2 := f (x+b)
  have f3 := f (x+a+b)
  rw [pin] at f1 f2
  rw [pin,pin] at f3
  dsimp only [rect]
  rw [pout,add_sub pout,add_sub pout]
  omega

def squareLayer : Layer := ⟨id,fun y => y*y,fun y => y*y,0,0⟩
theorem nonlinear_port_countermodel :
    (∀ x : Int, squareLayer.B (id x) - squareLayer.port (squareLayer.A x) = squareLayer.eps) ∧
    (rect id 0 1 1)^2 = 0 ∧ rect (fun x => x*x) 0 1 1 = 2 ∧
    (rect id 0 1 1)^2 ≠ rect (fun x => x*x) 0 1 1 := by
  exact ⟨fun x => Int.sub_self _, by decide, by decide, by decide⟩

structure State where
  bank : Int
  receipts : List (Nat × Int)
  conflicts : Nat
  deriving DecidableEq

def deliver (s : State) (e : Nat × Int) : State :=
  match s.receipts.lookup e.1 with
  | none => ⟨s.bank + e.2, e :: s.receipts, s.conflicts⟩
  | some x => if x = e.2 then s else {s with conflicts := s.conflicts+1}

def replay (s : State) (xs : List (Nat × Int)) := xs.foldl deliver s
def serve (s : State) (trunk : Int) := trunk + s.bank
def cold : State := ⟨0,[],0⟩
def hot := replay cold [(7,1),(8,-1)]

theorem pure_read_restoration (s t : State) (bal : s.bank = t.bank) : serve s = serve t := by
  funext z
  simp [serve,bal]

theorem fresh_key_continuation (s t : State) (xs : List (Nat × Int))
    (bal : s.bank = t.bank)
    (agree : ∀ k ∈ xs.map Prod.fst, s.receipts.lookup k = t.receipts.lookup k) :
    serve (replay s xs) = serve (replay t xs) := by
  induction xs generalizing s t with
  | nil => exact pure_read_restoration s t bal
  | cons e xs ih =>
    have matchKey := agree e.1 (by simp)
    apply ih (deliver s e) (deliver t e)
    · simp only [deliver,matchKey,bal]
      split
      · rfl
      · split <;> simp [bal]
    · intro k hk
      have old := agree k (by simp [hk])
      simp only [deliver,matchKey]
      cases hv : t.receipts.lookup e.1 with
      | none => simp [List.lookup,old]
      | some v => by_cases he : v = e.2 <;> simp [he,old]

theorem duplicate_separation :
    serve hot = serve cold ∧ (deliver hot (7,1)).bank = 0 ∧
    (deliver cold (7,1)).bank = 1 ∧ (deliver hot (7,2)).conflicts = 1 ∧
    (replay cold [(8,-1),(7,1),(7,1),(8,-1)]).bank = 0 := by
  exact ⟨pure_read_restoration _ _ (by decide),by decide,by decide,by decide,by decide⟩

def radix : Int := 18446744073709551616
structure Pair where
  high : Int
  low : Int
def val (a : Pair) := radix*a.high + a.low
def fits (a : Pair) := -9223372036854775808 ≤ a.high ∧ a.high < 9223372036854775808 ∧
    0 ≤ a.low ∧ a.low < radix
def pack (x : Int) : Pair := ⟨x/radix,x%radix⟩
def carry (a b : Pair) : Pair :=
  let s := a.low+b.low
  ⟨a.high+b.high+s/radix,s%radix⟩

theorem pack_correct (x : Int) : val (pack x) = x := by
  simp only [val,pack]
  have h := Int.emod_add_mul_ediv x radix
  omega
theorem carry_exact (a b : Pair) : val (carry a b) = val a + val b := by
  have h := Int.emod_add_mul_ediv (a.low+b.low) radix
  simp only [val,carry,Int.mul_add]
  omega
theorem carry_range (a b : Pair) (lo : -(2^127) ≤ val a + val b)
    (hi : val a + val b < 2^127) : fits (carry a b) := by
  rw [← carry_exact] at lo hi
  simp only [fits,val,carry,radix] at *
  omega

inductive Tree where
  | tip : Int → Tree
  | join : Tree → Tree → Tree
def leaves : Tree → List Int
  | .tip x => [x]
  | .join a b => leaves a ++ leaves b
def total : Tree → Pair
  | .tip x => pack x
  | .join a b => carry (total a) (total b)
theorem total_sum (t : Tree) : val (total t) = (leaves t).sum := by
  induction t with
  | tip x => simp [total,leaves,pack_correct]
  | join a b ha hb => simp [total,leaves,carry_exact,ha,hb,List.sum_append]

def rne (x D : Int) :=
  let q := x / D
  let r := x % D
  if 2*r > D ∨ (2*r = D ∧ q%2 = 1) then q+1 else q

theorem perm_sum {a b : List Int} (hp : a.Perm b) : a.sum = b.sum := by
  induction hp with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap x y xs => simp only [List.sum_cons]; omega
  | trans _ _ ih ij => exact ih.trans ij

theorem tree_invariance (a b : Tree) (hp : (leaves a).Perm (leaves b)) (D : Int) :
    rne (val (total a)) D = rne (val (total b)) D := by
  rw [total_sum,total_sum,perm_sum hp]

theorem single_rne_bound (x D : Int) (pos : 0 < D) :
    -D ≤ 2*(x-D*rne x D) ∧ 2*(x-D*rne x D) ≤ D ∧
      (2*(x%D) = D → rne x D % 2 = 0) := by
  have h := Int.emod_add_mul_ediv x D
  have h1 := Int.emod_nonneg x (by omega : D ≠ 0)
  have h2 := Int.emod_lt_of_pos x pos
  unfold rne
  dsimp only
  split
  · rw [Int.mul_add,Int.mul_one]
    omega
  · omega

def replaceAll (x : Int) (steps : List (Int × Int)) :=
  steps.foldl (fun y p => y-p.1+p.2) x
theorem conservation (x : Int) (s : List (Int × Int)) :
    replaceAll x s + (s.map (fun p => p.1-p.2)).sum = x := by
  induction s generalizing x with
  | nil => simp [replaceAll]
  | cons a t ih =>
    have h := ih (x-a.1+a.2)
    simp only [replaceAll,List.foldl_cons,List.map_cons,List.sum_cons] at *
    omega
theorem wall_F11 (M : Nat) :
    ∃ (g : Nat → Nat) (x : Nat), g 0 = 0 ∧ M < g x ∧
      (∀ a b, g a ≤ g b + (a-b)) ∧ g x = x := by
  exact ⟨id,M+1,rfl,Nat.lt_succ_self _,fun a b => by simp; omega,rfl⟩


theorem cube_distinct (n : Nat) : (cube n).Nodup := by
  induction n with
  | zero => simp [cube]
  | succ n ih =>
    rw [cube,List.nodup_append]
    refine ⟨List.Pairwise.map (fun x => false :: x) ?_ ih,List.Pairwise.map (fun x => true :: x) ?_ ih,?_⟩
    · intro a b ne eq
      exact ne (List.cons.inj eq).2
    · intro a b ne eq
      exact ne (List.cons.inj eq).2
    · intro s h t g
      obtain ⟨x,_,rfl⟩ := List.mem_map.mp h
      obtain ⟨y,_,rfl⟩ := List.mem_map.mp g
      simp

/- Extending squaring outside the three sampled values supplies a global gain. -/
def clipped (z : Int) : Int := if z ≤ 0 then 0 else if z = 1 then 1 else 4
def clippedLayer : Layer := ⟨id,clipped,clipped,4,0⟩
theorem countermodel_with_gain :
    valid id [clippedLayer] ∧
    budget 0 [clippedLayer] = 0 ∧
    lastP id [clippedLayer] (rect (fun x => goA x [clippedLayer]) 0 1 1) = 0 ∧
    rect (fun x => goB x [clippedLayer]) 0 1 1 = 2 := by
  refine ⟨⟨by decide,?_,?_,True.intro⟩,by decide,by decide,by decide⟩
  · intro x y e h g
    simp only [clippedLayer,clipped]
    repeat first | split | omega
  · intro x
    simp [clippedLayer]

theorem receipt_conflict_preserves_bank (s : State) (k : Nat) (a b : Int)
    (seen : s.receipts.lookup k = some a) (different : a ≠ b) :
    (deliver s (k,b)).bank = s.bank ∧
    (deliver s (k,b)).receipts = s.receipts ∧
    (deliver s (k,b)).conflicts = s.conflicts + 1 := by
  simp [deliver,seen,different]

#print axioms run_join
#print axioms legal_join
#print axioms alexandrov_causal_diamond_kernel_sound
#print axioms causal_diamond_excise_commutes
#print axioms diamond_reduces_search_domain
#print axioms dual_telescope
#print axioms cube_size
#print axioms tally_add
#print axioms tally_le
#print axioms fork_sum
#print axioms zero_value
#print axioms fork_hit
#print axioms twice_budget
#print axioms by_size
#print axioms by_degree
#print axioms signed_multilinear_count
#print axioms fixed_width_converse
#print axioms add_sub
#print axioms propagation
#print axioms additive_boundary_transport
#print axioms nonlinear_port_countermodel
#print axioms pure_read_restoration
#print axioms fresh_key_continuation
#print axioms duplicate_separation
#print axioms pack_correct
#print axioms carry_exact
#print axioms carry_range
#print axioms total_sum
#print axioms perm_sum
#print axioms tree_invariance
#print axioms single_rne_bound
#print axioms conservation
#print axioms wall_F11
#print axioms cube_distinct
#print axioms countermodel_with_gain
#print axioms receipt_conflict_preserves_bank
end Tomography

namespace Tomography
section Frames
variable {G M : Type} (op : G → G → G) (mul : M → M → M)
    (one : M) (assoc : ∀ x y z, mul (mul x y) z = mul x (mul y z))
    (left : ∀ x, mul one x = x)
    (rho : G → M) (P Pi S Si : M)

def framed (mul : M → M → M) (P Pi : M) (r : G → M) (x : G) :=
  mul (mul P (r x)) Pi

include assoc left in
theorem conjugate_homomorphism
    (inv : mul Pi P = one) (law : ∀ a b, mul (rho a) (rho b) = rho (op a b)) (a b : G) :
    mul (framed mul P Pi rho a) (framed mul P Pi rho b) =
      framed mul P Pi rho (op a b) := by
  unfold framed
  simp only [assoc]
  rw [← assoc Pi P, inv, left, ← assoc (rho a) (rho b), law]

include assoc left in
theorem double_gauge_cancellation
    (inv : mul Pi P = one) (cancel : mul Si S = one)
    (law : ∀ a b, mul (rho a) (rho b) = rho (op a b))
    (e : G) (identity : framed mul P Si rho e = mul P Si) (a b : G) :
    let normalize := fun x => mul (framed mul P Si rho x) (mul S Pi)
    normalize e = mul P Pi ∧ (∀ x, normalize x = framed mul P Pi rho x) ∧
      mul (normalize a) (normalize b) = normalize (op a b) := by
  have norm (x : G) : mul (framed mul P Si rho x) (mul S Pi) = framed mul P Pi rho x := by
    unfold framed
    rw [assoc (mul P (rho x)) Si, ← assoc Si S, cancel, left]
  dsimp only
  refine ⟨?_,norm,?_⟩
  · rw [identity,assoc P Si,← assoc Si S,cancel,left]
  · rw [norm,norm,norm]
    exact conjugate_homomorphism op mul one assoc left rho P Pi inv law a b
end Frames

def lin (L a : Int) := L*a
def quad (Q a : Int) := Q*a*a

theorem tangent_ratio_cross_product (L Q a k : Int) :
    quad Q (k*a) * lin L a = k * quad Q a * lin L (k*a) := by
  simp only [quad,lin,Int.mul_left_comm,Int.mul_comm]

theorem tangent_sign (L Q a : Int) (pos : 0 < a)
    (margin : (0 < L ∧ -L < Q*a) ∨ (L < 0 ∧ Q*a < -L)) :
    let y := lin L a + quad Q a
    (0 < y ↔ 0 < L) ∧ (y < 0 ↔ L < 0) := by
  dsimp only [lin,quad]
  rw [← Int.add_mul]
  rcases margin with h | h
  · have t := Int.mul_pos (show 0 < L+Q*a by omega) pos
    omega
  · have t := Int.mul_pos (show 0 < -(L+Q*a) by omega) pos
    rw [Int.neg_mul] at t
    omega

#print axioms conjugate_homomorphism
#print axioms double_gauge_cancellation
#print axioms tangent_ratio_cross_product
#print axioms tangent_sign
end Tomography

namespace Tomography

abbrev Vec (n : Nat) := Fin n → Int
def scaleV {n : Nat} (t : Int) (x : Vec n) : Vec n := fun i => t * x i
def shiftV {n : Nat} (h u : Vec n) (t : Int) : Vec n := fun i => h i + t * u i
def innerRows {n : Nat} (k x : Vec n) : List (Fin n) → Int
  | [] => 0
  | i :: is => k i * x i + innerRows k x is
def dotV {n : Nat} (k x : Vec n) := innerRows k x (List.finRange n)

-- Matrices act by their rows. A zero eigenvalue is deliberately excluded.
def matV {m n : Nat} (A : Fin m → Vec n) (x : Vec n) : Vec m := fun i => dotV (A i) x

theorem factor_transfer {m n : Nat} (O : Fin n → Vec m) (V : Fin m → Vec n)
    (x : Vec n) (lam : Int) (hl : lam ≠ 0) (hx : x ≠ fun _ => 0)
    (e : matV O (matV V x) = scaleV lam x) :
    matV V x ≠ (fun _ => 0) ∧ matV V (matV O (matV V x)) = scaleV lam (matV V x) := by
  constructor
  · intro hz
    rw [hz] at e
    apply hx
    funext i
    have z (l : List (Fin m)) : innerRows (O i) (fun _ => 0) l = 0 := by
      induction l with
      | nil => rfl
      | cons j js ih => simp [innerRows,ih]
    have h : 0 = lam * x i := (z (List.finRange m)).symm.trans (congrFun e i)
    exact (Int.mul_eq_zero.mp h.symm).resolve_left hl
  · rw [e]
    funext i
    have aux (l : List (Fin n)) : innerRows (V i) (scaleV lam x) l = lam * innerRows (V i) x l := by
      induction l with
      | nil => simp [innerRows]
      | cons j js ih =>
        rw [innerRows,innerRows,ih,Int.mul_add]
        exact congrArg (fun t => t + lam * innerRows (V i) x js) (Int.mul_left_comm (V i j) lam (x j))
    exact aux (List.finRange n)

theorem gram_isometry {m n d : Nat} (Q : Vec m → Vec n) (Qt : Vec n → Vec m)
    (adj : ∀ x y, dotV (Q x) y = dotV x (Qt y))
    (orth : ∀ x, Qt (Q x) = x) (R : Fin d → Vec m) (i j : Fin d) :
    dotV (Q (R i)) (Q (R j)) = dotV (R i) (R j) := by rw [adj, orth]

theorem protected_shift {m n : Nat} (K : Fin m → Vec n) (u h k : Vec n) (t delta : Int)
    (nulls : ∀ i, dotV (K i) u = 0) (target : dotV k u = delta) :
    dotV k (shiftV h u t) = dotV k h + t * delta ∧
    ∀ i, dotV (K i) (shiftV h u t) = dotV (K i) h := by
  have add (v : Vec n) : dotV v (shiftV h u t) = dotV v h + t * dotV v u := by
    unfold dotV
    induction List.finRange n with
    | nil => simp [innerRows]
    | cons j js ih =>
      simp only [innerRows,ih,shiftV,Int.mul_add,Int.mul_left_comm (v j) t]
      omega
  constructor
  · rw [add,target]
  · intro i
    rw [add,nulls,Int.mul_zero,Int.add_zero]

def interaction {X : Type} [Add X] (f : X → Int) (h a b : X) :=
  (f (h+a+b) - f (h+a)) - (f (h+b) - f h)

theorem residual_transport {X : Type} [Add X] (f : X → Int) (h a b : X) (r s : Int)
    (ha : -r ≤ f (h+a) - f h ∧ f (h+a) - f h ≤ r)
    (hc : -s ≤ interaction f h a b ∧ interaction f h a b ≤ s) :
    f (h+a+b) - f (h+b) - f (h+a) + f h = interaction f h a b ∧
    (-(r+s) ≤ f (h+a+b) - f (h+b) ∧ f (h+a+b) - f (h+b) ≤ r+s) ∧
    (f (h+a) = f h → interaction f h a b = 0 → f (h+a+b) = f (h+b)) := by
  unfold interaction at *
  omega

-- At positive time n+1 the retention is the reciprocal of this denominator.
theorem decay_denominator (a b dt n : Nat) (p : 0 < dt) (h : a < b) :
    (1 + dt*a)^(n+1) < (1 + dt*b)^(n+1) := by
  have u := Nat.mul_lt_mul_of_pos_left h p
  exact Nat.pow_lt_pow_left (by omega) (by omega)

#print axioms factor_transfer
#print axioms gram_isometry
#print axioms protected_shift
#print axioms residual_transport
#print axioms decay_denominator
end Tomography
