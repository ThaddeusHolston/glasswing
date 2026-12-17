import Init
/-! Exact phase certificates. Bit zero is wire zero. No external solver. -/
namespace TCrystal
abbrev Term := Nat × Int
abbrev Circuit := List Term

def parity (m : Nat) (x : Nat → Bool) : Nat → Bool
  | 0 => false
  | i+1 => parity m x i ^^ (m.testBit i && x i)

def value (x : Nat → Bool) (n : Nat) : Circuit → Int
  | [] => 0
  | (m,c)::cs => (if parity m x n then c else 0) + value x n cs

def phasePoly {n : Nat} (C : Circuit) (x : BitVec n) : Int :=
  value x.getLsbD n C % 8

def wt : Circuit → Int
  | [] => 0
  | (_,c)::cs => c + wt cs

def pick (i : Nat) : Circuit → Circuit
  | [] => []
  | (m,c)::cs => if m.testBit i then (m,c)::pick i cs else pick i cs

-- The nonempty square-free moments need divisibility by 8, 4 and 2.
def good : Nat → Int → Circuit → Bool
  | 0, _, _ => true
  | i+1, d, C =>
    if d == 8 then true else
    good i d C && (d * wt (pick i C) % 8 == 0) && good i (2*d) (pick i C)

theorem value_zero (x : Nat → Bool) (C : Circuit) : value x 0 C = 0 := by
  induction C with
  | nil => rfl
  | cons a C ih => rcases a with ⟨m,c⟩; simp [value, parity, ih]

theorem step (x : Nat → Bool) (i : Nat) (C : Circuit) :
    value x (i+1) C = value x i C +
      if x i then wt (pick i C) - 2 * value x i (pick i C) else 0 := by
  induction C with
  | nil => simp [value, pick, wt]
  | cons a C ih =>
    rcases a with ⟨m,c⟩
    cases hx : x i <;> cases hm : m.testBit i <;> cases hp : parity m x i <;>
      simp [value, pick, wt, parity, hx, hm, hp, ih] <;> omega

theorem sound (x : Nat → Bool) (n : Nat) (d : Int) (C : Circuit)
    (h : good n d C = true) : d * value x n C % 8 = 0 := by
  induction n generalizing d C with
  | zero => simp [value_zero]
  | succ i ih =>
    by_cases hd : d = 8
    · subst d; omega
    simp [good, hd] at h
    have a := ih d C h.1.1
    have b := ih (2*d) (pick i C) h.2
    have c := h.1.2
    rw [Int.mul_assoc] at b
    rw [step]
    cases hx : x i
    · simpa using a
    · simp only [ite_true, Int.mul_add, Int.mul_sub]
      rw [← Int.mul_assoc d 2, Int.mul_comm d 2, Int.mul_assoc]
      omega

def neg : Circuit → Circuit
  | [] => []
  | (m,c)::cs => (m,-c)::neg cs

theorem valNeg (x : Nat → Bool) (n : Nat) (B : Circuit) :
    value x n (neg B) = -value x n B := by
  induction B with
  | nil => simp [value, neg]
  | cons a B ih =>
    rcases a with ⟨m,c⟩
    cases h : parity m x n <;> simp [neg, value, ih, h] <;> omega

theorem valAppend (x : Nat → Bool) (n : Nat) (A B : Circuit) :
    value x n (A ++ B) = value x n A + value x n B := by
  induction A with
  | nil => simp [value]
  | cons a A ih => rcases a with ⟨m,c⟩; simp [value, ih, Int.add_assoc]

def check (n : Nat) (A B : Circuit) := good n 1 (A ++ neg B)

theorem conservation {n : Nat} {A B : Circuit} (h : check n A B = true)
    (x : BitVec n) : phasePoly B x = phasePoly A x := by
  have e := sound x.getLsbD n 1 (A ++ neg B) h
  rw [valAppend, valNeg, Int.one_mul] at e
  unfold phasePoly
  omega

-- Total checked rewrite. An untrusted proposer may select any TODD shift or RM word.
def rewrite (n : Nat) (C proposed : Circuit) : Circuit :=
  if check n C proposed then proposed else C

theorem rewrite_exact {n : Nat} (C proposed : Circuit) (x : BitVec n) :
    phasePoly (rewrite n C proposed) x = phasePoly C x := by
  unfold rewrite
  split
  · exact conservation (by assumption) x
  · rfl

-- Elementary Reed-Muller generator, including dependent directions and affine offsets.
def cube (d : List Bool) (b : Bool) : Nat :=
  match d with
  | [] => if b then 1 else 0
  | a::as => cube as b + cube as (b ^^ a)

theorem rm_four : ∀ a b c d e : Bool, cube [a,b,c,d] e % 8 = 0 := by decide

theorem rm_masks {n : Nat} (x : BitVec n) (a b c d e : Nat) :
    cube [parity a x.getLsbD n, parity b x.getLsbD n,
          parity c x.getLsbD n, parity d x.getLsbD n] (parity e x.getLsbD n) % 8 = 0 :=
  rm_four _ _ _ _ _

-- C99 unsigned parity loop, mathematical model of the source operations.
def scan (u : BitVec 32) : Nat → BitVec 32
  | 0 => 0
  | i+1 => scan u i ^^^ ((u >>> i) &&& 1)

theorem onebit (u : BitVec 32) (i : Nat) :
    ((u >>> i) &&& 1) = if u.getLsbD i then 1 else 0 := by
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  cases j with
  | zero => cases h : u.getLsbD i <;> simp [h]
  | succ j => cases h : u.getLsbD i <;> simp [BitVec.getLsbD_one]

theorem parity_C (m x : BitVec 32) (k : Nat) :
    scan (m &&& x) k = if parity m.toNat x.getLsbD k then 1 else 0 := by
  induction k with
  | zero => rfl
  | succ i ih =>
    rw [scan, ih, onebit, BitVec.getLsbD_and, parity, BitVec.testBit_toNat]
    cases parity m.toNat x.getLsbD i <;> cases m.getLsbD i <;> cases x.getLsbD i <;> decide

-- A TODD candidate translated by a column mask, including its odd-weight repair.
def shift (z : Nat) : List (Nat × Bool) → Circuit
  | [] => []
  | (v,b)::vs => (if b then v ^^^ z else v, 1) :: shift z vs

def oddSelection : List (Nat × Bool) → Bool
  | [] => false
  | (_,b)::vs => b ^^ oddSelection vs

def todd (z : Nat) (vs : List (Nat × Bool)) (clifford : Circuit) : Circuit :=
  shift z vs ++ (if oddSelection vs then [(z,1)] else []) ++ clifford

theorem todd_checked {n : Nat} (C : Circuit) (z : Nat) (vs : List (Nat × Bool))
    (correction : Circuit) (h : check n C (todd z vs correction) = true) (x : BitVec n) :
    phasePoly (todd z vs correction) x = phasePoly C x := conservation h x

-- The same low bit as the XOR loop, even before reducing a signed coefficient modulo 8.
def cValue (x : BitVec 32) : List (BitVec 32 × Int) → Int
  | [] => 0
  | (m,c)::cs => (if scan (m &&& x) 32 == 1 then c else 0) + cValue x cs

def decode (C : List (BitVec 32 × Int)) : Circuit := C.map fun t => (t.1.toNat,t.2)

theorem c_eval (x : BitVec 32) (C : List (BitVec 32 × Int)) :
    cValue x C % 8 = phasePoly (decode C) x := by
  have h : cValue x C = value x.getLsbD 32 (decode C) := by
    induction C with
    | nil => rfl
    | cons a cs ih =>
      rcases a with ⟨m,c⟩
      rw [cValue, parity_C, ih]
      cases hp : parity m.toNat x.getLsbD 32 <;> simp [decode, value, hp]
  exact congrArg (fun z : Int => z % 8) h

def cost : Circuit → Nat
  | [] => 0
  | (_,c)::cs => (c%2).toNat + cost cs
end TCrystal
