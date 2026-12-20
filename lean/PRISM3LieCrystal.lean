import Init

namespace PRISM3
-- Integer quaternion helpers adapted from v32.
structure QInt where
  w : Int
  x : Int
  y : Int
  z : Int


def qmul (p q : QInt) : QInt :=
  ⟨ p.w * q.w - p.x * q.x - p.y * q.y - p.z * q.z,
    p.w * q.x + p.x * q.w + p.y * q.z - p.z * q.y,
    p.w * q.y - p.x * q.z + p.y * q.w + p.z * q.x,
    p.w * q.z + p.x * q.y - p.y * q.x + p.z * q.w ⟩



def normSq (p : QInt) : Int := p.w * p.w + p.x * p.x + p.y * p.y + p.z * p.z



theorem quat_mul_assoc (p q r : QInt) :
    qmul (qmul p q) r = qmul p (qmul q r) := by
  cases p; cases q; cases r
  unfold qmul
  simp only [QInt.mk.injEq]
  refine ⟨by grind, by grind, by grind, by grind⟩


theorem euler_four_square_norm (p q : QInt) :
    normSq (qmul p q) = normSq p * normSq q := by
  cases p; cases q
  unfold qmul normSq
  grind


abbrev PairQ := QInt × QInt
def pmul (a b : PairQ) : PairQ := (qmul a.1 b.1, qmul a.2 b.2)
def pn (a : PairQ) : Int := normSq a.1 * normSq a.2
def conjQ (a : QInt) : QInt := ⟨a.w,-a.x,-a.y,-a.z⟩

theorem spin4_pair_mul_assoc (a b c : PairQ) :
    pmul (pmul a b) c = pmul a (pmul b c) := by
  simp only [pmul, quat_mul_assoc]

theorem spin4_norm_multiplicative (a b : PairQ) :
    pn (pmul a b) = pn a * pn b := by
  simp only [pn, pmul, euler_four_square_norm]
  grind

theorem spin4_acts_isometrically_on_r4 (l r v : QInt) :
    normSq (qmul (qmul l v) (conjQ r)) = normSq l * normSq r * normSq v := by
  rw [euler_four_square_norm, euler_four_square_norm]
  have h : normSq (conjQ r) = normSq r := by
    unfold normSq conjQ
    grind
  rw [h]
  grind

def exchange (b : Bool) (q : PairQ) : PairQ := if b then (q.2,q.1) else q
def twisted (a b : PairQ × Bool) : PairQ × Bool :=
  (pmul a.1 (exchange a.2 b.1), a.2 ^^ b.2)
theorem twisted_assoc (a b c : PairQ × Bool) :
    twisted (twisted a b) c = twisted a (twisted b c) := by
  rcases a with ⟨a,u⟩
  rcases b with ⟨b,v⟩
  rcases c with ⟨c,w⟩
  cases u <;> cases v <;> cases w <;> simp [twisted, exchange, pmul, quat_mul_assoc]

section Scan
universe u
variable {α : Type u} (op : α → α → α) (e : α)
def tree : List α → α
  | [] => e
  | [a] => a
  | a :: b :: xs =>
    op (tree ((a :: b :: xs).take ((a :: b :: xs).length / 2))) (tree ((a :: b :: xs).drop ((a :: b :: xs).length / 2)))
termination_by xs => xs.length
decreasing_by all_goals simp <;> omega

theorem fold_shift (assoc : ∀ a b c, op (op a b) c = op a (op b c))
    (unit : ∀ a, op e a = a) (right : ∀ a, op a e = a) (x : α) (l : List α) :
    l.foldl op x = op x (l.foldl op e) := by
  induction l generalizing x with
  | nil =>
    simp only [List.foldl_nil]
    exact (right x).symm
  | cons a l ih =>
    simp only [List.foldl_cons, unit]
    rw [ih (op x a), ih a, assoc]

theorem prefix_scan_two_level_equiv (assoc : ∀ a b c, op (op a b) c = op a (op b c))
    (unit : ∀ a, op e a = a) (right : ∀ a, op a e = a) (l : List α) :
    l.foldl op e = tree op e l := by
  induction l using tree.induct with
  | case1 => rw [tree]; rfl
  | case2 a => simp [tree,unit]
  | case3 a b xs ih₁ ih₂ =>
    let l := a :: b :: xs
    let k := l.length / 2
    rw [tree, ← ih₁, ← ih₂]
    change l.foldl op e = op ((l.take k).foldl op e) ((l.drop k).foldl op e)
    calc
      _ = (l.take k ++ l.drop k).foldl op e := by rw [List.take_append_drop]
      _ = _ := by rw [List.foldl_append, fold_shift op e assoc unit right ((l.take k).foldl op e)]
end Scan

theorem trilane_orthogonal_intervention_invariance {G S F A B : Type}
    (state : G → A) (symbol : S → B) (lane : G × S × F) (edit : F → F) :
    let edited := (lane.1,lane.2.1,edit lane.2.2)
    state edited.1 = state lane.1 ∧ symbol edited.2.1 = symbol lane.2.1 :=
  ⟨rfl,rfl⟩

abbrev W := BitVec 64
def shr14 (x : W) := BitVec.sshiftRight x 14
def cStep (w x y z a b c d : W) : W × W × W × W :=
  (shr14 (w*a-x*b-y*c-z*d),shr14 (w*b+x*a+y*d-z*c),
   shr14 (w*c-x*d+y*a+z*b),shr14 (w*d+x*c-y*b+z*a))
def rtlStep (w x y z a b c d : W) : W × W × W × W :=
  (shr14 ((w*a-x*b)-(y*c+z*d)),shr14 ((w*b+x*a)+(y*d-z*c)),
   shr14 ((w*c-x*d)+(y*a+z*b)),shr14 ((w*d+x*c)+(z*a-y*b)))
theorem fixed_point_quat_step_bitvec_equiv (w x y z a b c d : W) :
    cStep w x y z a b c d = rtlStep w x y z a b c d := by
  unfold cStep rtlStep
  simp only [Prod.mk.injEq]
  refine ⟨?_,?_,?_,?_⟩ <;> apply congrArg shr14 <;> grind

theorem order_witness : qmul ⟨0,1,0,0⟩ ⟨0,0,1,0⟩ ≠ qmul ⟨0,0,1,0⟩ ⟨0,1,0,0⟩ := by
  intro eq
  have h := congrArg QInt.z eq
  contradiction

#print axioms quat_mul_assoc
#print axioms euler_four_square_norm
#print axioms spin4_pair_mul_assoc
#print axioms spin4_norm_multiplicative
#print axioms spin4_acts_isometrically_on_r4
#print axioms twisted_assoc
#print axioms fold_shift
#print axioms prefix_scan_two_level_equiv
#print axioms trilane_orthogonal_intervention_invariance
#print axioms fixed_point_quat_step_bitvec_equiv
#print axioms order_witness
end PRISM3
