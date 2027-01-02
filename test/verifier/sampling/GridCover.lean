import Schedule

/-! Cover every positive 24-bit coin for a fixed typed row. Decisions are
    compiled from the same schedule the model uses. A proposed split is
    checked at its two neighbours, so binary search is outside the proof. -/
namespace Schedule
open Model SamplingSearch

private theorem round_mono {a b d : Nat} (h : a ≤ b) :
    Model.rounded a d ≤ Model.rounded b d := by
  have hd := Nat.div_le_div_right (c := d) h
  by_cases he : a/d = b/d
  · have ha := Nat.mod_add_div a d
    have hb := Nat.mod_add_div b d
    rw [he] at ha
    unfold Model.rounded
    simp only [he, Bool.or_eq_true,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq]
    split <;> split <;> omega
  · simp only [Model.rounded]
    split <;> split <;> omega

private theorem fixed_multiple {a d : Nat} (h : d ∣ a) :
    Model.rounded a d * d = a := by
  by_cases hd : d = 0
  · subst d; simpa using (show 0 = a from (Nat.eq_zero_of_zero_dvd h).symm)
  simp [Model.rounded,Nat.mod_eq_zero_of_dvd h,Ne.symm hd,Nat.div_mul_cancel h]

/-- Rounding the product of a positive coin and the computed total is
    monotone, including the change of spacing at a binade boundary. -/
theorem fp32_mono (bits : Nat) {a b : Nat} (h : a ≤ b) :
    quant bits "fp32" a ≤ quant bits "fp32" b := by
  simp only [quant,show precision "fp32" = 24 by decide,show ("fp32" == "fp16") = false by decide, Bool.false_eq_true,ite_false,Nat.max_zero]
  by_cases he : a.log2 = b.log2
  · rw [he]
    exact Nat.mul_le_mul_right _ (round_mono h)
  have hb : b ≠ 0 := by
    intro hz
    apply he
    rw [show a = b by omega]
  have hl : a.log2 < b.log2 := by
    by_cases ha : a = 0
    · subst a; have : Nat.log2 0 = 0 := by decide
      omega
    apply Nat.lt_of_le_of_ne _ he
    exact Nat.le_of_lt_succ ((Nat.log2_lt ha).mpr (Nat.lt_of_le_of_lt h Nat.lt_log2_self))
  have lhs : a ≤ 2^b.log2 :=
    Nat.le_trans (Nat.le_of_lt Nat.lt_log2_self) (Nat.pow_le_pow_right (by decide) hl)
  have left := Nat.mul_le_mul_right (2^(a.log2+1-24)) (round_mono (d:=2^(a.log2+1-24)) lhs)
  have right := Nat.mul_le_mul_right (2^(b.log2+1-24))
    (round_mono (d:=2^(b.log2+1-24)) (Nat.log2_self_le hb))
  rw [fixed_multiple (Nat.pow_dvd_pow 2 (show a.log2+1-24 ≤ b.log2 by omega))] at left
  rw [fixed_multiple (Nat.pow_dvd_pow 2 (show b.log2+1-24 ≤ b.log2 by omega))] at right
  exact Nat.le_trans left right

def allowed (c : Domain) (xs : List Nat) (i k : Nat) : Bool :=
  0 < xs[i]?.getD 0 && gap c xs k i ≤ c.budget

theorem between {c : Domain} {xs : List Nat} {i a b k : Nat}
    (ha : allowed c xs i a = true) (hb : allowed c xs i b = true) (l : a ≤ k) (h : k ≤ b) :
    allowed c xs i k = true := by
  apply (Bool.and_eq_true _ _).mpr
  obtain ⟨hp,hl⟩ := (Bool.and_eq_true _ _).mp ha
  obtain ⟨_,hu⟩ := (Bool.and_eq_true _ _).mp hb
  have left : gap c xs a i ≤ c.budget := of_decide_eq_true hl
  have right : gap c xs b i ≤ c.budget := of_decide_eq_true hu
  refine ⟨hp,decide_eq_true ?_⟩
  unfold gap at left right ⊢
  exact Nat.max_le.mpr ⟨Nat.le_trans (Nat.sub_le_sub_left l _) (Nat.max_le.mp left).1,
    Nat.le_trans (Nat.sub_le_sub_right (Nat.succ_le_succ h) _) (Nat.max_le.mp right).2⟩

/-- The proof also checks the endpoints returned by this search. -/
def splitAt (t : Nat → Nat) (threshold a b : Nat) : Nat := Id.run do
  if t a ≥ threshold then return a
  if t (b-1) < threshold then return b
  let mut lo := a
  let mut hi := b
  for _ in [:24] do
    let mid := (lo+hi)/2
    if t mid < threshold then lo := mid+1 else hi := mid
  return hi

def covers (c : Domain) (xs : List Nat) (t : Nat → Nat) : Decision → Nat → Nat → Bool
  | .emit i _ _, a, b => a ≥ b || (allowed c xs i a && allowed c xs i (b-1))
  | .test threshold yes no, a, b =>
    if a ≥ b then true else
    let mid := splitAt t threshold a b
    a ≤ mid && mid ≤ b && (mid == a || t (mid-1) < threshold) &&
      (mid == b || threshold ≤ t mid) &&
      covers c xs t yes a mid && covers c xs t no mid b

theorem covers_sound {c : Domain} {xs : List Nat} {t : Nat → Nat}
    (ht : ∀ a b, a ≤ b → t a ≤ t b) (tree : Decision) {a b : Nat}
    (ok : covers c xs t tree a b = true) (k : Nat) (ha : a ≤ k) (hb : k < b) :
    allowed c xs (tree.pick (t k)).1 k = true := by
  induction tree generalizing a b with
  | emit i block miss =>
    simp only [covers,Decision.pick,Bool.or_eq_true,Bool.and_eq_true,decide_eq_true_eq] at *
    rcases ok with empty|⟨left,right⟩
    · omega
    exact between left right ha (by omega)
  | test cut left right l r =>
    rw [covers,ite_eq_right (by omega)] at ok
    simp only [Bool.or_eq_true,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq] at ok
    obtain ⟨⟨⟨⟨⟨amin,bmax⟩,low⟩,high⟩,okL⟩,okR⟩ := ok
    let mid := splitAt t cut a b
    by_cases hk : k < mid
    · have lt : t k < cut :=
        Nat.lt_of_le_of_lt (ht k (mid-1) (by omega)) (low.resolve_left (by omega))
      rw [Decision.pick,ite_eq_left lt]
      exact l okL ha hk
    · have le : cut ≤ t k :=
        Nat.le_trans (high.resolve_left (by omega)) (ht mid k (by omega))
      rw [Decision.pick,ite_eq_right (Nat.not_lt.mpr le)]
      exact r okR (by omega) hb

def certified (p : Plan) (xs : List Nat) : Bool :=
  legal p ⟨xs,1⟩ &&
    let (total,tree) := decisions p xs
    covers (planDomain p) xs (drawTarget p total) tree 1 M

theorem all_coins (p : Plan) (xs : List Nat) (ok : certified p xs = true) :
    ∀ k, 0 < k → k < M →
      let i := (simulate p ⟨xs,k⟩).observed
      0 < xs[i]?.getD 0 ∧ gap (planDomain p) xs k i ≤ p.budget := by
  intro k hk hu
  have ht : ∀ a b, a ≤ b →
      drawTarget p (decisions p xs).1 a ≤ drawTarget p (decisions p xs).1 b := by
    intro a b h
    unfold drawTarget
    split
    · exact fp32_mono _ (Nat.mul_le_mul_right _ h)
    · exact Nat.mul_le_mul_right _ h
  have h := covers_sound ht (decisions p xs).2 (a:=1) (b:=M) (c:=planDomain p) (xs:=xs)
    (Bool.and_eq_true _ _ |>.mp ok).2 k hk hu
  simp only [allowed,Bool.and_eq_true,decide_eq_true_eq] at h
  exact h

end Schedule

namespace Schedule
open Model SamplingSearch

/-- Retrieve a failing endpoint for independent concrete certification.
    None by itself is not a proof; successful coverage must pass all_coins. -/
def badPoint (c : Domain) (xs : List Nat) (t : Nat → Nat) : Decision → Nat → Nat → Option Nat
  | .emit i _ _, a,b =>
    if a ≥ b then none else if !allowed c xs i a then some a
    else if !allowed c xs i (b-1) then some (b-1) else none
  | .test threshold yes no, a,b =>
    if a ≥ b then none else
    let mid := splitAt t threshold a b
    (badPoint c xs t yes a mid).orElse (fun _ => badPoint c xs t no mid b)

end Schedule

namespace Schedule
open Model SamplingSearch

/-- For a constant output the largest interval distance occurs at an
    endpoint. A forbidden output takes priority over every finite distance.
    The resulting upper bound and attaining endpoint are certified separately. -/
def worstPoint (c : Domain) (xs : List Nat) (t : Nat → Nat) : Decision → Nat → Nat → Nat × Nat
  | .emit i _ _, a,b =>
    if a ≥ b then (0,0)
    else if xs[i]?.getD 0 == 0 then (M+1,a)
    else
      let left := gap c xs a i
      let right := gap c xs (b-1) i
      if left ≥ right then (left,a) else (right,b-1)
  | .test threshold yes no, a,b =>
    if a ≥ b then (0,0) else
    let mid := splitAt t threshold a b
    let l := worstPoint c xs t yes a mid
    let r := worstPoint c xs t no mid b
    if l.2 == 0 || r.1 > l.1 then r else l

end Schedule
