module

public import Sampling.Pairing
public import Mathlib.Analysis.SpecialFunctions.Pow.Real

@[expose] public section

/-! Height-indexed integer-ticket marginal preservation for a closed binary
prefix tree. Backends discharge this theorem by proving that their prefix
height tree satisfies `valid` over `[bot, top]` with closed root `0, 0`. -/
namespace Sampling.Marginal
open Sampling.Pairing Finset

inductive Path
  | leaf (x : ℕ)
  | fork (height : ℤ) (l r : Path)

def Path.atHeight (h : ℤ) : Path → Tree
  | .leaf x => .leaf x
  | .fork m l r => .node (decide (m > h)) (l.atHeight h) (r.atHeight h)

def valid (P Q : ℕ → ℕ) (bot top : ℤ) : Path → ℤ → ℤ → Prop
  | .leaf x, a, b => bot ≤ a ∧ a ≤ top ∧ bot ≤ b ∧ b ≤ top ∧
      b = a + (P x : ℤ) - (Q x : ℤ)
  | .fork m l r, a, b => valid P Q bot top l a m ∧ valid P Q bot top r m b

def charge (A : ℕ → Bool) (f : ℕ → ℕ) : Path → ℕ
  | .leaf x => if A x then f x else 0
  | .fork _ l r => charge A f l + charge A f r

def surplus (A : ℕ → Bool) (bot top : ℤ) (t : Path) (a b : ℤ) :=
  ∑ h ∈ Ico bot top, rising A (t.atHeight h) (decide (a > h)) (decide (b > h))

theorem sum_edges (P Q : ℕ → ℕ) (A : ℕ → Bool) (bot top : ℤ)
    (t : Path) (a b : ℤ) (ok : valid P Q bot top t a b) :
    charge A (fun x => min (P x) (Q x)) t + surplus A bot top t a b = charge A P t := by
  induction t generalizing a b with
  | leaf x =>
    obtain ⟨ha, _, _, hb, e⟩ := ok
    unfold surplus
    simp only [Path.atHeight, rising, charge, Bool.and_eq_true, Bool.not_eq_true',
      decide_eq_false_iff_not, decide_eq_true_eq, not_lt, gt_iff_lt]
    have hf : ((Ico bot top).filter (fun h => a ≤ h ∧ h < b)) = Ico a b := by
      ext h
      simp only [mem_filter, mem_Ico]
      omega
    have ht := congrArg (fun s : Finset ℤ => ∑ _h ∈ s, bit (A x)) hf
    rw [sum_filter] at ht
    rw [ht, sum_const, Int.card_Ico]
    cases hh : A x <;> simp [bit]
    omega
  | fork m l r ihl ihr =>
    obtain ⟨left, right⟩ := ok
    have h1 := ihl a m left
    have h2 := ihr m b right
    simp only [surplus, Path.atHeight, rising, sum_add_distrib, charge] at *
    omega

/-- `P` and `Q` are the cross-scaled leaf weights `Zq * p` and `Zp * q`.
At a closed root every excess target ticket is paid exactly once, so for every
event `A`, accepted mass plus routed rejection mass equals exact target mass. -/
theorem target_marginal (P Q : ℕ → ℕ) (A : ℕ → Bool) (bot top : ℤ)
    (t : Path) (ok : valid P Q bot top t 0 0) :
    charge A (fun x => min (P x) (Q x)) t +
      (∑ h ∈ Ico bot top, paid A (t.atHeight h) (decide (0 > h)) (decide (0 > h))) =
      charge A P t := by
  have e : (∑ h ∈ Ico bot top, paid A (t.atHeight h) (decide (0 > h)) (decide (0 > h))) =
      surplus A bot top t 0 0 := by
    exact sum_congr rfl (fun h _ => (closed A (t.atHeight h) (decide (0 > h))).1)
  rw [e]
  exact sum_edges P Q A bot top t 0 0 ok

#print axioms target_marginal
end Sampling.Marginal
end
