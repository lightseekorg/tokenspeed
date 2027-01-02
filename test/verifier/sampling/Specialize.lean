import Limits

/-!
This file discharges the boundary assumption for one whole algorithm family.
A reference scan rounds each ideal CDF boundary ONCE on a power-of-two grid.
It does not assume floating-point intermediate sums have this property.
-/
namespace Once
open ReusableCDF Limits
set_option autoImplicit false

def up (a d : Nat) := (a+d-1)/d
def near (a d : Nat) := (a+d/2)/d

theorem budget (a d : Nat) (hd : 0 < d) :
    up a d ≤ near a d + 1 ∧ near a d ≤ up a d := by
  unfold up near
  have h : d/2 ≤ d-1 := by omega
  constructor
  · have hlo : (a+d-1)/d ≤ (a+d/2+d)/d := Nat.div_le_div_right (by omega)
    rwa [Nat.add_div_right _ hd] at hlo
  · exact Nat.div_le_div_right (by omega)

def first (cut : Nat → Nat) (k : Nat) : Nat → Nat
  | 0 => 0
  | n+1 => if k < cut (n+1) then first cut k n else n+1

theorem first_range (c : Nat → Nat) (k n : Nat) : first c k n ≤ n := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih => rw [first]; split <;> omega

theorem first_bounds (c : Nat → Nat) (hc : c 0 = 0) (k n : Nat)
    (h : k < c n) : first c k n < n ∧
    c (first c k n) ≤ k ∧ k < c (first c k n + 1) := by
  induction n with
  | zero => rw [hc] at h; omega
  | succ n ih =>
    simp only [first, ite_eq_left h]
    by_cases hn : k < c n
    · have a := ih hn
      exact ⟨by omega, a.2⟩
    · have e : first c k n = n := by
        cases n with
        | zero => rfl
        | succ j => exact (show first c k (j+1) = j+1 by rw [first, ite_eq_right hn])
      rw [e]
      exact ⟨Nat.lt_succ_self _, Nat.le_of_not_lt hn, h⟩

theorem one_round_law (V M D : Nat) (W : Nat → Nat)
    (hd : 0 < D) (h0 : W 0 = 0) (ht : W V = D)
    (hm : ∀ i j, i ≤ j → j ≤ V → W i ≤ W j) :
    let f := fun k => first (fun j => near (M * W j) D) k V
    l1scaled W f D M V ≤ V * (D * 3) := by
  let a := fun j => near (M * W j) D
  let f := fun k => first a k V
  have z : a 0 = 0 := by
    simp only [a, near, h0, Nat.mul_zero, Nat.zero_add]
    exact Nat.div_eq_of_lt (by omega)
  have top : a V = M := by
    simp only [a, near, ht, Nat.add_comm (M*D), Nat.add_mul_div_right _ _ hd]
    rw [Nat.div_eq_of_lt (show D/2 < D by omega), Nat.zero_add]
  have v : InRange V M f := by
    intro k hk
    exact (first_bounds a z k V (by rwa [top])).1
  let g := exactGrid W D V M hd h0 ht hm
  have err : ∀ j, j ≤ V → g.cut j ≤ a j + 1 ∧ a j ≤ g.cut j + 1 := by
    intro j _
    obtain ⟨l,u⟩ := budget (M * W j) D hd
    exact ⟨l, Nat.le_trans u (Nat.le_succ _)⟩
  have close : Close g f 1 := from_scan g f a 1 v err
    (fun k hk => (first_bounds a z k V (by rwa [top])).2)
  exact total_variation g W D (exact_grid_ideal W D V M hd h0 ht hm) f 1 v close

end Once
