import ReusableCDF

/-!
Distribution error for an arbitrary ordered sampler, including grid quantization.
The desired CDF is W(j) / D, the executed sampler is f(k) for 0 ≤ k < M.
In addition to pointwise interval error, f must stay in range.
No assumption of monotonicity of f is needed for the counting argument.
-/
namespace Limits
open ReusableCDF
set_option autoImplicit false

variable {V M : Nat} (g : Grid V M) (W : Nat → Nat) (D : Nat)

/-- Integer form of g.cut(j) = ceil(M * W(j) / D). -/
def Ideal : Prop :=
  0 < D ∧ W 0 = 0 ∧ W V = D ∧ (∀ i j, i ≤ j → j ≤ V → W i ≤ W j) ∧
  ∀ j, j ≤ V → M * W j ≤ D * g.cut j ∧ D * g.cut j < M * W j + D

theorem ceiling (a d : Nat) (hd : 0 < d) :
    a ≤ d * ((a + d - 1) / d) ∧ d * ((a+d-1) / d) < a + d := by
  have hs := Nat.mod_add_div (a+d-1) d
  have hm := Nat.mod_lt (a+d-1) hd
  omega

/-- A crossing of an approximate CDF obeys the pointwise contract when
both cut errors are bounded. This covers every k, including exact ties. -/
theorem from_scan (f approx : Nat → Nat) (e : Nat)
    (valid : InRange V M f)
    (err : ∀ j, j ≤ V → g.cut j ≤ approx j + e ∧ approx j ≤ g.cut j + e)
    (crosses : ∀ k, k < M → approx (f k) ≤ k ∧ k < approx (f k + 1)) :
    Close g f e := by
  intro k hk
  have hv := valid k hk
  have hl := (err (f k) (by omega)).1
  have hu := (err (f k+1) (by omega)).2
  have he := crosses k hk
  omega

/-- Counts are exact on the discrete grid. Multiplying by D*M removes
division from the per-token probability bound (2*e+1)/M. -/
theorem one_token (ideal : Ideal g W D) (f : Nat → Nat) (e : Nat)
    (valid : InRange V M f) (good : Close g f e) {i : Nat} (hi : i < V) :
    let p := M * (W (i+1) - W i)
    let q := D * hits f i M
    p ≤ q + D * (2*e+1) ∧ q ≤ p + D * (2*e+1) := by
  dsimp only
  obtain ⟨_,_,_,wm,rounded⟩ := ideal
  have cw := wm i (i+1) (by omega) hi
  have cg := g.mono (Nat.le_succ i) hi
  obtain ⟨l0,u0⟩ := rounded i (by omega)
  obtain ⟨l1,u1⟩ := rounded (i+1) hi
  have ht := token_bound g f e valid good hi
  dsimp only at ht
  have p0 := Nat.mul_le_mul_left D ht.1
  have q0 := Nat.mul_le_mul_left D ht.2
  rw [Nat.mul_add, Nat.mul_sub] at p0 q0
  rw [Nat.mul_sub, Nat.mul_add D (2*e), Nat.mul_one]
  have h0 := Nat.mul_le_mul_left M cw
  have h1 := Nat.mul_le_mul_left D cg
  omega

def l1scaled (W f : Nat → Nat) (D M : Nat) : Nat → Nat
  | 0 => 0
  | i+1 =>
    let p := M * (W (i+1) - W i)
    let q := D * hits f i M
    l1scaled W f D M i + (p-q) + (q-p)

/-- TV = l1scaled / (2 * D * M), so for M > 0 this is the uniform
bound TV ≤ V * (2*e+1) / (2*M). A coarse upper bound may be vacuous. -/
theorem total_variation (ideal : Ideal g W D) (f : Nat → Nat) (e : Nat)
    (valid : InRange V M f) (good : Close g f e) :
    l1scaled W f D M V ≤ V * (D * (2*e+1)) := by
  suffices aux : ∀ r, r ≤ V → l1scaled W f D M r ≤ r * (D * (2*e+1)) from
    aux V (Nat.le_refl _)
  intro r
  induction r with
  | zero => simp [l1scaled]
  | succ i ih =>
    intro hi
    have h := one_token g W D ideal f e valid good (i:=i) hi
    have prev := ih (by omega)
    dsimp only at h
    rw [l1scaled, Nat.succ_mul]
    dsimp only
    omega

/-- All finite positive unnormalized rows admit the required ideal grid:
compute exact prefix ratios and take their ceilings. -/
def exactGrid (v m : Nat) (hD : D > 0)
    (h0 : W 0 = 0) (hv : W v = D)
    (wm : ∀ i j, i ≤ j → j ≤ v → W i ≤ W j) : Grid v m where
  cut := fun j => (m * W j + D - 1) / D
  zero := by
    rw [h0, Nat.mul_zero, Nat.zero_add]
    exact Nat.div_eq_of_lt (by omega)
  total := by
    rw [hv, show m*D + D - 1 = D-1 + m*D by omega, Nat.add_mul_div_right _ _ hD]
    rw [Nat.div_eq_of_lt (show D-1 < D by omega)]
    simp
  mono := by
    intro i j ij hj
    exact Nat.div_le_div_right (Nat.sub_le_sub_right
      (Nat.add_le_add_right (Nat.mul_le_mul_left m (wm i j ij hj)) _) _)

theorem exact_grid_ideal (v m : Nat) (hD : D > 0)
    (h0 : W 0 = 0) (hv : W v = D)
    (wm : ∀ i j, i ≤ j → j ≤ v → W i ≤ W j) :
    Ideal (exactGrid W D v m hD h0 hv wm) W D :=
  ⟨hD, h0, hv, wm, fun j _ => ceiling (m * W j) D hD⟩

end Limits
