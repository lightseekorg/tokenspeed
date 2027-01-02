import Refinement437.EndToEnd

/- Strided rectangular layouts. The vocabulary size need not be divisible
   by the group count. Trailing cells are assigned exactly zero. -/
noncomputable section
namespace Refinement437.Packing
open Finset Refinement437.ErrorBudget Refinement437.EndToEnd Refinement437.SourceProof
variable {n G S : Nat}

def val (u : Nat) : ℝ := (u : ℝ) / (2 ^ 149 : ℝ)

theorem quant_bridge (u : Nat) :
    (units u : ℝ) = Refinement437.Quantization.scale * scaled (val u) := by
  have h : Refinement437.Quantization.scale * val u = (u : ℝ) / ((2 ^ 118 : Nat) : ℝ) := by
    unfold val Refinement437.Quantization.scale
    norm_num
    ring
  have floor : ⌊Refinement437.Quantization.scale * val u⌋₊ = u / 2 ^ 118 := by
    rw [h]
    apply (Nat.floor_eq_iff (by positivity)).mpr
    constructor
    · apply (le_div_iff₀ (by positivity)).mpr
      exact_mod_cast Nat.div_mul_le_self u (2 ^ 118)
    · apply (div_lt_iff₀ (by positivity)).mpr
      have e : u < (u / 2 ^ 118 + 1) * 2 ^ 118 := by omega
      exact_mod_cast e
  unfold scaled Refinement437.Quantization.w
  rw [mul_div_cancel₀ _ (show Refinement437.Quantization.scale ≠ 0 by
    unfold Refinement437.Quantization.scale; norm_num), floor]
  unfold units
  rw [Nat.cast_min]
  norm_num [Refinement437.Quantization.scale]

def raw (a : Fin n → Nat) (i : Nat) : Nat :=
  if h : i < n then a ⟨i, h⟩ else 0

def place (G S : Nat) (a : Fin n → Nat) : _root_.TwoLevel.Groups :=
  List.ofFn fun g : Fin G => List.ofFn fun j : Fin S => raw a (g.val + G * j.val)

theorem conservation (a : Fin n → Nat) (pos : 0 < G) (space : n ≤ S * G) :
    Refinement437.Layout.total (place G S a) = ∑ i, a i := by
  simp only [Refinement437.Layout.total, place, List.map_ofFn, List.sum_ofFn, Function.comp_apply]
  let atCell := fun z : Fin G × Fin S => z.1.val + G * z.2.val
  let cells := (univ : Finset (Fin G × Fin S)).filter (fun z => atCell z < n)
  have h : (∑ z ∈ cells, raw a (atCell z)) = ∑ z : Fin G × Fin S, raw a (atCell z) := by
    unfold cells
    rw [Finset.sum_filter]
    apply sum_congr rfl
    intro z _
    by_cases e : atCell z < n <;> simp [raw, e]
  rw [← Finset.sum_product' univ univ (fun (g : Fin G) (j : Fin S) => raw a (g.val + G * j.val)),
      Finset.univ_product_univ]
  change (∑ z : Fin G × Fin S, raw a (atCell z)) = _
  rw [← h]
  let ix := fun (i : Fin n) => ((⟨i.val % G, Nat.mod_lt _ pos⟩ : Fin G),
    (⟨i.val / G, (Nat.div_lt_iff_lt_mul pos).mpr (lt_of_lt_of_le i.isLt space)⟩ : Fin S))
  have hi (i : Fin n) : atCell (ix i) = i.val := Nat.mod_add_div _ _
  symm
  refine Finset.sum_bij (fun i _ => ix i) ?_ ?_ ?_ ?_
  · intro i _
    exact mem_filter.mpr ⟨mem_univ _, by rw [hi]; exact i.isLt⟩
  · intro i _ j _ eq
    apply Fin.ext
    rw [← hi i, ← hi j, eq]
  · intro z hz
    refine ⟨⟨atCell z, (mem_filter.mp hz).2⟩, mem_univ _, ?_⟩
    have inv := Refinement437.Layout.slot_roundtrip z.2.val z.1.isLt
    exact Prod.ext (Fin.ext inv.1) (Fin.ext inv.2)
  · intro i _
    rw [hi]
    simp [raw]

theorem valid_layout (a : Fin n → Atom) (w : Fin n → Nat)
    (pos : 0 < G) (space : n ≤ S * G)
    (weight : ∀ i, (w i : ℝ) = Refinement437.Quantization.scale * machineMass (a i)) :
    LayoutOK a (place G S w) := by
  constructor
  · intro i
    have hg := Nat.mod_lt i.val pos
    have hs : i.val / G < S := (Nat.div_lt_iff_lt_mul pos).mpr (lt_of_lt_of_le i.isLt space)
    refine ⟨List.ofFn (fun j : Fin S => raw w (i.val % G + G * j.val)), w i, ?_, ?_, weight i⟩
    · simp [place, hg]
    · simp [place, hs, Nat.mod_add_div, raw]
  · rw [conservation w pos space, Nat.cast_sum, Finset.mul_sum]
    exact sum_congr rfl (fun i _ => weight i)

#print axioms quant_bridge
#print axioms conservation
#print axioms valid_layout
end Refinement437.Packing

noncomputable section
namespace Refinement437.Packing
open Refinement437.SourceProof Refinement437.Extracted Refinement437.ErrorBudget Refinement437.EndToEnd
variable {n G S : Nat}

def rowWeights (a : Fin n → Atom) (u : Fin n → Nat) (conversion : Nat → Nat) :=
  fun i => if (a i).kept then conversion (u i) else 0

/-- Bind two independently extracted conversions to the exact weight
    function. A positive kept cell has at least 2^-31 mass. -/
theorem bind_weights (a : Fin n → Atom) (u : Fin n → Nat)
    (enc : ∀ i, Binary32Unit (u i) ∧ (a i).p = val (u i))
    (pos : 0 < G) (space : n ≤ S * G) :
    rowWeights a u cudaWeight = rowWeights a u npuWeight ∧
    LayoutOK a (place G S (rowWeights a u cudaWeight)) ∧
    (∀ i, rowWeights a u cudaWeight i > 0 ↔ (a i).kept = true ∧ u i ≥ 2 ^ 118) := by
  refine ⟨?_, valid_layout a _ pos space ?_, ?_⟩
  · funext i
    obtain ⟨hc, hn, _⟩ := fixed_weight (enc i).1
    simp only [rowWeights, hc, hn]
  · intro i
    have h := fixed_weight (enc i).1
    unfold rowWeights machineMass gate
    split
    · rw [h.1, (enc i).2, quant_bridge]
    · simp
  · intro i
    have h := fixed_weight (enc i).1
    cases e : (a i).kept <;> simp [rowWeights, e, h.1, h.2.2, gt_iff_lt]

theorem enough_rounds (G S levels : Nat) (w : Fin n → Nat)
    (depth : S ≤ 2 ^ levels) :
    ∀ g ∈ place G S w, g.length ≤ 2 ^ levels := by
  intro g hg
  obtain ⟨i, hi⟩ := List.mem_ofFn.mp hg
  rw [← hi]
  simpa using depth

#print axioms bind_weights
#print axioms enough_rounds
end Refinement437.Packing
