module

public import Sampling.EndToEnd

@[expose] public section
noncomputable section

/-! Strided rectangular layouts (`G` groups × `S` slots). Vocabulary sizes need
not divide `G`; trailing padding cells are assigned exact zero weight. -/
namespace Sampling.Packing
open Finset Sampling.Quantization Sampling.ErrorBudget Sampling.EndToEnd
variable {n G S : Nat}

theorem quant_bridge (u : Nat) :
    (units u : ℝ) = Sampling.Quantization.scale * scaled (Sampling.Quantization.val u) := by
  have h : Sampling.Quantization.scale * Sampling.Quantization.val u =
      (u : ℝ) / ((2 ^ 118 : Nat) : ℝ) := by
    unfold Sampling.Quantization.val Sampling.Quantization.scale
    norm_num
    ring
  have floor : ⌊Sampling.Quantization.scale * Sampling.Quantization.val u⌋₊ = u / 2 ^ 118 := by
    rw [h]
    apply (Nat.floor_eq_iff (by positivity)).mpr
    constructor
    · apply (le_div_iff₀ (by positivity)).mpr
      exact_mod_cast Nat.div_mul_le_self u (2 ^ 118)
    · apply (div_lt_iff₀ (by positivity)).mpr
      have e : u < (u / 2 ^ 118 + 1) * 2 ^ 118 := by omega
      exact_mod_cast e
  unfold scaled Sampling.Quantization.w
  rw [mul_div_cancel₀ _ (show Sampling.Quantization.scale ≠ 0 by
    unfold Sampling.Quantization.scale; norm_num), floor]
  unfold units
  rw [Nat.cast_min]
  norm_num [Sampling.Quantization.scale]

def raw (a : Fin n → Nat) (i : Nat) : Nat :=
  if h : i < n then a ⟨i, h⟩ else 0

def place (G S : Nat) (a : Fin n → Nat) : Sampling.TwoLevel.Groups :=
  List.ofFn fun g : Fin G => List.ofFn fun j : Fin S => raw a (g.val + G * j.val)

theorem place_length (G S : Nat) (a : Fin n → Nat) :
    (place G S a).length = G := by
  simp only [place, List.length_ofFn]

theorem place_slot_length (G S : Nat) (a : Fin n → Nat) :
    ∀ g ∈ place G S a, g.length = S := by
  intro g hg
  obtain ⟨_, rfl⟩ := List.mem_ofFn.mp hg
  simp only [List.length_ofFn]

/-- Zero-padding each `S`-slot group by `pad` zeros produces `place G (S + pad) a`
whenever `n ≤ G * S`. -/
theorem pad_place_eq_place (G S pad : Nat) (hn : n ≤ G * S) (a : Fin n → Nat) :
    (place G S a).map (fun g => g.take S ++ List.replicate pad (0 : Nat)) =
      place G (S + pad) a := by
  unfold place
  rw [List.map_ofFn]
  apply List.ext_getElem
  · simp only [List.length_ofFn]
  · intro g hg1 hg2
    simp only [List.length_ofFn] at hg1
    simp only [List.getElem_ofFn, Function.comp_apply]
    have htake : (List.ofFn fun j : Fin S => raw a (g + G * j.val)).take S =
        List.ofFn fun j : Fin S => raw a (g + G * j.val) := by
      rw [List.take_of_length_le (by simp only [List.length_ofFn]; exact le_rfl)]
    rw [htake]
    apply List.ext_getElem
    · simp only [List.length_append, List.length_ofFn, List.length_replicate]
    · intro j hj1 hj2
      simp only [List.length_ofFn] at hj2
      simp only [List.getElem_ofFn]
      by_cases hS : j < S
      · rw [List.getElem_append_left (by simp only [List.length_ofFn]; exact hS), List.getElem_ofFn]
      · rw [List.getElem_append_right (by simp only [List.length_ofFn]; omega)]
        simp only [List.length_ofFn, List.getElem_replicate]
        unfold raw
        have hmul : G * S ≤ G * j := Nat.mul_le_mul_left G (by omega)
        have hge : ¬ (g + G * j < n) := by omega
        simp only [hge, ↓reduceDIte]

theorem place_cell_eq (G S : Nat) (a : Fin n → Nat)
    (hG : 0 < G) (hn : n ≤ S * G) (i : Fin n) :
    ∃ g, (place G S a)[i.val % G]? = some g ∧ g[i.val / G]? = some (a i) := by
  have hg : i.val % G < G := Nat.mod_lt i.val hG
  have hs : i.val / G < S := (Nat.div_lt_iff_lt_mul hG).mpr (lt_of_lt_of_le i.isLt hn)
  refine ⟨List.ofFn (fun j : Fin S => raw a (i.val % G + G * j.val)), ?_, ?_⟩
  · simp only [place, List.getElem?_ofFn, hg, ↓reduceDIte]
  · simp only [List.getElem?_ofFn, hs, ↓reduceDIte, Nat.mod_add_div, raw, i.isLt]

theorem conservation (a : Fin n → Nat) (pos : 0 < G) (space : n ≤ S * G) :
    Sampling.Layout.total (place G S a) = ∑ i, a i := by
  simp only [Sampling.Layout.total, place, List.map_ofFn, List.sum_ofFn, Function.comp_apply]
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
    have inv := Sampling.Layout.slot_roundtrip z.2.val z.1.isLt
    exact Prod.ext (Fin.ext inv.1) (Fin.ext inv.2)
  · intro i _
    rw [hi]
    simp [raw]

theorem valid_layout (a : Fin n → Atom) (w : Fin n → Nat)
    (pos : 0 < G) (space : n ≤ S * G)
    (weight : ∀ i, (w i : ℝ) = Sampling.Quantization.scale * machineMass (a i)) :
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

def rowWeights (a : Fin n → Atom) (u : Fin n → Nat) (conversion : Nat → Nat) :=
  fun i => if (a i).kept then conversion (u i) else 0

/-- Binds any weight conversion agreeing with `units` on `Binary32Unit` to
exact strided layout invariants; every positive kept cell carries at least `2^(-31)`. -/
theorem bind_weights (a : Fin n → Atom) (u : Fin n → Nat) (conv : Nat → Nat)
    (hconv : ∀ x, Binary32Unit x → conv x = units x)
    (enc : ∀ i, Binary32Unit (u i) ∧ (a i).p = Sampling.Quantization.val (u i))
    (pos : 0 < G) (space : n ≤ S * G) :
    rowWeights a u conv = rowWeights a u units ∧
    LayoutOK a (place G S (rowWeights a u conv)) ∧
    (∀ i, rowWeights a u conv i > 0 ↔ (a i).kept = true ∧ u i ≥ 2 ^ 118) := by
  have heq : rowWeights a u conv = rowWeights a u units := by
    funext i
    simp only [rowWeights, hconv (u i) (enc i).1]
  refine ⟨heq, valid_layout a _ pos space ?_, ?_⟩
  · intro i
    have hc := hconv (u i) (enc i).1
    unfold rowWeights machineMass gate
    split
    · rw [hc, (enc i).2, quant_bridge]
    · simp
  · intro i
    have hc := hconv (u i) (enc i).1
    have hpos := units_pos_iff (enc i).1
    cases e : (a i).kept <;> simp [rowWeights, e, hc, hpos]

theorem enough_rounds (G S levels : Nat) (w : Fin n → Nat)
    (depth : S ≤ 2 ^ levels) :
    ∀ g ∈ place G S w, g.length ≤ 2 ^ levels := by
  intro g hg
  obtain ⟨i, hi⟩ := List.mem_ofFn.mp hg
  rw [← hi]
  simpa using depth

#print axioms quant_bridge
#print axioms pad_place_eq_place
#print axioms conservation
#print axioms valid_layout
#print axioms bind_weights
#print axioms enough_rounds
end Sampling.Packing
end
end
