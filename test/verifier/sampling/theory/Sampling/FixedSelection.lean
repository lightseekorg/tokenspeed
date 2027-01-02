module

public import Std

@[expose] public section

/-! Logical integer selection for a list of groups, each storing a list of slot
weights. No hardware execution or random-number generator is assumed.
Natural-number sums require a separate machine-width bound at the backend layer. -/
namespace Sampling.FixedSelection

def pick : List Nat → Nat → Option (Nat × Nat)
  | [], _ => none
  | w :: rest, r =>
    if r < w then some (0, r)
    else (pick rest (r - w)).map (fun (i, s) => (i + 1, s))

theorem exists_pick {ws : List Nat} {r : Nat} (valid : r < ws.sum) :
    ∃ i s w, pick ws r = some (i, s) ∧ ws[i]? = some w ∧ s < w := by
  induction ws generalizing r with
  | nil => simp at valid
  | cons w ws ih =>
    by_cases h : r < w
    · exact ⟨0, r, w, by simp [pick, h], rfl, h⟩
    · simp only [List.sum_cons] at valid
      obtain ⟨i, s, v, hp, hi, hv⟩ := ih (r := r - w) (by omega)
      exact ⟨i + 1, s, v, by simp [pick, h, hp], by simpa using hi, hv⟩

theorem pick_iff {ws : List Nat} {i w : Nat} (at_i : ws[i]? = some w) (s r : Nat) :
    pick ws r = some (i, s) ↔ s < w ∧ r = (ws.take i).sum + s := by
  induction ws generalizing r i with
  | nil => simp at at_i
  | cons a l ih =>
    cases i with
    | zero =>
      simp at at_i
      subst w
      by_cases h : r < a
      · simp [pick, h]; omega
      · simp [pick, h]; omega
    | succ i =>
      simp at at_i
      by_cases h : r < a
      · simp [pick, h]; omega
      · have eq := ih at_i (r - a)
        simp [pick, h, eq]
        omega

def draw (gs : List (List Nat)) (r : Nat) : Option (Nat × Nat) := do
  let (i, s) ← pick (gs.map List.sum) r
  let g ← gs[i]?
  let (j, _) ← pick g s
  return (i, j)

theorem supported {gs : List (List Nat)} {r : Nat}
    (h : r < (gs.map List.sum).sum) :
    ∃ i j g w, draw gs r = some (i, j) ∧ gs[i]? = some g ∧ g[j]? = some w ∧ 0 < w := by
  obtain ⟨i, s, m, hp, hi, hs⟩ := exists_pick h
  rw [List.getElem?_map] at hi
  obtain ⟨g, hg, he⟩ := Option.map_eq_some_iff.mp hi
  obtain ⟨j, t, w, hq, hj, ht⟩ := exists_pick (ws := g) (r := s) (by omega)
  exact ⟨i, j, g, w, by simp [draw, hp, hg, hq], hg, hj, by omega⟩

/-- The full range of a token owns exactly its integer weight in draw points. -/
theorem token_interval {gs : List (List Nat)} {g : List Nat} {i j w : Nat}
    (hg : gs[i]? = some g) (hw : g[j]? = some w) (r : Nat) :
    draw gs r = some (i, j) ↔
      ∃ t < w, r = ((gs.map List.sum).take i).sum + ((g.take j).sum + t) := by
  have ho : (gs.map List.sum)[i]? = some g.sum := by simp [hg]
  have le : (g.take j).sum + w ≤ g.sum := by
    have e := List.take_append_drop (j + 1) g
    have s := congrArg List.sum e
    rw [List.sum_append, List.take_add_one, hw] at s
    simp at s
    omega
  constructor
  · intro h
    unfold draw at h
    cases hp : pick (gs.map List.sum) r with
    | none => simp [hp] at h
    | some z =>
      rcases z with ⟨k, s⟩
      cases hk : gs[k]? with
      | none => simp [hp, hk] at h
      | some a =>
        cases ht : pick a s with
        | none => simp [hp, hk, ht] at h
        | some y =>
          rcases y with ⟨l, t⟩
          simp [hp, hk, ht] at h
          rcases h with ⟨rfl, rfl⟩
          have : a = g := Option.some.inj (hk.symm.trans hg)
          subst a
          obtain ⟨lt, et⟩ := (pick_iff hw t s).mp ht
          exact ⟨t, lt, by rw [← et]; exact ((pick_iff ho s r).mp hp).2⟩
  · rintro ⟨t, lt, eq⟩
    have hp := (pick_iff ho ((g.take j).sum + t) r).mpr ⟨by omega, eq⟩
    have hq := (pick_iff hw t ((g.take j).sum + t)).mpr ⟨lt, rfl⟩
    simp [draw, hp, hg, hq]

#print axioms supported
#print axioms token_interval
end Sampling.FixedSelection
end
