import Model

/-! Executable specification for exact dyadic inputs on the 24-bit coin grid.
    The implementation uses an adjacent-pair reduction for each power-of-two
    tile and the independent pointwise interpreter from the sampling audit.
    Only the concrete replay and the reported reference are trusted by proofs.
    No theorem about a solver, accelerator, compiler or hardware RNG is assumed. -/

namespace SamplingSearch
open Model

structure Domain where
  size : Nat
  tile : Nat
  extra : Nat
  budget : Nat
  deriving Repr, BEq

def Domain.quantum (c : Domain) : Nat := 2 ^ c.extra
def Domain.den (c : Domain) : Nat := M * c.quantum

def Domain.valid (c : Domain) : Bool :=
  c.size > 0 && c.tile > 0 && c.tile == 2 ^ c.tile.log2 &&
  c.size % c.tile == 0 && c.extra ≤ 16

/-- Raw integer units of 2^-(24+extra), converted exactly to the 2^-40
    format used by Model.prepare. -/
def scaled (c : Domain) (xs : List Nat) : Array Nat :=
  (xs.map fun x => x * 2^(16-c.extra)).toArray

def row (c : Domain) (xs : List Nat) : Row := prepare (scaled c xs) c.tile

def legal (c : Domain) (xs : List Nat) (k : Nat) : Bool :=
  c.valid && xs.length == c.size && xs.sum == c.den && 0 < k && k < M &&
  xs.all (fun x => rn (x * 2^(56-c.extra)) == x * 2^(56-c.extra)) &&
  (row c xs).norm == S

def cut (c : Domain) (xs : List Nat) (j : Nat) : Nat :=
  ((xs.take j).sum + c.quantum - 1) / c.quantum

def owns (c : Domain) (xs : List Nat) (k i : Nat) : Bool :=
  i < xs.length && cut c xs i ≤ k && k < cut c xs (i+1)

/-- A variant that leaves the output at the final physical index when a
    selected block has no crossing. Ordinary draws use the same scan. -/
def rowEndChoice (c : Domain) (xs : List Nat) (k : Nat) : Nat :=
  let t := trace (row c xs) k
  if t.fallback then xs.length - 1 else t.id

def unsupported (c : Domain) (xs : List Nat) (k : Nat) : Bool :=
  legal c xs k && xs[rowEndChoice c xs k]? == some 0

theorem empty_interval (c : Domain) (xs : List Nat) (i : Nat)
    (h : cut c xs i = cut c xs (i+1)) : ∀ k, owns c xs k i = false := by
  intro k
  apply Bool.eq_false_iff.mpr
  intro yes
  simp only [owns, h, Bool.and_eq_true, decide_eq_true_eq] at yes
  exact (Nat.not_lt.mpr yes.1.2) yes.2

def gap (c : Domain) (xs : List Nat) (k i : Nat) : Nat :=
  max (cut c xs i - k) (k+1 - cut c xs (i+1))

/-- Existence of one coin returning the wrong token outside the budget. -/
def violates (c : Domain) (xs : List Nat) (k : Nat) : Bool :=
  legal c xs k &&
    let i := (trace (row c xs) k).id
    i < xs.length && c.budget < gap c xs k i

/-- An untrusted searcher proposes xs,k. The observed and expected IDs
    and the displacement are independently recomputed by the Lean kernel. -/
def claim (c : Domain) (xs : List Nat) (k out ref dist : Nat) : Bool :=
  violates c xs k && (trace (row c xs) k).id == out && owns c xs k ref &&
  !owns c xs k out && dist == gap c xs k out && out != ref

theorem witness {c : Domain} {xs : List Nat} {k out ref dist : Nat}
    (h : claim c xs k out ref dist = true) :
    ∃ p u, legal c p u = true ∧ owns c p u ref = true ∧
      (trace (row c p) u).id = out ∧ ¬ owns c p u out = true ∧
      gap c p u out = dist ∧ c.budget < dist := by
  simp only [claim, violates, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq,
    Bool.not_eq_true'] at h
  rcases h with ⟨⟨⟨⟨⟨⟨hl, _, hd⟩, ho⟩, hr⟩, hn⟩, hg⟩, _⟩
  rw [ho, ← hg] at hd
  exact ⟨xs, k, hl, hr, ho, by simp [hn], hg.symm, hd⟩

end SamplingSearch

namespace SamplingSearch

theorem ceil_le {q : Nat} (hq : 0 < q) (a k : Nat) :
    (a+q-1)/q ≤ k ↔ a ≤ k*q := by
  rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hq, Nat.succ_mul]
  omega

/-- Exact equivalence between the arithmetic budget test emitted by SMT
    and the minimum two-sided integer displacement on a half-open grid. -/
theorem gap_iff (c : Domain) (xs : List Nat) (k i : Nat) :
    c.budget < gap c xs k i ↔
      (k+c.budget)*c.quantum < (xs.take i).sum ∨
      (xs.take (i+1)).sum + c.budget*c.quantum ≤ k*c.quantum := by
  have hq : 0 < c.quantum := Nat.two_pow_pos _
  have above : c.budget < cut c xs i - k ↔
      (k+c.budget)*c.quantum < (xs.take i).sum := by
    rw [Nat.lt_sub_iff_add_lt', ← Nat.not_le, cut, ceil_le hq, Nat.not_le]
  have below : c.budget < k + 1 - cut c xs (i+1) ↔
      (xs.take (i+1)).sum + c.budget*c.quantum ≤ k*c.quantum := by
    rw [Nat.lt_sub_iff_add_lt', Nat.lt_succ_iff]
    by_cases h : c.budget ≤ k
    · rw [← Nat.le_sub_iff_add_le h, cut, ceil_le hq]
      have eq : (k-c.budget)*c.quantum + c.budget*c.quantum = k*c.quantum := by
        rw [← Nat.add_mul, Nat.sub_add_cancel h]
      omega
    · have smaller := Nat.mul_lt_mul_of_pos_right (Nat.lt_of_not_ge h) hq
      omega
  rw [← above, ← below]
  unfold gap
  omega

theorem exact_zero {c : Domain} {xs : List Nat} {k i : Nat}
    (h : owns c xs k i = true) : gap c xs k i = 0 := by
  simp only [owns, Bool.and_eq_true, decide_eq_true_eq] at h
  unfold gap
  omega

end SamplingSearch
