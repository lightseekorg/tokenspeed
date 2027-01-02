import ReusableCDF

/-! A lower bound on total variation for ANY deterministic mapping of one
uniform 24-bit coin. This argument does not require an ordered inverse CDF.
An arbitrary map f is allowed; a sampler has range [0,163840). -/
namespace GridFloor
open ReusableCDF

def M : Nat := 2^24
def D : Nat := 2*M
def rare : Nat := 163838
def vocab : Nat := rare + 2

-- All three weights divided by D are binary fractions exactly storable in FP32.
def weight (i : Nat) := if i < rare then 1 else if i = rare then 2 else D - vocab

def total : Nat → Nat
  | 0 => 0
  | n+1 => total n + weight n

theorem rare_total (n : Nat) (hn : n ≤ rare) : total n = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [total, ih (by omega), weight, ite_eq_left (show n < rare from hn)]

theorem normalized : total vocab = D := by
  unfold vocab
  rw [total, total, rare_total rare (by omega)]
  decide

/-- Unit here is 1/D of probability. An output count is always an even
number of those units. TV distance is l1 f vocab / (2*D). -/
def l1 (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n+1 =>
    let p := weight n
    let q := 2 * hits f n M
    l1 f n + (p-q) + (q-p)

theorem unavoidable (f : Nat → Nat) : rare ≤ l1 f vocab := by
  have aux : ∀ n, n ≤ rare → n ≤ l1 f n := by
    intro n
    induction n with
    | zero => exact fun _ => Nat.zero_le _
    | succ n ih =>
      intro h
      have lower := ih (by omega)
      rw [l1, weight, ite_eq_left (show n < rare from h)]
      dsimp only
      omega
  have low := aux rare (Nat.le_refl _)
  unfold vocab
  rw [l1, l1]
  dsimp only
  omega

theorem no_tv_one_per_mille (f : Nat → Nat) :
    2*D < 1000 * l1 f vocab := by
  have h := unavoidable f
  unfold rare at h
  change 67108864 < 1000 * l1 f vocab
  omega
end GridFloor
