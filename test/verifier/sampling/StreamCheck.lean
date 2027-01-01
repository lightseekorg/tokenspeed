import ExpInterval
import Lean.Data.Json

/-! Frequency and collision checks for fixed logits -i/2^bits, ordered by
    rank. The measured counts are an input to the arithmetic certificate.
    Randomness and independence of different trials remain assumptions. -/
namespace StreamCheck
open ExpInterval

def grid : Nat := 2^24
def ppm : Nat := 10^6

structure Row where
  active : Nat
  bits : Nat
  topK : Nat
  topP : Nat
  minP : Nat
  joint : Bool
  kept : Nat
  samples : Nat
  first : Nat
  adjacent : Nat
  separated : Nat
  outside : Nat
  comparisons : Nat
  deriving Lean.FromJson, Lean.ToJson, Repr

structure Result where
  firstRange : Nat × Nat
  repeatRange : Nat × Nat
  firstFlag : Bool
  adjacentFlag : Bool
  separatedFlag : Bool
  outside : Nat
  deriving Lean.FromJson, Lean.ToJson, DecidableEq, Repr

/-- Fixed family error probability 1/100, correcting for every tested
    event. The integer exponent b gives 2 * comparisons * exp(-b) ≤ 1/100
    since e > 2. The returned Boolean compares the observed distance to
    sqrt(b / (2 n)), rounding the reference interval outwards. -/
def separated (n count comparisons : Nat) (interval : Nat × Nat) : Bool :=
  let b := (200*comparisons-1).log2 + 1
  let d := max (n*interval.1-count*ppm) (count*ppm-n*interval.2)
  decide (2*d*d > b*n*ppm*ppm)

/-- Certify the cutoff using its two neighbours. For r = exp(-1/2^bits),
    the mass of the first j ranks relative to the top K is (1-r^j)/(1-r^K).
    The repeat probability of two independent draws is the squared L2 norm
    of the retained law, (1-r)(1+r^kept)/((1+r)(1-r^kept)). -/
def check (x : Row) : Option Result := do
  guard (x.bits ≤ 24 && 0 < x.active && x.active ≤ grid && x.active ≤ 64*2^x.bits)
  guard (0 < x.kept && x.kept ≤ x.topK && x.topK ≤ x.active)
  guard (0 < x.topP && x.topP ≤ grid && x.minP ≤ grid)
  guard (0 < x.samples && 3 ≤ x.comparisons && x.outside ≤ 3*x.samples)
  guard ([x.first,x.adjacent,x.separated].all (· ≤ x.samples))
  let power := fun j => bounds (j * 2^(149-x.bits))
  -- Joint filtering uses the original row as the denominator, then
  -- intersects the nucleus with the Top-K candidates.
  let (kl,kh) := power (if x.joint then x.active else x.topK)
  let (bl,bh) := power (x.kept-1)
  let (ll,lh) := power x.kept
  guard ((scale-bl)*grid < x.topP*(scale-kh) && bl*grid ≥ x.minP*scale)
  guard (x.kept == x.topK || (scale-lh)*grid ≥ x.topP*(scale-kl) || lh*grid < x.minP*scale)
  let (rl,rh) := power 1
  guard (lh < scale && bh ≤ scale)
  let one := if x.kept == 1 then (ppm,ppm) else
    ((scale-rh)*ppm/(scale-ll),ceilDiv ((scale-rl)*ppm) (scale-lh))
  let both := if x.kept == 1 then (ppm,ppm) else
    ((scale-rh)*(scale+ll)*ppm/((scale+rh)*(scale-ll)),
    ceilDiv ((scale-rl)*(scale+lh)*ppm) ((scale+rl)*(scale-lh)))
  return ⟨one,both,separated x.samples x.first x.comparisons one,
    separated x.samples x.adjacent x.comparisons both,
    separated x.samples x.separated x.comparisons both,x.outside⟩

end StreamCheck
