module

public import ExpInterval
public import Lean.Data.Json

@[expose] public section

/-! Learn a set of outcomes without knowing a token or a relation to look
for. Only the discovery histogram enters selection. The maximizing theorem
in theory/Sampling/Events.lean uses the same predicate. -/
namespace Events

def unit : Nat := 2^40
def scale : Nat := 10^9

def cell (d : Array Int) (i : Nat) : Int := (d[i]?).getD 0
def pick (d : Array Int) (i : Nat) : Bool := decide (0 < cell d i)

structure Histogram where
  kind : String
  counts : Array Nat
  units : Array Nat
  deriving Lean.FromJson, Lean.ToJson

structure Event where
  indices : List Nat
  low : Nat
  high : Nat
  deriving Lean.ToJson

def select (h : Histogram) : Option Event := do
  guard (h.counts.size > 0 && h.counts.size == h.units.size)
  let n := h.counts.toList.sum
  guard (n > 0)
  -- Pair tables use integer products of the two empirical margins. Cells
  -- unseen in discovery have nonpositive residuals and are pooled together.
  let mut weights := #[]
  if h.kind == "logits" then
    guard (h.units.contains 0 && h.units.all (· ≤ 64 * ExpInterval.unit))
    weights := h.units.map ExpInterval.bounds
  else
    guard (h.kind == "probs" || h.kind == "pairs")
    guard (h.units.toList.sum == if h.kind == "pairs" then n*n else unit)
    weights := h.units.map fun w => (w,w)
  let mut lo := 0
  let mut hi := 0
  for (a,b) in weights do
    lo := lo + a
    hi := hi + b
  guard (lo > 0)
  -- Use the midpoint weights for discovery only. Validation uses outward
  -- enclosures of the chosen event under the actual target law.
  let mut d := #[]
  for c in h.counts, (a,b) in weights do
    d := d.push (Int.ofNat (c*(lo+hi)) - Int.ofNat (n*(a+b)))
  guard (d.toList.sum == 0)
  let indices := (List.range d.size).filter (pick d)
  let mut a := 0
  let mut b := 0
  for i in indices do
    a := a + weights[i]!.1
    b := b + weights[i]!.2
  return ⟨indices, a*scale/(a+(hi-b)), ExpInterval.ceilDiv (b*scale) (b+(lo-a))⟩

structure Trial where
  samples : Nat
  hits : Nat
  paired : Bool
  swapped : Nat
  low : Nat
  high : Nat
  comparisons : Nat
  deriving Lean.FromJson, Lean.ToJson, Repr

/-- Two-sided Hoeffding test conditional on independent trials. The exponent
b makes 2*m*exp(-b) at most 1/100. A pair contrast has n/2 disjoint blocks
and range [-1,1]. No independence within a block is assumed for the bound. -/
def alert (t : Trial) : Option Bool := do
  let n := t.samples
  guard (0 < n && t.comparisons > 0 && t.hits ≤ n && t.swapped ≤ n)
  let b := (200*t.comparisons-1).log2 + 1
  if t.paired then
    guard (n%2 == 0 && t.low == 0 && t.high == 0)
    let delta := max (t.hits-t.swapped) (t.swapped-t.hits)
    return decide (delta*delta > 4*b*n)
  guard (t.swapped == 0 && t.low ≤ t.high && t.high ≤ scale)
  let delta := max (n*t.low-t.hits*scale) (t.hits*scale-n*t.high)
  return decide (2*delta*delta > b*n*scale*scale)

end Events
end
