import Std

/-! Binary32 over nonnegative dyadics with round-to-nearest, ties-to-even.
    Units are 2^-80. The checker only admits inputs exactly representable at
    scale 2^-40 and a computed total of one. No subnormal is reachable. -/
namespace Model

def M : Nat := 16777216
def S : Nat := 2^80
def step : Nat := 2^56
def weightStep : Nat := 2^40

def rounded (a d : Nat) : Nat :=
  let q := a / d
  let r := a % d
  if 2*r > d || (2*r == d && q%2 == 1) then q+1 else q

/-- The absolute spacing of a positive 24-significand-bit value scaled by S. -/
def spacing (z : Nat) : Nat := 2 ^ (z.log2 - 23)

def rn (x : Nat) : Nat :=
  if x < 2^24 then x else
  let d := spacing x
  rounded x d * d

def reduceTree (xs : Array Nat) : Nat := Id.run do
  let mut a := xs
  for _ in [:xs.size.log2] do
    let mut b := Array.emptyWithCapacity (a.size/2)
    for i in [:a.size/2] do b := b.push (rn (a[2*i]! + a[2*i+1]!))
    a := b
  return a[0]!

structure Row where
  width : Nat
  raw : Array Nat
  masses : Array Nat
  norm : Nat

def prepare (w : Array Nat) (width : Nat) : Row := Id.run do
  let raw := w.map fun x => rn (x * weightStep)
  let mut masses := #[]
  let mut norm := 0
  for b in [:w.size/width] do
    let mass := reduceTree (raw.extract (b*width) ((b+1)*width))
    masses := masses.push mass
    norm := rn (norm + mass)
  return ⟨width, raw, masses, norm⟩

structure Trace where
  id : Nat
  block : Nat
  residual : Nat
  fallback : Bool
  lost : Bool
  covered : Bool
  deriving Repr

/-- Precondition checked by legal: a.norm = S. -/
def trace (a : Row) (k : Nat) : Trace := Id.run do
  let u := k*step
  let mut base := 0
  let mut b := 0
  for t in [:a.masses.size-1] do
    let next := rn (base + a.masses[t]!)
    if next > u then break
    b := t+1
    base := next
  let resid := rn (u-base)
  let covered := resid < a.masses[b]!
  let mut acc := 0
  let mut last := a.raw.size - 1
  let mut lost := false
  for i in [b*a.width:(b+1)*a.width] do
    let v := a.raw[i]!
    if v > 0 then last := i
    let next := rn (acc+v)
    if v > 0 && next == acc then lost := true
    acc := next
    if acc > resid then return ⟨i,b,resid,false,lost,decide covered⟩
  return ⟨last,b,resid,true,lost,decide covered⟩

end Model
