import Check

/-! Generate quantifier-free integer constraints for an ordered two-level draw.
    All weights and the random point are variables. No input template or
    preferred token is used. Arithmetic on paths not taken cannot select a word. -/
namespace SamplingSearch
open Model

namespace SMT

abbrev Program := StateM (Array String)

def emit (s : String) : Program Unit := modify (·.push s)

def requireThat (s : String) : Program Unit := emit s!"(assert {s})"

def variableOf (name : String) : Program String := do
  emit s!"(declare-const {name} Int)"
  return name

def bindInt (name value : String) : Program String := do
  let x ← variableOf name
  requireThat s!"(= {x} {value})"
  return x

/-- Fixed-point inputs are integer multiples of 2^-(24+extra).
    Above each binade boundary 2^(23+j) in these units, the spacing is 2^j.
    Add half the spacing before integer division, except at a midpoint
    where the lower significand is even. -/
def roundFor (precision maxLog : Nat) (x : String) : String := Id.run do
  let mut value := x
  for j in [1:maxLog+2-precision] do
    let d := 2^j
    let y := if j == 1 then
      s!"(ite (= (mod {x} 4) 1) (- {x} 1) (ite (= (mod {x} 4) 3) (+ {x} 1) {x}))"
    else
      s!"(* {d} (- (div (+ {x} {d/2}) {d}) (ite (= (mod {x} {2*d}) {d/2}) 1 0)))"
    value := s!"(ite (< {x} {2^(precision-1+j)}) {value} {y})"
  return value

def roundExpr (c : Domain) (x : String) : String := roundFor 24 (24+c.extra) x

def rounded (c : Domain) (x : String) : Program String := do
  let t ← bindInt s!"a{(← get).size}" x
  requireThat s!"(<= 0 {t} {2*c.den})"
  bindInt s!"r{(← get).size}" (roundExpr c t)

def add (c : Domain) (a b : String) : Program String :=
  if a == "0" then pure b else rounded c s!"(+ {a} {b})"

def reduce (c : Domain) (xs : Array String) : Program String := do
  let mut a := xs
  for _ in [:c.tile.log2] do
    let mut b := #[]
    for j in [:a.size/2] do
      b := b.push (← add c a[2*j]! a[2*j+1]!)
    a := b
  return a[0]!

def names (size : Nat) := "k" :: ((List.range size).map fun i => s!"w{i}")

/-- Multiply a symbolic integer by the 24-bit coin numerator. The bits
    select constant multiples, so the solver still sees linear arithmetic. -/
def coinProduct (value : String) : String :=
  let terms := (List.range 24).map fun i =>
    s!"(ite (= (mod (div k {2^i}) 2) 1) (* {2^i} {value}) 0)"
  "(+ " ++ String.intercalate " " terms ++ ")"

inductive Goal where
  | displacement
  | exactControl
  | rowEndSupport
  deriving BEq

def encode (c : Domain) (goal : Goal) (seed timeout : Nat) : Program Unit := do
  emit "(set-logic QF_LIA)"
  emit s!"(set-option :random-seed {seed})"
  emit s!"(set-option :timeout {timeout})"
  emit "(set-option :produce-models true)"
  let k ← variableOf "k"
  requireThat s!"(< 0 {k} {M})"
  let u ← bindInt "u" s!"(* {c.quantum} k)"
  let mut xs := #[]
  let mut sums := #["0"]
  for i in [:c.size] do
    let w ← variableOf s!"w{i}"
    requireThat s!"(<= 0 {w} {c.den})"
    for j in [1:c.extra+1] do
      requireThat s!"(=> (>= {w} {2^(23+j)}) (= (mod {w} {2^j}) 0))"
    xs := xs.push w
    let s ← bindInt s!"s{i+1}" s!"(+ {sums.back!} {w})"
    sums := sums.push s
  requireThat s!"(= {sums.back!} {c.den})"
  let mut base := "0"
  let mut violations := #[]
  let slack := c.budget*c.quantum
  for b in [:c.size/c.tile] do
    let first := b*c.tile
    let stop := first+c.tile
    let mass ← reduce c (xs.extract first stop)
    let threshold ← add c base mass
    requireThat s!"(<= {threshold} {c.den})"
    let active := s!"(and (<= {base} {u}) (< {u} {threshold}))"
    let residual ← if b == 0 then pure u else
      rounded c s!"(ite (<= {base} {u}) (- {u} {base}) 0)"
    let mut acc := "0"
    for i in [first:stop] do
      let next ← add c acc xs[i]!
      if goal != .rowEndSupport then
        let lo := sums[i]!
        let hi := sums[i+1]!
        let hit := if goal == .exactControl then s!"(and (<= {lo} {u}) (< {u} {hi}))" else
          -- With nonnegative weights, hi = end means that all later weights
          -- in the tile are zero. The last positive token owns a terminal gap.
          s!"(and {active} (> {xs[i]!} 0) (<= {acc} {residual}) " ++
          s!"(or (< {residual} {next}) (= {hi} {sums[stop]!})))"
        let outside := s!"(or (> {lo} (+ {u} {slack})) (<= (+ {hi} {slack}) {u}))"
        violations := violations.push s!"(and {hit} {outside})"
      acc := next
    if goal == .rowEndSupport then
      -- The local prefix is nondecreasing. A normal first crossing has
      -- positive weight. Only a miss can leave the row-end output unchanged.
      violations := violations.push s!"(and {active} (<= {acc} {residual}) (= {xs.back!} 0))"
    base := threshold
  requireThat s!"(= {base} {c.den})"
  requireThat ("(or " ++ String.intercalate "\n  " violations.toList ++ ")")
  emit "(check-sat)"

def program (c : Domain) (exact : Bool) (seed timeout : Nat) : Program Unit :=
  encode c (if exact then .exactControl else .displacement) seed timeout

def query (c : Domain) (exact : Bool) (seed timeout : Nat) : String :=
  String.intercalate "\n" ((program c exact seed timeout).run #[]).2.toList ++ "\n"

def supportQuery (c : Domain) : String :=
  String.intercalate "\n" ((encode c .rowEndSupport 0 20000).run #[]).2.toList ++ "\n"

end SMT
end SamplingSearch
