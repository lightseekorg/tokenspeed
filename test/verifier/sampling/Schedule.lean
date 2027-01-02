import Encode
import Observe

/-! Forward semantics and lowering of a tiled, nonnegative inverse CDF.
All units are 2^-bits. Only the coin multiplication adds 24 fractional bits.
The compiler and the executable interpreter share the specified grouping of
the additions. Their rounding, selection and contract tests are independent. -/

namespace Schedule
open SamplingSearch Model

structure Plan where
  size : Nat
  tile : Nat
  bits : Nat
  input : String
  cast : String
  reduce : String
  scan : String
  reduction : String
  «prefix» : String
  target : String
  fallback : String
  budget : Nat
  deriving Lean.FromJson, Lean.ToJson, Repr, Inhabited

structure Row where
  weights : List Nat
  k : Nat
  deriving Lean.FromJson, Lean.ToJson, Repr, Inhabited

def Plan.valid (p : Plan) : Bool :=
  0 < p.tile && p.tile ≤ p.size && 24 ≤ p.bits && p.bits ≤ 40 &&
  [p.input,p.cast,p.reduce,p.scan].all (["fp32","fp16","bf16"].contains ·) &&
  ["tree","linear"].contains p.reduction && ["tree","linear"].contains p.prefix &&
  ["unit","scaled"].contains p.target && ["last_positive","row_end"].contains p.fallback

def precision (fmt : String) : Nat :=
  if fmt == "fp32" then 24 else if fmt == "bf16" then 8 else 11

/-- No exponent overflow is possible in the normalized domain. Binary16 is
    the one format with subnormal spacing coarser than one input unit. -/
def quant (bits : Nat) (fmt : String) (x : Nat) : Nat :=
  let power := max (x.log2+1-precision fmt) (if fmt == "fp16" then bits-24 else 0)
  let d := 2^power
  Model.rounded x d * d

def legal (p : Plan) (r : Row) : Bool :=
  p.valid && r.weights.length == p.size && r.weights.sum == 2^p.bits &&
  0 < r.k && r.k < M && r.weights.all (fun x => quant p.bits p.input x == x)

/-- For a tree, prefix j reduces the first j+1 elements by adjacent pairs,
    carrying any unpaired tail to the next level. The final tile uses only
    the remaining elements, with no synthetic lanes. -/
def prefixes {m : Type → Type} [Monad m] {α : Type} [Inhabited α]
    (order : String) (add : α → α → m α) (xs : Array α) : m (Array α) := do
  let mut a := xs
  if order == "linear" then
    for i in [1:a.size] do
      a := a.set! i (← add a[i-1]! a[i]!)
  else
    for level in [:a.size.log2+1] do
      let half := 2^level
      for i in [:a.size] do
        if i / half % 2 == 1 then
          let lastLeft := i / half * half - 1
          a := a.set! i (← add a[lastLeft]! a[i]!)
  return a

structure Trace where
  observed : Nat
  reference : Nat
  gap : Nat
  fallback : Bool
  block : Nat
  total : Nat
  target : Nat
  status : String
  deriving Lean.ToJson, BEq, Inhabited, Repr

def planDomain (p : Plan) : Domain := ⟨p.size,p.tile,p.bits-24,p.budget⟩

/-- First-hit tests compare only the (possibly scaled) random point.
    A leaf includes the block index and whether its local scan missed. -/
inductive Decision where
  | emit (idx block : Nat) (missed : Bool)
  | test (threshold : Nat) (yes no : Decision)
  deriving Inhabited

def Decision.pick : Decision → Nat → Nat × Nat × Bool
  | .emit i b miss, _ => (i,b,miss)
  | .test t yes no, u => if u < t then yes.pick u else no.pick u

def decisions (p : Plan) (weights : List Nat) : Nat × Decision := Id.run do
  let red := quant p.bits p.reduce
  let scan := quant p.bits p.scan
  let xs := (weights.map (quant p.bits p.cast)).toArray
  let mut blocks := #[]
  let mut total := 0
  let mut lastBlock := 0
  for b in [:(p.size+p.tile-1)/p.tile] do
    let base := scan total
    let row := xs.extract (b*p.tile) ((b+1)*p.tile)
    let sums ← prefixes (m := Id) p.reduction (fun x y => red (x+y)) (row.map red)
    if sums.back! > 0 then lastBlock := b
    total := red (total+sums.back!)
    let localSums ← prefixes (m := Id) p.prefix (fun x y => scan (x+y)) (row.map scan)
    let mut last := p.size-1
    if p.fallback == "last_positive" then
      for i in [:row.size] do
        if row[i]! > 0 then last := b*p.tile+i
    let mut tree := Decision.emit last b true
    for n in [:row.size] do
      let i := row.size-1-n
      if row[i]! > 0 then
        tree := .test (scan (base+localSums[i]!)*M) (.emit (b*p.tile+i) b false) tree
    blocks := blocks.push (total*M,tree)
  return (total,blocks.toList.foldr (fun (cut,part) next =>
    Decision.test cut part next) blocks[lastBlock]!.2)

def drawTarget (p : Plan) (total k : Nat) :=
  if p.target == "scaled" then quant (p.bits+24) "fp32" (k*total)
  else k * 2^p.bits

def reference (xs : List Nat) (threshold : Nat) : Nat := Id.run do
  let mut ref := 0
  let mut sum := 0
  for w in xs do
    sum := sum+w
    if threshold < sum then break
    ref := ref+1
  return ref

def simulate (p : Plan) (r : Row) : Trace :=
  let plan := decisions p r.weights
  let u := drawTarget p plan.1 r.k
  let answer := plan.2.pick u
  let c := planDomain p
  let ref := reference r.weights (r.k*c.quantum)
  let dist := SamplingSearch.gap c r.weights r.k answer.1
  let status := if r.weights[answer.1]! == 0 then "NO_SUPPORT"
    else if dist > p.budget then "OVER" else if ref == answer.1 then "EXACT" else "WITHIN"
  ⟨answer.1,ref,dist,answer.2.2,answer.2.1,plan.1,u,status⟩

def violation (p : Plan) (r : Row) (out ref dist : Nat) : Bool :=
  legal p r &&
    let t := simulate p r
    t.observed == out && t.reference == ref && t.gap == dist &&
    SamplingSearch.owns (planDomain p) r.weights r.k ref &&
    (r.weights[out]? == some 0 || dist > p.budget)

end Schedule

namespace Schedule.Compiler
open SamplingSearch.SMT Model

def save (s : String) : Program String := do
  bindInt s!"v{(← get).size}" s

/-- Integer rounding, including the constant binary16 subnormal spacing. -/
def roundAt (bits limit : Nat) (fmt x : String) : String := Id.run do
  let normal := roundFor (precision fmt) limit x
  if fmt != "fp16" || bits == 24 then return normal
  let d := 2^(bits-24)
  let sub := s!"(* {d} (- (div (+ {x} {d/2}) {d}) (ite (= (mod {x} {2*d}) {d/2}) 1 0)))"
  return s!"(ite (< {x} {2^(bits-14)}) {sub} {normal})"

def convert (p : Plan) (src dst x : String) : Program String :=
  if src == dst || dst == "fp32" || x == "0" then pure x
  else save (roundAt p.bits (p.bits+2) dst x)

def plus (p : Plan) (fmt x y : String) : Program String := do
  if x == "0" then return y
  let a ← save s!"(+ {x} {y})"
  save (roundAt p.bits (p.bits+p.size.log2+3) fmt a)

/-- Split k into its 24 binary digits. Every multiplication left in this
    expression has one constant operand, keeping the search in QF_LIA. -/
def target (p : Plan) (total : String) : Program String := do
  if p.target == "unit" then return s!"(* {2^p.bits} k)"
  let z ← save (coinProduct total)
  save (roundAt (p.bits+24) (p.bits+24+p.size.log2+3) "fp32" z)

/-- Lower a computation description to a disjunction of contract failures.
    A tree scan's independently rounded prefixes need not be monotone, so
    candidate selection uses a first-hit fold, not adjacent differences. -/
def program (p : Plan) (timeout seed : Nat) : Program Unit := do
  emit "(set-logic QF_LIA)"
  emit s!"(set-option :timeout {timeout})"
  emit s!"(set-option :random-seed {seed})"
  emit "(set-option :produce-models true)"
  let _ ← variableOf "k"
  requireThat s!"(< 0 k {M})"
  let mut sums := #["0"]
  let mut xs := #[]
  for i in [:p.size] do
    let x ← variableOf s!"w{i}"
    requireThat s!"(<= 0 {x} {2^p.bits})"
    let exact := roundAt p.bits p.bits p.input x
    requireThat s!"(= {x} {exact})"
    sums := sums.push (← save s!"(+ {sums.back!} {x})")
    xs := xs.push (← convert p p.input p.cast x)
  requireThat s!"(= {sums.back!} {2^p.bits})"
  let mut ends := #["0"]
  let mut blk := "0"
  let count := (p.size+p.tile-1)/p.tile
  for b in [:count] do
    let tile := xs.extract (b*p.tile) ((b+1)*p.tile)
    let pieces ← tile.mapM (convert p p.cast p.reduce)
    let vs ← prefixes p.reduction (plus p p.reduce) pieces
    let mass := vs.back!
    ends := ends.push (← plus p p.reduce ends.back! mass)
    blk ← save s!"(ite (> {mass} 0) {b} {blk})"
  let u ← target p ends.back!
  for n in [:count] do
    let b := count-1-n
    blk ← save s!"(ite (> (* {M} {ends[b+1]!}) {u}) {b} {blk})"
  let mut out := toString (p.size-1)
  for b in [:count] do
    let tile := xs.extract (b*p.tile) ((b+1)*p.tile)
    let base ← convert p p.reduce p.scan ends[b]!
    let pieces ← tile.mapM (convert p p.cast p.scan)
    let vs ← prefixes p.prefix (plus p p.scan) pieces
    let mut found := toString (p.size-1)
    if p.fallback == "last_positive" then
      for i in [:tile.size] do
        found ← save s!"(ite (> {tile[i]!} 0) {b*p.tile+i} {found})"
    for n in [:tile.size] do
      let i := tile.size-1-n
      let v ← plus p p.scan base vs[i]!
      let hit := s!"(and (> {tile[i]!} 0) (> (* {M} {v}) {u}))"
      found ← save s!"(ite {hit} {b*p.tile+i} {found})"
    out ← save s!"(ite (= {blk} {b}) {found} {out})"
  let _ ← bindInt "out" out
  let q := 2^(p.bits-24)
  let slack := p.budget*q
  let fails := (List.range p.size).map fun i =>
    s!"(and (= out {i}) (or (= w{i} 0) (> {sums[i]!} (+ (* k {q}) {slack})) (<= (+ {sums[i+1]!} {slack}) (* k {q}))))"
  requireThat ("(or " ++ String.intercalate "\n " fails ++ ")")
  emit "(check-sat)"

def query (p : Plan) (timeout seed : Nat) : String :=
  String.intercalate "\n" ((program p timeout seed).run #[]).2.toList ++ "\n"

end Schedule.Compiler
