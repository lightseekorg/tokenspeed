import Encode

/-! Bounded sensitivity checks. Each experiment changes one numerical choice.
    The reference and the variant share all operands and tie-breaking rules. -/
namespace Selection
open Model SamplingSearch

inductive Profile where
  | topK (n k : Nat)
  | topP (n : Nat)
  | minP (n m : Nat)
  | gumbel (ratio floorDen : Nat)
  | reject
  deriving Repr

def Profile.nvars : Profile → Nat
  | .topK n _ | .topP n | .minP n _ => n
  | .gumbel _ _ => 1
  | .reject => 2

def Profile.valid : Profile → Bool
  | .topK n k => 0 < k && k < n
  | .topP n => 1 < n
  | .minP n m => 1 < n && 0 < m && m ≤ M
  | .gumbel r d => 2 ≤ r && r ≤ 8 && 1 < d
  | .reject => true

/-- All inputs to this conversion are nonnegative normal dyadics or zero. -/
def castBF16 (x : Nat) : Nat :=
  if x < 256 then x else
  let s := 2 ^ (x.log2 - 7)
  rounded x s * s

def topK (xs : List Nat) (k : Nat) : List Bool :=
  let tagged := xs.zipIdx
  tagged.map fun (x,i) =>
    let earlier := tagged.filter fun (y,j) => y > x || (y == x && j < i)
    decide (earlier.length < k)

/-- Sorted normalized probabilities with denominator 2^25. The threshold
    k/2^24 is held fixed while prefix additions switch to binary32. -/
def topP (xs : List Nat) (k : Nat) (fp : Bool) : List Bool :=
  let add := fun (a x : Nat) => if fp then rn (a+x) else a+x
  let before := (xs.map (· * 2^55)).scanl add 0
  (xs.zip before).map fun (w,s) => w > 0 && s < k*step

def minP (xs : List Nat) (m : Nat) (fp : Bool) : List Bool :=
  let threshold := m * xs.headD 0 * 2^32
  let cutoff := if fp then rn threshold else threshold
  xs.map fun w => w > 0 && cutoff ≤ w*step

/-- For target weights [ratio,1], the second score wins iff u0 < u1^ratio.
    Equality belongs to token zero. clampDen=0 denotes the original coins. -/
def gumbel (ratio clampDen a b : Nat) : List Bool :=
  let d := max 1 clampDen
  let floor := if clampDen == 0 then 0 else M
  let second := decide (max (a*d) floor * (M*d)^(ratio-1) < (max (b*d) floor)^ratio)
  [!second,second]

def sorted (xs : List Nat) : Bool :=
  (xs.zip (xs.drop 1)).all (fun (a,b) => b ≤ a)

def legal (p : Profile) (k : Nat) (xs : List Nat) : Bool :=
  p.valid && xs.length == p.nvars &&
    match p with
    | .topK _ d => k == d && xs.sum == M
    | .topP _ => 0 < k && k < M && xs.sum == 2*M && sorted xs &&
        xs.all (fun x => rn (x * 2^55) == x * 2^55)
    | .minP _ m => k == m && xs.sum == M && sorted xs
    | .gumbel _ _ => 0 < k && k < M && 0 < xs.headD 0 && xs.headD 0 < M
    | .reject => 0 < k && k < M && 0 < xs[0]! && xs[0]! < xs[1]! && xs[1]! < M

def masks (p : Profile) (k : Nat) (xs : List Nat) : List Bool × List Bool :=
  match p with
  | .topK _ d => (topK xs d, topK (xs.map castBF16) d)
  | .topP _ => (topP xs k false, topP xs k true)
  | .minP _ m => (minP xs m false, minP xs m true)
  | .gumbel r d => (gumbel r 0 k (xs.headD 0), gumbel r d k (xs.headD 0))
  | .reject =>
    let prod := k * xs[1]! * 2^32
    let cutoff := xs[0]! * step
    let a := decide (prod < cutoff)
    let b := decide (rn prod < cutoff)
    ([a,!a],[b,!b])

def differs (p : Profile) (k : Nat) (xs : List Nat) : Bool :=
  legal p k xs && (masks p k xs).1 != (masks p k xs).2

namespace Constraints
open SamplingSearch.SMT

def countBefore (xs : Array String) (i k : Nat) : String :=
  let terms := (List.range xs.size).filterMap fun j =>
    if i == j then none else
      let cmp := if j < i then ">=" else ">"
      some s!"(ite ({cmp} {xs[j]!} {xs[i]!}) 1 0)"
  s!"(< (+ {String.intercalate " " terms}) {k})"

def pow (s : String) (n : Nat) : String :=
  "(* " ++ String.intercalate " " (List.replicate n s) ++ ")"

def generate (p : Profile) (timeout seed : Nat) : Program Unit := do
  let isNoise := match p with | .gumbel .. => true | _ => false
  emit (if isNoise then "(set-logic QF_NIA)" else "(set-logic QF_LIA)")
  emit s!"(set-option :timeout {timeout})"
  emit s!"(set-option :random-seed {seed})"
  emit "(set-option :produce-models true)"
  let _ ← variableOf "k"
  let mut xs := #[]
  for i in [:p.nvars] do xs := xs.push (← variableOf s!"w{i}")
  let mut different := #[]
  if !isNoise && !(match p with | .reject => true | _ => false) then
    let denom := match p with | .topP .. => 2*M | _ => M
    requireThat s!"(= (+ {String.intercalate " " xs.toList}) {denom})"
    for i in [:xs.size] do
      requireThat s!"(<= 0 {xs[i]!} {denom})"
      if i > 0 && (match p with | .topK .. => false | _ => true) then
        requireThat s!"(<= {xs[i]!} {xs[i-1]!})"
  match p with
  | .topK _ k =>
    requireThat s!"(= k {k})"
    let mut ys := #[]
    for i in [:xs.size] do
      ys := ys.push (← bindInt s!"y{i}" (roundFor 8 24 xs[i]!))
    for i in [:xs.size] do
      different := different.push s!"(xor {countBefore xs i k} {countBefore ys i k})"
  | .topP _ =>
    requireThat s!"(< 0 k {M})"
    let c : Domain := ⟨xs.size,1,1,0⟩
    let mut s := "0"
    let mut a := "0"
    for i in [:xs.size] do
      let w := xs[i]!
      requireThat s!"(=> (>= {w} {M}) (= (mod {w} 2) 0))"
      different := different.push s!"(and (> {w} 0) (xor (< {s} (* 2 k)) (< {a} (* 2 k))))"
      s ← bindInt s!"s{i}" s!"(+ {s} {w})"
      a ← add c a w
  | .minP _ m =>
    requireThat s!"(= k {m})"
    let prod ← bindInt "prod" s!"(* {m} w0)"
    let roundedProd ← bindInt "roundedProd" (roundFor 24 48 prod)
    for w in xs do
      different := different.push s!"(and (> {w} 0) (xor (>= (* {M} {w}) {prod}) (>= (* {M} {w}) {roundedProd})))"
  | .gumbel r den =>
    requireThat s!"(< 0 k {M})"
    requireThat s!"(< 0 w0 {M})"
    let a ← bindInt "a" s!"(ite (< (* k {den}) {M}) {M} (* k {den}))"
    let b ← bindInt "b" s!"(ite (< (* w0 {den}) {M}) {M} (* w0 {den}))"
    different := #[s!"(xor (< (* k {M^(r-1)}) {pow "w0" r}) (< (* {a} {(M*den)^(r-1)}) {pow b r}))"]
  | .reject =>
    requireThat s!"(< 0 k {M})"
    requireThat s!"(< 0 w0 w1 {M})"
    let _ ← bindInt "prod" (coinProduct "w1")
    -- The cutoff w0/M is exactly representable. Only a product below it
    -- can flip the strict comparison. For 2^i < w0 ≤ 2^(i+1), half the
    -- spacing immediately below w0*M is 2^i, including powers of two.
    emit s!"(define-fun delta () Int (- (* {M} w0) prod))"
    requireThat "(> delta 0)"
    for j in [:24] do
      let h := 2^(23-j)
      let tie := s!"(and (= delta {h}) (= 0 (mod (* {M} w0) {4*h})))"
      different := different.push s!"(and (> w0 {h}) (<= w0 {2*h}) (or (< delta {h}) {tie}))"
  requireThat ("(or " ++ String.intercalate "\n " different.toList ++ ")")
  emit "(check-sat)"

def query (p : Profile) (timeout seed : Nat) : String :=
  String.intercalate "\n" ((generate p timeout seed).run #[]).2.toList ++ "\n"

end Constraints
end Selection
