import Check
import Lean.Data.Json

/-! Check device observations without assuming a device implements the model.
    Each row is encoded by runs of (length, weight in units of 2^-40).
    A separate input file binds every draw to the original question. -/
namespace Observation
open Model

abbrev Runs := List (Nat × Nat)

def prefixAt : Runs → Nat → Nat
  | [], _ => 0
  | (n,w)::rs, i => min n i * w + prefixAt rs (i-n)

def boundary (runs : Runs) (i : Nat) : Nat :=
  (prefixAt runs i + 65535) / 65536

/-- The strict inverse-CDF reference, skipping entire constant runs. -/
def locate : Runs → Nat → Nat
  | [], _ => 0
  | (n,w)::rs, t =>
    if t < n*w then t/w else n + locate rs (t-n*w)

def parse (s : String) : IO Nat := do
  let some n := s.toNat? | throw (IO.userError "expected a nonnegative integer")
  return n

def readRuns (weights : String) (width : Nat) : IO Runs := do
  let runs ← (weights.splitOn ",").mapM fun part => do
    let [n,w] := part.splitOn ":" | throw (IO.userError "expected length:numerator")
    return (← parse n, ← parse w)
  unless width > 0 && runs.all (fun r => r.1 > 0 && rn (r.2*weightStep) == r.2*weightStep) &&
    (runs.map Prod.fst).sum == width && prefixAt runs width == 2^40 do
    throw (IO.userError "invalid shape, normalization or FP32 representation")
  return runs

def check (inputs observed : String) (budget : Option Nat) : IO UInt32 := do
  let src ← IO.FS.Handle.mk inputs .read
  let raw ← IO.FS.Handle.mk observed .read
  let mut failures := 0
  let mut checked := 0
  repeat
    let s ← src.getLine
    if s.isEmpty then break
    let s := s.trimAsciiEnd.toString
    let [key, "prob", size, weights, coins] := s.splitOn "\t"
      | throw (IO.userError "expected five TSV fields for a probability row")
    let width ← parse size
    let runs ← readRuns weights width
    let line := (← raw.getLine).trimAsciiEnd.toString
    let fields := line.splitOn "\t"
    unless fields.length == 6 && String.intercalate "\t" (fields.take 5) == s do
      throw (IO.userError s!"missing or altered question: {key}")
    let ks ← (coins.splitOn ",").mapM parse
    let ids := fields[5]!.splitOn ","
    unless ks.length == ids.length do throw (IO.userError s!"incomplete answers: {key}")
    for k in ks, rawId in ids do
      unless 0 < k && k < M do throw (IO.userError "coin outside the supported grid")
      let some token := rawId.toInt? | throw (IO.userError "invalid token encoding")
      let i := token.toNat
      let ref := locate runs (k*65536)
      unless ref < width && boundary runs ref ≤ k && k < boundary runs (ref+1) do
        throw (IO.userError "inconsistent reference")
      let d := max (boundary runs i - k) (k+1 - boundary runs (i+1))
      let status := if token < 0 || i ≥ width then "INVALID"
        else if prefixAt runs i == prefixAt runs (i+1) then "NO_SUPPORT"
        else if budget.isNone then (if i == ref then "EXACT" else "DEVIATION")
        else if d > budget.getD 0 then "OVER"
        else if i == ref then "EXACT" else "WITHIN"
      if !["EXACT","WITHIN","DEVIATION"].contains status then failures := failures + 1
      checked := checked + 1
      IO.println <| Lean.Json.compress <| Lean.Json.mkObj [
        ("row", .str key), ("k", Lean.toJson k), ("observed", Lean.toJson token),
        ("reference", Lean.toJson ref), ("status", .str status), ("gap", Lean.toJson d)]
  unless checked > 0 && (← raw.getLine).isEmpty do throw (IO.userError "empty or extra rows")
  IO.eprintln s!"checked={checked} outside_contract={failures}"
  return if failures == 0 then 0 else 2

end Observation
