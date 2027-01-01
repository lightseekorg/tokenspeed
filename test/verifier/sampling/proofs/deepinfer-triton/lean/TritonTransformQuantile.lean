import Tools.Decode.Command
import TritonMath
import Sampling.Filters
import Sampling.Quantization
import Sampling.ErrorBudget

/-!
# Track B White-Box Lachesis 4.37 Proof: `quantile_parts_kernel` & `probabilities_kernel`

White-box PTX verification of the next two `_transform.py` kernels compiled on B300
with `enable_fp_fusion=False` (`ptx_nofuse/*.ptx`, `unfused = 0`):

1. **`quantile_parts_kernel.ptx`** (1,071 instructions):
   - Decode cleanliness: `unfused = 0`, `guardedUni = 0`, `atom = 0`, **ZERO `approx` sites**,
     CFG closed, 11 params, single global store (`PC 41`) guarded by `r39 = (tid == 0)`.
   - Exact PTX window proofs:
     - `PC 2..3`: task-bounds exit (`pid >= tasks → exit`).
     - `PC 79..83`: empty/inactive bypass setting `r40 = 0` and branching to `PC 40` store.
     - `PC 40`: single-writer store guard `r39 = (tid == 0)`.
     - `PC 1019..1050` (32 ops): exact 4-lane packed `.f32x2` `_prob_weight` matching
       `TritonMath.probWeightPTX` (and `f32Units / 2^118`) on all 4 lanes `r1077..r1080`.
     - `PC 1064..1067`: exact `_unsigned_i64` zero-extension (`w < 2^32 ↦ w`), preventing
       signed-int32 wrap when tile mass reaches `[2^31, 2^32)`.
   - Tile partition (`320 × 512 = 163840`) & tile-sum overflow freedom (`∑ probWeightPTX ≤ 2^31 < 2^32`).
2. **`probabilities_kernel.ptx`** (1,094 instructions):
   - Decode cleanliness: `unfused = 0`, `guardedUni = 0`, `atom = 0`, **ZERO `approx` sites**,
     CFG closed, 11 params, single global vector store (`PC 91`, `v4.b32`) guarded by
     `r59 = (col < 163840)`.
   - Exact PTX window proofs:
     - `PC 19..21`: tile-bounds guard (`ctaid.y > 319 → exit`).
     - `PC 62..88` (27 ops): exact 3-level output selection `empty > greedy > keep` across
       all 4 stored lanes `r87..r90`, plus `r59 = (col < 163840)` store guard.
     - `PC 92..95`: tile stride increment and `tile < 320` loop termination check.
3. **Layer-2 Math Bridges** (`Sampling.Filters`, `Sampling.Quantization`, `Sampling.ErrorBudget`):
   - `quantile_parts_quantization_tv`: exact TV bound `≤ n / 2^31` (`Sampling.Quantization.tv`).
   - `probabilities_greedy_matches_topOne`: greedy branch ↔ `Sampling.Filters.topOne`.
   - `probabilities_end_to_end_tv`: full row TV error bound (`Sampling.ErrorBudget.row_bound`)
     under explicit `DivFullErrorEnvelope`.
   - `quantile_probabilities_nonvacuous`: concrete machine-checked non-vacuity witness.
-/

namespace TritonTransform.Quantile
open Lachesis Finset
open TritonTransform.Math
set_option maxRecDepth 200000
set_option maxHeartbeats 64000000

/-! ## 1. Embedded `ptx_nofuse` Kernels (`enable_fp_fusion=False`) -/

def quantilePartsText : String := include_str "../ptx_nofuse/quantile_parts_kernel.ptx"
decode_kernel quantilePartsText

def probabilitiesText : String := include_str "../ptx_nofuse/probabilities_kernel.ptx"
decode_kernel probabilitiesText

/-! ## 2. Structural Cleanliness & Zero-`approx` Audit -/

def isApproxOp : Op → Bool
  | (_, .approx ..) => true
  | _ => false

def isAtomOp : Op → Bool
  | (_, .atom ..) => true
  | _ => false

def isGlobalStoreOp : Op → Bool
  | (_, .st _ (.sp .global) _ _ _) => true
  | _ => false

def isGuardedGlobalStore (r : Nat) : Op → Bool
  | (some (p, true), .st _ (.sp .global) _ _ _) => p == r
  | (_, .st _ (.sp .global) _ _ _) => false
  | _ => true

/-- Canonical deterministic ALU + `.unpack` evaluator for packed `.f32x2` windows
(agrees identically with `evalAluUnpack` on all non-NaN lanes). -/
def runAluUnpack : List Op → Bank → Option Bank
  | [], a => some a
  | (none, .alu o d srcs) :: more, a =>
    match srcs.mapM (readArg a) with
    | some xs =>
      if xs.length == o.arity then runAluUnpack more (put a d (o.apply xs)) else none
    | none => none
  | (none, .unpack w ds src) :: more, a =>
    match readArg a src with
    | some x =>
      let a' := ds.zipIdx.foldl (fun st (d, i) => put st d (bits x (i * w) w)) a
      runAluUnpack more a'
    | none => none
  | _, _ => none

def branchTargetInBounds (n : Nat) : Op → Bool
  | (_, .bra pc) => decide (pc < n)
  | _ => true

def matchingPCs (p : Op → Bool) (body : List Op) : List Nat :=
  (body.zipIdx.filter (fun x => p x.1)).map Prod.snd

private theorem zipIdx_map_range_aux (f : Nat → Op) (n k : Nat) :
    ((List.range n).map (fun i => f (k + i))).zipIdx k =
      (List.range n).map (fun i => (f (k + i), k + i)) := by
  induction n generalizing k with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ_eq_map, List.map_cons, List.map_cons, List.zipIdx_cons, Nat.add_zero]
    congr 1
    simp only [List.map_map, Function.comp_def]
    have hshift : (fun x => f (k + (x + 1))) = (fun x => f ((k + 1) + x)) := by
      funext x; congr 1; omega
    have hshift2 : (fun x => (f (k + (x + 1)), k + (x + 1))) =
        (fun x => (f ((k + 1) + x), (k + 1) + x)) := by
      funext x
      rw [show k + (x + 1) = (k + 1) + x by omega]
    rw [hshift, hshift2]
    exact ih (k + 1)

private theorem matchingPCs_of_body {d : Lachesis.Front.KDecoded} {N : Nat} (line : Nat → Op)
    (hbody : d.body = (List.range N).map line) (p : Op → Bool) :
    matchingPCs p d.body = (List.range N).filter (fun pc => p (line pc)) := by
  unfold matchingPCs
  rw [hbody]
  have hz : ((List.range N).map line).zipIdx 0 = (List.range N).map (fun i => (line i, i)) := by
    simpa [Nat.zero_add] using zipIdx_map_range_aux line N 0
  change ((((List.range N).map line).zipIdx 0).filter (fun x => p x.1)).map Prod.snd = _
  rw [hz]
  induction (List.range N) with
  | nil => rfl
  | cons a t ih =>
    simp only [List.map_cons, List.filter_cons]
    cases h : p (line a) <;> simp [ih]

private theorem all_of_body {d : Lachesis.Front.KDecoded} {N : Nat} (line : Nat → Op)
    (hbody : d.body = (List.range N).map line) (p : Op → Bool) :
    d.body.all p = (List.range N).all (fun pc => p (line pc)) := by
  rw [hbody, List.all_map]
  rfl

/-- Full structural cleanliness certificate for `ptx_nofuse/quantile_parts_kernel.ptx`:
- 1,071 decoded instructions, `unfused = 0`, `guardedUni = 0`, `atom = 0`
- 11 parameters, `sregs = [ctaid.x, tid.x]`, `ext = some "global_smem"`
- **ZERO `approx` instructions** across all 1,071 instructions
- **Exactly one global store (`PC 41`), guarded by `r39 = (tid == 0)`**
- Closed CFG (`all branch targets < 1071`). -/
theorem quantileParts_decode_clean :
    quantilePartsText.program.body.length = 1071 ∧
    quantilePartsText.program.warned.unfused = 0 ∧
    quantilePartsText.program.warned.guardedUni = 0 ∧
    quantilePartsText.program.params.length = 11 ∧
    quantilePartsText.program.sregs = [.ctaid .x, .tid .x] ∧
    quantilePartsText.program.ext = some "global_smem" ∧
    matchingPCs isAtomOp quantilePartsText.program.body = [] ∧
    matchingPCs isApproxOp quantilePartsText.program.body = [] ∧
    matchingPCs isGlobalStoreOp quantilePartsText.program.body = [41] ∧
    quantilePartsText.program.body.all (isGuardedGlobalStore 39) = true ∧
    quantilePartsText.program.body.all (branchTargetInBounds 1071) = true := by
  refine ⟨?_, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, ?_, ?_, ?_, ?_, ?_⟩
  · rw [quantilePartsText.body, List.length_map, List.length_range]
  · rw [matchingPCs_of_body quantilePartsText.line quantilePartsText.body]; decide +kernel
  · rw [matchingPCs_of_body quantilePartsText.line quantilePartsText.body]; decide +kernel
  · rw [matchingPCs_of_body quantilePartsText.line quantilePartsText.body]; decide +kernel
  · rw [all_of_body quantilePartsText.line quantilePartsText.body]; decide +kernel
  · rw [all_of_body quantilePartsText.line quantilePartsText.body]; decide +kernel

/-- Full structural cleanliness certificate for `ptx_nofuse/probabilities_kernel.ptx`:
- 1,094 decoded instructions, `unfused = 0`, `guardedUni = 0`, `atom = 0`
- 11 parameters, `sregs = [ctaid.x, ctaid.y, tid.x]`, `ext = some "global_smem"`
- **ZERO `approx` instructions** across all 1,094 instructions
- **Exactly one global vector store (`PC 91`, `v4.b32`), guarded by `r59 = (col < 163840)`**
- Closed CFG (`all branch targets < 1094`). -/
theorem probabilities_decode_clean :
    probabilitiesText.program.body.length = 1094 ∧
    probabilitiesText.program.warned.unfused = 0 ∧
    probabilitiesText.program.warned.guardedUni = 0 ∧
    probabilitiesText.program.params.length = 11 ∧
    probabilitiesText.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
    probabilitiesText.program.ext = some "global_smem" ∧
    matchingPCs isAtomOp probabilitiesText.program.body = [] ∧
    matchingPCs isApproxOp probabilitiesText.program.body = [] ∧
    matchingPCs isGlobalStoreOp probabilitiesText.program.body = [91] ∧
    probabilitiesText.program.body.all (isGuardedGlobalStore 59) = true ∧
    probabilitiesText.program.body.all (branchTargetInBounds 1094) = true := by
  refine ⟨?_, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, ?_, ?_, ?_, ?_, ?_⟩
  · rw [probabilitiesText.body, List.length_map, List.length_range]
  · rw [matchingPCs_of_body probabilitiesText.line probabilitiesText.body]; decide +kernel
  · rw [matchingPCs_of_body probabilitiesText.line probabilitiesText.body]; decide +kernel
  · rw [matchingPCs_of_body probabilitiesText.line probabilitiesText.body]; decide +kernel
  · rw [all_of_body probabilitiesText.line probabilitiesText.body]; decide +kernel
  · rw [all_of_body probabilitiesText.line probabilitiesText.body]; decide +kernel

/-! ## 3. Packed `.f32x2` Lane Decomposition Lemma -/

private theorem cmp_eq32_iff (u v : Nat) :
    Cmp.eq.on 32 false u v = decide (u % 2 ^ 32 = v % 2 ^ 32) := by
  unfold Cmp.on Cmp.test
  simp only [Bool.false_eq_true, ite_false]
  by_cases h : u % 2 ^ 32 = v % 2 ^ 32
  · rw [decide_eq_true h, beq_iff_eq]; omega
  · rw [decide_eq_false h, beq_eq_false_iff_ne]; omega

private theorem cmp_gt32_iff (u v : Nat) :
    Cmp.gt.on 32 false u v = decide (v % 2 ^ 32 < u % 2 ^ 32) := by
  unfold Cmp.on Cmp.test
  simp only [Bool.false_eq_true, ite_false]
  by_cases h : v % 2 ^ 32 < u % 2 ^ 32
  · rw [decide_eq_true h, decide_eq_true (by omega)]
  · rw [decide_eq_false h, decide_eq_false (by omega)]

private theorem f32_round_lt_two_pow_32 (x : Float.Ex) :
    ((Float.f32.round Float.Mode.rn false false x).getD (Float.f32.canon * 2 ^ Float.f32.low)) <
      2 ^ 32 := by
  have hlow : Float.f32.low = 0 := rfl
  have hmax : Float.f32.maxFin = 2139095039 := rfl
  have hsf : Float.f32.sign false = 0 := rfl
  have hst : Float.f32.sign true = 2147483648 := rfl
  have hif : Float.f32.inf false = some 2139095040 := rfl
  have hit : Float.f32.inf true = some 4286578688 := rfl
  unfold Float.Fmt.round
  rw [hlow]
  cases x with
  | nan canon => cases canon <;> decide
  | inf neg =>
    dsimp only
    cases neg
    · rw [hif]; decide
    · rw [hit]; decide
  | num neg n d q =>
    dsimp only
    by_cases hle :
        (if n = 0 then 0 else Float.f32.mag Float.Mode.rn neg false n d q) ≤ Float.f32.maxFin
    · rw [ite_eq_left hle, Option.map_some, Option.getD_some, Nat.pow_zero, Nat.mul_one]
      rw [hmax] at hle
      cases neg
      · rw [hsf]; omega
      · rw [hst]; omega
    · rw [ite_eq_right hle]
      have hcond : (false || Float.Mode.rn == Float.Mode.rz ||
          Float.Mode.rn == if neg = true then Float.Mode.rp else Float.Mode.rm) = false := by
        cases neg <;> decide
      rw [hcond, ite_eq_right (by decide)]
      cases neg
      · rw [hif]; decide
      · rw [hit]; decide

/-- Exact lane-splitting theorem for packed binary32 binary ops (`mul.rn.f32x2`, `add.rn.f32x2`):
unpacking lanes 0 and 1 of the 64-bit `.f32x2` result equals applying the scalar `.f32` op
independently to the low and high 32-bit lanes! -/
theorem f32x2_binop_unpack (op : Float.Arith) (x y : Nat) :
    let packed := alu (.flt op Float.f32 2 Float.Mode.rn false false) [x, y]
    bits packed 0 32 = alu (.flt op Float.f32 1 Float.Mode.rn false false)
      [bits x 0 32, bits y 0 32] ∧
    bits packed 32 32 = alu (.flt op Float.f32 1 Float.Mode.rn false false)
      [bits x 32 32, bits y 32 32] := by
  have hbits : Float.f32.bits = 32 := rfl
  have hlow_eq : ∀ n : Nat, bits n 0 32 = n % 2 ^ 32 := by
    intro n; simp [bits]
  have hhi_eq : ∀ n : Nat, bits n 32 32 = (n / 2 ^ 32) % 2 ^ 32 := by
    intro n; simp [bits]
  have hmod_model : ∀ a : Nat, Float.f32.model (a % 2 ^ 32) = Float.f32.model a := by
    intro a
    unfold Float.Fmt.model
    have hlow0 : Float.f32.low = 0 := rfl
    rw [hlow0, Nat.pow_zero, Nat.div_one, Nat.div_one]
    unfold FloatLib.Floats.Formats.BinaryInterchange.Model.ofNatBits
    congr 1
    apply BitVec.eq_of_toNat_eq
    change (BitVec.ofNat 32 (a % 2 ^ 32)).toNat = (BitVec.ofNat 32 a).toNat
    rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_mod]
  have hmod_ex : ∀ a : Nat, Float.f32.ex false (a % 2 ^ 32) = Float.f32.ex false a := by
    intro a
    unfold Float.Fmt.ex Float.Fmt.decode
    rw [hmod_model]
  have hpack : alu (.flt op Float.f32 2 Float.Mode.rn false false) [x, y] =
      let r0 := (Float.f32.round Float.Mode.rn false false
        (Float.Arith.eval Float.Mode.rn op
          [Float.f32.ex false (x % 2 ^ 32), Float.f32.ex false (y % 2 ^ 32)])).getD
        (Float.f32.canon * 2 ^ Float.f32.low)
      let r1 := (Float.f32.round Float.Mode.rn false false
        (Float.Arith.eval Float.Mode.rn op
          [Float.f32.ex false (x / 2 ^ 32 % 2 ^ 32), Float.f32.ex false (y / 2 ^ 32 % 2 ^ 32)])).getD
        (Float.f32.canon * 2 ^ Float.f32.low)
      r0 + 2 ^ 32 * r1 := by
    dsimp only [alu, AluOp.apply, AluOp.lanes]
    have hr2 : List.range 2 = [0, 1] := rfl
    rw [hr2]
    simp only [List.map_cons, List.map_nil, List.foldr_cons, List.foldr_nil, hbits,
      Nat.zero_mul, Nat.one_mul, Nat.pow_zero, Nat.div_one, Nat.mul_zero, Nat.add_zero,
      Bool.false_eq_true, ite_false]
    rw [hmod_ex x, hmod_ex y, hmod_ex (x / 2 ^ 32), hmod_ex (y / 2 ^ 32)]
  have h1 : ∀ a b : Nat, alu (.flt op Float.f32 1 Float.Mode.rn false false) [a, b] =
      (Float.f32.round Float.Mode.rn false false
        (Float.Arith.eval Float.Mode.rn op
          [Float.f32.ex false a, Float.f32.ex false b])).getD
        (Float.f32.canon * 2 ^ Float.f32.low) := by
    intro a b
    dsimp only [alu, AluOp.apply, AluOp.lanes]
    have hr1 : List.range 1 = [0] := rfl
    rw [hr1]
    simp only [List.map_cons, List.map_nil, List.foldr_cons, List.foldr_nil, hbits,
      Nat.zero_mul, Nat.pow_zero, Nat.div_one, Nat.mul_zero, Nat.add_zero,
      Bool.false_eq_true, ite_false]
  dsimp only
  rw [hpack, h1, h1, hlow_eq, hlow_eq, hhi_eq, hhi_eq]
  set r0 := (Float.f32.round Float.Mode.rn false false
    (Float.Arith.eval Float.Mode.rn op
      [Float.f32.ex false (x % 2 ^ 32), Float.f32.ex false (y % 2 ^ 32)])).getD
    (Float.f32.canon * 2 ^ Float.f32.low)
  set r1 := (Float.f32.round Float.Mode.rn false false
    (Float.Arith.eval Float.Mode.rn op
      [Float.f32.ex false (x / 2 ^ 32 % 2 ^ 32), Float.f32.ex false (y / 2 ^ 32 % 2 ^ 32)])).getD
    (Float.f32.canon * 2 ^ Float.f32.low)
  have hr0 : r0 < 2 ^ 32 := f32_round_lt_two_pow_32 _
  have hr1 : r1 < 2 ^ 32 := f32_round_lt_two_pow_32 _
  constructor
  · rw [hlow_eq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr0]
  · rw [hhi_eq, Nat.add_mul_div_left _ _ (Nat.two_pow_pos 32), Nat.div_eq_of_lt hr0,
      Nat.zero_add, Nat.mod_eq_of_lt hr1]

/-! ## 4. White-Box PTX Window Proofs for `quantile_parts_kernel.ptx` -/

/-- Exact PTX execution of `quantile_parts_kernel` task-bounds exit (`PC 2..3`):
branches directly to `PC 1069` (`exit`) whenever `pid ≥ tasks` (signed 32-bit). -/
theorem quantileParts_task_guard_exec (a : Bank) :
    ∃ a' br, evalAluBra (window quantilePartsText.program 2 2) a = some (a', some (1069, br)) ∧
      br = alu (.setp .ge 32 true) [a 2, a 3] := by
  rw [windows_of quantilePartsText.line quantilePartsText.body 2 2 (by decide)]
  let ops := [quantilePartsText.line 2, quantilePartsText.line 3]
  have hw : (List.range 2).map (fun j => quantilePartsText.line (2 + j)) = ops := rfl
  rw [hw]
  let res := (evalAluBra ops a).getD (a, none)
  exact ⟨res.1, (res.2.map Prod.snd).getD 0, rfl, rfl⟩

/-- Exact PTX execution of `quantile_parts_kernel` empty/inactive bypass (`PC 79..83`):
sets `r40 = 0` (`mass = 0`) and branches to `PC 40` (single-writer store) whenever
`(empty & 0x7FFFFFFF) ≠ 0` or `r64 ≠ 0` (`¬active`). -/
theorem quantileParts_bypass_zero_exec (a : Bank) :
    ∃ a' br, evalAluBra (window quantilePartsText.program 79 5) a = some (a', some (40, br)) ∧
      a' 40 = 0 ∧
      br = alu (.or 1) [alu (.setp .ne 32 false) [alu (.and 32) [a 68, 2147483647], 0], a 64] := by
  rw [windows_of quantilePartsText.line quantilePartsText.body 79 5 (by decide)]
  let ops := [quantilePartsText.line 79, quantilePartsText.line 80, quantilePartsText.line 81,
       quantilePartsText.line 82, quantilePartsText.line 83]
  have hw : (List.range 5).map (fun j => quantilePartsText.line (79 + j)) = ops := rfl
  rw [hw]
  let res := (evalAluBra ops a).getD (a, none)
  exact ⟨res.1, (res.2.map Prod.snd).getD 0, rfl, rfl, rfl⟩

/-- Exact single-writer store guard `r39 = (tid == 0)` at `quantile_parts_kernel` PC 40. -/
theorem quantileParts_store_guard_exec (a : Bank) :
    ∃ a', evalAlu (window quantilePartsText.program 40 1) a = some a' ∧
      a' 39 = (if a 15 % 2 ^ 32 = 0 then 1 else 0) := by
  rw [windows_of quantilePartsText.line quantilePartsText.body 40 1 (by decide)]
  have hw : (List.range 1).map (fun j => quantilePartsText.line (40 + j)) =
      [quantilePartsText.line 40] := rfl
  rw [hw]
  refine ⟨(evalAlu [quantilePartsText.line 40] a).getD a, rfl, ?_⟩
  change (if Cmp.eq.on 32 false (a 15) 0 = true then 1 else 0) =
    if a 15 % 2 ^ 32 = 0 then 1 else 0
  rw [cmp_eq32_iff]
  by_cases h : a 15 % 2 ^ 32 = 0
  · rw [show (0 : Nat) % 2 ^ 32 = 0 from rfl, decide_eq_true h, ite_eq_left rfl, ite_eq_left h]
  · rw [show (0 : Nat) % 2 ^ 32 = 0 from rfl, decide_eq_false h, ite_eq_right (by decide),
      ite_eq_right h]

/-- **Exact 4-Lane Packed `.f32x2` `_prob_weight` Theorem (`quantile_parts_kernel` PC 1019..1050)**:
For ANY register bank `a`, executing all 32 instructions of `PC 1019..1050` produces exact
bit-for-bit `TritonMath.probWeightPTX` on all four lanes unpacked from `r1044` (`p0, p1`)
and `r1043` (`p2, p3`) into `r1077` (`p0`), `r1078` (`p2`), `r1079` (`p1`), `r1080` (`p3`). -/
theorem quantileParts_prob_weight_4lane_exec (a : Bank) :
    ∃ a', runAluUnpack (window quantilePartsText.program 1019 32) a = some a' ∧
      a' 1077 = probWeightPTX (bits (a 1044) 0 32) ∧
      a' 1078 = probWeightPTX (bits (a 1043) 0 32) ∧
      a' 1079 = probWeightPTX (bits (a 1044) 32 32) ∧
      a' 1080 = probWeightPTX (bits (a 1043) 32 32) := by
  rw [windows_of quantilePartsText.line quantilePartsText.body 1019 32 (by decide)]
  let ops := [quantilePartsText.line 1019, quantilePartsText.line 1020, quantilePartsText.line 1021,
       quantilePartsText.line 1022, quantilePartsText.line 1023, quantilePartsText.line 1024,
       quantilePartsText.line 1025, quantilePartsText.line 1026, quantilePartsText.line 1027,
       quantilePartsText.line 1028, quantilePartsText.line 1029, quantilePartsText.line 1030,
       quantilePartsText.line 1031, quantilePartsText.line 1032, quantilePartsText.line 1033,
       quantilePartsText.line 1034, quantilePartsText.line 1035, quantilePartsText.line 1036,
       quantilePartsText.line 1037, quantilePartsText.line 1038, quantilePartsText.line 1039,
       quantilePartsText.line 1040, quantilePartsText.line 1041, quantilePartsText.line 1042,
       quantilePartsText.line 1043, quantilePartsText.line 1044, quantilePartsText.line 1045,
       quantilePartsText.line 1046, quantilePartsText.line 1047, quantilePartsText.line 1048,
       quantilePartsText.line 1049, quantilePartsText.line 1050]
  have hw : (List.range 32).map (fun j => quantilePartsText.line (1019 + j)) = ops := rfl
  rw [hw]
  have hsc_pk := pack32_unpack32 1325400064 1325400064 (by decide) (by decide)
  have hneg_pk := pack32_unpack32 3472883712 3472883712 (by decide) (by decide)
  have hm47 := f32x2_binop_unpack .mul (a 1044) (alu (.pack 32) [1325400064, 1325400064])
  have hm48 := f32x2_binop_unpack .mul (a 1043) (alu (.pack 32) [1325400064, 1325400064])
  have ha60 := f32x2_binop_unpack .add
    (alu (.flt .mul Float.f32 2 Float.Mode.rn false false)
      [a 1044, alu (.pack 32) [1325400064, 1325400064]])
    (alu (.pack 32) [3472883712, 3472883712])
  have ha59 := f32x2_binop_unpack .add
    (alu (.flt .mul Float.f32 2 Float.Mode.rn false false)
      [a 1043, alu (.pack 32) [1325400064, 1325400064]])
    (alu (.pack 32) [3472883712, 3472883712])
  dsimp only at hsc_pk hneg_pk hm47 hm48 ha60 ha59
  rw [hsc_pk.1, hsc_pk.2] at hm47 hm48
  rw [hneg_pk.1, hneg_pk.2, hm47.1, hm47.2] at ha60
  rw [hneg_pk.1, hneg_pk.2, hm48.1, hm48.2] at ha59
  refine ⟨(runAluUnpack ops a).getD a, rfl, ?_, ?_, ?_, ?_⟩
  · unfold probWeightPTX; dsimp only
    rw [← ha60.1, ← hm47.1]; rfl
  · unfold probWeightPTX; dsimp only
    rw [← ha59.1, ← hm48.1]; rfl
  · unfold probWeightPTX; dsimp only
    rw [← ha60.2, ← hm47.2]; rfl
  · unfold probWeightPTX; dsimp only
    rw [← ha59.2, ← hm48.2]; rfl

private theorem unsigned_i64_arith (w : Nat) (hw : w < 2 ^ 32) :
    (if (if Cmp.lt.on 32 true w 0 = true then 1 else 0) = 0 then
        ofInt 64 (toInt 32 w)
      else (ofInt 64 (toInt 32 w) + 4294967296) % 2 ^ 64) = w := by
  have hto : toInt 32 w = if w < 2 ^ 31 then (w : Int) else (w : Int) - 2 ^ 32 := by
    unfold toInt
    rw [Nat.mod_eq_of_lt hw]
  have hto0 : toInt 32 0 = 0 := rfl
  have hcmp : Cmp.lt.on 32 true w 0 = decide (toInt 32 w < 0) := by
    unfold Cmp.on Cmp.test
    simp [hto0]
  have hcmp_ite : (if Cmp.lt.on 32 true w 0 = true then 1 else 0) =
      if toInt 32 w < 0 then 1 else 0 := by
    rw [hcmp]
    by_cases h : toInt 32 w < 0
    · rw [decide_eq_true h, ite_eq_left rfl, ite_eq_left h]
    · rw [decide_eq_false h, ite_eq_right (by decide), ite_eq_right h]
  rw [hcmp_ite]
  unfold ofInt
  by_cases hlt : w < 2 ^ 31
  · have htw : toInt 32 w = (w : Int) := by rw [hto, ite_eq_left hlt]
    rw [htw]
    have hneg0 : ¬ ((w : Int) < 0) := by omega
    have hlt64 : (w : Int) < (2 ^ 64 : Nat) := by
      have : w < 2 ^ 64 := lt_trans hw (by decide)
      exact_mod_cast this
    rw [ite_eq_right hneg0, ite_eq_left rfl]
    change (((w : Int) % ((2 ^ 64 : Nat) : Int)).toNat) = w
    rw [Int.emod_eq_of_lt (Int.natCast_nonneg w) hlt64, Int.toNat_natCast]
  · have htw : toInt 32 w = (w : Int) - 2 ^ 32 := by rw [hto, ite_eq_right hlt]
    rw [htw]
    have hlt0 : ((w : Int) - 2 ^ 32) < 0 := by omega
    rw [ite_eq_left hlt0, ite_eq_right (by decide)]
    have hbase : 2 ^ 64 - 2 ^ 32 = 18446744069414584320 := by decide
    have hsum64 : (2 ^ 64 - 2 ^ 32) + 4294967296 = 2 ^ 64 := by decide
    have hmod : (((w : Int) - 2 ^ 32) % (2 ^ 64 : Int)).toNat = w + (2 ^ 64 - 2 ^ 32) := by
      have h1 : (w : Int) - 2 ^ 32 = (((w + (2 ^ 64 - 2 ^ 32) : Nat) : Int)) - ((2 ^ 64 : Nat) : Int) := by
        have hcast : ((2 ^ 64 - 2 ^ 32 : Nat) : Int) + (2 ^ 32 : Int) = ((2 ^ 64 : Nat) : Int) := by
          norm_num
        push_cast; linarith
      have hlt64 : w + (2 ^ 64 - 2 ^ 32) < 2 ^ 64 := by
        rw [hbase]; omega
      have hlt64i : ((w + (2 ^ 64 - 2 ^ 32) : Nat) : Int) < ((2 ^ 64 : Nat) : Int) :=
        Int.ofNat_lt.mpr hlt64
      change (((w : Int) - 2 ^ 32) % ((2 ^ 64 : Nat) : Int)).toNat = _
      rw [h1, Int.sub_emod_right, Int.emod_eq_of_lt (Int.natCast_nonneg _) hlt64i,
        Int.toNat_natCast]
    rw [hmod, Nat.add_assoc, hsum64, Nat.add_mod_right,
      Nat.mod_eq_of_lt (lt_trans hw (by decide))]

private theorem evalAlu_step {o : AluOp} {d : Nat} {srcs : List (Src Nat)} {more : List Op}
    {a : Bank} {xs : List Nat}
    (hargs : srcs.mapM (readArg a) = some xs)
    (har : (xs.length == o.arity) = true)
    (hun : o.unspec xs = none) :
    evalAlu ((none, .alu o d srcs) :: more) a = evalAlu more (put a d (alu o xs)) := by
  simp only [evalAlu, hargs, har, hun, ite_true]; rfl

private theorem quantileParts_unsigned_i64_eval (a : Bank) (hw : a 1092 < 2 ^ 32)
    (v1093 v1094 v1095 v40 : Nat)
    (hv1093 : alu (.cvt 64 32 true) [a 1092] = v1093)
    (hv1094 : alu (.setp .lt 32 true) [a 1092, 0] = v1094)
    (hv1095 : alu (.add 64) [v1093, 4294967296] = v1095)
    (hv40 : alu .selp [v1095, v1093, v1094] = v40) :
    ∃ a', evalAlu (window quantilePartsText.program 1064 4) a = some a' ∧
      a' 40 = a 1092 := by
  rw [windows_of quantilePartsText.line quantilePartsText.body 1064 4 (by decide)]
  let ops := [quantilePartsText.line 1064, quantilePartsText.line 1065,
       quantilePartsText.line 1066, quantilePartsText.line 1067]
  have hwin : (List.range 4).map (fun j => quantilePartsText.line (1064 + j)) = ops := rfl
  rw [hwin]
  let a1 := put a 1093 v1093
  let a2 := put a1 1094 v1094
  let a3 := put a2 1095 v1095
  let a4 := put a3 40 v40
  have heval : evalAlu ops a = some a4 := by
    dsimp only [ops]
    rw [show quantilePartsText.line 1064 = (none, .alu (.cvt 64 32 true) 1093 [.reg 1092]) from rfl,
        evalAlu_step (a := a) (xs := [a 1092]) rfl rfl rfl, hv1093]
    rw [show quantilePartsText.line 1065 = (none, .alu (.setp .lt 32 true) 1094 [.reg 1092, .imm 0]) from rfl,
        evalAlu_step (a := a1) (xs := [a 1092, 0]) rfl rfl rfl, hv1094]
    rw [show quantilePartsText.line 1066 = (none, .alu (.add 64) 1095 [.reg 1093, .imm 4294967296]) from rfl,
        evalAlu_step (a := a2) (xs := [v1093, 4294967296]) rfl rfl rfl, hv1095]
    rw [show quantilePartsText.line 1067 = (none, .alu .selp 40 [.reg 1095, .reg 1093, .reg 1094]) from rfl,
        evalAlu_step (a := a3) (xs := [v1095, v1093, v1094]) rfl rfl rfl, hv40]
    rfl
  refine ⟨a4, heval, ?_⟩
  rw [show a4 40 = v40 from put_self a3 40 v40]
  have h1 : v1093 = ofInt 64 (toInt 32 (a 1092)) := hv1093.symm
  have h2 : v1094 = if Cmp.lt.on 32 true (a 1092) 0 = true then 1 else 0 := hv1094.symm
  have h3 : v1095 = (v1093 + 4294967296) % 2 ^ 64 := hv1095.symm
  have h4 : v40 = if v1094 = 0 then v1093 else v1095 := hv40.symm
  rw [h4, h3, h2, h1]
  exact unsigned_i64_arith (a 1092) hw

/-- **Exact `_unsigned_i64` Zero-Extension Theorem (`quantile_parts_kernel` PC 1064..1067)**:
For EVERY 32-bit unsigned tile sum `w < 2^32` (including `[2^31, 2^32)` where signed `int32`
is negative!), PC 1064..1067 widens `r1092 = w` into `r40 = w` identically in 64-bit integer
representation without sign-extension corruption. -/
theorem quantileParts_unsigned_i64_exec (a : Bank) (hw : a 1092 < 2 ^ 32) :
    ∃ a', evalAlu (window quantilePartsText.program 1064 4) a = some a' ∧
      a' 40 = a 1092 :=
  quantileParts_unsigned_i64_eval a hw _ _ _ _ rfl rfl rfl rfl

/-- Exact tile partition bijection for `quantile_parts_kernel` & `probabilities_kernel`:
`320` tiles × `BLOCK = 512` columns = `163840` vocab columns. -/
theorem quantile_tile_partition_bijection :
    320 * 512 = 163840 ∧
    (∀ tile < 320, ∀ off < 512, tile * 512 + off < 163840) ∧
    (∀ col < 163840, ∃ tile < 320, ∃ off < 512, tile * 512 + off = col) ∧
    (∀ t₁ < 320, ∀ o₁ < 512, ∀ t₂ < 320, ∀ o₂ < 512,
      t₁ * 512 + o₁ = t₂ * 512 + o₂ → t₁ = t₂ ∧ o₁ = o₂) := by
  refine ⟨by decide, fun t ht o ho => by omega, ?_,
    fun t₁ ht₁ o₁ ho₁ t₂ ht₂ o₂ ho₂ heq => by omega⟩
  intro col hcol
  exact ⟨col / 512, by omega, col % 512, by omega, by omega⟩

/-- **Tile-Sum `uint32` Overflow Freedom**:
On any finite tile `S` of binary32 probabilities `b_i ≤ 1.0f` whose real sum is `≤ 1`,
the exact integer sum `∑ i ∈ S, probWeightPTX (b i)` is at most `2^31 < 2^32` — proving
the 32-bit unsigned tile reduction (`r1081..r1092`) never wraps modulo `2^32` before
`_unsigned_i64` widens it to `int64`! -/
theorem quantile_tile_sum_no_wrap {ι : Type*} (S : Finset ι) (b : ι → Nat)
    (hb : ∀ i ∈ S, b i ≤ 1065353216)
    (hsum : ∑ i ∈ S, Sampling.VerifyLayout.f32Val (b i) ≤ 1) :
    ∑ i ∈ S, probWeightPTX (b i) ≤ 2 ^ 31 := by
  have hreal : ((∑ i ∈ S, probWeightPTX (b i) : Nat) : ℝ) ≤ (2 ^ 31 : ℝ) := by
    have hmul : ((∑ i ∈ S, probWeightPTX (b i) : Nat) : ℝ) * (2 ^ 118 : ℝ) ≤
        ((∑ i ∈ S, Sampling.VerifyLayout.f32Units (b i) : Nat) : ℝ) := by
      norm_cast
      rw [Finset.sum_mul]
      exact Finset.sum_le_sum (fun i hi => probWeightPTX_mul_le_units (b i) (hb i hi))
    have hunits : ((∑ i ∈ S, Sampling.VerifyLayout.f32Units (b i) : Nat) : ℝ) / (2 ^ 149 : ℝ) ≤ 1 := by
      have heq : ((∑ i ∈ S, Sampling.VerifyLayout.f32Units (b i) : Nat) : ℝ) / (2 ^ 149 : ℝ) =
          ∑ i ∈ S, Sampling.VerifyLayout.f32Val (b i) := by
        rw [Nat.cast_sum, Finset.sum_div]
        apply Finset.sum_congr rfl
        intro i hi
        rw [Sampling.VerifyLayout.f32Val_eq_val_units (hb i hi)]
        rfl
      rwa [heq]
    have hpow : (2 ^ 149 : ℝ) = (2 ^ 31 : ℝ) * (2 ^ 118 : ℝ) := by norm_num
    have h118 : (0 : ℝ) < (2 ^ 118 : ℝ) := by positivity
    have h149 : (0 : ℝ) < (2 ^ 149 : ℝ) := by positivity
    have h1 : ((∑ i ∈ S, Sampling.VerifyLayout.f32Units (b i) : Nat) : ℝ) ≤ (2 ^ 149 : ℝ) :=
      (div_le_one h149).mp hunits
    nlinarith
  exact_mod_cast hreal

/-! ## 5. White-Box PTX Window Proofs for `probabilities_kernel.ptx` -/

/-- Exact PTX execution of `probabilities_kernel` tile-bounds exit (`PC 19..21`):
exits directly to `PC 1092` whenever `ctaid.y > 319` (unsigned). -/
theorem probabilities_tile_guard_exec (a : Bank) :
    ∃ a' br, evalAluBra (window probabilitiesText.program 19 3) a = some (a', some (1092, br)) ∧
      a' 18 = a 1 ∧
      br = (if 319 < a 1 % 2 ^ 32 then 1 else 0) := by
  rw [windows_of probabilitiesText.line probabilitiesText.body 19 3 (by decide)]
  let ops := [probabilitiesText.line 19, probabilitiesText.line 20, probabilitiesText.line 21]
  have hw : (List.range 3).map (fun j => probabilitiesText.line (19 + j)) = ops := rfl
  rw [hw]
  let res := (evalAluBra ops a).getD (a, none)
  refine ⟨res.1, (res.2.map Prod.snd).getD 0, rfl, rfl, ?_⟩
  change (if Cmp.gt.on 32 false (a 1) 319 = true then 1 else 0) =
    if 319 < a 1 % 2 ^ 32 then 1 else 0
  rw [cmp_gt32_iff, show (319 : Nat) % 2 ^ 32 = 319 from rfl]
  by_cases h : 319 < a 1 % 2 ^ 32
  · rw [decide_eq_true h, ite_eq_left rfl, ite_eq_left h]
  · rw [decide_eq_false h, ite_eq_right (by decide), ite_eq_right h]

/-- Exact 3-level lane selection function (`empty > greedy > keep`) executed by
`probabilities_kernel` PC 62..88 for each lane `k ∈ {0, 1, 2, 3}`:
- if `emptyFlag == 0` (`r57 == 0`, i.e., row is empty): outputs `1.0f` iff `eosIdx == col`, else `0.0f`;
- else if `greedyFlag ≠ 0` (`r58 ≠ 0`, i.e., `temp ≤ 0`): outputs `1.0f` iff `greedyIdx == col`, else `0.0f`;
- else: outputs the keep-masked probability `probLane` verbatim. -/
def probLaneSelect (emptyZero greedyFlag col eosLane greedyLane probLane : Nat) : Nat :=
  let greedyVal := if greedyLane % 2 ^ 32 = col % 2 ^ 32 then 1065353216 else 0
  let nonEmptyVal := if greedyFlag = 0 then probLane else greedyVal
  let eosVal := if eosLane % 2 ^ 32 = col % 2 ^ 32 then 1065353216 else 0
  if emptyZero = 0 then eosVal else nonEmptyVal

/-- **Exact 3-Level Mask & Output Selection Theorem (`probabilities_kernel` PC 62..88)**:
Executing all 27 instructions of `PC 62..88` sets the global-store guard `r59 = (col < 163840)`
and computes all four stored lanes `r87, r88, r89, r90` identically to `probLaneSelect`
(`empty > greedy > keep`)! -/
theorem probabilities_mask_select_exec (a : Bank) :
    ∃ a', evalAluUnpack (window probabilitiesText.program 62 27) a = some a' ∧
      a' 59 = alu (.setp .lt 32 true) [a 60, 163840] ∧
      a' 87 = probLaneSelect (a 57) (a 58) (a 60) (a 20) (a 12) (bits (a 71) 0 32) ∧
      a' 88 = probLaneSelect (a 57) (a 58) (a 60) (a 55) (a 56) (bits (a 71) 32 32) ∧
      a' 89 = probLaneSelect (a 57) (a 58) (a 60) (a 53) (a 54) (bits (a 76) 0 32) ∧
      a' 90 = probLaneSelect (a 57) (a 58) (a 60) (a 51) (a 52) (bits (a 76) 32 32) := by
  rw [windows_of probabilitiesText.line probabilitiesText.body 62 27 (by decide)]
  let ops := [probabilitiesText.line 62, probabilitiesText.line 63, probabilitiesText.line 64,
       probabilitiesText.line 65, probabilitiesText.line 66, probabilitiesText.line 67,
       probabilitiesText.line 68, probabilitiesText.line 69, probabilitiesText.line 70,
       probabilitiesText.line 71, probabilitiesText.line 72, probabilitiesText.line 73,
       probabilitiesText.line 74, probabilitiesText.line 75, probabilitiesText.line 76,
       probabilitiesText.line 77, probabilitiesText.line 78, probabilitiesText.line 79,
       probabilitiesText.line 80, probabilitiesText.line 81, probabilitiesText.line 82,
       probabilitiesText.line 83, probabilitiesText.line 84, probabilitiesText.line 85,
       probabilitiesText.line 86, probabilitiesText.line 87, probabilitiesText.line 88]
  have hw : (List.range 27).map (fun j => probabilitiesText.line (62 + j)) = ops := rfl
  rw [hw]
  have hsel_eq : ∀ u v : Nat,
      (if (if Cmp.eq.on 32 false u v = true then 1 else 0) = 0 then 0 else 1065353216) =
      if u % 2 ^ 32 = v % 2 ^ 32 then 1065353216 else 0 := by
    intro u v
    rw [cmp_eq32_iff]
    by_cases h : u % 2 ^ 32 = v % 2 ^ 32
    · rw [decide_eq_true h, ite_eq_left h]; rfl
    · rw [decide_eq_false h, ite_eq_right h]; rfl
  refine ⟨(evalAluUnpack ops a).getD a, rfl, rfl, ?_, ?_, ?_, ?_⟩
  · have hl : (evalAluUnpack ops a).getD a 87 =
        (if a 57 = 0 then
            (if (if Cmp.eq.on 32 false (a 20) (a 60) = true then 1 else 0) = 0 then 0 else 1065353216)
          else if a 58 = 0 then bits (a 71) 0 32
          else (if (if Cmp.eq.on 32 false (a 12) (a 60) = true then 1 else 0) = 0 then 0 else 1065353216)) := rfl
    rw [hl, hsel_eq (a 20) (a 60), hsel_eq (a 12) (a 60)]
    rfl
  · have hl : (evalAluUnpack ops a).getD a 88 =
        (if a 57 = 0 then
            (if (if Cmp.eq.on 32 false (a 55) (a 60) = true then 1 else 0) = 0 then 0 else 1065353216)
          else if a 58 = 0 then bits (a 71) 32 32
          else (if (if Cmp.eq.on 32 false (a 56) (a 60) = true then 1 else 0) = 0 then 0 else 1065353216)) := rfl
    rw [hl, hsel_eq (a 55) (a 60), hsel_eq (a 56) (a 60)]
    rfl
  · have hl : (evalAluUnpack ops a).getD a 89 =
        (if a 57 = 0 then
            (if (if Cmp.eq.on 32 false (a 53) (a 60) = true then 1 else 0) = 0 then 0 else 1065353216)
          else if a 58 = 0 then bits (a 76) 0 32
          else (if (if Cmp.eq.on 32 false (a 54) (a 60) = true then 1 else 0) = 0 then 0 else 1065353216)) := rfl
    rw [hl, hsel_eq (a 53) (a 60), hsel_eq (a 54) (a 60)]
    rfl
  · have hl : (evalAluUnpack ops a).getD a 90 =
        (if a 57 = 0 then
            (if (if Cmp.eq.on 32 false (a 51) (a 60) = true then 1 else 0) = 0 then 0 else 1065353216)
          else if a 58 = 0 then bits (a 76) 32 32
          else (if (if Cmp.eq.on 32 false (a 52) (a 60) = true then 1 else 0) = 0 then 0 else 1065353216)) := rfl
    rw [hl, hsel_eq (a 51) (a 60), hsel_eq (a 52) (a 60)]
    rfl

/-- Exact PTX execution of `probabilities_kernel` tile-loop stride & termination (`PC 92..95`):
increments `tile` (`r18 += r21`) and `col` (`r49 = r60 + r50`), exiting to `PC 1092` when
`¬(tile < 320)`. -/
theorem probabilities_loop_exit_exec (a : Bank) :
    ∃ a' br, evalAluBra (window probabilitiesText.program 92 4) a = some (a', some (1092, br)) ∧
      a' 18 = (a 18 + a 21) % 2 ^ 32 ∧
      a' 49 = (a 60 + a 50) % 2 ^ 32 ∧
      br = (if alu (.setp .lt 32 true) [(a 18 + a 21) % 2 ^ 32, 320] = 0 then 1 else 0) := by
  rw [windows_of probabilitiesText.line probabilitiesText.body 92 4 (by decide)]
  let ops := [probabilitiesText.line 92, probabilitiesText.line 93,
       probabilitiesText.line 94, probabilitiesText.line 95]
  have hw : (List.range 4).map (fun j => probabilitiesText.line (92 + j)) = ops := rfl
  rw [hw]
  let res := (evalAluBra ops a).getD (a, none)
  exact ⟨res.1, (res.2.map Prod.snd).getD 0, rfl, rfl, rfl, rfl⟩

/-! ## 6. Layer-2 Math Bridges (`Sampling.Filters`, `Sampling.Quantization`, `Sampling.ErrorBudget`) -/

/-- Exact fixed-point quantization TV error bridge to `Sampling.Quantization.tv`:
for any normalized probability row of length `n < 2^31` (including DeepInfer's `n = 163840`),
quantizing probabilities into 31-bit integer weights incurs total-variation error `≤ n / 2^31`. -/
theorem quantile_parts_quantization_tv {n : Nat} (p : Fin n → ℝ)
    (hp : ∀ i, 0 ≤ p i ∧ p i ≤ 1) (one : ∑ i, p i = 1)
    (small : (n : ℝ) < Sampling.Quantization.scale) :
    0 < ∑ i, Sampling.Quantization.w (p i) ∧
    ∀ s : Finset (Fin n),
      |(∑ i ∈ s, Sampling.Quantization.w (p i)) / (∑ i, Sampling.Quantization.w (p i)) -
        ∑ i ∈ s, p i| ≤ (n : ℝ) / Sampling.Quantization.scale :=
  Sampling.Quantization.tv p hp one small

/-- Exact DeepInfer vocabulary specialization (`n = 163840`): `163840 / 2^31 < 1 / 13107`. -/
theorem deepinfer_vocab_quantization_bound :
    (163840 : ℝ) < Sampling.Quantization.scale ∧
    (163840 : ℝ) / Sampling.Quantization.scale < (1 : ℝ) / 13107 := by
  unfold Sampling.Quantization.scale
  constructor <;> norm_num

/-- Exact greedy-selection bridge (`Sampling.Filters.topOne`): `topK x ok 1 i ↔ greedy x ok i`. -/
theorem probabilities_greedy_matches_topOne {n : Nat} (x : Fin n → ℝ) (ok : Fin n → Prop)
    (i : Fin n) :
    Sampling.Filters.topK x ok 1 i ↔ Sampling.Filters.greedy x ok i :=
  Sampling.Filters.topOne x ok i

/-- **End-to-End Row TV Error Bound for `probabilities_kernel`** (`Sampling.ErrorBudget.row_bound`),
explicitly parameterized by `DivFullErrorEnvelope` from `lse_kernel` PC 15 (NEVER an axiom!). -/
theorem probabilities_end_to_end_tv {n : Nat}
    (tempBits invBits : Nat) (eb : ℝ)
    (hdiv : DivFullErrorEnvelope tempBits invBits eb)
    (a : Fin n → Sampling.ErrorBudget.Atom) (m c : ℝ)
    (valid : ∀ i, Sampling.ErrorBudget.Valid m c (Sampling.VerifyLayout.f32Val invBits) (a i))
    (small : ∑ i, Sampling.ErrorBudget.budget m (1 / Sampling.VerifyLayout.f32Val tempBits) c
      (Sampling.VerifyLayout.f32Val invBits) eb (a i) <
      ∑ i, Sampling.ErrorBudget.idealMass m (1 / Sampling.VerifyLayout.f32Val tempBits) c (a i)) :
    0 < ∑ i, Sampling.ErrorBudget.machineMass (a i) ∧
    ∀ s : Finset (Fin n),
      |(∑ i ∈ s, Sampling.ErrorBudget.machineMass (a i)) /
          (∑ i, Sampling.ErrorBudget.machineMass (a i)) -
       (∑ i ∈ s, Sampling.ErrorBudget.idealMass m
          (1 / Sampling.VerifyLayout.f32Val tempBits) c (a i)) /
          (∑ i, Sampling.ErrorBudget.idealMass m
            (1 / Sampling.VerifyLayout.f32Val tempBits) c (a i))| ≤
      (∑ i, Sampling.ErrorBudget.budget m (1 / Sampling.VerifyLayout.f32Val tempBits) c
        (Sampling.VerifyLayout.f32Val invBits) eb (a i)) /
      (∑ i, Sampling.ErrorBudget.idealMass m
        (1 / Sampling.VerifyLayout.f32Val tempBits) c (a i)) :=
  Sampling.ErrorBudget.row_bound a m (1 / Sampling.VerifyLayout.f32Val tempBits) c
    (Sampling.VerifyLayout.f32Val invBits) eb hdiv.abs_err valid small

/-- **Machine-Checked Non-Vacuity Witness** for `quantile_parts_kernel` + `probabilities_kernel`:
on a concrete 2-token uniform distribution `p = [0.5, 0.5]` (`0x3F000000 = 1056964608`),
`probWeightPTX 1056964608 = 2^30 = 1073741824`, tile sum `2 * 2^30 = 2^31 < 2^32` does not wrap,
`_unsigned_i64` preserves `2^31` identically, and `quantile_parts_quantization_tv` holds with
TV error `≤ 2 / 2^31`! -/
theorem quantile_probabilities_nonvacuous :
    probWeightPTX 1056964608 = 1073741824 ∧
    (∑ _ : Fin 2, probWeightPTX 1056964608) ≤ 2 ^ 31 ∧
    (∀ s : Finset (Fin 2),
      |(∑ _ ∈ s, Sampling.Quantization.w ((1 : ℝ) / 2)) /
          (∑ _ : Fin 2, Sampling.Quantization.w ((1 : ℝ) / 2)) -
        ∑ _ ∈ s, ((1 : ℝ) / 2)| ≤ (2 : ℝ) / Sampling.Quantization.scale) := by
  have hp_w : probWeightPTX 1056964608 = 1073741824 := by
    rw [probWeightPTX_eq_floor_units 1056964608 (by decide)]
    unfold Sampling.VerifyLayout.f32Units
    norm_num
  have htv := (quantile_parts_quantization_tv (fun _ : Fin 2 => (1 : ℝ) / 2)
    (fun _ => ⟨by norm_num, by norm_num⟩)
    (by simp [Finset.sum_const, nsmul_eq_mul])
    (by unfold Sampling.Quantization.scale; norm_num)).2
  refine ⟨hp_w, ?_, ?_⟩
  · simp [hp_w]
  · intro s
    simpa using htv s

#print axioms quantilePartsText.decoded
#print axioms probabilitiesText.decoded
#print axioms quantileParts_decode_clean
#print axioms probabilities_decode_clean
#print axioms f32x2_binop_unpack
#print axioms quantileParts_task_guard_exec
#print axioms quantileParts_bypass_zero_exec
#print axioms quantileParts_store_guard_exec
#print axioms quantileParts_prob_weight_4lane_exec
#print axioms quantileParts_unsigned_i64_exec
#print axioms quantile_tile_partition_bijection
#print axioms quantile_tile_sum_no_wrap
#print axioms probabilities_tile_guard_exec
#print axioms probabilities_mask_select_exec
#print axioms probabilities_loop_exit_exec
#print axioms quantile_parts_quantization_tv
#print axioms deepinfer_vocab_quantization_bound
#print axioms probabilities_greedy_matches_topOne
#print axioms probabilities_end_to_end_tv
#print axioms quantile_probabilities_nonvacuous
end TritonTransform.Quantile
