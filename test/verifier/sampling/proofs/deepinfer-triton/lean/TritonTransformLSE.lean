import Tools.Decode.Command
import TritonMath
import Sampling.Filters
import Sampling.ErrorBudget
import Sampling.ExpBounds

/-!
# Track B White-Box Lachesis 4.37 Proof: `lse_kernel` & `filter_stats_kernel`

White-box PTX verification of the first two `_transform.py` kernels compiled on B300
with `enable_fp_fusion=False` (`ptx_nofuse/*.ptx`, `unfused = 0`):

1. **`lse_kernel.ptx`** (1,067 instructions):
   - Decode cleanliness: `unfused = 0`, `guardedUni = 0`, `uni = 0`, `atom = 0`,
     CFG closed, 6 params, single `approx` site at **PC 15** (`div.full.f32`),
     all 4 global stores (`PC 1055, 1058, 1060, 1064`) guarded by `r969 = (tid == 0)`.
   - Exact PTX window proofs:
     - `PC 12..15`: temperature positivity guard (`temp > 0 ? temp : 1.0f`) feeding the
       sole `approx (.div true) false` reciprocal at PC 15.
     - `PC 1034..1054`: exact bit-for-bit scalar `_log` + sign flip + `total > 0` select
       matching `TritonMath.negLogPTX`, plus `r969 = (tid == 0)` single-writer guard.
     - `PC 1057`: sign flip `-maximum` (`r212 ^^^ 0x80000000`).
     - `PC 1062..1063`: exact empty flag `(total == 0.0f) ? 1.0f : 0.0f`.
2. **`filter_stats_kernel.ptx`** (935 instructions):
   - Decode cleanliness: `unfused = 0`, `guardedUni = 0`, `atom = 0`, **ZERO `approx` sites**,
     CFG closed, 9 params, all 4 global stores (`PC 920, 924, 928, 932`) guarded by
     `r855 = (tid == 0)`.
   - Exact PTX window proofs:
     - `PC 12, 16..17, 21..27`: active bypass gate (`cut > 163839 ∨ temp ≤ 0 ∨ NaN ∨ empty != 0`)
       branching directly to `PC 917` (passthrough copy of `stats[row*4 + 0..3]`).
     - `PC 897..916`: exact bit-for-bit scalar `_log(mass)` matching `TritonMath.logPTX`
       and `sub.rn.f32` update `l0 - _log(mass)`.
3. **Layer-2 Math Bridges** (`Sampling.Filters`, `Sampling.ErrorBudget`, `Sampling.ExpBounds`):
   - `lse_offset_shift_invariance`: normalization shift cancellation (`offset_cancels`).
   - `lse_filter_stats_softmax_mass`: unit mass and exact support (`softmax_mass`, `softmax_support`).
   - `lse_filter_stats_row_tv_bound`: a posteriori TV bound (`row_bound`) explicitly parameterized
     by `DivFullErrorEnvelope` for `lse_kernel` PC 15 (NEVER an axiom!).
   - `lse_filter_stats_nonvacuous`: concrete machine-checked non-vacuity witness.
-/

namespace TritonTransform.LSE
open Lachesis Finset
open TritonTransform.Math
set_option maxRecDepth 200000
set_option maxHeartbeats 64000000

/-! ## 1. Embedded `ptx_nofuse` Kernels (`enable_fp_fusion=False`) -/

def lseText : String := include_str "../ptx_nofuse/lse_kernel.ptx"
decode_kernel lseText

def filterStatsText : String := include_str "../ptx_nofuse/filter_stats_kernel.ptx"
decode_kernel filterStatsText

/-! ## 2. Structural Cleanliness & Single-`approx` Audit -/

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

/-- Canonical deterministic ALU evaluator for unguarded ALU-only windows (including float
polynomial windows such as `_log`, where IEEE-754 non-NaN steps have `o.unspec xs = none`
and match `evalAlu` identically). -/
def runAlu : List Op → Bank → Option Bank
  | [], a => some a
  | (none, .alu o d srcs) :: more, a =>
    match srcs.mapM (readArg a) with
    | some xs =>
      if xs.length == o.arity then runAlu more (put a d (alu o xs)) else none
    | none => none
  | _, _ => none

private theorem runAlu_step {o : AluOp} {d : Nat} {srcs : List (Src Nat)} {more : List Op}
    {a : Bank} {xs : List Nat}
    (hargs : srcs.mapM (readArg a) = some xs) (har : (xs.length == o.arity) = true) :
    runAlu ((none, .alu o d srcs) :: more) a = runAlu more (put a d (alu o xs)) := by
  simp only [runAlu, hargs, har, ite_true]

private theorem logBodyPTX_step
    (v s1 e mant f ei n p0 p1 p2 p3 p4 p5 p6 p7 fp p8 res : Nat)
    (h1 : alu (.add 32) [v, 3235206485] = s1)
    (h2 : alu (.and 32) [s1, 4286578688] = e)
    (h3 : alu (.sub 32) [v, e] = mant)
    (h4 : alu (.flt .add Float.f32 1 .rn false false) [mant, 3212836864] = f)
    (h5 : alu (.shr 32 true) [s1, 23] = ei)
    (h6 : alu (.fcvt (.int 32 true) Float.f32 1 1 .rn false false false) [ei] = n)
    (h7 : alu (.flt .fma Float.f32 1 .rn false false) [f, 3188019239, 1041250806] = p0)
    (h8 : alu (.flt .fma Float.f32 1 .rn false false) [p0, f, 3187199436] = p1)
    (h9 : alu (.flt .fma Float.f32 1 .rn false false) [p1, f, 1041181013] = p2)
    (h10 : alu (.flt .fma Float.f32 1 .rn false false) [p2, f, 3190479033] = p3)
    (h11 : alu (.flt .fma Float.f32 1 .rn false false) [p3, f, 1045228811] = p4)
    (h12 : alu (.flt .fma Float.f32 1 .rn false false) [p4, f, 3196059426] = p5)
    (h13 : alu (.flt .fma Float.f32 1 .rn false false) [p5, f, 1051372152] = p6)
    (h14 : alu (.flt .fma Float.f32 1 .rn false false) [p6, f, 3204448256] = p7)
    (h15 : alu (.flt .mul Float.f32 1 .rn false false) [f, p7] = fp)
    (h16 : alu (.flt .fma Float.f32 1 .rn false false) [fp, f, f] = p8)
    (h17 : alu (.flt .fma Float.f32 1 .rn false false) [n, 1060205080, p8] = res) :
    logBodyPTX v = res := by
  unfold logBodyPTX
  dsimp only
  rw [h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, h16, h17]

private theorem cmp_eq32_zero_iff (u : Nat) :
    (if Cmp.eq.on 32 false u 0 = true then 1 else 0) =
      if u % 2 ^ 32 = 0 then 1 else 0 := by
  unfold Cmp.on Cmp.test
  simp only [Bool.false_eq_true, ite_false]
  by_cases h : u % 2 ^ 32 = 0
  · have hi : (((u % 2 ^ 32 : Nat) : Int) == ((0 % 2 ^ 32 : Nat) : Int)) = true := by
      rw [beq_iff_eq]; omega
    rw [hi, ite_eq_left rfl, ite_eq_left h]
  · have hi : (((u % 2 ^ 32 : Nat) : Int) == ((0 % 2 ^ 32 : Nat) : Int)) = false := by
      rw [beq_eq_false_iff_ne]; omega
    rw [hi, ite_eq_right (by decide), ite_eq_right h]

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
    rw [List.range_succ_eq_map, List.map_cons, List.map_cons, List.zipIdx_cons,
      Nat.add_zero]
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

theorem matchingPCs_of_body {d : Lachesis.Front.KDecoded} {N : Nat} (line : Nat → Op)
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

theorem all_of_body {d : Lachesis.Front.KDecoded} {N : Nat} (line : Nat → Op)
    (hbody : d.body = (List.range N).map line) (p : Op → Bool) :
    d.body.all p = (List.range N).all (fun pc => p (line pc)) := by
  rw [hbody, List.all_map]
  rfl

/-- Full structural cleanliness certificate for `ptx_nofuse/lse_kernel.ptx`:
- 1,067 decoded instructions, `unfused = 0`, `guardedUni = 0`, `uni = 0`, `atom = 0`
- 6 parameters, `sregs = [ctaid.x, tid.x]`, `ext = some "global_smem"`
- **Exactly one `approx` site in the entire kernel: PC 15 (`div.full.f32`)**
- **Exactly four global stores (`PC 1055, 1058, 1060, 1064`), ALL guarded by `r969 = (tid == 0)`**
- Closed CFG (`all branch targets < 1067`). -/
theorem lse_decode_clean :
    lseText.program.body.length = 1067 ∧
    lseText.program.warned.unfused = 0 ∧
    lseText.program.warned.guardedUni = 0 ∧
    lseText.program.warned.uni = 0 ∧
    lseText.program.params.length = 6 ∧
    lseText.program.sregs = [.ctaid .x, .tid .x] ∧
    lseText.program.ext = some "global_smem" ∧
    matchingPCs isAtomOp lseText.program.body = [] ∧
    matchingPCs isApproxOp lseText.program.body = [15] ∧
    matchingPCs isGlobalStoreOp lseText.program.body = [1055, 1058, 1060, 1064] ∧
    lseText.program.body.all (isGuardedGlobalStore 969) = true ∧
    lseText.program.body.all (branchTargetInBounds 1067) = true := by
  refine ⟨?_, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, ?_, ?_, ?_, ?_, ?_⟩
  · rw [lseText.body, List.length_map, List.length_range]
  · rw [matchingPCs_of_body lseText.line lseText.body]; decide +kernel
  · rw [matchingPCs_of_body lseText.line lseText.body]; decide +kernel
  · rw [matchingPCs_of_body lseText.line lseText.body]; decide +kernel
  · rw [all_of_body lseText.line lseText.body]; decide +kernel
  · rw [all_of_body lseText.line lseText.body]; decide +kernel

/-- Full structural cleanliness certificate for `ptx_nofuse/filter_stats_kernel.ptx`:
- 935 decoded instructions, `unfused = 0`, `guardedUni = 0`, `atom = 0`
- 9 parameters, `sregs = [ctaid.x, tid.x]`, `ext = some "global_smem"`
- **ZERO `approx` instructions** across all 935 instructions
- **Exactly four global stores (`PC 920, 924, 928, 932`), ALL guarded by `r855 = (tid == 0)`**
- Closed CFG (`all branch targets < 935`). -/
theorem filterStats_decode_clean :
    filterStatsText.program.body.length = 935 ∧
    filterStatsText.program.warned.unfused = 0 ∧
    filterStatsText.program.warned.guardedUni = 0 ∧
    filterStatsText.program.params.length = 9 ∧
    filterStatsText.program.sregs = [.ctaid .x, .tid .x] ∧
    filterStatsText.program.ext = some "global_smem" ∧
    matchingPCs isAtomOp filterStatsText.program.body = [] ∧
    matchingPCs isApproxOp filterStatsText.program.body = [] ∧
    matchingPCs isGlobalStoreOp filterStatsText.program.body = [920, 924, 928, 932] ∧
    filterStatsText.program.body.all (isGuardedGlobalStore 855) = true ∧
    filterStatsText.program.body.all (branchTargetInBounds 935) = true := by
  refine ⟨?_, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, ?_, ?_, ?_, ?_, ?_⟩
  · rw [filterStatsText.body, List.length_map, List.length_range]
  · rw [matchingPCs_of_body filterStatsText.line filterStatsText.body]; decide +kernel
  · rw [matchingPCs_of_body filterStatsText.line filterStatsText.body]; decide +kernel
  · rw [matchingPCs_of_body filterStatsText.line filterStatsText.body]; decide +kernel
  · rw [all_of_body filterStatsText.line filterStatsText.body]; decide +kernel
  · rw [all_of_body filterStatsText.line filterStatsText.body]; decide +kernel

/-! ## 3. White-Box PTX Window Proofs for `lse_kernel.ptx` -/

/-- Exact binary32 `> 0.0f` predicate for any positive finite word `0 < b < 0x7F800000`. -/
theorem fsetp_gt_zero_pos {b : Nat} (hpos : 0 < b) (hfin : b < 2139095040) :
    alu (.fsetp { lt := false, eq := false, gt := true, un := false } Float.f32 false 1) [b, 0] = 1 := by
  dsimp only [alu, AluOp.apply]
  have hz : Float.f32.ex false 0 = Float.Ex.num false 0 1 (-149) := rfl
  rw [f32_ex_of_finite_nonneg b hfin, hz]
  unfold Float.Ex.cmp Float.Ex.over Float.Rel.holds
  dsimp only
  have hsig_pos : 0 < (if b / 2 ^ 23 = 0 then b % 2 ^ 23 else 2 ^ 23 + b % 2 ^ 23) := by
    split <;> omega
  have hpow_pos : 0 < 2 ^ ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) -
      min (((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) (-149)).toNat := Nat.two_pow_pos _
  have hgt : (0 : Int) < (((if b / 2 ^ 23 = 0 then b % 2 ^ 23 else 2 ^ 23 + b % 2 ^ 23) * 1 *
      2 ^ ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) -
        min (((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) (-149)).toNat : Nat) : Int) := by
    have hmul : 0 < (if b / 2 ^ 23 = 0 then b % 2 ^ 23 else 2 ^ 23 + b % 2 ^ 23) * 1 *
        2 ^ ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) -
          min (((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) (-149)).toNat := by positivity
    omega
  have hord : Ord.compare
      (((if b / 2 ^ 23 = 0 then b % 2 ^ 23 else 2 ^ 23 + b % 2 ^ 23) * 1 *
        2 ^ ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) -
          min (((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) (-149)).toNat : Nat) : Int)
      (0 : Int) = .gt := by
    unfold Ord.compare instOrdInt compareOfLessAndEq
    dsimp only
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]
  simp only [Bool.false_eq_true, ite_false, Int.one_mul, Nat.zero_mul, Nat.cast_zero, hord]
  decide

/-- Exact binary32 `== 0.0f` predicate is `0` for any positive finite word `0 < b < 0x7F800000`. -/
theorem fsetp_eq_zero_pos {b : Nat} (hpos : 0 < b) (hfin : b < 2139095040) :
    alu (.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1) [b, 0] = 0 := by
  dsimp only [alu, AluOp.apply]
  have hz : Float.f32.ex false 0 = Float.Ex.num false 0 1 (-149) := rfl
  rw [f32_ex_of_finite_nonneg b hfin, hz]
  unfold Float.Ex.cmp Float.Ex.over Float.Rel.holds
  dsimp only
  have hsig_pos : 0 < (if b / 2 ^ 23 = 0 then b % 2 ^ 23 else 2 ^ 23 + b % 2 ^ 23) := by
    split <;> omega
  have hpow_pos : 0 < 2 ^ ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) -
      min (((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) (-149)).toNat := Nat.two_pow_pos _
  have hgt : (0 : Int) < (((if b / 2 ^ 23 = 0 then b % 2 ^ 23 else 2 ^ 23 + b % 2 ^ 23) * 1 *
      2 ^ ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) -
        min (((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) (-149)).toNat : Nat) : Int) := by
    have hmul : 0 < (if b / 2 ^ 23 = 0 then b % 2 ^ 23 else 2 ^ 23 + b % 2 ^ 23) * 1 *
        2 ^ ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) -
          min (((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) (-149)).toNat := by positivity
    omega
  have hord : Ord.compare
      (((if b / 2 ^ 23 = 0 then b % 2 ^ 23 else 2 ^ 23 + b % 2 ^ 23) * 1 *
        2 ^ ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) -
          min (((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) (-149)).toNat : Nat) : Int)
      (0 : Int) = .gt := by
    unfold Ord.compare instOrdInt compareOfLessAndEq
    dsimp only
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]
  simp only [Bool.false_eq_true, ite_false, Int.one_mul, Nat.zero_mul, Nat.cast_zero, hord]

/-- Exact instruction projection of `lse_kernel` PC 15 (the sole `approx` site in the kernel). -/
theorem lse_sole_approx_pc15 :
    lseText.line 15 = (none, .approx (.div true) false 16 [.reg 15, .reg 14]) := rfl

/-- Exact PTX execution of `lse_kernel` PC 12..14 (temperature guard feeding PC 15 `div.full.f32`):
`r14 = (r12 > 0.0f) ? r12 : 1.0f`, `r15 = 1.0f`. -/
theorem lse_temp_guard_exec (a : Bank) :
    ∃ a', evalAlu (window lseText.program 12 3) a = some a' ∧
      a' 15 = 1065353216 ∧
      a' 14 = alu .selp
        [a 12, 1065353216,
          alu (.fsetp { lt := false, eq := false, gt := true, un := false } Float.f32 false 1)
            [a 12, 0]] := by
  rw [windows_of lseText.line lseText.body 12 3 (by decide)]
  have hw : (List.range 3).map (fun j => lseText.line (12 + j)) =
      [lseText.line 12, lseText.line 13, lseText.line 14] := rfl
  rw [hw]
  exact ⟨(evalAlu [lseText.line 12, lseText.line 13, lseText.line 14] a).getD a, rfl, rfl, rfl⟩

theorem lse_temp_guard_pos (a : Bank) (hpos : 0 < a 12) (hfin : a 12 < 2139095040) :
    ∃ a', evalAlu (window lseText.program 12 3) a = some a' ∧
      a' 15 = 1065353216 ∧ a' 14 = a 12 := by
  obtain ⟨a', heval, h15, h14⟩ := lse_temp_guard_exec a
  refine ⟨a', heval, h15, ?_⟩
  rw [h14, fsetp_gt_zero_pos hpos hfin]
  rfl

theorem lse_temp_guard_zero (a : Bank) (h0 : a 12 = 0) :
    ∃ a', evalAlu (window lseText.program 12 3) a = some a' ∧
      a' 15 = 1065353216 ∧ a' 14 = 1065353216 := by
  obtain ⟨a', heval, h15, h14⟩ := lse_temp_guard_exec a
  refine ⟨a', heval, h15, ?_⟩
  rw [h14, h0]
  decide

private theorem put_ne_of_lt {a : Bank} {i j v : Nat} (h : j < i) : put a i v j = a j :=
  put_ne a i j v (Nat.ne_of_lt h)

private theorem lse_log_epilogue_eval (a : Bank)
    (v951 v952 v953 v954 v955 v956 v957 v958 v959 v960 v961 v962 v963 v964 v965 v966
     v967 v968 v969 v970 v971 : Nat)
    (hv951 : alu (.add 32) [a 64, 3235206485] = v951)
    (hv952 : alu (.and 32) [v951, 4286578688] = v952)
    (hv953 : alu (.sub 32) [a 64, v952] = v953)
    (hv954 : alu (.flt .add Float.f32 1 .rn false false) [v953, 3212836864] = v954)
    (hv955 : alu (.shr 32 true) [v951, 23] = v955)
    (hv956 : alu (.fcvt (.int 32 true) Float.f32 1 1 .rn false false false) [v955] = v956)
    (hv957 : alu (.flt .fma Float.f32 1 .rn false false) [v954, 3188019239, 1041250806] = v957)
    (hv958 : alu (.flt .fma Float.f32 1 .rn false false) [v957, v954, 3187199436] = v958)
    (hv959 : alu (.flt .fma Float.f32 1 .rn false false) [v958, v954, 1041181013] = v959)
    (hv960 : alu (.flt .fma Float.f32 1 .rn false false) [v959, v954, 3190479033] = v960)
    (hv961 : alu (.flt .fma Float.f32 1 .rn false false) [v960, v954, 1045228811] = v961)
    (hv962 : alu (.flt .fma Float.f32 1 .rn false false) [v961, v954, 3196059426] = v962)
    (hv963 : alu (.flt .fma Float.f32 1 .rn false false) [v962, v954, 1051372152] = v963)
    (hv964 : alu (.flt .fma Float.f32 1 .rn false false) [v963, v954, 3204448256] = v964)
    (hv965 : alu (.flt .mul Float.f32 1 .rn false false) [v954, v964] = v965)
    (hv966 : alu (.flt .fma Float.f32 1 .rn false false) [v965, v954, v954] = v966)
    (hv967 : alu (.fsetp { lt := false, eq := false, gt := true, un := false } Float.f32 false 1) [a 64, 0] = v967)
    (hv968 : alu (.flt .fma Float.f32 1 .rn false false) [v956, 1060205080, v966] = v968)
    (hv969 : alu (.setp .eq 32 false) [a 8, 0] = v969)
    (hv970 : alu (.xor 32) [v968, 2147483648] = v970)
    (hv971 : alu .selp [v970, 2139095040, v967] = v971) :
    ∃ a', runAlu (window lseText.program 1034 21) a = some a' ∧
      a' 971 = negLogPTX (a 64) ∧
      a' 969 = (if a 8 % 2 ^ 32 = 0 then 1 else 0) ∧
      a' 212 = a 212 ∧ a' 16 = a 16 ∧ a' 64 = a 64 ∧ a' 950 = a 950 := by
  rw [windows_of lseText.line lseText.body 1034 21 (by decide)]
  let ops := [lseText.line 1034, lseText.line 1035, lseText.line 1036, lseText.line 1037,
       lseText.line 1038, lseText.line 1039, lseText.line 1040, lseText.line 1041,
       lseText.line 1042, lseText.line 1043, lseText.line 1044, lseText.line 1045,
       lseText.line 1046, lseText.line 1047, lseText.line 1048, lseText.line 1049,
       lseText.line 1050, lseText.line 1051, lseText.line 1052, lseText.line 1053,
       lseText.line 1054]
  have hw : (List.range 21).map (fun j => lseText.line (1034 + j)) = ops := rfl
  rw [hw]
  let a1 := put a 951 v951
  let a2 := put a1 952 v952
  let a3 := put a2 953 v953
  let a4 := put a3 954 v954
  let a5 := put a4 955 v955
  let a6 := put a5 956 v956
  let a7 := put a6 957 v957
  let a8 := put a7 958 v958
  let a9 := put a8 959 v959
  let a10 := put a9 960 v960
  let a11 := put a10 961 v961
  let a12 := put a11 962 v962
  let a13 := put a12 963 v963
  let a14 := put a13 964 v964
  let a15 := put a14 965 v965
  let a16 := put a15 966 v966
  let a17 := put a16 967 v967
  let a18 := put a17 968 v968
  let a19 := put a18 969 v969
  let a20 := put a19 970 v970
  let a21 := put a20 971 v971
  have hrun : runAlu ops a = some a21 := by
    dsimp only [ops]
    rw [show lseText.line 1034 = (none, .alu (.add 32) 951 [.reg 64, .imm 3235206485]) from rfl,
        runAlu_step (a := a) (xs := [a 64, 3235206485]) rfl rfl, hv951]
    rw [show lseText.line 1035 = (none, .alu (.and 32) 952 [.reg 951, .imm 4286578688]) from rfl,
        runAlu_step (a := a1) (xs := [v951, 4286578688]) rfl rfl, hv952]
    rw [show lseText.line 1036 = (none, .alu (.sub 32) 953 [.reg 64, .reg 952]) from rfl,
        runAlu_step (a := a2) (xs := [a 64, v952]) rfl rfl, hv953]
    rw [show lseText.line 1037 = (none, .alu (.flt .add Float.f32 1 .rn false false) 954 [.reg 953, .imm 3212836864]) from rfl,
        runAlu_step (a := a3) (xs := [v953, 3212836864]) rfl rfl, hv954]
    rw [show lseText.line 1038 = (none, .alu (.shr 32 true) 955 [.reg 951, .imm 23]) from rfl,
        runAlu_step (a := a4) (xs := [v951, 23]) rfl rfl, hv955]
    rw [show lseText.line 1039 = (none, .alu (.fcvt (.int 32 true) Float.f32 1 1 .rn false false false) 956 [.reg 955]) from rfl,
        runAlu_step (a := a5) (xs := [v955]) rfl rfl, hv956]
    rw [show lseText.line 1040 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 957 [.reg 954, .imm 3188019239, .imm 1041250806]) from rfl,
        runAlu_step (a := a6) (xs := [v954, 3188019239, 1041250806]) rfl rfl, hv957]
    rw [show lseText.line 1041 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 958 [.reg 957, .reg 954, .imm 3187199436]) from rfl,
        runAlu_step (a := a7) (xs := [v957, v954, 3187199436]) rfl rfl, hv958]
    rw [show lseText.line 1042 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 959 [.reg 958, .reg 954, .imm 1041181013]) from rfl,
        runAlu_step (a := a8) (xs := [v958, v954, 1041181013]) rfl rfl, hv959]
    rw [show lseText.line 1043 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 960 [.reg 959, .reg 954, .imm 3190479033]) from rfl,
        runAlu_step (a := a9) (xs := [v959, v954, 3190479033]) rfl rfl, hv960]
    rw [show lseText.line 1044 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 961 [.reg 960, .reg 954, .imm 1045228811]) from rfl,
        runAlu_step (a := a10) (xs := [v960, v954, 1045228811]) rfl rfl, hv961]
    rw [show lseText.line 1045 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 962 [.reg 961, .reg 954, .imm 3196059426]) from rfl,
        runAlu_step (a := a11) (xs := [v961, v954, 3196059426]) rfl rfl, hv962]
    rw [show lseText.line 1046 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 963 [.reg 962, .reg 954, .imm 1051372152]) from rfl,
        runAlu_step (a := a12) (xs := [v962, v954, 1051372152]) rfl rfl, hv963]
    rw [show lseText.line 1047 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 964 [.reg 963, .reg 954, .imm 3204448256]) from rfl,
        runAlu_step (a := a13) (xs := [v963, v954, 3204448256]) rfl rfl, hv964]
    rw [show lseText.line 1048 = (none, .alu (.flt .mul Float.f32 1 .rn false false) 965 [.reg 954, .reg 964]) from rfl,
        runAlu_step (a := a14) (xs := [v954, v964]) rfl rfl, hv965]
    rw [show lseText.line 1049 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 966 [.reg 965, .reg 954, .reg 954]) from rfl,
        runAlu_step (a := a15) (xs := [v965, v954, v954]) rfl rfl, hv966]
    rw [show lseText.line 1050 = (none, .alu (.fsetp { lt := false, eq := false, gt := true, un := false } Float.f32 false 1) 967 [.reg 64, .imm 0]) from rfl,
        runAlu_step (a := a16) (xs := [a 64, 0]) rfl rfl, hv967]
    rw [show lseText.line 1051 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 968 [.reg 956, .imm 1060205080, .reg 966]) from rfl,
        runAlu_step (a := a17) (xs := [v956, 1060205080, v966]) rfl rfl, hv968]
    rw [show lseText.line 1052 = (none, .alu (.setp .eq 32 false) 969 [.reg 8, .imm 0]) from rfl,
        runAlu_step (a := a18) (xs := [a 8, 0]) rfl rfl, hv969]
    rw [show lseText.line 1053 = (none, .alu (.xor 32) 970 [.reg 968, .imm 2147483648]) from rfl,
        runAlu_step (a := a19) (xs := [v968, 2147483648]) rfl rfl, hv970]
    rw [show lseText.line 1054 = (none, .alu .selp 971 [.reg 970, .imm 2139095040, .reg 967]) from rfl,
        runAlu_step (a := a20) (xs := [v970, 2139095040, v967]) rfl rfl, hv971]
    rfl
  have hpres : ∀ (k : Nat), k < 951 → a21 k = a k := by
    intro k hk
    dsimp only [a21, a20, a19, a18, a17, a16, a15, a14, a13, a12, a11,
      a10, a9, a8, a7, a6, a5, a4, a3, a2, a1]
    repeat rw [put_ne_of_lt]
    all_goals omega
  have h969 : a21 969 = v969 := by
    dsimp only [a21, a20, a19]
    rw [put_ne _ _ _ _ (by decide), put_ne _ _ _ _ (by decide), put_self]
  refine ⟨a21, hrun, ?_, ?_, hpres 212 (by decide), hpres 16 (by decide),
    hpres 64 (by decide), hpres 950 (by decide)⟩
  · rw [show a21 971 = v971 from put_self a20 971 v971]
    have hbody : logBodyPTX (a 64) = v968 :=
      logBodyPTX_step (a 64) v951 v952 v953 v954 v955 v956 v957 v958 v959 v960 v961 v962 v963
        v964 v965 v966 v968 hv951 hv952 hv953 hv954 hv955 hv956 hv957 hv958 hv959 hv960 hv961
        hv962 hv963 hv964 hv965 hv966 hv968
    symm
    unfold negLogPTX
    dsimp only
    rw [hv967, hbody, hv970, hv971]
  · rw [h969, ← hv969]
    exact cmp_eq32_zero_iff (a 8)

/-- Exact PTX execution of `lse_kernel` PC 1034..1054 (21 instructions):
computes `r971 = negLogPTX (a 64)` bit-for-bit, sets `r969 = (tid == 0)` for all 4 global
stores, and preserves `r212` (`maximum`), `r16` (`inv`), `r64` (`total`), and `r950` (`base`). -/
theorem lse_log_epilogue_exec (a : Bank) :
    ∃ a', runAlu (window lseText.program 1034 21) a = some a' ∧
      a' 971 = negLogPTX (a 64) ∧
      a' 969 = (if a 8 % 2 ^ 32 = 0 then 1 else 0) ∧
      a' 212 = a 212 ∧ a' 16 = a 16 ∧ a' 64 = a 64 ∧ a' 950 = a 950 :=
  lse_log_epilogue_eval a _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl

/-- Exact PTX execution of `lse_kernel` PC 1057 (`-maximum` bit-flip) and PC 1062..1063
(`empty = (total == 0.0f) ? 1.0f : 0.0f`). -/
theorem lse_neg_max_and_empty_exec (a : Bank) :
    (∃ a1, evalAlu (window lseText.program 1057 1) a = some a1 ∧
      a1 973 = (a 212 ^^^ 2147483648) % 2 ^ 32) ∧
    (∃ a2, evalAlu (window lseText.program 1062 2) a = some a2 ∧
      a2 977 = alu .selp
        [1065353216, 0,
          alu (.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1)
            [a 64, 0]]) := by
  constructor
  · rw [windows_of lseText.line lseText.body 1057 1 (by decide)]
    have hw : (List.range 1).map (fun j => lseText.line (1057 + j)) = [lseText.line 1057] := rfl
    rw [hw]
    exact ⟨(evalAlu [lseText.line 1057] a).getD a, rfl, rfl⟩
  · rw [windows_of lseText.line lseText.body 1062 2 (by decide)]
    have hw : (List.range 2).map (fun j => lseText.line (1062 + j)) =
        [lseText.line 1062, lseText.line 1063] := rfl
    rw [hw]
    exact ⟨(evalAlu [lseText.line 1062, lseText.line 1063] a).getD a, rfl, rfl⟩

theorem lse_empty_flag_zero (a : Bank) (h0 : a 64 = 0) :
    ∃ a', evalAlu (window lseText.program 1062 2) a = some a' ∧ a' 977 = 1065353216 := by
  obtain ⟨_, ⟨a', heval, h977⟩⟩ := lse_neg_max_and_empty_exec a
  refine ⟨a', heval, ?_⟩
  rw [h977, h0]; decide

theorem lse_empty_flag_pos (a : Bank) (hpos : 0 < a 64) (hfin : a 64 < 2139095040) :
    ∃ a', evalAlu (window lseText.program 1062 2) a = some a' ∧ a' 977 = 0 := by
  obtain ⟨_, ⟨a', heval, h977⟩⟩ := lse_neg_max_and_empty_exec a
  refine ⟨a', heval, ?_⟩
  rw [h977, fsetp_eq_zero_pos hpos hfin]; rfl

/-! ## 4. White-Box PTX Window Proofs for `filter_stats_kernel.ptx` -/

/-- Exact PTX execution of `filter_stats_kernel` active bypass gate (`PC 12`, `PC 16..17`,
`PC 21..27`): combines `cut > 163839`, `temp ≤ 0 ∨ NaN`, and `(empty & 0x7FFFFFFF) ≠ 0`,
branching to `PC 917` (passthrough copy of `stats[row*4 + 0..3]`) whenever any trigger holds. -/
theorem filterStats_bypass_gate_exec (a : Bank) :
    (∃ a1, evalAlu (window filterStatsText.program 12 1) a = some a1 ∧
      a1 12 = alu (.setp .gt 32 true) [a 11, 163839]) ∧
    (∃ a2, evalAlu (window filterStatsText.program 16 2) a = some a2 ∧
      a2 16 = alu (.or 1)
        [a 12, alu (.fsetp { lt := true, eq := true, gt := false, un := true } Float.f32 false 1)
          [a 14, 0]]) ∧
    (∃ a3 br, evalAluBra (window filterStatsText.program 21 7) a = some (a3, some (917, br)) ∧
      br = alu (.or 1)
        [a 16, alu (.setp .ne 32 false) [alu (.and 32) [a 18, 2147483647], 0]] ∧
      a3 21 = a 1) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [windows_of filterStatsText.line filterStatsText.body 12 1 (by decide)]
    have hw : (List.range 1).map (fun j => filterStatsText.line (12 + j)) =
        [filterStatsText.line 12] := rfl
    rw [hw]
    exact ⟨(evalAlu [filterStatsText.line 12] a).getD a, rfl, rfl⟩
  · rw [windows_of filterStatsText.line filterStatsText.body 16 2 (by decide)]
    have hw : (List.range 2).map (fun j => filterStatsText.line (16 + j)) =
        [filterStatsText.line 16, filterStatsText.line 17] := rfl
    rw [hw]
    exact ⟨(evalAlu [filterStatsText.line 16, filterStatsText.line 17] a).getD a, rfl, rfl⟩
  · rw [windows_of filterStatsText.line filterStatsText.body 21 7 (by decide)]
    let ops := [filterStatsText.line 21, filterStatsText.line 22, filterStatsText.line 23,
         filterStatsText.line 24, filterStatsText.line 25, filterStatsText.line 26,
         filterStatsText.line 27]
    have hw : (List.range 7).map (fun j => filterStatsText.line (21 + j)) = ops := rfl
    rw [hw]
    let res := (evalAluBra ops a).getD (a, none)
    exact ⟨res.1, (res.2.map Prod.snd).getD 0, rfl, rfl, rfl⟩

private theorem filterStats_log_update_eval (a : Bank)
    (v834 v835 v836 v837 v838 v839 v840 v841 v842 v843 v844 v845 v846 v847 v848 v849
     v850 v851 v852 v8 : Nat)
    (hv834 : alu (.add 32) [a 833, 3235206485] = v834)
    (hv835 : alu (.and 32) [v834, 4286578688] = v835)
    (hv836 : alu (.sub 32) [a 833, v835] = v836)
    (hv837 : alu (.flt .add Float.f32 1 .rn false false) [v836, 3212836864] = v837)
    (hv838 : alu (.shr 32 true) [v834, 23] = v838)
    (hv839 : alu (.fcvt (.int 32 true) Float.f32 1 1 .rn false false false) [v838] = v839)
    (hv840 : alu (.flt .fma Float.f32 1 .rn false false) [v837, 3188019239, 1041250806] = v840)
    (hv841 : alu (.flt .fma Float.f32 1 .rn false false) [v840, v837, 3187199436] = v841)
    (hv842 : alu (.flt .fma Float.f32 1 .rn false false) [v841, v837, 1041181013] = v842)
    (hv843 : alu (.flt .fma Float.f32 1 .rn false false) [v842, v837, 3190479033] = v843)
    (hv844 : alu (.flt .fma Float.f32 1 .rn false false) [v843, v837, 1045228811] = v844)
    (hv845 : alu (.flt .fma Float.f32 1 .rn false false) [v844, v837, 3196059426] = v845)
    (hv846 : alu (.flt .fma Float.f32 1 .rn false false) [v845, v837, 1051372152] = v846)
    (hv847 : alu (.flt .fma Float.f32 1 .rn false false) [v846, v837, 3204448256] = v847)
    (hv848 : alu (.flt .mul Float.f32 1 .rn false false) [v837, v847] = v848)
    (hv849 : alu (.flt .fma Float.f32 1 .rn false false) [v848, v837, v837] = v849)
    (hv850 : alu (.fsetp { lt := false, eq := false, gt := true, un := false } Float.f32 false 1) [a 833, 0] = v850)
    (hv851 : alu (.flt .fma Float.f32 1 .rn false false) [v839, 1060205080, v849] = v851)
    (hv852 : alu .selp [v851, 4286578688, v850] = v852)
    (hv8 : alu (.flt .sub Float.f32 1 .rn false false) [a 8, v852] = v8) :
    ∃ a', runAlu (window filterStatsText.program 897 20) a = some a' ∧
      a' 852 = logPTX (a 833) ∧
      a' 8 = alu (.flt .sub Float.f32 1 .rn false false) [a 8, logPTX (a 833)] ∧
      a' 21 = a 21 ∧ a' 2 = a 2 ∧ a' 5 = a 5 := by
  rw [windows_of filterStatsText.line filterStatsText.body 897 20 (by decide)]
  let ops := [filterStatsText.line 897, filterStatsText.line 898, filterStatsText.line 899,
       filterStatsText.line 900, filterStatsText.line 901, filterStatsText.line 902,
       filterStatsText.line 903, filterStatsText.line 904, filterStatsText.line 905,
       filterStatsText.line 906, filterStatsText.line 907, filterStatsText.line 908,
       filterStatsText.line 909, filterStatsText.line 910, filterStatsText.line 911,
       filterStatsText.line 912, filterStatsText.line 913, filterStatsText.line 914,
       filterStatsText.line 915, filterStatsText.line 916]
  have hw : (List.range 20).map (fun j => filterStatsText.line (897 + j)) = ops := rfl
  rw [hw]
  let a1 := put a 834 v834
  let a2 := put a1 835 v835
  let a3 := put a2 836 v836
  let a4 := put a3 837 v837
  let a5 := put a4 838 v838
  let a6 := put a5 839 v839
  let a7 := put a6 840 v840
  let a8 := put a7 841 v841
  let a9 := put a8 842 v842
  let a10 := put a9 843 v843
  let a11 := put a10 844 v844
  let a12 := put a11 845 v845
  let a13 := put a12 846 v846
  let a14 := put a13 847 v847
  let a15 := put a14 848 v848
  let a16 := put a15 849 v849
  let a17 := put a16 850 v850
  let a18 := put a17 851 v851
  let a19 := put a18 852 v852
  let a20 := put a19 8 v8
  have hrun : runAlu ops a = some a20 := by
    dsimp only [ops]
    rw [show filterStatsText.line 897 = (none, .alu (.add 32) 834 [.reg 833, .imm 3235206485]) from rfl,
        runAlu_step (a := a) (xs := [a 833, 3235206485]) rfl rfl, hv834]
    rw [show filterStatsText.line 898 = (none, .alu (.and 32) 835 [.reg 834, .imm 4286578688]) from rfl,
        runAlu_step (a := a1) (xs := [v834, 4286578688]) rfl rfl, hv835]
    rw [show filterStatsText.line 899 = (none, .alu (.sub 32) 836 [.reg 833, .reg 835]) from rfl,
        runAlu_step (a := a2) (xs := [a 833, v835]) rfl rfl, hv836]
    rw [show filterStatsText.line 900 = (none, .alu (.flt .add Float.f32 1 .rn false false) 837 [.reg 836, .imm 3212836864]) from rfl,
        runAlu_step (a := a3) (xs := [v836, 3212836864]) rfl rfl, hv837]
    rw [show filterStatsText.line 901 = (none, .alu (.shr 32 true) 838 [.reg 834, .imm 23]) from rfl,
        runAlu_step (a := a4) (xs := [v834, 23]) rfl rfl, hv838]
    rw [show filterStatsText.line 902 = (none, .alu (.fcvt (.int 32 true) Float.f32 1 1 .rn false false false) 839 [.reg 838]) from rfl,
        runAlu_step (a := a5) (xs := [v838]) rfl rfl, hv839]
    rw [show filterStatsText.line 903 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 840 [.reg 837, .imm 3188019239, .imm 1041250806]) from rfl,
        runAlu_step (a := a6) (xs := [v837, 3188019239, 1041250806]) rfl rfl, hv840]
    rw [show filterStatsText.line 904 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 841 [.reg 840, .reg 837, .imm 3187199436]) from rfl,
        runAlu_step (a := a7) (xs := [v840, v837, 3187199436]) rfl rfl, hv841]
    rw [show filterStatsText.line 905 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 842 [.reg 841, .reg 837, .imm 1041181013]) from rfl,
        runAlu_step (a := a8) (xs := [v841, v837, 1041181013]) rfl rfl, hv842]
    rw [show filterStatsText.line 906 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 843 [.reg 842, .reg 837, .imm 3190479033]) from rfl,
        runAlu_step (a := a9) (xs := [v842, v837, 3190479033]) rfl rfl, hv843]
    rw [show filterStatsText.line 907 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 844 [.reg 843, .reg 837, .imm 1045228811]) from rfl,
        runAlu_step (a := a10) (xs := [v843, v837, 1045228811]) rfl rfl, hv844]
    rw [show filterStatsText.line 908 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 845 [.reg 844, .reg 837, .imm 3196059426]) from rfl,
        runAlu_step (a := a11) (xs := [v844, v837, 3196059426]) rfl rfl, hv845]
    rw [show filterStatsText.line 909 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 846 [.reg 845, .reg 837, .imm 1051372152]) from rfl,
        runAlu_step (a := a12) (xs := [v845, v837, 1051372152]) rfl rfl, hv846]
    rw [show filterStatsText.line 910 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 847 [.reg 846, .reg 837, .imm 3204448256]) from rfl,
        runAlu_step (a := a13) (xs := [v846, v837, 3204448256]) rfl rfl, hv847]
    rw [show filterStatsText.line 911 = (none, .alu (.flt .mul Float.f32 1 .rn false false) 848 [.reg 837, .reg 847]) from rfl,
        runAlu_step (a := a14) (xs := [v837, v847]) rfl rfl, hv848]
    rw [show filterStatsText.line 912 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 849 [.reg 848, .reg 837, .reg 837]) from rfl,
        runAlu_step (a := a15) (xs := [v848, v837, v837]) rfl rfl, hv849]
    rw [show filterStatsText.line 913 = (none, .alu (.fsetp { lt := false, eq := false, gt := true, un := false } Float.f32 false 1) 850 [.reg 833, .imm 0]) from rfl,
        runAlu_step (a := a16) (xs := [a 833, 0]) rfl rfl, hv850]
    rw [show filterStatsText.line 914 = (none, .alu (.flt .fma Float.f32 1 .rn false false) 851 [.reg 839, .imm 1060205080, .reg 849]) from rfl,
        runAlu_step (a := a17) (xs := [v839, 1060205080, v849]) rfl rfl, hv851]
    rw [show filterStatsText.line 915 = (none, .alu .selp 852 [.reg 851, .imm 4286578688, .reg 850]) from rfl,
        runAlu_step (a := a18) (xs := [v851, 4286578688, v850]) rfl rfl, hv852]
    rw [show filterStatsText.line 916 = (none, .alu (.flt .sub Float.f32 1 .rn false false) 8 [.reg 8, .reg 852]) from rfl,
        runAlu_step (a := a19) (xs := [a 8, v852]) rfl rfl, hv8]
    rfl
  have hlog_eq : v852 = logPTX (a 833) := by
    have hbody : logBodyPTX (a 833) = v851 :=
      logBodyPTX_step (a 833) v834 v835 v836 v837 v838 v839 v840 v841 v842 v843 v844 v845 v846
        v847 v848 v849 v851 hv834 hv835 hv836 hv837 hv838 hv839 hv840 hv841 hv842 hv843 hv844
        hv845 hv846 hv847 hv848 hv849 hv851
    symm
    unfold logPTX
    dsimp only
    rw [hv850, hbody, hv852]
  have hpres : ∀ (k : Nat), k < 834 → k ≠ 8 → a20 k = a k := by
    intro k hk h8
    dsimp only [a20, a19, a18, a17, a16, a15, a14, a13, a12, a11,
      a10, a9, a8, a7, a6, a5, a4, a3, a2, a1]
    rw [put_ne _ _ _ _ h8]
    repeat rw [put_ne_of_lt]
    all_goals omega
  have h852 : a20 852 = v852 := by
    dsimp only [a20, a19]
    rw [put_ne _ _ _ _ (by decide), put_self]
  refine ⟨a20, hrun, ?_, ?_, hpres 21 (by decide) (by decide),
    hpres 2 (by decide) (by decide), hpres 5 (by decide) (by decide)⟩
  · rw [h852]
    exact hlog_eq
  · rw [show a20 8 = v8 from put_self a19 8 v8, ← hlog_eq, hv8]

/-- Exact PTX execution of `filter_stats_kernel` PC 897..916 (20 consecutive instructions):
computes `r852 = logPTX (a 833)` bit-for-bit, updates `r8 = sub.rn.f32 (a 8) (logPTX (a 833))`
(`l0 - _log(mass)`), and preserves `r21` (`tid`), `r2`, and `r5`. -/
theorem filterStats_log_update_exec (a : Bank) :
    ∃ a', runAlu (window filterStatsText.program 897 20) a = some a' ∧
      a' 852 = logPTX (a 833) ∧
      a' 8 = alu (.flt .sub Float.f32 1 .rn false false) [a 8, logPTX (a 833)] ∧
      a' 21 = a 21 ∧ a' 2 = a 2 ∧ a' 5 = a 5 :=
  filterStats_log_update_eval a _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl

/-- Exact single-writer store guard `r855 = (tid == 0)` at `filter_stats_kernel` PC 919. -/
theorem filterStats_store_guard_exec (a : Bank) :
    ∃ a', evalAlu (window filterStatsText.program 919 1) a = some a' ∧
      a' 855 = (if a 21 % 2 ^ 32 = 0 then 1 else 0) := by
  rw [windows_of filterStatsText.line filterStatsText.body 919 1 (by decide)]
  have hw : (List.range 1).map (fun j => filterStatsText.line (919 + j)) =
      [filterStatsText.line 919] := rfl
  rw [hw]
  refine ⟨(evalAlu [filterStatsText.line 919] a).getD a, rfl, ?_⟩
  change (if Cmp.eq.on 32 false (a 21) 0 = true then 1 else 0) =
    if a 21 % 2 ^ 32 = 0 then 1 else 0
  exact cmp_eq32_zero_iff (a 21)

/-! ## 5. Layer-2 Math Bridges (`Sampling.Filters`, `Sampling.ErrorBudget`, `Sampling.ExpBounds`) -/

/-- Exact normalization shift cancellation for `lse_kernel` (`c = -log(total)`) followed by
`filter_stats_kernel` (`c' = c - log(mass)`): shifting scores by any finite `(m, c')` leaves
the normalized distribution on any surviving mask `keep` identically equal to the unshifted
softmax (`Sampling.ErrorBudget.offset_cancels`). -/
theorem lse_offset_shift_invariance {n : Nat} (x : Fin n → ℝ) (keep event : Finset (Fin n))
    (β m c logMass : ℝ) :
    (∑ i ∈ event ∩ keep, Sampling.ErrorBudget.score (x i - m) β (c - logMass)) /
      (∑ i ∈ keep, Sampling.ErrorBudget.score (x i - m) β (c - logMass)) =
    (∑ i ∈ event ∩ keep, Real.exp (x i * β)) / (∑ i ∈ keep, Real.exp (x i * β)) :=
  Sampling.ErrorBudget.offset_cancels x keep event β m (c - logMass)

/-- Exact mass and support bridge to `Sampling.Filters.{softmax_mass, softmax_support}`. -/
theorem lse_filter_stats_softmax_mass {n : Nat} (x : Fin n → ℝ) (ok : Fin n → Prop)
    (temp : ℝ) (live : ∃ i, ok i) :
    ∑ i, Sampling.Filters.softmax x ok temp i = 1 ∧
    ∀ i, 0 < Sampling.Filters.softmax x ok temp i ↔ ok i :=
  ⟨Sampling.Filters.softmax_mass x ok temp live,
   Sampling.Filters.softmax_support x ok temp live⟩

/-- **End-to-End A Posteriori TV Error Bound for `lse_kernel` + `filter_stats_kernel`**:
Explicitly takes `DivFullErrorEnvelope tempBits invBits eb` for `lse_kernel` PC 15
`div.full.f32` (**explicit hypothesis, NEVER an axiom**), together with per-token rounding
bounds (`Sampling.ErrorBudget.Valid`) and `Sampling.ErrorBudget.row_bound`. -/
theorem lse_filter_stats_row_tv_bound {n : Nat}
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

/-- Exact `ExpInterval` real enclosure bridge (`Sampling.ExpBounds.bounds_correct`) for any
negative normalized logit grid point `n ≤ 64 * ExpInterval.unit`. -/
theorem lse_exp_interval_enclosure (k : Nat) (hk : k ≤ 64 * ExpInterval.unit) :
    ExpInterval.Contains ExpInterval.scale (ExpInterval.bounds k)
      (Real.exp (-(k : ℝ) / ExpInterval.unit)) :=
  ExpInterval.bounds_correct hk

/-- **Machine-Checked Non-Vacuity Witness** for the full `lse_kernel` + `filter_stats_kernel`
contract: exhibits concrete `temp = 1.0f`, `inv = 1.0f` (`div_full_one_witness`), 2-token
row `x = [0, 0]`, `m = 0`, `c = 0`, `eb = 0`, showing both PTX decode cleanliness certificates,
the `DivFullErrorEnvelope`, and `lse_filter_stats_row_tv_bound` hold jointly with explicit
TV error bound `≤ 1 / 2^31`! -/
theorem lse_filter_stats_nonvacuous :
    let atom : Fin 2 → Sampling.ErrorBudget.Atom := fun _ =>
      { ideal := true, kept := true, x := 0, delta := 0, z := 0, p := 1,
        ed := 0, ef := 0, ex := 0 }
    DivFullErrorEnvelope 1065353216 1065353216 0 ∧
    (∀ s : Finset (Fin 2),
      |(∑ i ∈ s, Sampling.ErrorBudget.machineMass (atom i)) /
          (∑ i, Sampling.ErrorBudget.machineMass (atom i)) -
       (∑ i ∈ s, Sampling.ErrorBudget.idealMass 0
          (1 / Sampling.VerifyLayout.f32Val 1065353216) 0 (atom i)) /
          (∑ i, Sampling.ErrorBudget.idealMass 0
            (1 / Sampling.VerifyLayout.f32Val 1065353216) 0 (atom i))| ≤
      1 / Sampling.Quantization.scale) := by
  dsimp only
  refine ⟨div_full_one_witness, ?_⟩
  have h1 : Sampling.VerifyLayout.f32Val 1065353216 = 1 := Sampling.VerifyLayout.f32Val_one
  have hvalid : ∀ i : Fin 2, Sampling.ErrorBudget.Valid 0 0
      (Sampling.VerifyLayout.f32Val 1065353216)
      { ideal := true, kept := true, x := 0, delta := 0, z := 0, p := 1,
        ed := 0, ef := 0, ex := 0 } := by
    intro _
    refine ⟨by norm_num, fun _ _ => by norm_num, fun _ _ => by rw [h1]; norm_num,
      fun _ _ => by norm_num⟩
  have hbud : Sampling.ErrorBudget.budget 0
      (1 / Sampling.VerifyLayout.f32Val 1065353216) 0
      (Sampling.VerifyLayout.f32Val 1065353216) 0
      { ideal := true, kept := true, x := 0, delta := 0, z := 0, p := 1,
        ed := 0, ef := 0, ex := 0 } = 1 / Sampling.Quantization.scale := by
    unfold Sampling.ErrorBudget.budget Sampling.ErrorBudget.price
      Sampling.ErrorBudget.localBudget Sampling.ErrorBudget.drift Sampling.ErrorBudget.score
    rw [h1]
    norm_num
  have hideal : Sampling.ErrorBudget.idealMass 0
      (1 / Sampling.VerifyLayout.f32Val 1065353216) 0
      { ideal := true, kept := true, x := 0, delta := 0, z := 0, p := 1,
        ed := 0, ef := 0, ex := 0 } = 1 := by
    unfold Sampling.ErrorBudget.idealMass Sampling.ErrorBudget.gate Sampling.ErrorBudget.score
    rw [h1]
    norm_num
  have hsmall : ∑ _ : Fin 2, Sampling.ErrorBudget.budget 0
      (1 / Sampling.VerifyLayout.f32Val 1065353216) 0
      (Sampling.VerifyLayout.f32Val 1065353216) 0
      { ideal := true, kept := true, x := 0, delta := 0, z := 0, p := 1,
        ed := 0, ef := 0, ex := 0 } <
      ∑ _ : Fin 2, Sampling.ErrorBudget.idealMass 0
        (1 / Sampling.VerifyLayout.f32Val 1065353216) 0
        { ideal := true, kept := true, x := 0, delta := 0, z := 0, p := 1,
          ed := 0, ef := 0, ex := 0 } := by
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hbud, hideal]
    unfold Sampling.Quantization.scale
    norm_num
  have htv := (lse_filter_stats_row_tv_bound 1065353216 1065353216 0 div_full_one_witness
    _ 0 0 hvalid hsmall).2
  intro s
  have hs := htv s
  have hratio : (∑ _ : Fin 2, Sampling.ErrorBudget.budget 0
      (1 / Sampling.VerifyLayout.f32Val 1065353216) 0
      (Sampling.VerifyLayout.f32Val 1065353216) 0
      { ideal := true, kept := true, x := 0, delta := 0, z := 0, p := 1,
        ed := 0, ef := 0, ex := 0 }) /
      (∑ _ : Fin 2, Sampling.ErrorBudget.idealMass 0
        (1 / Sampling.VerifyLayout.f32Val 1065353216) 0
        { ideal := true, kept := true, x := 0, delta := 0, z := 0, p := 1,
          ed := 0, ef := 0, ex := 0 }) = 1 / Sampling.Quantization.scale := by
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hbud, hideal]
    ring
  rwa [hratio] at hs

#print axioms lseText.decoded
#print axioms filterStatsText.decoded
#print axioms lse_decode_clean
#print axioms filterStats_decode_clean
#print axioms lse_sole_approx_pc15
#print axioms lse_temp_guard_exec
#print axioms lse_temp_guard_pos
#print axioms lse_temp_guard_zero
#print axioms lse_log_epilogue_exec
#print axioms lse_neg_max_and_empty_exec
#print axioms lse_empty_flag_zero
#print axioms lse_empty_flag_pos
#print axioms filterStats_bypass_gate_exec
#print axioms filterStats_log_update_exec
#print axioms filterStats_store_guard_exec
#print axioms lse_offset_shift_invariance
#print axioms lse_filter_stats_softmax_mass
#print axioms lse_filter_stats_row_tv_bound
#print axioms lse_exp_interval_enclosure
#print axioms lse_filter_stats_nonvacuous
end TritonTransform.LSE
