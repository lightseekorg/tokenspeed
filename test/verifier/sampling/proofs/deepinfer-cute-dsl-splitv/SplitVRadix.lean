import SplitVText.Kit
import SplitVText.RadixHistD0
import SplitVText.RadixReduceD0
import SplitVText.RadixHistD1
import SplitVText.RadixReduceD1
import SplitVText.RadixHistD2
import SplitVText.RadixReduceD2
import Sampling.SplitV
import Sampling.Filters
import Sampling.MinP
import Sampling.IntegerBounds

/-!
# Split-V Stages 2–7 (`radix_hist_chunk` ×3 & `radix_reduce` ×3) Verification (`SplitVRadix`)

White-box Lachesis 4.37 verification of all 6 radix selection kernels (`D0`, `D1`, `D2`,
`sm_103a`, `.reqntid 256, 1, 1`, `V = 163840`, `CHUNK_V = 16384`, `S = 10`, `P = 2`
privatized digit-0 smem histograms):

1. **Hardware Batch-Invariance & Exact Division (`sregs`, `div.rn`)**:
   - All 3 histogram kernels have `sregs = [.ctaid .x, .ctaid .y, .tid .x]` (never read `nctaid.x`);
   - All 3 reduce kernels have `sregs = [.ctaid .x, .tid .x]` (never read `nctaid.x`),
     zero atomics, zero `div.approx`, and exact IEEE-754 `div.rn` at PC `642 / 1010 / 981`.
2. **All-192 Unrolled Elements `-22.0f` Skip-Masses-Only Certificate (`radixHist_all3_neg22_counts_unconditional`)**:
   - Single-pass kernel-checked automaton across ALL 3 histogram kernels (`64 × 3 = 192` unrolled
     elements, `128 × 3 = 384` shared atomics) proving that EVERY `counts` atomic
     (`atom.shared.add.u32 [slot+0], 1`) executes **UNCONDITIONALLY BEFORE** the `-22.0f`
     (`0xC1B00000 = 3249537024`) `fsetp.leu` compare, and that the compare branches **DIRECTLY
     PAST** only the `ex2.approx` + quantization + `+8192` + `masses` atomic (`slot + 8192`).
   - Exact IEEE-754 decoding proving bit pattern `3249537024 = -22.0`, bridged to
     `Sampling.SplitV.{exp_neg22_mul_scale_lt_two_thirds, exp_skip_mass_zero_approx}`:
     skipping `masses` when `z ≤ -22` changes ZERO integer histogram bits even with 50%
     `ex2.approx` headroom!
3. **`upper * k < topBudget` Top-P Skip (`radixHistD0_upper_k_skip_exec`)**:
   - Pins `radixHistD0` PC `274..283`, evaluates the 64-bit comparison via `project`, and
     bridges to `Sampling.IntegerBounds.skip_p`.
4. **2-Way Privatized Digit-0 Smem Merge (`radixHistD0_priv2_merge_exact`)**:
   - Pins `radixHistD0` PC `3648..3669` (`bar.sync`, `+0/+4096` counts merge,
     `+8192/+12288` masses merge, stride `4096 = 1024 * 4`), bridged to
     `Sampling.SplitV.{privatized_hist_merge_exact, chunkSum_no_wrap, foldU32_eq_sum}` (`S = 10, P = 2`).
5. **Min-P Floor Reduction & Min-P-Only Path (`radixReduceD0_minp_only_windows`, `radixReduceD0_minp_spec`)**:
   - Pins `radixReduceD0` PC `21..27`, `94..96`, and `116..126` (`FLAG_NEED_MINP = 16`,
     `any_rem == 0 → -inf`, Min-P-only `run_radix = false` setting `rf[4]`, `ru[6] = 163840`,
     `ru[7] = 163840`, `flags |= 4` (`FLAG_NEED_RETAINED`)), bridged to `Sampling.Filters.minP`
     and `Sampling.MinP`.
6. **Sortable FP32 `_key` Order-Reversing Bijection & 3-Pass `10+11+11` Radix Exactness**:
   - Matches `radixHistD0` PC `429..434` and `radixHistD1` PC `104..107` bit-for-bit, proves
     exact descending order preservation (canonicalizing `-0.0 = +0.0 → 0x7FFFFFFF`) by
     structural induction on bit-width, exact `10 + 11 + 11 = 32`-bit recomposition, and
     bridges to `Sampling.IntegerBounds.{crossing, filter_intersection, skip_p}` and
     `Sampling.SplitV.sum_chunkSum_eq_total`.
-/

namespace SplitV.Radix
open Lachesis Lachesis.Front Finset

/-! ## 1. Metadata, Hardware Batch-Invariance (`sregs`), and Exact `div.rn` -/

def isDivRnF32 : Op → Bool
  | (none, .alu (.flt .div _ 1 .rn false false) _ _) => true
  | _ => false

theorem radix_all6_metadata_and_no_nctaid :
    radixHistD0.program.body.length = 3708 ∧
    radixReduceD0.program.body.length = 677 ∧
    radixHistD1.program.body.length = 2433 ∧
    radixReduceD1.program.body.length = 1043 ∧
    radixHistD2.program.body.length = 2433 ∧
    radixReduceD2.program.body.length = 1014 ∧
    radixHistD0.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
    radixHistD1.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
    radixHistD2.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
    radixReduceD0.program.sregs = [.ctaid .x, .tid .x] ∧
    radixReduceD1.program.sregs = [.ctaid .x, .tid .x] ∧
    radixReduceD2.program.sregs = [.ctaid .x, .tid .x] ∧
    matchingPCs isDivRnF32 radixReduceD0.program.body = [642] ∧
    matchingPCs isDivRnF32 radixReduceD1.program.body = [1010] ∧
    matchingPCs isDivRnF32 radixReduceD2.program.body = [981] := by
  refine ⟨by rw [radixHistD0.body, List.length_map, List.length_range],
    by rw [radixReduceD0.body, List.length_map, List.length_range],
    by rw [radixHistD1.body, List.length_map, List.length_range],
    by rw [radixReduceD1.body, List.length_map, List.length_range],
    by rw [radixHistD2.body, List.length_map, List.length_range],
    by rw [radixReduceD2.body, List.length_map, List.length_range],
    rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
  · rw [matchingPCs_of_body radixReduceD0.line radixReduceD0.body]; decide +kernel
  · rw [matchingPCs_of_body radixReduceD1.line radixReduceD1.body]; decide +kernel
  · rw [matchingPCs_of_body radixReduceD2.line radixReduceD2.body]; decide +kernel

/-! ## 2. All-192 Unrolled Elements `-22.0f` Skip-Masses-Only Automaton Proof -/

/-- Exact IEEE-754 binary32 bit word for `-22.0f` (`0xC1B00000 = 3249537024`). -/
def neg22Bits : Nat := 3249537024

/-- Recognizes `fsetp.leu.f32 pred, z, -22.0f` (`0xC1B00000`), returning `some pred`. -/
def matchNeg22Cmp : Op → Option Reg
  | (none, .alu (.fsetp { lt := true, eq := true, gt := false, un := true } _ false 1)
      pred [_, .imm 3249537024]) => some pred
  | _ => none

/-- Recognizes `atom.shared.add.u32 dst, [slot + 0], 1` (`counts` increment), returning `some slot`. -/
def matchCountsAtom : Op → Option Reg
  | (none, .atom _ (.sp .shared) 4 (.alu (.add 32)) _ (.disp slot 32 0) [.imm 1]) => some slot
  | _ => none

/-- Recognizes `add.u32 massReg, slot, 8192` (`masses` shared-memory table offset). -/
def matchAdd8192 (slot : Reg) : Op → Option Reg
  | (none, .alu (.add 32) massReg [.reg r, .imm 8192]) => if r == slot then some massReg else none
  | _ => none

/-- Recognizes `atom.shared.add.u32 dst, [massReg + 0], weight` (`masses` increment). -/
def matchMassesAtom (massReg : Reg) : Op → Bool
  | (none, .atom _ (.sp .shared) 4 (.alu (.add 32)) _ (.disp r 32 0) [.reg _]) => r == massReg
  | _ => false

/-- True iff `op` contains a `-22.0f` comparison. -/
def isNeg22Cmp (op : Op) : Bool := (matchNeg22Cmp op).isSome

/-- Automaton state for single-pass verification that every unrolled histogram update
executes `counts` (`+0`) unconditionally BEFORE the `-22.0f` compare, and that the `-22.0f`
compare branches directly to `massesAtomPC + 1`, skipping ONLY the `masses` (`+8192`) path. -/
inductive Neg22State where
  | idle
  | sawCounts (slot : Reg)
  | sawNeg22 (slot pred : Reg)
  | sawBra (slot target : Reg)
  | sawAdd8192 (massReg target : Reg)
  | bad
  deriving DecidableEq

def neg22Step (st : Neg22State × Nat) (op : Op) (pc : Nat) : Neg22State × Nat :=
  let (s, pairs) := st
  match s with
  | .bad => (.bad, pairs)
  | .idle =>
    match matchCountsAtom op with
    | some slot => (.sawCounts slot, pairs)
    | none =>
      if isAnyAtom op || isNeg22Cmp op then (.bad, pairs) else (.idle, pairs)
  | .sawCounts slot =>
    match matchNeg22Cmp op with
    | some pred => (.sawNeg22 slot pred, pairs)
    | none =>
      if isAnyAtom op then (.bad, pairs) else (.sawCounts slot, pairs)
  | .sawNeg22 slot pred =>
    match op with
    | (some (p, true), .bra target) =>
      if p == pred then (.sawBra slot target, pairs) else (.bad, pairs)
    | _ => (.bad, pairs)
  | .sawBra slot target =>
    match matchAdd8192 slot op with
    | some massReg => (.sawAdd8192 massReg target, pairs)
    | none =>
      if isAnyAtom op || isNeg22Cmp op then (.bad, pairs) else (.sawBra slot target, pairs)
  | .sawAdd8192 massReg target =>
    if matchMassesAtom massReg op && pc + 1 == target then
      (.idle, pairs + 1)
    else
      (.bad, pairs)

def runNeg22Aux (line : Nat → Op) : Nat → Nat → Neg22State × Nat → Neg22State × Nat
  | 0, _, st => st
  | n + 1, pc, st => runNeg22Aux line n (pc + 1) (neg22Step st (line pc) pc)

def neg22SkipsOnlyMasses (body : List Op) : Bool :=
  let final := (body.zipIdx).foldl (fun st x => neg22Step st x.1 x.2) (.idle, 0)
  final == (.idle, 64)

private theorem foldl_zipIdx_range_eq (line : Nat → Op) (n k : Nat) (st : Neg22State × Nat) :
    (((List.range n).map (fun i => line (k + i))).zipIdx k).foldl
        (fun s x => neg22Step s x.1 x.2) st =
      runNeg22Aux line n k st := by
  induction n generalizing k st with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ_eq_map, List.map_cons, List.zipIdx_cons, List.foldl_cons, Nat.add_zero]
    simp only [List.map_map, Function.comp_def]
    have hshift : (fun x => line (k + (x + 1))) = (fun x => line ((k + 1) + x)) := by
      funext x; congr 1; omega
    rw [hshift]
    exact ih (k + 1) (neg22Step st (line k) k)

theorem neg22SkipsOnlyMasses_of_body {d : KDecoded} {N : Nat} (line : Nat → Op)
    (body : d.body = (List.range N).map line) :
    neg22SkipsOnlyMasses d.body = (runNeg22Aux line N 0 (.idle, 0) == (.idle, 64)) := by
  unfold neg22SkipsOnlyMasses
  rw [body]
  have h := foldl_zipIdx_range_eq line N 0 (.idle, 0)
  simp only [Nat.zero_add] at h
  rw [h]

/-- **All-192 Unrolled Elements Certificate**:
across ALL THREE histogram kernels (`radixHistD0`, `radixHistD1`, `radixHistD2`),
ALL 64 × 3 = 192 unrolled elements satisfy the exact `-22.0f` skip-masses-only discipline:
every `counts` shared atomic (`+0`) precedes the `-22.0f` compare unconditionally, and every
`-22.0f` compare branches directly to `massesAtomPC + 1` (skipping ONLY `masses` at `+8192`),
with ZERO other atomics or `-22.0f` checks anywhere in the 3 kernels! -/
theorem radixHist_all3_neg22_counts_unconditional :
    neg22SkipsOnlyMasses radixHistD0.program.body = true ∧
    neg22SkipsOnlyMasses radixHistD1.program.body = true ∧
    neg22SkipsOnlyMasses radixHistD2.program.body = true ∧
    (matchingPCs isSharedAtom radixHistD0.program.body).length = 128 ∧
    (matchingPCs isSharedAtom radixHistD1.program.body).length = 128 ∧
    (matchingPCs isSharedAtom radixHistD2.program.body).length = 128 ∧
    (matchingPCs isNeg22Cmp radixHistD0.program.body).length = 64 ∧
    (matchingPCs isNeg22Cmp radixHistD1.program.body).length = 64 ∧
    (matchingPCs isNeg22Cmp radixHistD2.program.body).length = 64 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [neg22SkipsOnlyMasses_of_body radixHistD0.line radixHistD0.body]; decide +kernel
  · rw [neg22SkipsOnlyMasses_of_body radixHistD1.line radixHistD1.body]; decide +kernel
  · rw [neg22SkipsOnlyMasses_of_body radixHistD2.line radixHistD2.body]; decide +kernel
  · rw [matchingPCs_of_body radixHistD0.line radixHistD0.body]; decide +kernel
  · rw [matchingPCs_of_body radixHistD1.line radixHistD1.body]; decide +kernel
  · rw [matchingPCs_of_body radixHistD2.line radixHistD2.body]; decide +kernel
  · rw [matchingPCs_of_body radixHistD0.line radixHistD0.body]; decide +kernel
  · rw [matchingPCs_of_body radixHistD1.line radixHistD1.body]; decide +kernel
  · rw [matchingPCs_of_body radixHistD2.line radixHistD2.body]; decide +kernel

/-- Exact IEEE-754 binary32 decoding of `3249537024 = 0xC1B00000`:
sign = `1`, biased exponent = `131` (`2^(131-127) = 16`), fraction = `3 * 2^20`,
value = `-(1 + 3 * 2^20 / 2^23) * 2^(131 - 127) = -22`. -/
theorem ieee754_neg22_bits_exact :
    neg22Bits / 2 ^ 31 = 1 ∧
    (neg22Bits / 2 ^ 23) % 2 ^ 8 = 131 ∧
    neg22Bits % 2 ^ 23 = 3145728 ∧
    -(((1 : ℝ) + (3145728 : ℝ) / (2 ^ 23 : ℝ)) * (2 : ℝ) ^ (131 - 127)) = (-22 : ℝ) := by
  refine ⟨by decide, by decide, by decide, by norm_num⟩

/-- **Layer-2 `-22.0f` Skip Soundness**:
bridges the PTX `-22.0f` (`3249537024`) guard to `Sampling.SplitV.exp_skip_mass_zero_approx`:
whenever `z ≤ -22` and `0 ≤ y ≤ (3/2) * exp(z)` (covering exact `Real.exp` and NVIDIA
`ex2.approx.f32` with >50% relative headroom), `y * 2^31 < 1` and `⌊y * 2^31⌋ = 0`. -/
theorem radixHist_neg22_mass_zero_soundness {z y : ℝ}
    (hz : z ≤ -22) (hy_lo : 0 ≤ y) (hy_hi : y ≤ (3 / 2 : ℝ) * Real.exp z) :
    Real.exp (-22 : ℝ) * (2 ^ 31 : ℝ) < (2 / 3 : ℝ) ∧
    y * (2 ^ 31 : ℝ) < 1 ∧
    Nat.floor (y * (2 ^ 31 : ℝ)) = 0 :=
  ⟨Sampling.SplitV.exp_neg22_mul_scale_lt_two_thirds,
    Sampling.SplitV.exp_skip_mass_zero_approx hz hy_lo hy_hi⟩

/-! ## 3. `upper * k < topBudget` Top-P Skip (`radixHistD0` PC `274..283`) -/

theorem radixHistD0_upper_k_window :
    window radixHistD0.program 274 10 =
      [ (none, .alu (.flt .mul Float.f32 1 .rn false false) 277 [.reg 276, .imm 1325400064]),
        (none, .alu (.flt .rint Float.f32 1 .rp false false) 278 [.reg 277]),
        (none, .alu (.fint 64 64 false Float.f32 .rz false) 279 [.reg 278]),
        (none, .alu (.cvt 64 32 false) 280 [.reg 38]),
        (none, .alu (.mulLo 64) 281 [.reg 279, .reg 280]),
        (none, .alu (.flt .mul Float.f32 1 .rn false false) 282 [.reg 31, .imm 1325400064]),
        (none, .alu (.fint 64 64 false Float.f32 .rz false) 283 [.reg 282]),
        (none, .alu (.add 64) 284 [.reg 283, .imm 1]),
        (none, .alu (.setp .ge 64 false) 285 [.reg 281, .reg 284]),
        (none, .alu .selp 286 [.reg 31, .imm 1065353216, .reg 285]) ] := by
  rw [window_of_body radixHistD0.line radixHistD0.body 274 10 (by decide)]
  rfl

/-- Symbolic PTX execution of the 64-bit integer skip predicate (`PC 277..278`, `281..283`)
bridged to `Sampling.IntegerBounds.skip_p`: whenever `topUpper * k < topBudget floorP`,
the PTX sets `r285 = 0` and relaxes `eff_p` (`r286`) to `1.0f (1065353216)`, which is
sound because any sum of at most `k` weights bounded by `topUpper` stays strictly below
`topBudget floorP`. -/
theorem radixHistD0_upper_k_skip_exec (mem : Memory) (a : Bank)
    (hk : a 38 < 2 ^ 32)
    (hprod : a 279 * a 38 < 2 ^ 64)
    (hfloor : a 283 + 1 < 2 ^ 64)
    (mass : Nat) (hbound : mass ≤ a 279 * a 38)
    (hskip : a 279 * a 38 < Sampling.IntegerBounds.topBudget (a 283)) :
    result (window radixHistD0.program 277 2) mem a 281 = some (a 279 * a 38) ∧
    (a 281 = a 279 * a 38 →
      result (window radixHistD0.program 281 3) mem a 286 = some 1065353216) ∧
    mass < Sampling.IntegerBounds.topBudget (a 283) := by
  have hw1 : window radixHistD0.program 277 2 =
      [ (none, .alu (.cvt 64 32 false) 280 [.reg 38]),
        (none, .alu (.mulLo 64) 281 [.reg 279, .reg 280]) ] := by
    rw [window_of_body radixHistD0.line radixHistD0.body 277 2 (by decide)]; rfl
  have hw2 : window radixHistD0.program 281 3 =
      [ (none, .alu (.add 64) 284 [.reg 283, .imm 1]),
        (none, .alu (.setp .ge 64 false) 285 [.reg 281, .reg 284]),
        (none, .alu .selp 286 [.reg 31, .imm 1065353216, .reg 285]) ] := by
    rw [window_of_body radixHistD0.line radixHistD0.body 281 3 (by decide)]; rfl
  refine ⟨?_, ?_, Sampling.IntegerBounds.skip_p (a 38) (a 279) mass (a 283) hbound hskip⟩
  · rw [hw1]
    have hp : project mem
        [ (none, .alu (.cvt 64 32 false) 280 [.reg 38]),
          (none, .alu (.mulLo 64) 281 [.reg 279, .reg 280]) ] a =
        some (put (put a 280 (a 38)) 281 (a 279 * a 38), none) := by
      rw [project_alu (xs := [a 38]) rfl rfl rfl]
      rw [show AluOp.apply (.cvt 64 32 false) [a 38] = a 38 from cvt_wide hk]
      rw [project_alu (xs := [a 279, a 38]) rfl rfl rfl]
      rw [show AluOp.apply (.mulLo 64) [a 279, a 38] = a 279 * a 38 from mulLo_lt hprod]
      rw [project_nil]
    exact result_of_project hp
  · intro h281
    rw [hw2]
    have hge : alu (.setp .ge 64 false) [a 281, a 283 + 1] = 0 := by
      change (if Lachesis.Cmp.ge.on 64 false (a 281) (a 283 + 1) = true then 1 else 0) = 0
      unfold Lachesis.Cmp.on Lachesis.Cmp.test
      simp only [Bool.false_eq_true, ite_false]
      rw [h281, Nat.mod_eq_of_lt hprod, Nat.mod_eq_of_lt hfloor]
      unfold Sampling.IntegerBounds.topBudget at hskip
      have hnot : ¬ (((a 283 + 1 : Nat) : Int) ≤ ((a 279 * a 38 : Nat) : Int)) := by omega
      simp only [decide_eq_true_eq, ite_eq_right_iff]
      intro h; exact absurd h hnot
    have hp : project mem
        [ (none, .alu (.add 64) 284 [.reg 283, .imm 1]),
          (none, .alu (.setp .ge 64 false) 285 [.reg 281, .reg 284]),
          (none, .alu .selp 286 [.reg 31, .imm 1065353216, .reg 285]) ] a =
        some (put (put (put a 284 (a 283 + 1)) 285 0) 286 1065353216, none) := by
      rw [project_alu (xs := [a 283, 1]) rfl rfl rfl]
      rw [show AluOp.apply (.add 64) [a 283, 1] = a 283 + 1 from add_lt hfloor]
      rw [project_alu (xs := [a 281, a 283 + 1]) rfl rfl rfl]
      rw [show AluOp.apply (.setp .ge 64 false) [a 281, a 283 + 1] = 0 from hge]
      rw [project_alu (xs := [a 31, 1065353216, 0]) rfl rfl rfl, project_nil]
      rfl
    exact result_of_project hp

/-! ## 4. 2-Way Privatized Digit-0 Smem Merge (`radixHistD0` PC `3648..3669`) -/

/-- Decoded 2-way privatized shared-memory merge in `radixHistD0` (`PC 3648..3669`, bucket
group 0; buckets 1..3 repeat at `+1024, +2048, +3072` through `PC 3706`):
- `bar.sync 0` (`3648`) ensures all 8 warps finished shared atomics;
- Copy 0 counts (`+0`) + Copy 1 counts (`+4096 = 1024 * 4`) summed via `add 32` (`3660`)
  and stored to `hist_c` (`3666`);
- Copy 0 masses (`+8192`) + Copy 1 masses (`+12288 = 8192 + 4096`) summed via `add 32`
  (`3663`) and stored to `hist_m` (`3669`) when `eff_p < 1.0f`. -/
theorem radixHistD0_priv2_merge_windows :
    window radixHistD0.program 3648 22 =
      [ (none, .bar (.imm 0) (.imm 0) .sync),
        (none, .alu (.mulWide 32 false) 3134 [.reg 3025, .imm 2048]),
        (none, .alu (.madLo 64) 3135 [.reg 3024, .imm 20480, .reg 3134]),
        (none, .alu (.shl 64) 3136 [.reg 3135, .imm 2]),
        (none, .alu (.add 64) 3137 [.reg 12, .reg 3136]),
        (none, .alu (.add 64) 3138 [.reg 13, .reg 3136]),
        (none, .ld .weak (.sp .shared) 4 [3139] (.disp 331 32 0)),
        (none, .alu (.fsetp { lt := false, eq := true, gt := true, un := true } Float.f32 false 1)
          3140 [.reg 318, .imm 1065353216]),
        (none, .alu .mov 3141 [.imm 0]),
        (some (3140, true), .bra 3659),
        (none, .ld .weak (.sp .shared) 4 [3141] (.disp 331 32 8192)),
        (none, .ld .weak (.sp .shared) 4 [3142] (.disp 331 32 4096)),
        (none, .alu (.add 32) 3143 [.reg 3142, .reg 3139]),
        (some (3140, true), .bra 3664),
        (none, .ld .weak (.sp .shared) 4 [3144] (.disp 331 32 12288)),
        (none, .alu (.add 32) 3141 [.reg 3144, .reg 3141]),
        (none, .alu (.mulWide 32 false) 3145 [.reg 3022, .imm 4]),
        (none, .alu (.add 64) 3146 [.reg 3137, .reg 3145]),
        (none, .st .weak (.sp .global) 4 (.disp 3146 64 0) [.reg 3143]),
        (none, .alu (.add 64) 3147 [.reg 3138, .reg 3145]),
        (some (3140, true), .bra 3670),
        (none, .st .weak (.sp .global) 4 (.disp 3147 64 0) [.reg 3141]) ] := by
  rw [window_of_body radixHistD0.line radixHistD0.body 3648 22 (by decide)]
  rfl

/-- **Layer-2 Privatized Histogram Merge Refinement (`S = 10, P = 2`)**:
merging the 2 privatized smem copies per split via `add 32` (`P = 2`) followed by fixed-order
`s = 0..9` `uint32` accumulation in `radixReduceD0` equals the exact natural bucket sum with
ZERO `uint32` wrap whenever the global bucket total fits in `uint32` (always true for
counts `≤ 163840 < 2^32` and normalized masses `≤ 3e9 < 2^32`). -/
theorem radixHistD0_priv2_merge_exact (priv : Nat → Nat → Nat)
    (hfit : ∑ s ∈ range 10, ∑ p ∈ range 2, priv s p < 2 ^ 32) :
    Sampling.SplitV.foldU32 (fun s => Sampling.SplitV.foldU32 (fun p => priv s p) 2) 10 =
      ∑ s ∈ range 10, ∑ p ∈ range 2, priv s p ∧
    (∀ s < 10, alu (.add 32) [priv s 1, priv s 0] = priv s 0 + priv s 1) := by
  refine ⟨Sampling.SplitV.privatized_hist_merge_exact priv hfit, ?_⟩
  intro s hs
  have hle : ∑ p ∈ range 2, priv s p ≤ ∑ s' ∈ range 10, ∑ p ∈ range 2, priv s' p :=
    Finset.single_le_sum (f := fun s' => ∑ p ∈ range 2, priv s' p)
      (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr hs)
  have h2 : ∑ p ∈ range 2, priv s p = priv s 0 + priv s 1 := by
    simp [Finset.sum_range_succ]
  rw [h2] at hle
  rw [add_lt (by omega), Nat.add_comm]

/-! ## 5. Min-P Floor Reduction & Min-P-Only Path (`radixReduceD0` PC `21..27`, `94..126`) -/

/-- Exact decoded Min-P floor reduction & Min-P-only branch in `radixReduceD0`:
- `PC 21..27`: checks `flags & 16` (`FLAG_NEED_MINP`) and `tid == 0`, reducing `cf[20..29]`
  (`+80..+116`) and `any_rem = ⋁ cu[0..9]` (`+0..+36`) across `s = 0..9`;
- `PC 94..96`: writes `rf[5] = (any_rem == 0) ? -inf (4286578688) : floor`;
- `PC 116..126`: when `run_radix = false` (Min-P-only row), writes `rf[4] = floor`,
  `ru[6] = 163840`, `ru[7] = 163840`, and if `thresh ≠ -inf` sets `flags |= 4`
  (`FLAG_NEED_RETAINED`) before exiting at `PC 126 (bra 675)`. -/
theorem radixReduceD0_minp_only_windows :
    window radixReduceD0.program 21 7 =
      [ (none, .ld .weak (.sp .global) 4 [24] (.disp 23 64 16)),
        (none, .alu (.and 32) 25 [.reg 24, .imm 2]),
        (none, .alu (.and 32) 26 [.reg 24, .imm 16]),
        (none, .alu (.setp .eq 32 false) 27 [.reg 26, .imm 0]),
        (none, .alu (.setp .ne 32 false) 28 [.reg 14, .imm 0]),
        (none, .alu (.or 1) 29 [.reg 28, .reg 27]),
        (some (29, true), .bra 97) ] ∧
    window radixReduceD0.program 94 3 =
      [ (none, .alu (.setp .eq 32 false) 96 [.reg 95, .imm 0]),
        (none, .alu .selp 97 [.imm 4286578688, .reg 93, .reg 96]),
        (none, .st .weak (.sp .global) 4 (.disp 21 64 20) [.reg 97]) ] ∧
    window radixReduceD0.program 116 11 =
      [ (some (114, true), .bra 121),
        (none, .st .weak (.sp .global) 4 (.disp 21 64 16) [.reg 110]),
        (none, .st .weak (.sp .global) 4 (.disp 23 64 24) [.imm 163840]),
        (none, .st .weak (.sp .global) 4 (.disp 23 64 28) [.imm 163840]),
        (none, .alu .mov 105 [.reg 110]),
        (none, .alu (.fsetp { lt := false, eq := true, gt := false, un := true } Float.f32 false 1)
          115 [.reg 105, .imm 4286578688]),
        (some (115, true), .bra 125),
        (none, .alu (.or 32) 116 [.reg 24, .imm 4]),
        (none, .st .weak (.sp .global) 4 (.disp 23 64 16) [.reg 116]),
        (none, .alu (.setp .ne 32 false) 117 [.reg 25, .imm 0]),
        (some (117, true), .bra 675) ] := by
  refine ⟨?_, ?_, ?_⟩
  · rw [window_of_body radixReduceD0.line radixReduceD0.body 21 7 (by decide)]; rfl
  · rw [window_of_body radixReduceD0.line radixReduceD0.body 94 3 (by decide)]; rfl
  · rw [window_of_body radixReduceD0.line radixReduceD0.body 116 11 (by decide)]; rfl

/-- Layer-2 Min-P monotonicity & calibration re-export (`Sampling.Filters.minP`, `Sampling.MinP`):
a token survives `minP` iff its weight is positive and at least `m * max_j w_j`, and in
log-logit space the calibrated `Sampling.MinP.typical` / `Sampling.MinP.cold` bounds hold. -/
theorem radixReduceD0_minp_spec {n : ℕ} (w : Fin n → ℝ) (m : ℝ) (i : Fin n) :
    (Sampling.Filters.minP w m i ↔ 0 < w i ∧ ∀ j, m * w j ≤ w i) ∧
    Real.exp (-(363409 : ℝ) / 524288) < 1 / 2 ∧
    Real.exp (-1) < 2 / 5 :=
  ⟨Iff.rfl, Sampling.MinP.typical, Sampling.MinP.cold⟩

/-! ## 6. Sortable FP32 `_key` Bijection & 3-Pass `10+11+11` Radix Exactness -/

/-- Exact descending 32-bit sortable key used in `radix_hist_chunk` (`D0` PC `429..434`
and `D1` PC `104..107`):
- Negative floats (`u > 0x80000000`): key = `u` (larger negative magnitude → larger key);
- Signed zero (`u = 0x80000000` or `u = 0`): canonicalized to `0x7FFFFFFF`;
- Positive floats (`0 < u < 0x80000000`): key = `u ^^^ 0x7FFFFFFF` (`0x7FFFFFFF - u`,
  larger positive float → smaller key). -/
def sortableKey (u : Nat) : Nat :=
  if u = 0x80000000 then 0x7FFFFFFF
  else if u > 0x80000000 then u
  else u ^^^ 0x7FFFFFFF

/-- Digit-0 (`10`-bit) key extraction matching `radixHistD0` PC `429..434` bit-for-bit. -/
def radixDigit0Ptx (u : Nat) : Nat :=
  if u = 0 ∨ u = 0x80000000 then 511
  else if u > 0x80000000 then u >>> 22
  else (u >>> 22) ^^^ 511

/-- Pins the exact PTX `_key` extraction windows in `radixHistD0` (`PC 429..434`)
and `radixHistD1` (`PC 104..107`). -/
theorem radixHist_sortableKey_ptx_windows :
    window radixHistD0.program 429 6 =
      [ (none, .alu (.setp .gt 32 false) 411 [.reg 357, .imm 2147483648]),
        (none, .alu (.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1)
          412 [.reg 357, .imm 0]),
        (none, .alu (.shr 32 false) 413 [.reg 357, .imm 22]),
        (none, .alu (.xor 32) 414 [.reg 413, .imm 511]),
        (none, .alu .selp 415 [.reg 413, .reg 414, .reg 411]),
        (none, .alu .selp 416 [.imm 511, .reg 415, .reg 412]) ] ∧
    window radixHistD1.program 104 4 =
      [ (none, .alu (.xor 32) 97 [.reg 50, .imm 2147483647]),
        (none, .alu (.setp .gt 32 false) 98 [.reg 50, .imm 2147483648]),
        (none, .alu .selp 99 [.reg 50, .reg 97, .reg 98]),
        (none, .alu (.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1)
          100 [.reg 50, .imm 0]) ] := by
  constructor
  · rw [window_of_body radixHistD0.line radixHistD0.body 429 6 (by decide)]; rfl
  · rw [window_of_body radixHistD1.line radixHistD1.body 104 4 (by decide)]; rfl

/-- Exact bit-level equivalence between the `D0` PTX 10-bit extraction (`radixDigit0Ptx`)
and `sortableKey u >>> 22` for EVERY 32-bit word `u < 2^32`. -/
theorem radixDigit0Ptx_eq_sortableKey_shr22 (u : Nat) :
    radixDigit0Ptx u = sortableKey u >>> 22 := by
  unfold radixDigit0Ptx sortableKey
  by_cases hz : u = 0x80000000
  · subst hz; decide
  · by_cases hz0 : u = 0
    · subst hz0; decide
    · simp only [hz, hz0, or_self, ite_false]
      by_cases hgt : u > 0x80000000
      · simp [hgt]
      · simp only [hgt, ite_false]
        apply Nat.eq_of_testBit_eq
        intro i
        rw [Nat.testBit_xor, Nat.testBit_shiftRight, Nat.testBit_shiftRight, Nat.testBit_xor]
        have hconst : (511 : Nat).testBit i = (0x7FFFFFFF : Nat).testBit (22 + i) := by
          have h511 : (511 : Nat) = 0x7FFFFFFF >>> 22 := rfl
          rw [h511, Nat.testBit_shiftRight]
        rw [hconst]

/-- Exact 3-pass `10 + 11 + 11 = 32`-bit radix decomposition and recomposition:
for every 32-bit key `k < 2^32`, the 3 pass digits
`(d0 = k / 2^22 < 1024, d1 = (k / 2^11) % 2048 < 2048, d2 = k % 2048 < 2048)`
reconstruct `k` uniquely (`d0 * 2^22 + d1 * 2^11 + d2 = k`). -/
theorem radix3_digits_recompose (k : Nat) (hk : k < 2 ^ 32) :
    let d0 := k >>> 22
    let d1 := (k >>> 11) % 2048
    let d2 := k % 2048
    d0 < 1024 ∧ d1 < 2048 ∧ d2 < 2048 ∧
    d0 * 2 ^ 22 + d1 * 2 ^ 11 + d2 = k := by
  dsimp only
  simp only [Nat.shiftRight_eq_div_pow]
  omega

/-- IEEE-754 non-NaN total order on 32-bit bit patterns (`-0.0` and `+0.0` compare equal). -/
def f32Canon (u : Nat) : Nat := if u = 0x80000000 then 0 else u

def f32ValLt (a b : Nat) : Prop :=
  let ca := f32Canon a
  let cb := f32Canon b
  (ca > 0x80000000 ∧ cb < 0x80000000) ∨
  (ca > 0x80000000 ∧ cb > 0x80000000 ∧ ca > cb) ∨
  (ca < 0x80000000 ∧ cb < 0x80000000 ∧ ca < cb)

/-- Structural induction on bit-width proving bitwise complement against `2^n - 1`
equals subtraction `2^n - 1 - u` for every `u < 2^n`. -/
private theorem xor_two_pow_sub_one_eq_sub :
    ∀ n u, u < 2 ^ n → u ^^^ (2 ^ n - 1) = 2 ^ n - 1 - u
  | 0, u, hu => by
    have : u = 0 := by omega
    subst this; rfl
  | n + 1, u, hu => by
    have hq : u / 2 < 2 ^ n := by omega
    have hr : u % 2 < 2 := Nat.mod_lt u (by decide)
    have ih := xor_two_pow_sub_one_eq_sub n (u / 2) hq
    have hpow : 2 ^ (n + 1) - 1 = 2 * (2 ^ n - 1) + 1 := by
      have : 1 ≤ 2 ^ n := Nat.one_le_two_pow
      rw [Nat.pow_succ]; omega
    have hu_eq : u = 2 * (u / 2) + u % 2 := by
      have := Nat.div_add_mod u 2; omega
    have hstep : u ^^^ (2 ^ (n + 1) - 1) = 2 * (u / 2 ^^^ (2 ^ n - 1)) + (1 - u % 2) := by
      apply Nat.eq_of_testBit_eq
      intro i
      cases i with
      | zero =>
        rw [Nat.testBit_xor, Nat.testBit_zero, Nat.testBit_zero, Nat.testBit_zero, hpow]
        have hodd : (2 * (2 ^ n - 1) + 1) % 2 = 1 := by omega
        have hrhs : (2 * (u / 2 ^^^ (2 ^ n - 1)) + (1 - u % 2)) % 2 = 1 - u % 2 := by omega
        rw [hodd, hrhs]
        rcases Nat.mod_two_eq_zero_or_one u with h0 | h1
        · simp [h0]
        · simp [h1]
      | succ j =>
        rw [Nat.testBit_xor, Nat.testBit_succ, Nat.testBit_succ, Nat.testBit_succ, hpow]
        have hd1 : (2 * (2 ^ n - 1) + 1) / 2 = 2 ^ n - 1 := by omega
        have hd2 : (2 * (u / 2 ^^^ (2 ^ n - 1)) + (1 - u % 2)) / 2 =
            u / 2 ^^^ (2 ^ n - 1) := by omega
        rw [hd1, hd2, Nat.testBit_xor]
    rw [hstep, ih]
    omega

/-- **Order-Reversing Bijection Theorem for Sortable FP32 Keys**:
for ALL non-NaN 32-bit floats `a, b < 2^32`,
1. `sortableKey a < sortableKey b ↔ f32ValLt b a` (strictly larger float → strictly smaller
   radix bucket, so ascending radix order `0..2^32-1` is EXACT descending logit order!);
2. `sortableKey a = sortableKey b ↔ f32Canon a = f32Canon b` (bijective up to `-0.0 = +0.0`). -/
theorem sortableKey_order_bijection (a b : Nat) (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) :
    (sortableKey a < sortableKey b ↔ f32ValLt b a) ∧
    (sortableKey a = sortableKey b ↔ f32Canon a = f32Canon b) := by
  have hkey : ∀ u < 2 ^ 32,
      sortableKey u =
        if f32Canon u > 0x80000000 then f32Canon u else 0x7FFFFFFF - f32Canon u := by
    intro u hu
    unfold sortableKey f32Canon
    by_cases hz : u = 0x80000000
    · subst hz; decide
    · simp only [hz, ite_false]
      by_cases hgt : u > 0x80000000
      · simp [hgt]
      · simp only [hgt, ite_false]
        exact xor_two_pow_sub_one_eq_sub 31 u (by omega)
  have hka := hkey a ha
  have hkb := hkey b hb
  have hca_ne : f32Canon a ≠ 0x80000000 := by unfold f32Canon; split <;> omega
  have hcb_ne : f32Canon b ≠ 0x80000000 := by unfold f32Canon; split <;> omega
  have hca_lt : f32Canon a < 2 ^ 32 := by unfold f32Canon; split <;> omega
  have hcb_lt : f32Canon b < 2 ^ 32 := by unfold f32Canon; split <;> omega
  unfold f32ValLt
  rw [hka, hkb]
  constructor <;> split <;> split <;> omega

/-- **Layer-2 Radix Crossing & Filter Intersection Refinement**:
connects the 3-pass radix histogram reduction across `S = 10` splits (`sum_chunkSum_eq_total`)
to `Sampling.IntegerBounds.{crossing, filter_intersection, skip_p}`. -/
theorem splitV_radix_filter_refinement (w : Nat → Nat)
    (floorP before after i k m quota topUpper mass : Nat)
    (hbound : mass ≤ topUpper * k) (hskip : topUpper * k < Sampling.IntegerBounds.topBudget floorP) :
    (∑ s ∈ range 10, Sampling.SplitV.chunkSum w 163840 16384 s = ∑ j ∈ range 163840, w j) ∧
    ((before < Sampling.IntegerBounds.topBudget floorP ∧
        Sampling.IntegerBounds.topBudget floorP ≤ after) ↔
      (before ≤ floorP ∧ floorP < after)) ∧
    (i < Sampling.IntegerBounds.topK (min k m) (before + quota) ↔
      i < k ∧ i < m ∧ i < before + quota) ∧
    mass < Sampling.IntegerBounds.topBudget floorP :=
  ⟨Sampling.SplitV.sum_chunkSum_eq_total w (by decide) (by decide),
    Sampling.IntegerBounds.crossing floorP before after,
    Sampling.IntegerBounds.filter_intersection i k m before quota,
    Sampling.IntegerBounds.skip_p k topUpper mass floorP hbound hskip⟩

/-! ## 7. Concrete Machine-Checked Non-Vacuity Witness -/

/-- Concrete witness verifying:
- `sortableKey (+2.0f) < sortableKey (+1.0f) < sortableKey (+0.0f) = sortableKey (-0.0f) < sortableKey (-1.0f)`;
- `radixDigit0Ptx` matches `sortableKey >>> 22` on every witness;
- `-22.0f` (`0xC1B00000`) gives `⌊exp(-22) * 2^31⌋ = 0`;
- 2-way privatized merge across 10 splits (`priv s p = s + p + 1`) equals exact sum `120`. -/
theorem splitV_radix_nonvacuous :
    sortableKey 0x40000000 < sortableKey 0x3F800000 ∧
    sortableKey 0x3F800000 < sortableKey 0x00000000 ∧
    sortableKey 0x00000000 = sortableKey 0x80000000 ∧
    sortableKey 0x80000000 < sortableKey 0xBF800000 ∧
    radixDigit0Ptx 0x40000000 = sortableKey 0x40000000 >>> 22 ∧
    radixDigit0Ptx 0x80000000 = 511 ∧
    Nat.floor (Real.exp (-22 : ℝ) * (2 ^ 31 : ℝ)) = 0 ∧
    Sampling.SplitV.foldU32 (fun s => Sampling.SplitV.foldU32 (fun p => s + p + 1) 2) 10 = 120 := by
  have hmerge := (radixHistD0_priv2_merge_exact (fun s p => s + p + 1) (by decide)).1
  have hsum : ∑ s ∈ range 10, ∑ p ∈ range 2, (s + p + 1) = 120 := by decide
  rw [hsum] at hmerge
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide,
    (radixHist_neg22_mass_zero_soundness (le_refl _) (Real.exp_nonneg _)
      (by linarith [Real.exp_pos (-22 : ℝ)])).2.2,
    hmerge⟩

end SplitV.Radix
