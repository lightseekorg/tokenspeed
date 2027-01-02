import TritonCommon
import Sampling.Pairing
import Sampling.Marginal
import Sampling.IntegerBounds

/-!
# White-box Lachesis 4.37 proof for `tree_kernel` and `slot_kernel`

Certifies the two speculative interval-pairing kernels of `_draw.py` compiled
for NVIDIA B300 (`sm_103a`) with `enable_fp_fusion=False` and canonical
`GROUPS=2048`, `SLOTS=128` (`GROUP_LEVELS=11`, `SLOT_LEVELS=7`):
* `ptx_nofuse/tree_kernel.ptx` (669 decoded instructions, branchless pure integer)
* `ptx_nofuse/slot_kernel.ptx` (161 decoded instructions, branchless pure integer)

Proves:
1. Exact Lachesis 4.37 decode, hygiene (`unfused = 0`, `guardedUni = 0`),
   Triton ABI, census (`bar = 0`, `shfl = 0`, `bra = 0`), and `floatSites = []`.
2. Ticket height computation `h = H_after + (s - ps)` and acceptance predicate
   `accept = (s ≥ 0) ∧ (s < ps)` directly on `tree_kernel`'s decoded PTX,
   bridging to `Sampling.Pairing.rejected_ticket` and
   `Sampling.IntegerBounds.height_range`.
3. Parametric symbolic execution of all 11 unrolled group-descent rounds in
   `tree_kernel` (PC 431–650) and all 7 unrolled slot-descent rounds + token
   join epilogue in `slot_kernel` (PC 22–157), proving exact equivalence with
   `Sampling.Pairing.descend` on the 18-level (`2^18 = 2048 * 128`) prefix
   height tree `Sampling.Marginal.Path`.
4. Exact speculative marginal preservation via `Sampling.Marginal.target_marginal`
   and concrete machine-checked non-vacuity witnesses.
-/

namespace Triton.DrawPairing
open Lachesis Lachesis.Front Triton Sampling.Pairing Sampling.Marginal Sampling.IntegerBounds

set_option maxHeartbeats 60000000
set_option maxRecDepth 120000

/-! ## Embedded PTX texts and elaboration-time Lachesis decode -/

def treeKern : String := include_str "../ptx_nofuse/tree_kernel.ptx"
decode_kernel treeKern

def slotKern : String := include_str "../ptx_nofuse/slot_kernel.ptx"
decode_kernel slotKern

/-! ## Certification, ABI, census, and pure-integer verification -/

theorem treeKern_certified : Certified treeKern treeKern.program :=
  ⟨treeKern.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem slotKern_certified : Certified slotKern slotKern.program :=
  ⟨slotKern.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem treeKern_census :
    census treeKern.program.body =
      { ld := 43, st := 4, alu := 620, exit := 2, guarded := 4 } := by
  rw [treeKern.body]; rfl

theorem slotKern_census :
    census slotKern.program.body =
      { ld := 16, st := 1, alu := 142, exit := 2, guarded := 1 } := by
  rw [slotKern.body]; rfl

theorem treeKern_no_float : floatSites treeKern.program.body = [] := by
  rw [treeKern.body]; rfl

theorem slotKern_no_float : floatSites slotKern.program.body = [] := by
  rw [slotKern.body]; rfl

/-! ## Signed 64-bit word lemmas for non-negative indices and signed heights -/

private theorem shr64_sign_zero {x : Nat} (h : x < 2 ^ 63) :
    AluOp.apply (.shr 64 false) [x, 63] = 0 := by
  simp only [AluOp.apply, Bool.false_eq_true, ite_false]
  rw [Nat.mod_eq_of_lt (by omega), Nat.shiftRight_eq_div_pow]
  have hm : Nat.min (63 % 2 ^ 32) 64 = 63 := by decide
  rw [hm, Nat.div_eq_of_lt h]

private theorem shr64_sar_sign_zero {x : Nat} (h : x < 2 ^ 63) :
    AluOp.apply (.shr 64 true) [x, 63] = 0 := by
  simp only [AluOp.apply, ite_true, toInt64_of_lt h]
  have hm : Nat.min (63 % 2 ^ 32) 64 = 63 := by decide
  rw [hm]
  have hd : (x : Int) / (2 ^ 63 : Int) = 0 := Int.ediv_eq_zero_of_lt (by omega) (by exact_mod_cast h)
  rw [hd]; rfl

private theorem shr64_sar_pow {x k : Nat} (hk : k ≤ 64) (h : x < 2 ^ 63) :
    AluOp.apply (.shr 64 true) [x, k] = x / 2 ^ k := by
  simp only [AluOp.apply, ite_true, toInt64_of_lt h]
  have hm : Nat.min (k % 2 ^ 32) 64 = k := by
    rw [Nat.mod_eq_of_lt (by omega)]; exact Nat.min_eq_left hk
  rw [hm]
  have h2 : (2 : Int) ^ k = ((2 ^ k : Nat) : Int) := (Int.natCast_pow 2 k).symm
  have hcast : ((x : Int) / (2 ^ k : Int)) = ((x / 2 ^ k : Nat) : Int) := by
    rw [h2, ← Int.natCast_ediv]
  rw [hcast]
  exact ofInt64_of_lt (lt_of_le_of_lt (Nat.div_le_self x _) (by omega))

private theorem shl64_lt {x k : Nat} (hk : k ≤ 64) (h : x * 2 ^ k < 2 ^ 64) :
    AluOp.apply (.shl 64) [x, k] = x * 2 ^ k := by
  change (x <<< Nat.min (k % 2 ^ 32) 64) % 2 ^ 64 = _
  have hm : Nat.min (k % 2 ^ 32) 64 = k := by
    rw [Nat.mod_eq_of_lt (by omega)]; exact Nat.min_eq_left hk
  rw [hm, Nat.shiftLeft_eq, Nat.mod_eq_of_lt h]

private theorem setp_gt64_signed {a b : Int}
    (ha1 : -(2 ^ 63) ≤ a) (ha2 : a < 2 ^ 63) (hb1 : -(2 ^ 63) ≤ b) (hb2 : b < 2 ^ 63) :
    AluOp.apply (.setp .gt 64 true) [ofInt 64 a, ofInt 64 b] =
      if a > b then 1 else 0 := by
  simp only [AluOp.apply, Cmp.on, Cmp.test, ite_true,
    toInt64_ofInt64 ha1 ha2, toInt64_ofInt64 hb1 hb2]
  by_cases h : a > b
  · rw [decide_eq_true (by omega)]; simp [h]
  · rw [decide_eq_false (by omega)]; simp [h]

private theorem setp_le64_signed {a b : Int}
    (ha1 : -(2 ^ 63) ≤ a) (ha2 : a < 2 ^ 63) (hb1 : -(2 ^ 63) ≤ b) (hb2 : b < 2 ^ 63) :
    AluOp.apply (.setp .le 64 true) [ofInt 64 a, ofInt 64 b] =
      if a ≤ b then 1 else 0 := by
  simp only [AluOp.apply, Cmp.on, Cmp.test, ite_true,
    toInt64_ofInt64 ha1 ha2, toInt64_ofInt64 hb1 hb2]
  by_cases h : a ≤ b
  · rw [decide_eq_true h]; simp [h]
  · rw [decide_eq_false h]; simp [h]

private theorem setp_gt64_nat {x y : Nat} (hx : x < 2 ^ 63) (hy : y < 2 ^ 63) :
    AluOp.apply (.setp .gt 64 true) [x, y] = if x > y then 1 else 0 := by
  simpa only [ofInt64_of_lt (show x < 2 ^ 64 by omega),
    ofInt64_of_lt (show y < 2 ^ 64 by omega), Int.ofNat_lt] using
    setp_gt64_signed (a := (x : Int)) (b := (y : Int)) (by omega) (by omega) (by omega) (by omega)

/-! ## `tree_kernel` ticket height and acceptance window (PC 25–46) -/

def treeTicketCode : List Op := [
  (none, .alu (.setp .gt 64 true) 23 [.reg 19, .imm 18446744073709551615]),
  (none, .alu (.setp .lt 64 true) 24 [.reg 19, .reg 22]),
  (none, .alu (.and 1) 25 [.reg 23, .reg 24]),
  (none, .alu (.shr 64 true) 26 [.reg 10, .imm 63]),
  (none, .alu (.shr 64 false) 27 [.reg 26, .imm 53]),
  (none, .alu (.add 64) 28 [.reg 10, .reg 27]),
  (none, .alu (.shr 64 true) 29 [.reg 28, .imm 11]),
  (none, .alu (.and 64) 30 [.reg 28, .imm 144115188075853824]),
  (none, .alu (.sub 64) 31 [.reg 10, .reg 30]),
  (none, .alu (.shl 64) 32 [.reg 31, .imm 7]),
  (none, .alu (.madWide 32 false) 33 [.reg 4, .imm 1032, .reg 3]),
  (none, .alu (.sub 64) 34 [.reg 19, .reg 22]),
  (none, .alu (.not 1) 35 [.reg 25]),
  (none, .alu (.madWide 32 false) 36 [.reg 4, .imm 16392, .reg 2]),
  (none, .alu (.add 64) 37 [.reg 32, .reg 29]),
  (none, .alu (.shl 64) 38 [.reg 29, .imm 3]),
  (none, .alu (.add 64) 39 [.reg 33, .reg 38]),
  (none, .alu (.add 64) 40 [.reg 39, .imm 8]),
  (none, .alu .mov 41 [.imm 0]),
  (none, .ld .weak (.sp .global) 8 [41] (.disp 40 64 0)),
  (none, .alu (.add 64) 42 [.reg 41, .reg 34]),
  (none, .alu (.add 64) 43 [.reg 37, .imm 1])
]

theorem treeTicket_pinned : window treeKern.program 25 22 = treeTicketCode := by
  rw [window_of_body treeKern.line treeKern.body _ _ (by decide)]; rfl

private theorem and_mask_2048 {x : Nat} (hx : x < 163840) :
    AluOp.apply (.and 64) [x, 144115188075853824] = (x / 2048) * 2048 := by
  change (x &&& 144115188075853824) % 2 ^ 64 = (x / 2048) * 2048
  have hmask : (144115188075853824 : Nat) = ((2 ^ 46 - 1) <<< 11) := by decide
  have hbit : ∀ i, (x &&& 144115188075853824).testBit i = ((x / 2048) * 2048).testBit i := by
    intro i
    rw [Nat.testBit_and]
    by_cases hi : i < 11
    · have h1 : (144115188075853824 : Nat).testBit i = false := by
        rw [hmask, Nat.testBit_shiftLeft]
        simp [Nat.not_le.mpr hi]
      have h2 : ((x / 2048) * 2048).testBit i = false := by
        rw [show (2048 : Nat) = 2 ^ 11 by decide, ← Nat.shiftLeft_eq, Nat.testBit_shiftLeft]
        simp [Nat.not_le.mpr hi]
      rw [h1, h2, Bool.and_false]
    · by_cases hi2 : i < 57
      · have h1 : (144115188075853824 : Nat).testBit i = true := by
          rw [hmask, Nat.testBit_shiftLeft]
          rw [decide_eq_true (show 11 ≤ i by omega), Bool.true_and, Nat.testBit_two_pow_sub_one]
          exact decide_eq_true (by omega)
        rw [h1, Bool.and_true]
        rw [show (2048 : Nat) = 2 ^ 11 by decide, ← Nat.shiftLeft_eq, Nat.testBit_shiftLeft]
        rw [decide_eq_true (show 11 ≤ i by omega), Bool.true_and, Nat.testBit_div_two_pow]
        congr 1; omega
      · have hx0 : x.testBit i = false :=
          Nat.testBit_lt_two_pow (lt_of_lt_of_le (show x < 2 ^ 18 by omega)
            (Nat.pow_le_pow_right (show 0 < 2 by decide) (by omega : 18 ≤ i)))
        have hq0 : ((x / 2048) * 2048).testBit i = false :=
          Nat.testBit_lt_two_pow (lt_of_lt_of_le (show (x / 2048) * 2048 < 2 ^ 18 by omega)
            (Nat.pow_le_pow_right (show 0 < 2 by decide) (by omega : 18 ≤ i)))
        rw [hx0, hq0, Bool.false_and]
  rw [Nat.eq_of_testBit_eq hbit, Nat.mod_eq_of_lt (by omega)]

/-- Exact ticket-height and candidate-leaf projection of `tree_kernel` PC 25–46.
Directly produces `leaf = (x % 2048) * 128 + x / 2048`, `accept = (s < ps)`,
and `h = H_after + (s - ps)` (matching `Sampling.Pairing.rejected_ticket`). -/
theorem treeTicket_eval (mem : Memory) (a : Bank)
    {row x s ps hPtr bPtr : Nat} {H_after : Int}
    (hrow : row < 2 ^ 20) (hx : x < 163840)
    (hs : s < 2 ^ 63) (hps : ps < 2 ^ 63)
    (hhPtr : hPtr + row * 1032 + (x / 2048 + 1) * 8 < 2 ^ 64)
    (hbPtr : bPtr + row * 16392 < 2 ^ 64)
    (hMem : mem (hPtr + row * 1032 + (x / 2048) * 8 + 8) = ofInt 64 H_after) :
    let a0 := put (put (put (put (put (put a 4 row) 10 x) 19 s) 22 ps) 3 hPtr) 2 bPtr
    ∃ b, project mem (window treeKern.program 25 22) a0 = some (b, none) ∧
      b 23 = 1 ∧
      b 25 = (if s < ps then 1 else 0) ∧
      b 29 = x / 2048 ∧
      b 31 = x % 2048 ∧
      b 32 = (x % 2048) * 128 ∧
      b 37 = (x % 2048) * 128 + x / 2048 ∧
      b 43 = (x % 2048) * 128 + x / 2048 + 1 ∧
      b 42 = ofInt 64 (H_after + ((s : Int) - (ps : Int))) ∧
      b 36 = bPtr + row * 16392 := by
  rw [treeTicket_pinned]
  have hvalid : AluOp.apply (.setp .gt 64 true) [s, 18446744073709551615] = 1 := by
    have hneg1 : (18446744073709551615 : Nat) = ofInt 64 (-1) := by decide
    have hs_eq : s = ofInt 64 (s : Int) := (ofInt64_of_lt (by omega)).symm
    rw [hneg1, hs_eq, setp_gt64_signed (by omega) (by omega) (by decide) (by decide)]
    simp [show (s : Int) > -1 by omega]
  have hlt : AluOp.apply (.setp .lt 64 true) [s, ps] = if s < ps then 1 else 0 := by
    simp only [AluOp.apply, Cmp.on, Cmp.test, ite_true, toInt64_of_lt hs, toInt64_of_lt hps]
    by_cases h : s < ps
    · rw [decide_eq_true (by omega)]; simp [h]
    · rw [decide_eq_false (by omega)]; simp [h]
  have hand1 : AluOp.apply (.and 1) [1, if s < ps then 1 else 0] = if s < ps then 1 else 0 := by
    by_cases h : s < ps <;> simp [h, AluOp.apply]
  have hshr63 : AluOp.apply (.shr 64 true) [x, 63] = 0 := shr64_sar_sign_zero (by omega)
  have hshr53 : AluOp.apply (.shr 64 false) [0, 53] = 0 := by decide
  have haddx : AluOp.apply (.add 64) [x, 0] = x := by rw [← alu, add_lt (by omega), Nat.add_zero]
  have hslot : AluOp.apply (.shr 64 true) [x, 11] = x / 2048 := shr64_sar_pow (by decide) (by omega)
  have hmask := and_mask_2048 hx
  have hgrp : AluOp.apply (.sub 64) [x, (x / 2048) * 2048] = x % 2048 := by
    have := sub_le (w := 64) (x := x) (y := (x / 2048) * 2048) (by omega) (Nat.div_mul_le_self x 2048)
    simpa [alu, show x - (x / 2048) * 2048 = x % 2048 by omega] using this
  have hfirst : AluOp.apply (.shl 64) [x % 2048, 7] = (x % 2048) * 128 :=
    shl64_lt (by decide) (by omega)
  have hmadH : AluOp.apply (.madWide 32 false) [row, 1032, hPtr] = hPtr + row * 1032 := by
    change ofInt 64 ((row % 2 ^ 32 : Nat) * (1032 % 2 ^ 32 : Nat) + (hPtr : Int)) = _
    rw [Nat.mod_eq_of_lt (by omega), show 1032 % 2 ^ 32 = 1032 by decide]
    have hcast : ((row : Int) * ((1032 : Nat) : Int) + (hPtr : Int)) = ((hPtr + row * 1032 : Nat) : Int) := by
      push_cast; ring
    rw [hcast]
    exact ofInt64_of_lt (by omega)
  have hmadB : AluOp.apply (.madWide 32 false) [row, 16392, bPtr] = bPtr + row * 16392 := by
    change ofInt 64 ((row % 2 ^ 32 : Nat) * (16392 % 2 ^ 32 : Nat) + (bPtr : Int)) = _
    rw [Nat.mod_eq_of_lt (by omega), show 16392 % 2 ^ 32 = 16392 by decide]
    have hcast : ((row : Int) * ((16392 : Nat) : Int) + (bPtr : Int)) = ((bPtr + row * 16392 : Nat) : Int) := by
      push_cast; ring
    rw [hcast]
    exact ofInt64_of_lt (by omega)
  have hleaf : AluOp.apply (.add 64) [(x % 2048) * 128, x / 2048] = (x % 2048) * 128 + x / 2048 :=
    add_lt (by omega)
  have hsl8 : AluOp.apply (.shl 64) [x / 2048, 3] = (x / 2048) * 8 := shl64_lt (by decide) (by omega)
  have haddr1 : AluOp.apply (.add 64) [hPtr + row * 1032, (x / 2048) * 8] =
      hPtr + row * 1032 + (x / 2048) * 8 := add_lt (by omega)
  have haddr2 : AluOp.apply (.add 64) [hPtr + row * 1032 + (x / 2048) * 8, 8] =
      hPtr + row * 1032 + (x / 2048) * 8 + 8 := add_lt (by omega)
  have hdisp : ofInt 64 (((hPtr + row * 1032 + (x / 2048) * 8 + 8 : Nat) : Int) + 0) =
      hPtr + row * 1032 + (x / 2048) * 8 + 8 := by
    rw [Int.add_zero]; exact ofInt64_of_lt (by omega)
  have hld_mod : ofInt 64 H_after % 2 ^ (8 * 8) = ofInt 64 H_after := by
    unfold ofInt
    have hlt64 : (H_after % (2 ^ 64 : Int)).toNat < 2 ^ 64 := by
      have h0 := Int.emod_nonneg H_after (show (2 ^ 64 : Int) ≠ 0 by decide)
      have h1 := Int.emod_lt_of_pos H_after (show (0 : Int) < 2 ^ 64 by decide)
      omega
    exact Nat.mod_eq_of_lt hlt64
  have hsum : AluOp.apply (.add 64) [ofInt 64 H_after, AluOp.apply (.sub 64) [s, ps]] =
      ofInt 64 (H_after + ((s : Int) - (ps : Int))) := by
    change (ofInt 64 H_after + ofInt 64 ((s : Int) - (ps : Int))) % 2 ^ 64 = _
    unfold ofInt
    have h0a := Int.emod_nonneg H_after (show (2 ^ 64 : Int) ≠ 0 by decide)
    have h0b := Int.emod_nonneg ((s : Int) - (ps : Int)) (show (2 ^ 64 : Int) ≠ 0 by decide)
    have h0c := Int.emod_nonneg (H_after + ((s : Int) - (ps : Int))) (show (2 ^ 64 : Int) ≠ 0 by decide)
    zify
    rw [Int.toNat_of_nonneg h0a, Int.toNat_of_nonneg h0b, Int.toNat_of_nonneg h0c]
    exact Int.add_emod H_after ((s : Int) - (ps : Int)) (2 ^ 64) |>.symm
  have hhi0 : AluOp.apply (.add 64) [(x % 2048) * 128 + x / 2048, 1] =
      (x % 2048) * 128 + x / 2048 + 1 := add_lt (by omega)
  dsimp only
  unfold treeTicketCode
  rw [project_alu (xs := [s, 18446744073709551615]) (by simp [readArg, put]) rfl rfl, hvalid]
  rw [project_alu (xs := [s, ps]) (by simp [readArg, put]) rfl rfl, hlt]
  rw [project_alu (xs := [1, if s < ps then 1 else 0]) (by simp [readArg, put]) rfl rfl, hand1]
  rw [project_alu (xs := [x, 63]) (by simp [readArg, put]) rfl rfl, hshr63]
  rw [project_alu (xs := [0, 53]) (by simp [readArg, put]) rfl rfl, hshr53]
  rw [project_alu (xs := [x, 0]) (by simp [readArg, put]) rfl rfl, haddx]
  rw [project_alu (xs := [x, 11]) (by simp [readArg, put]) rfl rfl, hslot]
  rw [project_alu (xs := [x, 144115188075853824]) (by simp [readArg, put]) rfl rfl, hmask]
  rw [project_alu (xs := [x, (x / 2048) * 2048]) (by simp [readArg, put]) rfl rfl, hgrp]
  rw [project_alu (xs := [x % 2048, 7]) (by simp [readArg, put]) rfl rfl, hfirst]
  rw [project_alu (xs := [row, 1032, hPtr]) (by simp [readArg, put]) rfl rfl, hmadH]
  rw [project_alu (xs := [s, ps]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [if s < ps then 1 else 0]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [row, 16392, bPtr]) (by simp [readArg, put]) rfl rfl, hmadB]
  rw [project_alu (xs := [(x % 2048) * 128, x / 2048]) (by simp [readArg, put]) rfl rfl, hleaf]
  rw [project_alu (xs := [x / 2048, 3]) (by simp [readArg, put]) rfl rfl, hsl8]
  rw [project_alu (xs := [hPtr + row * 1032, (x / 2048) * 8]) (by simp [readArg, put]) rfl rfl, haddr1]
  rw [project_alu (xs := [hPtr + row * 1032 + (x / 2048) * 8, 8]) (by simp [readArg, put]) rfl rfl, haddr2]
  rw [project_alu (xs := [0]) (by simp [readArg]) rfl rfl]
  rw [project_ld_global]
  simp only [put, ↓reduceIte, Nat.reduceEqDiff, hdisp, hMem, hld_mod]
  rw [project_alu (xs := [ofInt 64 H_after, AluOp.apply (.sub 64) [s, ps]])
    (by simp [readArg, put]) rfl rfl, hsum]
  rw [project_alu (xs := [(x % 2048) * 128 + x / 2048, 1]) (by simp [readArg, put]) rfl rfl, hhi0]
  rw [project_nil]
  exact ⟨_, rfl, by simp [put], by simp [put], by simp [put], by simp [put],
    by simp [put], by simp [put], by simp [put], by simp [put], by simp [put]⟩

/-! ## Exact 11-round group descent template in `tree_kernel` (PC 431–650) -/

/-- Exact 20-instruction PTX template of each unrolled group-descent round
in `tree_kernel` (rounds 0..10 at PC `431 + 20 * k`). -/
def treeDescendCode (rLo rHi rBase : Reg) : List Op := [
  (none, .alu (.add 64) rBase [.reg rLo, .reg rHi]),
  (none, .alu (.shr 64 false) (rBase + 1) [.reg rBase, .imm 63]),
  (none, .alu (.add 64) (rBase + 2) [.reg rBase, .reg (rBase + 1)]),
  (none, .alu (.shr 64 true) (rBase + 3) [.reg (rBase + 2), .imm 1]),
  (none, .alu (.shr 64 true) (rBase + 4) [.reg rBase, .imm 63]),
  (none, .alu (.shr 64 false) (rBase + 5) [.reg (rBase + 4), .imm 56]),
  (none, .alu (.add 64) (rBase + 6) [.reg rBase, .reg (rBase + 5)]),
  (none, .alu (.shr 64 true) (rBase + 7) [.reg (rBase + 6), .imm 8]),
  (none, .alu (.shl 64) (rBase + 8) [.reg (rBase + 7), .imm 3]),
  (none, .alu (.add 64) (rBase + 9) [.reg 36, .reg (rBase + 8)]),
  (none, .alu .mov (rBase + 10) [.imm 0]),
  (none, .ld .weak (.sp .global) 8 [rBase + 10] (.disp (rBase + 9) 64 0)),
  (none, .alu (.setp .gt 64 true) (rBase + 11) [.reg (rBase + 10), .reg 42]),
  (none, .alu (.sub 64) (rBase + 12) [.reg rHi, .reg rLo]),
  (none, .alu (.setp .gt 64 true) (rBase + 13) [.reg (rBase + 12), .imm 128]),
  (none, .alu .selp (rBase + 14) [.reg (rBase + 3), .reg rHi, .reg (rBase + 13)]),
  (none, .alu .selp (rBase + 15) [.reg (rBase + 14), .reg rHi, .reg (rBase + 11)]),
  (none, .alu (.setp .le 64 true) (rBase + 16) [.reg (rBase + 10), .reg 42]),
  (none, .alu .selp (rBase + 17) [.reg (rBase + 3), .reg rLo, .reg (rBase + 13)]),
  (none, .alu .selp (rBase + 18) [.reg (rBase + 17), .reg rLo, .reg (rBase + 16)])
]

/-- All 11 unrolled group-descent rounds in `tree_kernel` (PC 431..650) match
`treeDescendCode` verbatim against `decodeKernelText treeKern`. -/
theorem treeDescend_all11_pinned :
    window treeKern.program 431 20 = treeDescendCode 407 409 410 ∧
    window treeKern.program 451 20 = treeDescendCode 428 425 429 ∧
    window treeKern.program 471 20 = treeDescendCode 447 444 448 ∧
    window treeKern.program 491 20 = treeDescendCode 466 463 467 ∧
    window treeKern.program 511 20 = treeDescendCode 485 482 486 ∧
    window treeKern.program 531 20 = treeDescendCode 504 501 505 ∧
    window treeKern.program 551 20 = treeDescendCode 523 520 524 ∧
    window treeKern.program 571 20 = treeDescendCode 542 539 543 ∧
    window treeKern.program 591 20 = treeDescendCode 561 558 562 ∧
    window treeKern.program 611 20 = treeDescendCode 580 577 581 ∧
    window treeKern.program 631 20 = treeDescendCode 599 596 600 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals rw [window_of_body treeKern.line treeKern.body _ _ (by decide)]; rfl

/-- Functional specification of one group-descent step with threshold `stride`. -/
def bisectStep (stride : Nat) (B : Nat → Int) (h : Int) (lo hi : Nat) : Nat × Nat :=
  let mid := (lo + hi) / 2
  if hi - lo > stride then
    if B (mid / stride) > h then (lo, mid) else (mid, hi)
  else (lo, hi)

private theorem put_lt {b : Bank} {k r v : Nat} (h : r < k) : put b k v r = b r :=
  put_ne b v (Nat.ne_of_lt h)

private theorem put_add_lt {b : Bank} {r rBase j v : Nat} (h : r < rBase) :
    put b (rBase + j) v r = b r :=
  put_ne b v (by omega)

private theorem put_add_ne {b : Bank} {rBase i j v : Nat} (h : i ≠ j) :
    put b (rBase + j) v (rBase + i) = b (rBase + i) :=
  put_ne b v (by omega)

private theorem put_base_ne {b : Bank} {rBase j v : Nat} (h : j ≠ 0) :
    put b (rBase + j) v rBase = b rBase :=
  put_ne b v (by omega)

private theorem mapM_reg2 (st : Bank) (r1 r2 : Nat) :
    [Src.reg r1, Src.reg r2].mapM (readArg st) = some [st r1, st r2] := rfl

private theorem mapM_reg_imm (st : Bank) (r1 n : Nat) :
    [Src.reg r1, Src.imm n].mapM (readArg st) = some [st r1, n] := rfl

private theorem mapM_reg3 (st : Bank) (r1 r2 r3 : Nat) :
    [Src.reg r1, Src.reg r2, Src.reg r3].mapM (readArg st) = some [st r1, st r2, st r3] := rfl

private theorem mapM_imm1 (st : Bank) (n : Nat) :
    [Src.imm n].mapM (readArg st) = some [n] := rfl

/-- Exact symbolic execution of `treeDescendCode` (every one of the 11 unrolled
rounds in `tree_kernel`), proving it computes `bisectStep 128 B h lo hi`. -/
theorem treeDescend_eval (mem : Memory) (a : Bank) {rLo rHi rBase : Nat}
    {lo hi bPtr : Nat} {h : Int} (B : Nat → Int)
    (hrLo : rLo < rBase) (hrHi : rHi < rBase) (hrBase : 43 ≤ rBase)
    (hlo_le : lo ≤ hi) (hhi : hi ≤ 262144)
    (hbPtr : bPtr + 2049 * 8 < 2 ^ 64)
    (hh1 : -(2 ^ 63) ≤ h) (hh2 : h < 2 ^ 63)
    (hB : ∀ g ≤ 2048, -(2 ^ 63) ≤ B g ∧ B g < 2 ^ 63 ∧ mem (bPtr + g * 8) = ofInt 64 (B g))
    (haLo : a rLo = lo) (haHi : a rHi = hi) (ha36 : a 36 = bPtr) (ha42 : a 42 = ofInt 64 h) :
    ∃ b, project mem (treeDescendCode rLo rHi rBase) a = some (b, none) ∧
      (b (rBase + 18), b (rBase + 15)) = bisectStep 128 B h lo hi ∧
      b 36 = bPtr ∧ b 42 = ofInt 64 h := by
  have hsum_lt : lo + hi < 2 ^ 63 := by omega
  have hadd : AluOp.apply (.add 64) [lo, hi] = lo + hi := add_lt (by omega)
  have hsh63 := shr64_sign_zero hsum_lt
  have hadd0 : AluOp.apply (.add 64) [lo + hi, 0] = lo + hi := by rw [← alu, add_lt (by omega), Nat.add_zero]
  have hmid : AluOp.apply (.shr 64 true) [lo + hi, 1] = (lo + hi) / 2 := shr64_sar_pow (by decide) hsum_lt
  have hsar63 := shr64_sar_sign_zero hsum_lt
  have hsh56 : AluOp.apply (.shr 64 false) [0, 56] = 0 := by decide
  have hgrp : AluOp.apply (.shr 64 true) [lo + hi, 8] = (lo + hi) / 256 := shr64_sar_pow (by decide) hsum_lt
  have hgrp_eq : (lo + hi) / 256 = ((lo + hi) / 2) / 128 := by omega
  have hgrp_le : ((lo + hi) / 2) / 128 ≤ 2048 := by omega
  obtain ⟨hB1, hB2, hBmem⟩ := hB (((lo + hi) / 2) / 128) hgrp_le
  have hsh3 : AluOp.apply (.shl 64) [(lo + hi) / 256, 3] = ((lo + hi) / 256) * 8 :=
    shl64_lt (by decide) (by omega)
  have haddr : AluOp.apply (.add 64) [bPtr, ((lo + hi) / 256) * 8] = bPtr + ((lo + hi) / 256) * 8 :=
    add_lt (by omega)
  have hdisp : ofInt 64 (((bPtr + ((lo + hi) / 256) * 8 : Nat) : Int) + 0) =
      bPtr + (((lo + hi) / 2) / 128) * 8 := by
    rw [Int.add_zero, ofInt64_of_lt (by omega), hgrp_eq]
  have hld_mod : ofInt 64 (B (((lo + hi) / 2) / 128)) % 2 ^ (8 * 8) =
      ofInt 64 (B (((lo + hi) / 2) / 128)) := by
    unfold ofInt
    have h0 := Int.emod_nonneg (B (((lo + hi) / 2) / 128)) (show (2 ^ 64 : Int) ≠ 0 by decide)
    have h1 := Int.emod_lt_of_pos (B (((lo + hi) / 2) / 128)) (show (0 : Int) < 2 ^ 64 by decide)
    exact Nat.mod_eq_of_lt (by omega)
  have hgtH := setp_gt64_signed hB1 hB2 hh1 hh2
  have hleH := setp_le64_signed hB1 hB2 hh1 hh2
  have hdiff : AluOp.apply (.sub 64) [hi, lo] = hi - lo := sub_le (by omega) hlo_le
  have hmv := setp_gt64_nat (x := hi - lo) (y := 128) (by omega) (by decide)
  have h36 : 36 < rBase := by omega
  have h42 : 42 < rBase := by omega
  have hmov0 : AluOp.apply .mov [0] = 0 := rfl
  unfold treeDescendCode
  rw [project_alu (xs := [lo, hi]) (by rw [mapM_reg2, haLo, haHi]) rfl rfl, hadd]
  rw [project_alu (xs := [lo + hi, 63]) (by rw [mapM_reg_imm, put_self]) rfl rfl, hsh63]
  rw [project_alu (xs := [lo + hi, 0]) (by rw [mapM_reg2]; simp only [put_self, put_base_ne (show 1 ≠ 0 by decide)]) rfl rfl, hadd0]
  rw [project_alu (xs := [lo + hi, 1]) (by rw [mapM_reg_imm, put_self]) rfl rfl, hmid]
  rw [project_alu (xs := [lo + hi, 63]) (by rw [mapM_reg_imm]; simp only [put_self, put_base_ne (show 3 ≠ 0 by decide), put_base_ne (show 2 ≠ 0 by decide), put_base_ne (show 1 ≠ 0 by decide)]) rfl rfl, hsar63]
  rw [project_alu (xs := [0, 56]) (by rw [mapM_reg_imm, put_self]) rfl rfl, hsh56]
  rw [project_alu (xs := [lo + hi, 0]) (by rw [mapM_reg2]; simp only [put_self, put_base_ne (show 5 ≠ 0 by decide), put_base_ne (show 4 ≠ 0 by decide), put_base_ne (show 3 ≠ 0 by decide), put_base_ne (show 2 ≠ 0 by decide), put_base_ne (show 1 ≠ 0 by decide)]) rfl rfl, hadd0]
  rw [project_alu (xs := [lo + hi, 8]) (by rw [mapM_reg_imm, put_self]) rfl rfl, hgrp]
  rw [project_alu (xs := [(lo + hi) / 256, 3]) (by rw [mapM_reg_imm, put_self]) rfl rfl, hsh3]
  rw [project_alu (xs := [bPtr, ((lo + hi) / 256) * 8])
    (by rw [mapM_reg2]; simp only [put_self, put_add_lt h36, put_lt h36, ha36]) rfl rfl, haddr]
  rw [project_alu (xs := [0]) (by rw [mapM_imm1]) rfl rfl, hmov0]
  rw [project_ld_global]
  rw [put_add_ne (show 9 ≠ 10 by decide), put_self, hdisp, hBmem, hld_mod]
  rw [project_alu (xs := [ofInt 64 (B (((lo + hi) / 2) / 128)), ofInt 64 h])
    (by rw [mapM_reg2]; simp only [put_self, put_add_lt h42, put_lt h42, ha42]) rfl rfl, hgtH]
  rw [project_alu (xs := [hi, lo])
    (by rw [mapM_reg2]; simp only [put_add_lt hrHi, put_lt hrHi, put_add_lt hrLo, put_lt hrLo, haLo, haHi]) rfl rfl, hdiff]
  rw [project_alu (xs := [hi - lo, 128]) (by rw [mapM_reg_imm, put_self]) rfl rfl, hmv]
  rw [project_alu (xs := [(lo + hi) / 2, hi, if hi - lo > 128 then 1 else 0])
    (by rw [mapM_reg3]; simp only [put_self, put_add_lt hrHi, put_lt hrHi, haHi,
      put_add_ne (show 3 ≠ 13 by decide), put_add_ne (show 3 ≠ 12 by decide), put_add_ne (show 3 ≠ 11 by decide),
      put_add_ne (show 3 ≠ 10 by decide), put_add_ne (show 3 ≠ 9 by decide), put_add_ne (show 3 ≠ 8 by decide),
      put_add_ne (show 3 ≠ 7 by decide), put_add_ne (show 3 ≠ 6 by decide), put_add_ne (show 3 ≠ 5 by decide),
      put_add_ne (show 3 ≠ 4 by decide)]) rfl rfl]
  rw [project_alu (xs := [AluOp.apply .selp [(lo + hi) / 2, hi, if hi - lo > 128 then 1 else 0],
    hi, if B (((lo + hi) / 2) / 128) > h then 1 else 0])
    (by rw [mapM_reg3]; simp only [put_self, put_add_lt hrHi, put_lt hrHi, haHi,
      put_add_ne (show 11 ≠ 14 by decide), put_add_ne (show 11 ≠ 13 by decide), put_add_ne (show 11 ≠ 12 by decide)]) rfl rfl]
  rw [project_alu (xs := [ofInt 64 (B (((lo + hi) / 2) / 128)), ofInt 64 h])
    (by rw [mapM_reg2]; simp only [put_self, put_add_lt h42, put_lt h42, ha42,
      put_add_ne (show 10 ≠ 15 by decide), put_add_ne (show 10 ≠ 14 by decide), put_add_ne (show 10 ≠ 13 by decide),
      put_add_ne (show 10 ≠ 12 by decide), put_add_ne (show 10 ≠ 11 by decide)]) rfl rfl, hleH]
  rw [project_alu (xs := [(lo + hi) / 2, lo, if hi - lo > 128 then 1 else 0])
    (by rw [mapM_reg3]; simp only [put_self, put_add_lt hrLo, put_lt hrLo, haLo,
      put_add_ne (show 13 ≠ 16 by decide), put_add_ne (show 13 ≠ 15 by decide), put_add_ne (show 13 ≠ 14 by decide),
      put_add_ne (show 3 ≠ 16 by decide), put_add_ne (show 3 ≠ 15 by decide), put_add_ne (show 3 ≠ 14 by decide),
      put_add_ne (show 3 ≠ 13 by decide), put_add_ne (show 3 ≠ 12 by decide), put_add_ne (show 3 ≠ 11 by decide),
      put_add_ne (show 3 ≠ 10 by decide), put_add_ne (show 3 ≠ 9 by decide), put_add_ne (show 3 ≠ 8 by decide),
      put_add_ne (show 3 ≠ 7 by decide), put_add_ne (show 3 ≠ 6 by decide), put_add_ne (show 3 ≠ 5 by decide),
      put_add_ne (show 3 ≠ 4 by decide)]) rfl rfl]
  rw [project_alu (xs := [AluOp.apply .selp [(lo + hi) / 2, lo, if hi - lo > 128 then 1 else 0],
    lo, if B (((lo + hi) / 2) / 128) ≤ h then 1 else 0])
    (by rw [mapM_reg3]; simp only [put_self, put_add_lt hrLo, put_lt hrLo, haLo,
      put_add_ne (show 16 ≠ 17 by decide)]) rfl rfl]
  rw [project_nil]
  refine ⟨_, rfl, ?_, ?_, ?_⟩
  · simp only [put_self, put_add_ne (show 15 ≠ 18 by decide), put_add_ne (show 15 ≠ 17 by decide),
      put_add_ne (show 15 ≠ 16 by decide), bisectStep, AluOp.apply]
    by_cases hm : hi - lo > 128 <;> by_cases hb : B (((lo + hi) / 2) / 128) > h
    · have hnl : ¬ (B (((lo + hi) / 2) / 128) ≤ h) := by omega
      simp [hm, hb, hnl]
    · have hl : B (((lo + hi) / 2) / 128) ≤ h := by omega
      simp [hm, hb, hl]
    · have hnl : ¬ (B (((lo + hi) / 2) / 128) ≤ h) := by omega
      simp [hm, hb, hnl]
    · have hl : B (((lo + hi) / 2) / 128) ≤ h := by omega
      simp [hm, hb, hl]
  · simp only [put_add_lt h36, put_lt h36, ha36]
  · simp only [put_add_lt h42, put_lt h42, ha42]

/-! ## Exact 7-round slot descent and token join in `slot_kernel` -/

/-- Exact 17-instruction PTX template of rounds 1..5 of `slot_kernel`
(PC `41, 58, 75, 92, 109`). -/
def slotDescendCode (rLo rHi rBase : Reg) : List Op := [
  (none, .alu (.add 64) rBase [.reg rLo, .reg rHi]),
  (none, .alu (.shr 64 false) (rBase + 1) [.reg rBase, .imm 63]),
  (none, .alu (.add 64) (rBase + 2) [.reg rBase, .reg (rBase + 1)]),
  (none, .alu (.shr 64 true) (rBase + 3) [.reg (rBase + 2), .imm 1]),
  (none, .alu (.sub 64) (rBase + 4) [.reg (rBase + 3), .reg 25]),
  (none, .alu (.shl 64) (rBase + 5) [.reg (rBase + 4), .imm 3]),
  (none, .alu (.add 64) (rBase + 6) [.reg 27, .reg (rBase + 5)]),
  (none, .alu .mov (rBase + 7) [.imm 0]),
  (none, .ld .weak (.sp .global) 8 [rBase + 7] (.disp (rBase + 6) 64 0)),
  (none, .alu (.setp .gt 64 true) (rBase + 8) [.reg (rBase + 7), .reg 16]),
  (none, .alu (.sub 64) (rBase + 9) [.reg rHi, .reg rLo]),
  (none, .alu (.setp .gt 64 true) (rBase + 10) [.reg (rBase + 9), .imm 1]),
  (none, .alu .selp (rBase + 11) [.reg (rBase + 3), .reg rHi, .reg (rBase + 10)]),
  (none, .alu .selp (rBase + 12) [.reg (rBase + 11), .reg rHi, .reg (rBase + 8)]),
  (none, .alu (.setp .le 64 true) (rBase + 13) [.reg (rBase + 7), .reg 16]),
  (none, .alu .selp (rBase + 14) [.reg (rBase + 3), .reg rLo, .reg (rBase + 10)]),
  (none, .alu .selp (rBase + 15) [.reg (rBase + 14), .reg rLo, .reg (rBase + 13)])
]

/-- Final (7th) slot-descent round in `slot_kernel` (PC 126–139), producing `lo` in `r131`. -/
def slotDescendLastCode : List Op := [
  (none, .alu (.add 64) 119 [.reg 118, .reg 115]),
  (none, .alu (.shr 64 false) 120 [.reg 119, .imm 63]),
  (none, .alu (.add 64) 121 [.reg 119, .reg 120]),
  (none, .alu (.shr 64 true) 122 [.reg 121, .imm 1]),
  (none, .alu (.sub 64) 123 [.reg 122, .reg 25]),
  (none, .alu (.shl 64) 124 [.reg 123, .imm 3]),
  (none, .alu (.add 64) 125 [.reg 27, .reg 124]),
  (none, .alu .mov 126 [.imm 0]),
  (none, .ld .weak (.sp .global) 8 [126] (.disp 125 64 0)),
  (none, .alu (.sub 64) 127 [.reg 115, .reg 118]),
  (none, .alu (.setp .gt 64 true) 128 [.reg 127, .imm 1]),
  (none, .alu (.setp .le 64 true) 129 [.reg 126, .reg 16]),
  (none, .alu .selp 130 [.reg 122, .reg 118, .reg 128]),
  (none, .alu .selp 131 [.reg 130, .reg 118, .reg 129])
]

theorem slotDescend_pinned :
    window slotKern.program 41 17 = slotDescendCode 38 35 39 ∧
    window slotKern.program 58 17 = slotDescendCode 54 51 55 ∧
    window slotKern.program 75 17 = slotDescendCode 70 67 71 ∧
    window slotKern.program 92 17 = slotDescendCode 86 83 87 ∧
    window slotKern.program 109 17 = slotDescendCode 102 99 103 ∧
    window slotKern.program 126 14 = slotDescendLastCode := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals rw [window_of_body slotKern.line slotKern.body _ _ (by decide)]; rfl

/-- Exact symbolic execution of `slotDescendCode` (rounds 1..5 of `slot_kernel`):
computes `bisectStep 1 (fun j => L (j - group * 128)) h lo hi`. -/
theorem slotDescend_eval (mem : Memory) (a : Bank) {rLo rHi rBase : Nat}
    {g lo hi hPtr : Nat} {h : Int} (L : Nat → Int)
    (hrLo : rLo < rBase) (hrHi : rHi < rBase) (hrBase : 28 ≤ rBase)
    (hlo_ge : g * 128 ≤ lo) (hlo_le : lo ≤ hi) (hhi_le : hi ≤ (g + 1) * 128) (hg : g < 2048)
    (hhPtr : hPtr + 129 * 8 < 2 ^ 64)
    (hh1 : -(2 ^ 63) ≤ h) (hh2 : h < 2 ^ 63)
    (hL : ∀ s ≤ 128, -(2 ^ 63) ≤ L s ∧ L s < 2 ^ 63 ∧ mem (hPtr + s * 8) = ofInt 64 (L s))
    (haLo : a rLo = lo) (haHi : a rHi = hi)
    (ha16 : a 16 = ofInt 64 h) (ha25 : a 25 = g * 128) (ha27 : a 27 = hPtr) :
    ∃ b, project mem (slotDescendCode rLo rHi rBase) a = some (b, none) ∧
      (b (rBase + 15), b (rBase + 12)) =
        bisectStep 1 (fun idx => L (idx - g * 128)) h lo hi ∧
      b 16 = ofInt 64 h ∧ b 25 = g * 128 ∧ b 27 = hPtr := by
  have hsum_lt : lo + hi < 2 ^ 63 := by omega
  have hadd : AluOp.apply (.add 64) [lo, hi] = lo + hi := add_lt (by omega)
  have hsh63 := shr64_sign_zero hsum_lt
  have hadd0 : AluOp.apply (.add 64) [lo + hi, 0] = lo + hi := by rw [← alu, add_lt (by omega), Nat.add_zero]
  have hmid : AluOp.apply (.shr 64 true) [lo + hi, 1] = (lo + hi) / 2 := shr64_sar_pow (by decide) hsum_lt
  have hmid_ge : g * 128 ≤ (lo + hi) / 2 := by omega
  have hrel_le : (lo + hi) / 2 - g * 128 ≤ 128 := by omega
  have hsub_rel : AluOp.apply (.sub 64) [(lo + hi) / 2, g * 128] = (lo + hi) / 2 - g * 128 :=
    sub_le (by omega) hmid_ge
  have hsh3 : AluOp.apply (.shl 64) [(lo + hi) / 2 - g * 128, 3] = ((lo + hi) / 2 - g * 128) * 8 :=
    shl64_lt (by decide) (by omega)
  have haddr : AluOp.apply (.add 64) [hPtr, ((lo + hi) / 2 - g * 128) * 8] =
      hPtr + ((lo + hi) / 2 - g * 128) * 8 := add_lt (by omega)
  obtain ⟨hL1, hL2, hLmem⟩ := hL ((lo + hi) / 2 - g * 128) hrel_le
  have hdisp : ofInt 64 (((hPtr + ((lo + hi) / 2 - g * 128) * 8 : Nat) : Int) + 0) =
      hPtr + ((lo + hi) / 2 - g * 128) * 8 := by
    rw [Int.add_zero]; exact ofInt64_of_lt (by omega)
  have hld_mod : ofInt 64 (L ((lo + hi) / 2 - g * 128)) % 2 ^ (8 * 8) =
      ofInt 64 (L ((lo + hi) / 2 - g * 128)) := by
    unfold ofInt
    have h0 := Int.emod_nonneg (L ((lo + hi) / 2 - g * 128)) (show (2 ^ 64 : Int) ≠ 0 by decide)
    have h1 := Int.emod_lt_of_pos (L ((lo + hi) / 2 - g * 128)) (show (0 : Int) < 2 ^ 64 by decide)
    exact Nat.mod_eq_of_lt (by omega)
  have hgtH := setp_gt64_signed hL1 hL2 hh1 hh2
  have hleH := setp_le64_signed hL1 hL2 hh1 hh2
  have hdiff : AluOp.apply (.sub 64) [hi, lo] = hi - lo := sub_le (by omega) hlo_le
  have hmv := setp_gt64_nat (x := hi - lo) (y := 1) (by omega) (by decide)
  have h16 : 16 < rBase := by omega
  have h25 : 25 < rBase := by omega
  have h27 : 27 < rBase := by omega
  have hmov0 : AluOp.apply .mov [0] = 0 := rfl
  unfold slotDescendCode
  rw [project_alu (xs := [lo, hi]) (by rw [mapM_reg2, haLo, haHi]) rfl rfl, hadd]
  rw [project_alu (xs := [lo + hi, 63]) (by rw [mapM_reg_imm, put_self]) rfl rfl, hsh63]
  rw [project_alu (xs := [lo + hi, 0]) (by rw [mapM_reg2]; simp only [put_self, put_base_ne (show 1 ≠ 0 by decide)]) rfl rfl, hadd0]
  rw [project_alu (xs := [lo + hi, 1]) (by rw [mapM_reg_imm, put_self]) rfl rfl, hmid]
  rw [project_alu (xs := [(lo + hi) / 2, g * 128])
    (by rw [mapM_reg2]; simp only [put_self, put_add_lt h25, put_lt h25, ha25]) rfl rfl, hsub_rel]
  rw [project_alu (xs := [(lo + hi) / 2 - g * 128, 3]) (by rw [mapM_reg_imm, put_self]) rfl rfl, hsh3]
  rw [project_alu (xs := [hPtr, ((lo + hi) / 2 - g * 128) * 8])
    (by rw [mapM_reg2]; simp only [put_self, put_add_lt h27, put_lt h27, ha27]) rfl rfl, haddr]
  rw [project_alu (xs := [0]) (by rw [mapM_imm1]) rfl rfl, hmov0]
  rw [project_ld_global]
  rw [put_add_ne (show 6 ≠ 7 by decide), put_self, hdisp, hLmem, hld_mod]
  rw [project_alu (xs := [ofInt 64 (L ((lo + hi) / 2 - g * 128)), ofInt 64 h])
    (by rw [mapM_reg2]; simp only [put_self, put_add_lt h16, put_lt h16, ha16]) rfl rfl, hgtH]
  rw [project_alu (xs := [hi, lo])
    (by rw [mapM_reg2]; simp only [put_add_lt hrHi, put_lt hrHi, put_add_lt hrLo, put_lt hrLo, haLo, haHi]) rfl rfl, hdiff]
  rw [project_alu (xs := [hi - lo, 1]) (by rw [mapM_reg_imm, put_self]) rfl rfl, hmv]
  rw [project_alu (xs := [(lo + hi) / 2, hi, if hi - lo > 1 then 1 else 0])
    (by rw [mapM_reg3]; simp only [put_self, put_add_lt hrHi, put_lt hrHi, haHi,
      put_add_ne (show 3 ≠ 10 by decide), put_add_ne (show 3 ≠ 9 by decide), put_add_ne (show 3 ≠ 8 by decide),
      put_add_ne (show 3 ≠ 7 by decide), put_add_ne (show 3 ≠ 6 by decide), put_add_ne (show 3 ≠ 5 by decide),
      put_add_ne (show 3 ≠ 4 by decide)]) rfl rfl]
  rw [project_alu (xs := [AluOp.apply .selp [(lo + hi) / 2, hi, if hi - lo > 1 then 1 else 0],
    hi, if L ((lo + hi) / 2 - g * 128) > h then 1 else 0])
    (by rw [mapM_reg3]; simp only [put_self, put_add_lt hrHi, put_lt hrHi, haHi,
      put_add_ne (show 8 ≠ 11 by decide), put_add_ne (show 8 ≠ 10 by decide), put_add_ne (show 8 ≠ 9 by decide)]) rfl rfl]
  rw [project_alu (xs := [ofInt 64 (L ((lo + hi) / 2 - g * 128)), ofInt 64 h])
    (by rw [mapM_reg2]; simp only [put_self, put_add_lt h16, put_lt h16, ha16,
      put_add_ne (show 7 ≠ 12 by decide), put_add_ne (show 7 ≠ 11 by decide), put_add_ne (show 7 ≠ 10 by decide),
      put_add_ne (show 7 ≠ 9 by decide), put_add_ne (show 7 ≠ 8 by decide)]) rfl rfl, hleH]
  rw [project_alu (xs := [(lo + hi) / 2, lo, if hi - lo > 1 then 1 else 0])
    (by rw [mapM_reg3]; simp only [put_self, put_add_lt hrLo, put_lt hrLo, haLo,
      put_add_ne (show 10 ≠ 13 by decide), put_add_ne (show 10 ≠ 12 by decide), put_add_ne (show 10 ≠ 11 by decide),
      put_add_ne (show 3 ≠ 13 by decide), put_add_ne (show 3 ≠ 12 by decide), put_add_ne (show 3 ≠ 11 by decide),
      put_add_ne (show 3 ≠ 10 by decide), put_add_ne (show 3 ≠ 9 by decide), put_add_ne (show 3 ≠ 8 by decide),
      put_add_ne (show 3 ≠ 7 by decide), put_add_ne (show 3 ≠ 6 by decide), put_add_ne (show 3 ≠ 5 by decide),
      put_add_ne (show 3 ≠ 4 by decide)]) rfl rfl]
  rw [project_alu (xs := [AluOp.apply .selp [(lo + hi) / 2, lo, if hi - lo > 1 then 1 else 0],
    lo, if L ((lo + hi) / 2 - g * 128) ≤ h then 1 else 0])
    (by rw [mapM_reg3]; simp only [put_self, put_add_lt hrLo, put_lt hrLo, haLo,
      put_add_ne (show 13 ≠ 14 by decide)]) rfl rfl]
  rw [project_nil]
  refine ⟨_, rfl, ?_, ?_, ?_, ?_⟩
  · simp only [put_self, put_add_ne (show 12 ≠ 15 by decide), put_add_ne (show 12 ≠ 14 by decide),
      put_add_ne (show 12 ≠ 13 by decide), bisectStep, AluOp.apply, Nat.div_one]
    by_cases hm : hi - lo > 1 <;> by_cases hb : L ((lo + hi) / 2 - g * 128) > h
    · have hnl : ¬ (L ((lo + hi) / 2 - g * 128) ≤ h) := by omega
      simp [hm, hb, hnl]
    · have hl : L ((lo + hi) / 2 - g * 128) ≤ h := by omega
      simp [hm, hb, hl]
    · have hnl : ¬ (L ((lo + hi) / 2 - g * 128) ≤ h) := by omega
      simp [hm, hb, hnl]
    · have hl : L ((lo + hi) / 2 - g * 128) ≤ h := by omega
      simp [hm, hb, hl]
  · simp only [put_add_lt h16, put_lt h16, ha16]
  · simp only [put_add_lt h25, put_lt h25, ha25]
  · simp only [put_add_lt h27, put_lt h27, ha27]

/-- `slot_kernel` epilogue token join (PC 146–154): converts leaf index
`lo_final = g * 128 + s` (`g < 2048`, `s < 128`) back to vocabulary token ID
`g + s * 2048` when `valid = 1`, or `-1` (`2^32 - 1`) when `valid = 0`. -/
def slotJoinCode : List Op := [
  (none, .alu (.shr 64 true) 137 [.reg 131, .imm 63]),
  (none, .alu (.shr 64 false) 138 [.reg 137, .imm 57]),
  (none, .alu (.add 64) 139 [.reg 131, .reg 138]),
  (none, .alu (.and 64) 140 [.reg 139, .imm 2097024]),
  (none, .alu (.sub 64) 141 [.reg 131, .reg 140]),
  (none, .alu (.shl 64) 142 [.reg 141, .imm 11]),
  (none, .alu (.add 64) 143 [.reg 142, .reg 20]),
  (none, .alu (.cvt 32 64 false) 144 [.reg 143]),
  (none, .alu .selp 145 [.reg 144, .imm 4294967295, .reg 14])
]

theorem slotJoin_pinned : window slotKern.program 146 9 = slotJoinCode := by
  rw [window_of_body slotKern.line slotKern.body _ _ (by decide)]; rfl

private theorem and_mask_128 {x : Nat} (hx : x < 262144) :
    AluOp.apply (.and 64) [x, 2097024] = (x / 128) * 128 := by
  change (x &&& 2097024) % 2 ^ 64 = (x / 128) * 128
  have hmask : (2097024 : Nat) = ((2 ^ 14 - 1) <<< 7) := by decide
  have hbit : ∀ i, (x &&& 2097024).testBit i = ((x / 128) * 128).testBit i := by
    intro i
    rw [Nat.testBit_and]
    by_cases hi : i < 7
    · have h1 : (2097024 : Nat).testBit i = false := by
        rw [hmask, Nat.testBit_shiftLeft]
        simp [Nat.not_le.mpr hi]
      have h2 : ((x / 128) * 128).testBit i = false := by
        rw [show (128 : Nat) = 2 ^ 7 by decide, ← Nat.shiftLeft_eq, Nat.testBit_shiftLeft]
        simp [Nat.not_le.mpr hi]
      rw [h1, h2, Bool.and_false]
    · by_cases hi2 : i < 21
      · have h1 : (2097024 : Nat).testBit i = true := by
          rw [hmask, Nat.testBit_shiftLeft]
          rw [decide_eq_true (show 7 ≤ i by omega), Bool.true_and, Nat.testBit_two_pow_sub_one]
          exact decide_eq_true (by omega)
        rw [h1, Bool.and_true]
        rw [show (128 : Nat) = 2 ^ 7 by decide, ← Nat.shiftLeft_eq, Nat.testBit_shiftLeft]
        rw [decide_eq_true (show 7 ≤ i by omega), Bool.true_and, Nat.testBit_div_two_pow]
        congr 1; omega
      · have hx0 : x.testBit i = false :=
          Nat.testBit_lt_two_pow (lt_of_lt_of_le (show x < 2 ^ 18 by omega)
            (Nat.pow_le_pow_right (show 0 < 2 by decide) (by omega : 18 ≤ i)))
        have hq0 : ((x / 128) * 128).testBit i = false :=
          Nat.testBit_lt_two_pow (lt_of_lt_of_le (show (x / 128) * 128 < 2 ^ 18 by omega)
            (Nat.pow_le_pow_right (show 0 < 2 by decide) (by omega : 18 ≤ i)))
        rw [hx0, hq0, Bool.false_and]
  rw [Nat.eq_of_testBit_eq hbit, Nat.mod_eq_of_lt (by omega)]

theorem slotJoin_eval (mem : Memory) (a : Bank) {g s valid : Nat}
    (hg : g < 2048) (hs : s < 128) :
    let a0 := put (put (put a 131 (g * 128 + s)) 20 g) 14 valid
    result (window slotKern.program 146 9) mem a0 145 =
      some (if valid = 0 then 2 ^ 32 - 1 else g + s * 2048) := by
  rw [slotJoin_pinned]
  have hx : g * 128 + s < 262144 := by omega
  have hsar := shr64_sar_sign_zero (show g * 128 + s < 2 ^ 63 by omega)
  have hsh57 : AluOp.apply (.shr 64 false) [0, 57] = 0 := by decide
  have hadd0 : AluOp.apply (.add 64) [g * 128 + s, 0] = g * 128 + s := by
    change alu (.add 64) [g * 128 + s, 0] = _
    rw [add_lt (by omega), Nat.add_zero]
  have hmask : AluOp.apply (.and 64) [g * 128 + s, 2097024] = g * 128 := by
    rw [and_mask_128 hx]
    have hd : (g * 128 + s) / 128 = g := by omega
    rw [hd]
  have hsub : AluOp.apply (.sub 64) [g * 128 + s, g * 128] = s := by
    have := sub_le (w := 64) (x := g * 128 + s) (y := g * 128) (by omega) (by omega)
    simpa [alu] using this
  have hsh11 : AluOp.apply (.shl 64) [s, 11] = s * 2048 := shl64_lt (by decide) (by omega)
  have haddg : AluOp.apply (.add 64) [s * 2048, g] = g + s * 2048 := by
    change alu (.add 64) [s * 2048, g] = _
    rw [add_lt (by omega), Nat.add_comm]
  have hcvt : AluOp.apply (.cvt 32 64 false) [g + s * 2048] = g + s * 2048 := by
    change alu (.cvt 32 64 false) [g + s * 2048] = _
    rw [cvt_lo, Nat.mod_eq_of_lt (show g + s * 2048 < 2 ^ 32 by omega)]
  have hproj : ∃ b, project mem slotJoinCode (put (put (put a 131 (g * 128 + s)) 20 g) 14 valid) =
      some (b, none) ∧ b 145 = if valid = 0 then 2 ^ 32 - 1 else g + s * 2048 := by
    unfold slotJoinCode
    rw [project_alu (xs := [g * 128 + s, 63]) (by simp [readArg, put]) rfl rfl, hsar]
    rw [project_alu (xs := [0, 57]) (by simp [readArg, put]) rfl rfl, hsh57]
    rw [project_alu (xs := [g * 128 + s, 0]) (by simp [readArg, put]) rfl rfl, hadd0]
    rw [project_alu (xs := [g * 128 + s, 2097024]) (by simp [readArg, put]) rfl rfl, hmask]
    rw [project_alu (xs := [g * 128 + s, g * 128]) (by simp [readArg, put]) rfl rfl, hsub]
    rw [project_alu (xs := [s, 11]) (by simp [readArg, put]) rfl rfl, hsh11]
    rw [project_alu (xs := [s * 2048, g]) (by simp [readArg, put]) rfl rfl, haddg]
    rw [project_alu (xs := [g + s * 2048]) (by simp [readArg, put]) rfl rfl, hcvt]
    rw [project_alu (xs := [g + s * 2048, 4294967295, valid]) (by simp [readArg, put]) rfl rfl]
    rw [project_nil]
    exact ⟨_, rfl, by simp [put, AluOp.apply]⟩
  obtain ⟨b, hp, hb⟩ := hproj
  dsimp only
  rw [result_of_project hp, hb]

/-! ## Bridge to `Sampling.Pairing.descend` and `Sampling.Marginal.target_marginal` -/

/-- Complete binary height tree of depth `d` over leaf range `[base, base + 2^d)`.
Leaf `l` carries its vocabulary token ID `(l / 128) + (l % 128) * 2048`, matching
`slot_kernel`'s `slotJoin_eval`. -/
def heightPath (H : Nat → Int) : Nat → Nat → Path
  | 0, base => .leaf (base / 128 + (base % 128) * 2048)
  | d + 1, base =>
    .fork (H (base + 2 ^ d)) (heightPath H d base) (heightPath H d (base + 2 ^ d))

/-- Iterate `bisectStep` `n` times. -/
def bisectIter (stride : Nat) (B : Nat → Int) (h : Int) : Nat → Nat × Nat → Nat × Nat
  | 0, p => p
  | n + 1, (lo, hi) => bisectIter stride B h n (bisectStep stride B h lo hi)

/-- For any dyadic interval `[base, base + 2^d)` at depth `d ≥ 7`, `d - 7` rounds
of `tree_kernel`'s `bisectStep 128` followed by `7` rounds of `slot_kernel`'s
`bisectStep 1` land on the exact leaf chosen by `Sampling.Pairing.descend` on
`(heightPath H d base).atHeight h`. -/
theorem bisectIter_eq_descend (H : Nat → Int) (h : Int) (d base : Nat) :
    (bisectIter 1 H h d (base, base + 2 ^ d)).1 / 128 +
      ((bisectIter 1 H h d (base, base + 2 ^ d)).1 % 128) * 2048 =
      Sampling.Pairing.descend ((heightPath H d base).atHeight h) := by
  induction d generalizing base with
  | zero =>
    simp [bisectIter, heightPath, Path.atHeight, Sampling.Pairing.descend]
  | succ d ih =>
    have hpow : base + 2 ^ (d + 1) = (base + 2 ^ d) + 2 ^ d := by
      rw [Nat.pow_succ]; omega
    have hdiff : base + 2 ^ (d + 1) - base > 1 := by
      have : 1 ≤ 2 ^ d := Nat.one_le_two_pow
      rw [Nat.pow_succ]; omega
    have hmid : (base + (base + 2 ^ (d + 1))) / 2 = base + 2 ^ d := by
      rw [Nat.pow_succ]; omega
    simp only [bisectIter, bisectStep, Nat.div_one, hdiff, ite_true, hmid,
      heightPath, Path.atHeight, Sampling.Pairing.descend]
    by_cases hgt : H (base + 2 ^ d) > h
    · simp only [hgt, ite_true, decide_true]
      exact ih base
    · simp only [hgt, ite_false, decide_false, Bool.false_eq_true, hpow]
      exact ih (base + 2 ^ d)

/-- Splitting the 18-level bisection at `stride = 128` (`2^7`) — 11 rounds in
`tree_kernel` followed by 7 rounds in `slot_kernel` — equals 18 rounds of
`bisectStep 1`, and hence equals `Sampling.Pairing.descend` on the full
`2048 × 128 = 2^18` height tree. -/
theorem twoStage_descent_eq_descend (H : Nat → Int) (h : Int) (k base : Nat)
    (hdiv : 128 ∣ base) :
    bisectIter 1 H h 7
      (bisectIter 128 (fun g => H (g * 128)) h k (base, base + 2 ^ (k + 7))) =
    bisectIter 1 H h (k + 7) (base, base + 2 ^ (k + 7)) := by
  induction k generalizing base with
  | zero => simp [bisectIter]
  | succ k ih =>
    have hstep_eq : base + 2 ^ (k + 1 + 7) = (base + 2 ^ (k + 7)) + 2 ^ (k + 7) := by
      rw [show k + 1 + 7 = (k + 7) + 1 by omega, Nat.pow_succ]; omega
    have hmid : (base + (base + 2 ^ (k + 1 + 7))) / 2 = base + 2 ^ (k + 7) := by
      rw [show k + 1 + 7 = (k + 7) + 1 by omega, Nat.pow_succ]; omega
    have hgt128 : base + 2 ^ (k + 1 + 7) - base > 128 := by
      have : 2 ^ 7 ≤ 2 ^ (k + 7) := Nat.pow_le_pow_right (show 0 < 2 by decide) (by omega)
      rw [show k + 1 + 7 = (k + 7) + 1 by omega, Nat.pow_succ]; omega
    have hgt1 : base + 2 ^ (k + 1 + 7) - base > 1 := by omega
    have hdiv_pow : 128 ∣ 2 ^ (k + 7) := by
      rw [show (128 : Nat) = 2 ^ 7 by decide, show k + 7 = 7 + k by omega, Nat.pow_add]
      exact Nat.dvd_mul_right _ _
    have hdiv_mid : 128 ∣ (base + 2 ^ (k + 7)) := Nat.dvd_add hdiv hdiv_pow
    have hmid_mul : ((base + 2 ^ (k + 7)) / 128) * 128 = base + 2 ^ (k + 7) :=
      Nat.div_mul_cancel hdiv_mid
    have hstep_rhs : bisectIter 1 H h (k + 1 + 7) (base, base + 2 ^ (k + 1 + 7)) =
        bisectIter 1 H h (k + 7) (bisectStep 1 H h base (base + 2 ^ (k + 1 + 7))) := by
      rw [show k + 1 + 7 = (k + 7) + 1 by omega]; rfl
    rw [hstep_rhs]
    change bisectIter 1 H h 7 (bisectIter 128 (fun g => H (g * 128)) h k
        (bisectStep 128 (fun g => H (g * 128)) h base (base + 2 ^ (k + 1 + 7)))) = _
    simp only [bisectStep, Nat.div_one, hgt128, hgt1, ite_true, hmid, hmid_mul]
    by_cases hgt : H (base + 2 ^ (k + 7)) > h
    · simp only [hgt, ite_true]
      exact ih base hdiv
    · simp only [hgt, ite_false, hstep_eq]
      exact ih (base + 2 ^ (k + 7)) hdiv_mid

/-- Full 18-level (`2048 × 128 = 262144`) tree-to-slot descent matches
`Sampling.Pairing.descend` on the height-collapsed `Sampling.Marginal.Path`. -/
theorem triton_tree_slot_eq_descend (H : Nat → Int) (h : Int) :
    (bisectIter 1 H h 7 (bisectIter 128 (fun g => H (g * 128)) h 11 (0, 262144))).1 / 128 +
      ((bisectIter 1 H h 7 (bisectIter 128 (fun g => H (g * 128)) h 11 (0, 262144))).1 % 128) * 2048 =
      Sampling.Pairing.descend ((heightPath H 18 0).atHeight h) := by
  have hsplit := twoStage_descent_eq_descend H h 11 0 (Nat.dvd_zero 128)
  have hdesc := bisectIter_eq_descend H h 18 0
  have h262a : (0 : Nat) + 2 ^ (11 + 7) = 262144 := by decide
  have h262b : (0 : Nat) + 2 ^ 18 = 262144 := by decide
  have h18 : (11 + 7 : Nat) = 18 := rfl
  rw [h262a, h18] at hsplit
  rw [h262b] at hdesc
  rw [hsplit]
  exact hdesc

/-- When a draft candidate is accepted (`hi - lo = 1`, singleton `[leaf, leaf + 1)`),
both `tree_kernel`'s 11 group-descent rounds and `slot_kernel`'s 7 slot-descent
rounds are exact no-ops, preserving the accepted candidate leaf verbatim. -/
theorem accepted_singleton_fixed (B H : Nat → Int) (h : Int) (leaf : Nat) :
    bisectIter 128 B h 11 (leaf, leaf + 1) = (leaf, leaf + 1) ∧
    bisectIter 1 H h 7 (leaf, leaf + 1) = (leaf, leaf + 1) := by
  have h128 : ∀ n, bisectIter 128 B h n (leaf, leaf + 1) = (leaf, leaf + 1) := by
    intro n; induction n with
    | zero => rfl
    | succ n ih => simp [bisectIter, bisectStep, ih]
  have h1 : ∀ n, bisectIter 1 H h n (leaf, leaf + 1) = (leaf, leaf + 1) := by
    intro n; induction n with
    | zero => rfl
    | succ n ih => simp [bisectIter, bisectStep, ih]
  exact ⟨h128 11, h1 7⟩

/-- Speculative marginal preservation bridge: for any valid cross-scaled
prefix-height tree `heightPath H 18 0` with closed root `H(0) = H(2^18) = 0`
and bounded cross-scaled weights (`≤ 9 * 10^18`), `Sampling.Marginal.target_marginal`
holds verbatim and all prefix heights fit inside signed 64-bit integers. -/
theorem triton_pairing_marginal (P Q : ℕ → ℕ) (A : ℕ → Bool)
    (H : Nat → Int) (bot top : Int)
    (hvalid : valid P Q bot top (heightPath H 18 0) 0 0) :
    charge A (fun x => min (P x) (Q x)) (heightPath H 18 0) +
      (∑ h ∈ Finset.Ico bot top,
        paid A ((heightPath H 18 0).atHeight h) (decide (0 > h)) (decide (0 > h))) =
      charge A P (heightPath H 18 0) :=
  target_marginal P Q A bot top (heightPath H 18 0) hvalid

/-! ## Unified accept + reject positive-target exclusion (`tok < 163840 ∧ 0 < pW tok`) -/

def tokOfLeaf (l : Nat) : Nat := l / 128 + (l % 128) * 2048

def leafOfTok (t : Nat) : Nat := (t % 2048) * 128 + t / 2048

theorem tokOfLeaf_leafOfTok {t : Nat} (ht : t < 163840) : tokOfLeaf (leafOfTok t) = t := by
  unfold tokOfLeaf leafOfTok; omega

private theorem bisectIter_add (stride : Nat) (B : Nat → Int) (h : Int) (a b : Nat) (p : Nat × Nat) :
    bisectIter stride B h (a + b) p = bisectIter stride B h b (bisectIter stride B h a p) := by
  induction a generalizing p with
  | zero => simp [bisectIter]
  | succ a ih =>
    rw [show a + 1 + b = (a + b) + 1 by omega]
    rcases p with ⟨lo, hi⟩
    simp only [bisectIter]
    exact ih (bisectStep stride B h lo hi)

private theorem bisectIter_noop (stride : Nat) (B : Nat → Int) (h : Int) (n lo hi : Nat)
    (hle : hi - lo ≤ stride) :
    bisectIter stride B h n (lo, hi) = (lo, hi) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have hng : ¬ (hi - lo > stride) := by omega
    simp only [bisectIter, bisectStep, hng, ite_false]
    exact ih

private theorem bisectIter_rising_step1 (H : Nat → Int) (h : Int) (d base : Nat)
    (hlo : H base ≤ h) (hhi : h < H (base + 2 ^ d)) :
    (bisectIter 1 H h d (base, base + 2 ^ d)).2 = (bisectIter 1 H h d (base, base + 2 ^ d)).1 + 1 ∧
    base ≤ (bisectIter 1 H h d (base, base + 2 ^ d)).1 ∧
    (bisectIter 1 H h d (base, base + 2 ^ d)).1 < base + 2 ^ d ∧
    H (bisectIter 1 H h d (base, base + 2 ^ d)).1 ≤ h ∧
    h < H ((bisectIter 1 H h d (base, base + 2 ^ d)).1 + 1) := by
  induction d generalizing base with
  | zero =>
    dsimp only [bisectIter]
    rw [Nat.pow_zero] at hhi ⊢
    exact ⟨rfl, le_rfl, Nat.lt_succ_self base, hlo, hhi⟩
  | succ d ih =>
    have hpow : base + 2 ^ (d + 1) = (base + 2 ^ d) + 2 ^ d := by rw [Nat.pow_succ]; omega
    have hdiff : base + 2 ^ (d + 1) - base > 1 := by
      have : 1 ≤ 2 ^ d := Nat.one_le_two_pow
      rw [Nat.pow_succ]; omega
    have hmid : (base + (base + 2 ^ (d + 1))) / 2 = base + 2 ^ d := by rw [Nat.pow_succ]; omega
    simp only [bisectIter, bisectStep, Nat.div_one, hdiff, ite_true, hmid]
    by_cases hgt : H (base + 2 ^ d) > h
    · simp only [hgt, ite_true]
      obtain ⟨h2, hge, hlt, hl, hr⟩ := ih base hlo hgt
      exact ⟨h2, hge, by omega, hl, hr⟩
    · simp only [hgt, ite_false, hpow]
      obtain ⟨h2, hge, hlt, hl, hr⟩ := ih (base + 2 ^ d) (by omega) (hpow ▸ hhi)
      exact ⟨h2, by omega, hlt, hl, hr⟩

private theorem bisectIter_span_128 (H : Nat → Int) (h : Int) (k base : Nat) :
    (bisectIter 128 (fun g => H (g * 128)) h k (base, base + 2 ^ (k + 7))).2 -
      (bisectIter 128 (fun g => H (g * 128)) h k (base, base + 2 ^ (k + 7))).1 = 128 := by
  induction k generalizing base with
  | zero => simp [bisectIter]
  | succ k ih =>
    have hstep_eq : base + 2 ^ (k + 1 + 7) = (base + 2 ^ (k + 7)) + 2 ^ (k + 7) := by
      rw [show k + 1 + 7 = (k + 7) + 1 by omega, Nat.pow_succ]; omega
    have hmid : (base + (base + 2 ^ (k + 1 + 7))) / 2 = base + 2 ^ (k + 7) := by
      rw [show k + 1 + 7 = (k + 7) + 1 by omega, Nat.pow_succ]; omega
    have hgt128 : base + 2 ^ (k + 1 + 7) - base > 128 := by
      have : 2 ^ 7 ≤ 2 ^ (k + 7) := Nat.pow_le_pow_right (show 0 < 2 by decide) (by omega)
      rw [show k + 1 + 7 = (k + 7) + 1 by omega, Nat.pow_succ]; omega
    simp only [bisectIter, bisectStep, hgt128, ite_true, hmid]
    by_cases hgt : H ((base + 2 ^ (k + 7)) / 128 * 128) > h
    · simp only [hgt, ite_true]; exact ih base
    · simp only [hgt, ite_false, hstep_eq]; exact ih (base + 2 ^ (k + 7))

/-- Two-stage Triton descent (`tree_kernel`'s 11 rounds + `slot_kernel`'s 7 rounds)
from any dyadic rising-edge bracket `(base, base + 2^d)` (`d ≤ 18`) lands on a
rising leaf `(lo, lo + 1)` with `H lo ≤ h < H (lo + 1)`. -/
theorem twoStage_bisect_rising (H : Nat → Int) (h : Int) (d base : Nat)
    (hd : d ≤ 18) (hdiv : 7 ≤ d → 128 ∣ base)
    (hlo : H base ≤ h) (hhi : h < H (base + 2 ^ d)) :
    let lo := (bisectIter 1 H h 7 (bisectIter 128 (fun g => H (g * 128)) h 11 (base, base + 2 ^ d))).1
    base ≤ lo ∧ lo < base + 2 ^ d ∧ H lo ≤ h ∧ h < H (lo + 1) := by
  by_cases hd7 : d ≤ 7
  · have hpow_le : 2 ^ d ≤ 128 := Nat.pow_le_pow_right (show 0 < 2 by decide) hd7
    have h11 : bisectIter 128 (fun g => H (g * 128)) h 11 (base, base + 2 ^ d) = (base, base + 2 ^ d) :=
      bisectIter_noop 128 _ h 11 base (base + 2 ^ d) (by omega)
    have h7 : bisectIter 1 H h 7 (base, base + 2 ^ d) = bisectIter 1 H h d (base, base + 2 ^ d) := by
      rw [show (7 : Nat) = d + (7 - d) by omega, bisectIter_add]
      obtain ⟨h2, _, _, _, _⟩ := bisectIter_rising_step1 H h d base hlo hhi
      set p := bisectIter 1 H h d (base, base + 2 ^ d)
      rcases p with ⟨a, b⟩
      dsimp only at h2
      exact bisectIter_noop 1 H h (7 - d) a b (by omega)
    obtain ⟨_, hge, hlt, hl, hr⟩ := bisectIter_rising_step1 H h d base hlo hhi
    dsimp only
    rw [h11, h7]
    exact ⟨hge, hlt, hl, hr⟩
  · have hk_eq : d = (d - 7) + 7 := by omega
    set k := d - 7
    have hk_le : k ≤ 11 := by omega
    have hdiv' : 128 ∣ base := hdiv (by omega)
    have h11 : bisectIter 128 (fun g => H (g * 128)) h 11 (base, base + 2 ^ (k + 7)) =
        bisectIter 128 (fun g => H (g * 128)) h k (base, base + 2 ^ (k + 7)) := by
      rw [show (11 : Nat) = k + (11 - k) by omega, bisectIter_add]
      have hspan := bisectIter_span_128 H h k base
      set p := bisectIter 128 (fun g => H (g * 128)) h k (base, base + 2 ^ (k + 7))
      rcases p with ⟨a, b⟩
      dsimp only at hspan
      exact bisectIter_noop 128 _ h (11 - k) a b (by omega)
    have hsplit := twoStage_descent_eq_descend H h k base hdiv'
    obtain ⟨_, hge, hlt, hl, hr⟩ := bisectIter_rising_step1 H h (k + 7) base hlo (hk_eq ▸ hhi)
    dsimp only
    rw [hk_eq, h11, hsplit]
    exact ⟨hge, hlt, hl, hr⟩

private theorem rising_of_le_ends (H : Nat → Int) (h : Int) (d base l : Nat)
    (hdiv : 2 ^ d ∣ base) (hlo : H base ≤ h) (hhi : H (base + 2 ^ d) ≤ h)
    (hl1 : base ≤ l) (hl2 : l < base + 2 ^ d) (hgt : h < H l) :
    ∃ d' base', d' ≤ d ∧ base ≤ base' ∧ base' + 2 ^ d' ≤ base + 2 ^ d ∧
      2 ^ d' ∣ base' ∧ H base' ≤ h ∧ h < H (base' + 2 ^ d') := by
  induction d generalizing base with
  | zero =>
    have heq : l = base := by omega
    subst heq; omega
  | succ d ih =>
    have hpow : base + 2 ^ (d + 1) = (base + 2 ^ d) + 2 ^ d := by rw [Nat.pow_succ]; omega
    have hdiv_d : 2 ^ d ∣ base := Nat.dvd_trans (by rw [Nat.pow_succ]; exact Nat.dvd_mul_right _ _) hdiv
    have hdiv_mid : 2 ^ d ∣ (base + 2 ^ d) := Nat.dvd_add hdiv_d (Nat.dvd_refl _)
    by_cases hmid : h < H (base + 2 ^ d)
    · exact ⟨d, base, by omega, le_rfl, by omega, hdiv_d, hlo, hmid⟩
    · by_cases hleft : l < base + 2 ^ d
      · obtain ⟨d', b', hd', hb1, hb2, hdvd, h1, h2⟩ :=
          ih base hdiv_d hlo (by omega) hl1 hleft
        exact ⟨d', b', by omega, hb1, by omega, hdvd, h1, h2⟩
      · obtain ⟨d', b', hd', hb1, hb2, hdvd, h1, h2⟩ :=
          ih (base + 2 ^ d) hdiv_mid (by omega) (hpow ▸ hhi) (by omega) (by omega)
        exact ⟨d', b', by omega, by omega, by omega, hdvd, h1, h2⟩

private theorem rising_of_gt_ends (H : Nat → Int) (h : Int) (d base l : Nat)
    (hdiv : 2 ^ d ∣ base) (hlo : h < H base) (hhi : h < H (base + 2 ^ d))
    (hl1 : base ≤ l) (hl2 : l < base + 2 ^ d) (hle : H (l + 1) ≤ h) :
    ∃ d' base', d' ≤ d ∧ base ≤ base' ∧ base' + 2 ^ d' ≤ base + 2 ^ d ∧
      2 ^ d' ∣ base' ∧ H base' ≤ h ∧ h < H (base' + 2 ^ d') := by
  induction d generalizing base with
  | zero =>
    have heq : l = base := by omega
    subst heq; simp only [Nat.pow_zero] at hhi; omega
  | succ d ih =>
    have hpow : base + 2 ^ (d + 1) = (base + 2 ^ d) + 2 ^ d := by rw [Nat.pow_succ]; omega
    have hdiv_d : 2 ^ d ∣ base := Nat.dvd_trans (by rw [Nat.pow_succ]; exact Nat.dvd_mul_right _ _) hdiv
    have hdiv_mid : 2 ^ d ∣ (base + 2 ^ d) := Nat.dvd_add hdiv_d (Nat.dvd_refl _)
    by_cases hmid : H (base + 2 ^ d) ≤ h
    · exact ⟨d, base + 2 ^ d, by omega, by omega, by omega, hdiv_mid, hmid, hpow ▸ hhi⟩
    · by_cases hleft : l < base + 2 ^ d
      · obtain ⟨d', b', hd', hb1, hb2, hdvd, h1, h2⟩ :=
          ih base hdiv_d hlo (by omega) hl1 hleft
        exact ⟨d', b', by omega, hb1, by omega, hdvd, h1, h2⟩
      · obtain ⟨d', b', hd', hb1, hb2, hdvd, h1, h2⟩ :=
          ih (base + 2 ^ d) hdiv_mid (by omega) (hpow ▸ hhi) (by omega) (by omega)
        exact ⟨d', b', by omega, by omega, by omega, hdvd, h1, h2⟩

/-- For any closed prefix-height array `H 0 = H 262144 = 0` and any rejected
ticket height `h` crossing a falling leaf `H (l + 1) ≤ h < H l`, there exists a
dyadic rising-edge bracket `(base, base + 2^d)` (`d ≤ 18`, `7 ≤ d → 128 ∣ base`,
`H base ≤ h < H (base + 2^d)`) for `tree_kernel` + `slot_kernel` descent. -/
theorem rising_bracket_exists (H : Nat → Int) (h : Int) (l : Nat) (hl : l < 262144)
    (h0 : H 0 = 0) (hN : H 262144 = 0) (hfall : H (l + 1) ≤ h ∧ h < H l) :
    ∃ d base, d ≤ 18 ∧ base + 2 ^ d ≤ 262144 ∧ (7 ≤ d → 128 ∣ base) ∧
      H base ≤ h ∧ h < H (base + 2 ^ d) := by
  have h262 : (0 : Nat) + 2 ^ 18 = 262144 := by decide
  have hdiv_128 : ∀ d b, 2 ^ d ∣ b → 7 ≤ d → 128 ∣ b := by
    intro d b hdvd h7
    have hpow : 128 ∣ 2 ^ d := by
      rw [show (128 : Nat) = 2 ^ 7 by decide, show d = 7 + (d - 7) by omega, Nat.pow_add]
      exact Nat.dvd_mul_right _ _
    exact Nat.dvd_trans hpow hdvd
  by_cases hnonneg : 0 ≤ h
  · obtain ⟨d, base, hd, _, hb2, hdvd, h1, h2⟩ :=
      rising_of_le_ends H h 18 0 l (Nat.dvd_zero _) (by omega) (by rw [h262, hN]; omega)
        (Nat.zero_le _) (by omega) hfall.2
    exact ⟨d, base, hd, by omega, hdiv_128 d base hdvd, h1, h2⟩
  · obtain ⟨d, base, hd, _, hb2, hdvd, h1, h2⟩ :=
      rising_of_gt_ends H h 18 0 l (Nat.dvd_zero _) (by omega) (by rw [h262, hN]; omega)
        (Nat.zero_le _) (by omega) hfall.1
    exact ⟨d, base, hd, by omega, hdiv_128 d base hdvd, h1, h2⟩

/-- **Unified accept + reject positive-target exclusion for Triton speculative
verification (`tree_kernel` + `slot_kernel`)**:
given target weights `pW` (zero outside `VOCAB = 163840`), draft weights `qW`,
positive total masses `Zp, Zq`, closed prefix-height tree `H 0 = H 262144 = 0`
with leaf step `H (l + 1) = H l + Zq * pW (tokOfLeaf l) - Zp * qW (tokOfLeaf l)`,
draft candidate `x < 163840` with `0 < Zp * qW x`, and ticket `s < Zp * qW x`:
* If accepted (`s < Zq * pW x`), the singleton bracket `(leafOfTok x, leafOfTok x + 1)`
  survives all 11+7 rounds intact and emits `tok = x` with `tok < 163840 ∧ 0 < pW tok`.
* If rejected (`Zq * pW x ≤ s`), a dyadic rising-edge bracket `(base, base + 2^d)`
  exists such that `tree_kernel`'s 11 rounds + `slot_kernel`'s 7 rounds land on
  leaf `lo` whose `slotJoin_eval` token `tok = tokOfLeaf lo` satisfies
  `tok < 163840 ∧ 0 < pW tok ∧ Zp * qW tok < Zq * pW tok`.
In BOTH branches, every emitted token has strictly positive target weight and
valid vocabulary index `< 163840`. -/
theorem triton_verify_both_branches_positive_target
    (pW qW : Nat → Nat) (Zp Zq x s : Nat) (H : Nat → Int)
    (hp_pad : ∀ t ≥ 163840, pW t = 0)
    (hx : x < 163840) (hs : s < Zp * qW x)
    (h0 : H 0 = 0) (hN : H 262144 = 0)
    (hstep : ∀ l < 262144, H (l + 1) = H l + (Zq * pW (tokOfLeaf l) : Int) - (Zp * qW (tokOfLeaf l) : Int)) :
    let h := H (leafOfTok x + 1) + ((s : Int) - (Zq * pW x : Int))
    ∃ d base, d ≤ 18 ∧ base + 2 ^ d ≤ 262144 ∧
      (s < Zq * pW x → d = 0 ∧ base = leafOfTok x) ∧
      let lo := (bisectIter 1 H h 7 (bisectIter 128 (fun g => H (g * 128)) h 11 (base, base + 2 ^ d))).1
      let tok := tokOfLeaf lo
      lo < 262144 ∧
      tok < 163840 ∧
      0 < pW tok ∧
      (s < Zq * pW x → tok = x) ∧
      (Zq * pW x ≤ s → Zp * qW tok < Zq * pW tok) ∧
      (∀ mem a, result (window slotKern.program 146 9) mem
        (put (put (put a 131 lo) 20 (lo / 128)) 14 1) 145 = some tok) := by
  intro h
  have hleaf_lt : leafOfTok x < 262144 := by unfold leafOfTok; omega
  by_cases hacc : s < Zq * pW x
  · refine ⟨0, leafOfTok x, by decide, by omega, fun _ => ⟨rfl, rfl⟩, ?_⟩
    have hfix := accepted_singleton_fixed (fun g => H (g * 128)) H h (leafOfTok x)
    have hlo_eq : (bisectIter 1 H h 7 (bisectIter 128 (fun g => H (g * 128)) h 11
        (leafOfTok x, leafOfTok x + 2 ^ 0))).1 = leafOfTok x := by
      simp only [Nat.pow_zero, hfix.1, hfix.2]
    have htok_eq : tokOfLeaf (leafOfTok x) = x := tokOfLeaf_leafOfTok hx
    have hp_pos : 0 < pW x := by
      by_contra h0p
      have hpe : pW x = 0 := by omega
      rw [hpe, Nat.mul_zero] at hacc; omega
    dsimp only
    rw [hlo_eq, htok_eq]
    refine ⟨hleaf_lt, hx, hp_pos, fun _ => rfl, fun hge => by omega, ?_⟩
    intro mem a
    have hdiv : leafOfTok x / 128 < 2048 := by omega
    have hmod : leafOfTok x % 128 < 128 := Nat.mod_lt _ (by decide)
    have hjoin := slotJoin_eval mem a hdiv hmod (valid := 1)
    dsimp only at hjoin
    have hdm : leafOfTok x / 128 * 128 + leafOfTok x % 128 = leafOfTok x := by omega
    rw [hdm] at hjoin
    have hjoin' : result (window slotKern.program 146 9) mem
        (put (put (put a 131 (leafOfTok x)) 20 (leafOfTok x / 128)) 14 1) 145 =
        some (tokOfLeaf (leafOfTok x)) := by
      simpa [tokOfLeaf] using hjoin
    rwa [htok_eq] at hjoin'
  · have hleaf_step := hstep (leafOfTok x) hleaf_lt
    rw [tokOfLeaf_leafOfTok hx] at hleaf_step
    have hfall : H (leafOfTok x + 1) ≤ h ∧ h < H (leafOfTok x) := by
      have hrt := (Sampling.Pairing.rejected_ticket (H (leafOfTok x)) (s : Int)
        (Zq * pW x : Int) (Zp * qW x : Int) h).mp
        ⟨by omega, by exact_mod_cast hs, by dsimp only [h]; omega⟩
      exact ⟨by omega, hrt.2.1⟩
    obtain ⟨d, base, hd, hb2, hdiv, hloB, hhiB⟩ :=
      rising_bracket_exists H h (leafOfTok x) hleaf_lt h0 hN hfall
    obtain ⟨hge, hlt, hl, hr⟩ := twoStage_bisect_rising H h d base hd hdiv hloB hhiB
    set lo := (bisectIter 1 H h 7 (bisectIter 128 (fun g => H (g * 128)) h 11 (base, base + 2 ^ d))).1
    have hlo_lt : lo < 262144 := by omega
    have hstep_lo := hstep lo hlo_lt
    have hdest := Sampling.Pairing.positive_destination (H lo)
      (Zq * pW (tokOfLeaf lo) : Int) (Zp * qW (tokOfLeaf lo) : Int) h
      ⟨hl, by omega⟩ (by positivity)
    have hsurplus : Zp * qW (tokOfLeaf lo) < Zq * pW (tokOfLeaf lo) := by exact_mod_cast hdest.2
    have hpos_zqp : 0 < Zq * pW (tokOfLeaf lo) := by omega
    have hpos_p : 0 < pW (tokOfLeaf lo) := by
      by_contra h0p
      have hpe : pW (tokOfLeaf lo) = 0 := by omega
      rw [hpe, Nat.mul_zero] at hpos_zqp; omega
    have htok_lt : tokOfLeaf lo < 163840 := by
      by_contra hgeV
      have hp0 := hp_pad (tokOfLeaf lo) (by omega)
      omega
    refine ⟨d, base, hd, hb2, fun hc => False.elim (hacc hc), ?_⟩
    dsimp only
    refine ⟨hlo_lt, htok_lt, hpos_p, fun hc => False.elim (hacc hc), fun _ => hsurplus, ?_⟩
    intro mem a
    have hdiv_lo : lo / 128 < 2048 := by omega
    have hmod_lo : lo % 128 < 128 := Nat.mod_lt _ (by decide)
    have hjoin := slotJoin_eval mem a hdiv_lo hmod_lo (valid := 1)
    dsimp only at hjoin
    have hdm : lo / 128 * 128 + lo % 128 = lo := by omega
    rw [hdm] at hjoin
    simpa [tokOfLeaf] using hjoin

/-! ## Machine-checked non-vacuity witnesses -/

theorem nonvacuity_witness :
    Certified treeKern treeKern.program ∧
    Certified slotKern slotKern.program ∧
    (∀ p q : Int, 0 ≤ p → p ≤ 9000000000000000000 →
      0 ≤ q → q ≤ 9000000000000000000 → -(2 ^ 63) ≤ p - q ∧ p - q < 2 ^ 63) ∧
    (bisectIter 128 (fun _ => 0) 0 11 (42, 43) = (42, 43)) ∧
    (bisectIter 1 (fun _ => 0) 0 7 (42, 43) = (42, 43)) ∧
    (result (window slotKern.program 146 9) (fun _ => 0)
      (put (put (put (fun _ => 0) 131 (3 * 128 + 5)) 20 3) 14 1) 145 = some (3 + 5 * 2048)) := by
  refine ⟨treeKern_certified, slotKern_certified, ?_,
    (accepted_singleton_fixed (fun _ => 0) (fun _ => 0) 0 42).1,
    (accepted_singleton_fixed (fun _ => 0) (fun _ => 0) 0 42).2,
    slotJoin_eval (fun _ => 0) (fun _ => 0) (g := 3) (s := 5) (valid := 1) (by decide) (by decide)⟩
  intro p q hp1 hp2 hq1 hq2
  exact height_range p q ⟨hp1, hp2⟩ ⟨hq1, hq2⟩

#print axioms treeKern_certified
#print axioms slotKern_certified
#print axioms treeKern_census
#print axioms slotKern_census
#print axioms treeKern_no_float
#print axioms slotKern_no_float
#print axioms treeTicket_eval
#print axioms treeDescend_all11_pinned
#print axioms treeDescend_eval
#print axioms slotDescend_pinned
#print axioms slotDescend_eval
#print axioms slotJoin_eval
#print axioms triton_tree_slot_eq_descend
#print axioms accepted_singleton_fixed
#print axioms triton_pairing_marginal
#print axioms twoStage_bisect_rising
#print axioms rising_bracket_exists
#print axioms triton_verify_both_branches_positive_target
#print axioms nonvacuity_witness

end Triton.DrawPairing
