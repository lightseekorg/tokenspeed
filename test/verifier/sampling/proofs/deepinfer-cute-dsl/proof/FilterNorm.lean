import FilterPTX
import Project
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Slice B1a: Normalizer, Parameter Clamping, Butterfly Reduction & Masked Gate

Verifies the prologue parameter clamp (`PC 29..35`), butterfly shared-memory
addressing (`PC 38..45`), 8-level descending XOR butterfly CTA reduction
(`_reduce`), online softmax algebraic invariant (`_normalizer`), and the
`masked = (offset == +inf)` filter-bypass gate (`PC 722..739`, `PC 740..751`)
directly over `rounded.program` (`sample.rn.ptx`, `unfused = 0`).
-/

namespace TS856.Filter
open Lachesis Lachesis.Front
set_option maxRecDepth 80000
set_option maxHeartbeats 24000000

/-- Deterministic ALU-only projection accepting exact integer and IEEE-754 ALU ops. -/
def evalAlu : List TS856.Op → Bank → Option Bank
  | [], a => some a
  | (none, .alu o d srcs) :: rest, a =>
    match srcs.mapM (readArg a) with
    | some xs =>
      if xs.length == o.arity then
        match o.unspec xs with
        | some _ => none
        | none => evalAlu rest (put a d (o.apply xs))
      else none
    | none => none
  | _, _ => none

/-- Deterministic ALU + terminal conditional branch projection. -/
def evalAluBra : List TS856.Op → Bank → Option Outcome
  | [], a => some (a, none)
  | [(some (p, true), .bra pc)], a => some (a, some (pc, a p))
  | (none, .alu o d srcs) :: rest, a =>
    match srcs.mapM (readArg a) with
    | some xs =>
      if xs.length == o.arity then
        match o.unspec xs with
        | some _ => none
        | none => evalAluBra rest (put a d (o.apply xs))
      else none
    | none => none
  | _, _ => none

@[simp] theorem put_self (a : Bank) (i v : Nat) : put a i v i = v := by
  simp [put]

theorem put_other (a : Bank) (i j v : Nat) (h : j ≠ i) : put a i v j = a j := by
  simp [put, h]

theorem evalAlu_step (o : AluOp) (d : Reg) (srcs : List (Src Reg)) (rest : List TS856.Op) (a : Bank)
    (xs : List Nat) (hxs : srcs.mapM (readArg a) = some xs) (har : xs.length = o.arity)
    (hu : o.unspec xs = none) :
    evalAlu ((none, .alu o d srcs) :: rest) a = evalAlu rest (put a d (o.apply xs)) := by
  simp [evalAlu, hxs, har, hu]

theorem evalAluBra_step (o : AluOp) (d : Reg) (srcs : List (Src Reg)) (rest : List TS856.Op) (a : Bank)
    (xs : List Nat) (hxs : srcs.mapM (readArg a) = some xs) (har : xs.length = o.arity)
    (hu : o.unspec xs = none) :
    evalAluBra ((none, .alu o d srcs) :: rest) a = evalAluBra rest (put a d (o.apply xs)) := by
  simp [evalAluBra, hxs, har, hu]

/-! ## 1. Prologue parameter clamping (`PC 29..35`) -/

/-- The unsigned wraparound range test emitted by NVCC at `PC 29..31` for
    `k <= 0 || k >= 163840`: `(k - 163840) <_u (2^32 - 163839)`. -/
def clampKWord (k : Nat) : Nat :=
  let shifted := alu (.add 32) [k, 4294803456]
  let outOfRange := alu (.setp .lt 32 false) [shifted, 4294803457]
  alu .selp [163841, k, outOfRange]

/-- Exact equivalence of the PTX unsigned wraparound trick with signed `k ≤ 0 ∨ k ≥ 163840`. -/
theorem clampK_exact (k : Nat) (hk : k < 2 ^ 32) :
    clampKWord k = if toInt 32 k ≤ 0 ∨ 163840 ≤ toInt 32 k then 163841 else k := by
  have hto : toInt 32 k = if k < 2 ^ 31 then (k : Int) else (k : Int) - 2 ^ 32 := by
    unfold toInt; rw [Nat.mod_eq_of_lt hk]
  have hsh : alu (.add 32) [k, 4294803456] = (k + 4294803456) % 2 ^ 32 := rfl
  dsimp only [clampKWord]
  rw [hsh, cmp32 (Nat.mod_lt _ (by omega)) (by omega), hto]
  by_cases hneg : k < 2 ^ 31
  · rw [ite_eq_left hneg]
    by_cases hin : 1 ≤ k ∧ k < 163840
    · have hm : (k + 4294803456) % 2 ^ 32 = k + 4294803456 := Nat.mod_eq_of_lt (by omega)
      rw [hm, ite_eq_right (by omega), ite_eq_right (by omega)]
      rfl
    · have hm : (k + 4294803456) % 2 ^ 32 < 4294803457 := by omega
      rw [ite_eq_left hm, ite_eq_left (by omega)]
      rfl
  · rw [ite_eq_right hneg]
    have hm : (k + 4294803456) % 2 ^ 32 < 4294803457 := by omega
    rw [ite_eq_left hm, ite_eq_left (by omega)]
    rfl

/-- Projection of `PC 29..31` on `rounded.program` computes `clampKWord`. -/
theorem paramClamp_k_ptx (a : Bank) (k : Nat) :
    (evalAlu (window rounded.program 29 3) (put a 31 k)).map (fun b => b 34) =
      some (clampKWord k) := by
  have hw : window rounded.program 29 3 = paramClamp.take 3 := by
    have h := pinned.paramClamp_eq
    unfold window at h ⊢
    have h2 : (rounded.program.body.drop 29).take 3 =
        ((rounded.program.body.drop 29).take 7).take 3 := by
      rw [List.take_take]; rfl
    rw [h2, h]
  rw [hw]
  dsimp only [paramClamp, List.take_succ_cons, List.take_zero]
  rw [evalAlu_step _ _ _ _ _ [k, 4294803456] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [alu (.add 32) [k, 4294803456], 4294803457]
      (by simp [readArg, put]; rfl) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [163841, k, alu (.setp .lt 32 false) [alu (.add 32) [k, 4294803456], 4294803457]]
      (by simp [readArg, put]; rfl) rfl rfl]
  simp [evalAlu, clampKWord, alu]

private theorem fsetp_le_f32_zero_self :
    alu (.fsetp { lt := true, eq := true, gt := false, un := false } Float.f32 false 1) [0, 0] = 1 := by decide
private theorem fsetp_le_f32_negZero :
    alu (.fsetp { lt := true, eq := true, gt := false, un := false } Float.f32 false 1) [2147483648, 0] = 1 := by decide
private theorem fsetp_le_f32_one :
    alu (.fsetp { lt := true, eq := true, gt := false, un := false } Float.f32 false 1) [1065353216, 0] = 0 := by decide
private theorem flt_div_one_zero_unspec :
    (AluOp.flt Float.Arith.div Float.f32 1 Float.Mode.rn false false).unspec [1065353216, 0] = none := by decide
private theorem flt_div_one_negZero_unspec :
    (AluOp.flt Float.Arith.div Float.f32 1 Float.Mode.rn false false).unspec [1065353216, 2147483648] = none := by decide
private theorem flt_div_one_one_unspec :
    (AluOp.flt Float.Arith.div Float.f32 1 Float.Mode.rn false false).unspec [1065353216, 1065353216] = none := by decide
private theorem flt_div_one_one_apply :
    alu (.flt Float.Arith.div Float.f32 1 Float.Mode.rn false false) [1065353216, 1065353216] = 1065353216 := by decide

/-- Generic symbolic step through all 7 instructions of `paramClamp` (`PC 29..35`). -/
theorem paramClamp_eval (a : Bank) (temp k : Nat)
    (hdiv : (AluOp.flt Float.Arith.div Float.f32 1 Float.Mode.rn false false).unspec [1065353216, temp] = none) :
    let p := alu (.fsetp { lt := true, eq := true, gt := false, un := false } Float.f32 false 1) [temp, 0]
    let inv := alu (.flt Float.Arith.div Float.f32 1 Float.Mode.rn false false) [1065353216, temp]
    (evalAlu (window rounded.program 29 7) (put (put a 27 temp) 31 k)).map
        (fun b => (b 36, b 38)) =
      some (alu .selp [1, clampKWord k, p], alu .selp [1065353216, inv, p]) := by
  rw [pinned.paramClamp_eq]
  dsimp only [paramClamp]
  rw [evalAlu_step _ _ _ _ _ [k, 4294803456] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [alu (.add 32) [k, 4294803456], 4294803457]
      (by simp [readArg, put]; rfl) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [163841, k, alu (.setp .lt 32 false) [alu (.add 32) [k, 4294803456], 4294803457]]
      (by simp [readArg, put]; rfl) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [temp, 0] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [1, clampKWord k,
        alu (.fsetp { lt := true, eq := true, gt := false, un := false } Float.f32 false 1) [temp, 0]]
      (by simp [readArg, put, clampKWord, alu]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [1065353216, temp] (by simp [readArg, put]) rfl hdiv]
  rw [evalAlu_step _ _ _ _ _ [1065353216,
        alu (.flt Float.Arith.div Float.f32 1 Float.Mode.rn false false) [1065353216, temp],
        alu (.fsetp { lt := true, eq := true, gt := false, un := false } Float.f32 false 1) [temp, 0]]
      (by simp [readArg, put, alu]) rfl rfl]
  simp [evalAlu, put, alu]

theorem paramClamp_greedy_zero (a : Bank) (k : Nat) :
    (evalAlu (window rounded.program 29 7) (put (put a 27 0) 31 k)).map
        (fun b => (b 36, b 38)) = some (1, 1065353216) := by
  have h := paramClamp_eval a 0 k flt_div_one_zero_unspec
  dsimp only at h
  rw [fsetp_le_f32_zero_self] at h
  simpa [alu, AluOp.apply] using h

theorem paramClamp_greedy_negZero (a : Bank) (k : Nat) :
    (evalAlu (window rounded.program 29 7) (put (put a 27 2147483648) 31 k)).map
        (fun b => (b 36, b 38)) = some (1, 1065353216) := by
  have h := paramClamp_eval a 2147483648 k flt_div_one_negZero_unspec
  dsimp only at h
  rw [fsetp_le_f32_negZero] at h
  simpa [alu, AluOp.apply] using h

theorem paramClamp_unit_temp (a : Bank) (k : Nat) :
    (evalAlu (window rounded.program 29 7) (put (put a 27 1065353216) 31 k)).map
        (fun b => (b 36, b 38)) = some (clampKWord k, 1065353216) := by
  have h := paramClamp_eval a 1065353216 k flt_div_one_one_unspec
  dsimp only at h
  rw [fsetp_le_f32_one, flt_div_one_one_apply] at h
  simpa [alu, AluOp.apply] using h

/-! ## 2. Butterfly shared-memory addressing (`PC 38..45`) & 8-level XOR reduction -/

theorem bflyAddrs_ptx (a : Bank) (base tid : Nat) (ht : tid < 256) (hb : base + 9252 ≤ 2 ^ 32) :
    (evalAlu (window rounded.program 38 8) (put (put a 13 base) 16 tid)).map
        (fun b => (b 42, b 44, b 46, b 48)) =
      some (base + 4 * tid, base + 4 * (tid ^^^ 128), base + 4 * (tid ^^^ 64), base + 4 * (tid ^^^ 32)) := by
  have hshl : alu (.shl 32) [tid, 2] = 4 * tid := by
    rw [shl32 (by decide) (by omega)]; ring
  have hxor128 : alu (.xor 32) [4 * tid, 512] = 4 * (tid ^^^ 128) := by
    change (4 * tid ^^^ 512) % 2 ^ 32 = 4 * (tid ^^^ 128)
    exact (by decide : ∀ t < 256, (4 * t ^^^ 512) % 2 ^ 32 = 4 * (t ^^^ 128)) tid ht
  have hxor64 : alu (.xor 32) [4 * tid, 256] = 4 * (tid ^^^ 64) := by
    change (4 * tid ^^^ 256) % 2 ^ 32 = 4 * (tid ^^^ 64)
    exact (by decide : ∀ t < 256, (4 * t ^^^ 256) % 2 ^ 32 = 4 * (t ^^^ 64)) tid ht
  have hxor32 : alu (.xor 32) [4 * tid, 128] = 4 * (tid ^^^ 32) := by
    change (4 * tid ^^^ 128) % 2 ^ 32 = 4 * (tid ^^^ 32)
    exact (by decide : ∀ t < 256, (4 * t ^^^ 128) % 2 ^ 32 = 4 * (t ^^^ 32)) tid ht
  have hx128b : tid ^^^ 128 < 256 := (by decide : ∀ t < 256, t ^^^ 128 < 256) tid ht
  have hx64b : tid ^^^ 64 < 256 := (by decide : ∀ t < 256, t ^^^ 64 < 256) tid ht
  have hx32b : tid ^^^ 32 < 256 := (by decide : ∀ t < 256, t ^^^ 32 < 256) tid ht
  rw [pinned.bflyAddrs_eq]
  dsimp only [bflyAddrs]
  rw [evalAlu_step _ _ _ _ _ [tid, 2] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.shl 32).apply [tid, 2] = 4 * tid from hshl]
  rw [evalAlu_step _ _ _ _ _ [base, 4 * tid] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.add 32).apply [base, 4 * tid] = base + 4 * tid from add32 (by omega)]
  rw [evalAlu_step _ _ _ _ _ [4 * tid, 512] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.xor 32).apply [4 * tid, 512] = 4 * (tid ^^^ 128) from hxor128]
  rw [evalAlu_step _ _ _ _ _ [base, 4 * (tid ^^^ 128)] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.add 32).apply [base, 4 * (tid ^^^ 128)] = base + 4 * (tid ^^^ 128) from add32 (by omega)]
  rw [evalAlu_step _ _ _ _ _ [4 * tid, 256] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.xor 32).apply [4 * tid, 256] = 4 * (tid ^^^ 64) from hxor64]
  rw [evalAlu_step _ _ _ _ _ [base, 4 * (tid ^^^ 64)] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.add 32).apply [base, 4 * (tid ^^^ 64)] = base + 4 * (tid ^^^ 64) from add32 (by omega)]
  rw [evalAlu_step _ _ _ _ _ [4 * tid, 128] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.xor 32).apply [4 * tid, 128] = 4 * (tid ^^^ 32) from hxor32]
  rw [evalAlu_step _ _ _ _ _ [base, 4 * (tid ^^^ 32)] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.add 32).apply [base, 4 * (tid ^^^ 32)] = base + 4 * (tid ^^^ 32) from add32 (by omega)]
  simp [evalAlu, put]

/-- One level of XOR butterfly reduction at stride `delta`. -/
def bflyStep {α : Type} (op : α → α → α) (delta : Nat) (v : Nat → α) (t : Nat) : α :=
  op (v t) (v (t ^^^ delta))

/-- Full descending 8-level CTA butterfly (`delta = 128, 64, 32, 16, 8, 4, 2, 1`),
    matching `_reduce` (3 shared-memory levels + 5 warp `shfl.sync.bfly` levels). -/
def bflyReduce {α : Type} (op : α → α → α) (v : Nat → α) : Nat → α :=
  bflyStep op 1 <|
    bflyStep op 2 <|
      bflyStep op 4 <|
        bflyStep op 8 <|
          bflyStep op 16 <|
            bflyStep op 32 <|
              bflyStep op 64 <|
                bflyStep op 128 v

/-- Folding a commutative associative operation over a power-of-2 block `[base, base + 2^k)`. -/
def blockFold {α : Type} (op : α → α → α) (v : Nat → α) : Nat → Nat → α
  | 0, base => v base
  | k + 1, base => op (blockFold op v k base) (blockFold op v k (base + 2 ^ k))

/-- Ascending butterfly `2^0, ..., 2^(k-1)`. -/
def bflyUp {α : Type} (op : α → α → α) (v : Nat → α) : Nat → Nat → α
  | 0, t => v t
  | k + 1, t => bflyStep op (2 ^ k) (bflyUp op v k) t

private theorem xor_one_even (n : Nat) (h : n % 2 = 0) : n ^^^ 1 = n + 1 := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_xor]
  cases i with
  | zero =>
    simp only [Nat.testBit_zero, show (1 : Nat) % 2 = 1 by decide, decide_true, Bool.xor_true]
    rw [h]; simp [show (n + 1) % 2 = 1 by omega]
  | succ j =>
    have h1 : (1 : Nat).testBit (j + 1) = false := by
      apply Nat.testBit_lt_two_pow
      have : 2 ^ 1 ≤ 2 ^ (j + 1) := Nat.pow_le_pow_right (by decide) (by omega)
      omega
    rw [h1, Bool.xor_false]
    have hdiv : (n + 1) / 2 = n / 2 := by omega
    rw [Nat.testBit_succ, Nat.testBit_succ, hdiv]

private theorem xor_one_odd (n : Nat) (h : n % 2 = 1) : n ^^^ 1 = n - 1 := by
  have hev : (n - 1) % 2 = 0 := by omega
  have h1 := xor_one_even (n - 1) hev
  have h2 : n - 1 + 1 = n := by omega
  rw [h2] at h1
  calc n ^^^ 1 = ((n - 1) ^^^ 1) ^^^ 1 := by rw [h1]
    _ = n - 1 := by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem bflyUp_eq_blockFold {α : Type} (op : α → α → α)
    (hcomm : ∀ x y, op x y = op y x)
    (v : Nat → α) (k t : Nat) :
    bflyUp op v k t = blockFold op v k (t / 2 ^ k * 2 ^ k) := by
  induction k generalizing t with
  | zero => simp [bflyUp, blockFold]
  | succ k ih =>
    unfold bflyUp bflyStep
    rw [ih t, ih (t ^^^ 2 ^ k)]
    have hpow : 0 < 2 ^ k := Nat.two_pow_pos k
    have hdiv2 : t / 2 ^ (k + 1) = (t / 2 ^ k) / 2 := by
      rw [Nat.pow_succ, Nat.div_div_eq_div_mul]
    have hxor_div : (t ^^^ 2 ^ k) / 2 ^ k = (t / 2 ^ k) ^^^ 1 := by
      calc (t ^^^ 2 ^ k) / 2 ^ k
          = (t ^^^ 2 ^ k) >>> k := (Nat.shiftRight_eq_div_pow _ _).symm
        _ = (t >>> k) ^^^ (2 ^ k >>> k) := Nat.shiftRight_xor_distrib
        _ = (t / 2 ^ k) ^^^ (2 ^ k / 2 ^ k) := by rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
        _ = (t / 2 ^ k) ^^^ 1 := by rw [Nat.div_self hpow]
    set q := t / 2 ^ k
    rcases Nat.mod_two_eq_zero_or_one q with hm | hm
    · have hx1 := xor_one_even q hm
      have hq2 : q = q / 2 * 2 := by omega
      have hl : q * 2 ^ k = t / 2 ^ (k + 1) * 2 ^ (k + 1) := by
        rw [hdiv2, Nat.pow_succ]
        conv_lhs => rw [hq2]
        ring
      have hr : (t ^^^ 2 ^ k) / 2 ^ k * 2 ^ k = t / 2 ^ (k + 1) * 2 ^ (k + 1) + 2 ^ k := by
        rw [hxor_div, hx1, Nat.add_mul, Nat.one_mul, hl]
      rw [hl, hr]; rfl
    · have hx1 := xor_one_odd q hm
      have hq2 : q - 1 = q / 2 * 2 := by omega
      have hr : (t ^^^ 2 ^ k) / 2 ^ k * 2 ^ k = t / 2 ^ (k + 1) * 2 ^ (k + 1) := by
        rw [hxor_div, hx1, hdiv2, Nat.pow_succ, hq2]
        ring
      have hl : q * 2 ^ k = t / 2 ^ (k + 1) * 2 ^ (k + 1) + 2 ^ k := by
        rw [← hr, hxor_div, hx1]
        have hadd : q = (q - 1) + 1 := by omega
        conv_lhs => rw [hadd, Nat.add_mul, Nat.one_mul]
      rw [hl, hr, hcomm]; rfl

/-- Two butterfly steps commute for any commutative associative `op`. -/
theorem bflyStep_comm {α : Type} (op : α → α → α)
    (hcomm : ∀ x y, op x y = op y x)
    (hassoc : ∀ x y z, op (op x y) z = op x (op y z))
    (a b : Nat) (v : Nat → α) :
    bflyStep op a (bflyStep op b v) = bflyStep op b (bflyStep op a v) := by
  funext t
  unfold bflyStep
  have hx : (t ^^^ a) ^^^ b = (t ^^^ b) ^^^ a := by
    rw [Nat.xor_assoc, Nat.xor_comm a b, ← Nat.xor_assoc]
  rw [hx]
  set x0 := v t
  set x1 := v (t ^^^ b)
  set x2 := v (t ^^^ a)
  set x3 := v ((t ^^^ b) ^^^ a)
  calc op (op x0 x1) (op x2 x3)
      = op x0 (op x1 (op x2 x3)) := hassoc x0 x1 (op x2 x3)
    _ = op x0 (op (op x1 x2) x3) := by rw [← hassoc x1 x2 x3]
    _ = op x0 (op (op x2 x1) x3) := by rw [hcomm x1 x2]
    _ = op x0 (op x2 (op x1 x3)) := by rw [hassoc x2 x1 x3]
    _ = op (op x0 x2) (op x1 x3) := (hassoc x0 x2 (op x1 x3)).symm

/-- Descending 8-level `_reduce` butterfly (`128 → 64 → 32 → 16 → 8 → 4 → 2 → 1`)
    equals the full 256-thread reduction `blockFold op v 8 0` at EVERY thread `t < 256`. -/
theorem bflyReduce_correct {α : Type} (op : α → α → α)
    (hcomm : ∀ x y, op x y = op y x)
    (hassoc : ∀ x y z, op (op x y) z = op x (op y z))
    (v : Nat → α) (t : Nat) (ht : t < 256) :
    bflyReduce op v t = blockFold op v 8 0 := by
  have hrev : bflyReduce op v = bflyUp op v 8 := by
    have sc := bflyStep_comm op hcomm hassoc
    change bflyStep op 1 (bflyStep op 2 (bflyStep op 4 (bflyStep op 8 (bflyStep op 16 (bflyStep op 32 (bflyStep op 64 (bflyStep op 128 v))))))) =
           bflyStep op 128 (bflyStep op 64 (bflyStep op 32 (bflyStep op 16 (bflyStep op 8 (bflyStep op 4 (bflyStep op 2 (bflyStep op 1 v)))))))
    rw [sc 64 128, sc 32 128, sc 16 128, sc 8 128, sc 4 128, sc 2 128, sc 1 128]
    rw [sc 32 64, sc 16 64, sc 8 64, sc 4 64, sc 2 64, sc 1 64]
    rw [sc 16 32, sc 8 32, sc 4 32, sc 2 32, sc 1 32]
    rw [sc 8 16, sc 4 16, sc 2 16, sc 1 16]
    rw [sc 4 8, sc 2 8, sc 1 8]
    rw [sc 2 4, sc 1 4]
    rw [sc 1 2]
  rw [hrev, bflyUp_eq_blockFold op hcomm v 8 t]
  have hd : t / 2 ^ 8 = 0 := Nat.div_eq_of_lt (by omega)
  rw [hd, Nat.zero_mul]

/-! ## 3. Online softmax algebraic invariant (`_normalizer`) -/

/-- Exact real-arithmetic online softmax state update across a tile of logits `xs`. -/
noncomputable def onlineStep (inv : ℝ) (st : ℝ × ℝ) (tile : List ℝ) : ℝ × ℝ :=
  let peak := tile.foldl max st.1
  let subtotal := (tile.map (fun x => Real.exp ((x - peak) * inv))).sum
  (peak, Real.exp ((st.1 - peak) * inv) * st.2 + subtotal)

private theorem list_sum_mul_left (c : ℝ) (xs : List ℝ) :
    c * xs.sum = (xs.map (fun y => c * y)).sum := by
  induction xs with
  | nil => simp
  | cons y ys ih => simp only [List.sum_cons, List.map_cons, mul_add, ih]

private theorem list_sum_mul_right (c : ℝ) (xs : List ℝ) :
    xs.sum * c = (xs.map (fun y => y * c)).sum := by
  induction xs with
  | nil => simp
  | cons y ys ih => simp only [List.sum_cons, List.map_cons, add_mul, ih]

/-- Algebraic rescaling invariant: after processing `acc` then `tile`,
    `total' = ∑_{x ∈ acc ++ tile} exp((x - peak') * inv)`. -/
theorem onlineStep_invariant (inv : ℝ) (acc tile : List ℝ) (M T : ℝ)
    (hT : T = (acc.map (fun x => Real.exp ((x - M) * inv))).sum) :
    let st' := onlineStep inv (M, T) tile
    st'.2 = ((acc ++ tile).map (fun x => Real.exp ((x - st'.1) * inv))).sum := by
  dsimp only [onlineStep]
  set P := tile.foldl max M
  rw [List.map_append, List.sum_append, hT, list_sum_mul_left, List.map_map]
  congr 1
  congr 1
  apply List.map_congr_left
  intro x _
  simp only [Function.comp_apply, ← Real.exp_add]
  congr 1
  ring

/-- With `offset = -log(total)` and `total > 0`, the shifted exponentials
    `exp((x - M) * inv + offset)` sum to exactly 1. -/
theorem normalizer_sums_to_one (inv M : ℝ) (xs : List ℝ)
    (hpos : 0 < (xs.map (fun x => Real.exp ((x - M) * inv))).sum) :
    let total := (xs.map (fun x => Real.exp ((x - M) * inv))).sum
    let offset := -Real.log total
    (xs.map (fun x => Real.exp ((x - M) * inv + offset))).sum = 1 := by
  dsimp only
  set T := (xs.map (fun x => Real.exp ((x - M) * inv))).sum
  have hmul : (xs.map (fun x => Real.exp ((x - M) * inv + -Real.log T))).sum =
      T * Real.exp (-Real.log T) := by
    rw [show T = (xs.map (fun x => Real.exp ((x - M) * inv))).sum from rfl,
        list_sum_mul_right, List.map_map]
    congr 1
    apply List.map_congr_left
    intro x _
    simp [Real.exp_add]
  rw [hmul, Real.exp_neg, Real.exp_log hpos, mul_inv_cancel₀ hpos.ne']

/-! ## 4. Masked-row (`total == 0` / `offset == +inf`) PTX gate (`PC 722..725`, `738..739`) -/

private theorem fsetp_eq_zero_self :
    alu (.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1) [0, 0] = 1 := by decide
private theorem flt_neg_neginf_unspec :
    (AluOp.flt Float.Arith.neg Float.f32 1 Float.Mode.rn false false).unspec [4286578688] = none := by decide
private theorem flt_neg_neginf_apply :
    alu (.flt Float.Arith.neg Float.f32 1 Float.Mode.rn false false) [4286578688] = 2139095040 := by decide
private theorem fsetp_eq_neginf_self :
    alu (.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1) [4286578688, 4286578688] = 1 := by decide

/-- Exact PTX execution of `PC 722..725` on `rounded.program`:
    when `total = 0.0f` (`r715 = 0`), `log(total) = -inf` (`0xFF800000`),
    `offset = +inf` (`0x7F800000`), and `masked = 1` (`r740 = 1`). -/
theorem masked_from_zero_total (a : Bank) (logNonzero : Nat) :
    (evalAlu (window rounded.program 722 4) (put (put a 715 0) 736 logNonzero)).map
        (fun b => (b 738, b 739, b 740)) =
      some (4286578688, 2139095040, 1) := by
  have hw : window rounded.program 722 4 = normExit.take 4 := by
    have h := pinned.normExit_eq
    unfold window at h ⊢
    have h2 : (rounded.program.body.drop 722).take 4 =
        ((rounded.program.body.drop 722).take 18).take 4 := by
      rw [List.take_take]; rfl
    rw [h2, h]
  rw [hw]
  dsimp only [normExit, List.take_succ_cons, List.take_zero]
  rw [evalAlu_step _ _ _ _ _ [0, 0] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1).apply [0, 0] = 1
      from fsetp_eq_zero_self]
  rw [evalAlu_step _ _ _ _ _ [4286578688, logNonzero, 1] (by simp [readArg, put]) rfl rfl]
  rw [show AluOp.selp.apply [4286578688, logNonzero, 1] = 4286578688 from rfl]
  rw [evalAlu_step _ _ _ _ _ [4286578688] (by simp [readArg, put]) rfl flt_neg_neginf_unspec]
  rw [show (AluOp.flt Float.Arith.neg Float.f32 1 Float.Mode.rn false false).apply [4286578688] = 2139095040
      from flt_neg_neginf_apply]
  rw [evalAlu_step _ _ _ _ _ [4286578688, 4286578688] (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1).apply [4286578688, 4286578688] = 1
      from fsetp_eq_neginf_self]
  simp [evalAlu, put]

/-- Exact PTX execution of `PC 738..739`: whenever `masked = 1` (`r740 = 1`),
    the filter-bypass branch unconditionally targets `PC 4664` (`probs` writeback). -/
theorem masked_skips_filter (a : Bank) (bypass : Nat) :
    (evalAluBra (window rounded.program 738 2) (put (put a 740 1) 748 bypass)).map Prod.snd =
      some (some (4664, 1)) := by
  have hw : window rounded.program 738 2 = normExit.drop 16 := by
    have h := pinned.normExit_eq
    unfold window at h ⊢
    have h2 : (rounded.program.body.drop 738).take 2 =
        ((rounded.program.body.drop 722).take 18).drop 16 := by
      rw [List.drop_take, List.drop_drop]
    rw [h2, h]
  rw [hw]
  have hor : (AluOp.or 1).apply [1, bypass] = 1 := by
    change (1 ||| bypass) % 2 ^ 1 = 1
    have hbit : (1 ||| bypass).testBit 0 = true := by simp
    rw [Nat.testBit_zero] at hbit
    rcases Nat.mod_two_eq_zero_or_one (1 ||| bypass) with h0 | h1
    · simp [h0] at hbit
    · simp [h1]
  change (evalAluBra [(none, .alu (.or 1) 753 [.reg 740, .reg 748]),
                      (some (753, true), .bra 4664)] (put (put a 740 1) 748 bypass)).map Prod.snd = _
  rw [evalAluBra_step _ _ _ _ _ [1, bypass] (by simp [readArg, put]) rfl rfl]
  rw [hor]
  simp [evalAluBra, put]

#print axioms clampK_exact
#print axioms paramClamp_k_ptx
#print axioms paramClamp_greedy_zero
#print axioms paramClamp_greedy_negZero
#print axioms paramClamp_unit_temp
#print axioms bflyAddrs_ptx
#print axioms bflyReduce_correct
#print axioms onlineStep_invariant
#print axioms normalizer_sums_to_one
#print axioms masked_from_zero_total
#print axioms masked_skips_filter
end TS856.Filter
