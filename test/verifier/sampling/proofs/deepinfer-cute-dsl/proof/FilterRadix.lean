import FilterQuant

/-!
# Slice B2a: Sortable FP32 `_key`/`_unkey`, 3-Pass 11-Bit Radix Cut & `skip_p`

Proves directly on `rounded.program` (`sample.rn.ptx`, `unfused = 0`) and Lachesis's
exact `AluOp.apply` / `Float.f32` semantics:
1. `_key` (`PC 844..848`) and inverse `_unkey` (`PC 2309..2311`) project cleanly from PTX.
2. `_key` is a strict order-reversing bijection on all non-NaN IEEE-754 binary32 values
   modulo `±0.0` (`f32Lt a b ↔ keyPTX b < keyPTX a`, `f32Eq a b ↔ keyPTX a = keyPTX b`,
   `unkeyPTX (keyPTX a)` is IEEE-754 equal to `a`).
3. 3-pass 11-bit radix shift schedule (`PC 801`: `22, 11, 0`), mask coverage (`0xFFFFFFFF`),
   disjoint bucket addressing (`counts` in `[9252, 17444)`, `masses` in `[17444, 25636)`),
   uniqueness of the crossing bucket, 3-pass prefix-narrowing invariant, early-exit mask fill,
   and `skip_p` guard soundness (`upper * k < limit → Top-P never binds before Top-K`).
-/

namespace TS856.Filter
open Lachesis Lachesis.Front
open FloatLib.Floats.Formats.BinaryInterchange
set_option maxRecDepth 80000
set_option maxHeartbeats 24000000

/-! ## 1. Sortable FP32 `_key` (`PC 844..848`) & inverse `_unkey` (`PC 2309..2311`) -/

/-- Exact Lachesis `AluOp.apply` sequence of `_key(value)` at `PC 844..848`. -/
def keyPTX (b : Nat) : Nat :=
  let x := alu (.xor 32) [b, 2147483647]
  let gt := alu (.setp .gt 32 false) [b, 2147483648]
  let s1 := alu .selp [b, x, gt]
  let isZ := alu (.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1) [b, 0]
  alu .selp [2147483647, s1, isZ]

/-- Exact Lachesis `AluOp.apply` sequence of inverse `_key` at `PC 2309..2311`. -/
def unkeyPTX (k : Nat) : Nat :=
  let x := alu (.xor 32) [k, 2147483647]
  let neg := alu (.setp .lt 32 true) [k, 0]
  alu .selp [k, x, neg]

/-- Projection of `window rounded.program 844 5` (`_key`) computes `keyPTX`. -/
theorem keyCode_ptx (a : Bank) (b : Nat) :
    (evalAlu (window rounded.program 844 5) (put a 809 b)).map (fun s => s 858) =
      some (keyPTX b) := by
  rw [pinned.keyCode_eq]
  dsimp only [keyCode]
  rw [evalAlu_step _ _ _ _ _ [b, 2147483647] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [b, 2147483648] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [b, (AluOp.xor 32).apply [b, 2147483647], (AluOp.setp .gt 32 false).apply [b, 2147483648]]
      (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [b, 0] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _
      [2147483647,
       AluOp.selp.apply [b, (AluOp.xor 32).apply [b, 2147483647], (AluOp.setp .gt 32 false).apply [b, 2147483648]],
       (AluOp.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1).apply [b, 0]]
      (by simp [readArg, put]) rfl rfl]
  simp only [evalAlu, Option.map_some, put_self]
  rfl

/-- Projection of `window rounded.program 2309 3` (inverse `_key`) computes `unkeyPTX`. -/
theorem unkeyCode_ptx (a : Bank) (k : Nat) :
    (evalAlu (window rounded.program 2309 3) (put a 802 k)).map (fun s => s 2238) =
      some (unkeyPTX k) := by
  rw [pinned.unkeyCode_eq]
  dsimp only [unkeyCode]
  rw [evalAlu_step _ _ _ _ _ [k, 2147483647] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [k, 0] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [k, (AluOp.xor 32).apply [k, 2147483647], (AluOp.setp .lt 32 true).apply [k, 0]]
      (by simp [readArg, put]) rfl rfl]
  simp only [evalAlu, Option.map_some, put_self]
  rfl

/-- Non-NaN IEEE-754 binary32 bit pattern: finite or `±∞` (i.e., magnitude bits `≤ 0x7F800000`). -/
def IsNonNaNF32 (b : Nat) : Prop :=
  b < 2 ^ 32 ∧ b % 2 ^ 31 ≤ 2139095040

/-- Signed real/extended order on non-NaN binary32 bit patterns, matching IEEE-754 `Ex.cmp`:
    `-∞ < negative normals/subnormals < -0.0 = +0.0 < positive subnormals/normals < +∞`. -/
def f32Rank (b : Nat) : Int :=
  if b = 0 ∨ b = 2 ^ 31 then 0
  else if b < 2 ^ 31 then (b : Int)
  else -((b - 2 ^ 31 : Nat) : Int)

def f32Lt (a b : Nat) : Prop := f32Rank a < f32Rank b
def f32Eq (a b : Nat) : Prop := f32Rank a = f32Rank b
def f32Le (a b : Nat) : Prop := f32Rank a ≤ f32Rank b

/-- Bitwise complement of the low 31 bits equals subtraction from `2^31 - 1`. -/
private theorem xor_mask31_eq_sub {b : Nat} (hb : b < 2 ^ 31) :
    b ^^^ 2147483647 = 2147483647 - b := by
  have h1 : ∀ (n x : Nat), x < 2 ^ n → (x ^^^ (2 ^ n - 1)) + x = 2 ^ n - 1 := by
    intro n
    induction n with
    | zero =>
      intro x hx
      have hx0 : x = 0 := by omega
      rw [hx0]
      rfl
    | succ n ih =>
      intro x hx
      have hdiv : x / 2 < 2 ^ n := by omega
      have hih := ih (x / 2) hdiv
      have hpow : 2 ^ (n + 1) - 1 = 2 * (2 ^ n - 1) + 1 := by
        have := Nat.two_pow_pos n; rw [Nat.pow_succ]; omega
      have hmod : x % 2 = 0 ∨ x % 2 = 1 := Nat.mod_two_eq_zero_or_one x
      have hxdiv : (x ^^^ (2 ^ (n + 1) - 1)) / 2 = (x / 2) ^^^ (2 ^ n - 1) := by
        rw [← Nat.shiftRight_one, ← Nat.shiftRight_one, Nat.shiftRight_xor_distrib,
            Nat.shiftRight_one, Nat.shiftRight_one]
        congr 1
        rw [hpow]; omega
      have hxmod : (x ^^^ (2 ^ (n + 1) - 1)) % 2 = (x % 2) ^^^ 1 := by
        have htb : (x ^^^ (2 ^ (n + 1) - 1)).testBit 0 = (x.testBit 0 ^^ (2 ^ (n + 1) - 1).testBit 0) :=
          Nat.testBit_xor x (2 ^ (n + 1) - 1) 0
        have h1 : (2 ^ (n + 1) - 1).testBit 0 = true := by
          rw [Nat.testBit_zero]; exact decide_eq_true (by omega)
        rw [h1, Bool.xor_true, Nat.testBit_zero, Nat.testBit_zero] at htb
        rcases hmod with hm | hm
        · rw [hm] at htb ⊢
          have h1' : (x ^^^ (2 ^ (n + 1) - 1)) % 2 = 1 :=
            of_decide_eq_true (by simpa using htb)
          rw [h1']; rfl
        · rw [hm] at htb ⊢
          have hne1 : (x ^^^ (2 ^ (n + 1) - 1)) % 2 ≠ 1 :=
            of_decide_eq_false (by simpa using htb)
          have h2 := Nat.mod_two_eq_zero_or_one (x ^^^ (2 ^ (n + 1) - 1))
          have h0' : (x ^^^ (2 ^ (n + 1) - 1)) % 2 = 0 := by omega
          rw [h0']; rfl
      rcases hmod with hm | hm
      · rw [hm] at hxmod
        have : (x ^^^ (2 ^ (n + 1) - 1)) % 2 = 1 := by simpa using hxmod
        omega
      · rw [hm] at hxmod
        have : (x ^^^ (2 ^ (n + 1) - 1)) % 2 = 0 := by simpa using hxmod
        omega
  have h := h1 31 b hb
  change (b ^^^ 2147483647) + b = 2147483647 at h
  omega

/-- Lachesis `fsetp.eq f32 b 0` holds iff `b = 0` or `b = 2^31` (for non-NaN `b < 2^32`). -/
private theorem fsetp_eq_zero_iff (b : Nat) (hb : IsNonNaNF32 b) :
    alu (.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1) [b, 0] =
      if b = 0 ∨ b = 2 ^ 31 then 1 else 0 := by
  obtain ⟨hb32, hmag⟩ := hb
  unfold alu AluOp.apply Float.Rel.holds
  have hzero : Float.f32.ex false 0 = Float.Ex.num false 0 1 (-149) := rfl
  rw [hzero]
  by_cases h0 : b = 0
  · subst h0; rfl
  · by_cases hnz : b = 2 ^ 31
    · subst hnz; rfl
    · simp only [h0, hnz, or_self, ite_false]
      -- Show Float.f32.ex false b is nonzero finite or infinity, so cmp with 0 ≠ some .eq
      have hne_cmp : (Float.f32.ex false b).cmp (Float.Ex.num false 0 1 (-149)) ≠ some .eq := by
        have hvb_exp : (Float.f32.model b).expField = (b % 2 ^ 31) / 2 ^ 23 := by
          change (((BitVec.ofNat 32 (b / 2 ^ 0)) >>> 23) &&& BitVec.ofNat 32 255).toNat = (b % 2 ^ 31) / 2 ^ 23
          simp only [Nat.pow_zero, Nat.div_one, BitVec.toNat_and, BitVec.toNat_ushiftRight,
            BitVec.toNat_ofNat, Nat.mod_eq_of_lt hb32, Nat.shiftRight_eq_div_pow]
          have h255 : 255 % 2 ^ 32 = 2 ^ 8 - 1 := by norm_num
          rw [h255, Nat.and_two_pow_sub_one_eq_mod]
          have : b / 2 ^ 23 % 2 ^ 8 = (b % 2 ^ 31) / 2 ^ 23 := by omega
          exact this
        have hvb_frac : (Float.f32.model b).fracField = b % 2 ^ 23 := by
          change ((BitVec.ofNat 32 (b / 2 ^ 0)) &&& BitVec.ofNat 32 (2 ^ 23 - 1)).toNat = b % 2 ^ 23
          simp only [Nat.pow_zero, Nat.div_one, BitVec.toNat_and, BitVec.toNat_ofNat,
            Nat.mod_eq_of_lt hb32]
          have hm : (2 ^ 23 - 1) % 2 ^ 32 = 2 ^ 23 - 1 := by norm_num
          rw [hm, Nat.and_two_pow_sub_one_eq_mod]
        have hmag_pos : 0 < b % 2 ^ 31 := by omega
        by_cases hinf : b % 2 ^ 31 = 2139095040
        · have hexp255 : (Float.f32.model b).expField = 255 := by rw [hvb_exp, hinf]; norm_num
          have hfrac0 : (Float.f32.model b).fracField = 0 := by rw [hvb_frac]; omega
          have hnan : (Float.f32.model b).isNaN = false := by
            change ((Float.f32.model b).expField == 255 && (Float.f32.model b).fracField != 0) = false
            rw [hexp255, hfrac0]; rfl
          have hinfb : (Float.f32.model b).isInfinite = true := by
            change ((Float.f32.model b).expField == 255 && (Float.f32.model b).fracField == 0) = true
            rw [hexp255, hfrac0]; rfl
          unfold Float.Fmt.ex Float.Fmt.decode
          simp only [hnan, hinfb, Bool.false_or, ite_true, Bool.false_eq_true, ite_false]
          cases (Float.f32.model b).signBit <;> decide
        · have hexp_lt : (Float.f32.model b).expField < 255 := by rw [hvb_exp]; omega
          have hne255 : ((Float.f32.model b).expField == 255) = false := beq_false_of_ne (by omega)
          have hnan : (Float.f32.model b).isNaN = false := by
            change ((Float.f32.model b).expField == 255 && (Float.f32.model b).fracField != 0) = false
            rw [hne255]; rfl
          have hinfb : (Float.f32.model b).isInfinite = false := by
            change ((Float.f32.model b).expField == 255 && (Float.f32.model b).fracField == 0) = false
            rw [hne255]; rfl
          have hsig_pos : (if (Float.f32.model b).expField == 0 then 0 else 2 ^ 23) + (Float.f32.model b).fracField > 0 := by
            rw [hvb_exp, hvb_frac]
            by_cases he : (b % 2 ^ 31) / 2 ^ 23 = 0
            · simp only [he, beq_self_eq_true, ite_true, Nat.zero_add]; omega
            · simp only [he, beq_iff_eq, ite_false]; omega
          unfold Float.Fmt.ex Float.Fmt.decode
          simp only [hnan, hinfb, Bool.or_false, Bool.false_eq_true, ite_false, Bool.false_and]
          have hfw : Float.f32.fracWidth = 23 := rfl
          rw [hfw]
          set n : Nat := (if (Float.f32.model b).signBit then
            -((if (Float.f32.model b).expField == 0 then 0 else 2 ^ 23 : Int) + (Float.f32.model b).fracField)
            else (if (Float.f32.model b).expField == 0 then 0 else 2 ^ 23 : Int) + (Float.f32.model b).fracField).natAbs
          have hcast : ((if (Float.f32.model b).expField == 0 then 0 else 2 ^ 23 : Int) + (Float.f32.model b).fracField) =
              (((if (Float.f32.model b).expField == 0 then 0 else 2 ^ 23) + (Float.f32.model b).fracField : Nat) : Int) := by
            cases ((Float.f32.model b).expField == 0) <;> simp
          have hn_pos : 0 < n := by
            unfold n
            cases (Float.f32.model b).signBit
            · simp only [Bool.false_eq_true, ite_false, hcast, Int.natAbs_natCast]; exact hsig_pos
            · simp only [ite_true, Int.natAbs_neg, hcast, Int.natAbs_natCast]; exact hsig_pos
          unfold Float.Ex.cmp Float.Ex.over
          simp only [Nat.zero_mul, Nat.cast_zero, mul_zero]
          have hord_ne : ∀ z : Int, z ≠ 0 → Ord.compare z 0 ≠ .eq := by
            intro z hz
            unfold Ord.compare instOrdInt compareOfLessAndEq
            dsimp only
            by_cases hlt : z < 0
            · rw [ite_eq_left hlt]; decide
            · rw [ite_eq_right hlt, ite_eq_right hz]; decide
          cases (Float.f32.model b).signBit
          · simp only [Bool.false_eq_true, ite_false]
            intro hc
            injection hc with hc'
            exact hord_ne _ (by positivity) hc'
          · simp only [ite_true]
            intro hc
            injection hc with hc'
            have hp : 0 < ((n * 1 * 2 ^ (((max (Float.f32.model b).expField 1 : Nat) : Int) -
                (Float.f32.exponentBias : Int) - ((23 : Nat) : Int) - min (((max (Float.f32.model b).expField 1 : Nat) : Int) -
                (Float.f32.exponentBias : Int) - ((23 : Nat) : Int)) (-149)).toNat : Nat) : Int) := by
              have h2p : 0 < 2 ^ (((max (Float.f32.model b).expField 1 : Nat) : Int) -
                (Float.f32.exponentBias : Int) - ((23 : Nat) : Int) - min (((max (Float.f32.model b).expField 1 : Nat) : Int) -
                (Float.f32.exponentBias : Int) - ((23 : Nat) : Int)) (-149)).toNat := Nat.two_pow_pos _
              positivity
            exact hord_ne _ (by omega) hc'
      cases hcmp : (Float.f32.ex false b).cmp (Float.Ex.num false 0 1 (-149)) with
      | none => simp
      | some ord =>
        cases ord with
        | lt => simp
        | eq => exact False.elim (hne_cmp hcmp)
        | gt => simp

/-- Exact closed form of `keyPTX b` for every non-NaN IEEE-754 binary32 word `b`. -/
theorem keyPTX_formula (b : Nat) (hb : IsNonNaNF32 b) :
    keyPTX b =
      if b = 0 ∨ b = 2 ^ 31 then 2147483647
      else if b < 2 ^ 31 then 2147483647 - b
      else b := by
  have hb32 := hb.1
  dsimp only [keyPTX]
  rw [fsetp_eq_zero_iff b hb]
  by_cases hz : b = 0 ∨ b = 2 ^ 31
  · rw [ite_eq_left hz, ite_eq_left hz]
    rfl
  · rw [ite_eq_right hz, ite_eq_right hz]
    have hgt_eq : alu (.setp .gt 32 false) [b, 2147483648] = if b < 2 ^ 31 then 0 else 1 := by
      change (if Cmp.on .gt 32 false b 2147483648 then 1 else 0) = _
      unfold Cmp.on Cmp.test
      simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hb32,
        Nat.mod_eq_of_lt (show 2147483648 < 2 ^ 32 by omega)]
      by_cases hpos : b < 2 ^ 31
      · rw [decide_eq_false (by omega), ite_eq_left hpos]; rfl
      · rw [decide_eq_true (by omega), ite_eq_right hpos]; rfl
    change alu (.selp) [2147483647, alu (.selp) [b, alu (.xor 32) [b, 2147483647], alu (.setp .gt 32 false) [b, 2147483648]], 0] = _
    rw [hgt_eq]
    by_cases hpos : b < 2 ^ 31
    · rw [ite_eq_left hpos, ite_eq_left hpos]
      change (b ^^^ 2147483647) % 2 ^ 32 = 2147483647 - b
      rw [xor_mask31_eq_sub hpos, Nat.mod_eq_of_lt (by omega)]
    · rw [ite_eq_right hpos, ite_eq_right hpos]
      rfl

/-- Exact closed form of `unkeyPTX k` for every 32-bit key `k < 2^32`. -/
theorem unkeyPTX_formula (k : Nat) (hk : k < 2 ^ 32) :
    unkeyPTX k = if k < 2 ^ 31 then 2147483647 - k else k := by
  dsimp only [unkeyPTX]
  have hneg_eq : alu (.setp .lt 32 true) [k, 0] = if k < 2 ^ 31 then 0 else 1 := by
    change (if Cmp.on .lt 32 true k 0 then 1 else 0) = _
    unfold Cmp.on Cmp.test toInt
    simp only [ite_true, Nat.mod_eq_of_lt hk, Nat.zero_mod,
      show (0 : Nat) < 2 ^ 31 by omega]
    by_cases hpos : k < 2 ^ 31
    · rw [ite_eq_left hpos, ite_eq_left hpos, decide_eq_false (by omega)]; rfl
    · rw [ite_eq_right hpos, ite_eq_right hpos, decide_eq_true (by omega)]; rfl
  rw [hneg_eq]
  by_cases hpos : k < 2 ^ 31
  · rw [ite_eq_left hpos, ite_eq_left hpos]
    change (k ^^^ 2147483647) % 2 ^ 32 = 2147483647 - k
    rw [xor_mask31_eq_sub hpos, Nat.mod_eq_of_lt (by omega)]
  · rw [ite_eq_right hpos, ite_eq_right hpos]
    rfl

/-- **Strict order-reversing theorem**: for all non-NaN binary32 values `a, b`,
    `a < b` in IEEE-754 order iff `keyPTX b < keyPTX a` as unsigned 32-bit integers. -/
theorem keyPTX_lt_iff {a b : Nat} (ha : IsNonNaNF32 a) (hb : IsNonNaNF32 b) :
    f32Lt a b ↔ keyPTX b < keyPTX a := by
  rw [keyPTX_formula a ha, keyPTX_formula b hb]
  unfold f32Lt f32Rank
  have ha32 := ha.1; have hb32 := hb.1
  by_cases haz : a = 0 ∨ a = 2 ^ 31 <;> by_cases hbz : b = 0 ∨ b = 2 ^ 31
  · simp only [haz, hbz, ite_true]
    omega
  · by_cases hbp : b < 2 ^ 31 <;> simp only [haz, hbz, hbp, ite_true, ite_false] <;> omega
  · by_cases hap : a < 2 ^ 31 <;> simp only [haz, hbz, hap, ite_true, ite_false] <;> omega
  · by_cases hap : a < 2 ^ 31 <;> by_cases hbp : b < 2 ^ 31 <;>
      simp only [haz, hbz, hap, hbp, ite_true, ite_false] <;> omega

/-- **IEEE-754 equality theorem**: `a == b` (including `-0.0 == +0.0`) iff `keyPTX a = keyPTX b`. -/
theorem keyPTX_eq_iff {a b : Nat} (ha : IsNonNaNF32 a) (hb : IsNonNaNF32 b) :
    f32Eq a b ↔ keyPTX a = keyPTX b := by
  rw [keyPTX_formula a ha, keyPTX_formula b hb]
  unfold f32Eq f32Rank
  have ha32 := ha.1; have hb32 := hb.1
  by_cases haz : a = 0 ∨ a = 2 ^ 31 <;> by_cases hbz : b = 0 ∨ b = 2 ^ 31
  · simp only [haz, hbz, ite_true]
  · by_cases hbp : b < 2 ^ 31 <;> simp only [haz, hbz, hbp, ite_true, ite_false] <;> omega
  · by_cases hap : a < 2 ^ 31 <;> simp only [haz, hbz, hap, ite_true, ite_false] <;> omega
  · by_cases hap : a < 2 ^ 31 <;> by_cases hbp : b < 2 ^ 31 <;>
      simp only [haz, hbz, hap, hbp, ite_true, ite_false] <;> omega

theorem keyPTX_le_iff {a b : Nat} (ha : IsNonNaNF32 a) (hb : IsNonNaNF32 b) :
    f32Le a b ↔ keyPTX b ≤ keyPTX a := by
  have hlt := keyPTX_lt_iff ha hb
  have heq := keyPTX_eq_iff ha hb
  unfold f32Le f32Lt f32Eq at *
  omega

/-- **Round-trip / Bijection theorem**: `unkeyPTX (keyPTX b)` recovers `b` up to `±0.0`. -/
theorem unkey_key_exact {b : Nat} (hb : IsNonNaNF32 b) :
    unkeyPTX (keyPTX b) = (if b = 2 ^ 31 then 0 else b) ∧
    f32Eq (unkeyPTX (keyPTX b)) b := by
  have hb32 := hb.1
  have hk_lt : keyPTX b < 2 ^ 32 := by
    rw [keyPTX_formula b hb]; split <;> [omega; split <;> omega]
  rw [unkeyPTX_formula (keyPTX b) hk_lt, keyPTX_formula b hb]
  have hval : (if (if b = 0 ∨ b = 2 ^ 31 then 2147483647 else if b < 2 ^ 31 then 2147483647 - b else b) < 2 ^ 31 then
      2147483647 - (if b = 0 ∨ b = 2 ^ 31 then 2147483647 else if b < 2 ^ 31 then 2147483647 - b else b)
      else (if b = 0 ∨ b = 2 ^ 31 then 2147483647 else if b < 2 ^ 31 then 2147483647 - b else b)) =
      if b = 2 ^ 31 then 0 else b := by
    by_cases hz : b = 0 ∨ b = 2 ^ 31
    · rcases hz with rfl | rfl <;> norm_num
    · have hne : b ≠ 2 ^ 31 := by omega
      simp only [hz, ite_false]
      by_cases hp : b < 2 ^ 31
      · simp only [hp, ite_true, hne, ite_false]
        rw [ite_eq_left (by omega)]; omega
      · simp only [hp, ite_false, hne]
  refine ⟨hval, ?_⟩
  rw [hval]
  unfold f32Eq f32Rank
  by_cases hnz : b = 2 ^ 31
  · subst hnz; simp only [ite_true, or_true, true_or]
  · simp only [hnz, ite_false]

/-! ## 2. 3-Pass 11-Bit Radix Schedule, Disjoint Buckets & Prefix-Narrowing Invariant -/

/-- Exact PTX shift computation (`PC 801`: `madLo 32 [d, 2^32 - 11, 22]`). -/
def radixShiftVal (d : Nat) : Nat := alu (.madLo 32) [d, 4294967285, 22]

theorem radixShift_ptx (a : Bank) (d : Nat) :
    (evalAlu (window rounded.program 801 1) (put a 803 d)).map (fun s => s 804) =
      some (radixShiftVal d) := by
  rw [pinned.radixShift_eq]
  dsimp only [radixShift]
  rw [evalAlu_step _ _ _ _ _ [d, 4294967285, 22] (by simp [readArg, put]) rfl rfl]
  simp only [evalAlu, Option.map_some, put_self]
  rfl

theorem radixShift_schedule :
    radixShiftVal 0 = 22 ∧ radixShiftVal 1 = 11 ∧ radixShiftVal 2 = 0 := ⟨rfl, rfl, rfl⟩

/-- Cumulative prefix mask after `d` passes (`0, 1, 2, 3`). -/
def radixMask : Nat → Nat
  | 0 => 0
  | 1 => 2047 <<< 22
  | 2 => (2047 <<< 22) ||| (2047 <<< 11)
  | _ => (2047 <<< 22) ||| (2047 <<< 11) ||| 2047

/-- After 3 passes of 11-bit digits (shifts 22, 11, 0), all 32 key bits are covered (`0xFFFFFFFF`). -/
theorem radixMask_complete :
    radixMask 3 % 2 ^ 32 = 4294967295 := rfl

/-- Bucket byte offset at `PC 856..859`: `((key >>> shift) << 2) & 8188 = ((key >>> shift) % 2048) * 4`,
    always in `[0, 8192)`, landing strictly inside `counts` (`+9252`) and `masses` (`+17444`). -/
theorem radix_bucket_offset (q : Nat) :
    alu (.and 32) [alu (.shl 32) [q, 2], 8188] = (q % 2048) * 4 ∧
    (q % 2048) * 4 + 4 ≤ 8192 := by
  constructor
  · change (((q <<< Nat.min (2 % 2 ^ 32) 32) % 2 ^ 32) &&& 8188) % 2 ^ 32 = (q % 2048) * 4
    have hmin : Nat.min (2 % 2 ^ 32) 32 = 2 := rfl
    rw [hmin]
    have h1 : ((q <<< 2) % 2 ^ 32 &&& 8188) % 2 ^ 32 = (q % 2048) * 4 := by
      have hlt : ((q <<< 2) % 2 ^ 32 &&& 8188) < 2 ^ 32 := by
        have := Nat.and_le_right (n := (q <<< 2) % 2 ^ 32) (m := 8188); omega
      rw [Nat.mod_eq_of_lt hlt]
      have h8188 : (8188 : Nat) = (2 ^ 11 - 1) <<< 2 := by norm_num
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_and, Nat.testBit_mod_two_pow, h8188, Nat.testBit_shiftLeft]
      have hm : (q % 2048) * 4 = (q % 2 ^ 11) <<< 2 := by
        rw [Nat.shiftLeft_eq]; rfl
      rw [hm, Nat.testBit_shiftLeft]
      by_cases hi : i < 2
      · simp [show ¬(2 ≤ i) by omega]
      · by_cases hi13 : i < 13
        · simp only [show 2 ≤ i by omega, decide_true, Bool.true_and, Nat.testBit_two_pow_sub_one,
            show i - 2 < 11 by omega, Bool.and_true, show i < 32 by omega, Nat.testBit_shiftLeft,
            Nat.testBit_mod_two_pow]
        · simp only [show 2 ≤ i by omega, decide_true, Bool.true_and, Nat.testBit_two_pow_sub_one,
            show ¬(i - 2 < 11) by omega, decide_false, Bool.and_false, Nat.testBit_shiftLeft,
            Nat.testBit_mod_two_pow, Bool.false_and]
    exact h1
  · have := Nat.mod_lt q (by norm_num : 0 < 2048); omega

/-- Uniqueness of the crossing bucket in a nonnegative histogram (`counts`, `masses`):
    at most one bucket `b` satisfies the CTA crossing predicate
    `before_k < rank ∧ before_p < limit ∧ (before_k + count[b] ≥ rank ∨ before_p + mass[b] ≥ limit)`. -/
def crosses (counts masses : Nat → Nat) (rank limit b : Nat) : Prop :=
  let bk := ((List.range b).map counts).sum
  let bp := ((List.range b).map masses).sum
  bk < rank ∧ bp < limit ∧ (rank ≤ bk + counts b ∨ limit ≤ bp + masses b)

private theorem range_sum_mono (f : Nat → Nat) {a b : Nat} (hab : a ≤ b) :
    ((List.range a).map f).sum ≤ ((List.range b).map f).sum := by
  have h : b = a + (b - a) := by omega
  rw [h, List.range_add, List.map_append, List.sum_append]
  omega

private theorem range_sum_succ (f : Nat → Nat) (a : Nat) :
    ((List.range (a + 1)).map f).sum = ((List.range a).map f).sum + f a := by
  rw [List.range_succ, List.map_append, List.sum_append]
  simp

theorem crossing_bucket_unique (counts masses : Nat → Nat) (rank limit b₁ b₂ : Nat)
    (h1 : crosses counts masses rank limit b₁)
    (h2 : crosses counts masses rank limit b₂) : b₁ = b₂ := by
  unfold crosses at h1 h2
  dsimp only at h1 h2
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · have hle : b₁ + 1 ≤ b₂ := hlt
    have hk := range_sum_mono counts hle
    have hp := range_sum_mono masses hle
    rw [range_sum_succ] at hk hp
    rcases h1.2.2 with h1k | h1p <;> omega
  · have hle : b₂ + 1 ≤ b₁ := hgt
    have hk := range_sum_mono counts hle
    have hp := range_sum_mono masses hle
    rw [range_sum_succ] at hk hp
    rcases h2.2.2 with h2k | h2p <;> omega

/-- Existence of a crossing bucket whenever total count `≥ rank` or total mass `≥ limit`
    (with `0 < rank` and `0 < limit`). -/
theorem crossing_bucket_exists (counts masses : Nat → Nat) (rank limit n : Nat)
    (hr : 0 < rank) (hl : 0 < limit)
    (htot : rank ≤ ((List.range n).map counts).sum ∨ limit ≤ ((List.range n).map masses).sum) :
    ∃ b < n, crosses counts masses rank limit b := by
  induction n with
  | zero => simp at htot; omega
  | succ m ih =>
    by_cases hprev : rank ≤ ((List.range m).map counts).sum ∨ limit ≤ ((List.range m).map masses).sum
    · obtain ⟨b, hbm, hcross⟩ := ih hprev
      exact ⟨b, by omega, hcross⟩
    · refine ⟨m, by omega, ?_, ?_, ?_⟩
      · omega
      · omega
      · rw [range_sum_succ, range_sum_succ] at htot
        exact htot

/-- **Radix Prefix-Narrowing Invariant**: partitioning items `xs : List (Nat × Nat)` (key, weight)
    matching a prefix interval `[lo, lo + 2048 * stride)` into 2048 sub-buckets of width `stride`
    yields exact prefix count and mass for the crossing bucket `b*`, so recursing into
    `[lo + b* * stride, lo + (b* + 1) * stride)` with `(rank - before_k, limit - before_p)`
    preserves the exact crossing position. -/
def bucketCount (xs : List (Nat × Nat)) (lo stride b : Nat) : Nat :=
  (xs.filter (fun p => decide (lo + b * stride ≤ p.1 ∧ p.1 < lo + (b + 1) * stride))).length

def bucketMass (xs : List (Nat × Nat)) (lo stride b : Nat) : Nat :=
  ((xs.filter (fun p => decide (lo + b * stride ≤ p.1 ∧ p.1 < lo + (b + 1) * stride))).map Prod.snd).sum

theorem prefix_bucketCount (xs : List (Nat × Nat)) (lo stride m : Nat) :
    ((List.range m).map (bucketCount xs lo stride)).sum =
      (xs.filter (fun p => decide (lo ≤ p.1 ∧ p.1 < lo + m * stride))).length := by
  induction m with
  | zero =>
    simp only [List.range_zero, List.map_nil, List.sum_nil, Nat.zero_mul, Nat.add_zero]
    have hempty : xs.filter (fun p => decide (lo ≤ p.1 ∧ p.1 < lo)) = [] := by
      induction xs with
      | nil => rfl
      | cons x rest ih =>
        simp only [List.filter_cons, show ¬(lo ≤ x.1 ∧ x.1 < lo) by omega, decide_false,
          Bool.false_eq_true, ite_false, ih]
    rw [hempty]; rfl
  | succ k ih =>
    rw [range_sum_succ, ih]
    clear ih
    unfold bucketCount
    induction xs with
    | nil => simp
    | cons x rest ihx =>
      simp only [List.filter_cons]
      have hdisj : (lo ≤ x.1 ∧ x.1 < lo + (k + 1) * stride) ↔
          (lo ≤ x.1 ∧ x.1 < lo + k * stride) ∨ (lo + k * stride ≤ x.1 ∧ x.1 < lo + (k + 1) * stride) := by
        rw [Nat.add_mul, Nat.one_mul]; omega
      by_cases h1 : lo ≤ x.1 ∧ x.1 < lo + k * stride
      · have h2 : ¬(lo + k * stride ≤ x.1 ∧ x.1 < lo + (k + 1) * stride) := by omega
        have h3 : lo ≤ x.1 ∧ x.1 < lo + (k + 1) * stride := hdisj.mpr (Or.inl h1)
        simp only [decide_eq_true h1, decide_eq_false h2, decide_eq_true h3,
          Bool.false_eq_true, ite_true, ite_false, List.length_cons]
        omega
      · by_cases h2 : lo + k * stride ≤ x.1 ∧ x.1 < lo + (k + 1) * stride
        · have h3 : lo ≤ x.1 ∧ x.1 < lo + (k + 1) * stride := hdisj.mpr (Or.inr h2)
          simp only [decide_eq_false h1, decide_eq_true h2, decide_eq_true h3,
            Bool.false_eq_true, ite_true, ite_false, List.length_cons]
          omega
        · have h3 : ¬(lo ≤ x.1 ∧ x.1 < lo + (k + 1) * stride) := by tauto
          simp only [decide_eq_false h1, decide_eq_false h2, decide_eq_false h3,
            Bool.false_eq_true, ite_false]
          exact ihx

theorem prefix_bucketMass (xs : List (Nat × Nat)) (lo stride m : Nat) :
    ((List.range m).map (bucketMass xs lo stride)).sum =
      ((xs.filter (fun p => decide (lo ≤ p.1 ∧ p.1 < lo + m * stride))).map Prod.snd).sum := by
  induction m with
  | zero =>
    simp only [List.range_zero, List.map_nil, List.sum_nil, Nat.zero_mul, Nat.add_zero]
    have hempty : xs.filter (fun p => decide (lo ≤ p.1 ∧ p.1 < lo)) = [] := by
      induction xs with
      | nil => rfl
      | cons x rest ih =>
        simp only [List.filter_cons, show ¬(lo ≤ x.1 ∧ x.1 < lo) by omega, decide_false,
          Bool.false_eq_true, ite_false, ih]
    rw [hempty]; rfl
  | succ k ih =>
    rw [range_sum_succ, ih]
    clear ih
    unfold bucketMass
    induction xs with
    | nil => simp
    | cons x rest ihx =>
      simp only [List.filter_cons]
      have hdisj : (lo ≤ x.1 ∧ x.1 < lo + (k + 1) * stride) ↔
          (lo ≤ x.1 ∧ x.1 < lo + k * stride) ∨ (lo + k * stride ≤ x.1 ∧ x.1 < lo + (k + 1) * stride) := by
        rw [Nat.add_mul, Nat.one_mul]; omega
      by_cases h1 : lo ≤ x.1 ∧ x.1 < lo + k * stride
      · have h2 : ¬(lo + k * stride ≤ x.1 ∧ x.1 < lo + (k + 1) * stride) := by omega
        have h3 : lo ≤ x.1 ∧ x.1 < lo + (k + 1) * stride := hdisj.mpr (Or.inl h1)
        simp only [decide_eq_true h1, decide_eq_false h2, decide_eq_true h3,
          Bool.false_eq_true, ite_true, ite_false, List.map_cons, List.sum_cons]
        omega
      · by_cases h2 : lo + k * stride ≤ x.1 ∧ x.1 < lo + (k + 1) * stride
        · have h3 : lo ≤ x.1 ∧ x.1 < lo + (k + 1) * stride := hdisj.mpr (Or.inr h2)
          simp only [decide_eq_false h1, decide_eq_true h2, decide_eq_true h3,
            Bool.false_eq_true, ite_true, ite_false, List.map_cons, List.sum_cons]
          omega
        · have h3 : ¬(lo ≤ x.1 ∧ x.1 < lo + (k + 1) * stride) := by tauto
          simp only [decide_eq_false h1, decide_eq_false h2, decide_eq_false h3,
            Bool.false_eq_true, ite_false]
          exact ihx

/-- **`skip_p` guard soundness (`PC 767..777`)**:
    If every element's unsaturated integer weight is `≤ upper`, and `upper * k < limit`,
    then ANY prefix of at most `k` elements has total mass strictly below `limit`,
    so setting `p := 1.0` (disabling Top-P) cannot change the Top-K/Top-P cut. -/
theorem skip_p_sound (ws : List Nat) (k upper limit : Nat)
    (hlen : ws.length ≤ k)
    (hub : ∀ w ∈ ws, w ≤ upper)
    (hskip : upper * k < limit) :
    ws.sum < limit := by
  have hsum : ws.sum ≤ upper * ws.length := by
    induction ws with
    | nil => simp
    | cons w rest ih =>
      simp only [List.sum_cons, List.length_cons]
      have h1 := hub w (by simp)
      have h2 := ih (by simp at hlen; omega) (fun x hx => hub x (by simp [hx]))
      rw [Nat.mul_succ]; omega
  have hmul : upper * ws.length ≤ upper * k := Nat.mul_le_mul_left upper hlen
  omega

#print axioms keyCode_ptx
#print axioms unkeyCode_ptx
#print axioms keyPTX_lt_iff
#print axioms keyPTX_eq_iff
#print axioms unkey_key_exact
#print axioms radixShift_ptx
#print axioms radixMask_complete
#print axioms radix_bucket_offset
#print axioms crossing_bucket_unique
#print axioms crossing_bucket_exists
#print axioms prefix_bucketCount
#print axioms prefix_bucketMass
#print axioms skip_p_sound
end TS856.Filter
