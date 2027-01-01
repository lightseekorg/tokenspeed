import FilterNorm
import Store

/-!
# Slice B1b: Quantization (`_weight`), Mass Bound (`≤ 3e9`) & Masked/Empty EOS Paths

Proves directly on Lachesis's IEEE-754 `Float.f32` semantics and `rounded.program`
(`sample.rn.ptx`, `unfused = 0`):
- `_weight` PTX projection (`PC 4729..4731`) matches `min (u / 2^118) (2^31 - 1)`
  (`Refinement437.SourceProof.units`) for every finite nonnegative binary32 probability `≤ 1.0`.
- Cap (`≤ 0x7FFFFFFF`), monotonicity, support preservation (`> 0 ↔ u ≥ 2^118`),
  and total quantized mass bound `≤ 3,000,000,000 < 2^32` (matching `TS856.Scan.Row.fits`
  and `Contract856.products`).
- Empty / masked-row EOS path (`PC 4725..4727`, `4733..4735`, `5567..5568`, composed with
  `Store.tail_rounded` + `Store.writer` at `PC 5911..5916`).
-/

namespace TS856.Filter
open Lachesis Lachesis.Front
open FloatLib.Floats.Formats.BinaryInterchange
set_option maxRecDepth 80000
set_option maxHeartbeats 24000000

/-- Exact Lachesis `AluOp.apply` semantics of `_weight(prob)` at `PC 4729..4731`:
    `min.u32(cvt.rzi.u32.f32(mul.rn.f32(prob, 2^31)), 0x7FFFFFFF)`. -/
def weightPTX (probBits : Nat) : Nat :=
  let scaled := alu (.flt .mul Float.f32 1 .rn false false) [probBits, 1325400064]
  let raw := alu (.fint 32 32 false Float.f32 .rz false) [scaled]
  alu (.min 32 false) [raw, 2147483647]

/-- Integer unit representation of a nonnegative finite binary32 word `bits ≤ 0x3F800000`
    in units of `2^(-149)` (matching `Refinement437.SourceProof.Binary32Unit`). -/
def f32Units (bits : Nat) : Nat :=
  let e := bits / 2 ^ 23
  let f := bits % 2 ^ 23
  if e = 0 then f else (2 ^ 23 + f) * 2 ^ (e - 1)

/-- Matches `Refinement437.SourceProof.units` (`min (u / 2^118) (2^31 - 1)`). -/
def specUnits (u : Nat) : Nat := min (u / 2 ^ 118) 2147483647

/-- Universal cap: `_weight` NEVER exceeds `0x7FFFFFFF = 2^31 - 1` for ANY 32-bit input. -/
theorem weightPTX_cap (b : Nat) : weightPTX b ≤ 2147483647 := by
  dsimp only [weightPTX]
  generalize alu (.fint 32 32 false Float.f32 .rz false)
      [alu (.flt .mul Float.f32 1 .rn false false) [b, 1325400064]] = raw
  change (if Cmp.on .lt 32 false 2147483647 raw then 2147483647 % 2 ^ 32 else raw % 2 ^ 32) ≤ 2147483647
  unfold Cmp.on Cmp.test
  simp only [Bool.false_eq_true, ite_false]
  by_cases h : ((2147483647 % 2 ^ 32 : Nat) : Int) < ((raw % 2 ^ 32 : Nat) : Int)
  · rw [decide_eq_true h, ite_eq_left rfl]; omega
  · rw [decide_eq_false h, ite_eq_right (by decide)]; omega

theorem weightPTX_zero_pos : weightPTX 0 = 0 := rfl
theorem weightPTX_zero_neg : weightPTX 2147483648 = 0 := rfl
theorem weightPTX_one : weightPTX 1065353216 = 2147483647 := rfl
theorem weightPTX_pos_inf : weightPTX 2139095040 = 2147483647 := rfl
theorem weightPTX_neg_inf : weightPTX 4286578688 = 0 := rfl

/-! ## Bit-level decoding of `Float.f32` for finite nonnegative words -/

private theorem f32_fields_of_lt (b : Nat) (hb : b < 2 ^ 31) :
    let v := Float.f32.model b
    v.signBit = false ∧ v.expField = b / 2 ^ 23 ∧ v.fracField = b % 2 ^ 23 := by
  have hb32 : b < 2 ^ 32 := by omega
  have hsign : (Float.f32.model b).signBit = false := by
    rw [Model.signBit_eq_msb]
    change (BitVec.ofNat 32 (b / 2 ^ 0)).msb = false
    simp only [Nat.pow_zero, Nat.div_one, BitVec.msb_eq_decide, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hb32]
    exact decide_eq_false (by omega)
  have hexp : (Float.f32.model b).expField = b / 2 ^ 23 := by
    change (((BitVec.ofNat 32 (b / 2 ^ 0)) >>> 23) &&& BitVec.ofNat 32 255).toNat = b / 2 ^ 23
    simp only [Nat.pow_zero, Nat.div_one, BitVec.toNat_and, BitVec.toNat_ushiftRight,
      BitVec.toNat_ofNat, Nat.mod_eq_of_lt hb32, Nat.shiftRight_eq_div_pow]
    have hlt256 : b / 2 ^ 23 < 2 ^ 8 := by omega
    have h255 : 255 % 2 ^ 32 = 2 ^ 8 - 1 := by norm_num
    rw [h255, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hlt256]
  have hfrac : (Float.f32.model b).fracField = b % 2 ^ 23 := by
    change ((BitVec.ofNat 32 (b / 2 ^ 0)) &&& BitVec.ofNat 32 (2 ^ 23 - 1)).toNat = b % 2 ^ 23
    simp only [Nat.pow_zero, Nat.div_one, BitVec.toNat_and, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hb32]
    have hm : (2 ^ 23 - 1) % 2 ^ 32 = 2 ^ 23 - 1 := by norm_num
    rw [hm, Nat.and_two_pow_sub_one_eq_mod]
  exact ⟨hsign, hexp, hfrac⟩

theorem f32_ex_of_finite_nonneg (b : Nat) (hb : b < 2139095040) :
    Float.f32.ex false b =
      Float.Ex.num false
        (if b / 2 ^ 23 = 0 then b % 2 ^ 23 else 2 ^ 23 + b % 2 ^ 23)
        1
        (((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) := by
  have hb31 : b < 2 ^ 31 := by omega
  obtain ⟨hs, he, hf⟩ := f32_fields_of_lt b hb31
  have hne255 : (b / 2 ^ 23 == 255) = false := beq_false_of_ne (by omega)
  have hnotnan : (Float.f32.model b).isNaN = false := by
    change ((Float.f32.model b).expField == 255 && (Float.f32.model b).fracField != 0) = false
    rw [he, hne255]; rfl
  have hnotinf : (Float.f32.model b).isInfinite = false := by
    change ((Float.f32.model b).expField == 255 && (Float.f32.model b).fracField == 0) = false
    rw [he, hne255]; rfl
  unfold Float.Fmt.ex Float.Fmt.decode
  simp only [hs, he, hf, hnotnan, hnotinf, Bool.or_false, Bool.false_eq_true, ite_false,
    Bool.false_and]
  have hbias : Float.f32.exponentBias = 127 := rfl
  have hfw : Float.f32.fracWidth = 23 := rfl
  rw [hbias, hfw]
  by_cases hz : b / 2 ^ 23 = 0
  · simp only [hz, beq_self_eq_true, ite_true]
    congr 1; omega
  · simp only [hz, beq_false_of_ne hz, Bool.false_eq_true, ite_false]
    congr 1; omega

private theorem f32_ex_scale :
    Float.f32.ex false 1325400064 = Float.Ex.num false (2 ^ 23) 1 8 := by
  have h : Float.f32.ex false 1325400064 = Float.Ex.num false 8388608 1 8 := rfl
  simpa using h

private theorem f32_maxFin : Float.f32.maxFin = 2139095039 := rfl

private theorem f32_mul_apply_of_round (b r : Nat)
    (hr : Float.f32.round Float.Mode.rn false false
      (Float.Ex.mul (Float.f32.ex false b) (Float.f32.ex false 1325400064)) = some r) :
    alu (.flt .mul Float.f32 1 .rn false false) [b, 1325400064] = r := by
  unfold alu AluOp.apply AluOp.lanes
  simp only [List.range_one, List.map_cons, List.map_nil, Nat.zero_mul, Nat.pow_zero,
    Nat.div_one, Float.Arith.eval, Bool.false_eq_true, ite_false]
  rw [hr]
  simp only [List.foldr_cons, List.foldr_nil, Option.getD_some, Nat.mul_zero, Nat.add_zero]

/-- Exact multiplication by `2^31` (`0x4F000000`) on normal `b ∈ [2^(-126), 1.0]`:
    simply adds `31` to the biased exponent with ZERO rounding error. -/
private theorem f32_mul_scale_normal (b : Nat) (hlo : 2 ^ 23 ≤ b) (hhi : b ≤ 1065353216) :
    Float.f32.round Float.Mode.rn false false
      (Float.Ex.mul (Float.f32.ex false b) (Float.f32.ex false 1325400064)) =
      some (b + 31 * 2 ^ 23) := by
  have he_pos : b / 2 ^ 23 ≠ 0 := by omega
  have he_le : b / 2 ^ 23 ≤ 127 := by omega
  rw [f32_ex_of_finite_nonneg b (by omega), f32_ex_scale]
  simp only [he_pos, ite_false, Float.Ex.mul, bne_self_eq_false, mul_one]
  set e := b / 2 ^ 23
  set f := b % 2 ^ 23
  set sig := 2 ^ 23 + f
  have hmax : max e 1 = e := Nat.max_eq_left (by omega)
  have hne : sig * 2 ^ 23 ≠ 0 := by positivity
  have hlog : (sig * 2 ^ 23).log2 = 46 := by
    rw [Nat.log2_eq_iff (by omega)]
    constructor <;> omega
  have hlog1 : Nat.log2 1 = 0 := rfl
  have hmag : Float.f32.mag Float.Mode.rn false false (sig * 2 ^ 23) 1 (((e : Int) - 150) + 8) =
      b + 31 * 2 ^ 23 := by
    unfold Float.Fmt.mag
    have hfw : Float.f32.fracWidth = 23 := rfl
    have hbias : Float.f32.exponentBias = 127 := rfl
    rw [hfw, hbias, hlog, hlog1]
    have hcmp : ¬(sig * 2 ^ 23 * 2 ^ 0 < 1 * 2 ^ 46) := by omega
    simp only [hcmp, ite_false, Bool.false_eq_true, Bool.false_and]
    have hlead : max (((46 : Nat) : Int) - ((0 : Nat) : Int) - 0 + (((e : Int) - 150) + 8)) (1 - (127 : Nat)) =
        (e : Int) - 96 := by omega
    rw [hlead]
    have hrint : Float.Mode.rint Float.Mode.rn false (sig * 2 ^ 23) 1
        ((((e : Int) - 150) + 8) - ((e : Int) - 96) + (23 : Nat)) = sig := by
      have hk : ((((e : Int) - 150) + 8) - ((e : Int) - 96) + (23 : Nat) : Int) = -23 := by omega
      rw [hk]
      unfold Float.Mode.rint
      have h1 : (-23 : Int).toNat = 0 := rfl
      have h2 : (-(-23 : Int)).toNat = 23 := rfl
      rw [h1, h2]
      simp only [Nat.pow_zero, Nat.mul_one, Nat.one_mul,
        Nat.mul_div_cancel sig (Nat.two_pow_pos 23), Nat.mul_mod_left,
        bne_self_eq_false, Bool.false_and, Bool.toNat_false, Nat.add_zero]
    rw [hrint]
    have hv : (((e : Int) - 96 + (127 : Nat) - 1) * 2 ^ 23 + (sig : Int)) = ((b + 31 * 2 ^ 23 : Nat) : Int) := by
      have hbf : b = e * 2 ^ 23 + f := by omega
      have hsig' : (sig : Int) = 2 ^ 23 + (f : Int) := by omega
      rw [hsig', hbf]
      push_cast
      ring
    rw [hv, Int.toNat_natCast]
  unfold Float.Fmt.round
  rw [hmax]
  simp only [hne, ite_false]
  rw [hmag, f32_maxFin]
  have hle_max : b + 31 * 2 ^ 23 ≤ 2139095039 := by omega
  have hlow : Float.f32.low = 0 := rfl
  have hsign0 : Float.f32.sign false = 0 := rfl
  rw [ite_eq_left hle_max, hsign0, hlow]
  simp only [Nat.zero_add, Nat.pow_zero, Nat.mul_one, Option.map_some]

private theorem rint_rn_le_of_neg_k (n d : Nat) (k : Int) (hk : k ≤ 0)
    (hdiv : n / (d * 2 ^ (-k).toNat) < 2 ^ 24) :
    Float.Mode.rint Float.Mode.rn false n d k ≤ 2 ^ 24 := by
  unfold Float.Mode.rint
  have h1 : k.toNat = 0 := by omega
  rw [h1, Nat.pow_zero, Nat.mul_one]
  dsimp only
  cases ((n % (d * 2 ^ (-k).toNat) != 0) &&
    (decide (d * 2 ^ (-k).toNat < 2 * (n % (d * 2 ^ (-k).toNat))) ||
     2 * (n % (d * 2 ^ (-k).toNat)) == d * 2 ^ (-k).toNat &&
     n / (d * 2 ^ (-k).toNat) % 2 == 1)) <;> simp <;> omega

private theorem f32Units_subnormal {b : Nat} (hb : b < 2 ^ 23) : f32Units b = b := by
  dsimp only [f32Units]
  rw [Nat.div_eq_of_lt hb, Nat.mod_eq_of_lt hb]
  rfl

private theorem f32Units_normal {b : Nat} (hb : 2 ^ 23 ≤ b) :
    f32Units b = (2 ^ 23 + b % 2 ^ 23) * 2 ^ (b / 2 ^ 23 - 1) := by
  dsimp only [f32Units]
  have hne : b / 2 ^ 23 ≠ 0 := by omega
  simp only [hne, ite_false]

/-- Exact multiplication by `2^31` on positive subnormals `0 < b < 2^23` stays strictly `< 1.0`. -/
private theorem f32_mul_scale_subnormal (b : Nat) (hlo : 0 < b) (hhi : b < 2 ^ 23) :
    ∃ r < 1065353216,
      Float.f32.round Float.Mode.rn false false
        (Float.Ex.mul (Float.f32.ex false b) (Float.f32.ex false 1325400064)) = some r := by
  have he0 : b / 2 ^ 23 = 0 := Nat.div_eq_of_lt hhi
  have hf : b % 2 ^ 23 = b := Nat.mod_eq_of_lt hhi
  rw [f32_ex_of_finite_nonneg b (by omega), f32_ex_scale]
  simp only [he0, hf, ite_true, Float.Ex.mul, bne_self_eq_false, mul_one]
  have hne : b * 2 ^ 23 ≠ 0 := by positivity
  have hmax : max 0 1 = 1 := rfl
  have hlog1 : Nat.log2 1 = 0 := rfl
  have ha_ge : 23 ≤ (b * 2 ^ 23).log2 := (Nat.le_log2 (by omega)).mpr (by omega)
  have ha_lt : (b * 2 ^ 23).log2 < 46 := (Nat.log2_lt (by omega)).mpr (by omega)
  have hself_le : 2 ^ (b * 2 ^ 23).log2 ≤ b * 2 ^ 23 := Nat.log2_self_le (by omega)
  have hlt_succ : b * 2 ^ 23 < 2 ^ ((b * 2 ^ 23).log2 + 1) := (Nat.log2_lt (by omega)).mp (by omega)
  have hmag_le : Float.f32.mag Float.Mode.rn false false (b * 2 ^ 23) 1 (((1 : Nat) : Int) - 150 + 8) < 1065353216 := by
    unfold Float.Fmt.mag
    have hfw : Float.f32.fracWidth = 23 := rfl
    have hbias : Float.f32.exponentBias = 127 := rfl
    rw [hfw, hbias, hlog1]
    generalize (b * 2 ^ 23).log2 = a at ha_ge ha_lt hself_le hlt_succ ⊢
    have hcmp : ¬(b * 2 ^ 23 * 2 ^ 0 < 1 * 2 ^ a) := by
      rw [Nat.pow_zero, Nat.mul_one, Nat.one_mul]; exact Nat.not_lt.mpr hself_le
    simp only [hcmp, ite_false, Bool.false_eq_true, Bool.false_and]
    have hlead : max ((a : Int) - ((0 : Nat) : Int) - 0 + (((1 : Nat) : Int) - 150 + 8)) (1 - (127 : Nat)) =
        (a : Int) - 141 := by omega
    rw [hlead]
    have hdiv_lt : b * 2 ^ 23 / (1 * 2 ^ (-((((1 : Nat) : Int) - 150 + 8) - ((a : Int) - 141) + (23 : Nat))).toNat) < 2 ^ 24 := by
      have hexp : (-((((1 : Nat) : Int) - 150 + 8) - ((a : Int) - 141) + (23 : Nat))).toNat = a - 23 := by omega
      rw [hexp, Nat.one_mul]
      have hpow_eq : 2 ^ (a + 1) = 2 ^ 24 * 2 ^ (a - 23) := by
        rw [← Nat.pow_add 2 24 (a - 23)]; congr 1; omega
      exact (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)).mpr (by rw [← hpow_eq]; exact hlt_succ)
    have hsig_le := rint_rn_le_of_neg_k (b * 2 ^ 23) 1
      ((((1 : Nat) : Int) - 150 + 8) - ((a : Int) - 141) + (23 : Nat)) (by omega) hdiv_lt
    generalize Float.Mode.rint Float.Mode.rn false (b * 2 ^ 23) 1
      ((((1 : Nat) : Int) - 150 + 8) - ((a : Int) - 141) + (23 : Nat)) = sig at hsig_le ⊢
    omega
  refine ⟨Float.f32.mag Float.Mode.rn false false (b * 2 ^ 23) 1 (((1 : Nat) : Int) - 150 + 8), hmag_le, ?_⟩
  unfold Float.Fmt.round
  rw [hmax]
  simp only [hne, ite_false]
  rw [f32_maxFin]
  have hle_max : Float.f32.mag Float.Mode.rn false false (b * 2 ^ 23) 1 (((1 : Nat) : Int) - 150 + 8) ≤ 2139095039 := by omega
  have hlow : Float.f32.low = 0 := rfl
  have hsign0 : Float.f32.sign false = 0 := rfl
  rw [ite_eq_left hle_max, hsign0, hlow]
  simp only [Nat.zero_add, Nat.pow_zero, Nat.mul_one, Option.map_some]

/-- Truncating any nonnegative binary32 float strictly below `1.0f` (`r < 0x3F800000`) to `u32` gives `0`. -/
private theorem fint_rz_lt_one (r : Nat) (hr : r < 1065353216) :
    alu (.fint 32 32 false Float.f32 Float.Mode.rz false) [r] = 0 := by
  unfold alu AluOp.apply fltInt
  have hftz : cvtFtz false Float.f32 = false := rfl
  rw [hftz, f32_ex_of_finite_nonneg r (by omega)]
  simp only [Bool.false_eq_true, ite_false, Int.one_mul, Int.zero_add]
  have hrint0 : Float.Mode.rint Float.Mode.rz false
      (if r / 2 ^ 23 = 0 then r % 2 ^ 23 else 2 ^ 23 + r % 2 ^ 23) 1
      (((max (r / 2 ^ 23) 1 : Nat) : Int) - 150) = 0 := by
    unfold Float.Mode.rint
    simp only [Bool.and_false, Bool.toNat_false, Nat.add_zero]
    have hexp_le : max (r / 2 ^ 23) 1 ≤ 126 := by omega
    have h1 : ((((max (r / 2 ^ 23) 1 : Nat) : Int) - 150)).toNat = 0 := by omega
    have h2 : (-((((max (r / 2 ^ 23) 1 : Nat) : Int) - 150))).toNat = 150 - max (r / 2 ^ 23) 1 := by omega
    rw [h1, h2, Nat.pow_zero, Nat.mul_one, Nat.one_mul]
    apply Nat.div_eq_of_lt
    have hpow : 2 ^ 24 ≤ 2 ^ (150 - max (r / 2 ^ 23) 1) :=
      Nat.pow_le_pow_right (by omega) (by omega)
    split <;> omega
  rw [hrint0]
  rfl

private theorem f32Units_normal_div_le (e f : Nat) (he_ge : 1 ≤ e) (he_le : e ≤ 127)
    (hf : f < 2 ^ 23) (h127 : e = 127 → f = 0) :
    (2 ^ 23 + f) * 2 ^ (e - 1) / 2 ^ 118 ≤ 2 ^ 31 := by
  by_cases htop : e = 127
  · have hf0 := h127 htop
    rw [htop, hf0, Nat.add_zero, ← Nat.pow_add 2 23 126]
    have hpow : 2 ^ (23 + 126) = 2 ^ 31 * 2 ^ 118 := by
      rw [show 23 + 126 = 31 + 118 from rfl, Nat.pow_add]
    rw [hpow, Nat.mul_div_cancel _ (Nat.two_pow_pos 118)]
  · have hp : 2 ^ (e - 1) ≤ 2 ^ 125 := Nat.pow_le_pow_right (by omega) (by omega)
    have hlt : 2 ^ 23 + f < 2 ^ 24 := by omega
    have hmul_le : (2 ^ 23 + f) * 2 ^ (e - 1) < 2 ^ 24 * 2 ^ 125 :=
      Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hlt (Nat.two_pow_pos _))
        (Nat.mul_le_mul_left _ hp)
    have hpow : 2 ^ 24 * 2 ^ 125 = 2 ^ 31 * 2 ^ 118 := by
      rw [← Nat.pow_add 2 24 125, show 24 + 125 = 31 + 118 from rfl, Nat.pow_add]
    rw [hpow] at hmul_le
    exact Nat.le_of_lt ((Nat.div_lt_iff_lt_mul (Nat.two_pow_pos 118)).mpr hmul_le)

private theorem rint_rz_normal_eq (e f : Nat) (he_ge : 1 ≤ e) (he_le : e ≤ 127) :
    Float.Mode.rint Float.Mode.rz false (2 ^ 23 + f) 1 (((e + 31 : Nat) : Int) - 150) =
      (2 ^ 23 + f) * 2 ^ (e - 1) / 2 ^ 118 := by
  unfold Float.Mode.rint
  simp only [Bool.and_false, Bool.toNat_false, Nat.add_zero]
  by_cases hge : 119 ≤ e
  · have h1 : (((e + 31 : Nat) : Int) - 150).toNat = e - 119 := by omega
    have h2 : (-(((e + 31 : Nat) : Int) - 150)).toNat = 0 := by omega
    rw [h1, h2, Nat.pow_zero, Nat.mul_one, Nat.div_one]
    have hexp : e - 1 = (e - 119) + 118 := by omega
    have hpow : 2 ^ (e - 1) = 2 ^ (e - 119) * 2 ^ 118 := by rw [hexp, Nat.pow_add]
    rw [hpow, ← Nat.mul_assoc, Nat.mul_div_cancel _ (Nat.two_pow_pos 118)]
  · have h1 : (((e + 31 : Nat) : Int) - 150).toNat = 0 := by omega
    have h2 : (-(((e + 31 : Nat) : Int) - 150)).toNat = 119 - e := by omega
    rw [h1, h2, Nat.pow_zero, Nat.mul_one, Nat.one_mul]
    have hexp : 118 = (119 - e) + (e - 1) := by omega
    have hpow : 2 ^ 118 = 2 ^ (119 - e) * 2 ^ (e - 1) := by rw [hexp, Nat.pow_add]
    rw [hpow, Nat.mul_div_mul_right _ _ (Nat.two_pow_pos _)]

private theorem min_u32_cap_eq (q : Nat) (hq : q ≤ 2 ^ 31) :
    alu (.min 32 false) [q, 2147483647] = min q 2147483647 := by
  unfold alu AluOp.apply Cmp.on Cmp.test
  simp only [Bool.false_eq_true, ite_false,
    Nat.mod_eq_of_lt (show 2147483647 < 2 ^ 32 by omega),
    Nat.mod_eq_of_lt (show q < 2 ^ 32 by omega)]
  by_cases hgt : 2147483647 < q
  · rw [decide_eq_true (by omega), ite_eq_left rfl]; omega
  · rw [decide_eq_false (by omega), ite_eq_right (by decide)]; omega

private theorem fltInt_rz_u32_of_ex_nonneg (x m : Nat) (e : Int) (q : Nat)
    (hex : Float.f32.ex false x = Float.Ex.num false m 1 e)
    (hr : Float.Mode.rint Float.Mode.rz false m 1 e = q) (hq : q ≤ 2 ^ 31) :
    alu (.fint 32 32 false Float.f32 Float.Mode.rz false) [x] = q := by
  unfold alu AluOp.apply fltInt
  have hftz : cvtFtz false Float.f32 = false := rfl
  rw [hftz, hex]
  simp only [Bool.false_eq_true, ite_false, Int.one_mul, Int.zero_add, hr]
  unfold ofInt
  have hmin_eq : max (0 : Int) (min ((2 ^ 32 : Int) - 1) (q : Int)) = (q : Int) := by omega
  rw [hmin_eq, Int.emod_eq_of_lt (by omega) (by omega), Int.toNat_natCast]

private theorem fint_rz_normal_eq (b : Nat) (hlo : 2 ^ 23 ≤ b) (hhi : b ≤ 1065353216) :
    alu (.fint 32 32 false Float.f32 .rz false) [b + 31 * 2 ^ 23] = f32Units b / 2 ^ 118 := by
  have hfu := f32Units_normal hlo
  have hle_231 : f32Units b / 2 ^ 118 ≤ 2 ^ 31 := by
    rw [hfu]
    exact f32Units_normal_div_le (b / 2 ^ 23) (b % 2 ^ 23) (by omega) (by omega) (by omega) (by omega)
  have hex : Float.f32.ex false (b + 31 * 2 ^ 23) =
      Float.Ex.num false (2 ^ 23 + b % 2 ^ 23) 1 (((b / 2 ^ 23 + 31 : Nat) : Int) - 150) := by
    rw [f32_ex_of_finite_nonneg (b + 31 * 2 ^ 23) (by omega)]
    have hdiv_shift : (b + 31 * 2 ^ 23) / 2 ^ 23 = b / 2 ^ 23 + 31 := by omega
    have hmod_shift : (b + 31 * 2 ^ 23) % 2 ^ 23 = b % 2 ^ 23 := by omega
    rw [hdiv_shift, hmod_shift, show max (b / 2 ^ 23 + 31) 1 = b / 2 ^ 23 + 31 by omega]
    simp only [show b / 2 ^ 23 + 31 ≠ 0 by omega, ite_false]
  exact fltInt_rz_u32_of_ex_nonneg (b + 31 * 2 ^ 23) (2 ^ 23 + b % 2 ^ 23)
    (((b / 2 ^ 23 + 31 : Nat) : Int) - 150) (f32Units b / 2 ^ 118) hex
    (by rw [rint_rz_normal_eq (b / 2 ^ 23) (b % 2 ^ 23) (by omega) (by omega), ← hfu])
    hle_231

/-- **Core Bridge Theorem (`_weight` ≡ `Refinement437.SourceProof.units`)**:
    For EVERY finite nonnegative binary32 float `b ≤ 1.0f` (`b ≤ 0x3F800000`),
    the exact PTX instruction sequence `weightPTX b` equals `min (f32Units b / 2^118) (2^31 - 1)`. -/
theorem weightPTX_eq_units (b : Nat) (hb : b ≤ 1065353216) :
    weightPTX b = specUnits (f32Units b) := by
  by_cases hz : b = 0
  · subst hz; rw [weightPTX_zero_pos]; simp [specUnits, f32Units]
  · by_cases hsub : b < 2 ^ 23
    · obtain ⟨r, hr_lt, hmul⟩ := f32_mul_scale_subnormal b (by omega) hsub
      have hscaled := f32_mul_apply_of_round b r hmul
      have hraw : alu (.fint 32 32 false Float.f32 .rz false) [r] = 0 := fint_rz_lt_one r hr_lt
      have hspec : specUnits (f32Units b) = 0 := by
        rw [f32Units_subnormal hsub]
        dsimp only [specUnits]
        have hlt118 : b < 2 ^ 118 := lt_of_lt_of_le hsub (Nat.pow_le_pow_right (by omega) (by omega))
        rw [Nat.div_eq_of_lt hlt118]
        simp
      dsimp only [weightPTX]
      rw [hscaled, hraw, hspec]
      exact min_u32_cap_eq 0 (by omega)
    · have hnorm_b : 2 ^ 23 ≤ b := by omega
      have hmul := f32_mul_scale_normal b hnorm_b hb
      have hscaled := f32_mul_apply_of_round b (b + 31 * 2 ^ 23) hmul
      have hraw := fint_rz_normal_eq b hnorm_b hb
      have hfu := f32Units_normal hnorm_b
      have hle_231 : f32Units b / 2 ^ 118 ≤ 2 ^ 31 := by
        rw [hfu]
        exact f32Units_normal_div_le (b / 2 ^ 23) (b % 2 ^ 23) (by omega) (by omega) (by omega) (by omega)
      dsimp only [weightPTX, specUnits]
      rw [hscaled, hraw]
      exact min_u32_cap_eq (f32Units b / 2 ^ 118) hle_231

/-- Projection of `window rounded.program 4729 3` (`_weight`) on any nonnegative finite `b ≤ 1.0`. -/
theorem weightCode_ptx (a : Bank) (b : Nat) (hb : b ≤ 1065353216) :
    (evalAlu (window rounded.program 4729 3) (put a 4415 b)).map (fun s => s 4420) =
      some (specUnits (f32Units b)) := by
  have hunspec : (AluOp.flt Float.Arith.mul Float.f32 1 Float.Mode.rn false false).unspec [b, 1325400064] = none := by
    unfold AluOp.unspec AluOp.lanes
    simp only [List.range_one, List.map_cons, List.map_nil, Nat.zero_mul, Nat.pow_zero,
      Nat.div_one, Float.Arith.eval, Bool.false_eq_true, ite_false]
    by_cases hz : b = 0
    · subst hz; rfl
    · by_cases hsub : b < 2 ^ 23
      · obtain ⟨r, _, hmul⟩ := f32_mul_scale_subnormal b (by omega) hsub
        rw [hmul]; rfl
      · rw [f32_mul_scale_normal b (by omega) hb]; rfl
  rw [pinned.weightCode_eq]
  dsimp only [weightCode]
  rw [evalAlu_step _ _ _ _ _ [b, 1325400064] (by simp [readArg, put]) rfl hunspec]
  rw [evalAlu_step _ _ _ _ _ [(AluOp.flt .mul Float.f32 1 .rn false false).apply [b, 1325400064]]
      (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _
      [(AluOp.fint 32 32 false Float.f32 .rz false).apply
        [(AluOp.flt .mul Float.f32 1 .rn false false).apply [b, 1325400064]], 2147483647]
      (by simp [readArg, put]) rfl rfl]
  simp only [evalAlu, Option.map_some, put_self]
  exact congrArg some (weightPTX_eq_units b hb)

/-! ## Monotonicity, Support & Total Mass Bound (`≤ 3,000,000,000 < 2^32`) -/

theorem f32Units_mono {a b : Nat} (hab : a ≤ b) : f32Units a ≤ f32Units b := by
  unfold f32Units
  set ea := a / 2 ^ 23
  set eb := b / 2 ^ 23
  have hea_le : ea ≤ eb := Nat.div_le_div_right hab
  by_cases ha0 : ea = 0
  · by_cases hb0 : eb = 0
    · simp only [ha0, hb0, ite_true]
      have : a < 2 ^ 23 := by omega
      have : b < 2 ^ 23 := by omega
      omega
    · simp only [ha0, hb0, ite_true, ite_false]
      have hlt : a % 2 ^ 23 < 2 ^ 23 := Nat.mod_lt _ (Nat.two_pow_pos 23)
      have hge : 2 ^ 23 ≤ (2 ^ 23 + b % 2 ^ 23) * 2 ^ (eb - 1) :=
        Nat.le_trans (Nat.le_add_right _ _) (Nat.le_mul_of_pos_right _ (Nat.two_pow_pos _))
      omega
  · have hb0 : eb ≠ 0 := by omega
    simp only [ha0, hb0, ite_false]
    by_cases heq : ea = eb
    · rw [heq]
      have : a % 2 ^ 23 ≤ b % 2 ^ 23 := by omega
      exact Nat.mul_le_mul_right _ (by omega)
    · have hlt : ea < eb := by omega
      have h1 : (2 ^ 23 + a % 2 ^ 23) * 2 ^ (ea - 1) ≤ 2 ^ 24 * 2 ^ (ea - 1) :=
        Nat.mul_le_mul_right _ (by omega)
      have h2 : 2 ^ 24 * 2 ^ (ea - 1) = 2 ^ 23 * 2 ^ ea := by
        calc 2 ^ 24 * 2 ^ (ea - 1) = (2 ^ 23 * 2) * 2 ^ (ea - 1) := by rfl
          _ = 2 ^ 23 * (2 * 2 ^ (ea - 1)) := by ring
          _ = 2 ^ 23 * 2 ^ ea := by
            congr 1; rw [← Nat.pow_succ']; congr 1; omega
      have h3 : 2 ^ 23 * 2 ^ ea ≤ (2 ^ 23 + b % 2 ^ 23) * 2 ^ (eb - 1) :=
        Nat.mul_le_mul (by omega) (Nat.pow_le_pow_right (by omega) (by omega))
      omega

theorem weightPTX_mono {a b : Nat} (hab : a ≤ b) (hb : b ≤ 1065353216) :
    weightPTX a ≤ weightPTX b := by
  rw [weightPTX_eq_units a (le_trans hab hb), weightPTX_eq_units b hb]
  unfold specUnits
  set qa := f32Units a / 2 ^ 118
  set qb := f32Units b / 2 ^ 118
  have h : qa ≤ qb := Nat.div_le_div_right (c := 2 ^ 118) (f32Units_mono hab)
  omega

theorem weightPTX_pos_iff {b : Nat} (hb : b ≤ 1065353216) :
    0 < weightPTX b ↔ 2 ^ 118 ≤ f32Units b := by
  rw [weightPTX_eq_units b hb]
  unfold specUnits
  set q := f32Units b / 2 ^ 118
  have h1 : 0 < q ↔ 2 ^ 118 ≤ f32Units b :=
    Nat.div_pos_iff.trans (by simp [Nat.two_pow_pos 118])
  have h2 : 0 < min q 2147483647 ↔ 0 < q := by omega
  exact h2.trans h1

theorem weightPTX_mul_le_units {b : Nat} (hb : b ≤ 1065353216) :
    weightPTX b * 2 ^ 118 ≤ f32Units b := by
  rw [weightPTX_eq_units b hb]
  unfold specUnits
  have hmin : min (f32Units b / 2 ^ 118) 2147483647 ≤ f32Units b / 2 ^ 118 := Nat.min_le_left _ _
  have h1 := Nat.mul_le_mul_right (2 ^ 118) hmin
  have h2 := Nat.div_mul_le_self (f32Units b) (2 ^ 118)
  exact le_trans h1 h2

private theorem sum_weightPTX_mul_le_units (bs : List Nat)
    (hunit : ∀ b ∈ bs, b ≤ 1065353216) :
    (bs.map weightPTX).sum * 2 ^ 118 ≤ (bs.map f32Units).sum := by
  induction bs with
  | nil => simp
  | cons b rest ih =>
    simp only [List.map_cons, List.sum_cons, Nat.add_mul]
    exact Nat.add_le_add (weightPTX_mul_le_units (hunit b (by simp)))
      (ih (fun x hx => hunit x (by simp [hx])))

/-- Total quantized mass bound: whenever a probability row `bs` (each `≤ 1.0f`)
    has total mass `≤ 3,000,000,000 / 2^31` (approx `1.39698`, covering any normalized
    FP32 row with generous rounding headroom), the integer weight sum satisfies
    `Z ≤ 3,000,000,000` (and `< 2^32`, discharging `TS856.Scan.Row.fits` and `Contract856.products`). -/
theorem total_mass_le_3e9 (bs : List Nat)
    (hunit : ∀ b ∈ bs, b ≤ 1065353216)
    (hnorm : (bs.map f32Units).sum ≤ 3000000000 * 2 ^ 118) :
    (bs.map weightPTX).sum ≤ 3000000000 ∧ (bs.map weightPTX).sum < 2 ^ 32 := by
  have hmul : (bs.map weightPTX).sum * 2 ^ 118 ≤ 3000000000 * 2 ^ 118 :=
    le_trans (sum_weightPTX_mul_le_units bs hunit) hnorm
  have h3e9 : (bs.map weightPTX).sum ≤ 3000000000 :=
    Nat.le_of_mul_le_mul_right hmul (Nat.two_pow_pos 118)
  exact ⟨h3e9, by omega⟩

/-- Exact normalized row (`∑ p_i ≤ 1.0`, i.e., `∑ f32Units ≤ 2^149`) has total quantized mass `≤ 2^31`. -/
theorem total_mass_normalized_le_scale (bs : List Nat)
    (hunit : ∀ b ∈ bs, b ≤ 1065353216)
    (hnorm : (bs.map f32Units).sum ≤ 2 ^ 149) :
    (bs.map weightPTX).sum ≤ 2 ^ 31 := by
  have hpow : 2 ^ 149 = 2 ^ 31 * 2 ^ 118 := by
    rw [show (149 : Nat) = 31 + 118 from rfl, Nat.pow_add]
  have hmul : (bs.map weightPTX).sum * 2 ^ 118 ≤ 2 ^ 31 * 2 ^ 118 := by
    rw [← hpow]
    exact le_trans (sum_weightPTX_mul_le_units bs hunit) hnorm
  exact Nat.le_of_mul_le_mul_right hmul (Nat.two_pow_pos 118)

/-! ## Exact Bijection with `Refinement437.SourceProof.Binary32Unit` -/

/-- Every nonnegative finite binary32 word `b ≤ 1.0f` (`0x3F800000`) satisfies the
    `Refinement437.SourceProof.Binary32Unit` predicate (`u ≤ 2^149 ∧ ∃ m e, ...`). -/
theorem f32Units_binary32_witness (b : Nat) (hb : b ≤ 1065353216) :
    f32Units b ≤ 2 ^ 149 ∧
    ∃ m e : Nat, m < 2 ^ 24 ∧ (e = 0 ∨ 2 ^ 23 ≤ m) ∧ f32Units b = m * 2 ^ e := by
  by_cases hsub : b < 2 ^ 23
  · rw [f32Units_subnormal hsub]
    refine ⟨le_trans (Nat.le_of_lt hsub) (Nat.pow_le_pow_right (by omega) (by omega)),
      b, 0, by omega, Or.inl rfl, by simp⟩
  · have hnorm : 2 ^ 23 ≤ b := by omega
    rw [f32Units_normal hnorm]
    refine ⟨?_, 2 ^ 23 + b % 2 ^ 23, b / 2 ^ 23 - 1, by omega, Or.inr (by omega), rfl⟩
    by_cases h127 : b / 2 ^ 23 = 127
    · have hf0 : b % 2 ^ 23 = 0 := by omega
      rw [h127, hf0, Nat.add_zero, show 127 - 1 = 126 from rfl,
          ← Nat.pow_add 2 23 126, show 23 + 126 = 149 from rfl]
    · have hp : 2 ^ (b / 2 ^ 23 - 1) ≤ 2 ^ 125 := Nat.pow_le_pow_right (by omega) (by omega)
      have hm : 2 ^ 23 + b % 2 ^ 23 ≤ 2 ^ 24 := by omega
      have hmul := Nat.mul_le_mul hm hp
      rw [← Nat.pow_add 2 24 125, show 24 + 125 = 149 from rfl] at hmul
      exact hmul

/-- Conversely, EVERY `u` satisfying `Refinement437.SourceProof.Binary32Unit u` is realized
    by a nonnegative binary32 bit pattern `b ≤ 1.0f` whose PTX `_weight` equals `specUnits u`. -/
theorem f32Units_surjective (u : Nat)
    (hu : u ≤ 2 ^ 149) (m e : Nat) (hm : m < 2 ^ 24) (h0 : e = 0 ∨ 2 ^ 23 ≤ m)
    (heq : u = m * 2 ^ e) :
    ∃ b ≤ 1065353216, f32Units b = u ∧ weightPTX b = specUnits u := by
  by_cases he0 : e = 0
  · subst he0
    simp only [Nat.pow_zero, Nat.mul_one] at heq
    by_cases hsub : m < 2 ^ 23
    · refine ⟨m, by omega, ?_, ?_⟩
      · rw [f32Units_subnormal hsub, heq]
      · rw [weightPTX_eq_units m (by omega), f32Units_subnormal hsub, heq]
    · have hnorm : 2 ^ 23 ≤ m := by omega
      have hfu : f32Units m = m := by
        rw [f32Units_normal hnorm]
        have hd : m / 2 ^ 23 = 1 := by omega
        have hr : m % 2 ^ 23 = m - 2 ^ 23 := by omega
        rw [hd, hr]; simp; omega
      refine ⟨m, by omega, by rw [hfu, heq], ?_⟩
      rw [weightPTX_eq_units m (by omega), hfu, heq]
  · have hm_ge : 2 ^ 23 ≤ m := by rcases h0 with rfl | h; exact absurd rfl he0; exact h
    have he_le : e ≤ 126 := by
      by_contra hgt
      have h127 : 127 ≤ e := by omega
      have hmul : 2 ^ 23 * 2 ^ 127 ≤ m * 2 ^ e :=
        Nat.mul_le_mul hm_ge (Nat.pow_le_pow_right (by omega) h127)
      rw [← Nat.pow_add 2 23 127, show 23 + 127 = 150 from rfl, ← heq] at hmul
      have hlt : 2 ^ 149 < 2 ^ 150 := Nat.pow_lt_pow_right (by omega) (by omega)
      exact Nat.not_lt.mpr (le_trans hmul hu) hlt
    have htop : e = 126 → m = 2 ^ 23 := by
      intro h126
      by_contra hne
      have hm1 : 2 ^ 23 + 1 ≤ m := by omega
      have hmul : (2 ^ 23 + 1) * 2 ^ 126 ≤ m * 2 ^ 126 := Nat.mul_le_mul_right _ hm1
      rw [Nat.add_mul, Nat.one_mul, ← Nat.pow_add 2 23 126, show 23 + 126 = 149 from rfl] at hmul
      rw [h126] at heq
      have hpos : 0 < 2 ^ 126 := Nat.two_pow_pos 126
      have hle : 2 ^ 149 + 2 ^ 126 ≤ 2 ^ 149 := le_trans hmul (heq ▸ hu)
      exact Nat.not_lt.mpr hle (Nat.lt_add_of_pos_right hpos)
    let b := (e + 1) * 2 ^ 23 + (m - 2 ^ 23)
    have hb_le : b ≤ 1065353216 := by
      dsimp only [b]
      by_cases h126 : e = 126
      · rw [h126, htop h126]; norm_num
      · omega
    have hb_ge : 2 ^ 23 ≤ b := by dsimp only [b]; omega
    have hfu : f32Units b = u := by
      rw [f32Units_normal hb_ge]
      have hd : b / 2 ^ 23 = e + 1 := by dsimp only [b]; omega
      have hr : b % 2 ^ 23 = m - 2 ^ 23 := by dsimp only [b]; omega
      rw [hd, hr, show 2 ^ 23 + (m - 2 ^ 23) = m by omega, Nat.add_sub_cancel, ← heq]
    exact ⟨b, hb_le, hfu, by rw [weightPTX_eq_units b hb_le, hfu]⟩

/-! ## Empty / Masked-Row EOS Path (`PC 4725..4727`, `4733..4735`, `5567..5568`, `5911..5916`) -/

/-- When `masked` holds (`r4333 = 0`), `writeSelect` (`PC 4725..4727`) ignores the filtered
    probability and outputs the one-hot EOS value `r4394`. -/
theorem writeSelect_masked_ptx (a : Bank) (probBits eosProb pGt pTie : Nat) :
    (evalAlu (window rounded.program 4725 3)
      (put (put (put (put (put a 4412 probBits) 4394 eosProb) 4395 pGt) 4398 pTie) 4333 0)).map
        (fun s => s 4415) = some eosProb := by
  rw [pinned.writeSelect_eq]
  dsimp only [writeSelect]
  rw [evalAlu_step _ _ _ _ _ [probBits, 0, pTie] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [probBits, AluOp.selp.apply [probBits, 0, pTie], pGt]
      (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _
      [AluOp.selp.apply [probBits, AluOp.selp.apply [probBits, 0, pTie], pGt], eosProb, 0]
      (by simp [readArg, put]) rfl rfl]
  simp [evalAlu, put, AluOp.apply]

/-- `eosSelect` (`PC 4733..4735`) computes `1.0f` (`0x3F800000`) when `col + 1 == eos`, else `0.0f`. -/
theorem eosSelect_ptx (a : Bank) (col eos : Nat) (hcol : col + 1 < 2 ^ 32) (heos : eos < 2 ^ 32) :
    (evalAlu (window rounded.program 4733 3) (put (put a 4335 col) 11 eos)).map
        (fun s => s 4424) = some (if col + 1 = eos then 1065353216 else 0) := by
  rw [pinned.eosSelect_eq]
  have hadd : (AluOp.add 32).apply [col, 1] = col + 1 := add32 hcol
  have heq : (AluOp.setp .eq 32 false).apply [col + 1, eos] = if col + 1 = eos then 1 else 0 := by
    change (if Cmp.on .eq 32 false (col + 1) eos then 1 else 0) = _
    unfold Cmp.on Cmp.test
    simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hcol, Nat.mod_eq_of_lt heos]
    by_cases h : col + 1 = eos
    · simp [h]
    · rw [beq_false_of_ne (by omega)]; simp [h]
  dsimp only [eosSelect]
  rw [evalAlu_step _ _ _ _ _ [col, 1] (by simp [readArg, put]) rfl rfl]
  rw [hadd]
  rw [evalAlu_step _ _ _ _ _ [col + 1, eos] (by simp [readArg, put]) rfl rfl]
  rw [heq]
  rw [evalAlu_step _ _ _ _ _ [1065353216, 0, if col + 1 = eos then 1 else 0]
      (by simp [readArg, put]) rfl rfl]
  simp only [evalAlu, Option.map_some, put_self, AluOp.apply]
  by_cases h : col + 1 = eos <;> simp [h]

/-- At the end of the writeback loop (`PC 5567..5568`), when `log(total) = -inf` (`r738 = 0xFF800000`,
    meaning `masked = true`), the kernel branches directly to `PC 5911` (`Store.tail_rounded`),
    bypassing the CTA scan/Philox/bisect tail. -/
theorem maskedExit_jumps_to_tail (a : Bank) :
    (evalAluBra (window rounded.program 5567 2) (put a 738 4286578688)).map Prod.snd =
      some (some (5911, 1)) := by
  have hw : window rounded.program 5567 2 = maskedExit.drop 3 := by
    have h := pinned.maskedExit_eq
    unfold window at h ⊢
    have h2 : (rounded.program.body.drop 5567).take 2 =
        ((rounded.program.body.drop 5564).take 5).drop 3 := by
      rw [List.drop_take, List.drop_drop]
    rw [h2, h]
  rw [hw]
  have hf : (AluOp.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1).apply
      [4286578688, 4286578688] = 1 := rfl
  change (evalAluBra
      [(none, .alu (.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1) 5245 [.reg 738, .imm 4286578688]),
       (some (5245, true), .bra 5911)] (put a 738 4286578688)).map Prod.snd = _
  rw [evalAluBra_step _ _ _ _ _ [4286578688, 4286578688] (by simp [readArg, put]) rfl rfl]
  rw [hf]
  simp [evalAluBra, put]

/-- Converse at `PC 5567..5568` (`TailEntryContract` entry): for ANY 32-bit `maskWord ≠ -inf`
    (`0xFF800000 = 4286578688`), the branch to `5911` is NOT taken (`flag = 0`), falling through
    cleanly to `PC 5569` (Slice A `ScanFlow` / `TailSafe`). -/
theorem maskedExit_fallthrough_to_scan (a : Bank) (w : Nat) (hw32 : w < 2 ^ 32)
    (hne : w ≠ 4286578688) :
    (evalAluBra (window rounded.program 5567 2) (put a 738 w)).map Prod.snd =
      some (some (5911, 0)) := by
  have hw : window rounded.program 5567 2 = maskedExit.drop 3 := by
    have h := pinned.maskedExit_eq
    unfold window at h ⊢
    have h2 : (rounded.program.body.drop 5567).take 2 =
        ((rounded.program.body.drop 5564).take 5).drop 3 := by
      rw [List.drop_take, List.drop_drop]
    rw [h2, h]
  have hnot_neginf : Float.f32.ex false w ≠ Float.Ex.inf true := by
    intro hinf
    have hsign_eq : (Float.f32.model w).signBit = decide (2 ^ 31 ≤ w) := by
      rw [Model.signBit_eq_msb]
      change (BitVec.ofNat 32 (w / 2 ^ 0)).msb = _
      simp only [Nat.pow_zero, Nat.div_one, BitVec.msb_eq_decide, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt hw32]
    have hexp_eq : (Float.f32.model w).expField = (w % 2 ^ 31) / 2 ^ 23 := by
      change (((BitVec.ofNat 32 (w / 2 ^ 0)) >>> 23) &&& BitVec.ofNat 32 255).toNat = (w % 2 ^ 31) / 2 ^ 23
      simp only [Nat.pow_zero, Nat.div_one, BitVec.toNat_and, BitVec.toNat_ushiftRight,
        BitVec.toNat_ofNat, Nat.mod_eq_of_lt hw32, Nat.shiftRight_eq_div_pow]
      have h255 : 255 % 2 ^ 32 = 2 ^ 8 - 1 := by norm_num
      rw [h255, Nat.and_two_pow_sub_one_eq_mod]
      omega
    have hfrac_eq : (Float.f32.model w).fracField = w % 2 ^ 23 := by
      change ((BitVec.ofNat 32 (w / 2 ^ 0)) &&& BitVec.ofNat 32 (2 ^ 23 - 1)).toNat = w % 2 ^ 23
      simp only [Nat.pow_zero, Nat.div_one, BitVec.toNat_and, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt hw32]
      have hm : (2 ^ 23 - 1) % 2 ^ 32 = 2 ^ 23 - 1 := by norm_num
      rw [hm, Nat.and_two_pow_sub_one_eq_mod]
    unfold Float.Fmt.ex Float.Fmt.decode at hinf
    cases hnan : (Float.f32.model w).isNaN
    · cases hinfb : (Float.f32.model w).isInfinite
      · simp [hnan, hinfb] at hinf
      · simp only [hnan, hinfb, Bool.false_or, ite_true, Bool.false_eq_true, ite_false,
          Float.Ex.inf.injEq] at hinf
        have hs1 : 2 ^ 31 ≤ w := by rw [hsign_eq] at hinf; exact of_decide_eq_true hinf
        have his : ((Float.f32.model w).expField == 255 && (Float.f32.model w).fracField == 0) = true := hinfb
        rw [Bool.and_eq_true, beq_iff_eq, beq_iff_eq, hexp_eq, hfrac_eq] at his
        omega
    · simp [hnan] at hinf
  have hf : (AluOp.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1).apply
      [w, 4286578688] = 0 := by
    unfold AluOp.apply Float.Rel.holds
    have hni : Float.f32.ex false 4286578688 = Float.Ex.inf true := rfl
    rw [hni]
    cases hx : Float.f32.ex false w with
    | nan _ => rfl
    | inf s =>
      cases s with
      | false => rfl
      | true => exact absurd hx hnot_neginf
    | num s n d q => rfl
  rw [hw]
  change (evalAluBra
      [(none, .alu (.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1) 5245 [.reg 738, .imm 4286578688]),
       (some (5245, true), .bra 5911)] (put a 738 w)).map Prod.snd = _
  rw [evalAluBra_step _ _ _ _ _ [w, 4286578688] (by simp [readArg, put]) rfl rfl]
  rw [hf]
  simp [evalAluBra, put]

/-- Composing `maskedExit_jumps_to_tail` with `Store.tail_rounded` + `Store.writer`:
    on a masked/empty row (`eos < 163840`), `tid = 0` stores `eos` to `ids[row]` and all other
    threads perform no global store. -/
theorem masked_row_stores_eos (a : Bank) (tid row atOut eos : Nat)
    (ht : tid < 256) (hrow : row < 2 ^ 32) (hroom : atOut + row * 4 + 4 ≤ 2 ^ 64)
    (heos : eos < 163840) :
    (evalAluBra (window rounded.program 5567 2) (put a 738 4286578688)).map Prod.snd =
      some (some (5911, 1)) ∧
    window rounded.program 5911 6 = tailCode ∧
    storePlan tid row atOut eos = if tid = 0 then some (atOut + row * 4, eos) else none :=
  ⟨maskedExit_jumps_to_tail a, tail_rounded, writer tid row atOut eos ht hrow hroom heos⟩

#print axioms weightPTX_cap
#print axioms weightPTX_eq_units
#print axioms weightCode_ptx
#print axioms weightPTX_mono
#print axioms weightPTX_pos_iff
#print axioms total_mass_le_3e9
#print axioms total_mass_normalized_le_scale
#print axioms f32Units_binary32_witness
#print axioms f32Units_surjective
#print axioms writeSelect_masked_ptx
#print axioms eosSelect_ptx
#print axioms maskedExit_fallthrough_to_scan
#print axioms masked_row_stores_eos
end TS856.Filter
