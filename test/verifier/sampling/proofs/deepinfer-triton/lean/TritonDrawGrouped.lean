import TritonCommon
import TritonDrawPhilox
import Sampling.Quantization
import Sampling.FixedSelection
import Sampling.TwoLevel
import Sampling.Packing
import Sampling.IntegerBounds

/-!
# White-box Lachesis 4.37 proof for `group_mass_kernel` and `grouped_draw_kernel`

Certifies both two-level grouped-sampling kernels of `_draw.py` compiled for
NVIDIA B300 (`sm_103a`) with `enable_fp_fusion=False` and canonical
`VOCAB=163840`, `GROUPS=2048`, `SLOTS=128` (`SLOT_LEVELS=7`):
* `ptx_nofuse/group_mass_kernel.ptx` (285 decoded instructions, 80-tile remainder-group fold)
* `ptx_nofuse/grouped_draw_kernel.ptx` (462 decoded instructions, Philox + group min + 7-round slot search)

Proves:
1. Exact Lachesis 4.37 decode, hygiene (`unfused = 0`, `guardedUni = 0`),
   Triton ABI, census, and exact `floatSites`.
2. Exact Lachesis IEEE-754 `Float.f32` quantization theorem for Triton's `_fixed`
   (`mul.rn.f32 2^31` → `min.f32 0x4EFFFFFF` → signed `cvt.rzi.s32.f32` → `setp.ge.f32 1.0` →
   `selp 2^31 - 1`): for EVERY finite nonnegative binary32 `b ≤ 1.0f`, `fixedPTX b`
   equals `Sampling.Quantization.units (f32Units b)`, and 2-lane `.f32x2` packing
   in `group_mass_kernel` yields the identical per-lane result.
3. Exact `_unsigned_i64` zero-extension window in both kernels and non-wrapping
   group sums under `Sampling.IntegerBounds.mass_bound_3e9`.
4. Exact OOB-safe padded-slot addressing and masking in `grouped_draw_kernel`
   (PC 287–295): active slots `0..79` load `p[row * 163840 + g + 2048 * s]`,
   while padded slots `80..127` clamp the load address to offset `0` and mask
   the probability to exact `0.0f` (weight `0`), bridging to
   `Sampling.Packing.pad_place_eq_place 2048 80 48`.
5. Exact cutoff, group remainder, strength-reduced 7-round slot midpoints, and
   token-join epilogue in `grouped_draw_kernel`, bridging directly to
   `Sampling.{Quantization, FixedSelection, TwoLevel, Packing}`.
-/

namespace Triton.DrawGrouped
open Lachesis Lachesis.Front Triton
open FloatLib.Floats.Formats.BinaryInterchange
open Sampling.Quantization Sampling.FixedSelection Sampling.TwoLevel Sampling.Packing Sampling.IntegerBounds

set_option maxHeartbeats 60000000
set_option maxRecDepth 120000

/-! ## Embedded PTX texts and elaboration-time Lachesis decode -/

def groupMass : String := include_str "../ptx_nofuse/group_mass_kernel.ptx"
decode_kernel groupMass

def groupedDraw : String := include_str "../ptx_nofuse/grouped_draw_kernel.ptx"
decode_kernel groupedDraw

/-! ## Certification, ABI, census, and float sites -/

theorem groupMass_certified : Certified groupMass groupMass.program :=
  ⟨groupMass.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem groupedDraw_certified : Certified groupedDraw groupedDraw.program :=
  ⟨groupedDraw.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem groupMass_census :
    census groupMass.program.body =
      { ld := 10, st := 12, alu := 233, unpack := 24, bar := 3, bra := 1, exit := 2, guarded := 5 } := by
  rw [groupMass.body]; rfl

theorem groupedDraw_census :
    census groupedDraw.program.body =
      { ld := 26, st := 9, alu := 384, unpack := 1, bar := 15, shfl := 16, redux := 8,
        bra := 1, exit := 2, guarded := 2 } := by
  rw [groupedDraw.body]; rfl

theorem groupedDraw_floatSites : floatSites groupedDraw.program.body = [296, 297, 298, 299] := by
  rw [groupedDraw.body]; rfl

/-! ## Exact Lachesis IEEE-754 `Float.f32` proof for Triton `_fixed` -/

/-- Integer unit representation of a nonnegative finite binary32 word
`b ≤ 0x3F800000` in units of `2^(-149)` (matching `Sampling.Quantization.Binary32Unit`). -/
def f32Units (bits : Nat) : Nat :=
  let e := bits / 2 ^ 23
  let f := bits % 2 ^ 23
  if e = 0 then f else (2 ^ 23 + f) * 2 ^ (e - 1)

theorem f32Units_binary32Unit {b : Nat} (hb : b ≤ 1065353216) :
    Binary32Unit (f32Units b) := by
  unfold Binary32Unit f32Units
  by_cases hz : b / 2 ^ 23 = 0
  · simp only [hz, ite_true]
    have hlt : b % 2 ^ 23 < 2 ^ 23 := Nat.mod_lt _ (by decide)
    exact ⟨by omega, b % 2 ^ 23, 0, by omega, Or.inl rfl, by simp⟩
  · simp only [hz, ite_false]
    have he_ge : 1 ≤ b / 2 ^ 23 := by omega
    have he_le : b / 2 ^ 23 ≤ 127 := by omega
    have hf : b % 2 ^ 23 < 2 ^ 23 := Nat.mod_lt _ (by decide)
    have hle149 : (2 ^ 23 + b % 2 ^ 23) * 2 ^ (b / 2 ^ 23 - 1) ≤ 2 ^ 149 := by
      by_cases htop : b / 2 ^ 23 = 127
      · have hf0 : b % 2 ^ 23 = 0 := by omega
        rw [htop, hf0, Nat.add_zero, ← Nat.pow_add]
      · have hp : 2 ^ (b / 2 ^ 23 - 1) ≤ 2 ^ 125 := Nat.pow_le_pow_right (by decide) (by omega)
        calc (2 ^ 23 + b % 2 ^ 23) * 2 ^ (b / 2 ^ 23 - 1)
            ≤ 2 ^ 24 * 2 ^ 125 := Nat.mul_le_mul (by omega) hp
          _ = 2 ^ 149 := by rw [← Nat.pow_add]
    exact ⟨hle149, 2 ^ 23 + b % 2 ^ 23, b / 2 ^ 23 - 1, by omega, Or.inr (by omega), rfl⟩

/-- Exact Lachesis `AluOp.apply` semantics of Triton's `_fixed(prob)`
(PC 296–300 of `grouped_draw_kernel.ptx`). -/
def fixedPTX (b : Nat) : Nat :=
  let scaled := alu (.flt .mul Float.f32 1 .rn false false) [b, 1325400064]
  let clamped := alu (.flt (.pick false false 2) Float.f32 1 .rn false false) [scaled, 1325400063]
  let raw := alu (.fint 32 32 true Float.f32 .rz false) [clamped]
  let ge1 := alu (.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1)
    [b, 1065353216]
  alu .selp [2147483647, raw, ge1]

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
    have h255 : 255 % 2 ^ 32 = 2 ^ 8 - 1 := by decide
    rw [h255, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hlt256]
  have hfrac : (Float.f32.model b).fracField = b % 2 ^ 23 := by
    change ((BitVec.ofNat 32 (b / 2 ^ 0)) &&& BitVec.ofNat 32 (2 ^ 23 - 1)).toNat = b % 2 ^ 23
    simp only [Nat.pow_zero, Nat.div_one, BitVec.toNat_and, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hb32]
    have hm : (2 ^ 23 - 1) % 2 ^ 32 = 2 ^ 23 - 1 := by decide
    rw [hm, Nat.and_two_pow_sub_one_eq_mod]
  exact ⟨hsign, hexp, hfrac⟩

private theorem f32_ex_of_finite_nonneg (b : Nat) (hb : b < 2139095040) :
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
  · simp only [hz, beq_self_eq_true, ite_true]; congr 1; omega
  · simp only [hz, beq_false_of_ne hz, Bool.false_eq_true, ite_false]; congr 1; omega

private theorem f32_ex_scale :
    Float.f32.ex false 1325400064 = Float.Ex.num false (2 ^ 23) 1 8 := by
  have h : Float.f32.ex false 1325400064 = Float.Ex.num false 8388608 1 8 := rfl
  simpa using h

private theorem f32_ex_one :
    Float.f32.ex false 1065353216 = Float.Ex.num false (2 ^ 23) 1 (-23) := by
  have h : Float.f32.ex false 1065353216 = Float.Ex.num false 8388608 1 (-23) := rfl
  simpa using h

private theorem f32_ex_pred231 :
    Float.f32.ex false 1325400063 = Float.Ex.num false (2 ^ 24 - 1) 1 7 := by
  have h : Float.f32.ex false 1325400063 = Float.Ex.num false 16777215 1 7 := rfl
  simpa using h

private theorem f32_ex_cmp_lt {x y : Nat} (hx : x < y) (hy : y < 2139095040) :
    (Float.f32.ex false x).cmp (Float.f32.ex false y) = some Ordering.lt := by
  rw [f32_ex_of_finite_nonneg x (by omega), f32_ex_of_finite_nonneg y hy]
  unfold Float.Ex.cmp
  set ex := max (x / 2 ^ 23) 1
  set ey := max (y / 2 ^ 23) 1
  set mx := if x / 2 ^ 23 = 0 then x % 2 ^ 23 else 2 ^ 23 + x % 2 ^ 23
  set my := if y / 2 ^ 23 = 0 then y % 2 ^ 23 else 2 ^ 23 + y % 2 ^ 23
  have hex_le_ey : ex ≤ ey := by omega
  have hmx_lt_my : mx * 2 ^ (ex - 1) < my * 2 ^ (ey - 1) := by
    by_cases hsame : x / 2 ^ 23 = y / 2 ^ 23
    · have heq : ex = ey := by omega
      have hmlt : mx < my := by
        dsimp only [mx, my]; rw [hsame]; split <;> omega
      rw [heq]
      exact Nat.mul_lt_mul_of_pos_right hmlt (Nat.two_pow_pos _)
    · have hlt_e : x / 2 ^ 23 < y / 2 ^ 23 := by omega
      have hy_pos : y / 2 ^ 23 ≠ 0 := by omega
      have hmy_ge : 2 ^ 23 ≤ my := by dsimp only [my]; rw [ite_eq_right hy_pos]; omega
      have hmx_lt : mx < 2 ^ 24 := by dsimp only [mx]; split <;> omega
      by_cases hx0 : x / 2 ^ 23 = 0
      · have hmx_sub : mx < 2 ^ 23 := by dsimp only [mx]; rw [ite_eq_left hx0]; exact Nat.mod_lt _ (by decide)
        have hex1 : ex = 1 := by omega
        have hp : 2 ^ (ex - 1) ≤ 2 ^ (ey - 1) := Nat.pow_le_pow_right (by decide) (by omega)
        exact lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right (lt_of_lt_of_le hmx_sub hmy_ge) (Nat.two_pow_pos _))
          (Nat.mul_le_mul_left _ hp)
      · have hstep : ex + 1 ≤ ey := by omega
        have hp : 2 * 2 ^ (ex - 1) ≤ 2 ^ (ey - 1) := by
          rw [← Nat.pow_succ']
          exact Nat.pow_le_pow_right (by decide) (by omega)
        calc mx * 2 ^ (ex - 1)
            < 2 ^ 24 * 2 ^ (ex - 1) := Nat.mul_lt_mul_of_pos_right hmx_lt (Nat.two_pow_pos _)
          _ = 2 ^ 23 * (2 * 2 ^ (ex - 1)) := by ring
          _ ≤ my * 2 ^ (ey - 1) := Nat.mul_le_mul hmy_ge hp
  have h1 : (((ex : Int) - 150) - min ((ex : Int) - 150) ((ey : Int) - 150)).toNat = 0 := by omega
  have h2 : (((ey : Int) - 150) - min ((ex : Int) - 150) ((ey : Int) - 150)).toNat = ey - ex := by omega
  have hshift : mx * 1 * 2 ^ 0 < my * 1 * 2 ^ (ey - ex) := by
    simp only [Nat.mul_one, Nat.pow_zero]
    have heq_pow : 2 ^ (ey - 1) = 2 ^ (ey - ex) * 2 ^ (ex - 1) := by
      rw [← Nat.pow_add]; congr 1; omega
    rw [heq_pow, ← Nat.mul_assoc] at hmx_lt_my
    exact Nat.lt_of_mul_lt_mul_right hmx_lt_my
  dsimp only
  unfold Float.Ex.over
  simp only [Bool.false_eq_true, ite_false, Int.one_mul, h1, h2]
  exact congrArg some (Int.compare_eq_lt.mpr (by exact_mod_cast hshift))

private theorem f32_ex_cmp_eq {x : Nat} (hx : x < 2139095040) :
    (Float.f32.ex false x).cmp (Float.f32.ex false x) = some Ordering.eq := by
  rw [f32_ex_of_finite_nonneg x hx]
  unfold Float.Ex.cmp
  dsimp only
  exact congrArg some (Int.compare_eq_eq.mpr rfl)

private theorem f32_maxFin : Float.f32.maxFin = 2139095039 := rfl

private theorem f32_round_ex_self (r : Nat) (hr : r < 2139095040) :
    Float.f32.round Float.Mode.rn false false (Float.f32.ex false r) = some r := by
  by_cases hz : r = 0
  · subst hz; decide
  · rw [f32_ex_of_finite_nonneg r hr]
    unfold Float.Fmt.round
    have hlog1 : Nat.log2 1 = 0 := rfl
    have hfw : Float.f32.fracWidth = 23 := rfl
    have hbias : Float.f32.exponentBias = 127 := rfl
    have hlow : Float.f32.low = 0 := rfl
    have hsign0 : Float.f32.sign false = 0 := rfl
    by_cases hsub : r < 2 ^ 23
    · have he0 : r / 2 ^ 23 = 0 := Nat.div_eq_of_lt hsub
      have hf : r % 2 ^ 23 = r := Nat.mod_eq_of_lt hsub
      simp only [he0, hf, ite_true, hz, ite_false]
      have hmag : Float.f32.mag Float.Mode.rn false false r 1 (((max 0 1 : Nat) : Int) - 150) = r := by
        unfold Float.Fmt.mag
        rw [hfw, hbias, hlog1]
        have hself : 2 ^ r.log2 ≤ r := Nat.log2_self_le hz
        have hlt23 : r.log2 < 23 := (Nat.log2_lt hz).mpr hsub
        have hcmp : ¬ (r * 2 ^ 0 < 1 * 2 ^ r.log2) := by
          rw [Nat.pow_zero, Nat.mul_one, Nat.one_mul]; exact Nat.not_lt.mpr hself
        simp only [hcmp, ite_false, Bool.false_eq_true, Bool.false_and]
        have hlead : max ((r.log2 : Int) - ((0 : Nat) : Int) - 0 + (((max 0 1 : Nat) : Int) - 150))
            (1 - (127 : Nat)) = -126 := by omega
        rw [hlead]
        have hk : ((((max 0 1 : Nat) : Int) - 150) - (-126) + (23 : Nat) : Int) = 0 := by omega
        rw [hk]
        have hrint : Float.Mode.rint Float.Mode.rn false r 1 0 = r := by
          unfold Float.Mode.rint
          simp [Nat.mod_one, Nat.div_one]
        rw [hrint]
        omega
      rw [hmag, f32_maxFin, ite_eq_left (by omega : r ≤ 2139095039), hsign0, hlow]
      simp only [Nat.zero_add, Nat.pow_zero, Nat.mul_one, Option.map_some]
    · have he_pos : r / 2 ^ 23 ≠ 0 := by omega
      have hmax : max (r / 2 ^ 23) 1 = r / 2 ^ 23 := Nat.max_eq_left (by omega)
      set e := r / 2 ^ 23
      set f := r % 2 ^ 23
      set sig := 2 ^ 23 + f
      have hsig_ne : sig ≠ 0 := by omega
      simp only [he_pos, ite_false, hsig_ne, hmax]
      have hmag : Float.f32.mag Float.Mode.rn false false sig 1 ((e : Int) - 150) = r := by
        unfold Float.Fmt.mag
        rw [hfw, hbias, hlog1]
        have hlog : sig.log2 = 23 := by
          rw [Nat.log2_eq_iff hsig_ne]
          have hf_lt : f < 2 ^ 23 := Nat.mod_lt _ (by decide)
          omega
        rw [hlog]
        have hcmp : ¬ (sig * 2 ^ 0 < 1 * 2 ^ 23) := by omega
        simp only [hcmp, ite_false, Bool.false_eq_true, Bool.false_and]
        have hlead : max (((23 : Nat) : Int) - ((0 : Nat) : Int) - 0 + ((e : Int) - 150))
            (1 - (127 : Nat)) = (e : Int) - 127 := by omega
        rw [hlead]
        have hk : (((e : Int) - 150) - ((e : Int) - 127) + (23 : Nat) : Int) = 0 := by omega
        rw [hk]
        have hrint : Float.Mode.rint Float.Mode.rn false sig 1 0 = sig := by
          unfold Float.Mode.rint
          simp [Nat.mod_one, Nat.div_one]
        rw [hrint]
        have hrf : r = e * 2 ^ 23 + f := by omega
        have hv : (((e : Int) - 127 + (127 : Nat) - 1) * 2 ^ 23 + (sig : Int)) = (r : Int) := by
          have hsig' : (sig : Int) = 2 ^ 23 + (f : Int) := by omega
          rw [hsig', hrf]; push_cast; ring
        rw [hv, Int.toNat_natCast]
      rw [hmag, f32_maxFin, ite_eq_left (by omega : r ≤ 2139095039), hsign0, hlow]
      simp only [Nat.zero_add, Nat.pow_zero, Nat.mul_one, Option.map_some]

private theorem f32_pick_min_of_le {x y : Nat} (hxy : x ≤ y) (hy : y < 2139095040) :
    alu (.flt (.pick false false 2) Float.f32 1 .rn false false) [x, y] = x := by
  unfold alu AluOp.apply AluOp.lanes
  simp only [List.range_one, List.map_cons, List.map_nil, Nat.zero_mul, Nat.pow_zero,
    Nat.div_one, Float.Arith.eval, List.foldl_cons, List.foldl_nil,
    Bool.false_eq_true, ite_false]
  have hpick : Float.f32.round Float.Mode.rn false false
      (Float.Ex.pick false false (Float.f32.ex false x) (Float.f32.ex false y)) = some x := by
    unfold Float.Ex.pick
    rcases Nat.lt_or_eq_of_le hxy with hlt | rfl
    · rw [f32_ex_cmp_lt hlt hy]
      simp only [Bool.false_eq_true, ite_false]
      exact f32_round_ex_self x (by omega)
    · rw [f32_ex_cmp_eq hy]
      have hneg : (Float.f32.ex false x).isNeg = false := by
        rw [f32_ex_of_finite_nonneg x hy]; rfl
      rw [hneg]
      simp only [beq_self_eq_true, ite_true]
      exact f32_round_ex_self x hy
  rw [hpick]
  simp only [List.foldr_cons, List.foldr_nil, Option.getD_some, Nat.mul_zero, Nat.add_zero]

private theorem f32_mul_apply_of_round (b r : Nat)
    (hr : Float.f32.round Float.Mode.rn false false
      (Float.Ex.mul (Float.f32.ex false b) (Float.f32.ex false 1325400064)) = some r) :
    alu (.flt .mul Float.f32 1 .rn false false) [b, 1325400064] = r := by
  unfold alu AluOp.apply AluOp.lanes
  simp only [List.range_one, List.map_cons, List.map_nil, Nat.zero_mul, Nat.pow_zero,
    Nat.div_one, Float.Arith.eval, Bool.false_eq_true, ite_false]
  rw [hr]
  simp only [List.foldr_cons, List.foldr_nil, Option.getD_some, Nat.mul_zero, Nat.add_zero]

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
    rw [Nat.log2_eq_iff (by omega)]; constructor <;> omega
  have hlog1 : Nat.log2 1 = 0 := rfl
  have hmag : Float.f32.mag Float.Mode.rn false false (sig * 2 ^ 23) 1 (((e : Int) - 150) + 8) =
      b + 31 * 2 ^ 23 := by
    unfold Float.Fmt.mag
    have hfw : Float.f32.fracWidth = 23 := rfl
    have hbias : Float.f32.exponentBias = 127 := rfl
    rw [hfw, hbias, hlog, hlog1]
    have hcmp : ¬ (sig * 2 ^ 23 * 2 ^ 0 < 1 * 2 ^ 46) := by omega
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
      rw [hsig', hbf]; push_cast; ring
    rw [hv, Int.toNat_natCast]
  unfold Float.Fmt.round
  rw [hmax]
  simp only [hne, ite_false]
  rw [hmag, f32_maxFin]
  have hlow : Float.f32.low = 0 := rfl
  have hsign0 : Float.f32.sign false = 0 := rfl
  rw [ite_eq_left (by omega : b + 31 * 2 ^ 23 ≤ 2139095039), hsign0, hlow]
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
    have hcmp : ¬ (b * 2 ^ 23 * 2 ^ 0 < 1 * 2 ^ a) := by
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
  have hlow : Float.f32.low = 0 := rfl
  have hsign0 : Float.f32.sign false = 0 := rfl
  rw [ite_eq_left (by omega : Float.f32.mag Float.Mode.rn false false (b * 2 ^ 23) 1 (((1 : Nat) : Int) - 150 + 8) ≤ 2139095039),
    hsign0, hlow]
  simp only [Nat.zero_add, Nat.pow_zero, Nat.mul_one, Option.map_some]

private theorem fint_rz_s32_lt_one (r : Nat) (hr : r < 1065353216) :
    alu (.fint 32 32 true Float.f32 Float.Mode.rz false) [r] = 0 := by
  unfold alu AluOp.apply fltInt
  have hftz : cvtFtz false Float.f32 = false := rfl
  rw [hftz, f32_ex_of_finite_nonneg r (by omega)]
  simp only [Bool.false_eq_true, ite_false, Int.one_mul]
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

private theorem rint_rz_normal_eq (e f : Nat) (he_ge : 1 ≤ e) (he_le : e ≤ 126) :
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

private theorem f32Units_normal_lt_231 (e f : Nat) (he_ge : 1 ≤ e) (he_le : e ≤ 126) (hf : f < 2 ^ 23) :
    (2 ^ 23 + f) * 2 ^ (e - 1) / 2 ^ 118 < 2 ^ 31 := by
  have hp : 2 ^ (e - 1) ≤ 2 ^ 125 := Nat.pow_le_pow_right (show 0 < 2 by decide) (by omega)
  have hlt : 2 ^ 23 + f < 2 ^ 24 := by omega
  have hmul_lt : (2 ^ 23 + f) * 2 ^ (e - 1) < 2 ^ 24 * 2 ^ 125 :=
    Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hlt (Nat.two_pow_pos _))
      (Nat.mul_le_mul_left _ hp)
  have hpow : 2 ^ 24 * 2 ^ 125 = 2 ^ 31 * 2 ^ 118 := by
    rw [← Nat.pow_add 2 24 125, show 24 + 125 = 31 + 118 from rfl, Nat.pow_add]
  rw [hpow] at hmul_lt
  exact (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos 118)).mpr hmul_lt

private theorem fltInt_s32_rz_of_num (x n : Nat) (q : Int)
    (hex : Float.f32.ex false x = Float.Ex.num false n 1 q)
    (hres : Float.Mode.rint Float.Mode.rz false n 1 q < 2 ^ 31) :
    alu (.fint 32 32 true Float.f32 .rz false) [x] = Float.Mode.rint Float.Mode.rz false n 1 q := by
  unfold alu AluOp.apply fltInt
  have hftz : cvtFtz false Float.f32 = false := rfl
  rw [hftz, hex]
  dsimp only
  simp only [Bool.false_eq_true, ite_false, ite_true, Int.one_mul]
  generalize Float.Mode.rint Float.Mode.rz false n 1 q = r at hres ⊢
  unfold ofInt
  have h1 : max (-2 ^ (32 - 1) : Int) (min (-2 ^ (32 - 1) + 2 ^ 32 - 1) (r : Int)) = (r : Int) := by
    omega
  rw [h1, Int.emod_eq_of_lt (by omega) (by omega), Int.toNat_natCast]

private theorem fint_rz_s32_normal_eq (b : Nat) (hlo : 2 ^ 23 ≤ b) (hhi : b < 1065353216) :
    alu (.fint 32 32 true Float.f32 .rz false) [b + 31 * 2 ^ 23] = f32Units b / 2 ^ 118 := by
  have he_ge : 1 ≤ b / 2 ^ 23 := by omega
  have he_le : b / 2 ^ 23 ≤ 126 := by omega
  have hex : Float.f32.ex false (b + 31 * 2 ^ 23) =
      Float.Ex.num false (2 ^ 23 + b % 2 ^ 23) 1 (((b / 2 ^ 23 + 31 : Nat) : Int) - 150) := by
    rw [f32_ex_of_finite_nonneg (b + 31 * 2 ^ 23) (by omega)]
    have hdiv_shift : (b + 31 * 2 ^ 23) / 2 ^ 23 = b / 2 ^ 23 + 31 :=
      Nat.add_mul_div_right b 31 (by decide)
    have hmod_shift : (b + 31 * 2 ^ 23) % 2 ^ 23 = b % 2 ^ 23 :=
      Nat.add_mul_mod_self_right b 31 (2 ^ 23)
    rw [hdiv_shift, hmod_shift, show max (b / 2 ^ 23 + 31) 1 = b / 2 ^ 23 + 31 by omega]
    simp only [show b / 2 ^ 23 + 31 ≠ 0 by omega, ite_false]
  have hfu : f32Units b = (2 ^ 23 + b % 2 ^ 23) * 2 ^ (b / 2 ^ 23 - 1) := by
    dsimp only [f32Units]; simp only [show b / 2 ^ 23 ≠ 0 by omega, ite_false]
  have hlt231 : f32Units b / 2 ^ 118 < 2 ^ 31 := by
    rw [hfu]; exact f32Units_normal_lt_231 (b / 2 ^ 23) (b % 2 ^ 23) he_ge he_le (Nat.mod_lt _ (by decide))
  have hr : Float.Mode.rint Float.Mode.rz false (2 ^ 23 + b % 2 ^ 23) 1
      (((b / 2 ^ 23 + 31 : Nat) : Int) - 150) = f32Units b / 2 ^ 118 := by
    rw [rint_rz_normal_eq (b / 2 ^ 23) (b % 2 ^ 23) he_ge he_le, ← hfu]
  rw [fltInt_s32_rz_of_num _ _ _ hex (hr.symm ▸ hlt231), hr]

private theorem fsetp_ge_one_false {b : Nat} (hb : b < 1065353216) :
    alu (.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1)
      [b, 1065353216] = 0 := by
  unfold alu AluOp.apply
  rw [f32_ex_cmp_lt hb (by decide)]
  rfl

private theorem fsetp_ge_one_one :
    alu (.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1)
      [1065353216, 1065353216] = 1 := by
  unfold alu AluOp.apply
  rw [f32_ex_cmp_eq (by decide)]
  rfl

private theorem f32_mul_zero_round :
    Float.f32.round Float.Mode.rn false false
      (Float.Ex.mul (Float.f32.ex false 0) (Float.f32.ex false 1325400064)) = some 0 := by
  have h0 : Float.f32.ex false 0 = Float.Ex.num false 0 1 (-149) := by
    rw [f32_ex_of_finite_nonneg 0 (by decide)]; rfl
  rw [h0, f32_ex_scale]
  rfl

private theorem fixedPTX_zero : fixedPTX 0 = 0 := by
  have hscaled := f32_mul_apply_of_round 0 0 f32_mul_zero_round
  have hclamped := f32_pick_min_of_le (x := 0) (y := 1325400063) (by decide) (by decide)
  have hraw := fint_rz_s32_lt_one 0 (by decide)
  have hge0 := fsetp_ge_one_false (b := 0) (by decide)
  unfold fixedPTX
  dsimp only
  rw [hscaled, hclamped, hraw, hge0]
  rfl

/-- **Exact Lachesis IEEE-754 `_fixed` quantization theorem**:
for EVERY nonnegative finite binary32 probability `b ≤ 1.0f` (`b ≤ 0x3F800000`),
Triton's 5-instruction `_fixed` sequence (`fixedPTX b`) equals
`Sampling.Quantization.units (f32Units b) = min (f32Units b / 2^118) (2^31 - 1)`. -/
theorem fixedPTX_eq_units (b : Nat) (hb : b ≤ 1065353216) :
    fixedPTX b = Sampling.Quantization.units (f32Units b) := by
  by_cases hz : b = 0
  · subst hz
    have hu0 : Sampling.Quantization.units (f32Units 0) = 0 := by
      unfold Sampling.Quantization.units f32Units; simp
    rw [fixedPTX_zero, hu0]
  · by_cases hone : b = 1065353216
    · subst hone
      have hfu1 : f32Units 1065353216 = 2 ^ 149 := by
        unfold f32Units
        have hd : 1065353216 / 2 ^ 23 = 127 := by decide
        have hm : 1065353216 % 2 ^ 23 = 0 := by decide
        rw [hd, hm]
        simp only [show (127 : Nat) ≠ 0 by decide, ite_false, Nat.add_zero, ← Nat.pow_add]
      have hunits1 : Sampling.Quantization.units (f32Units 1065353216) = 2147483647 := by
        rw [hfu1]
        unfold Sampling.Quantization.units
        have hpow : 2 ^ 149 = 2 ^ 31 * 2 ^ 118 := by rw [← Nat.pow_add]
        rw [hpow, Nat.mul_div_cancel _ (Nat.two_pow_pos 118)]
        decide
      unfold fixedPTX
      dsimp only
      rw [fsetp_ge_one_one, selp_eq, hunits1]
      simp
    · have hlt1 : b < 1065353216 := by omega
      have hge0 := fsetp_ge_one_false hlt1
      by_cases hsub : b < 2 ^ 23
      · obtain ⟨r, hr_lt, hmul⟩ := f32_mul_scale_subnormal b (by omega) hsub
        have hscaled := f32_mul_apply_of_round b r hmul
        have hclamped := f32_pick_min_of_le (x := r) (y := 1325400063) (by omega) (by decide)
        have hraw := fint_rz_s32_lt_one r hr_lt
        have hspec : Sampling.Quantization.units (f32Units b) = 0 := by
          unfold Sampling.Quantization.units f32Units
          rw [Nat.div_eq_of_lt hsub, Nat.mod_eq_of_lt hsub]
          simp only [ite_true]
          have hlt118 : b < 2 ^ 118 := lt_of_lt_of_le hsub (Nat.pow_le_pow_right (show 0 < 2 by decide) (by decide))
          rw [Nat.div_eq_of_lt hlt118]; rfl
        unfold fixedPTX
        dsimp only
        rw [hscaled, hclamped, hraw, hge0, hspec]
        rfl
      · have hnorm : 2 ^ 23 ≤ b := by omega
        have hmul := f32_mul_scale_normal b hnorm hb
        have hscaled := f32_mul_apply_of_round b (b + 31 * 2 ^ 23) hmul
        have hclamped := f32_pick_min_of_le (x := b + 31 * 2 ^ 23) (y := 1325400063)
          (by omega) (by decide)
        have hraw := fint_rz_s32_normal_eq b hnorm hlt1
        have hfu : f32Units b = (2 ^ 23 + b % 2 ^ 23) * 2 ^ (b / 2 ^ 23 - 1) := by
          dsimp only [f32Units]; simp only [show b / 2 ^ 23 ≠ 0 by omega, ite_false]
        have hlt231 : f32Units b / 2 ^ 118 < 2 ^ 31 := by
          rw [hfu]; exact f32Units_normal_lt_231 (b / 2 ^ 23) (b % 2 ^ 23) (by omega) (by omega)
            (Nat.mod_lt _ (by decide))
        unfold fixedPTX Sampling.Quantization.units
        dsimp only
        rw [hscaled, hclamped, hraw, hge0, selp_eq]
        simp only [ite_true]
        omega

/-- Exact 5-instruction `_fixed` window in `grouped_draw_kernel` (PC 296–300). -/
def fixedCode : List Op := [
  (none, .alu (.flt .mul Float.f32 1 .rn false false) 284 [.reg 283, .imm 1325400064]),
  (none, .alu (.flt (.pick false false 2) Float.f32 1 .rn false false) 285 [.reg 284, .imm 1325400063]),
  (none, .alu (.fint 32 32 true Float.f32 .rz false) 286 [.reg 285]),
  (none, .alu (.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1) 287 [.reg 283, .imm 1065353216]),
  (none, .alu .selp 288 [.imm 2147483647, .reg 286, .reg 287])
]

theorem fixedCode_pinned : window groupedDraw.program 296 5 = fixedCode := by
  rw [window_of_body groupedDraw.line groupedDraw.body _ _ (by decide)]; rfl

private theorem f32_mul_unspec_none (b : Nat) (hb : b ≤ 1065353216) :
    AluOp.unspec (.flt .mul Float.f32 1 .rn false false) [b, 1325400064] = none := by
  unfold AluOp.unspec AluOp.lanes
  simp only [List.range_one, List.map_cons, List.map_nil, Nat.zero_mul, Nat.pow_zero,
    Nat.div_one, Float.Arith.eval, Bool.false_eq_true, ite_false]
  by_cases hz : b = 0
  · subst hz; rw [f32_mul_zero_round]; rfl
  · by_cases hsub : b < 2 ^ 23
    · obtain ⟨_, _, hmul⟩ := f32_mul_scale_subnormal b (by omega) hsub
      rw [hmul]; rfl
    · rw [f32_mul_scale_normal b (by omega) hb]; rfl

private theorem f32_pick_unspec_none (r : Nat) (hr : r ≤ 1325400064) :
    AluOp.unspec (.flt (.pick false false 2) Float.f32 1 .rn false false) [r, 1325400063] = none := by
  unfold AluOp.unspec AluOp.lanes
  simp only [List.range_one, List.map_cons, List.map_nil, Nat.zero_mul, Nat.pow_zero,
    Nat.div_one, Float.Arith.eval, List.foldl_cons, List.foldl_nil,
    Bool.false_eq_true, ite_false]
  by_cases hle : r ≤ 1325400063
  · unfold Float.Ex.pick
    rcases Nat.lt_or_eq_of_le hle with hlt | rfl
    · rw [f32_ex_cmp_lt hlt (by decide)]
      simp only [Bool.false_eq_true, ite_false, f32_round_ex_self r (by omega)]; rfl
    · rw [f32_ex_cmp_eq (by decide)]
      have hneg : (Float.f32.ex false 1325400063).isNeg = false := by
        rw [f32_ex_of_finite_nonneg 1325400063 (by decide)]; rfl
      rw [hneg]; simp only [beq_self_eq_true, ite_true, f32_round_ex_self 1325400063 (by decide)]; rfl
  · have htop : r = 1325400064 := by omega
    subst htop
    have hgt : (Float.f32.ex false 1325400064).cmp (Float.f32.ex false 1325400063) = some Ordering.gt := by
      rw [f32_ex_scale, f32_ex_pred231]; rfl
    unfold Float.Ex.pick
    rw [hgt]
    simp only [Bool.false_eq_true, ite_false, f32_round_ex_self 1325400063 (by decide)]
    rfl

/-- Direct PTX projection of `window groupedDraw.program 296 5` (`_fixed`):
on any finite nonnegative binary32 `b ≤ 1.0f`, produces exact
`Sampling.Quantization.units (f32Units b)`. -/
theorem fixedCode_eval (mem : Memory) (a : Bank) {b : Nat} (hb : b ≤ 1065353216) :
    result (window groupedDraw.program 296 5) mem (put a 283 b) 288 =
      some (Sampling.Quantization.units (f32Units b)) := by
  rw [fixedCode_pinned]
  have hscaled_le : alu (.flt .mul Float.f32 1 .rn false false) [b, 1325400064] ≤ 1325400064 := by
    by_cases hz : b = 0
    · subst hz; rw [f32_mul_apply_of_round 0 0 f32_mul_zero_round]; decide
    · by_cases hsub : b < 2 ^ 23
      · obtain ⟨r, hr, hmul⟩ := f32_mul_scale_subnormal b (by omega) hsub
        rw [f32_mul_apply_of_round b r hmul]; omega
      · rw [f32_mul_apply_of_round b (b + 31 * 2 ^ 23) (f32_mul_scale_normal b (by omega) hb)]; omega
  have hu1 := f32_mul_unspec_none b hb
  have hu2 := f32_pick_unspec_none _ hscaled_le
  have hp : ∃ st, project mem fixedCode (put a 283 b) = some (st, none) ∧ st 288 = fixedPTX b := by
    unfold fixedCode
    rw [project_alu (xs := [b, 1325400064]) (by simp [readArg, put]) rfl hu1]
    rw [project_alu (xs := [AluOp.apply (.flt .mul Float.f32 1 .rn false false) [b, 1325400064], 1325400063])
      (by simp [readArg, put]) rfl hu2]
    rw [project_alu (xs := [AluOp.apply (.flt (.pick false false 2) Float.f32 1 .rn false false)
      [AluOp.apply (.flt .mul Float.f32 1 .rn false false) [b, 1325400064], 1325400063]])
      (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [b, 1065353216]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [2147483647,
      AluOp.apply (.fint 32 32 true Float.f32 .rz false)
        [AluOp.apply (.flt (.pick false false 2) Float.f32 1 .rn false false)
          [AluOp.apply (.flt .mul Float.f32 1 .rn false false) [b, 1325400064], 1325400063]],
      AluOp.apply (.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1)
        [b, 1065353216]]) (by simp [readArg, put]) rfl rfl]
    rw [project_nil]
    exact ⟨_, rfl, by simp [put, fixedPTX, alu]⟩
  obtain ⟨st, hproj, hst⟩ := hp
  rw [result_of_project hproj, hst, fixedPTX_eq_units b hb]

/-- `group_mass_kernel`'s packed 2-lane `mul.rn.f32x2` + `unpack 32` produces
the exact same two scaled FP32 words as two scalar `mul.rn.f32` operations. -/
theorem mul_f32x2_lanes {b0 b1 r0 r1 : Nat} (hb0 : b0 < 2 ^ 32) (hb1 : b1 < 2 ^ 32)
    (hr0 : r0 < 2 ^ 32) (hr1 : r1 < 2 ^ 32)
    (hm0 : Float.f32.round Float.Mode.rn false false
      (Float.Ex.mul (Float.f32.ex false b0) (Float.f32.ex false 1325400064)) = some r0)
    (hm1 : Float.f32.round Float.Mode.rn false false
      (Float.Ex.mul (Float.f32.ex false b1) (Float.f32.ex false 1325400064)) = some r1) :
    let packed := alu (.pack 32) [b0, b1]
    let scale2 := alu (.pack 32) [1325400064, 1325400064]
    let prod2 := alu (.flt .mul Float.f32 2 .rn false false) [packed, scale2]
    bits prod2 0 32 = r0 ∧ bits prod2 32 32 = r1 := by
  have hpack_lo : ∀ x y, x < 2 ^ 32 → y < 2 ^ 32 →
      Float.f32.ex false ((AluOp.pack 32).apply [x, y] / 2 ^ 0) = Float.f32.ex false x := by
    intro x y hx hy
    have hcat : (AluOp.pack 32).apply [x, y] / 2 ^ 0 = x + 2 ^ 32 * y := by
      change cat 32 y x / 1 = _
      unfold cat
      rw [Nat.div_one, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy, Nat.add_comm, Nat.mul_comm]
    rw [hcat]
    have hmodel : Float.f32.model (x + 2 ^ 32 * y) = Float.f32.model x := by
      unfold Float.Fmt.model Model.ofNatBits
      congr 1
      change BitVec.ofNat 32 ((x + 2 ^ 32 * y) / 2 ^ 0) = BitVec.ofNat 32 (x / 2 ^ 0)
      apply BitVec.eq_of_toNat_eq
      simp only [Nat.pow_zero, Nat.div_one, BitVec.toNat_ofNat, Nat.add_mul_mod_self_left,
        Nat.mod_eq_of_lt hx]
    unfold Float.Fmt.ex Float.Fmt.decode
    rw [hmodel]
  have hpack_hi : ∀ x y, x < 2 ^ 32 → y < 2 ^ 32 →
      (AluOp.pack 32).apply [x, y] / 2 ^ Float.f32.bits = y := by
    intro x y hx hy
    change cat 32 y x / 2 ^ 32 = _
    unfold cat
    rw [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
    omega
  have hsc_lt : (1325400064 : Nat) < 2 ^ 32 := by decide
  have hprod : alu (.flt .mul Float.f32 2 .rn false false)
      [alu (.pack 32) [b0, b1], alu (.pack 32) [1325400064, 1325400064]] =
      r0 + 2 ^ 32 * r1 := by
    unfold alu AluOp.apply AluOp.lanes
    simp only [show List.range 2 = [0, 1] by rfl, List.map_cons, List.map_nil,
      Nat.zero_mul, Nat.one_mul, Float.Arith.eval, Bool.false_eq_true, ite_false]
    rw [hpack_lo b0 b1 hb0 hb1, hpack_lo 1325400064 1325400064 hsc_lt hsc_lt,
      hpack_hi b0 b1 hb0 hb1, hpack_hi 1325400064 1325400064 hsc_lt hsc_lt, hm0, hm1]
    simp only [List.foldr_cons, List.foldr_nil, Option.getD_some, Float.Fmt.bits, Float.f32,
      Nat.mul_zero, Nat.add_zero]
    rfl
  dsimp only
  rw [hprod]
  constructor
  · unfold bits; simp only [Nat.pow_zero, Nat.div_one]
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr0]
  · unfold bits
    rw [Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hr0, Nat.zero_add,
      Nat.mod_eq_of_lt hr1]

/-! ## Exact `_unsigned_i64` zero-extension window -/

def unsignedI64Code (rSrc rSext rLt rAdd rDst : Reg) : List Op := [
  (none, .alu (.cvt 64 32 true) rSext [.reg rSrc]),
  (none, .alu (.setp .lt 32 true) rLt [.reg rSrc, .imm 0]),
  (none, .alu (.add 64) rAdd [.reg rSext, .imm 4294967296]),
  (none, .alu .selp rDst [.reg rAdd, .reg rSext, .reg rLt])
]

theorem groupedDraw_unsignedI64_pinned :
    window groupedDraw.program 162 4 = unsignedI64Code 159 160 161 162 163 ∧
    window groupedDraw.program 312 4 = unsignedI64Code 298 299 300 301 302 := by
  refine ⟨?_, ?_⟩
  all_goals rw [window_of_body groupedDraw.line groupedDraw.body _ _ (by decide)]; rfl

theorem unsignedI64_eval (mem : Memory) (a : Bank) {rSrc rSext rLt rAdd rDst x : Nat}
    (h1 : rSrc ≠ rSext) (h2 : rSext ≠ rLt) (h3 : rSext ≠ rAdd) (h4 : rLt ≠ rAdd)
    (hx : x < 2 ^ 32) (ha : a rSrc = x) :
    ∃ b, project mem (unsignedI64Code rSrc rSext rLt rAdd rDst) a = some (b, none) ∧
      b rDst = x := by
  have hsext : AluOp.apply (.cvt 64 32 true) [x] =
      if x < 2 ^ 31 then x else x + (2 ^ 64 - 2 ^ 32) := by
    simp only [AluOp.apply, ite_true]
    unfold Lachesis.toInt Lachesis.ofInt
    rw [Nat.mod_eq_of_lt hx]
    by_cases h : x < 2 ^ 31
    · rw [ite_eq_left h, ite_eq_left h, Int.emod_eq_of_lt (by omega) (by omega), Int.toNat_natCast]
    · rw [ite_eq_right h, ite_eq_right h]
      have hm : ((x : Int) - 2 ^ 32) % (2 ^ 64 : Int) = (x : Int) + (2 ^ 64 - 2 ^ 32) := by
        have : ((x : Int) + (2 ^ 64 - 2 ^ 32)) % (2 ^ 64 : Int) = (x : Int) + (2 ^ 64 - 2 ^ 32) :=
          Int.emod_eq_of_lt (by omega) (by omega)
        rw [← this, show (x : Int) + (2 ^ 64 - 2 ^ 32) = ((x : Int) - 2 ^ 32) + 2 ^ 64 by ring,
          Int.add_emod_right]
      rw [hm]; omega
  have hlt : AluOp.apply (.setp .lt 32 true) [x, 0] = if x < 2 ^ 31 then 0 else 1 := by
    simp only [AluOp.apply, Cmp.on, Cmp.test, ite_true]
    have h0z : Lachesis.toInt 32 0 = 0 := by decide
    rw [h0z]
    unfold Lachesis.toInt
    rw [Nat.mod_eq_of_lt hx]
    by_cases h : x < 2 ^ 31
    · rw [ite_eq_left h, ite_eq_left h, decide_eq_false (by omega)]; rfl
    · rw [ite_eq_right h, ite_eq_right h, decide_eq_true (by omega)]; rfl
  unfold unsignedI64Code
  rw [project_alu (xs := [x]) (by simp [readArg, ha]) rfl rfl, hsext]
  rw [project_alu (xs := [x, 0]) (by simp [readArg, put, ha, h1]) rfl rfl, hlt]
  rw [project_alu (xs := [if x < 2 ^ 31 then x else x + (2 ^ 64 - 2 ^ 32), 4294967296])
    (by simp [readArg, put, h2]) rfl rfl]
  rw [project_alu (xs := [AluOp.apply (.add 64) [if x < 2 ^ 31 then x else x + (2 ^ 64 - 2 ^ 32), 4294967296],
    if x < 2 ^ 31 then x else x + (2 ^ 64 - 2 ^ 32), if x < 2 ^ 31 then 0 else 1])
    (by simp [readArg, put, h2, h3, h4]) rfl rfl]
  rw [project_nil]
  refine ⟨_, rfl, ?_⟩
  rw [put_self]
  by_cases h : x < 2 ^ 31
  · rw [ite_eq_left h, ite_eq_left h]; rfl
  · rw [ite_eq_right h, ite_eq_right h]
    have hadd : AluOp.apply (.add 64) [x + (2 ^ 64 - 2 ^ 32), 4294967296] = x := by
      change (x + (2 ^ 64 - 2 ^ 32) + 4294967296) % 2 ^ 64 = x
      omega
    rw [hadd]
    rfl

/-! ## Safe padded-slot addressing & masking (`grouped_draw_kernel` PC 287–295) -/

def safeSlotCode : List Op := [
  (none, .alu (.shl 32) 276 [.reg 165, .imm 11]),
  (none, .alu (.add 32) 277 [.reg 268, .reg 276]),
  (none, .alu (.setp .lt 32 true) 278 [.reg 277, .imm 163840]),
  (none, .alu .selp 279 [.reg 277, .imm 0, .reg 278]),
  (none, .alu (.madLo 64) 280 [.reg 6, .imm 655360, .reg 3]),
  (none, .alu (.madWide 32 true) 281 [.reg 279, .imm 4, .reg 280]),
  (none, .alu .mov 282 [.imm 0]),
  (none, .ld .weak (.sp .global) 4 [282] (.disp 281 64 0)),
  (none, .alu .selp 283 [.reg 282, .imm 0, .reg 278])
]

theorem safeSlot_pinned : window groupedDraw.program 287 9 = safeSlotCode := by
  rw [window_of_body groupedDraw.line groupedDraw.body _ _ (by decide)]; rfl

private theorem shl32_lt {x k : Nat} (hk : k ≤ 32) (h : x * 2 ^ k < 2 ^ 32) :
    AluOp.apply (.shl 32) [x, k] = x * 2 ^ k := by
  change (x <<< Nat.min (k % 2 ^ 32) 32) % 2 ^ 32 = _
  have hm : Nat.min (k % 2 ^ 32) 32 = k := by
    rw [Nat.mod_eq_of_lt (by omega)]; exact Nat.min_eq_left hk
  rw [hm, Nat.shiftLeft_eq, Nat.mod_eq_of_lt h]

private theorem lt32_signed_small {x y : Nat} (hx : x < 2 ^ 31) (hy : y < 2 ^ 31) :
    AluOp.apply (.setp .lt 32 true) [x, y] = if x < y then 1 else 0 := by
  simp only [AluOp.apply, Cmp.on, Cmp.test, ite_true]
  unfold Lachesis.toInt
  rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega), ite_eq_left hx, ite_eq_left hy]
  by_cases h : x < y
  · rw [decide_eq_true (by omega)]; simp [h]
  · rw [decide_eq_false (by omega)]; simp [h]

/-- Exact OOB safety and zero-padding theorem for `grouped_draw_kernel` PC 287–295:
for any `group < 2048` and `slot < 128`:
* Active slots (`slot < 80`) load `p[row * 163840 + group + slot * 2048]` (`< 163840`).
* Padded slots (`80 ≤ slot < 128`) clamp `safe_col` to `0` (NEVER reading beyond
  the row) and mask the loaded value to exact `0` (`0.0f`). -/
theorem safeSlot_eval (mem : Memory) (a : Bank) {row pPtr g s : Nat}
    (hg : g < 2048) (hs : s < 128) (hp : pPtr + row * 655360 + 163840 * 4 < 2 ^ 64) :
    let a0 := put (put (put (put a 6 row) 3 pPtr) 268 g) 165 s
    ∃ b, project mem (window groupedDraw.program 287 9) a0 = some (b, none) ∧
      b 279 = (if s < 80 then g + s * 2048 else 0) ∧
      b 279 < 163840 ∧
      b 283 = (if s < 80 then mem (pPtr + row * 655360 + (g + s * 2048) * 4) % 2 ^ 32 else 0) := by
  rw [safeSlot_pinned]
  have hgeom := slot_geometry g s hg hs
  have hsh : AluOp.apply (.shl 32) [s, 11] = s * 2048 := shl32_lt (by decide) (by omega)
  have hcol : AluOp.apply (.add 32) [g, s * 2048] = g + s * 2048 := add_lt (by omega)
  have hlt : AluOp.apply (.setp .lt 32 true) [g + s * 2048, 163840] = if s < 80 then 1 else 0 := by
    rw [lt32_signed_small (by omega) (by decide)]
    by_cases h : s < 80
    · simp [h, hgeom.1.mpr h]
    · have hge : ¬ (g + s * 2048 < 163840) := fun hc => h (hgeom.1.mp hc)
      simp [h, hge]
  have hsafe_eq : AluOp.apply .selp [g + s * 2048, 0, if s < 80 then 1 else 0] =
      if s < 80 then g + s * 2048 else 0 := by
    by_cases h : s < 80 <;> simp [h, AluOp.apply]
  have hsafe_lt : (if s < 80 then g + s * 2048 else 0) < 163840 := by
    split <;> omega
  have hbase : AluOp.apply (.madLo 64) [row, 655360, pPtr] = pPtr + row * 655360 := by
    change (row * 655360 + pPtr) % 2 ^ 64 = pPtr + row * 655360
    rw [Nat.add_comm, Nat.mod_eq_of_lt (by omega)]
  set safeCol := if s < 80 then g + s * 2048 else 0
  have hmad : AluOp.apply (.madWide 32 true) [safeCol, 4, pPtr + row * 655360] =
      pPtr + row * 655360 + safeCol * 4 := by
    change ofInt 64 (Lachesis.toInt 32 safeCol * Lachesis.toInt 32 4 + ((pPtr + row * 655360 : Nat) : Int)) = _
    have hs31 : Lachesis.toInt 32 safeCol = (safeCol : Int) := by
      unfold Lachesis.toInt; rw [Nat.mod_eq_of_lt (by omega), ite_eq_left (by omega)]
    have h4 : Lachesis.toInt 32 4 = 4 := by decide
    rw [hs31, h4]
    have hcast : ((safeCol : Int) * 4 + ((pPtr + row * 655360 : Nat) : Int)) =
        ((pPtr + row * 655360 + safeCol * 4 : Nat) : Int) := by push_cast; ring
    rw [hcast]
    exact ofInt64_of_lt (by omega)
  have hdisp : ofInt 64 (((pPtr + row * 655360 + safeCol * 4 : Nat) : Int) + 0) =
      pPtr + row * 655360 + safeCol * 4 := by
    rw [Int.add_zero]; exact ofInt64_of_lt (by omega)
  dsimp only
  unfold safeSlotCode
  rw [project_alu (xs := [s, 11]) (by simp [readArg, put]) rfl rfl, hsh]
  rw [project_alu (xs := [g, s * 2048]) (by simp [readArg, put]) rfl rfl, hcol]
  rw [project_alu (xs := [g + s * 2048, 163840]) (by simp [readArg, put]) rfl rfl, hlt]
  rw [project_alu (xs := [g + s * 2048, 0, if s < 80 then 1 else 0]) (by simp [readArg, put]) rfl rfl, hsafe_eq]
  rw [project_alu (xs := [row, 655360, pPtr]) (by simp [readArg, put]) rfl rfl, hbase]
  rw [project_alu (xs := [safeCol, 4, pPtr + row * 655360]) (by simp [readArg, put]) rfl rfl, hmad]
  have hmov0 : AluOp.apply .mov [0] = 0 := rfl
  rw [project_alu (xs := [0]) (by simp [readArg]) rfl rfl, hmov0]
  rw [project_ld_global]
  simp only [put, ↓reduceIte, Nat.reduceEqDiff, hdisp]
  rw [project_alu (xs := [mem (pPtr + row * 655360 + safeCol * 4) % 2 ^ (8 * 4), 0,
    if s < 80 then 1 else 0]) (by simp [readArg, put]) rfl rfl]
  rw [project_nil]
  refine ⟨_, rfl, by simp [put], by simpa [put] using hsafe_lt, ?_⟩
  simp only [put, ↓reduceIte, AluOp.apply]
  by_cases h : s < 80 <;> simp [h, safeCol]

/-! ## Cutoff, strength-reduced slot midpoints, and final token join -/

def groupedCutoffCode : List Op := [
  (none, .alu (.max 64 true) 18 [.reg 11, .imm 1]),
  (none, .alu (.cvt 32 64 false) 19 [.reg 18]),
  (none, .alu (.rem 32 false) 20 [.imm 4294967295, .reg 19]),
  (none, .alu (.not 32) 21 [.reg 20])
]

theorem groupedCutoff_pinned : window groupedDraw.program 19 4 = groupedCutoffCode := by
  rw [window_of_body groupedDraw.line groupedDraw.body _ _ (by decide)]; rfl

/-- The inlined `_randint(..., WIDE=False)` cutoff of `grouped_draw_kernel`: from the row mass
`m` in `r11` it forms `max(m, 1)` in `r19` and `cutoff (2^32 - 1) m` in `r21`. -/
theorem groupedCutoff_eval (mem : Memory) (a : Bank) {m : Nat}
    (hpos : 0 < m) (hlt : m < 2 ^ 32) :
    ∃ b, project mem (window groupedDraw.program 19 4) (put a 11 m) = some (b, none) ∧
      b 19 = m ∧
      b 21 = Sampling.IntegerBounds.cutoff (2 ^ 32 - 1) m := by
  rw [groupedCutoff_pinned]
  have hm63 : m < 2 ^ 63 := by omega
  have hmax : AluOp.apply (.max 64 true) [m, 1] = m := Triton.DrawPhilox.max64_pos hpos hm63
  have hcvt : AluOp.apply (.cvt 32 64 false) [m] = m := by
    change alu (.cvt 32 64 false) [m] = m
    rw [cvt_lo, Nat.mod_eq_of_lt hlt]
  have hne : m % 2 ^ 32 ≠ 0 := by rw [Nat.mod_eq_of_lt hlt]; omega
  have hrem : AluOp.apply (.rem 32 false) [4294967295, m] = (2 ^ 32 - 1) % m :=
    rem32 (by decide) hlt
  have hrem_lt : (2 ^ 32 - 1) % m < 2 ^ 32 := lt_trans (Nat.mod_lt _ hpos) hlt
  have hnot : AluOp.apply (.not 32) [(2 ^ 32 - 1) % m] =
      Sampling.IntegerBounds.cutoff (2 ^ 32 - 1) m := by
    rw [Sampling.IntegerBounds.cutoff_eq_sub_mod]
    exact not32 hrem_lt
  unfold groupedCutoffCode
  rw [project_alu (xs := [m, 1]) (by simp [readArg, put]) rfl rfl, hmax]
  rw [project_alu (xs := [m]) (by simp [readArg, put]) rfl rfl, hcvt]
  rw [project_alu (xs := [4294967295, m]) (by simp [readArg, put]) rfl (rem_unspec_none hne), hrem]
  rw [project_alu (xs := [(2 ^ 32 - 1) % m]) (by simp [readArg, put]) rfl rfl, hnot]
  rw [project_nil]
  exact ⟨_, rfl, by simp [put], by simp [put]⟩

/-- Exact zero-bias uniformity of the draw `grouped_draw_kernel` runs: its PTX cutoff is a
positive multiple of the mass `Z`, so reducing a uniform word below it modulo `Z` is uniform. -/
theorem grouped_cutoff_uniform {n : Nat} (g : Nat → Option Nat)
    (mem : Memory) (a : Bank) {Z : Nat} (hpos : 0 < Z) (hZ : Z < 2 ^ 32)
    (s : Finset (Fin n)) :
    ∃ b, project mem (window groupedDraw.program 19 4) (put a 11 Z) = some (b, none) ∧
      0 < b 21 ∧ b 21 ≤ 2 ^ 32 - 1 ∧
      Sampling.EndToEnd.chance (fun x => g (x % Z)) (b 21) s =
        Sampling.EndToEnd.chance g Z s := by
  obtain ⟨b, hproj, _, hcut⟩ := groupedCutoff_eval mem a hpos hZ
  have hpc := Sampling.IntegerBounds.positive_cut (2 ^ 32 - 1) Z hpos (by omega)
  have hch := Sampling.IntegerBounds.chance_mod_cutoff g (2 ^ 32 - 1) Z hpos (by omega) s
  exact ⟨b, hproj, hcut ▸ hpc.1, hcut ▸ hpc.2, hcut ▸ hch⟩

/-- The inlined rejection retry latch of `grouped_draw_kernel` (`PC 151..160`): it picks word
`attempt % 4` of the Philox block into `r157`, advances `attempt` in `r50`, and branches back to
`PC 51` exactly when the word is at or above the cutoff in `r21`. -/
def groupedLatchCode : List Op := [
  (none, .alu (.and 64) 151 [.reg 50, .imm 3]),
  (none, .alu (.setp .eq 64 false) 152 [.reg 151, .imm 0]),
  (none, .alu (.setp .eq 64 false) 153 [.reg 151, .imm 1]),
  (none, .alu (.setp .eq 64 false) 154 [.reg 151, .imm 2]),
  (none, .alu .selp 155 [.reg 149, .reg 150, .reg 154]),
  (none, .alu .selp 156 [.reg 145, .reg 155, .reg 153]),
  (none, .alu .selp 157 [.reg 144, .reg 156, .reg 152]),
  (none, .alu (.add 64) 50 [.reg 50, .imm 1]),
  (none, .alu (.setp .ge 32 false) 158 [.reg 157, .reg 21]),
  (some (158, true), .bra 51)
]

theorem groupedLatch_pinned : window groupedDraw.program 151 10 = groupedLatchCode := by
  rw [window_of_body groupedDraw.line groupedDraw.body _ _ (by decide)]; rfl

theorem groupedLatch_eval (mem : Memory) (a : Bank)
    (hw0 : a 144 < 2 ^ 32) (hw1 : a 145 < 2 ^ 32)
    (hw2 : a 149 < 2 ^ 32) (hw3 : a 150 < 2 ^ 32)
    (hcut : a 21 < 2 ^ 32) :
    ∃ b, project mem (window groupedDraw.program 151 10) a =
        some (b, some (51, if a 21 ≤ Triton.DrawPhilox.pick4 (a 144) (a 145) (a 149) (a 150) (a 50)
          then 1 else 0)) ∧
      b 157 = Triton.DrawPhilox.pick4 (a 144) (a 145) (a 149) (a 150) (a 50) ∧
      b 50 = (a 50 + 1) % 2 ^ 64 ∧
      b 21 = a 21 ∧ b 19 = a 19 ∧ b 11 = a 11 := by
  rw [groupedLatch_pinned]
  have hm4 : a 50 % 4 < 4 := Nat.mod_lt _ (by decide)
  have hsel :
      AluOp.apply .selp [a 144,
        AluOp.apply .selp [a 145,
          AluOp.apply .selp [a 149, a 150, if a 50 % 4 = 2 then 1 else 0],
          if a 50 % 4 = 1 then 1 else 0],
        if a 50 % 4 = 0 then 1 else 0] =
      Triton.DrawPhilox.pick4 (a 144) (a 145) (a 149) (a 150) (a 50) := by
    unfold Triton.DrawPhilox.pick4
    rcases (show a 50 % 4 = 0 ∨ a 50 % 4 = 1 ∨ a 50 % 4 = 2 ∨ a 50 % 4 = 3 by omega) with
      h | h | h | h <;> simp [h, AluOp.apply]
  have hdraw_lt : Triton.DrawPhilox.pick4 (a 144) (a 145) (a 149) (a 150) (a 50) < 2 ^ 32 := by
    unfold Triton.DrawPhilox.pick4
    rcases (show a 50 % 4 = 0 ∨ a 50 % 4 = 1 ∨ a 50 % 4 = 2 ∨ a 50 % 4 = 3 by omega) with
      h | h | h | h <;> simp only [h] <;> omega
  have hge := setp_ge32 hdraw_lt hcut
  dsimp only [alu] at hge
  unfold groupedLatchCode
  rw [project_alu (xs := [a 50, 3]) (by simp [readArg]) rfl rfl, Triton.DrawPhilox.and3_eq_mod4]
  rw [project_alu (xs := [a 50 % 4, 0]) (by simp [readArg, put]) rfl rfl,
    Triton.DrawPhilox.eq64_small hm4 (by decide)]
  rw [project_alu (xs := [a 50 % 4, 1]) (by simp [readArg, put]) rfl rfl,
    Triton.DrawPhilox.eq64_small hm4 (by decide)]
  rw [project_alu (xs := [a 50 % 4, 2]) (by simp [readArg, put]) rfl rfl,
    Triton.DrawPhilox.eq64_small hm4 (by decide)]
  rw [project_alu (xs := [a 149, a 150, if a 50 % 4 = 2 then 1 else 0]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [a 145, AluOp.apply .selp [a 149, a 150, if a 50 % 4 = 2 then 1 else 0],
    if a 50 % 4 = 1 then 1 else 0]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [a 144, AluOp.apply .selp [a 145,
    AluOp.apply .selp [a 149, a 150, if a 50 % 4 = 2 then 1 else 0],
    if a 50 % 4 = 1 then 1 else 0], if a 50 % 4 = 0 then 1 else 0]) (by simp [readArg, put]) rfl rfl, hsel]
  rw [project_alu (xs := [a 50, 1]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [Triton.DrawPhilox.pick4 (a 144) (a 145) (a 149) (a 150) (a 50), a 21])
    (by simp [readArg, put]) rfl rfl, hge]
  rw [project_bra, put_self]
  exact ⟨_, rfl, by simp [put], by simp [put, AluOp.apply],
    by simp [put], by simp [put], by simp [put]⟩

/-- The post-loop reduction of `grouped_draw_kernel` (`PC 161..165`): `rem.u32` of the accepted
word by `max(m, 1)`, then `_unsigned_i64`. -/
def groupedRemCode : List Op :=
  (none, .alu (.rem 32 false) 159 [.reg 157, .reg 19]) :: unsignedI64Code 159 160 161 162 163

theorem groupedRem_pinned : window groupedDraw.program 161 5 = groupedRemCode := by
  rw [window_of_body groupedDraw.line groupedDraw.body _ _ (by decide)]; rfl

/-- With the accepted word `draw` in `r157` and the mass `m > 0` in `r19`, the draw the group
search consumes is `draw % m` in `r163`. -/
theorem groupedRem_eval (mem : Memory) (a : Bank) {draw m : Nat}
    (hdraw : draw < 2 ^ 32) (hpos : 0 < m) (hm : m < 2 ^ 32)
    (hd : a 157 = draw) (hmr : a 19 = m) :
    ∃ b, project mem (window groupedDraw.program 161 5) a = some (b, none) ∧
      b 163 = draw % m := by
  rw [groupedRem_pinned]
  unfold groupedRemCode
  have hne : m % 2 ^ 32 ≠ 0 := by rw [Nat.mod_eq_of_lt hm]; omega
  have hrem : AluOp.apply (.rem 32 false) [draw, m] = draw % m := rem32 hdraw hm
  rw [project_alu (xs := [draw, m]) (by simp [readArg, hd, hmr]) rfl (rem_unspec_none hne), hrem]
  exact unsignedI64_eval mem _ (by decide) (by decide) (by decide) (by decide)
    (lt_trans (Nat.mod_lt _ hpos) hm) (put_self _ _ _)

def groupedMid3Code : List Op := [
  (none, .alu (.and 32) 372 [.reg 371, .reg 369]),
  (none, .alu (.xor 32) 373 [.reg 371, .reg 369]),
  (none, .alu (.shr 32 false) 374 [.reg 373, .imm 1]),
  (none, .alu (.add 32) 375 [.reg 372, .reg 374])
]

theorem groupedMid3_pinned : window groupedDraw.program 388 4 = groupedMid3Code := by
  rw [window_of_body groupedDraw.line groupedDraw.body _ _ (by decide)]; rfl

private theorem and_div_two (x y : Nat) : (x &&& y) / 2 = x / 2 &&& y / 2 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [← Nat.testBit_succ, Nat.testBit_and, Nat.testBit_and, Nat.testBit_succ, Nat.testBit_succ]

private theorem xor_div_two (x y : Nat) : (x ^^^ y) / 2 = x / 2 ^^^ y / 2 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [← Nat.testBit_succ, Nat.testBit_xor, Nat.testBit_xor, Nat.testBit_succ, Nat.testBit_succ]

private theorem add_eq_xor_add_two_mul_and_pow {k a b : Nat} (ha : a < 2 ^ k) (hb : b < 2 ^ k) :
    (a ^^^ b) + 2 * (a &&& b) = a + b := by
  induction k generalizing a b with
  | zero =>
    have ha0 : a = 0 := by omega
    have hb0 : b = 0 := by omega
    subst ha0; subst hb0; rfl
  | succ k ih =>
    have hlow : (a ^^^ b) % 2 + 2 * ((a &&& b) % 2) = a % 2 + b % 2 := by
      have ha2 : a % 2 = 0 ∨ a % 2 = 1 := by omega
      have hb2 : b % 2 = 0 ∨ b % 2 = 1 := by omega
      have htx : ((a ^^^ b).testBit 0) = (a.testBit 0 ^^ b.testBit 0) := Nat.testBit_xor a b 0
      have hta : ((a &&& b).testBit 0) = (a.testBit 0 && b.testBit 0) := Nat.testBit_and a b 0
      rw [Nat.testBit_zero, Nat.testBit_zero, Nat.testBit_zero] at htx hta
      rcases ha2 with ha0 | ha1 <;> rcases hb2 with hb0 | hb1
      · rw [ha0, hb0] at htx hta
        have hx0 : ¬ ((a ^^^ b) % 2 = 1) := of_decide_eq_false htx
        have hn0 : ¬ ((a &&& b) % 2 = 1) := of_decide_eq_false hta
        omega
      · rw [ha0, hb1] at htx hta
        have hx1 : (a ^^^ b) % 2 = 1 := of_decide_eq_true htx
        have hn0 : ¬ ((a &&& b) % 2 = 1) := of_decide_eq_false hta
        omega
      · rw [ha1, hb0] at htx hta
        have hx1 : (a ^^^ b) % 2 = 1 := of_decide_eq_true htx
        have hn0 : ¬ ((a &&& b) % 2 = 1) := of_decide_eq_false hta
        omega
      · rw [ha1, hb1] at htx hta
        have hx0 : ¬ ((a ^^^ b) % 2 = 1) := of_decide_eq_false htx
        have hn1 : (a &&& b) % 2 = 1 := of_decide_eq_true hta
        omega
    have hhi := ih (a := a / 2) (b := b / 2)
      (by rw [Nat.pow_succ] at ha; omega) (by rw [Nat.pow_succ] at hb; omega)
    rw [← xor_div_two, ← and_div_two] at hhi
    have hx_dm := Nat.div_add_mod (a ^^^ b) 2
    have hn_dm := Nat.div_add_mod (a &&& b) 2
    have ha_dm := Nat.div_add_mod a 2
    have hb_dm := Nat.div_add_mod b 2
    omega

/-- Exact hacker's-delight midpoint `(lo & hi) + ((lo ^ hi) >>> 1) = (lo + hi) / 2`
used in round 3 of `grouped_draw_kernel` (PC 388–391) for all `lo, hi < 128`. -/
theorem groupedMid3_eval (mem : Memory) (a : Bank) {lo hi : Nat}
    (hlo : lo < 128) (hhi : hi < 128) :
    result (window groupedDraw.program 388 4) mem (put (put a 371 lo) 369 hi) 375 =
      some ((lo + hi) / 2) := by
  rw [groupedMid3_pinned]
  have hsum : (lo &&& hi) + ((lo ^^^ hi) >>> 1) = (lo + hi) / 2 := by
    have hadd : (lo ^^^ hi) + 2 * (lo &&& hi) = lo + hi :=
      add_eq_xor_add_two_mul_and_pow (k := 7) hlo hhi
    rw [Nat.shiftRight_eq_div_pow, Nat.pow_one]
    omega
  have hand : AluOp.apply (.and 32) [lo, hi] = lo &&& hi :=
    Nat.mod_eq_of_lt (lt_of_le_of_lt Nat.and_le_left (by omega))
  have hxor : AluOp.apply (.xor 32) [lo, hi] = lo ^^^ hi :=
    Nat.mod_eq_of_lt (lt_of_lt_of_le (Nat.xor_lt_two_pow (n := 7) hlo hhi) (by decide))
  have hshr : AluOp.apply (.shr 32 false) [lo ^^^ hi, 1] = (lo ^^^ hi) >>> 1 := by
    simp only [AluOp.apply, Bool.false_eq_true, ite_false]
    rw [Nat.mod_eq_of_lt (lt_of_lt_of_le (Nat.xor_lt_two_pow (n := 7) hlo hhi) (by decide))]
    rfl
  have hfin : AluOp.apply (.add 32) [lo &&& hi, (lo ^^^ hi) >>> 1] = (lo + hi) / 2 := by
    rw [← alu, add_lt (by omega), hsum]
  have hp : ∃ b, project mem groupedMid3Code (put (put a 371 lo) 369 hi) = some (b, none) ∧
      b 375 = (lo + hi) / 2 := by
    unfold groupedMid3Code
    rw [project_alu (xs := [lo, hi]) (by simp [readArg, put]) rfl rfl, hand]
    rw [project_alu (xs := [lo, hi]) (by simp [readArg, put]) rfl rfl, hxor]
    rw [project_alu (xs := [lo ^^^ hi, 1]) (by simp [readArg, put]) rfl rfl, hshr]
    rw [project_alu (xs := [lo &&& hi, (lo ^^^ hi) >>> 1]) (by simp [readArg, put]) rfl rfl, hfin]
    rw [project_nil]
    exact ⟨_, rfl, by simp [put]⟩
  obtain ⟨b, hproj, hb⟩ := hp
  rw [result_of_project hproj, hb]

def groupedJoinCode : List Op := [
  (none, .alu (.shl 64) 433 [.reg 6, .imm 2]),
  (none, .alu (.add 64) 434 [.reg 2, .reg 433]),
  (none, .alu (.setp .gt 64 true) 435 [.reg 11, .imm 0]),
  (none, .alu (.shl 32) 436 [.reg 432, .imm 11]),
  (none, .alu (.add 32) 437 [.reg 436, .reg 268]),
  (none, .alu .selp 438 [.reg 437, .imm 4294967295, .reg 435]),
  (none, .alu (.setp .eq 32 false) 439 [.reg 164, .imm 0])
]

theorem groupedJoin_pinned : window groupedDraw.program 452 7 = groupedJoinCode := by
  rw [window_of_body groupedDraw.line groupedDraw.body _ _ (by decide)]; rfl

theorem groupedJoin_eval (mem : Memory) (a : Bank) {g s mass : Nat}
    (hg : g < 2048) (hs : s < 128) (hm : mass < 2 ^ 63) :
    let a0 := put (put (put a 268 g) 432 s) 11 mass
    result (window groupedDraw.program 452 7) mem a0 438 =
      some (if 0 < mass then g + 2048 * s else 2 ^ 32 - 1) := by
  rw [groupedJoin_pinned]
  have hgt : AluOp.apply (.setp .gt 64 true) [mass, 0] = if 0 < mass then 1 else 0 := by
    simp only [AluOp.apply, Cmp.on, Cmp.test, ite_true,
      toInt64_of_lt hm, toInt64_of_lt (show 0 < 2 ^ 63 by decide)]
    by_cases h : 0 < mass
    · rw [decide_eq_true (by omega)]; simp [h]
    · rw [decide_eq_false (by omega)]; simp [h]
  have hsh : AluOp.apply (.shl 32) [s, 11] = s * 2048 := shl32_lt (by decide) (by omega)
  have hadd : AluOp.apply (.add 32) [s * 2048, g] = g + 2048 * s := by
    rw [← alu, add_lt (by omega)]; omega
  have hp : ∃ b, project mem groupedJoinCode (put (put (put a 268 g) 432 s) 11 mass) =
      some (b, none) ∧ b 438 = if 0 < mass then g + 2048 * s else 2 ^ 32 - 1 := by
    unfold groupedJoinCode
    rw [project_alu (xs := [a 6, 2]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [a 2, AluOp.apply (.shl 64) [a 6, 2]]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [mass, 0]) (by simp [readArg, put]) rfl rfl, hgt]
    rw [project_alu (xs := [s, 11]) (by simp [readArg, put]) rfl rfl, hsh]
    rw [project_alu (xs := [s * 2048, g]) (by simp [readArg, put]) rfl rfl, hadd]
    rw [project_alu (xs := [g + 2048 * s, 4294967295, if 0 < mass then 1 else 0])
      (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [a 164, 0]) (by simp [readArg, put]) rfl rfl]
    rw [project_nil]
    refine ⟨_, rfl, ?_⟩
    simp only [put, ↓reduceIte, AluOp.apply]
    by_cases h : 0 < mass <;> simp [h]
  obtain ⟨b, hproj, hb⟩ := hp
  dsimp only
  rw [result_of_project hproj, hb]

/-! ## Direct bridge to `Sampling.{FixedSelection, TwoLevel, Packing, Quantization}` -/

private theorem grouped_twoLevel_refines_gen {V : Nat} (G S_act S_pad levels : Nat)
    (hG : 0 < G) (hV : V ≤ G * (S_act + S_pad)) (hact : V ≤ G * S_act)
    (hlev : S_act + S_pad ≤ 2 ^ levels)
    (w : Fin V → Nat) (r : Nat) (hr : r < ∑ i : Fin V, w i) :
    (place G S_act w).map (fun g => g.take S_act ++ List.replicate S_pad (0 : Nat)) =
      place G (S_act + S_pad) w ∧
    execute ascendGroup (ascendSlot levels) (place G (S_act + S_pad) w) r =
      Sampling.FixedSelection.draw (place G (S_act + S_pad) w) r ∧
    token G (execute ascendGroup (ascendSlot levels) (place G (S_act + S_pad) w) r) =
      token G (execute cuda cuda (place G (S_act + S_pad) w) r) := by
  have hpad : (place G S_act w).map (fun g => g.take S_act ++ List.replicate S_pad (0 : Nat)) =
      place G (S_act + S_pad) w :=
    pad_place_eq_place G S_act S_pad hact w
  have hcons : Sampling.Layout.total (place G (S_act + S_pad) w) = ∑ i : Fin V, w i :=
    conservation w hG (Nat.mul_comm G (S_act + S_pad) ▸ hV)
  have hr' : r < ((place G (S_act + S_pad) w).map List.sum).sum := by
    rw [← Sampling.Layout.total]; exact hcons.symm ▸ hr
  have hdepth : ∀ g ∈ place G (S_act + S_pad) w, g.length ≤ 2 ^ levels :=
    enough_rounds G (S_act + S_pad) levels w hlev
  have hboth := both_refine (place G (S_act + S_pad) w) r levels hr' hdepth
  have hsame := same_token (place G (S_act + S_pad) w) r levels hr' hdepth
  have hlen : (place G (S_act + S_pad) w).length = G := place_length G (S_act + S_pad) w
  rw [hlen] at hsame
  exact ⟨hpad, hboth.2, hsame.symm⟩

/-- Canonical `V = 163840, GROUPS = 2048, SLOTS = 128, SLOT_LEVELS = 7` two-level
refinement theorem: zero-padding the 80 active slots per group to 128 (as proved
in `safeSlot_eval`) preserves exact `place 2048 128` weights, satisfies the
7-round depth bound (`128 ≤ 2^7`), and makes `grouped_draw_kernel`'s parallel
group-min + 7-round slot binary search (`ascendGroup`, `ascendSlot 7`) select the
exact same token ID as `Sampling.FixedSelection.draw` and CuTe's `cuda` selector. -/
theorem grouped_twoLevel_refines (w : Fin 163840 → Nat) (r : Nat)
    (hr : r < ∑ i : Fin 163840, w i) :
    (place 2048 80 w).map (fun g => g.take 80 ++ List.replicate 48 (0 : Nat)) =
      place 2048 128 w ∧
    execute ascendGroup (ascendSlot 7) (place 2048 128 w) r =
      Sampling.FixedSelection.draw (place 2048 128 w) r ∧
    token 2048 (execute ascendGroup (ascendSlot 7) (place 2048 128 w) r) =
      token 2048 (execute cuda cuda (place 2048 128 w) r) :=
  grouped_twoLevel_refines_gen 2048 80 48 7 (by decide) (by decide) (by decide) (by decide) w r hr

/-- Exact real probability represented by finite nonnegative binary32 word
`b ≤ 0x3F800000` (`f32Units b / 2^149`). -/
noncomputable def f32Val (b : Nat) : ℝ := Sampling.Quantization.val (f32Units b)

/-- A nonnegative binary32 probability `b ≤ 1.0f` receives positive quantized
weight under Triton's `_fixed` PTX iff its exact real probability is at least
`2^(-31)`. -/
theorem fixedPTX_pos_iff {b : Nat} (hb : b ≤ 1065353216) :
    0 < fixedPTX b ↔ (1 : ℝ) / 2 ^ 31 ≤ f32Val b := by
  rw [fixedPTX_eq_units b hb]
  have hu := f32Units_binary32Unit hb
  change units (f32Units b) > 0 ↔ _
  rw [units_pos_iff hu]
  unfold f32Val Sampling.Quantization.val
  constructor
  · intro hge
    have hgeR : ((2 ^ 118 : Nat) : ℝ) ≤ (f32Units b : ℝ) := by exact_mod_cast hge
    have hdiv : ((2 ^ 118 : Nat) : ℝ) / (2 ^ 149 : ℝ) ≤ (f32Units b : ℝ) / (2 ^ 149 : ℝ) :=
      div_le_div_of_nonneg_right hgeR (by positivity)
    have heq : (1 : ℝ) / 2 ^ 31 = ((2 ^ 118 : Nat) : ℝ) / (2 ^ 149 : ℝ) := by norm_num
    linarith
  · intro hle
    have heq : (1 : ℝ) / 2 ^ 31 = ((2 ^ 118 : Nat) : ℝ) / (2 ^ 149 : ℝ) := by norm_num
    rw [heq] at hle
    have hgeR : ((2 ^ 118 : Nat) : ℝ) ≤ (f32Units b : ℝ) :=
      (div_le_div_iff_of_pos_right (show (0 : ℝ) < (2 ^ 149 : ℝ) by positivity)).mp hle
    exact_mod_cast hgeR

private theorem place_getElem?_eq {V : Nat} (G S : Nat) (w : Fin V → Nat)
    {i j wt : Nat} {g : List Nat}
    (hg : (place G S w)[i]? = some g) (hj : g[j]? = some wt) :
    i < G ∧ j < S ∧ wt = raw w (i + G * j) := by
  unfold place at hg
  rw [List.getElem?_ofFn] at hg
  split at hg
  · rename_i hi
    have hge : g = List.ofFn (fun s : Fin S => raw w (i + G * s.val)) :=
      (Option.some.inj hg).symm
    rw [hge, List.getElem?_ofFn] at hj
    split at hj
    · rename_i hj'
      exact ⟨hi, hj', (Option.some.inj hj).symm⟩
    · simp at hj
  · simp at hg

private theorem grouped_ordinary_positive_weight_gen {V : Nat} (G S_act S_pad levels : Nat)
    (hG : 0 < G) (hV : V ≤ G * (S_act + S_pad)) (hact : V ≤ G * S_act)
    (hlev : S_act + S_pad ≤ 2 ^ levels)
    (b : Nat → Nat) (hb : ∀ i < V, b i ≤ 1065353216)
    (r : Nat) (hr : r < ∑ i : Fin V, fixedPTX (b i.val)) :
    let w : Fin V → Nat := fun i => fixedPTX (b i.val)
    ∃ i j, i < G ∧ j < S_act + S_pad ∧
      execute ascendGroup (ascendSlot levels) (place G (S_act + S_pad) w) r = some (i, j) ∧
      let tok := i + G * j
      tok < V ∧ 0 < fixedPTX (b tok) ∧ (1 : ℝ) / 2 ^ 31 ≤ f32Val (b tok) := by
  intro w
  have href := grouped_twoLevel_refines_gen G S_act S_pad levels hG hV hact hlev w r hr
  have hcons : Sampling.Layout.total (place G (S_act + S_pad) w) = ∑ i : Fin V, w i :=
    conservation w hG (Nat.mul_comm G (S_act + S_pad) ▸ hV)
  have hr' : r < ((place G (S_act + S_pad) w).map List.sum).sum := by
    rw [← Sampling.Layout.total]; exact hcons.symm ▸ hr
  obtain ⟨i, j, g, wt, hdraw, hg, hj, hpos⟩ := Sampling.FixedSelection.supported hr'
  obtain ⟨hi, hj', hwt⟩ := place_getElem?_eq G (S_act + S_pad) w hg hj
  have htok_lt : i + G * j < V := by
    by_contra hge
    have hz : raw w (i + G * j) = 0 := by unfold raw; simp [hge]
    omega
  have hwt_eq : wt = fixedPTX (b (i + G * j)) := by
    rw [hwt]; unfold raw; simp [htok_lt, w]
  have hpos_fix : 0 < fixedPTX (b (i + G * j)) := hwt_eq ▸ hpos
  have hval : (1 : ℝ) / 2 ^ 31 ≤ f32Val (b (i + G * j)) :=
    (fixedPTX_pos_iff (hb (i + G * j) htok_lt)).mp hpos_fix
  exact ⟨i, j, hi, hj', href.2.1.trans hdraw, htok_lt, hpos_fix, hval⟩

/-- Explicit positive-weight exclusion for Triton `grouped_draw_kernel` on
canonical `V = 163840, GROUPS = 2048, SLOTS = 128, SLOT_LEVELS = 7`:
every draw `r < ∑ i, fixedPTX (b i)` selects `(i, j)` whose decoded PTX
token-join output `tok = i + 2048 * j` (`window groupedDraw.program 452 7`)
satisfies `tok < 163840`, `0 < fixedPTX (b tok)`, and
`(1 : ℝ) / 2^31 ≤ f32Val (b tok)` — ruling out padded slots and zero-mass
tokens. -/
theorem grouped_ordinary_positive_weight
    (b : Nat → Nat) (hb : ∀ i < 163840, b i ≤ 1065353216)
    (r : Nat) (hr : r < ∑ i : Fin 163840, fixedPTX (b i.val)) :
    let w : Fin 163840 → Nat := fun i => fixedPTX (b i.val)
    ∃ i j, i < 2048 ∧ j < 128 ∧
      execute ascendGroup (ascendSlot 7) (place 2048 128 w) r = some (i, j) ∧
      let tok := i + 2048 * j
      tok < 163840 ∧
      0 < fixedPTX (b tok) ∧
      (1 : ℝ) / 2 ^ 31 ≤ f32Val (b tok) ∧
      (∀ mem a, result (window groupedDraw.program 452 7) mem
        (put (put (put a 268 i) 432 j) 11 (∑ k : Fin 163840, w k)) 438 = some tok) := by
  intro w
  obtain ⟨i, j, hi, hj, hexec, htok, hpos, hval⟩ :=
    grouped_ordinary_positive_weight_gen 2048 80 48 7
      (by decide) (by decide) (by decide) (by decide) b hb r hr
  have hsum_pos : 0 < ∑ k : Fin 163840, w k := Nat.zero_le r |>.trans_lt hr
  have hbound : ∀ k : Fin 163840, w k ≤ 2 ^ 31 - 1 := by
    intro k
    change fixedPTX (b k.val) ≤ 2 ^ 31 - 1
    rw [fixedPTX_eq_units (b k.val) (hb k.val k.isLt)]
    exact Nat.min_le_right _ _
  have hsum_le : ∑ k : Fin 163840, w k ≤ ∑ _k : Fin 163840, (2 ^ 31 - 1 : Nat) :=
    Finset.sum_le_sum (fun k _ => hbound k)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul] at hsum_le
  have hsum_lt63 : ∑ k : Fin 163840, w k < 2 ^ 63 := by omega
  refine ⟨i, j, hi, hj, hexec, htok, hpos, hval, ?_⟩
  intro mem a
  have hjoin := groupedJoin_eval mem a hi hj hsum_lt63
  dsimp only at hjoin
  simpa [hsum_pos] using hjoin

/-- Non-wrapping 32-bit group accumulation in `group_mass_kernel`: when the
full row's binary32 probability units sum to `≤ 3_000_000_000 * 2^118`,
`scan32` over any group's quantized weights equals its exact mathematical sum
`< 2^32`, which `_unsigned_i64` exports identically to `int64`. -/
theorem groupMass_nonwrap_bridge (us : List Nat)
    (hnorm : us.sum ≤ 3000000000 * 2 ^ 118) :
    let ws := us.map Sampling.Quantization.units
    ws.sum ≤ 3000000000 ∧ ws.sum < 2 ^ 32 ∧ ws.foldr add32 0 = ws.sum := by
  have hb := mass_bound_3e9 us hnorm
  refine ⟨hb.1, hb.2, ?_⟩
  rw [scan32, Nat.mod_eq_of_lt hb.2]

/-! ## Machine-checked non-vacuity witnesses -/

theorem nonvacuity_witness :
    Certified groupMass groupMass.program ∧
    Certified groupedDraw groupedDraw.program ∧
    fixedPTX 0 = 0 ∧
    fixedPTX 1065353216 = 2147483647 ∧
    fixedPTX 1056964608 = 1073741824 ∧
    (∃ b, project (fun _ => 0) (window groupedDraw.program 287 9)
        (put (put (put (put (fun _ => 0) 6 0) 3 0) 268 7) 165 0) = some (b, none)) ∧
    result (window groupedDraw.program 452 7) (fun _ => 0)
      (put (put (put (fun _ => 0) 268 7) 432 3) 11 100) 438 = some (7 + 2048 * 3) := by
  obtain ⟨b, hp, _, _, _⟩ := safeSlot_eval (fun _ => 0) (fun _ => 0)
    (row := 0) (pPtr := 0) (g := 7) (s := 0) (by decide) (by decide) (by decide)
  have hfix0 : fixedPTX 0 = 0 := fixedPTX_zero
  have hfix1 : fixedPTX 1065353216 = 2147483647 := by
    rw [fixedPTX_eq_units 1065353216 (by decide)]
    unfold Sampling.Quantization.units f32Units
    have hd : 1065353216 / 2 ^ 23 = 127 := by decide
    have hm : 1065353216 % 2 ^ 23 = 0 := by decide
    rw [hd, hm]
    simp only [show (127 : Nat) ≠ 0 by decide, ite_false, Nat.add_zero, ← Nat.pow_add]
    have hpow : 2 ^ 149 = 2 ^ 31 * 2 ^ 118 := by rw [← Nat.pow_add]
    rw [hpow, Nat.mul_div_cancel _ (Nat.two_pow_pos 118)]
    decide
  have hfix_half : fixedPTX 1056964608 = 1073741824 := by
    rw [fixedPTX_eq_units 1056964608 (by decide)]
    unfold Sampling.Quantization.units f32Units
    have hd : 1056964608 / 2 ^ 23 = 126 := by decide
    have hm : 1056964608 % 2 ^ 23 = 0 := by decide
    rw [hd, hm]
    simp only [show (126 : Nat) ≠ 0 by decide, ite_false, Nat.add_zero, ← Nat.pow_add]
    have hpow : 2 ^ 148 = 2 ^ 30 * 2 ^ 118 := by rw [← Nat.pow_add]
    rw [hpow, Nat.mul_div_cancel _ (Nat.two_pow_pos 118)]
    decide
  refine ⟨groupMass_certified, groupedDraw_certified, hfix0, hfix1, hfix_half,
    ⟨b, hp⟩, ?_⟩
  simpa using groupedJoin_eval (fun _ => 0) (fun _ => 0) (g := 7) (s := 3) (mass := 100)
    (by decide) (by decide) (by decide)

#print axioms groupMass_certified
#print axioms groupedDraw_certified
#print axioms groupMass_census
#print axioms groupedDraw_census
#print axioms groupedDraw_floatSites
#print axioms groupedCutoff_eval
#print axioms grouped_cutoff_uniform
#print axioms groupedLatch_eval
#print axioms groupedRem_eval
#print axioms f32Units_binary32Unit
#print axioms fixedPTX_eq_units
#print axioms fixedPTX_pos_iff
#print axioms fixedCode_eval
#print axioms mul_f32x2_lanes
#print axioms groupedDraw_unsignedI64_pinned
#print axioms unsignedI64_eval
#print axioms safeSlot_eval
#print axioms groupedCutoff_pinned
#print axioms groupedMid3_eval
#print axioms groupedJoin_eval
#print axioms grouped_twoLevel_refines
#print axioms grouped_ordinary_positive_weight
#print axioms groupMass_nonwrap_bridge
#print axioms nonvacuity_witness

end Triton.DrawGrouped
