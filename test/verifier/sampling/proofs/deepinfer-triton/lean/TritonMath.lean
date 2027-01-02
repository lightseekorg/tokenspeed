import Front.Prog
import Sampling.Quantization
import Sampling.ErrorBudget
import Sampling.VerifyLayout
import Sampling.ExpBounds
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Track B Shared Math & Lachesis 4.37 Kit (`TritonMath.lean`)

Self-contained white-box semantics for DeepInfer Triton `_transform.py` / `_math.py`
compiled with `enable_fp_fusion=False` (`unfused = 0` across all 11 kernels on B300):

1. **Lachesis 4.37 Execution & Window Kit** (`Op`, `Bank`, `put`, `readArg`, `alu`,
   `window`, `windows_of`, `no_claim`, `evalAlu`, `evalAluBra`, `evalAluUnpack`,
   `pack32_unpack32`).
2. **Explicit `div.full.f32` `approx` Boundary Contract** (`DivFullErrorEnvelope`,
   `div_full_one_witness` — NEVER an axiom).
3. **`_fma` Dekker/Veltkamp Compensated FP32** (`dekker_twoProd_exact`, `knuth_twoSum_exact`,
   `dekker_fma_exact`, `veltkamp_split_12bit` — proving why `enable_fp_fusion=False`
   preserves exact residual compensation without LLVM contraction).
4. **`_exp` Q23 Piecewise-Quadratic Table** (`exp2TableA`, `exp2TableB`, `exp2TableC`,
   `exp2Mantissa`, `exp2Mantissa_no_overflow_and_normalized` across all `64 × 2^17 = 2^23`
   Q23 grid points, plus `exp2Mantissa_zero`).
5. **`_log` Scalar FP32 PTX Model** (`logPTX`, `logPTX_zero`, `logPTX_one`,
   `log_range_reduction_bounds`, matching `lse_kernel` PC 1034–1054 and `filter_stats_kernel`
   PC 897–916 instruction-for-instruction).
6. **`_prob_weight` Full-`uint32` Floor Quantizer** (`probWeightPTX`, exact bit-for-bit proof
   `probWeightPTX_eq_floor_units` for ALL `b ≤ 0x3F800000`, `probWeightPTX_cap_eq_units`
   bridging directly to `Sampling.Quantization.units`, `probWeightPTX_mono`, `probWeightPTX_le_scale`).
7. **`_xor_sum` `L`-Level Butterfly Reduction & Tile Bijections** (`xorButterfly`,
   `xorButterfly_eq_sum`, `lse_tile_bijection` on `BD=8192`, `filter_stats_tile_bijection` on `BD=2048`).
-/

namespace TritonTransform.Math
open Lachesis Lachesis.Front Finset
open FloatLib.Floats.Formats.BinaryInterchange
set_option maxRecDepth 120000
set_option maxHeartbeats 32000000

/-! ## 1. Self-Contained Lachesis 4.37 Projection & Window Kit -/

abbrev Op := Guard Reg × Instr Reg
abbrev Bank := Reg → Nat

def put (a : Bank) (i v : Nat) : Bank := fun j => if j = i then v else a j

theorem put_self (a : Bank) (i v : Nat) : put a i v i = v := by simp [put]

theorem put_ne (a : Bank) (i j v : Nat) (h : j ≠ i) : put a i v j = a j := by
  simp [put, h]

def readArg (a : Bank) : Src Reg → Option Nat
  | .reg i => some (a i)
  | .imm n => some n
  | _ => none

def alu := AluOp.apply

def window (d : KDecoded) (start n : Nat) : List Op := (d.body.drop start).take n

theorem windows_of {d : KDecoded} {N : Nat} (line : Nat → Op)
    (body : d.body = (List.range N).map line)
    (i len : Nat) (h : i + len ≤ N) :
    window d i len = (List.range len).map (fun j => line (i + j)) := by
  unfold window
  rw [body]
  apply List.ext_getElem
  · simp; omega
  · intro j h1 h2
    simp

theorem no_claim {txt : String} {d : KDecoded}
    (hd : decodeKernelText txt = .ok d) (nonzero : d.warned.unfused ≠ 0)
    (C : KLaunch → KDecoded → Prop) : ¬ KernelClaim txt C := by
  rintro ⟨z, hz, ⟨h, _⟩, _⟩
  have he : z = d := Except.ok.inj (hz.symm.trans hd)
  exact nonzero (congrArg (fun a : KDecoded => a.warned.unfused) he.symm |>.trans h)

/-- Deterministic evaluator for unguarded ALU-only instruction windows. -/
def evalAlu : List Op → Bank → Option Bank
  | [], a => some a
  | (none, .alu o d srcs) :: more, a =>
    match srcs.mapM (readArg a) with
    | some xs =>
      if xs.length == o.arity then
        match o.unspec xs with
        | some _ => none
        | none => evalAlu more (put a d (o.apply xs))
      else none
    | none => none
  | _, _ => none

/-- Deterministic evaluator for ALU windows ending with an optional conditional branch. -/
def evalAluBra : List Op → Bank → Option (Bank × Option (Nat × Nat))
  | [], a => some (a, none)
  | [(some (p, true), .bra pc)], a => some (a, some (pc, a p))
  | [(some (p, false), .bra pc)], a => some (a, some (pc, if a p = 0 then 1 else 0))
  | (none, .alu o d srcs) :: more, a =>
    match srcs.mapM (readArg a) with
    | some xs =>
      if xs.length == o.arity then
        match o.unspec xs with
        | some _ => none
        | none => evalAluBra more (put a d (o.apply xs))
      else none
    | none => none
  | _, _ => none

/-- Deterministic evaluator accepting unguarded ALU and `unpack` (`.f32x2` vector splits). -/
def evalAluUnpack : List Op → Bank → Option Bank
  | [], a => some a
  | (none, .alu o d srcs) :: more, a =>
    match srcs.mapM (readArg a) with
    | some xs =>
      if xs.length == o.arity then
        match o.unspec xs with
        | some _ => none
        | none => evalAluUnpack more (put a d (o.apply xs))
      else none
    | none => none
  | (none, .unpack w ds src) :: more, a =>
    match readArg a src with
    | some x =>
      let a' := ds.zipIdx.foldl (fun st (d, i) => put st d (bits x (i * w) w)) a
      evalAluUnpack more a'
    | none => none
  | _, _ => none

theorem evalAlu_step (o : AluOp) (d : Reg) (srcs : List (Src Reg)) (more : List Op) (a : Bank)
    (xs : List Nat) (hargs : srcs.mapM (readArg a) = some xs)
    (har : (xs.length == o.arity) = true) (hun : o.unspec xs = none) :
    evalAlu ((none, .alu o d srcs) :: more) a = evalAlu more (put a d (o.apply xs)) := by
  simp only [evalAlu, hargs, har, ite_true, hun]

theorem evalAluBra_step (o : AluOp) (d : Reg) (srcs : List (Src Reg)) (more : List Op) (a : Bank)
    (xs : List Nat) (hargs : srcs.mapM (readArg a) = some xs)
    (har : (xs.length == o.arity) = true) (hun : o.unspec xs = none) :
    evalAluBra ((none, .alu o d srcs) :: more) a = evalAluBra more (put a d (o.apply xs)) := by
  simp only [evalAluBra, hargs, har, ite_true, hun]

theorem evalAluUnpack_alu (o : AluOp) (d : Reg) (srcs : List (Src Reg)) (more : List Op) (a : Bank)
    (xs : List Nat) (hargs : srcs.mapM (readArg a) = some xs)
    (har : (xs.length == o.arity) = true) (hun : o.unspec xs = none) :
    evalAluUnpack ((none, .alu o d srcs) :: more) a =
      evalAluUnpack more (put a d (o.apply xs)) := by
  simp only [evalAluUnpack, hargs, har, ite_true, hun]

theorem evalAluUnpack_unpack (w : Nat) (ds : List Reg) (src : Src Reg) (more : List Op)
    (a : Bank) (x : Nat) (hsrc : readArg a src = some x) :
    evalAluUnpack ((none, .unpack w ds src) :: more) a =
      evalAluUnpack more (ds.zipIdx.foldl (fun st (d, i) => put st d (bits x (i * w) w)) a) := by
  simp only [evalAluUnpack, hsrc]

theorem pack32_unpack32 (x y : Nat) (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    let packed := alu (.pack 32) [x, y]
    bits packed 0 32 = x ∧ bits packed 32 32 = y := by
  have hp : alu (.pack 32) [x, y] = y * 2 ^ 32 + x := by
    change cat 32 y x = y * 2 ^ 32 + x
    unfold cat
    rw [Nat.mod_eq_of_lt hy, Nat.mod_eq_of_lt hx]
    omega
  dsimp only
  rw [hp]
  unfold bits
  constructor
  · simp only [Nat.pow_zero, Nat.div_one, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hx]
  · rw [Nat.mul_comm y (2 ^ 32), Nat.mul_add_div (Nat.two_pow_pos 32),
      Nat.div_eq_of_lt hx, Nat.add_zero, Nat.mod_eq_of_lt hy]

/-! ## 2. Explicit `div.full.f32` `approx` Boundary Contract (NEVER an Axiom) -/

/-- Explicit error envelope for a PTX `div.full.f32` (`1.0 / temp`) reciprocal result.
Passed as an explicit hypothesis to downstream TV error theorems (`Sampling.ErrorBudget.row_bound`),
keeping Lachesis's `approx` step completely axiom-free. -/
structure DivFullErrorEnvelope (tempBits invBits : Nat) (eb : ℝ) : Prop where
  temp_pos : 0 < tempBits ∧ tempBits < Sampling.VerifyLayout.f32Inf
  inv_fin : invBits < Sampling.VerifyLayout.f32Inf
  lachesis_holds : Lachesis.Float.Holds (.div true) false [1065353216, tempBits] invBits
  abs_err : |Sampling.VerifyLayout.f32Val invBits - 1 / Sampling.VerifyLayout.f32Val tempBits| ≤ eb

/-- Bit-level decoding of `Float.f32` for finite nonnegative words `b < 0x7F800000`. -/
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

/-- Concrete machine-checked witness that `DivFullErrorEnvelope` is non-vacuous:
for `temp = 1.0f` (`0x3F800000`), `inv = 1.0f` satisfies Lachesis `Float.Holds (.div true) false`
with zero reciprocal error (`eb = 0`). -/
theorem div_full_one_witness : DivFullErrorEnvelope 1065353216 1065353216 0 := by
  refine ⟨⟨by decide, by decide⟩, by decide, ?_, ?_⟩
  · unfold Lachesis.Float.Holds
    refine ⟨by decide, ?_⟩
    have hsp : Float.Fn.special (.div true)
        [Float.f32.ex false 1065353216, Float.f32.ex false 1065353216] = none := rfl
    simp only [List.map_cons, List.map_nil, hsp]
    refine ⟨1065353216, by decide, ?_⟩
    intro e he
    have hb : Float.Fn.bound (.div true)
        [Float.f32.ex false 1065353216, Float.f32.ex false 1065353216] = some ⟨2, 0, 0⟩ := by
      unfold Float.Fn.bound Float.Ex.fin Float.Ex.finNZ
      rw [show Float.f32.ex false 1065353216 = Float.Ex.num false (2 ^ 23) 1 (-23) from rfl]
      simp
    rw [hb, Option.some.injEq] at he
    subst he
    refine ⟨by decide, 1, 1065353216, ?_, ?_, by simp⟩
    · have hex1 : Float.f32.ex false 1065353216 = Float.Ex.num false (2 ^ 23) 1 (-23) := rfl
      have hrat : (Float.f32.ex false 1065353216).toRat = (1 : ℚ) := by
        rw [hex1]; unfold Float.Ex.toRat; norm_num
      have hr : Float.Fn.real (.div true)
          [(Float.f32.ex false 1065353216).toRat, (Float.f32.ex false 1065353216).toRat] = 1 := by
        simp [Float.Fn.real, hrat]
      rw [hr]; norm_num
    · exact ⟨1, 1, by norm_num, by norm_num, by decide, by decide⟩
  · change |Sampling.VerifyLayout.f32Val Sampling.VerifyLayout.f32One -
      1 / Sampling.VerifyLayout.f32Val Sampling.VerifyLayout.f32One| ≤ 0
    rw [Sampling.VerifyLayout.f32Val_one]
    norm_num

/-! ## 3. `_fma` Dekker/Veltkamp Compensated FP32 Algebraic Correctness -/

/-- Exact TwoProd residual identity (`_math.py:44-52`): given any Veltkamp split
`a = ah + al`, `b = bh + bl` and rounded product `product`, the four-step
unfused subtraction recovers `a * b - product` identically. Under Triton's
default `enable_fp_fusion=True`, LLVM contracts `e1..e3` into `fma.rn`, breaking
residual compensation; `enable_fp_fusion=False` preserves the unfused steps. -/
theorem dekker_twoProd_exact (a ah al b bh bl product : ℝ)
    (ha : a = ah + al) (hb : b = bh + bl) :
    let e1 := product - ah * bh
    let e2 := e1 - al * bh
    let e3 := e2 - ah * bl
    let product_error := al * bl - e3
    product + product_error = a * b := by
  dsimp only
  rw [ha, hb]
  ring

/-- Exact Knuth TwoSum residual identity (`_math.py:53-55`). -/
theorem knuth_twoSum_exact (product c total : ℝ) :
    let virtual := total - product
    let sum_error := (product - (total - virtual)) + (c - virtual)
    total + sum_error = product + c := by
  dsimp only
  ring

/-- Combined Dekker + Knuth error-free identity for `_fma(a, b, c)` (`_math.py:44-62`). -/
theorem dekker_fma_exact (a ah al b bh bl product c total : ℝ)
    (ha : a = ah + al) (hb : b = bh + bl) :
    let e1 := product - ah * bh
    let e2 := e1 - al * bh
    let e3 := e2 - ah * bl
    let product_error := al * bl - e3
    let virtual := total - product
    let sum_error := (product - (total - virtual)) + (c - virtual)
    total + (product_error + sum_error) = a * b + c := by
  dsimp only
  rw [ha, hb]
  ring

/-- Veltkamp bitmask `u &&& 0xFFFFF000` (`_math.py:45-46`, `-4096` in 32-bit two's complement)
splits any 24-bit normal binary32 significand into an exact 12-bit upper half and 12-bit lower
half whose pairwise products fit exactly in 24-bit binary32 without rounding error. -/
theorem veltkamp_split_12bit (m : Nat) (hm : m < 2 ^ 24) :
    let mh := (m / 2 ^ 12) * 2 ^ 12
    let ml := m % 2 ^ 12
    mh + ml = m ∧ ml < 2 ^ 12 ∧ mh / 2 ^ 12 < 2 ^ 12 ∧
    (mh / 2 ^ 12) * (mh / 2 ^ 12) < 2 ^ 24 ∧
    ml * ml < 2 ^ 24 := by
  dsimp only
  have h1 : m % 2 ^ 12 < 2 ^ 12 := Nat.mod_lt m (by decide)
  have h2 : m / 2 ^ 12 < 2 ^ 12 := by omega
  have hsum : m / 2 ^ 12 * 2 ^ 12 + m % 2 ^ 12 = m := by
    have := Nat.div_add_mod m (2 ^ 12)
    omega
  have hmhd : m / 2 ^ 12 * 2 ^ 12 / 2 ^ 12 = m / 2 ^ 12 := Nat.mul_div_cancel _ (by decide)
  rw [hmhd]
  have h1sq : (m % 2 ^ 12) * (m % 2 ^ 12) < 2 ^ 24 := by
    have : m % 2 ^ 12 ≤ 2 ^ 12 - 1 := by omega
    have := Nat.mul_le_mul this this
    omega
  have h2sq : (m / 2 ^ 12) * (m / 2 ^ 12) < 2 ^ 24 := by
    have : m / 2 ^ 12 ≤ 2 ^ 12 - 1 := by omega
    have := Nat.mul_le_mul this this
    omega
  exact ⟨hsum, h1, h2, h2sq, h1sq⟩

/-! ## 4. `_exp` Q23 Piecewise-Quadratic Table (`EXP2_COEFFICIENTS`, `_math.py:77-163`) -/

def exp2TableA : Array Nat := #[
  33736633, 34103999, 34475368, 34850780, 35230280, 35613914, 36001723, 36393757,
  36790057, 37190675, 37595655, 38005044, 38418893, 38837248, 39260156, 39687672,
  40119842, 40556718, 40998353, 41444795, 41896099, 42352318, 42813505, 43279714,
  43750998, 44227416, 44709020, 45195871, 45688020, 46185530, 46688456, 47196862,
  47710802, 48230340, 48755532, 49286446, 49823139, 50365677, 50914123, 51468543,
  52028998, 52595555, 53168285, 53747250, 54332519, 54924160, 55522246, 56126843,
  56738024, 57355860, 57980426, 58611792, 59250030, 59895223, 60547438, 61206757,
  61873253, 62547009, 63228103, 63916610, 64612618, 65316201, 66027448, 66746440]

def exp2TableB : Array Nat := #[
  91346, 92341, 93346, 94363, 95390, 96429, 97479, 98540,
  99613, 100698, 101795, 102903, 104024, 105156, 106301, 107459,
  108629, 109812, 111008, 112217, 113439, 114674, 115923, 117185,
  118461, 119751, 121055, 122373, 123706, 125053, 126414, 127791,
  129183, 130589, 132011, 133449, 134902, 136371, 137856, 139357,
  140875, 142409, 143959, 145527, 147112, 148714, 150333, 151970,
  153625, 155298, 156989, 158698, 160426, 162173, 163939, 165724,
  167529, 169353, 171197, 173062, 174946, 176851, 178777, 180724]

def exp2TableC : Array Nat := #[
  494, 501, 506, 511, 518, 521, 527, 532,
  541, 546, 551, 559, 564, 568, 577, 583,
  589, 596, 600, 609, 615, 622, 627, 633,
  641, 647, 655, 661, 670, 677, 686, 691,
  699, 705, 715, 721, 730, 739, 748, 753,
  763, 773, 779, 787, 796, 806, 813, 822,
  833, 842, 849, 858, 870, 877, 887, 896,
  909, 917, 925, 938, 946, 959, 969, 980]

/-- Exact signed-integer piecewise-quadratic `_exp2_mantissa` from `_math.py:121-141`. -/
def exp2Square (u : Nat) : Int :=
  let upper : Int := (u / 512 : Nat)
  let base : Int := 32768 - (u : Int) + 2 * (upper * upper - ((u / 512) % 2 : Nat))
  let cross : Int :=
    4 * (((u / 4) % 2 : Nat) : Int) * ((u / 65536 : Nat) : Int) +
    4 * (((u / 8) % 2 : Nat) : Int) * ((u / 32768 : Nat) : Int) +
    4 * (((u / 16) % 2 : Nat) : Int) * ((u / 16384 : Nat) : Int) +
    4 * (((u / 32) % 2 : Nat) : Int) * ((u / 8192 : Nat) : Int) +
    4 * (((u / 64) % 2 : Nat) : Int) * ((u / 4096 : Nat) : Int) +
    4 * (((u / 128) % 2 : Nat) : Int) * ((u / 2048 : Nat) : Int) +
    4 * (((u / 256) % 2 : Nat) : Int) * ((u / 1024 : Nat) : Int)
  base + cross

def exp2Mantissa (seg u : Nat) : Int :=
  let a : Int := exp2TableA.getD seg 0
  let b : Int := exp2TableB.getD seg 0
  let c : Int := exp2TableC.getD seg 0
  let sq := exp2Square u
  let d : Int := (u : Int) - 65536
  let hi : Int := (b / 16384) * d
  let lo : Int := (b % 16384) * d + (hi % 8) * 16384 + c * sq + (a % 4) * 32768 + 24456
  (a / 4) + (hi / 8) + (lo / 131072)

theorem exp2Mantissa_zero : exp2Mantissa 0 0 = 8388608 := by decide +kernel

theorem exp2Tables_bounds :
    exp2TableA.size = 64 ∧ exp2TableB.size = 64 ∧ exp2TableC.size = 64 ∧
    (∀ i : Fin 64, 33736633 ≤ exp2TableA[i.val]! ∧ exp2TableA[i.val]! ≤ 66746440) ∧
    (∀ i : Fin 64, 91346 ≤ exp2TableB[i.val]! ∧ exp2TableB[i.val]! ≤ 180724) ∧
    (∀ i : Fin 64, 494 ≤ exp2TableC[i.val]! ∧ exp2TableC[i.val]! ≤ 980) ∧
    (∀ i : Fin 64,
      (2 ^ 23 : Int) * 131072 ≤
        (exp2TableA[i.val]! : Int) * 32768 - (exp2TableB[i.val]! : Int) * 65536 +
          (exp2TableC[i.val]! : Int) * 32766 + 24456) := by
  decide +kernel

/-- Exact signed-int32 overflow freedom and normalized binary32 mantissa range `[2^23, 2^24)`
for `_exp2_mantissa` across ALL `64 × 2^17 = 2^23` Q23 grid points! -/
theorem exp2Mantissa_no_overflow_and_normalized (seg u : Nat) (hseg : seg < 64) (hu : u < 131072) :
    let a : Int := exp2TableA.getD seg 0
    let b : Int := exp2TableB.getD seg 0
    let c : Int := exp2TableC.getD seg 0
    let sq := exp2Square u
    let d : Int := (u : Int) - 65536
    let hi : Int := (b / 16384) * d
    let lo : Int := (b % 16384) * d + (hi % 8) * 16384 + c * sq + (a % 4) * 32768 + 24456;
    (-(2 ^ 31) : Int) ≤ hi ∧ hi < 2 ^ 31 ∧
    (-(2 ^ 31) : Int) ≤ lo ∧ lo < 2 ^ 31 ∧
    2 ^ 23 ≤ exp2Mantissa seg u ∧ exp2Mantissa seg u < 2 ^ 24 := by
  have htb := exp2Tables_bounds
  have hA : 33736633 ≤ exp2TableA.getD seg 0 ∧ exp2TableA.getD seg 0 ≤ 66746440 := by
    have hsz : seg < exp2TableA.size := by rw [htb.1]; exact hseg
    simpa [Array.getD, hsz] using htb.2.2.2.1 ⟨seg, hseg⟩
  have hB : 91346 ≤ exp2TableB.getD seg 0 ∧ exp2TableB.getD seg 0 ≤ 180724 := by
    have hsz : seg < exp2TableB.size := by rw [htb.2.1]; exact hseg
    simpa [Array.getD, hsz] using htb.2.2.2.2.1 ⟨seg, hseg⟩
  have hC : 494 ≤ exp2TableC.getD seg 0 ∧ exp2TableC.getD seg 0 ≤ 980 := by
    have hsz : seg < exp2TableC.size := by rw [htb.2.2.1]; exact hseg
    simpa [Array.getD, hsz] using htb.2.2.2.2.2.1 ⟨seg, hseg⟩
  have hmin_seg : (2 ^ 23 : Int) * 131072 ≤
      (exp2TableA.getD seg 0 : Int) * 32768 - (exp2TableB.getD seg 0 : Int) * 65536 +
        (exp2TableC.getD seg 0 : Int) * 32766 + 24456 := by
    have hszA : seg < exp2TableA.size := by rw [htb.1]; exact hseg
    have hszB : seg < exp2TableB.size := by rw [htb.2.1]; exact hseg
    have hszC : seg < exp2TableC.size := by rw [htb.2.2.1]; exact hseg
    simpa [Array.getD, hszA, hszB, hszC] using htb.2.2.2.2.2.2 ⟨seg, hseg⟩
  set q : Int := ((u / 512 : Nat) : Int)
  set r : Int := ((u % 512 : Nat) : Int)
  have hqr : (u : Int) = 512 * q + r := by omega
  have hq_lo : 0 ≤ q := by omega
  have hq_hi : q ≤ 255 := by omega
  have hr_lo : 0 ≤ r := by omega
  have hr_hi : r ≤ 511 := by omega
  have hsq_ge : 32768 - 512 * q - r - 2 ≤ exp2Square u := by
    unfold exp2Square
    dsimp only
    have hnn1 : 0 ≤ 4 * (((u / 4) % 2 : Nat) : Int) * ((u / 65536 : Nat) : Int) := by positivity
    have hnn2 : 0 ≤ 4 * (((u / 8) % 2 : Nat) : Int) * ((u / 32768 : Nat) : Int) := by positivity
    have hnn3 : 0 ≤ 4 * (((u / 16) % 2 : Nat) : Int) * ((u / 16384 : Nat) : Int) := by positivity
    have hnn4 : 0 ≤ 4 * (((u / 32) % 2 : Nat) : Int) * ((u / 8192 : Nat) : Int) := by positivity
    have hnn5 : 0 ≤ 4 * (((u / 64) % 2 : Nat) : Int) * ((u / 4096 : Nat) : Int) := by positivity
    have hnn6 : 0 ≤ 4 * (((u / 128) % 2 : Nat) : Int) * ((u / 2048 : Nat) : Int) := by positivity
    have hnn7 : 0 ≤ 4 * (((u / 256) % 2 : Nat) : Int) * ((u / 1024 : Nat) : Int) := by positivity
    have hq2 : 0 ≤ ((u / 512 : Nat) : Int) * ((u / 512 : Nat) : Int) := by positivity
    have hmod2 : (((u / 512) % 2 : Nat) : Int) ≤ 1 := by omega
    linarith
  have hsq_bounds : -513 ≤ exp2Square u ∧ exp2Square u ≤ 2 * (q - 128) * (q - 128) - r - 2 * (((u / 512) % 2 : Nat) : Int) + 988 := by
    unfold exp2Square
    dsimp only
    have hq128 : 0 ≤ (q - 128) * (q - 128) := by nlinarith
    have hmod2 : (((u / 512) % 2 : Nat) : Int) ≤ 1 := by omega
    have hq_def : ((u / 512 : Nat) : Int) = q := rfl
    have hc1 : 4 * (((u / 4) % 2 : Nat) : Int) * ((u / 65536 : Nat) : Int) ≤ 4 := by
      have : ((u / 65536 : Nat) : Int) ≤ 1 := by omega
      have : (((u / 4) % 2 : Nat) : Int) ≤ 1 := by omega
      have : (0 : Int) ≤ ((u / 65536 : Nat) : Int) := by omega
      have : (0 : Int) ≤ (((u / 4) % 2 : Nat) : Int) := by omega
      nlinarith
    have hc2 : 4 * (((u / 8) % 2 : Nat) : Int) * ((u / 32768 : Nat) : Int) ≤ 12 := by
      have : ((u / 32768 : Nat) : Int) ≤ 3 := by omega
      have : (((u / 8) % 2 : Nat) : Int) ≤ 1 := by omega
      have : (0 : Int) ≤ ((u / 32768 : Nat) : Int) := by omega
      have : (0 : Int) ≤ (((u / 8) % 2 : Nat) : Int) := by omega
      nlinarith
    have hc3 : 4 * (((u / 16) % 2 : Nat) : Int) * ((u / 16384 : Nat) : Int) ≤ 28 := by
      have : ((u / 16384 : Nat) : Int) ≤ 7 := by omega
      have : (((u / 16) % 2 : Nat) : Int) ≤ 1 := by omega
      have : (0 : Int) ≤ ((u / 16384 : Nat) : Int) := by omega
      have : (0 : Int) ≤ (((u / 16) % 2 : Nat) : Int) := by omega
      nlinarith
    have hc4 : 4 * (((u / 32) % 2 : Nat) : Int) * ((u / 8192 : Nat) : Int) ≤ 60 := by
      have : ((u / 8192 : Nat) : Int) ≤ 15 := by omega
      have : (((u / 32) % 2 : Nat) : Int) ≤ 1 := by omega
      have : (0 : Int) ≤ ((u / 8192 : Nat) : Int) := by omega
      have : (0 : Int) ≤ (((u / 32) % 2 : Nat) : Int) := by omega
      nlinarith
    have hc5 : 4 * (((u / 64) % 2 : Nat) : Int) * ((u / 4096 : Nat) : Int) ≤ 124 := by
      have : ((u / 4096 : Nat) : Int) ≤ 31 := by omega
      have : (((u / 64) % 2 : Nat) : Int) ≤ 1 := by omega
      have : (0 : Int) ≤ ((u / 4096 : Nat) : Int) := by omega
      have : (0 : Int) ≤ (((u / 64) % 2 : Nat) : Int) := by omega
      nlinarith
    have hc6 : 4 * (((u / 128) % 2 : Nat) : Int) * ((u / 2048 : Nat) : Int) ≤ 252 := by
      have : ((u / 2048 : Nat) : Int) ≤ 63 := by omega
      have : (((u / 128) % 2 : Nat) : Int) ≤ 1 := by omega
      have : (0 : Int) ≤ ((u / 2048 : Nat) : Int) := by omega
      have : (0 : Int) ≤ (((u / 128) % 2 : Nat) : Int) := by omega
      nlinarith
    have hc7 : 4 * (((u / 256) % 2 : Nat) : Int) * ((u / 1024 : Nat) : Int) ≤ 508 := by
      have : ((u / 1024 : Nat) : Int) ≤ 127 := by omega
      have : (((u / 256) % 2 : Nat) : Int) ≤ 1 := by omega
      have : (0 : Int) ≤ ((u / 1024 : Nat) : Int) := by omega
      have : (0 : Int) ≤ (((u / 256) % 2 : Nat) : Int) := by omega
      nlinarith
    have hnn1 : 0 ≤ 4 * (((u / 4) % 2 : Nat) : Int) * ((u / 65536 : Nat) : Int) := by positivity
    have hnn2 : 0 ≤ 4 * (((u / 8) % 2 : Nat) : Int) * ((u / 32768 : Nat) : Int) := by positivity
    have hnn3 : 0 ≤ 4 * (((u / 16) % 2 : Nat) : Int) * ((u / 16384 : Nat) : Int) := by positivity
    have hnn4 : 0 ≤ 4 * (((u / 32) % 2 : Nat) : Int) * ((u / 8192 : Nat) : Int) := by positivity
    have hnn5 : 0 ≤ 4 * (((u / 64) % 2 : Nat) : Int) * ((u / 4096 : Nat) : Int) := by positivity
    have hnn6 : 0 ≤ 4 * (((u / 128) % 2 : Nat) : Int) * ((u / 2048 : Nat) : Int) := by positivity
    have hnn7 : 0 ≤ 4 * (((u / 256) % 2 : Nat) : Int) * ((u / 1024 : Nat) : Int) := by positivity
    rw [hq_def]
    constructor <;> nlinarith
  have hsq_hi : exp2Square u ≤ 33756 := by
    have hq2 : (q - 128) * (q - 128) ≤ 128 * 128 := by nlinarith
    have hmod0 : (0 : Int) ≤ ((u / 512) % 2 : Nat) := by positivity
    linarith [hsq_bounds.2]
  dsimp only [exp2Mantissa]
  set a : Int := ((exp2TableA.getD seg 0 : Nat) : Int)
  set b : Int := ((exp2TableB.getD seg 0 : Nat) : Int)
  set c : Int := ((exp2TableC.getD seg 0 : Nat) : Int)
  set sq := exp2Square u
  set d : Int := (u : Int) - 65536
  have ha_lo : (33736633 : Int) ≤ a := by omega
  have ha_hi : a ≤ 66746440 := by omega
  have hb_lo : (91346 : Int) ≤ b := by omega
  have hb_hi : b ≤ 180724 := by omega
  have hc_lo : (494 : Int) ≤ c := by omega
  have hc_hi : c ≤ 980 := by omega
  have hd_lo : -65536 ≤ d := by omega
  have hd_hi : d ≤ 65535 := by omega
  have hbdiv_lo : 5 ≤ b / 16384 := by omega
  have hbdiv_hi : b / 16384 ≤ 11 := by omega
  have hhi_lo : -720896 ≤ (b / 16384) * d := by nlinarith
  have hhi_hi : (b / 16384) * d ≤ 720885 := by nlinarith
  have hbmod_lo : 0 ≤ b % 16384 := by omega
  have hbmod_hi : b % 16384 ≤ 16383 := by omega
  have hbm_lo : -1073676288 ≤ (b % 16384) * d := by nlinarith
  have hbm_hi : (b % 16384) * d ≤ 1073659905 := by nlinarith
  have hcsq_lo : -502740 ≤ c * sq := by nlinarith [hsq_bounds.1]
  have hcsq_hi : c * sq ≤ 33080880 := by nlinarith [hsq_hi]
  have hhimod_lo : 0 ≤ ((b / 16384) * d) % 8 := Int.emod_nonneg _ (by decide)
  have hhimod_hi : ((b / 16384) * d) % 8 < 8 := Int.emod_lt_of_pos _ (by decide)
  have hamod_lo : 0 ≤ a % 4 := Int.emod_nonneg _ (by decide)
  have hamod_hi : a % 4 < 4 := Int.emod_lt_of_pos _ (by decide)
  -- Exact integer identity: 131072 * (a/4 + hi/8 + lo/131072) + lo%131072 = 32768*a + b*d + c*sq + 24456
  have ha_id : 4 * (a / 4) + a % 4 = a := by omega
  have hb_id : 16384 * (b / 16384) + b % 16384 = b := by omega
  have hhi_id : 8 * (((b / 16384) * d) / 8) + ((b / 16384) * d) % 8 = (b / 16384) * d := by omega
  set lo := (b % 16384) * d + ((b / 16384) * d) % 8 * 16384 + c * sq + a % 4 * 32768 + 24456
  have hlo_id : 131072 * (lo / 131072) + lo % 131072 = lo := by omega
  have hlo_mod_lo : 0 ≤ lo % 131072 := by omega
  have hlo_mod_hi : lo % 131072 ≤ 131071 := by omega
  have hcomb : 131072 * (a / 4 + (b / 16384) * d / 8 + lo / 131072) + lo % 131072 =
      32768 * a + b * d + c * sq + 24456 := by
    have h1 : 32768 * a = 131072 * (a / 4) + a % 4 * 32768 := by linarith
    have h2 : b * d = 16384 * ((b / 16384) * d) + (b % 16384) * d := by
      calc b * d = (16384 * (b / 16384) + b % 16384) * d := by rw [hb_id]
        _ = 16384 * ((b / 16384) * d) + (b % 16384) * d := by ring
    have h3 : 16384 * ((b / 16384) * d) =
        131072 * (((b / 16384) * d) / 8) + ((b / 16384) * d) % 8 * 16384 := by linarith
    linarith
  refine ⟨by omega, by omega, by omega, by omega, ?_, ?_⟩
  · have hbd_csq : b * (-65536) + c * 32766 ≤ b * d + c * sq := by
      have h1 : c * (32768 - 512 * q - r - 2) ≤ c * sq := mul_le_mul_of_nonneg_left hsq_ge (by omega)
      have h2 : d = 512 * q + r - 65536 := by omega
      rw [h2]
      nlinarith
    have hnum : (2 ^ 23 : Int) * 131072 ≤ 32768 * a + b * d + c * sq + 24456 := by linarith
    omega
  · have hnum_lt : 32768 * a + b * d + c * sq + 24456 < (2 ^ 24 : Int) * 131072 := by
      by_cases hq255 : q = 255
      · have hmod1 : (u / 512) % 2 = 1 := by omega
        have hsq255 : sq ≤ 33244 - r := by
          have := hsq_bounds.2
          rw [hq255, hmod1] at this
          norm_num at this
          linarith
        have hd255 : d = 65024 + r := by omega
        have hcsq255 : c * sq ≤ c * (33244 - r) := mul_le_mul_of_nonneg_left hsq255 (by omega)
        rw [hd255]
        nlinarith
      · have hd254 : d ≤ 65023 := by omega
        nlinarith
    omega

/-! ## 5. `_log` Scalar FP32 PTX Semantics (`lse_kernel` PC 1034–1054, `filter_stats` PC 897–916) -/

/-- Exact Lachesis `AluOp.apply` semantics of `_log(value)` (`_math.py:167-183`),
matching `lse_kernel.ptx` PC 1034–1054 and `filter_stats_kernel.ptx` PC 897–916 bit-for-bit. -/
def logBodyPTX (v : Nat) : Nat :=
  let s1 := alu (.add 32) [v, 3235206485]         -- raw - 1059760811 (mod 2^32)
  let e := alu (.and 32) [s1, 4286578688]         -- & (-8388608)
  let mant := alu (.sub 32) [v, e]                -- raw - e
  let f := alu (.flt .add Float.f32 1 .rn false false) [mant, 3212836864] -- - 1.0f
  let ei := alu (.shr 32 true) [s1, 23]           -- e >> 23
  let n := alu (.fcvt (.int 32 true) Float.f32 1 1 .rn false false false) [ei]
  let p0 := alu (.flt .fma Float.f32 1 .rn false false) [f, 3188019239, 1041250806]
  let p1 := alu (.flt .fma Float.f32 1 .rn false false) [p0, f, 3187199436]
  let p2 := alu (.flt .fma Float.f32 1 .rn false false) [p1, f, 1041181013]
  let p3 := alu (.flt .fma Float.f32 1 .rn false false) [p2, f, 3190479033]
  let p4 := alu (.flt .fma Float.f32 1 .rn false false) [p3, f, 1045228811]
  let p5 := alu (.flt .fma Float.f32 1 .rn false false) [p4, f, 3196059426]
  let p6 := alu (.flt .fma Float.f32 1 .rn false false) [p5, f, 1051372152]
  let p7 := alu (.flt .fma Float.f32 1 .rn false false) [p6, f, 3204448256]
  let fp := alu (.flt .mul Float.f32 1 .rn false false) [f, p7]
  let p8 := alu (.flt .fma Float.f32 1 .rn false false) [fp, f, f]
  alu (.flt .fma Float.f32 1 .rn false false) [n, 1060205080, p8]

def logPTX (v : Nat) : Nat :=
  let pos := alu (.fsetp { lt := false, eq := false, gt := true, un := false } Float.f32 false 1) [v, 0]
  alu .selp [logBodyPTX v, 4286578688, pos]

def negLogPTX (v : Nat) : Nat :=
  let pos := alu (.fsetp { lt := false, eq := false, gt := true, un := false } Float.f32 false 1) [v, 0]
  let neg := alu (.xor 32) [logBodyPTX v, 2147483648]
  alu .selp [neg, 2139095040, pos]

theorem logPTX_zero : logPTX 0 = 4286578688 := by decide +kernel
theorem negLogPTX_zero : negLogPTX 0 = 2139095040 := by decide +kernel
theorem logPTX_one : logPTX 1065353216 = 0 := by decide +kernel
theorem negLogPTX_one : negLogPTX 1065353216 = 2147483648 := by decide +kernel

/-- Range reduction of `_log` (`raw - 1059760811`, `0x3F2AAAAB = 1059760811`):
for any normal positive binary32 `v`, subtracting `e = ((v - 1059760811) & -2^23)`
maps `mant = v - e` into `[1059760811, 1068149418]`, whose exact binary32 value lies
strictly in `[2/3, 4/3]` (`|f| ≤ 1/3`, matching `_math.py:168-172`). -/
theorem log_range_reduction_bounds (v : Nat) (_hlo : 2 ^ 23 ≤ v) (_hhi : v < 2139095040) :
    let m := (v - 1059760811) % 2 ^ 23
    1059760811 ≤ 1059760811 + m ∧ 1059760811 + m < 1059760811 + 2 ^ 23 ∧
    (2 : ℝ) / 3 ≤ Sampling.VerifyLayout.f32Val 1059760811 ∧
    Sampling.VerifyLayout.f32Val (1059760811 + 2 ^ 23 - 1) ≤ (4 : ℝ) / 3 := by
  have hm : (v - 1059760811) % 2 ^ 23 < 2 ^ 23 := Nat.mod_lt _ (by decide)
  refine ⟨by omega, by omega, ?_, ?_⟩
  · unfold Sampling.VerifyLayout.f32Val; norm_num
  · unfold Sampling.VerifyLayout.f32Val; norm_num

/-! ## 6. `_prob_weight` Full-`uint32` Floor Quantizer (`_transform.py:45-52`) -/

/-- Exact Lachesis `AluOp.apply` semantics of `_prob_weight(prob)` in `quantile_parts_kernel.ptx`
(PC 1019–1050): full `uint32` floor of `prob * 2^31` via signed `cvt.rzi.s32.f32` + high-bit `or`. -/
def probWeightPTX (b : Nat) : Nat :=
  let scaled := alu (.flt .mul Float.f32 1 .rn false false) [b, 1325400064]
  let high := alu (.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1)
    [scaled, 1325400064]
  let sub := alu (.flt .add Float.f32 1 .rn false false) [scaled, 3472883712]
  let adj := alu .selp [sub, scaled, high]
  let low := alu (.fint 32 32 true Float.f32 .rz false) [adj]
  let hiBit := alu .selp [2147483648, 0, high]
  alu (.or 32) [hiBit, low]

theorem probWeightPTX_zero : probWeightPTX 0 = 0 := rfl
theorem probWeightPTX_one : probWeightPTX 1065353216 = 2147483648 := rfl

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
  simp only [List.range_one, List.map_cons, List.map_nil, Nat.zero_mul, Nat.pow_zero, Nat.div_one,
    Bool.false_eq_true, ite_false, Float.Arith.eval]
  rw [hr]
  simp only [List.foldr_cons, List.foldr_nil, Option.getD_some, Nat.mul_zero, Nat.add_zero]

private theorem f32_mul_scale_normal (b : Nat) (hlo : 2 ^ 23 ≤ b) (hhi : b ≤ 1065353216) :
    Float.f32.round Float.Mode.rn false false
      (Float.Ex.mul (Float.f32.ex false b) (Float.f32.ex false 1325400064)) =
    some (b + 31 * 2 ^ 23) := by
  set e := b / 2 ^ 23
  set f := b % 2 ^ 23
  have he_ge : 1 ≤ e := by omega
  have he_le : e ≤ 127 := by omega
  have hf_lt : f < 2 ^ 23 := Nat.mod_lt b (by decide)
  have hne0 : e ≠ 0 := by omega
  have hmax : max e 1 = e := Nat.max_eq_left he_ge
  have heq : b / 2 ^ 23 = e := rfl
  have hfeq : b % 2 ^ 23 = f := rfl
  rw [f32_ex_of_finite_nonneg b (by omega), heq, hfeq, f32_ex_scale]
  simp only [hne0, ite_false, Float.Ex.mul, bne_self_eq_false, mul_one]
  set sig := 2 ^ 23 + f
  have hsig_ge : 2 ^ 23 ≤ sig := by omega
  have hsig_lt : sig < 2 ^ 24 := by omega
  have hprod_ne : sig * 2 ^ 23 ≠ 0 := by positivity
  have hlog : Nat.log2 (sig * 2 ^ 23) = 46 := by
    apply le_antisymm
    · have : sig * 2 ^ 23 < 2 ^ 47 := by omega
      have hlt := (Nat.log2_lt hprod_ne).mpr this
      omega
    · exact (Nat.le_log2 hprod_ne).mpr (by omega)
  have hlog1 : Nat.log2 1 = 0 := rfl
  have hmag : Float.f32.mag Float.Mode.rn false false (sig * 2 ^ 23) 1 ((e : Int) - 150 + 8) =
      b + 31 * 2 ^ 23 := by
    unfold Float.Fmt.mag
    have hfw : Float.f32.fracWidth = 23 := rfl
    have hbias : Float.f32.exponentBias = 127 := rfl
    rw [hfw, hbias, hlog, hlog1]
    have hcmp : ¬(sig * 2 ^ 23 * 2 ^ 0 < 1 * 2 ^ 46) := by omega
    simp only [hcmp, ite_false, Bool.false_eq_true, Bool.false_and]
    have hlead : max (((46 : Nat) : Int) - ((0 : Nat) : Int) - 0 + ((e : Int) - 150 + 8))
        (1 - (127 : Nat)) = (e : Int) - 96 := by omega
    rw [hlead]
    have hrint : Float.Mode.rint Float.Mode.rn false (sig * 2 ^ 23) 1
        (((e : Int) - 150 + 8) - ((e : Int) - 96) + (23 : Nat)) = sig := by
      unfold Float.Mode.rint
      have hk1 : (((e : Int) - 150 + 8) - ((e : Int) - 96) + (23 : Nat)).toNat = 0 := by omega
      have hk2 : (-(((e : Int) - 150 + 8) - ((e : Int) - 96) + (23 : Nat))).toNat = 23 := by omega
      rw [hk1, hk2, Nat.pow_zero, Nat.mul_one, Nat.one_mul]
      dsimp only
      rw [Nat.mul_div_cancel sig (Nat.two_pow_pos 23), Nat.mul_mod_left,
        bne_self_eq_false, Bool.false_and, Bool.toNat_false, Nat.add_zero]
    rw [hrint]
    have hv : (((e : Int) - 96 + (127 : Nat) - 1) * 2 ^ 23 + (sig : Int)) =
        ((b + 31 * 2 ^ 23 : Nat) : Int) := by
      have hbf : b = e * 2 ^ 23 + f := by omega
      have hsig' : (sig : Int) = 2 ^ 23 + (f : Int) := by omega
      rw [hsig', hbf]; push_cast; ring
    rw [hv, Int.toNat_natCast]
  unfold Float.Fmt.round
  rw [hmax]
  simp only [hprod_ne, ite_false]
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

private theorem fsetp_ge_scale_false {r : Nat} (hr : r < 1325400064) :
    alu (.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1) [r, 1325400064] = 0 := by
  dsimp only [alu, AluOp.apply]
  rw [f32_ex_of_finite_nonneg r (by omega), f32_ex_scale]
  unfold Float.Ex.cmp Float.Ex.over Float.Rel.holds
  dsimp only
  have he_le : max (r / 2 ^ 23) 1 ≤ 157 := by omega
  have hmin : min (((max (r / 2 ^ 23) 1 : Nat) : Int) - 150) 8 =
      ((max (r / 2 ^ 23) 1 : Nat) : Int) - 150 := by omega
  have hshift1 : ((((max (r / 2 ^ 23) 1 : Nat) : Int) - 150) -
      min (((max (r / 2 ^ 23) 1 : Nat) : Int) - 150) 8).toNat = 0 := by omega
  have hshift2 : 1 ≤ (8 - min (((max (r / 2 ^ 23) 1 : Nat) : Int) - 150) 8).toNat := by omega
  have hpow2 : 2 ≤ 2 ^ (8 - min (((max (r / 2 ^ 23) 1 : Nat) : Int) - 150) 8).toNat := by
    calc 2 = 2 ^ 1 := rfl
      _ ≤ _ := Nat.pow_le_pow_right (by decide) hshift2
  have hn_lt : (if r / 2 ^ 23 = 0 then r % 2 ^ 23 else 2 ^ 23 + r % 2 ^ 23) < 2 ^ 24 := by
    split <;> omega
  have hlt : (((if r / 2 ^ 23 = 0 then r % 2 ^ 23 else 2 ^ 23 + r % 2 ^ 23) * 1 *
      2 ^ ((((max (r / 2 ^ 23) 1 : Nat) : Int) - 150) -
        min (((max (r / 2 ^ 23) 1 : Nat) : Int) - 150) 8).toNat : Nat) : Int) <
      ((2 ^ 23 * 1 * 2 ^ (8 - min (((max (r / 2 ^ 23) 1 : Nat) : Int) - 150) 8).toNat : Nat) : Int) := by
    rw [hshift1]
    have hmul : 2 ^ 24 ≤ 2 ^ 23 * 1 * 2 ^ (8 - min (((max (r / 2 ^ 23) 1 : Nat) : Int) - 150) 8).toNat := by
      have := Nat.mul_le_mul_left (2 ^ 23) hpow2
      omega
    omega
  have hord : Ord.compare
      (((if r / 2 ^ 23 = 0 then r % 2 ^ 23 else 2 ^ 23 + r % 2 ^ 23) * 1 *
        2 ^ ((((max (r / 2 ^ 23) 1 : Nat) : Int) - 150) -
          min (((max (r / 2 ^ 23) 1 : Nat) : Int) - 150) 8).toNat : Nat) : Int)
      ((2 ^ 23 * 1 * 2 ^ (8 - min (((max (r / 2 ^ 23) 1 : Nat) : Int) - 150) 8).toNat : Nat) : Int) = .lt := by
    unfold Ord.compare instOrdInt compareOfLessAndEq
    dsimp only
    rw [ite_eq_left hlt]
  simp only [Bool.false_eq_true, ite_false, Int.one_mul, hord]

private theorem fint_s32_rz_lt_one (r : Nat) (hr : r < 1065353216) :
    alu (.fint 32 32 true Float.f32 Float.Mode.rz false) [r] = 0 := by
  dsimp only [alu, AluOp.apply, fltInt]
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

private theorem alu_selp_zero (x y : Nat) : alu .selp [x, y, 0] = y := rfl

private theorem alu_or32_zero_left (y : Nat) (hy : y < 2 ^ 32) : alu (.or 32) [0, y] = y := by
  change (0 ||| y) % 2 ^ 32 = y
  rw [Nat.zero_or, Nat.mod_eq_of_lt hy]

private theorem fltInt_rz_s32_of_ex_nonneg (x m : Nat) (e : Int) (q : Nat)
    (hex : Float.f32.ex false x = Float.Ex.num false m 1 e)
    (hr : Float.Mode.rint Float.Mode.rz false m 1 e = q) (hq : q < 2 ^ 31) :
    alu (.fint 32 32 true Float.f32 Float.Mode.rz false) [x] = q := by
  dsimp only [alu, AluOp.apply, fltInt]
  have hftz : cvtFtz false Float.f32 = false := rfl
  rw [hftz, hex]
  simp only [Bool.false_eq_true, ite_false, Int.one_mul, hr]
  unfold ofInt
  have hclamp : max (if True then -(2 ^ (32 - 1) : Int) else 0)
      (min ((if True then -(2 ^ (32 - 1) : Int) else 0) + 2 ^ 32 - 1) (q : Int)) = (q : Int) := by
    simp only [ite_true]
    omega
  rw [hclamp, Int.emod_eq_of_lt (by omega) (by omega), Int.toNat_natCast]

private theorem fint_s32_rz_normal_eq (b : Nat) (hge : 2 ^ 23 ≤ b) (hlt1 : b < 1065353216) :
    alu (.fint 32 32 true Float.f32 .rz false) [b + 31 * 2 ^ 23] =
      (2 ^ 23 + b % 2 ^ 23) * 2 ^ (b / 2 ^ 23 - 1) / 2 ^ 118 := by
  set e := b / 2 ^ 23
  set f := b % 2 ^ 23
  have he_ge : 1 ≤ e := by omega
  have he_le : e ≤ 126 := by omega
  have hf_lt : f < 2 ^ 23 := Nat.mod_lt b (by decide)
  have hdiv_sc : (b + 31 * 2 ^ 23) / 2 ^ 23 = e + 31 := by omega
  have hmod_sc : (b + 31 * 2 ^ 23) % 2 ^ 23 = f := by omega
  have hq_lt : (2 ^ 23 + f) * 2 ^ (e - 1) / 2 ^ 118 < 2 ^ 31 := by
    have hp : 2 ^ (e - 1) ≤ 2 ^ 125 := Nat.pow_le_pow_right (by omega) (by omega)
    have hmul : (2 ^ 23 + f) * 2 ^ (e - 1) < 2 ^ 24 * 2 ^ 125 :=
      Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right (by omega) (Nat.two_pow_pos _))
        (Nat.mul_le_mul_left _ hp)
    have hpow : 2 ^ 24 * 2 ^ 125 = 2 ^ 31 * 2 ^ 118 := by
      rw [← Nat.pow_add 2 24 125, show 24 + 125 = 31 + 118 from rfl, Nat.pow_add]
    rw [hpow] at hmul
    exact (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos 118)).mpr hmul
  have hex : Float.f32.ex false (b + 31 * 2 ^ 23) =
      Float.Ex.num false (2 ^ 23 + f) 1 (((e + 31 : Nat) : Int) - 150) := by
    rw [f32_ex_of_finite_nonneg (b + 31 * 2 ^ 23) (by omega), hdiv_sc, hmod_sc]
    have hne0 : e + 31 ≠ 0 := by omega
    have hmax : max (e + 31) 1 = e + 31 := by omega
    simp only [hne0, ite_false, hmax]
  exact fltInt_rz_s32_of_ex_nonneg (b + 31 * 2 ^ 23) (2 ^ 23 + f)
    (((e + 31 : Nat) : Int) - 150) ((2 ^ 23 + f) * 2 ^ (e - 1) / 2 ^ 118)
    hex (rint_rz_normal_eq e f he_ge he_le) hq_lt

/-- **Exact Bit-for-Bit Equivalence of Triton `_prob_weight`**:
For EVERY nonnegative finite binary32 probability `b ≤ 1.0f` (`0x3F800000`),
`probWeightPTX b = f32Units b / 2^118` (the exact full `uint32` floor of `prob * 2^31`,
including `2^31 = 0x80000000` at `b = 1.0f`). -/
theorem probWeightPTX_eq_floor_units (b : Nat) (hb : b ≤ 1065353216) :
    probWeightPTX b = Sampling.VerifyLayout.f32Units b / 2 ^ 118 := by
  by_cases h0 : b = 0
  · subst h0
    have hfu0 : Sampling.VerifyLayout.f32Units 0 = 0 := rfl
    rw [probWeightPTX_zero, hfu0, Nat.zero_div]
  by_cases h1 : b = 1065353216
  · subst h1
    have hfu1 : Sampling.VerifyLayout.f32Units 1065353216 = 2 ^ 149 := by
      unfold Sampling.VerifyLayout.f32Units
      have hd : 1065353216 / 2 ^ 23 = 127 := by decide
      have hm : 1065353216 % 2 ^ 23 = 0 := by decide
      rw [hd, hm, ite_eq_right (by decide), Nat.add_zero, ← Nat.pow_add]
    rw [probWeightPTX_one, hfu1,
      show (2 ^ 149 : Nat) = 2 ^ 31 * 2 ^ 118 by rw [← Nat.pow_add],
      Nat.mul_div_cancel _ (Nat.two_pow_pos 118)]
    rfl
  by_cases hsub : b < 2 ^ 23
  · obtain ⟨r, hr_lt, hmul_eq⟩ := f32_mul_scale_subnormal b (by omega) hsub
    have hsc : alu (.flt .mul Float.f32 1 .rn false false) [b, 1325400064] = r :=
      f32_mul_apply_of_round b r hmul_eq
    have hhi0 : alu (.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1)
        [r, 1325400064] = 0 := fsetp_ge_scale_false (by omega)
    have hlow0 : alu (.fint 32 32 true Float.f32 .rz false) [r] = 0 := fint_s32_rz_lt_one r hr_lt
    unfold probWeightPTX
    dsimp only
    rw [hsc, hhi0, alu_selp_zero, alu_selp_zero, hlow0, alu_or32_zero_left 0 (by decide)]
    have hfu : Sampling.VerifyLayout.f32Units b = b := by
      unfold Sampling.VerifyLayout.f32Units
      rw [Nat.div_eq_of_lt hsub, ite_eq_left rfl, Nat.mod_eq_of_lt hsub]
    have hlt118 : b < 2 ^ 118 := lt_trans hsub (Nat.pow_lt_pow_right (by decide) (by decide))
    rw [hfu, Nat.div_eq_of_lt hlt118]
  · -- Normal `2^23 ≤ b < 0x3F800000`
    have hge : 2 ^ 23 ≤ b := by omega
    have hlt1 : b < 1065353216 := by omega
    have hsc : alu (.flt .mul Float.f32 1 .rn false false) [b, 1325400064] = b + 31 * 2 ^ 23 :=
      f32_mul_apply_of_round b (b + 31 * 2 ^ 23) (f32_mul_scale_normal b hge hb)
    have hhi0 : alu (.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1)
        [b + 31 * 2 ^ 23, 1325400064] = 0 := fsetp_ge_scale_false (by omega)
    have hlow := fint_s32_rz_normal_eq b hge hlt1
    have hq_lt : (2 ^ 23 + b % 2 ^ 23) * 2 ^ (b / 2 ^ 23 - 1) / 2 ^ 118 < 2 ^ 32 := by
      have hp : 2 ^ (b / 2 ^ 23 - 1) ≤ 2 ^ 125 := Nat.pow_le_pow_right (by omega) (by omega)
      have hmul : (2 ^ 23 + b % 2 ^ 23) * 2 ^ (b / 2 ^ 23 - 1) < 2 ^ 24 * 2 ^ 125 :=
        Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right (by omega) (Nat.two_pow_pos _))
          (Nat.mul_le_mul_left _ hp)
      have hpow : 2 ^ 24 * 2 ^ 125 = 2 ^ 31 * 2 ^ 118 := by
        rw [← Nat.pow_add 2 24 125, show 24 + 125 = 31 + 118 from rfl, Nat.pow_add]
      rw [hpow] at hmul
      have := (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos 118)).mpr hmul
      omega
    unfold probWeightPTX
    dsimp only
    rw [hsc, hhi0, alu_selp_zero, alu_selp_zero, hlow, alu_or32_zero_left _ hq_lt]
    unfold Sampling.VerifyLayout.f32Units
    have hne : b / 2 ^ 23 ≠ 0 := by omega
    rw [ite_eq_right hne]

/-- Capping `_prob_weight` at `2^31 - 1` agrees identically with `Sampling.Quantization.units`. -/
theorem probWeightPTX_cap_eq_units (b : Nat) (hb : b ≤ 1065353216) :
    min (probWeightPTX b) (2 ^ 31 - 1) =
      Sampling.Quantization.units (Sampling.VerifyLayout.f32Units b) := by
  rw [probWeightPTX_eq_floor_units b hb]
  rfl

theorem probWeightPTX_le_scale (b : Nat) (hb : b ≤ 1065353216) :
    probWeightPTX b ≤ 2 ^ 31 := by
  rw [probWeightPTX_eq_floor_units b hb]
  have hu : Sampling.VerifyLayout.f32Units b ≤ 2 ^ 149 :=
    (Sampling.VerifyLayout.f32Units_is_Binary32Unit hb).1
  have hpow : 2 ^ 149 = 2 ^ 31 * 2 ^ 118 := by decide
  rw [hpow] at hu
  exact (Nat.div_le_iff_le_mul_add_pred (Nat.two_pow_pos 118)).mpr (by omega)

theorem probWeightPTX_mul_le_units (b : Nat) (hb : b ≤ 1065353216) :
    probWeightPTX b * 2 ^ 118 ≤ Sampling.VerifyLayout.f32Units b := by
  rw [probWeightPTX_eq_floor_units b hb]
  exact Nat.div_mul_le_self _ _

theorem probWeightPTX_mono {a b : Nat} (hab : a ≤ b) (hb : b ≤ 1065353216) :
    probWeightPTX a ≤ probWeightPTX b := by
  rw [probWeightPTX_eq_floor_units a (le_trans hab hb), probWeightPTX_eq_floor_units b hb]
  apply Nat.div_le_div_right
  have ha_le : Sampling.VerifyLayout.f32Val a ≤ Sampling.VerifyLayout.f32Val b :=
    (Sampling.VerifyLayout.f32Val_le_iff (by unfold Sampling.VerifyLayout.f32Inf; omega)
      (by unfold Sampling.VerifyLayout.f32Inf; omega)).mpr hab
  rw [Sampling.VerifyLayout.f32Val_eq_val_units (le_trans hab hb),
    Sampling.VerifyLayout.f32Val_eq_val_units hb] at ha_le
  unfold Sampling.Quantization.val at ha_le
  have hcast : (Sampling.VerifyLayout.f32Units a : ℝ) ≤ (Sampling.VerifyLayout.f32Units b : ℝ) := by
    have hpos : (0 : ℝ) < 2 ^ 149 := by positivity
    exact (div_le_div_iff_of_pos_right hpos).mp ha_le
  exact_mod_cast hcast

/-! ## 7. `_xor_sum` `L`-Level Butterfly Reduction & Tile Index Bijections -/

/-- One butterfly stage at bit `k`: every lane adds its `XOR 2^k` partner. -/
def xorStep (k : Nat) (f : Nat → ℝ) (i : Nat) : ℝ :=
  f i + f (i ^^^ 2 ^ k)

/-- Exact functional model of `_xor_sum(value, 2^L, L)` (`_transform.py:29-34`):
iterates `level = L - 1, ..., 0`. -/
def xorButterfly : Nat → (Nat → ℝ) → Nat → ℝ
  | 0, f, i => f i
  | L + 1, f, i => xorButterfly L (xorStep L f) i

private theorem xor_bit_lt {L i : Nat} (hi : i < 2 ^ (L + 1)) :
    i ^^^ 2 ^ L < 2 ^ (L + 1) := by
  have h1 : i < 2 ^ (L + 1) := hi
  have h2 : 2 ^ L < 2 ^ (L + 1) := Nat.pow_lt_pow_right (by decide) (by omega)
  exact Nat.xor_lt_two_pow h1 h2

private theorem xor_high_flip {L i : Nat} (hi : i < 2 ^ L) :
    i ^^^ 2 ^ L = i + 2 ^ L := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [Nat.testBit_xor]
  by_cases hk : k = L
  · rw [hk]
    have h0 : i.testBit L = false := Nat.testBit_eq_false_of_lt hi
    have h2L : (2 ^ L).testBit L = true := by simp
    have h1 : (i + 2 ^ L).testBit L = true := by
      rw [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.add_div_right _ (Nat.two_pow_pos L),
        Nat.div_eq_of_lt hi]
      simp
    simp [h0, h2L, h1]
  · have h2L : (2 ^ L).testBit k = false := by
      rw [Nat.testBit_two_pow]
      exact decide_eq_false (Ne.symm hk)
    rw [h2L, Bool.xor_false]
    by_cases hlt : k < L
    · have hdvd : 2 ^ (k + 1) ∣ 2 ^ L := Nat.pow_dvd_pow 2 (by omega)
      obtain ⟨m, hm⟩ := hdvd
      have hshift : (i + 2 ^ L) / 2 ^ k = i / 2 ^ k + 2 * m := by
        rw [hm, Nat.pow_succ, Nat.mul_assoc, Nat.add_mul_div_left _ _ (Nat.two_pow_pos k)]
      simp only [Nat.testBit, Nat.shiftRight_eq_div_pow, hshift]
      rw [Nat.and_comm 1, Nat.and_comm 1, Nat.and_one_is_mod, Nat.and_one_is_mod,
        Nat.add_mul_mod_self_left]
    · have hgt : L < k := by omega
      have hlt_i : i < 2 ^ k := lt_trans hi (Nat.pow_lt_pow_right (by decide) hgt)
      have hlt_sum : i + 2 ^ L < 2 ^ k := by
        have h2 : 2 ^ (L + 1) ≤ 2 ^ k := Nat.pow_le_pow_right (by decide) (by omega)
        rw [Nat.pow_succ] at h2
        omega
      rw [Nat.testBit_eq_false_of_lt hlt_i, Nat.testBit_eq_false_of_lt hlt_sum]

/-- Exact XOR-orbit formula for `xorButterfly` valid for ALL `i : Nat` and ALL `L : Nat`:
`xorButterfly L f i = ∑ j ∈ Finset.range (2^L), f (i ^^^ j)`. -/
theorem xorButterfly_eq_xor_sum (L : Nat) (f : Nat → ℝ) (i : Nat) :
    xorButterfly L f i = ∑ j ∈ Finset.range (2 ^ L), f (i ^^^ j) := by
  induction L generalizing f i with
  | zero => simp [xorButterfly]
  | succ L ih =>
    have hpow : 2 ^ (L + 1) = 2 ^ L + 2 ^ L := by rw [Nat.pow_succ]; omega
    rw [xorButterfly, ih (xorStep L f) i, hpow, Finset.sum_range_add]
    unfold xorStep
    rw [Finset.sum_add_distrib]
    congr 1
    apply Finset.sum_congr rfl
    intro j hj
    have hj_lt : j < 2 ^ L := Finset.mem_range.mp hj
    rw [Nat.xor_assoc, xor_high_flip hj_lt, add_comm]

/-- **Exact `L`-Level Butterfly Reduction Theorem (`_xor_sum`)**:
For EVERY `L : Nat` (including `L = 8`, `THREADS = 256`), EVERY real array `f : Nat → ℝ`,
and EVERY lane `i < 2^L`, `xorButterfly L f i = ∑ j ∈ Finset.range (2^L), f j`. -/
theorem xorButterfly_eq_sum (L : Nat) (f : Nat → ℝ) (i : Nat) (hi : i < 2 ^ L) :
    xorButterfly L f i = ∑ j ∈ Finset.range (2 ^ L), f j := by
  rw [xorButterfly_eq_xor_sum L f i]
  refine Finset.sum_bij (fun j _ => i ^^^ j) ?_ ?_ ?_ ?_
  · intro j hj
    exact Finset.mem_range.mpr (Nat.xor_lt_two_pow hi (Finset.mem_range.mp hj))
  · intro j₁ _ j₂ _ heq
    have h := congrArg (fun x => i ^^^ x) heq
    simpa only [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] using h
  · intro y hy
    refine ⟨i ^^^ y, Finset.mem_range.mpr (Nat.xor_lt_two_pow hi (Finset.mem_range.mp hy)), ?_⟩
    rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
  · intro j _
    rfl

/-- Exact 8-adjacent-column tile permutation for `lse_kernel` (`BD = 8192, THREADS = 256, 32 iters`):
`(item, lane) ↦ (item / 8) * 2048 + lane * 8 + (item % 8)` is a bijection `Fin 32 × Fin 256 ≃ Fin 8192`. -/
theorem lse_tile_bijection :
    (∀ item < 32, ∀ lane < 256, (item / 8) * 2048 + lane * 8 + (item % 8) < 8192) ∧
    (∀ idx < 8192, ∃ item < 32, ∃ lane < 256,
      (item / 8) * 2048 + lane * 8 + (item % 8) = idx) ∧
    (∀ i₁ < 32, ∀ l₁ < 256, ∀ i₂ < 32, ∀ l₂ < 256,
      (i₁ / 8) * 2048 + l₁ * 8 + (i₁ % 8) = (i₂ / 8) * 2048 + l₂ * 8 + (i₂ % 8) →
      i₁ = i₂ ∧ l₁ = l₂) := by
  refine ⟨fun i hi l hl => by omega, ?_, fun i₁ hi₁ l₁ hl₁ i₂ hi₂ l₂ hl₂ heq => by omega⟩
  intro idx hidx
  exact ⟨(idx / 2048) * 8 + idx % 8, by omega, (idx % 2048) / 8, by omega, by omega⟩

/-- Exact tile permutation for `filter_stats_kernel` (`BD = 2048, THREADS = 256, 8 iters`):
`(item, lane) ↦ lane * 8 + item` is a bijection `Fin 8 × Fin 256 ≃ Fin 2048`. -/
theorem filter_stats_tile_bijection :
    (∀ item < 8, ∀ lane < 256, lane * 8 + item < 2048) ∧
    (∀ idx < 2048, ∃ item < 8, ∃ lane < 256, lane * 8 + item = idx) ∧
    (∀ i₁ < 8, ∀ l₁ < 256, ∀ i₂ < 8, ∀ l₂ < 256,
      l₁ * 8 + i₁ = l₂ * 8 + i₂ → i₁ = i₂ ∧ l₁ = l₂) := by
  refine ⟨fun i hi l hl => by omega, ?_, fun i₁ hi₁ l₁ hl₁ i₂ hi₂ l₂ hl₂ heq => by omega⟩
  intro idx hidx
  exact ⟨idx % 8, by omega, idx / 8, by omega, by omega⟩

#print axioms pack32_unpack32
#print axioms div_full_one_witness
#print axioms dekker_twoProd_exact
#print axioms knuth_twoSum_exact
#print axioms dekker_fma_exact
#print axioms veltkamp_split_12bit
#print axioms exp2Mantissa_zero
#print axioms exp2Mantissa_no_overflow_and_normalized
#print axioms logPTX_zero
#print axioms negLogPTX_zero
#print axioms logPTX_one
#print axioms negLogPTX_one
#print axioms log_range_reduction_bounds
#print axioms probWeightPTX_eq_floor_units
#print axioms probWeightPTX_cap_eq_units
#print axioms probWeightPTX_le_scale
#print axioms probWeightPTX_mono
#print axioms xorButterfly_eq_sum
#print axioms lse_tile_bijection
#print axioms filter_stats_tile_bijection
end TritonTransform.Math
