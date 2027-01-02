import Tools.Decode.Command

/-!
# Triton `sm_103a` ABI and Lachesis 4.37 kit

Shared vocabulary for the white-box certificates of the DeepInfer Triton
sampling kernels compiled for B300 with `enable_fp_fusion=False`.

* `window`, `window_of_body`: instruction windows projected from a decoded
  program whose body the `decode_kernel` command certified at elaboration.
* `Hygienic`, `TritonABI`, `census`: the frontend hygiene demanded by
  `KernelClaim`, the Triton launch ABI (`sm_103a`, `.reqntid 128`), and an
  instruction census over the decoded body.
* `project`: a straight-line projection of a decoded window over a register
  bank. It executes unguarded integer ALU operations with `AluOp.apply`
  (refusing any operand list on which the ALU result is unspecified),
  `unpack` with the bit-slice semantics of `Instr.step`, and global or
  parameter loads whose values are supplied by an explicit memory. A final
  positively guarded `bra` is reported as `(target, predicate)`. Any other
  instruction makes the projection fail, so no unsupported instruction is ever
  given a meaning here.
* Word lemmas for the 32/64-bit integer operations Triton emits.
-/

namespace Triton
open Lachesis Lachesis.Front

abbrev Op := Guard Reg × Instr Reg
abbrev Bank := Reg → Nat
/-- Values returned by loads, keyed by byte address. Reads are supplied, not
justified by a memory-order argument. -/
abbrev Memory := Nat → Nat

/-! ## Windows of a decoded body -/

def window (d : KDecoded) (start n : Nat) : List Op := (d.body.drop start).take n

theorem window_of_body {d : KDecoded} {N : Nat} (line : Nat → Op)
    (body : d.body = (List.range N).map line) (i len : Nat) (h : i + len ≤ N) :
    window d i len = (List.range len).map (fun j => line (i + j)) := by
  unfold window
  rw [body]
  apply List.ext_getElem
  · simp; omega
  · intro j _ _
    simp

/-! ## Frontend hygiene, launch ABI and census -/

/-- The frontend hygiene that `KernelClaim` requires of a decoded program. -/
def Hygienic (d : KDecoded) : Prop := d.warned.unfused = 0 ∧ d.warned.guardedUni = 0

/-- Triton's B300 launch ABI: `sm_103a`, `.reqntid 128` (4 warps), no
cluster peers and no paired-CTA instructions. -/
def TritonABI (d : KDecoded) : Prop :=
  d.target = .a 103 ∧ d.dirs = [.reqntid (128, 1, 1)] ∧ d.peers = false ∧ d.paired = false

/-- A decoded program whose text is the exported PTX, with the hygiene that
`KernelClaim` demands and the Triton ABI. -/
structure Certified (text : String) (d : KDecoded) : Prop where
  decoded : decodeKernelText text = .ok d
  hygienic : Hygienic d
  abi : TritonABI d

/-- Instruction census of a decoded body. -/
structure Census where
  ld : Nat := 0
  st : Nat := 0
  alu : Nat := 0
  unpack : Nat := 0
  approx : Nat := 0
  bar : Nat := 0
  shfl : Nat := 0
  redux : Nat := 0
  vote : Nat := 0
  atom : Nat := 0
  red : Nat := 0
  fence : Nat := 0
  bra : Nat := 0
  exit : Nat := 0
  other : Nat := 0
  guarded : Nat := 0
deriving DecidableEq, Repr

def Census.bump (c : Census) : Op → Census
  | (g, i) =>
    let c := if g.isSome then { c with guarded := c.guarded + 1 } else c
    match i with
    | .ld .. | .ldNc .. => { c with ld := c.ld + 1 }
    | .st .. => { c with st := c.st + 1 }
    | .alu .. => { c with alu := c.alu + 1 }
    | .unpack .. => { c with unpack := c.unpack + 1 }
    | .approx .. => { c with approx := c.approx + 1 }
    | .bar .. => { c with bar := c.bar + 1 }
    | .shfl .. => { c with shfl := c.shfl + 1 }
    | .redux .. => { c with redux := c.redux + 1 }
    | .vote .. => { c with vote := c.vote + 1 }
    | .atom .. => { c with atom := c.atom + 1 }
    | .red .. => { c with red := c.red + 1 }
    | .fence .. => { c with fence := c.fence + 1 }
    | .bra .. | .brx .. => { c with bra := c.bra + 1 }
    | .exit => { c with exit := c.exit + 1 }
    | _ => { c with other := c.other + 1 }

def census (body : List Op) : Census := body.foldl Census.bump {}

/-- Sites of instructions that leave the integer-ALU fragment: floating-point
ALU operations and `approx` (division, transcendental) instructions. -/
def isFloat : Op → Bool
  | (_, .approx ..) => true
  | (_, .alu (.flt ..) _ _) | (_, .alu (.fcvt ..) _ _) | (_, .alu (.fsetp ..) _ _)
  | (_, .alu (.fint ..) _ _) | (_, .alu (.rs ..) _ _) => true
  | _ => false

def floatSites (body : List Op) : List Nat :=
  (body.zipIdx.filter (fun p => isFloat p.1)).map (·.2)

/-- No program claim can be made of a text whose decoded program carries an
unmarked rounding. -/
theorem no_claim {txt : String} {d : KDecoded}
    (hd : decodeKernelText txt = .ok d) (nonzero : d.warned.unfused ≠ 0)
    (C : KLaunch → KDecoded → Prop) : ¬ KernelClaim txt C := by
  rintro ⟨z, hz, ⟨h, _⟩, _⟩
  have he : z = d := Except.ok.inj (hz.symm.trans hd)
  exact nonzero (congrArg (fun a : KDecoded => a.warned.unfused) he.symm |>.trans h)

/-- The hygiene clause of `KernelClaim` is met by a certified program. -/
theorem claim_hygiene {txt : String} {d : KDecoded} (c : Certified txt d) :
    ∃ z, decodeKernelText txt = .ok z ∧ z.warned.unfused = 0 ∧ z.warned.guardedUni = 0 :=
  ⟨d, c.decoded, c.hygienic⟩

/-! ## Straight-line projection -/

def put (a : Bank) (i v : Nat) : Bank := fun j => if j = i then v else a j

def readArg (a : Bank) : Src Reg → Option Nat
  | .reg i => some (a i)
  | .imm n => some n
  | _ => none

/-- Register bank after a straight-line window, and the target and predicate
value of a final positively guarded branch, if any. -/
abbrev Outcome := Bank × Option (Nat × Nat)

def unpackInto (a : Bank) (w x : Nat) : List (Reg × Nat) → Bank
  | [] => a
  | (d, i) :: more => unpackInto (put a d (bits x (i * w) w)) w x more

def project (mem : Memory) : List Op → Bank → Option Outcome
  | [], a => some (a, none)
  | [(some (p, true), .bra pc)], a => some (a, some (pc, a p))
  | (none, .alu o d srcs) :: more, a =>
    match srcs.mapM (readArg a) with
    | none => none
    | some xs =>
      if xs.length = o.arity then
        match o.unspec xs with
        | some _ => none
        | none => project mem more (put a d (o.apply xs))
      else none
  | (none, .unpack w ds (.reg r)) :: more, a =>
    project mem more (unpackInto a w (a r) ds.zipIdx)
  | (none, .ld .weak (.sp .global) k [d] (.disp r 64 off)) :: more, a =>
    project mem more (put a d (mem (ofInt 64 ((a r : Int) + off)) % 2 ^ (8 * k)))
  | (none, .ld .weak (.sp .param) k [d] (.imm addr)) :: more, a =>
    project mem more (put a d (mem addr % 2 ^ (8 * k)))
  | _, _ => none

/-- Final register value of a straight-line window without a final branch. -/
def result (code : List Op) (mem : Memory) (a : Bank) (dst : Reg) : Option Nat :=
  match project mem code a with
  | some (b, none) => some (b dst)
  | _ => none

/-- On operands where the ALU result is specified, `AluOp.gives` (the relation
`Instr.step` checks) holds exactly of `AluOp.apply`. -/
theorem deterministic (o : AluOp) (xs : List Nat) (h : o.unspec xs = none) (v : Nat) :
    o.gives xs v = true ↔ v = o.apply xs := by
  simp [AluOp.gives, h]

/-- `unpack` writes slice `i` of width `w` into the `i`-th destination, as in
`Instr.step`. -/
theorem unpackInto_lo_hi (a : Bank) (x lo hi : Nat) (h : lo ≠ hi) :
    unpackInto a 32 x [(lo, 0), (hi, 1)] lo = bits x 0 32 ∧
    unpackInto a 32 x [(lo, 0), (hi, 1)] hi = bits x 32 32 := by
  simp [unpackInto, put, h]

/-! ## Projection step lemmas -/

theorem put_self (a : Bank) (i v : Nat) : put a i v i = v := by simp [put]

theorem put_ne (a : Bank) {i j : Nat} (v : Nat) (h : j ≠ i) : put a i v j = a j := by
  simp [put, h]

theorem project_nil (mem : Memory) (a : Bank) : project mem [] a = some (a, none) := rfl

theorem project_bra (mem : Memory) (p pc : Nat) (a : Bank) :
    project mem [(some (p, true), .bra pc)] a = some (a, some (pc, a p)) := rfl

theorem project_alu {mem : Memory} {o : AluOp} {d : Reg} {srcs : List (Src Reg)}
    {more : List Op} {a : Bank} {xs : List Nat}
    (hxs : srcs.mapM (readArg a) = some xs)
    (har : xs.length = o.arity) (hu : o.unspec xs = none) :
    project mem ((none, .alu o d srcs) :: more) a =
      project mem more (put a d (o.apply xs)) := by
  simp only [project, hxs, har, ite_true, hu]

theorem project_unpack {mem : Memory} {w : Nat} {ds : List Reg} {r : Reg}
    {more : List Op} {a : Bank} :
    project mem ((none, .unpack w ds (.reg r)) :: more) a =
      project mem more (unpackInto a w (a r) ds.zipIdx) := rfl

theorem project_ld_global {mem : Memory} {k : Nat} {d r : Reg} {off : Int}
    {more : List Op} {a : Bank} :
    project mem ((none, .ld .weak (.sp .global) k [d] (.disp r 64 off)) :: more) a =
      project mem more (put a d (mem (ofInt 64 ((a r : Int) + off)) % 2 ^ (8 * k))) := rfl

theorem project_ld_param {mem : Memory} {k : Nat} {d : Reg} {addr : Nat}
    {more : List Op} {a : Bank} :
    project mem ((none, .ld .weak (.sp .param) k [d] (.imm addr)) :: more) a =
      project mem more (put a d (mem addr % 2 ^ (8 * k))) := rfl

theorem result_of_project {code : List Op} {mem : Memory} {a b : Bank} {dst : Reg}
    (h : project mem code a = some (b, none)) :
    result code mem a dst = some (b dst) := by
  unfold result
  rw [h]

/-! ## Words -/

def alu := AluOp.apply

theorem toInt64_of_lt {x : Nat} (h : x < 2 ^ 63) : Lachesis.toInt 64 x = (x : Int) := by
  unfold Lachesis.toInt
  rw [Nat.mod_eq_of_lt (by omega)]
  exact ite_eq_left h

theorem ofInt64_of_lt {x : Nat} (h : x < 2 ^ 64) : Lachesis.ofInt 64 (x : Int) = x := by
  unfold Lachesis.ofInt
  rw [Int.emod_eq_of_lt (by omega) (by exact_mod_cast h), Int.toNat_natCast]

theorem toInt64_ofInt64 {z : Int} (hlo : -(2 ^ 63) ≤ z) (hhi : z < 2 ^ 63) :
    Lachesis.toInt 64 (Lachesis.ofInt 64 z) = z := by
  unfold Lachesis.toInt Lachesis.ofInt
  have h0 : (0 : Int) ≤ z % (2 ^ 64 : Int) := Int.emod_nonneg z (by decide)
  have hlt : z % (2 ^ 64 : Int) < (2 ^ 64 : Int) := Int.emod_lt_of_pos z (by decide)
  have hnat : (z % (2 ^ 64 : Int)).toNat < 2 ^ 64 := by omega
  rw [Nat.mod_eq_of_lt hnat]
  by_cases hz : 0 ≤ z
  · have hm : z % (2 ^ 64 : Int) = z := Int.emod_eq_of_lt hz (by omega)
    rw [hm, ite_eq_left (by omega)]
    omega
  · have hm : z % (2 ^ 64 : Int) = z + 2 ^ 64 := by
      have : (z + 2 ^ 64) % (2 ^ 64 : Int) = z + 2 ^ 64 :=
        Int.emod_eq_of_lt (by omega) (by omega)
      rw [← this, Int.add_emod_right]
    rw [hm, ite_eq_right (by omega)]
    omega

theorem add_lt {w x y : Nat} (h : x + y < 2 ^ w) : alu (.add w) [x, y] = x + y :=
  Nat.mod_eq_of_lt h

theorem mulLo_lt {w x y : Nat} (h : x * y < 2 ^ w) : alu (.mulLo w) [x, y] = x * y :=
  Nat.mod_eq_of_lt h

theorem sub_le {w x y : Nat} (b : x < 2 ^ w) (o : y ≤ x) : alu (.sub w) [x, y] = x - y := by
  change ofInt w ((x : Int) - y) = _
  unfold ofInt
  have b' : (x : Int) < 2 ^ w := by exact_mod_cast b
  rw [Int.emod_eq_of_lt (by omega) (by omega)]
  omega

theorem cvt_lo (x : Nat) : alu (.cvt 32 64 false) [x] = x % 2 ^ 32 := by
  simp only [alu, AluOp.apply, Bool.false_eq_true, ite_false]
  exact Nat.mod_mod_of_dvd x (by decide)

theorem cvt_wide {x : Nat} (h : x < 2 ^ 32) : alu (.cvt 64 32 false) [x] = x := by
  simp only [alu, AluOp.apply, Bool.false_eq_true, ite_false]
  rw [Nat.mod_eq_of_lt h, Nat.mod_eq_of_lt (by omega)]

theorem shr_hi {x : Nat} (h : x < 2 ^ 64) : alu (.shr 64 false) [x, 32] = x / 2 ^ 32 := by
  simp only [alu, AluOp.apply, Bool.false_eq_true, ite_false]
  rw [Nat.mod_eq_of_lt h, Nat.shiftRight_eq_div_pow]
  rfl

theorem and_lo (x : Nat) : alu (.and 64) [x, 4294967295] = x % 2 ^ 32 := by
  change (x &&& 4294967295) % 2 ^ 64 = _
  have e : (4294967295 : Nat) = 2 ^ 32 - 1 := by decide
  rw [e, Nat.and_two_pow_sub_one_eq_mod]
  exact Nat.mod_eq_of_lt (lt_of_lt_of_le (Nat.mod_lt _ (by decide)) (by decide))

theorem not32 {x : Nat} (h : x < 2 ^ 32) : alu (.not 32) [x] = 2 ^ 32 - 1 - x := by
  change 2 ^ 32 - 1 - x % 2 ^ 32 = _
  rw [Nat.mod_eq_of_lt h]

theorem not64 {x : Nat} (h : x < 2 ^ 64) : alu (.not 64) [x] = 2 ^ 64 - 1 - x := by
  change 2 ^ 64 - 1 - x % 2 ^ 64 = _
  rw [Nat.mod_eq_of_lt h]

theorem rem32 {x y : Nat} (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    alu (.rem 32 false) [x, y] = x % y := by
  simp only [alu, AluOp.apply, Bool.false_eq_true, ite_false]
  rw [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]

theorem rem64 {x y : Nat} (hx : x < 2 ^ 64) (hy : y < 2 ^ 64) :
    alu (.rem 64 false) [x, y] = x % y := by
  simp only [alu, AluOp.apply, Bool.false_eq_true, ite_false]
  rw [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]

theorem rem_unspec_none {w x y : Nat} (hy : y % 2 ^ w ≠ 0) :
    AluOp.unspec (.rem w false) [x, y] = none := by
  simp [AluOp.unspec, hy]

theorem setp_ge32 {x y : Nat} (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    alu (.setp .ge 32 false) [x, y] = if y ≤ x then 1 else 0 := by
  simp only [alu, AluOp.apply, Cmp.on, Bool.false_eq_true, ite_false]
  rw [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  simp [Cmp.test]

theorem setp_ge64 {x y : Nat} (hx : x < 2 ^ 64) (hy : y < 2 ^ 64) :
    alu (.setp .ge 64 false) [x, y] = if y ≤ x then 1 else 0 := by
  simp only [alu, AluOp.apply, Cmp.on, Bool.false_eq_true, ite_false]
  rw [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  simp [Cmp.test]

theorem selp_eq (x y z : Nat) : alu .selp [x, y, z] = if z = 0 then y else x := rfl

#print axioms window_of_body
#print axioms no_claim
#print axioms deterministic
#print axioms unpackInto_lo_hi
#print axioms and_lo
#print axioms shr_hi
#print axioms rem32
end Triton
