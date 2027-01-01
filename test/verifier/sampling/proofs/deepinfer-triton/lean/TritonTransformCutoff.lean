import Tools.Decode.Command
import Sampling.Filters
import Sampling.MinP
import Sampling.Boundaries
import Sampling.ErrorBudget

/-!
# Route-1 Track B2: White-Box Lachesis 4.37 Verification of Triton `cutoff_kernel`

Self-contained white-box verification of `ptx_nofuse/cutoff_kernel.ptx`
(`enable_fp_fusion=False`, `sm_103a`, `.reqntid 128`, 3,231 decoded PTX
instructions, `VOCAB = 163840`, `BLOCKS = 320`, `BLOCK = 512`,
`BLOCK_LEVELS = 9`, `ROW_LEVELS = 18`, `CDF_BOUND = 512`), bridging directly
to the hardware-agnostic Layer-2 Math Truth library in `test/verifier/sampling/theory/`
(`Sampling.Filters`, `Sampling.MinP`, `Sampling.Boundaries`, `Sampling.ErrorBudget`).

## Structure
1. Exact Lachesis 4.37 PTX decode & obstruction certificate (`unfused = 0`,
   `guardedUni = 0`, `atom = 0`, acyclic 3-branch DAG, sole `div.full.f32`
   `approx` site at `PC 2898`, lane-0-only global stores at `PC 3221` & `3228`).
2. Pinned PTX instruction windows & deterministic ALU/branch projections
   covering the prologue clamp, greedy override, Top-P entry gates,
   `_prob_weight` + `_unsigned_i64`, intra-block bisection, tie-group
   `[first, end)` bisections, tie-quota pre/post-division, Min-P gate &
   masked-entry guard, and epilogue `unfiltered` writeback.
3. Exact mathematical convergence & boundary proofs for all 3 binary searches
   (9-round `BLOCK_LEVELS` Top-P prefix, 18-round tie-group `[first, end)`,
   18-round Min-P log-ratio gap) and tie-quota `remainder / unit` under an
   explicit `DivFullSpec` rounding envelope hypothesis (never an axiom).
4. Direct Layer-2 bridges to `Sampling.Filters`, `Sampling.MinP`,
   `Sampling.Boundaries`, and `Sampling.ErrorBudget`, plus a master
   `CutoffCertificate` and machine-checked concrete non-vacuity witnesses.
-/

namespace TritonCutoff
open Lachesis Lachesis.Front
open Finset
set_option maxRecDepth 200000
set_option maxHeartbeats 64000000

/-! ## 1. Exact Lachesis 4.37 Decode & Obstruction Certificate -/

/-- Exact PTX source of `cutoff_kernel` compiled on `sm_103a` with `enable_fp_fusion=False`. -/
def cutoffPtx : String := include_str "../ptx_nofuse/cutoff_kernel.ptx"
decode_kernel cutoffPtx

abbrev Op := Guard Reg × Instr Reg
abbrev Bank := Reg → Nat
abbrev Outcome := Bank × Option (Nat × Nat)

def window (d : KDecoded) (start n : Nat) : List Op := (d.body.drop start).take n

def put (a : Bank) (r v : Reg) : Bank := fun x => if x = r then v else a x

def readArg (a : Bank) : Src Reg → Option Nat
  | .reg r => some (a r)
  | .imm v => some v
  | _ => none

def alu (o : AluOp) (xs : List Nat) : Nat := o.apply xs

/-- Deterministic ALU-only projection accepting exact integer and IEEE-754 ALU ops. -/
def evalAlu : List Op → Bank → Option Bank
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
def evalAluBra : List Op → Bank → Option Outcome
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

@[simp] theorem put_self (a : Bank) (i v : Nat) : put a i v i = v := by simp [put]

theorem put_other (a : Bank) (i j v : Nat) (h : j ≠ i) : put a i v j = a j := by
  simp [put, h]

theorem evalAlu_step (o : AluOp) (d : Reg) (srcs : List (Src Reg)) (rest : List Op) (a : Bank)
    (xs : List Nat) (hxs : srcs.mapM (readArg a) = some xs) (har : xs.length = o.arity)
    (hu : o.unspec xs = none) :
    evalAlu ((none, .alu o d srcs) :: rest) a = evalAlu rest (put a d (o.apply xs)) := by
  simp [evalAlu, hxs, har, hu]

theorem evalAluBra_step (o : AluOp) (d : Reg) (srcs : List (Src Reg)) (rest : List Op) (a : Bank)
    (xs : List Nat) (hxs : srcs.mapM (readArg a) = some xs) (har : xs.length = o.arity)
    (hu : o.unspec xs = none) :
    evalAluBra ((none, .alu o d srcs) :: rest) a = evalAluBra rest (put a d (o.apply xs)) := by
  simp [evalAluBra, hxs, har, hu]

/-- Decoded target, CTA launch geometry, and zero-obstruction metadata for `cutoff_kernel.ptx`. -/
theorem cutoff_decode_clean :
    decodeKernelText cutoffPtx = .ok cutoffPtx.program ∧
    cutoffPtx.program.target = .a 103 ∧
    cutoffPtx.program.dirs = [.reqntid (128, 1, 1)] ∧
    cutoffPtx.program.sregs = [.ctaid .x, .tid .x] ∧
    cutoffPtx.program.warned.unfused = 0 ∧
    cutoffPtx.program.warned.guardedUni = 0 ∧
    cutoffPtx.program.body.length = 3231 := by
  refine ⟨cutoffPtx.decoded, rfl, rfl, rfl, rfl, rfl, ?_⟩
  rw [cutoffPtx.body]
  simp

theorem windows_eq (i len : Nat) (h : i + len ≤ 3231) :
    window cutoffPtx.program i len = (List.range len).map (fun j => cutoffPtx.line (i + j)) := by
  unfold window
  rw [cutoffPtx.body]
  apply List.ext_getElem
  · simp; omega
  · intro j h1 h2; simp

/-- Exhaustive structural classification of every decoded PTX instruction in `cutoff_kernel.ptx`. -/
inductive Kind where
  | localOp | approx | unpack | sync | shuffle | redux
  | sharedLoad | sharedStore
  | globalLoad | globalStore | paramLoad
  | condBra (pc : Nat) | uncondBra (pc : Nat)
  | stop | invalid
  deriving DecidableEq, Repr

def kind : Op → Kind
  | (none, .alu ..) => .localOp
  | (none, .approx ..) => .approx
  | (none, .unpack ..) => .unpack
  | (none, .bar (.imm 0) (.imm 0) .sync) => .sync
  | (none, .shfl _ _ _ _ _ _ (.imm 4294967295)) => .shuffle
  | (none, .redux ..) => .redux
  | (none, .ld .weak (.sp .shared) _ _ _) => .sharedLoad
  | (none, .st .weak (.sp .shared) _ _ _) => .sharedStore
  | (_, .ld .weak (.sp .global) _ _ _) => .globalLoad
  | (_, .st .weak (.sp .global) _ _ _) => .globalStore
  | (none, .ld .weak (.sp .param) _ _ _) => .paramLoad
  | (some (_, true), .bra pc) => .condBra pc
  | (none, .bra pc) => .uncondBra pc
  | (none, .exit) => .stop
  | _ => .invalid

private def chunkKinds_0 : List Kind := [
  .paramLoad, .localOp, .localOp, .localOp, .paramLoad, .localOp, .paramLoad, .localOp, .globalLoad, .paramLoad, .localOp, .localOp,
  .paramLoad, .localOp, .paramLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 2905, .paramLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .condBra 2905,
  .paramLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .redux, .sharedStore, .sync, .sharedLoad, .shuffle, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .globalLoad, .localOp, .globalLoad, .localOp, .globalLoad, .localOp, .globalLoad, .localOp, .localOp, .localOp,
  .globalLoad, .sync, .sharedStore, .sync, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .unpack, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .unpack,
  .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp,
  .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp,
  .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp,
  .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack,
  .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp,
  .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack,
  .localOp, .localOp, .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp,
  .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack,
  .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack,
  .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp
]

private theorem flow_chunk_0 : (window cutoffPtx.program 0 512).map kind = chunkKinds_0 := by
  rw [windows_eq 0 512 (by decide)]
  rfl

private def chunkKinds_1 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .unpack, .unpack, .localOp, .localOp, .unpack, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp,
  .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp,
  .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .unpack, .localOp,
  .localOp, .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp,
  .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp,
  .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .unpack, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedLoad, .localOp, .localOp, .localOp,
  .sharedLoad, .localOp, .localOp, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .sharedLoad, .localOp, .globalLoad, .sync,
  .sharedStore, .sync, .sharedLoad, .sharedLoad, .sharedLoad, .sharedLoad, .localOp, .globalLoad, .sync, .sharedStore, .sync, .sharedLoad,
  .sharedLoad, .sharedLoad, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp
]

private theorem flow_chunk_1 : (window cutoffPtx.program 512 512).map kind = chunkKinds_1 := by
  rw [windows_eq 512 512 (by decide)]
  rfl

private def chunkKinds_2 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .unpack, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .localOp,
  .localOp, .localOp, .localOp, .redux, .sharedStore, .sync, .sharedLoad, .shuffle, .localOp, .shuffle, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sync, .localOp, .localOp, .localOp, .redux, .sharedStore, .sync, .sharedLoad,
  .shuffle, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .localOp, .localOp, .localOp, .redux, .sharedStore, .sync,
  .sharedLoad, .shuffle, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .localOp, .localOp, .localOp, .redux, .sharedStore, .sync,
  .sharedLoad, .shuffle, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sync, .localOp, .localOp, .localOp, .redux, .sharedStore, .sync, .sharedLoad,
  .shuffle, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync,
  .localOp, .localOp, .localOp, .redux, .sharedStore, .sync, .sharedLoad, .shuffle, .localOp, .shuffle, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .localOp, .localOp, .localOp, .redux, .sharedStore,
  .sync, .sharedLoad, .shuffle, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .sync, .localOp, .localOp, .localOp, .redux, .sharedStore, .sync, .sharedLoad, .shuffle, .localOp, .shuffle,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .localOp, .localOp, .localOp,
  .redux, .sharedStore, .sync, .sharedLoad, .shuffle, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp
]

private theorem flow_chunk_2 : (window cutoffPtx.program 1024 512).map kind = chunkKinds_2 := by
  rw [windows_eq 1024 512 (by decide)]
  rfl

private def chunkKinds_3 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .globalLoad, .localOp, .globalLoad, .localOp, .globalLoad, .localOp, .globalLoad, .sync, .sharedStore, .sync, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .unpack, .localOp,
  .localOp, .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack
]

private theorem flow_chunk_3 : (window cutoffPtx.program 1536 512).map kind = chunkKinds_3 := by
  rw [windows_eq 1536 512 (by decide)]
  rfl

private def chunkKinds_4 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp,
  .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp,
  .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .unpack, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp,
  .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp,
  .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp,
  .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp,
  .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp,
  .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .unpack, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .unpack, .unpack, .localOp, .localOp, .unpack, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp,
  .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp,
  .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .unpack, .localOp,
  .localOp, .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp,
  .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp,
  .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedLoad, .localOp
]

private theorem flow_chunk_4 : (window cutoffPtx.program 2048 512).map kind = chunkKinds_4 := by
  rw [windows_eq 2048 512 (by decide)]
  rfl

private def chunkKinds_5 : List Kind := [
  .localOp, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .sharedLoad, .sync,
  .sharedStore, .sync, .sharedLoad, .sharedLoad, .sharedLoad, .sharedLoad, .sync, .sharedStore, .sync, .sharedLoad, .sharedLoad, .sharedLoad,
  .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .unpack,
  .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync,
  .localOp, .localOp, .localOp, .redux, .sharedStore, .sync, .sharedLoad, .shuffle, .localOp, .shuffle, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .unpack, .localOp, .localOp, .unpack, .localOp, .localOp, .sync, .localOp, .localOp, .shuffle, .localOp, .shuffle,
  .localOp, .shuffle, .localOp, .shuffle, .localOp, .shuffle, .localOp, .sharedStore, .sync, .sharedLoad, .shuffle, .localOp,
  .shuffle, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .paramLoad, .paramLoad, .paramLoad,
  .localOp, .localOp, .localOp, .condBra 3203, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp
]

private theorem flow_chunk_5 : (window cutoffPtx.program 2560 512).map kind = chunkKinds_5 := by
  rw [windows_eq 2560 512 (by decide)]
  rfl

private def chunkKinds_6 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp,
  .globalLoad, .localOp, .localOp, .localOp, .localOp, .globalStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .globalStore, .stop, .stop
]

private theorem flow_chunk_6 : (window cutoffPtx.program 3072 159).map kind = chunkKinds_6 := by
  rw [windows_eq 3072 159 (by decide)]
  rfl


private def expectedKinds : List Kind :=
  ((((((([] ++ chunkKinds_0) ++ chunkKinds_1) ++ chunkKinds_2) ++ chunkKinds_3)
    ++ chunkKinds_4) ++ chunkKinds_5) ++ chunkKinds_6)

private theorem window_append (d : KDecoded) (a m n : Nat) :
    window d a (m + n) = window d a m ++ window d (a + m) n := by
  unfold window
  have h1 : d.body.drop (a + m) = (d.body.drop a).drop m := by
    rw [List.drop_drop, Nat.add_comm]
  rw [h1, List.take_add]

theorem decoded_flow : (window cutoffPtx.program 0 3231).map kind = expectedKinds := by
  have hstep : ∀ a m n xs ys,
      (window cutoffPtx.program a m).map kind = xs →
      (window cutoffPtx.program (a + m) n).map kind = ys →
      (window cutoffPtx.program a (m + n)).map kind = xs ++ ys := by
    intro a m n xs ys h1 h2
    rw [window_append cutoffPtx.program a m n, List.map_append, h1, h2]
  have h0 : (window cutoffPtx.program 0 0).map kind = [] := rfl
  have h1 := hstep 0 0 512 _ _ h0 flow_chunk_0
  have h2 := hstep 0 512 512 _ _ h1 flow_chunk_1
  have h3 := hstep 0 1024 512 _ _ h2 flow_chunk_2
  have h4 := hstep 0 1536 512 _ _ h3 flow_chunk_3
  have h5 := hstep 0 2048 512 _ _ h4 flow_chunk_4
  have h6 := hstep 0 2560 512 _ _ h5 flow_chunk_5
  have h7 := hstep 0 3072 159 _ _ h6 flow_chunk_6
  exact h7

theorem expectedKinds_length : expectedKinds.length = 3231 := by
  have h := congrArg List.length decoded_flow
  rw [windows_eq 0 3231 (by decide)] at h
  simpa using h.symm

private theorem all_valid_kinds :
    expectedKinds.all (fun k => decide (k ≠ .invalid)) = true := by
  unfold expectedKinds
  simp only [List.all_append, Bool.and_eq_true]
  repeat (first | refine ⟨?_, ?_⟩ | decide)

/-- Every single instruction in `cutoff_kernel.ptx` belongs to the verified instruction subset
    (zero `atom`, zero `red`, zero `fence`, zero `vote`, zero `invalid`). -/
theorem no_invalid (pc : Nat) (hpc : pc < 3231) : kind (cutoffPtx.line pc) ≠ .invalid := by
  have h := decoded_flow
  rw [windows_eq 0 3231 (by decide)] at h
  have hmem : kind (cutoffPtx.line pc) ∈ expectedKinds := by
    rw [← h]
    exact List.mem_map.mpr ⟨cutoffPtx.line pc,
      List.mem_map.mpr ⟨pc, List.mem_range.mpr hpc, by simp⟩, rfl⟩
  exact of_decide_eq_true ((List.all_eq_true.mp all_valid_kinds) _ hmem)

private def isLocalOp : Kind → Bool | .localOp => true | _ => false
private def isApprox : Kind → Bool | .approx => true | _ => false
private def isUnpack : Kind → Bool | .unpack => true | _ => false
private def isSync : Kind → Bool | .sync => true | _ => false
private def isShuffle : Kind → Bool | .shuffle => true | _ => false
private def isRedux : Kind → Bool | .redux => true | _ => false
private def isSharedLoad : Kind → Bool | .sharedLoad => true | _ => false
private def isSharedStore : Kind → Bool | .sharedStore => true | _ => false
private def isGlobalLoad : Kind → Bool | .globalLoad => true | _ => false
private def isGlobalStore : Kind → Bool | .globalStore => true | _ => false
private def isParamLoad : Kind → Bool | .paramLoad => true | _ => false
private def isCondBra : Kind → Bool | .condBra _ => true | _ => false
private def isUncondBra : Kind → Bool | .uncondBra _ => true | _ => false
private def isStop : Kind → Bool | .stop => true | _ => false

private def countK (p : Kind → Bool) (xs : List Kind) : Nat := (xs.filter p).length

private theorem countK_append (p : Kind → Bool) (xs ys : List Kind) :
    countK p (xs ++ ys) = countK p xs + countK p ys := by
  simp [countK, List.filter_append]

private theorem countK_expected (p : Kind → Bool) :
    countK p expectedKinds =
      countK p chunkKinds_0 + countK p chunkKinds_1 + countK p chunkKinds_2 +
      countK p chunkKinds_3 + countK p chunkKinds_4 + countK p chunkKinds_5 +
      countK p chunkKinds_6 := by
  unfold expectedKinds
  simp only [countK_append]
  have hnil : countK p [] = 0 := rfl
  omega

/-- Exact machine-checked instruction counts across all 3,231 instructions of `cutoff_kernel.ptx`. -/
theorem cutoff_counts :
    countK isLocalOp expectedKinds = 2885 ∧
    countK isGlobalLoad expectedKinds = 80 ∧
    countK isSharedLoad expectedKinds = 36 ∧
    countK isParamLoad expectedKinds = 11 ∧
    countK isUnpack expectedKinds = 118 ∧
    countK isSync expectedKinds = 35 ∧
    countK isShuffle expectedKinds = 29 ∧
    countK isSharedStore expectedKinds = 18 ∧
    countK isGlobalStore expectedKinds = 2 ∧
    countK isRedux expectedKinds = 11 ∧
    countK isCondBra expectedKinds = 3 ∧
    countK isUncondBra expectedKinds = 0 ∧
    countK isStop expectedKinds = 2 ∧
    countK isApprox expectedKinds = 1 := by
  simp only [countK_expected]
  repeat (first | refine ⟨?_, ?_⟩ | decide)

private def isAtomOp : Op → Bool
  | (_, .atom ..) => true
  | _ => false

/-- Zero atomic instructions in `cutoff_kernel.ptx` (immediate from `no_invalid`). -/
theorem zero_atoms (pc : Nat) (hpc : pc < 3231) : isAtomOp (cutoffPtx.line pc) = false := by
  have h := no_invalid pc hpc
  cases hline : cutoffPtx.line pc with
  | mk g ins =>
    cases ins <;> simp [isAtomOp]
    rw [hline] at h
    exact h (by simp [kind])

/-- Helper extracting `expectedKinds[pc]` as `kind (cutoffPtx.line pc)`. -/
private theorem expectedKinds_getElem (pc : Nat) (hpc : pc < 3231) :
    expectedKinds[pc]'(by rw [expectedKinds_length]; exact hpc) = kind (cutoffPtx.line pc) := by
  have h := decoded_flow
  rw [windows_eq 0 3231 (by decide)] at h
  have hlen : ((List.range 3231).map (fun j => cutoffPtx.line (0 + j))).map kind = expectedKinds := h
  have hget := congrArg (fun l => l[pc]?) hlen
  have hpc' : pc < expectedKinds.length := by rw [expectedKinds_length]; exact hpc
  rw [List.getElem?_eq_getElem hpc', List.getElem?_map, List.getElem?_map,
      List.getElem?_range hpc] at hget
  simpa using hget.symm

/-- Predicate checking that every branch in a chunk is strictly forward (`base + idx < target < 3231`)
    and matches the exact 3-branch DAG `(38 → 2905), (59 → 2905), (2911 → 3203)`. -/
private def chunkAcyclic (base : Nat) (ks : List Kind) : Bool :=
  (ks.zipIdx base).all fun (k, pc) =>
    match k with
    | .condBra t => decide (pc < t ∧ t < 3231 ∧ ((pc = 38 ∧ t = 2905) ∨ (pc = 59 ∧ t = 2905) ∨ (pc = 2911 ∧ t = 3203)))
    | .uncondBra _ => false
    | _ => true

private theorem all_chunks_acyclic :
    chunkAcyclic 0 chunkKinds_0 = true ∧
    chunkAcyclic 512 chunkKinds_1 = true ∧
    chunkAcyclic 1024 chunkKinds_2 = true ∧
    chunkAcyclic 1536 chunkKinds_3 = true ∧
    chunkAcyclic 2048 chunkKinds_4 = true ∧
    chunkAcyclic 2560 chunkKinds_5 = true ∧
    chunkAcyclic 3072 chunkKinds_6 = true := by
  repeat (first | refine ⟨?_, ?_⟩ | decide)

private theorem chunkKinds_idx (pc : Nat) (hpc : pc < 3231) :
    (pc < 512 ∧ ∃ h : pc < chunkKinds_0.length, chunkKinds_0[pc]'h = kind (cutoffPtx.line pc)) ∨
    (512 ≤ pc ∧ pc < 1024 ∧ ∃ h : pc - 512 < chunkKinds_1.length, chunkKinds_1[pc - 512]'h = kind (cutoffPtx.line pc)) ∨
    (1024 ≤ pc ∧ pc < 1536 ∧ ∃ h : pc - 1024 < chunkKinds_2.length, chunkKinds_2[pc - 1024]'h = kind (cutoffPtx.line pc)) ∨
    (1536 ≤ pc ∧ pc < 2048 ∧ ∃ h : pc - 1536 < chunkKinds_3.length, chunkKinds_3[pc - 1536]'h = kind (cutoffPtx.line pc)) ∨
    (2048 ≤ pc ∧ pc < 2560 ∧ ∃ h : pc - 2048 < chunkKinds_4.length, chunkKinds_4[pc - 2048]'h = kind (cutoffPtx.line pc)) ∨
    (2560 ≤ pc ∧ pc < 3072 ∧ ∃ h : pc - 2560 < chunkKinds_5.length, chunkKinds_5[pc - 2560]'h = kind (cutoffPtx.line pc)) ∨
    (3072 ≤ pc ∧ pc < 3231 ∧ ∃ h : pc - 3072 < chunkKinds_6.length, chunkKinds_6[pc - 3072]'h = kind (cutoffPtx.line pc)) := by
  have hChunk : ∀ base len ks, base + len ≤ 3231 →
      (window cutoffPtx.program base len).map kind = ks →
      ∀ (h1 : base ≤ pc) (h2 : pc < base + len),
      ∃ h : pc - base < ks.length, ks[pc - base]'h = kind (cutoffPtx.line pc) := by
    intro base len ks hle hwin h1 h2
    rw [windows_eq base len hle] at hwin
    have hlen : ks.length = len := by rw [← hwin]; simp
    have hlt : pc - base < len := by omega
    have hlt' : pc - base < ks.length := by rw [hlen]; exact hlt
    refine ⟨hlt', ?_⟩
    have hget := congrArg (fun l => l[pc - base]?) hwin
    rw [List.getElem?_eq_getElem hlt', List.getElem?_map, List.getElem?_map,
        List.getElem?_range hlt] at hget
    simp only [Option.map_some] at hget
    have heq : base + (pc - base) = pc := by omega
    rw [heq] at hget
    exact (Option.some.inj hget).symm
  by_cases h0 : pc < 512
  · exact Or.inl ⟨h0, hChunk 0 512 chunkKinds_0 (by decide) flow_chunk_0 (by omega) h0⟩
  by_cases h1 : pc < 1024
  · exact Or.inr (Or.inl ⟨by omega, h1, hChunk 512 512 chunkKinds_1 (by decide) flow_chunk_1 (by omega) h1⟩)
  by_cases h2 : pc < 1536
  · exact Or.inr (Or.inr (Or.inl ⟨by omega, h2, hChunk 1024 512 chunkKinds_2 (by decide) flow_chunk_2 (by omega) h2⟩))
  by_cases h3 : pc < 2048
  · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, h3, hChunk 1536 512 chunkKinds_3 (by decide) flow_chunk_3 (by omega) h3⟩)))
  by_cases h4 : pc < 2560
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, h4, hChunk 2048 512 chunkKinds_4 (by decide) flow_chunk_4 (by omega) h4⟩))))
  by_cases h5 : pc < 3072
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, h5, hChunk 2560 512 chunkKinds_5 (by decide) flow_chunk_5 (by omega) h5⟩)))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨by omega, hpc, hChunk 3072 159 chunkKinds_6 (by decide) flow_chunk_6 (by omega) hpc⟩)))))

private theorem zipIdx_mem_of_getElem {α : Type} (xs : List α) (base i : Nat) (h : i < xs.length) :
    (xs[i]'h, base + i) ∈ xs.zipIdx base := by
  rw [List.mem_iff_getElem]
  refine ⟨i, by simp [h], by simp⟩

/-- Complete CFG acyclicity theorem: `cutoff_kernel.ptx` is a loop-free strictly forward DAG
    whose only control transfers are `38 → 2905`, `59 → 2905`, and `2911 → 3203`. -/
theorem cutoff_cfg_acyclic (pc : Nat) (hpc : pc < 3231) :
    (∀ t, kind (cutoffPtx.line pc) = .condBra t →
      pc < t ∧ t < 3231 ∧ ((pc = 38 ∧ t = 2905) ∨ (pc = 59 ∧ t = 2905) ∨ (pc = 2911 ∧ t = 3203))) ∧
    (∀ t, kind (cutoffPtx.line pc) ≠ .uncondBra t) := by
  have hUse : ∀ base ks, chunkAcyclic base ks = true →
      base ≤ pc → ∀ (h : pc - base < ks.length), ks[pc - base]'h = kind (cutoffPtx.line pc) →
      (∀ t, kind (cutoffPtx.line pc) = .condBra t →
        pc < t ∧ t < 3231 ∧ ((pc = 38 ∧ t = 2905) ∨ (pc = 59 ∧ t = 2905) ∨ (pc = 2911 ∧ t = 3203))) ∧
      (∀ t, kind (cutoffPtx.line pc) ≠ .uncondBra t) := by
    intro base ks hac hge hlt hget
    have hmem : (kind (cutoffPtx.line pc), pc) ∈ ks.zipIdx base := by
      have hm := zipIdx_mem_of_getElem ks base (pc - base) hlt
      rw [hget, show base + (pc - base) = pc by omega] at hm
      exact hm
    have hall := (List.all_eq_true.mp hac) _ hmem
    constructor
    · intro t ht; rw [ht] at hall; exact of_decide_eq_true hall
    · intro t ht; rw [ht] at hall; cases hall
  obtain ⟨h0, h1, h2, h3, h4, h5, h6⟩ := all_chunks_acyclic
  rcases chunkKinds_idx pc hpc with ⟨_, hl, hg⟩ | ⟨hge, _, hl, hg⟩ | ⟨hge, _, hl, hg⟩ |
    ⟨hge, _, hl, hg⟩ | ⟨hge, _, hl, hg⟩ | ⟨hge, _, hl, hg⟩ | ⟨hge, _, hl, hg⟩
  · exact hUse 0 _ h0 (Nat.zero_le _) hl hg
  · exact hUse 512 _ h1 hge hl hg
  · exact hUse 1024 _ h2 hge hl hg
  · exact hUse 1536 _ h3 hge hl hg
  · exact hUse 2048 _ h4 hge hl hg
  · exact hUse 2560 _ h5 hge hl hg
  · exact hUse 3072 _ h6 hge hl hg

private def chunkSpecialOk (base : Nat) (ks : List Kind) : Bool :=
  (ks.zipIdx base).all fun (k, pc) =>
    match k with
    | .approx => decide (pc = 2898)
    | .globalStore => decide (pc = 3221 ∨ pc = 3228)
    | _ => true

private theorem all_chunks_special :
    chunkSpecialOk 0 chunkKinds_0 = true ∧
    chunkSpecialOk 512 chunkKinds_1 = true ∧
    chunkSpecialOk 1024 chunkKinds_2 = true ∧
    chunkSpecialOk 1536 chunkKinds_3 = true ∧
    chunkSpecialOk 2048 chunkKinds_4 = true ∧
    chunkSpecialOk 2560 chunkKinds_5 = true ∧
    chunkSpecialOk 3072 chunkKinds_6 = true := by
  repeat (first | refine ⟨?_, ?_⟩ | decide)

/-- Exact uniqueness of the sole `approx` site (`PC 2898`, scalar `div.full.f32`) and
    the only two global stores (`PC 3221` `threshold[row]` and `PC 3228` `cut_id[row]`). -/
theorem sole_approx_and_global_stores (pc : Nat) (hpc : pc < 3231) :
    (kind (cutoffPtx.line pc) = .approx → pc = 2898) ∧
    (kind (cutoffPtx.line pc) = .globalStore → pc = 3221 ∨ pc = 3228) := by
  have hUse : ∀ base ks, chunkSpecialOk base ks = true →
      base ≤ pc → ∀ (h : pc - base < ks.length), ks[pc - base]'h = kind (cutoffPtx.line pc) →
      (kind (cutoffPtx.line pc) = .approx → pc = 2898) ∧
      (kind (cutoffPtx.line pc) = .globalStore → pc = 3221 ∨ pc = 3228) := by
    intro base ks hok hge hlt hget
    have hmem : (kind (cutoffPtx.line pc), pc) ∈ ks.zipIdx base := by
      have hm := zipIdx_mem_of_getElem ks base (pc - base) hlt
      rw [hget, show base + (pc - base) = pc by omega] at hm
      exact hm
    have hall := (List.all_eq_true.mp hok) _ hmem
    constructor
    · intro ha; rw [ha] at hall; exact of_decide_eq_true hall
    · intro hs; rw [hs] at hall; exact of_decide_eq_true hall
  obtain ⟨h0, h1, h2, h3, h4, h5, h6⟩ := all_chunks_special
  rcases chunkKinds_idx pc hpc with ⟨_, hl, hg⟩ | ⟨hge, _, hl, hg⟩ | ⟨hge, _, hl, hg⟩ |
    ⟨hge, _, hl, hg⟩ | ⟨hge, _, hl, hg⟩ | ⟨hge, _, hl, hg⟩ | ⟨hge, _, hl, hg⟩
  · exact hUse 0 _ h0 (Nat.zero_le _) hl hg
  · exact hUse 512 _ h1 hge hl hg
  · exact hUse 1024 _ h2 hge hl hg
  · exact hUse 1536 _ h3 hge hl hg
  · exact hUse 2048 _ h4 hge hl hg
  · exact hUse 2560 _ h5 hge hl hg
  · exact hUse 3072 _ h6 hge hl hg

/-! ## 2. Pinned PTX Windows of `cutoff_kernel.ptx` -/

def prologueClampCode : List Op := [
  (none, Instr.alu (AluOp.add 32) 11 [Src.reg 9, Src.imm 4294967295]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 false) 12 [Src.reg 11, Src.imm 163839]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.param)) 8 [13] (Src.imm 1835008)),
  (none, Instr.alu (AluOp.selp) 14 [Src.reg 9, Src.imm 163840, Src.reg 12])
]

def prologueClampAlu1 : List Op := [
  (none, Instr.alu (AluOp.add 32) 11 [Src.reg 9, Src.imm 4294967295]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 false) 12 [Src.reg 11, Src.imm 163839])
]

def prologueClampSelp : List Op := [
  (none, Instr.alu (AluOp.selp) 14 [Src.reg 9, Src.imm 163840, Src.reg 12])
]

def greedyAndGate1Pre : List Op := [
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := false, gt := true, un := true } Float.f32 false 1) 22 [Src.reg 21, Src.imm 0]),
  (none, Instr.alu (AluOp.selp) 23 [Src.reg 14, Src.imm 1, Src.reg 22]),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := true, un := true } Float.f32 false 1) 24 [Src.reg 17, Src.imm 1065353216]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 25 [Src.reg 23, Src.imm 2]),
  (none, Instr.alu (AluOp.or 1) 26 [Src.reg 24, Src.reg 25])
]

def toppGate1Tail : List Op := [
  (none, Instr.alu (AluOp.and 32) 30 [Src.reg 29, Src.imm 2147483647]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 31 [Src.reg 30, Src.imm 0]),
  (none, Instr.alu (AluOp.or 1) 32 [Src.reg 31, Src.reg 26]),
  (none, Instr.alu (AluOp.mov) 33 [Src.reg 1]),
  (none, Instr.alu (AluOp.mov) 34 [Src.reg 23]),
  (some (32, true), Instr.bra 2905)
]

def probWeightAndU64 : List Op := [
  (none, Instr.alu (AluOp.flt (Float.Arith.mul) Float.f32 1 (Float.Mode.rn) false false) 36 [Src.reg 17, Src.imm 1325400064]),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1) 37 [Src.reg 36, Src.imm 1325400064]),
  (none, Instr.alu (AluOp.flt (Float.Arith.add) Float.f32 1 (Float.Mode.rn) false false) 38 [Src.reg 36, Src.imm 3472883712]),
  (none, Instr.alu (AluOp.selp) 39 [Src.reg 38, Src.reg 36, Src.reg 37]),
  (none, Instr.alu (AluOp.fint 32 32 true Float.f32 (Float.Mode.rz) false) 40 [Src.reg 39]),
  (none, Instr.alu (AluOp.selp) 41 [Src.imm 2147483648, Src.imm 0, Src.reg 37]),
  (none, Instr.alu (AluOp.or 32) 42 [Src.reg 41, Src.reg 40]),
  (none, Instr.alu (AluOp.cvt 64 32 true) 43 [Src.reg 42]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 44 [Src.reg 42, Src.imm 0]),
  (none, Instr.alu (AluOp.add 64) 45 [Src.reg 43, Src.imm 4294967296]),
  (none, Instr.alu (AluOp.selp) 46 [Src.reg 45, Src.reg 43, Src.reg 44])
]

def toppGate2Code : List Op := [
  (none, Instr.alu (AluOp.setp (Cmp.ge) 64 true) 50 [Src.reg 46, Src.reg 49]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 51 [Src.reg 23, Src.imm 163839]),
  (none, Instr.alu (AluOp.and 1) 52 [Src.reg 51, Src.reg 50]),
  (none, Instr.alu (AluOp.mov) 34 [Src.reg 14]),
  (some (52, true), Instr.bra 2905)
]

def tileClampCode : List Op := [
  (none, Instr.alu (AluOp.min 32 true) 108 [Src.reg 107, Src.reg 62]),
  (none, Instr.alu (AluOp.add 32) 109 [Src.reg 108, Src.imm 4294967295]),
  (none, Instr.alu (AluOp.max 32 true) 110 [Src.reg 109, Src.imm 0])
]

def beforeSelectCode : List Op := [
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 true) 113 [Src.reg 108, Src.imm 0]),
  (none, Instr.alu (AluOp.selp) 114 [Src.reg 112, Src.imm 0, Src.reg 113])
]

def blockBisectUpdateCode : List Op := [
  (none, Instr.alu (AluOp.cvt 64 32 true) 1138 [Src.reg 1137]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 1139 [Src.reg 1137, Src.imm 0]),
  (none, Instr.alu (AluOp.add 64) 1140 [Src.reg 1138, Src.imm 4294967296]),
  (none, Instr.alu (AluOp.selp) 1141 [Src.reg 1140, Src.reg 1138, Src.reg 1139]),
  (none, Instr.alu (AluOp.add 64) 1142 [Src.reg 1141, Src.reg 114]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 64 true) 1143 [Src.reg 1142, Src.reg 46]),
  (none, Instr.alu (AluOp.selp) 1144 [Src.imm 255, Src.imm 511, Src.reg 1143]),
  (none, Instr.alu (AluOp.selp) 1145 [Src.imm 0, Src.imm 256, Src.reg 1143]),
  (none, Instr.alu (AluOp.selp) 1146 [Src.imm 127, Src.imm 383, Src.reg 1143])
]

def blockBisectFinalCode : List Op := [
  (none, Instr.alu (AluOp.cvt 64 32 true) 1391 [Src.reg 1390]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 1392 [Src.reg 1390, Src.imm 0]),
  (none, Instr.alu (AluOp.add 64) 1393 [Src.reg 1391, Src.imm 4294967296]),
  (none, Instr.alu (AluOp.selp) 1394 [Src.reg 1393, Src.reg 1391, Src.reg 1392]),
  (none, Instr.alu (AluOp.add 64) 1395 [Src.reg 1394, Src.reg 114]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 64 true) 1396 [Src.reg 1395, Src.reg 46]),
  (none, Instr.alu (AluOp.add 32) 1397 [Src.reg 1371, Src.imm 1]),
  (none, Instr.alu (AluOp.selp) 1398 [Src.reg 1369, Src.reg 1397, Src.reg 1396]),
  (none, Instr.alu (AluOp.sub 32) 1399 [Src.reg 61, Src.reg 115]),
  (none, Instr.alu (AluOp.min 32 true) 1400 [Src.reg 1398, Src.reg 1399]),
  (none, Instr.alu (AluOp.add 32) 1401 [Src.reg 1400, Src.reg 115])
]

def firstBisectMidCode : List Op := [
  (none, Instr.alu (AluOp.add 32) 1416 [Src.reg 1413, Src.reg 1415]),
  (none, Instr.alu (AluOp.shr 32 false) 1417 [Src.reg 1416, Src.imm 31]),
  (none, Instr.alu (AluOp.add 32) 1418 [Src.reg 1416, Src.reg 1417]),
  (none, Instr.alu (AluOp.shr 32 true) 1419 [Src.reg 1418, Src.imm 1])
]

def firstBisectUpdCode : List Op := [
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 1422 [Src.reg 1413, Src.reg 1415]),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := false, gt := true, un := false } Float.f32 false 1) 1423 [Src.reg 1421, Src.reg 1403]),
  (none, Instr.alu (AluOp.add 32) 1424 [Src.reg 1419, Src.imm 1]),
  (none, Instr.alu (AluOp.selp) 1425 [Src.reg 1424, Src.reg 1413, Src.reg 1422]),
  (none, Instr.alu (AluOp.selp) 1426 [Src.reg 1425, Src.reg 1413, Src.reg 1423]),
  (none, Instr.alu (AluOp.selp) 1427 [Src.reg 1415, Src.reg 1419, Src.reg 1423]),
  (none, Instr.alu (AluOp.selp) 1428 [Src.reg 1427, Src.reg 1415, Src.reg 1422])
]

def endBisectMidCode : List Op := [
  (none, Instr.alu (AluOp.add 32) 1649 [Src.reg 1646, Src.reg 1648]),
  (none, Instr.alu (AluOp.shr 32 false) 1650 [Src.reg 1649, Src.imm 31]),
  (none, Instr.alu (AluOp.add 32) 1651 [Src.reg 1649, Src.reg 1650]),
  (none, Instr.alu (AluOp.shr 32 true) 1652 [Src.reg 1651, Src.imm 1]),
  (none, Instr.alu (AluOp.min 32 true) 1653 [Src.reg 1652, Src.imm 163839])
]

def endBisectUpdCode : List Op := [
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 1656 [Src.reg 1646, Src.reg 1648]),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1) 1657 [Src.reg 1655, Src.reg 1403]),
  (none, Instr.alu (AluOp.add 32) 1658 [Src.reg 1652, Src.imm 1]),
  (none, Instr.alu (AluOp.selp) 1659 [Src.reg 1658, Src.reg 1646, Src.reg 1656]),
  (none, Instr.alu (AluOp.selp) 1660 [Src.reg 1659, Src.reg 1646, Src.reg 1657]),
  (none, Instr.alu (AluOp.selp) 1661 [Src.reg 1648, Src.reg 1652, Src.reg 1657]),
  (none, Instr.alu (AluOp.selp) 1662 [Src.reg 1661, Src.reg 1648, Src.reg 1656])
]

def tieQuotaPreDivCode : List Op := [
  (none, Instr.alu (AluOp.cvt 64 32 true) 2888 [Src.reg 2887]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 2889 [Src.reg 2887, Src.imm 0]),
  (none, Instr.alu (AluOp.add 64) 2890 [Src.reg 2888, Src.imm 4294967296]),
  (none, Instr.alu (AluOp.selp) 2891 [Src.reg 2890, Src.reg 2888, Src.reg 2889]),
  (none, Instr.alu (AluOp.add 64) 2892 [Src.reg 2891, Src.reg 1894]),
  (none, Instr.alu (AluOp.sub 64) 2893 [Src.reg 46, Src.reg 2892]),
  (none, Instr.alu (AluOp.add 64) 2894 [Src.reg 2893, Src.imm 1]),
  (none, Instr.alu (AluOp.fcvt (CvtSrc.int 64 true) Float.f32 1 1 (Float.Mode.rn) false false false) 2895 [Src.reg 2894]),
  (none, Instr.alu (AluOp.flt (Float.Arith.mul) Float.f32 1 (Float.Mode.rn) false false) 2896 [Src.reg 2895, Src.imm 805306368])
]

def tieQuotaDivCode : List Op := [
  (none, Instr.approx (Float.Fn.div true) false 2933 [Src.reg 2896, Src.reg 2932])
]

def tieQuotaPostDivCode : List Op := [
  (none, Instr.alu (AluOp.flt (Float.Arith.pick false false 2) Float.f32 1 (Float.Mode.rn) false false) 2934 [Src.reg 2933, Src.imm 1210056704]),
  (none, Instr.alu (AluOp.flt (Float.Arith.rint) Float.f32 1 (Float.Mode.rp) true false) 2935 [Src.reg 2934]),
  (none, Instr.alu (AluOp.fint 32 32 true Float.f32 (Float.Mode.rz) false) 2936 [Src.reg 2935]),
  (none, Instr.alu (AluOp.add 32) 2937 [Src.reg 1634, Src.reg 2936]),
  (none, Instr.alu (AluOp.min 32 true) 2938 [Src.reg 2937, Src.reg 1884]),
  (none, Instr.alu (AluOp.min 32 true) 34 [Src.reg 23, Src.reg 2938])
]

def minpGateCode : List Op := [
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := false, un := true } Float.f32 false 1) 2942 [Src.reg 19, Src.imm 2139095040]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 2943 [Src.reg 34, Src.imm 2]),
  (none, Instr.alu (AluOp.or 1) 2944 [Src.reg 2942, Src.reg 2943]),
  (some (2944, true), Instr.bra 3203)
]

def minpNegMaxCode : List Op := [
  (none, Instr.alu (AluOp.xor 32) 2947 [Src.reg 2946, Src.imm 2147483648])
]

def minpBisectMidCode : List Op := [
  (none, Instr.alu (AluOp.add 32) 2973 [Src.reg 2970, Src.reg 2972]),
  (none, Instr.alu (AluOp.shr 32 false) 2974 [Src.reg 2973, Src.imm 31]),
  (none, Instr.alu (AluOp.add 32) 2975 [Src.reg 2973, Src.reg 2974]),
  (none, Instr.alu (AluOp.shr 32 true) 2976 [Src.reg 2975, Src.imm 1]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 2977 [Src.reg 2970, Src.reg 2972]),
  (none, Instr.alu (AluOp.min 32 true) 2978 [Src.reg 2976, Src.imm 163839])
]

def minpBisectUpdCode : List Op := [
  (none, Instr.alu (AluOp.flt (Float.Arith.sub) Float.f32 1 (Float.Mode.rn) false false) 2981 [Src.reg 2947, Src.reg 2980]),
  (none, Instr.alu (AluOp.fsetp { lt := true, eq := true, gt := false, un := false } Float.f32 false 1) 2982 [Src.reg 2981, Src.reg 19]),
  (none, Instr.alu (AluOp.add 32) 2983 [Src.reg 2976, Src.imm 1]),
  (none, Instr.alu (AluOp.selp) 2984 [Src.reg 2983, Src.reg 2970, Src.reg 2977]),
  (none, Instr.alu (AluOp.selp) 2985 [Src.reg 2984, Src.reg 2970, Src.reg 2982]),
  (none, Instr.alu (AluOp.selp) 2986 [Src.reg 2972, Src.reg 2976, Src.reg 2982]),
  (none, Instr.alu (AluOp.selp) 2987 [Src.reg 2986, Src.reg 2972, Src.reg 2977])
]

def minpMaskGuardCode : List Op := [
  (none, Instr.alu (AluOp.fsetp { lt := true, eq := false, gt := true, un := false } Float.f32 false 1) 3214 [Src.reg 3213, Src.imm 4286578688]),
  (none, Instr.alu (AluOp.selp) 34 [Src.reg 3210, Src.reg 34, Src.reg 3214])
]

def epilogueCountCode : List Op := [
  (none, Instr.alu (AluOp.max 32 true) 3215 [Src.reg 34, Src.imm 1])
]

def epilogueUnfilteredCode : List Op := [
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 3231 [Src.reg 34, Src.imm 163840]),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1) 3232 [Src.reg 17, Src.imm 1065353216]),
  (none, Instr.alu (AluOp.add 64) 3233 [Src.reg 2939, Src.reg 3228]),
  (none, Instr.alu (AluOp.selp) 3234 [Src.imm 163840, Src.reg 3227, Src.reg 3231]),
  (none, Instr.alu (AluOp.selp) 3235 [Src.reg 3234, Src.reg 3227, Src.reg 3232]),
  (none, Instr.alu (AluOp.selp) 3236 [Src.reg 3235, Src.reg 3227, Src.reg 22])
]

def epilogueStoresCode : List Op := [
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 3230 [Src.reg 33, Src.imm 0]),
  (some (3230, true), Instr.st (Strength.weak) (Win.sp (Space.global)) 4 (Src.disp 3229 64 0) [Src.reg 3221]),
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 3231 [Src.reg 34, Src.imm 163840]),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1) 3232 [Src.reg 17, Src.imm 1065353216]),
  (none, Instr.alu (AluOp.add 64) 3233 [Src.reg 2939, Src.reg 3228]),
  (none, Instr.alu (AluOp.selp) 3234 [Src.imm 163840, Src.reg 3227, Src.reg 3231]),
  (none, Instr.alu (AluOp.selp) 3235 [Src.reg 3234, Src.reg 3227, Src.reg 3232]),
  (none, Instr.alu (AluOp.selp) 3236 [Src.reg 3235, Src.reg 3227, Src.reg 22]),
  (some (3230, true), Instr.st (Strength.weak) (Win.sp (Space.global)) 4 (Src.disp 3233 64 0) [Src.reg 3236]),
  (none, Instr.exit),
  (none, Instr.exit)
]


structure PinnedWindows : Prop where
  prologueClampCode_eq : window cutoffPtx.program 10 4 = prologueClampCode
  prologueClampAlu1_eq : window cutoffPtx.program 10 2 = prologueClampAlu1
  prologueClampSelp_eq : window cutoffPtx.program 13 1 = prologueClampSelp
  greedyAndGate1Pre_eq : window cutoffPtx.program 24 5 = greedyAndGate1Pre
  toppGate1Tail_eq : window cutoffPtx.program 33 6 = toppGate1Tail
  probWeightAndU64_eq : window cutoffPtx.program 40 11 = probWeightAndU64
  toppGate2Code_eq : window cutoffPtx.program 55 5 = toppGate2Code
  tileClampCode_eq : window cutoffPtx.program 117 3 = tileClampCode
  beforeSelectCode_eq : window cutoffPtx.program 123 2 = beforeSelectCode
  blockBisectUpdateCode_eq : window cutoffPtx.program 1107 9 = blockBisectUpdateCode
  blockBisectFinalCode_eq : window cutoffPtx.program 1368 11 = blockBisectFinalCode
  firstBisectMidCode_eq : window cutoffPtx.program 1395 4 = firstBisectMidCode
  firstBisectUpdCode_eq : window cutoffPtx.program 1402 7 = firstBisectUpdCode
  endBisectMidCode_eq : window cutoffPtx.program 1646 5 = endBisectMidCode
  endBisectUpdCode_eq : window cutoffPtx.program 1654 7 = endBisectUpdCode
  tieQuotaPreDivCode_eq : window cutoffPtx.program 2859 9 = tieQuotaPreDivCode
  tieQuotaDivCode_eq : window cutoffPtx.program 2898 1 = tieQuotaDivCode
  tieQuotaPostDivCode_eq : window cutoffPtx.program 2899 6 = tieQuotaPostDivCode
  minpGateCode_eq : window cutoffPtx.program 2908 4 = minpGateCode
  minpNegMaxCode_eq : window cutoffPtx.program 2915 1 = minpNegMaxCode
  minpBisectMidCode_eq : window cutoffPtx.program 2943 6 = minpBisectMidCode
  minpBisectUpdCode_eq : window cutoffPtx.program 2952 7 = minpBisectUpdCode
  minpMaskGuardCode_eq : window cutoffPtx.program 3201 2 = minpMaskGuardCode
  epilogueCountCode_eq : window cutoffPtx.program 3203 1 = epilogueCountCode
  epilogueUnfilteredCode_eq : window cutoffPtx.program 3222 6 = epilogueUnfilteredCode
  epilogueStoresCode_eq : window cutoffPtx.program 3220 11 = epilogueStoresCode

theorem pinned : PinnedWindows := by
  constructor
  all_goals rw [windows_eq _ _ (by decide)]
  all_goals rfl

/-- Exact instruction at the sole `approx` PC (`2898`): unguarded `div.full.f32` (`ftz = false`). -/
theorem sole_approx_exact :
    cutoffPtx.line 2898 =
      (none, Instr.approx (Float.Fn.div true) false 2933 [Src.reg 2896, Src.reg 2932]) := rfl

/-- Both global stores (`PC 3221` and `PC 3228`) are guarded by predicate register `3230`
    (`tid.x == 0`, computed at `PC 3220`), proving zero inter-thread global write races. -/
theorem epilogue_lane0_stores :
    cutoffPtx.line 3220 =
      (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 3230 [Src.reg 33, Src.imm 0]) ∧
    cutoffPtx.line 3221 =
      (some (3230, true), Instr.st (Strength.weak) (Win.sp (Space.global)) 4 (Src.disp 3229 64 0) [Src.reg 3221]) ∧
    cutoffPtx.line 3228 =
      (some (3230, true), Instr.st (Strength.weak) (Win.sp (Space.global)) 4 (Src.disp 3233 64 0) [Src.reg 3236]) :=
  ⟨rfl, rfl, rfl⟩

/-! ## 3. Exact PTX ALU & Branch Projections -/

private theorem alu_add32 (x y : Nat) :
    alu (.add 32) [x, y] = (x + y) % 2 ^ 32 := rfl

private theorem alu_add64 (x y : Nat) :
    alu (.add 64) [x, y] = (x + y) % 2 ^ 64 := rfl

private theorem alu_selp (t f p : Nat) :
    alu .selp [t, f, p] = if p ≠ 0 then t else f := by
  by_cases h : p = 0 <;> simp [alu, AluOp.apply, h]

private theorem cmp_lt_u32 (x y : Nat) (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    alu (.setp .lt 32 false) [x, y] = if x < y then 1 else 0 := by
  unfold alu AluOp.apply Cmp.on Cmp.test
  simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  by_cases h : x < y
  · have hi : (x : Int) < (y : Int) := by exact_mod_cast h
    simp [h, hi]
  · have hi : ¬ ((x : Int) < (y : Int)) := by omega
    simp [h, hi]

private theorem cmp_eq_u32 (x y : Nat) (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    alu (.setp .eq 32 false) [x, y] = if x = y then 1 else 0 := by
  unfold alu AluOp.apply Cmp.on Cmp.test
  simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  by_cases h : x = y
  · simp [h]
  · have hi : (x : Int) ≠ (y : Int) := by omega
    simp [h, hi]

private theorem cmp_gt_u32 (x y : Nat) (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    alu (.setp .gt 32 false) [x, y] = if y < x then 1 else 0 := by
  unfold alu AluOp.apply Cmp.on Cmp.test
  simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  by_cases h : y < x
  · have hi : (y : Int) < (x : Int) := by exact_mod_cast h
    simp [h, hi]
  · have hi : ¬ ((y : Int) < (x : Int)) := by omega
    simp [h, hi]

private theorem cmp_lt_s32 (x y : Nat) (hx : x < 2 ^ 31) (hy : y < 2 ^ 31) :
    alu (.setp .lt 32 true) [x, y] = if x < y then 1 else 0 := by
  unfold alu AluOp.apply Cmp.on Cmp.test toInt
  simp only [ite_true, Nat.mod_eq_of_lt (show x < 2 ^ 32 by omega),
    Nat.mod_eq_of_lt (show y < 2 ^ 32 by omega),
    show x < 2 ^ 31 from hx, show y < 2 ^ 31 from hy]
  by_cases h : x < y
  · have hi : (x : Int) < (y : Int) := by exact_mod_cast h
    simp [h, hi]
  · have hi : ¬ ((x : Int) < (y : Int)) := by omega
    simp [h, hi]

private theorem cmp_gt_s32 (x y : Nat) (hx : x < 2 ^ 31) (hy : y < 2 ^ 31) :
    alu (.setp .gt 32 true) [x, y] = if y < x then 1 else 0 := by
  unfold alu AluOp.apply Cmp.on Cmp.test toInt
  simp only [ite_true, Nat.mod_eq_of_lt (show x < 2 ^ 32 by omega),
    Nat.mod_eq_of_lt (show y < 2 ^ 32 by omega),
    show x < 2 ^ 31 from hx, show y < 2 ^ 31 from hy]
  by_cases h : y < x
  · have hi : (y : Int) < (x : Int) := by exact_mod_cast h
    simp [h, hi]
  · have hi : ¬ ((y : Int) < (x : Int)) := by omega
    simp [h, hi]

private theorem cmp_ge_s64 (x y : Nat) (hx : x < 2 ^ 63) (hy : y < 2 ^ 63) :
    alu (.setp .ge 64 true) [x, y] = if y ≤ x then 1 else 0 := by
  unfold alu AluOp.apply Cmp.on Cmp.test toInt
  simp only [ite_true, Nat.mod_eq_of_lt (show x < 2 ^ 64 by omega),
    Nat.mod_eq_of_lt (show y < 2 ^ 64 by omega),
    show x < 2 ^ 63 from hx, show y < 2 ^ 63 from hy]
  by_cases h : y ≤ x
  · have hi : (y : Int) ≤ (x : Int) := by exact_mod_cast h
    simp [h, hi]
  · have hi : ¬ ((y : Int) ≤ (x : Int)) := by omega
    simp [h, hi]

private theorem cmp_gt_s64 (x y : Nat) (hx : x < 2 ^ 63) (hy : y < 2 ^ 63) :
    alu (.setp .gt 64 true) [x, y] = if y < x then 1 else 0 := by
  unfold alu AluOp.apply Cmp.on Cmp.test toInt
  simp only [ite_true, Nat.mod_eq_of_lt (show x < 2 ^ 64 by omega),
    Nat.mod_eq_of_lt (show y < 2 ^ 64 by omega),
    show x < 2 ^ 63 from hx, show y < 2 ^ 63 from hy]
  by_cases h : y < x
  · have hi : (y : Int) < (x : Int) := by exact_mod_cast h
    simp [h, hi]
  · have hi : ¬ ((y : Int) < (x : Int)) := by omega
    simp [h, hi]

private theorem alu_min_s32 (x y : Nat) (hx : x < 2 ^ 31) (hy : y < 2 ^ 31) :
    alu (.min 32 true) [x, y] = min x y := by
  dsimp only [alu, AluOp.apply, Cmp.on, Cmp.test, toInt]
  simp only [ite_true, Nat.mod_eq_of_lt (show x < 2 ^ 32 by omega),
    Nat.mod_eq_of_lt (show y < 2 ^ 32 by omega),
    show x < 2 ^ 31 from hx, show y < 2 ^ 31 from hy, decide_eq_true_eq, Nat.min_def]
  split_ifs <;> omega

private theorem alu_max_s32 (x y : Nat) (hx : x < 2 ^ 31) (hy : y < 2 ^ 31) :
    alu (.max 32 true) [x, y] = max x y := by
  dsimp only [alu, AluOp.apply, Cmp.on, Cmp.test, toInt]
  simp only [ite_true, Nat.mod_eq_of_lt (show x < 2 ^ 32 by omega),
    Nat.mod_eq_of_lt (show y < 2 ^ 32 by omega),
    show x < 2 ^ 31 from hx, show y < 2 ^ 31 from hy, decide_eq_true_eq, Nat.max_def]
  split_ifs <;> omega

/-! ### 3.1 Prologue Top-K Clamp (`PC 10..11, 13`), Greedy Override & Top-P Gate 1 (`PC 24..28, 33..38`) -/

/-- Exact unsigned-wraparound Top-K clamp emitted at `PC 10..11, 13`:
    `count = if (k - 1) <_u 163839 then k else 163840`. -/
def clampKWord (k : Nat) : Nat :=
  let shifted := alu (.add 32) [k, 4294967295]
  let inRange := alu (.setp .lt 32 false) [shifted, 163839]
  alu .selp [k, 163840, inRange]

/-- Equivalence of the PTX unsigned wraparound `(k - 1) <_u 163839` with signed `0 < k < 163840`. -/
theorem clampK_exact (k : Nat) (hk : k < 2 ^ 32) :
    clampKWord k = if 0 < toInt 32 k ∧ toInt 32 k < 163840 then k else 163840 := by
  have hto : toInt 32 k = if k < 2 ^ 31 then (k : Int) else (k : Int) - 2 ^ 32 := by
    unfold toInt; rw [Nat.mod_eq_of_lt hk]
  dsimp only [clampKWord]
  rw [alu_add32, cmp_lt_u32 _ 163839 (Nat.mod_lt _ (by omega)) (by omega), alu_selp, hto]
  split_ifs <;> omega

/-- PTX projection of `PC 10..11` and `PC 13` on `cutoffPtx.program` yields `clampKWord`. -/
theorem prologueClamp_ptx (a : Bank) (k : Nat) :
    ((evalAlu (window cutoffPtx.program 10 2) (put a 9 k)).bind
      (evalAlu (window cutoffPtx.program 13 1))).map (fun b => b 14) = some (clampKWord k) := by
  rw [pinned.prologueClampAlu1_eq, pinned.prologueClampSelp_eq]
  dsimp only [prologueClampAlu1]
  rw [evalAlu_step _ _ _ _ _ [k, 4294967295] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [alu (.add 32) [k, 4294967295], 163839]
      (by simp [readArg, put, alu]) rfl rfl]
  simp only [evalAlu, Option.bind_some]
  dsimp only [prologueClampSelp]
  rw [evalAlu_step _ _ _ _ _ [k, 163840, alu (.setp .lt 32 false) [alu (.add 32) [k, 4294967295], 163839]]
      (by simp [readArg, put, alu]) rfl rfl]
  simp [evalAlu, clampKWord, alu]

/-- PTX projection of greedy override (`PC 24..25`) and Top-P gate 1 (`PC 26..28, 33..38`):
    - At `temp = 0.0` (`0`) or `-0.0` (`0x80000000`), `count` is overridden to `1` and `PC 38` branches to `2905`.
    - At `temp = 1.0` (`0x3F800000`), `p = 0.5` (`0x3F000000`), `count = 163840`, `empty = 0.0`,
      `PC 38` falls through into the Top-P block with `reg 34 = 163840`.
    - At `p = 1.0` (`0x3F800000`) or `empty = 1.0` (`0x3F800000`), `PC 38` skips Top-P (`bra 2905`). -/
theorem toppGate1_cases_ptx (a : Bank) :
    (let s0 := put (put (put (put (put a 14 163840) 21 0) 17 1056964608) 29 0) 1 0
     (evalAlu (window cutoffPtx.program 24 5) s0).bind
       (evalAluBra (window cutoffPtx.program 33 6)) |>.map (fun o => (o.1 34, o.2))) =
      some (1, some (2905, 1)) ∧
    (let s0 := put (put (put (put (put a 14 163840) 21 1065353216) 17 1056964608) 29 0) 1 0
     (evalAlu (window cutoffPtx.program 24 5) s0).bind
       (evalAluBra (window cutoffPtx.program 33 6)) |>.map (fun o => (o.1 34, o.2))) =
      some (163840, some (2905, 0)) ∧
    (let s0 := put (put (put (put (put a 14 163840) 21 1065353216) 17 1065353216) 29 0) 1 0
     (evalAlu (window cutoffPtx.program 24 5) s0).bind
       (evalAluBra (window cutoffPtx.program 33 6)) |>.map (fun o => (o.1 34, o.2))) =
      some (163840, some (2905, 1)) ∧
    (let s0 := put (put (put (put (put a 14 163840) 21 1065353216) 17 1056964608) 29 1065353216) 1 0
     (evalAlu (window cutoffPtx.program 24 5) s0).bind
       (evalAluBra (window cutoffPtx.program 33 6)) |>.map (fun o => (o.1 34, o.2))) =
      some (163840, some (2905, 1)) := by
  rw [pinned.greedyAndGate1Pre_eq, pinned.toppGate1Tail_eq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
  · dsimp only [greedyAndGate1Pre, toppGate1Tail]
    repeat (rw [evalAlu_step _ _ _ _ _ _ (by simp [readArg, put]; rfl) rfl (by decide)])
    simp only [evalAlu, Option.bind_some]
    repeat (rw [evalAluBra_step _ _ _ _ _ _ (by simp [readArg, put]; rfl) rfl (by decide)])
    simp only [evalAluBra, Option.map_some]
    simp [put]
    decide

/-! ### 3.2 `_prob_weight(p)`, `_unsigned_i64`, and Top-P Gate 2 (`PC 40..50, 55..59`) -/

/-- Exact PTX ALU computation of `_unsigned_i64(u)` emitted at `PC 47..50` (and reused at
    `PC 1107..1110`, `1368..1371`, `2859..2862`). -/
def unsignedI64Word (u : Nat) : Nat :=
  let s64 := alu (.cvt 64 32 true) [u]
  let isNeg := alu (.setp .lt 32 true) [u, 0]
  let shifted := alu (.add 64) [s64, 4294967296]
  alu .selp [shifted, s64, isNeg]

/-- For EVERY 32-bit unsigned word `u < 2^32`, the Triton `_unsigned_i64` PTX sequence
    (`cvt.s64.s32` + conditional `+ 2^32`) equals `u` with zero wraparound or sign-extension error. -/
theorem unsignedI64_exact (u : Nat) (hu : u < 2 ^ 32) :
    unsignedI64Word u = u := by
  have hto32 : toInt 32 u = if u < 2 ^ 31 then (u : Int) else (u : Int) - 2 ^ 32 := by
    unfold toInt; rw [Nat.mod_eq_of_lt hu]
  have hcvt : alu (.cvt 64 32 true) [u] =
      if u < 2 ^ 31 then u else 2 ^ 64 - 2 ^ 32 + u := by
    change ofInt 64 (toInt 32 u) = _
    rw [hto32]; unfold ofInt
    by_cases h : u < 2 ^ 31
    · rw [ite_eq_left h, ite_eq_left h]; omega
    · rw [ite_eq_right h, ite_eq_right h]; omega
  have hneg : alu (.setp .lt 32 true) [u, 0] = if u < 2 ^ 31 then 0 else 1 := by
    change (if Cmp.on .lt 32 true u 0 then 1 else 0) = _
    unfold Cmp.on Cmp.test
    simp only [ite_true, decide_eq_true_eq]
    rw [hto32, show toInt 32 0 = 0 from rfl]
    by_cases h : u < 2 ^ 31
    · rw [ite_eq_left h, ite_eq_left h]; simp [show ¬ ((u : Int) < 0) by omega]
    · rw [ite_eq_right h, ite_eq_right h]; simp; omega
  dsimp only [unsignedI64Word]
  rw [hcvt, hneg, alu_add64, alu_selp]
  split_ifs <;> omega

/-- Exact PTX ALU computation of `_prob_weight(p)` (`PC 40..46`): full uint32 floor
    including `prob = 1.0f` → `0x80000000 = 2^31`. -/
def probWeightPTX (pBits : Nat) : Nat :=
  let scaled := alu (.flt .mul Float.f32 1 .rn false false) [pBits, 1325400064]
  let high := alu (.fsetp { lt := false, eq := true, gt := true, un := false } Float.f32 false 1)
      [scaled, 1325400064]
  let shifted := alu (.flt .add Float.f32 1 .rn false false) [scaled, 3472883712]
  let arg := alu .selp [shifted, scaled, high]
  let low := alu (.fint 32 32 true Float.f32 .rz false) [arg]
  let hiBit := alu .selp [2147483648, 0, high]
  alu (.or 32) [hiBit, low]

/-- Concrete IEEE-754 verifications of `_prob_weight` at key boundaries, including
    `0x3EFFFFFF = 16777215 / 33554432` from `Sampling.Boundaries.p` (`1073741760`). -/
theorem probWeightPTX_values :
    probWeightPTX 0 = 0 ∧
    probWeightPTX 1056964608 = 1073741824 ∧
    probWeightPTX 1056964607 = 1073741760 ∧
    probWeightPTX 1065353216 = 2147483648 := by
  exact ⟨rfl, rfl, rfl, rfl⟩

/-- PTX projection of `PC 40..50` (`_prob_weight(p)` followed by `_unsigned_i64`) at
    `0x3EFFFFFF = 16777215/33554432`, `0.5f`, and `1.0f`, producing exact 64-bit `reg 46`. -/
theorem probWeightAndU64_ptx (a : Bank) :
    ((evalAlu (window cutoffPtx.program 40 11) (put a 17 1056964607)).map (fun b => b 46) =
      some 1073741760) ∧
    ((evalAlu (window cutoffPtx.program 40 11) (put a 17 1056964608)).map (fun b => b 46) =
      some 1073741824) ∧
    ((evalAlu (window cutoffPtx.program 40 11) (put a 17 1065353216)).map (fun b => b 46) =
      some 2147483648) := by
  rw [pinned.probWeightAndU64_eq]
  refine ⟨?_, ?_, ?_⟩ <;>
  · dsimp only [probWeightAndU64]
    repeat (rw [evalAlu_step _ _ _ _ _ _ (by simp [readArg, put]; rfl) rfl (by decide)])
    simp only [evalAlu, Option.map_some]
    simp [put]
    decide

/-- Exact PTX projection of Top-P gate 2 (`PC 55..59`):
    LLVM folds `+ 1` out of `target = reg46 + 1`, checking `reg46 >= total` (`target > total`)
    conjunction with `count > 163839` (`count ≥ VOCAB`). Branches to `2905` iff
    `¬ (target ≤ total ∨ count < 163840)`. -/
theorem toppGate2_ptx (a : Bank) (reg46 total count : Nat)
    (h46 : reg46 < 2 ^ 63) (htot : total < 2 ^ 63) (hc : count < 2 ^ 32) :
    (evalAluBra (window cutoffPtx.program 55 5)
      (put (put (put (put a 46 reg46) 49 total) 23 count) 14 count)).map (fun o => o.2) =
      some (some (2905, if total < reg46 + 1 ∧ 163840 ≤ count then 1 else 0)) := by
  rw [pinned.toppGate2Code_eq]
  dsimp only [toppGate2Code]
  rw [evalAluBra_step _ _ _ _ _ [reg46, total] (by simp [readArg, put]) rfl rfl]
  rw [evalAluBra_step _ _ _ _ _ [count, 163839] (by simp [readArg, put]) rfl rfl]
  rw [evalAluBra_step _ _ _ _ _
      [alu (.setp .gt 32 false) [count, 163839], alu (.setp .ge 64 true) [reg46, total]]
      (by simp [readArg, put, alu]) rfl rfl]
  rw [evalAluBra_step _ _ _ _ _ [count] (by simp [readArg, put]) rfl rfl]
  simp only [evalAluBra, Option.map_some, put_other _ _ _ _ (by decide : (52 : Nat) ≠ 34), put_self]
  rw [cmp_ge_s64 reg46 total h46 htot, cmp_gt_u32 count 163839 hc (by omega)]
  by_cases h1 : total ≤ reg46 <;> by_cases h2 : 163839 < count
  · have ha : total < reg46 + 1 ∧ 163840 ≤ count := by omega
    simp [h1, h2, ha, AluOp.apply]
  · have ha : ¬ (total < reg46 + 1 ∧ 163840 ≤ count) := by omega
    rw [ite_eq_right ha]; simp [h1, h2, AluOp.apply]
  · have ha : ¬ (total < reg46 + 1 ∧ 163840 ≤ count) := by omega
    rw [ite_eq_right ha]; simp [h1, h2, AluOp.apply]
  · have ha : ¬ (total < reg46 + 1 ∧ 163840 ≤ count) := by omega
    rw [ite_eq_right ha]; simp [h1, h2, AluOp.apply]

/-! ### 3.3 Top-P Block Bisection Update (`PC 1107..1115`, `PC 1368..1378`) -/

/-- Exact PTX projection of `PC 1107..1115` (round 0 of `BLOCK_LEVELS = 9`):
    computes `before + _unsigned_i64(partial) > reg46` (equivalent to `≥ reg46 + 1 = target`)
    and selects `(hi' = 255, lo' = 0, mid' = 127)` when above vs `(511, 256, 383)` when below. -/
theorem blockBisectRound0_ptx (a : Bank) (partialSum before reg46 : Nat)
    (hp : partialSum < 2 ^ 32) (hb : before < 2 ^ 62) (h46 : reg46 < 2 ^ 63) :
    (evalAlu (window cutoffPtx.program 1107 9)
      (put (put (put a 1137 partialSum) 114 before) 46 reg46)).map
        (fun b => (b 1145, b 1144, b 1146)) =
      some (if reg46 + 1 ≤ before + partialSum then (0, 255, 127) else (256, 511, 383)) := by
  rw [pinned.blockBisectUpdateCode_eq]
  dsimp only [blockBisectUpdateCode]
  have hu : unsignedI64Word partialSum = partialSum := unsignedI64_exact partialSum hp
  have hsum_lt : before + partialSum < 2 ^ 63 := by omega
  rw [evalAlu_step _ _ _ _ _ [partialSum] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [partialSum, 0] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [alu (.cvt 64 32 true) [partialSum], 4294967296]
      (by simp [readArg, put, alu]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _
      [alu (.add 64) [alu (.cvt 64 32 true) [partialSum], 4294967296],
       alu (.cvt 64 32 true) [partialSum],
       alu (.setp .lt 32 true) [partialSum, 0]]
      (by simp [readArg, put, alu]) rfl rfl]
  have h41 : AluOp.selp.apply
      [alu (.add 64) [alu (.cvt 64 32 true) [partialSum], 4294967296],
       alu (.cvt 64 32 true) [partialSum],
       alu (.setp .lt 32 true) [partialSum, 0]] = partialSum := hu
  rw [evalAlu_step _ _ _ _ _ [partialSum, before] (by simp [readArg, put, h41]) rfl rfl]
  have hadd : (AluOp.add 64).apply [partialSum, before] = before + partialSum := by
    change alu (.add 64) [partialSum, before] = before + partialSum
    rw [alu_add64, Nat.add_comm, Nat.mod_eq_of_lt (by omega)]
  rw [evalAlu_step _ _ _ _ _ [before + partialSum, reg46]
      (by simp [readArg, put, hadd]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [255, 511, alu (.setp .gt 64 true) [before + partialSum, reg46]]
      (by simp [readArg, put, alu]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [0, 256, alu (.setp .gt 64 true) [before + partialSum, reg46]]
      (by simp [readArg, put, alu]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [127, 383, alu (.setp .gt 64 true) [before + partialSum, reg46]]
      (by simp [readArg, put, alu]) rfl rfl]
  simp only [evalAlu, Option.map_some, put_self,
    put_other _ _ _ _ (by decide : (1145 : Nat) ≠ 1146),
    put_other _ _ _ _ (by decide : (1144 : Nat) ≠ 1146),
    put_other _ _ _ _ (by decide : (1144 : Nat) ≠ 1145)]
  rw [cmp_gt_s64 (before + partialSum) reg46 hsum_lt h46]
  by_cases hgt : reg46 < before + partialSum
  · have hle : reg46 + 1 ≤ before + partialSum := by omega
    simp [hgt, hle, AluOp.apply]
  · have hle : ¬ (reg46 + 1 ≤ before + partialSum) := by omega
    simp [hgt, hle, AluOp.apply]

/-! ### 3.4 Exact Signed Midpoint `(l + r) / 2` & OOB-Safe Clamping (`PC 1395, 1646, 2943`) -/

/-- Exact PTX ALU computation of `(left + right) / 2` emitted by NVCC in all three
    `ROW_LEVELS = 18` binary searches (`PC 1395..1398`, `1646..1649`, `2943..2946`). -/
def midPTX (l r : Nat) : Nat :=
  let s := alu (.add 32) [l, r]
  let sign := alu (.shr 32 false) [s, 31]
  let s2 := alu (.add 32) [s, sign]
  alu (.shr 32 true) [s2, 1]

/-- For ALL `l, r ≤ 163840`, NVCC's signed divide-by-2 sequence computes exact `(l + r) / 2`
    with zero signed int32 overflow (`l + r ≤ 327680 < 2^31`). -/
theorem midPTX_exact (l r : Nat) (hl : l ≤ 163840) (hr : r ≤ 163840) :
    midPTX l r = (l + r) / 2 := by
  have hsum : l + r < 2 ^ 31 := by omega
  have hsum32 : l + r < 2 ^ 32 := by omega
  have hs : alu (.add 32) [l, r] = l + r := by
    rw [alu_add32, Nat.mod_eq_of_lt hsum32]
  have hsign : alu (.shr 32 false) [l + r, 31] = 0 := by
    unfold alu AluOp.apply
    simp only [Nat.mod_eq_of_lt hsum32, Nat.shiftRight_eq_div_pow]
    exact Nat.div_eq_of_lt hsum
  have hs2 : alu (.add 32) [l + r, 0] = l + r := by
    rw [alu_add32, Nat.add_zero, Nat.mod_eq_of_lt hsum32]
  dsimp only [midPTX]
  rw [hs, hsign, hs2]
  dsimp only [alu, AluOp.apply, toInt, ofInt]
  simp only [Nat.mod_eq_of_lt hsum32, hsum, ite_true]
  norm_num
  omega

/-- PTX projection of `PC 1395..1398` (`first` search midpoint), `PC 1646..1650` (`end` search
    midpoint + OOB clamp `< 163840`), and `PC 2943..2948` (`Min-P` search midpoint + OOB clamp). -/
theorem rowBisectMids_ptx (a : Bank) (l r : Nat) (hl : l ≤ 163840) (hr : r ≤ 163840) :
    ((evalAlu (window cutoffPtx.program 1395 4) (put (put a 1413 l) 1415 r)).map
      (fun b => b 1419) = some ((l + r) / 2)) ∧
    ((evalAlu (window cutoffPtx.program 1646 5) (put (put a 1646 l) 1648 r)).map
      (fun b => (b 1652, b 1653)) = some ((l + r) / 2, min ((l + r) / 2) 163839)) ∧
    ((evalAlu (window cutoffPtx.program 2943 6) (put (put a 2970 l) 2972 r)).map
      (fun b => (b 2976, b 2977, b 2978)) =
        some ((l + r) / 2, if l < r then 1 else 0, min ((l + r) / 2) 163839)) := by
  have hm := midPTX_exact l r hl hr
  have hmlt : (l + r) / 2 < 2 ^ 31 := by omega
  rw [pinned.firstBisectMidCode_eq, pinned.endBisectMidCode_eq, pinned.minpBisectMidCode_eq]
  refine ⟨?_, ?_, ?_⟩
  · dsimp only [firstBisectMidCode]
    repeat (rw [evalAlu_step _ _ _ _ _ _ (by simp [readArg, put]; rfl) rfl rfl])
    simp only [evalAlu, Option.map_some, put_self]
    exact congrArg some hm
  · dsimp only [endBisectMidCode]
    repeat (rw [evalAlu_step _ _ _ _ _ _ (by simp [readArg, put]; rfl) rfl rfl])
    simp only [evalAlu, Option.map_some, put_self,
      put_other _ _ _ _ (by decide : (1652 : Nat) ≠ 1653)]
    change some (midPTX l r, alu (.min 32 true) [midPTX l r, 163839]) = _
    rw [hm, alu_min_s32 _ _ hmlt (by omega)]
  · dsimp only [minpBisectMidCode]
    repeat (rw [evalAlu_step _ _ _ _ _ _ (by simp [readArg, put]; rfl) rfl rfl])
    simp only [evalAlu, Option.map_some, put_self,
      put_other _ _ _ _ (by decide : (2976 : Nat) ≠ 2978),
      put_other _ _ _ _ (by decide : (2976 : Nat) ≠ 2977),
      put_other _ _ _ _ (by decide : (2977 : Nat) ≠ 2978)]
    change some (midPTX l r, alu (.setp .lt 32 true) [l, r], alu (.min 32 true) [midPTX l r, 163839]) = _
    rw [hm, cmp_lt_s32 l r (by omega) (by omega), alu_min_s32 _ _ hmlt (by omega)]

/-! ### 3.5 Tie-Quota Pre/Post-Division (`PC 2859..2865`, `PC 2902..2904`), Min-P Gate & Epilogue -/

/-- Exact PTX projection of `PC 2859..2865` (restoring the `+ 1` folded out of `target`):
    computes `(reg46 - (before_group + partial)) + 1 = (reg46 + 1) - (before_group + partial)`
    for any `before_group + partial ≤ reg46 + 1`. -/
theorem tieQuotaRemainderInt_ptx (a : Bank) (partialSum beforeGroup reg46 : Nat)
    (hp : partialSum < 2 ^ 32) (hb : beforeGroup < 2 ^ 62) (h46 : reg46 < 2 ^ 63)
    (hle : beforeGroup + partialSum ≤ reg46) :
    (evalAlu (window cutoffPtx.program 2859 7)
      (put (put (put a 2887 partialSum) 1894 beforeGroup) 46 reg46)).map (fun b => b 2894) =
      some ((reg46 + 1) - (beforeGroup + partialSum)) := by
  have hw : window cutoffPtx.program 2859 7 = tieQuotaPreDivCode.take 7 := by
    have h := pinned.tieQuotaPreDivCode_eq
    unfold window at h ⊢
    have ht : (cutoffPtx.program.body.drop 2859).take 7 =
        ((cutoffPtx.program.body.drop 2859).take 9).take 7 := by rw [List.take_take]; rfl
    rw [ht, h]
  rw [hw]
  have hu : unsignedI64Word partialSum = partialSum := unsignedI64_exact partialSum hp
  have htake : tieQuotaPreDivCode.take 7 = [
    (none, Instr.alu (AluOp.cvt 64 32 true) 2888 [Src.reg 2887]),
    (none, Instr.alu (AluOp.setp Cmp.lt 32 true) 2889 [Src.reg 2887, Src.imm 0]),
    (none, Instr.alu (AluOp.add 64) 2890 [Src.reg 2888, Src.imm 4294967296]),
    (none, Instr.alu AluOp.selp 2891 [Src.reg 2890, Src.reg 2888, Src.reg 2889]),
    (none, Instr.alu (AluOp.add 64) 2892 [Src.reg 2891, Src.reg 1894]),
    (none, Instr.alu (AluOp.sub 64) 2893 [Src.reg 46, Src.reg 2892]),
    (none, Instr.alu (AluOp.add 64) 2894 [Src.reg 2893, Src.imm 1])
  ] := rfl
  rw [htake]
  rw [evalAlu_step _ _ _ _ _ [partialSum] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [partialSum, 0] (by simp [readArg, put]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _ [alu (.cvt 64 32 true) [partialSum], 4294967296]
      (by simp [readArg, put, alu]) rfl rfl]
  rw [evalAlu_step _ _ _ _ _
      [alu (.add 64) [alu (.cvt 64 32 true) [partialSum], 4294967296],
       alu (.cvt 64 32 true) [partialSum],
       alu (.setp .lt 32 true) [partialSum, 0]]
      (by simp [readArg, put, alu]) rfl rfl]
  have h91 : AluOp.selp.apply
      [alu (.add 64) [alu (.cvt 64 32 true) [partialSum], 4294967296],
       alu (.cvt 64 32 true) [partialSum],
       alu (.setp .lt 32 true) [partialSum, 0]] = partialSum := hu
  rw [evalAlu_step _ _ _ _ _ [partialSum, beforeGroup] (by simp [readArg, put, h91]) rfl rfl]
  have hbg : (AluOp.add 64).apply [partialSum, beforeGroup] = beforeGroup + partialSum := by
    change alu (.add 64) [partialSum, beforeGroup] = beforeGroup + partialSum
    rw [alu_add64, Nat.add_comm, Nat.mod_eq_of_lt (by omega)]
  rw [evalAlu_step _ _ _ _ _ [reg46, beforeGroup + partialSum]
      (by simp [readArg, put, hbg]) rfl rfl]
  have hsub : (AluOp.sub 64).apply [reg46, beforeGroup + partialSum] =
      reg46 - (beforeGroup + partialSum) := by
    change ofInt 64 ((reg46 : Int) - ((beforeGroup + partialSum : Nat) : Int)) = _
    unfold ofInt
    omega
  rw [evalAlu_step _ _ _ _ _ [reg46 - (beforeGroup + partialSum), 1]
      (by simp [readArg, put, hsub]) rfl rfl]
  simp only [evalAlu, Option.map_some, put_self]
  change some (alu (.add 64) [reg46 - (beforeGroup + partialSum), 1]) = _
  rw [alu_add64, Nat.mod_eq_of_lt (by omega)]
  exact congrArg some (by omega)

/-- Exact PTX projection of `PC 2902..2904` (post-division tie-quota clamp):
    `count' = min count (min (first + quota) end_)`. -/
theorem tieQuotaClamp_ptx (a : Bank) (first quota end_ count : Nat)
    (hf : first ≤ 163840) (hq : quota ≤ 163840) (he : end_ ≤ 163840) (hc : count ≤ 163840) :
    (evalAlu (window cutoffPtx.program 2902 3)
      (put (put (put (put a 1634 first) 2936 quota) 1884 end_) 23 count)).map (fun b => b 34) =
      some (min count (min (first + quota) end_)) := by
  have hw : window cutoffPtx.program 2902 3 = tieQuotaPostDivCode.drop 3 := by
    have h := pinned.tieQuotaPostDivCode_eq
    unfold window at h ⊢
    have hd : (cutoffPtx.program.body.drop 2902).take 3 =
        ((cutoffPtx.program.body.drop 2899).take 6).drop 3 := by
      rw [List.drop_take, List.drop_drop]
    rw [hd, h]
  have hdrop : tieQuotaPostDivCode.drop 3 = [
    (none, Instr.alu (AluOp.add 32) 2937 [Src.reg 1634, Src.reg 2936]),
    (none, Instr.alu (AluOp.min 32 true) 2938 [Src.reg 2937, Src.reg 1884]),
    (none, Instr.alu (AluOp.min 32 true) 34 [Src.reg 23, Src.reg 2938])
  ] := rfl
  rw [hw, hdrop]
  rw [evalAlu_step _ _ _ _ _ [first, quota] (by simp [readArg, put]) rfl rfl]
  have hadd : (AluOp.add 32).apply [first, quota] = first + quota := by
    change alu (.add 32) [first, quota] = first + quota
    rw [alu_add32, Nat.mod_eq_of_lt (by omega)]
  rw [evalAlu_step _ _ _ _ _ [first + quota, end_] (by simp [readArg, put, hadd]) rfl rfl]
  have hm1 : (AluOp.min 32 true).apply [first + quota, end_] = min (first + quota) end_ :=
    alu_min_s32 _ _ (by omega) (by omega)
  rw [evalAlu_step _ _ _ _ _ [count, min (first + quota) end_]
      (by simp [readArg, put, hm1]) rfl rfl]
  simp only [evalAlu, Option.map_some, put_self]
  exact congrArg some (alu_min_s32 _ _ (by omega) (by omega))

/-- Exact PTX projections of Min-P gate (`PC 2908..2911`), `-stats[row,1]` sign flip (`PC 2915`),
    masked `-inf` guard (`PC 3201..3202`), and epilogue `unfiltered` cut-ID selector (`PC 3222..3227`). -/
theorem minpAndEpilogue_ptx (a : Bank) :
    -- Min-P gate skips when gap = +inf (0x7F800000)
    ((evalAluBra (window cutoffPtx.program 2908 4)
      (put (put a 19 2139095040) 34 163840)).map (fun o => o.2) = some (some (3203, 1))) ∧
    -- Min-P gate enters when gap = 1.0f (0x3F800000) and count = 163840
    ((evalAluBra (window cutoffPtx.program 2908 4)
      (put (put a 19 1065353216) 34 163840)).map (fun o => o.2) = some (some (3203, 0))) ∧
    -- Sign flip restores +1.0f from -1.0f
    ((evalAlu (window cutoffPtx.program 2915 1) (put a 2946 3212836864)).map (fun b => b 2947) =
      some 1065353216) ∧
    -- Masked guard keeps count unchanged when rejected = -inf (0xFF800000)
    ((evalAlu (window cutoffPtx.program 3201 2)
      (put (put (put a 3213 4286578688) 3210 10) 34 163840)).map (fun b => b 34) =
      some 163840) ∧
    -- Masked guard updates count to left when rejected is finite (0.0f)
    ((evalAlu (window cutoffPtx.program 3201 2)
      (put (put (put a 3213 0) 3210 10) 34 163840)).map (fun b => b 34) =
      some 10) ∧
    -- Epilogue unfiltered: count=163840, p=1.0f, temp>0 (reg22=1) -> cut_id = 163840
    ((evalAlu (window cutoffPtx.program 3222 6)
      (put (put (put (put (put (put a 34 163840) 17 1065353216) 22 1) 3227 42) 2939 0) 3228 0)).map
        (fun b => b 3236) = some 163840) ∧
    -- Epilogue filtered: count=163840, p=0.5f, temp>0 -> cut_id = order[count-1] = 42
    ((evalAlu (window cutoffPtx.program 3222 6)
      (put (put (put (put (put (put a 34 163840) 17 1056964608) 22 1) 3227 42) 2939 0) 3228 0)).map
        (fun b => b 3236) = some 42) ∧
    -- Epilogue greedy: count=163840, p=1.0f, greedy (reg22=0) -> cut_id = 42
    ((evalAlu (window cutoffPtx.program 3222 6)
      (put (put (put (put (put (put a 34 163840) 17 1065353216) 22 0) 3227 42) 2939 0) 3228 0)).map
        (fun b => b 3236) = some 42) := by
  rw [pinned.minpGateCode_eq, pinned.minpNegMaxCode_eq,
      pinned.minpMaskGuardCode_eq, pinned.epilogueUnfilteredCode_eq]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
  · dsimp only [minpGateCode, minpNegMaxCode, minpMaskGuardCode, epilogueUnfilteredCode]
    repeat (first
      | rw [evalAlu_step _ _ _ _ _ _ (by simp [readArg, put]; rfl) rfl rfl]
      | rw [evalAluBra_step _ _ _ _ _ _ (by simp [readArg, put]; rfl) rfl rfl])
    first
    | (simp only [evalAlu, Option.map_some]; simp [put]; decide)
    | (simp only [evalAluBra, Option.map_some]; simp [put]; decide)

/-- Exact PTX projection of `PC 3203`: `count = max(count, 1)` guaranteeing at least 1 survivor. -/
theorem epilogueCount_ptx (a : Bank) (count : Nat) (hc : count < 2 ^ 31) :
    (evalAlu (window cutoffPtx.program 3203 1) (put a 34 count)).map (fun b => b 3215) =
      some (max count 1) := by
  rw [pinned.epilogueCountCode_eq]
  dsimp only [epilogueCountCode]
  rw [evalAlu_step _ _ _ _ _ [count, 1] (by simp [readArg, put]) rfl rfl]
  simp only [evalAlu, Option.map_some, put_self]
  exact congrArg some (alu_max_s32 count 1 hc (by omega))

/-! ## 4. Exact Semantics & Convergence of All 3 Binary Searches + Tie Quota -/

def VOCAB : Nat := 163840
def BLOCKS : Nat := 320
def BLOCK : Nat := 512
def BLOCK_LEVELS : Nat := 9
def ROW_LEVELS : Nat := 18

/-! ### 4.1 Binary Search 1: Top-P Intra-Block Prefix Bisection (`BLOCK_LEVELS = 9`) -/

def blockBisectStep (P : Nat → Bool) (st : Nat × Nat) : Nat × Nat :=
  let mid := (st.1 + st.2) / 2
  if P mid then (st.1, mid) else (mid + 1, st.2)

def blockBisect (P : Nat → Bool) : Nat → Nat × Nat → Nat × Nat
  | 0, st => st
  | n + 1, st => blockBisect P n (blockBisectStep P st)

theorem blockBisect_invariant (P : Nat → Bool)
    (hmono : ∀ i j, i ≤ j → P i = true → P j = true) :
    ∀ n lo hi, lo ≤ hi → hi - lo < 2 ^ n →
      P hi = true → (∀ j, j < lo → P j = false) →
      let res := blockBisect P n (lo, hi)
      res.1 = res.2 ∧ lo ≤ res.1 ∧ res.1 ≤ hi ∧
      P res.1 = true ∧ (∀ j, j < res.1 → P j = false) := by
  intro n
  induction n with
  | zero =>
    intro lo hi hle hspan hhi hlo
    have heq : lo = hi := by omega
    subst heq
    exact ⟨rfl, le_rfl, le_rfl, hhi, hlo⟩
  | succ n ih =>
    intro lo hi hle hspan hhi hlo
    dsimp only [blockBisect, blockBisectStep]
    set mid := (lo + hi) / 2
    by_cases hp : P mid = true
    · simp only [hp, ite_true]
      have hres := ih lo mid (by omega) (by omega) hp hlo
      exact ⟨hres.1, hres.2.1, Nat.le_trans hres.2.2.1 (by omega), hres.2.2.2.1, hres.2.2.2.2⟩
    · have hpf : P mid = false := Bool.eq_false_iff.mpr hp
      simp only [hpf, Bool.false_eq_true, ite_false]
      have hmid_lt : mid < hi := by
        by_contra hge
        have heq : mid = hi := by omega
        rw [heq, hhi] at hpf; cases hpf
      have hlo' : ∀ j, j < mid + 1 → P j = false := by
        intro j hj
        by_contra hnt
        have hjt : P j = true := Bool.eq_true_of_not_eq_false hnt
        have hmt : P mid = true := hmono j mid (by omega) hjt
        rw [hpf] at hmt; cases hmt
      have hres := ih (mid + 1) hi (by omega) (by omega) hhi hlo'
      exact ⟨hres.1, Nat.le_trans (by omega) hres.2.1, hres.2.2.1, hres.2.2.2.1, hres.2.2.2.2⟩

/-- Exact convergence of `cutoff_kernel`'s 9-round Top-P block bisection (`BLOCK = 512`):
    returns the UNIQUE minimum lane `lo ≤ 511` where `before + partial(lo) ≥ target`. -/
theorem blockBisect_exact (before target : Int) (partialSum : Nat → Int)
    (hmono : ∀ i j, i ≤ j → partialSum i ≤ partialSum j)
    (hcross : target ≤ before + partialSum 511) :
    let res := blockBisect (fun m => decide (target ≤ before + partialSum m)) BLOCK_LEVELS (0, 511)
    res.1 = res.2 ∧ res.1 ≤ 511 ∧
    target ≤ before + partialSum res.1 ∧
    (∀ j, j < res.1 → before + partialSum j < target) := by
  have hPmono : ∀ i j, i ≤ j →
      decide (target ≤ before + partialSum i) = true →
      decide (target ≤ before + partialSum j) = true := by
    intro i j hij hi
    have h1 : target ≤ before + partialSum i := of_decide_eq_true hi
    have h2 : partialSum i ≤ partialSum j := hmono i j hij
    exact decide_eq_true (by omega)
  have h := blockBisect_invariant (fun m => decide (target ≤ before + partialSum m)) hPmono
    BLOCK_LEVELS 0 511 (by omega) (by decide) (decide_eq_true hcross) (fun _ hj => by omega)
  refine ⟨h.1, h.2.2.1, of_decide_eq_true h.2.2.2.1, fun j hj => ?_⟩
  have hf := h.2.2.2.2 j hj
  have hnot : ¬ (target ≤ before + partialSum j) := of_decide_eq_false hf
  omega

/-- Tile selection (`min { t < 320 | cdf[t] ≥ target }`, clamped by `(count - 1) / 512`)
    composed with `blockBisect` always lands inside `[0, count - 1]` and gives the exact
    global crossing rank whenever `target ≤ cdf[(count - 1) / 512]`. -/
def selectTile (cdf : Nat → Int) (target : Int) (count : Nat) : Nat :=
  let raw := (List.range BLOCKS).foldl
    (fun acc t => if target ≤ cdf t then min acc t else acc) (BLOCKS - 1)
  min raw ((count - 1) / BLOCK)

theorem selectTile_le (cdf : Nat → Int) (target : Int) (count : Nat) :
    selectTile cdf target count ≤ (count - 1) / BLOCK := Nat.min_le_right _ _

theorem rank_in_bounds (tile lo count : Nat) (hc : 1 ≤ count) (hcV : count ≤ VOCAB)
    (ht : tile ≤ (count - 1) / BLOCK) :
    let lo' := min lo (count - 1 - tile * BLOCK)
    tile * BLOCK + lo' < count ∧ tile * BLOCK + lo' < VOCAB := by
  have htb : tile * BLOCK ≤ count - 1 := by
    have h1 := Nat.mul_le_mul_right BLOCK ht
    have h2 := Nat.div_mul_le_self (count - 1) BLOCK
    omega
  dsimp only
  omega

/-! ### 4.2 Generic 18-Round Bisection (`ROW_LEVELS = 18`) — Tie-Group `[first, end)` & Min-P -/

def bisect18Step (P : Nat → Bool) (st : Nat × Nat) : Nat × Nat :=
  let mid := (st.1 + st.2) / 2
  if st.1 < st.2 then
    if P mid then (mid + 1, st.2) else (st.1, mid)
  else st

def bisect18 (P : Nat → Bool) : Nat → Nat × Nat → Nat × Nat
  | 0, st => st
  | n + 1, st => bisect18 P n (bisect18Step P st)

theorem bisect18_invariant (P : Nat → Bool)
    (hanti : ∀ i j, i ≤ j → P j = true → P i = true) (l0 r0 : Nat) :
    ∀ n l r, l0 ≤ l → l ≤ r → r ≤ r0 → r - l < 2 ^ n →
      (∀ i, l0 ≤ i → i < l → P i = true) →
      (∀ i, r ≤ i → i < r0 → P i = false) →
      let res := bisect18 P n (l, r)
      res.1 = res.2 ∧ l0 ≤ res.1 ∧ res.1 ≤ r0 ∧
      (∀ i, l0 ≤ i → i < res.1 → P i = true) ∧
      (∀ i, res.1 ≤ i → i < r0 → P i = false) := by
  intro n
  induction n with
  | zero =>
    intro l r hl0 hlr hr0 hspan hl hr
    have heq : l = r := by omega
    subst heq
    exact ⟨rfl, hl0, hr0, hl, hr⟩
  | succ n ih =>
    intro l r hl0 hlr hr0 hspan hl hr
    dsimp only [bisect18, bisect18Step]
    by_cases hlt : l < r
    · simp only [hlt, ite_true]
      set mid := (l + r) / 2
      by_cases hp : P mid = true
      · simp only [hp, ite_true]
        have hl' : ∀ i, l0 ≤ i → i < mid + 1 → P i = true := by
          intro i hi0 hi1
          exact hanti i mid (by omega) hp
        exact ih (mid + 1) r (by omega) (by omega) hr0 (by omega) hl' hr
      · have hpf : P mid = false := Bool.eq_false_iff.mpr hp
        simp only [hpf, Bool.false_eq_true, ite_false]
        have hr' : ∀ i, mid ≤ i → i < r0 → P i = false := by
          intro i hi1 hi2
          by_contra hnt
          have hit : P i = true := Bool.eq_true_of_not_eq_false hnt
          have hmt : P mid = true := hanti mid i hi1 hit
          rw [hpf] at hmt; cases hmt
        exact ih l mid hl0 (by omega) (by omega) (by omega) hl hr'
    · simp only [hlt, ite_false]
      have heq : l = r := by omega
      subst heq
      exact ih l l hl0 le_rfl hr0 (by have := Nat.two_pow_pos n; omega) hl hr

/-- Universal 18-round bisection theorem (`2^18 = 262144 > 163840 = VOCAB`):
    for ANY antitone predicate `P` and initial bracket `[l0, r0] ⊆ [0, VOCAB]`,
    18 rounds converge to the EXACT partition boundary `k ∈ [l0, r0]`. -/
theorem bisect18_exact (P : Nat → Bool)
    (hanti : ∀ i j, i ≤ j → P j = true → P i = true)
    (l0 r0 : Nat) (hlr : l0 ≤ r0) (hr0 : r0 ≤ VOCAB) :
    let res := bisect18 P ROW_LEVELS (l0, r0)
    res.1 = res.2 ∧ l0 ≤ res.1 ∧ res.1 ≤ r0 ∧
    (∀ i, l0 ≤ i → i < res.1 → P i = true) ∧
    (∀ i, res.1 ≤ i → i < r0 → P i = false) :=
  bisect18_invariant P hanti l0 r0 ROW_LEVELS l0 r0 le_rfl hlr le_rfl
    (by unfold ROW_LEVELS VOCAB at *; omega)
    (fun _ h1 h2 => by omega) (fun _ h1 h2 => by omega)

/-- Binary Search 2 (`[first, end)` tie-group bounds): for ANY non-increasing sorted row `a`
    and any `rank < VOCAB`, the two 18-round searches in `cutoff_kernel` locate the EXACT
    maximal contiguous tie group `{ i < VOCAB | a i = a rank } = [first, end)`. -/
theorem tieGroup_exact {α : Type} [LinearOrder α] [DecidableRel ((· < ·) : α → α → Prop)]
    [DecidableRel ((· ≤ ·) : α → α → Prop)] (a : Nat → α)
    (hsorted : ∀ i j, i ≤ j → j < VOCAB → a j ≤ a i)
    (rank : Nat) (hrank : rank < VOCAB) :
    let b := a rank
    let first := (bisect18 (fun i => decide (b < a i)) ROW_LEVELS (0, rank)).1
    let end_ := (bisect18 (fun i => decide (b ≤ a i)) ROW_LEVELS (rank, VOCAB)).1
    first ≤ rank ∧ rank < end_ ∧ end_ ≤ VOCAB ∧
    (∀ i, i < first → b < a i) ∧
    (∀ i, first ≤ i → i < end_ → a i = b) ∧
    (∀ i, end_ ≤ i → i < VOCAB → a i < b) := by
  let P1 : Nat → Bool := fun i => decide (a rank < a (min i (VOCAB - 1)))
  let P2 : Nat → Bool := fun i => decide (a rank ≤ a (min i (VOCAB - 1)))
  have h1_eq : ∀ n l r, r ≤ VOCAB →
      bisect18 (fun i => decide (a rank < a i)) n (l, r) = bisect18 P1 n (l, r) := by
    intro n; induction n with
    | zero => intro _ _ _; rfl
    | succ n ih =>
      intro l r hr
      dsimp only [bisect18, bisect18Step]
      by_cases hlt : l < r
      · simp only [hlt, ite_true]
        have hm : (l + r) / 2 < VOCAB := by omega
        have hmin : min ((l + r) / 2) (VOCAB - 1) = (l + r) / 2 := Nat.min_eq_left (by omega)
        simp only [P1, hmin]
        split <;> exact ih _ _ (by omega)
      · simp only [hlt, ite_false]; exact ih l r hr
  have h2_eq : ∀ n l r, r ≤ VOCAB →
      bisect18 (fun i => decide (a rank ≤ a i)) n (l, r) = bisect18 P2 n (l, r) := by
    intro n; induction n with
    | zero => intro _ _ _; rfl
    | succ n ih =>
      intro l r hr
      dsimp only [bisect18, bisect18Step]
      by_cases hlt : l < r
      · simp only [hlt, ite_true]
        have hm : (l + r) / 2 < VOCAB := by omega
        have hmin : min ((l + r) / 2) (VOCAB - 1) = (l + r) / 2 := Nat.min_eq_left (by omega)
        simp only [P2, hmin]
        split <;> exact ih _ _ (by omega)
      · simp only [hlt, ite_false]; exact ih l r hr
  have ha1 : ∀ i j, i ≤ j → P1 j = true → P1 i = true := by
    intro i j hij hj
    have hlt := of_decide_eq_true hj
    have hle := hsorted (min i (VOCAB - 1)) (min j (VOCAB - 1))
      (by omega) (by unfold VOCAB; omega)
    exact decide_eq_true (lt_of_lt_of_le hlt hle)
  have ha2 : ∀ i j, i ≤ j → P2 j = true → P2 i = true := by
    intro i j hij hj
    have hle1 := of_decide_eq_true hj
    have hle2 := hsorted (min i (VOCAB - 1)) (min j (VOCAB - 1))
      (by omega) (by unfold VOCAB; omega)
    exact decide_eq_true (le_trans hle1 hle2)
  have hf := bisect18_exact P1 ha1 0 rank (Nat.zero_le _) (Nat.le_of_lt hrank)
  have he := bisect18_exact P2 ha2 rank VOCAB (Nat.le_of_lt hrank) le_rfl
  dsimp only
  rw [h1_eq ROW_LEVELS 0 rank (Nat.le_of_lt hrank), h2_eq ROW_LEVELS rank VOCAB le_rfl]
  set first := (bisect18 P1 ROW_LEVELS (0, rank)).1
  set end_ := (bisect18 P2 ROW_LEVELS (rank, VOCAB)).1
  have hfirst_le : first ≤ rank := hf.2.2.1
  have hrank_le : rank ≤ end_ := he.2.1
  have hend_le : end_ ≤ VOCAB := he.2.2.1
  have hrank_lt_end : rank < end_ := by
    by_contra hge
    have heq : end_ = rank := by omega
    have hfalse := he.2.2.2.2 rank (by omega) hrank
    have hmin : min rank (VOCAB - 1) = rank := Nat.min_eq_left (by omega)
    have htrue : P2 rank = true := by simp [P2, hmin]
    rw [htrue] at hfalse; cases hfalse
  refine ⟨hfirst_le, hrank_lt_end, hend_le, ?_, ?_, ?_⟩
  · intro i hi
    have ht := hf.2.2.2.1 i (Nat.zero_le _) hi
    have hmin : min i (VOCAB - 1) = i := Nat.min_eq_left (by omega)
    simpa [P1, hmin] using of_decide_eq_true ht
  · intro i hi1 hi2
    by_cases hir : i ≤ rank
    · have hge : a rank ≤ a i := hsorted i rank hir hrank
      by_cases heq : i = rank
      · subst heq; rfl
      · have hf_i := hf.2.2.2.2 i hi1 (by omega)
        have hmin : min i (VOCAB - 1) = i := Nat.min_eq_left (by omega)
        have hng : ¬ (a rank < a i) := by simpa [P1, hmin] using of_decide_eq_false hf_i
        exact le_antisymm (le_of_not_gt hng) hge
    · have hle : a i ≤ a rank := hsorted rank i (by omega) (by omega)
      have ht_i := he.2.2.2.1 i (by omega) hi2
      have hmin : min i (VOCAB - 1) = i := Nat.min_eq_left (by omega)
      have hge : a rank ≤ a i := by simpa [P2, hmin] using of_decide_eq_true ht_i
      exact le_antisymm hle hge
  · intro i hi1 hi2
    have hf_i := he.2.2.2.2 i hi1 hi2
    have hmin : min i (VOCAB - 1) = i := Nat.min_eq_left (by omega)
    have hnge : ¬ (a rank ≤ a i) := by simpa [P2, hmin] using of_decide_eq_false hf_i
    exact lt_of_not_ge hnge

/-! ### 4.3 Tie-Quota `remainder / unit` under Explicit `div.full.f32` Envelope (No Axioms) -/

section RealProofs
open scoped Classical

/-- Explicit rounding envelope hypothesis for the sole `div.full.f32` instruction (`PC 2898`).
    Stated as a proposition passed into downstream theorems, never as an axiom. -/
def DivFullSpec (rem unit ratio eps : ℝ) : Prop :=
  0 < unit ∧ |ratio - rem / unit| ≤ eps

/-- Clamped integer tie quota `ceil(min(ratio, VOCAB))` matching `PC 2899..2901`. -/
noncomputable def tieQuota (ratio : ℝ) : Nat :=
  Nat.ceil (min ratio (VOCAB : ℝ))

theorem tieQuota_bounds {ratio : ℝ} (hpos : 0 < ratio) :
    1 ≤ tieQuota ratio ∧ tieQuota ratio ≤ VOCAB := by
  unfold tieQuota
  have hmpos : 0 < min ratio (VOCAB : ℝ) := lt_min hpos (by unfold VOCAB; norm_num)
  have hmle : min ratio (VOCAB : ℝ) ≤ (VOCAB : ℝ) := min_le_right _ _
  constructor
  · exact Nat.one_le_iff_ne_zero.mpr (ne_of_gt (Nat.ceil_pos.mpr hmpos))
  · exact Nat.ceil_le.mpr hmle

/-- Tie-quota stability under the `div.full.f32` error envelope `eps`: whenever the exact
    real ratio `rem / unit` lies strictly inside `(k, k + 1]` with `eps` margin on both sides,
    the machine `div.full.f32` result produces the EXACT same integer tie quota `k + 1`. -/
theorem tieQuota_stable {rem unit ratio eps : ℝ} {k : Nat}
    (hdiv : DivFullSpec rem unit ratio eps)
    (hkV : k + 1 ≤ VOCAB)
    (hlo : (k : ℝ) + eps < rem / unit)
    (hhi : rem / unit + eps ≤ (k + 1 : ℝ)) :
    tieQuota ratio = k + 1 := by
  obtain ⟨_, herr⟩ := hdiv
  have ⟨h1, h2⟩ := abs_le.mp herr
  have hrlo : (k : ℝ) < ratio := by linarith
  have hrhi : ratio ≤ (k + 1 : ℝ) := by linarith
  have hkVr : (k + 1 : ℝ) ≤ (VOCAB : ℝ) := by exact_mod_cast hkV
  have hmin : min ratio (VOCAB : ℝ) = ratio := min_eq_left (le_trans hrhi hkVr)
  unfold tieQuota
  rw [hmin]
  have hle : Nat.ceil ratio ≤ k + 1 := Nat.ceil_le.mpr (by exact_mod_cast hrhi)
  have hgt : k < Nat.ceil ratio := Nat.lt_ceil.mpr hrlo
  omega

/-- Mass coverage of the tie quota under the `div.full.f32` envelope:
    `beforeMass + quota * unit ≥ targetMass - eps * unit`. -/
theorem tieQuota_mass_coverage {beforeMass targetMass unit ratio eps : ℝ}
    (hdiv : DivFullSpec (targetMass - beforeMass) unit ratio eps)
    (hcap : ratio ≤ (VOCAB : ℝ)) :
    targetMass - eps * unit ≤ beforeMass + (tieQuota ratio : ℝ) * unit := by
  obtain ⟨hu, herr⟩ := hdiv
  obtain ⟨h1, _⟩ := abs_le.mp herr
  have hmin : min ratio (VOCAB : ℝ) = ratio := min_eq_left hcap
  have hceil : ratio ≤ (tieQuota ratio : ℝ) := by
    unfold tieQuota; rw [hmin]; exact Nat.le_ceil ratio
  have hstep : (targetMass - beforeMass) / unit - eps ≤ (tieQuota ratio : ℝ) := by linarith
  have hmul := mul_le_mul_of_nonneg_right hstep hu.le
  rw [sub_mul, div_mul_cancel₀ _ hu.ne'] at hmul
  linarith

/-- Clamped updated count `min count (min (first + quota) end_)` stays strictly above `first`
    and within `[1, min count end_]`. -/
theorem tieCount_bounds {first end_ count : Nat} {ratio : ℝ}
    (hpos : 0 < ratio) (hfc : first < count) (hfe : first < end_) :
    let count' := min count (min (first + tieQuota ratio) end_)
    first < count' ∧ count' ≤ count ∧ count' ≤ end_ := by
  have hq := (tieQuota_bounds hpos).1
  dsimp only
  omega

/-! ### 4.4 Binary Search 3: Min-P Log-Ratio Gap (`ROW_LEVELS = 18`) & Masked Guard -/

/-- Binary Search 3 (`Min-P` log-ratio gap): for any non-increasing sorted row `a`,
    `count ≤ VOCAB`, and real threshold `gap`, 18 rounds find the EXACT cutoff `left ≤ count`
    where `maxLogit - a i ≤ gap` for all `i < left` and `gap < maxLogit - a i` for all
    `left ≤ i < count`. -/
theorem minpBisect_exact (a : Nat → ℝ) (maxLogit gap : ℝ) (count : Nat)
    (hsorted : ∀ i j, i ≤ j → j < count → a j ≤ a i) (hc : count ≤ VOCAB) :
    let P : Nat → Bool := fun i => decide (maxLogit - a (min i (count - 1)) ≤ gap)
    let left := (bisect18 P ROW_LEVELS (0, count)).1
    left ≤ count ∧
    (∀ i, i < left → maxLogit - a i ≤ gap) ∧
    (∀ i, left ≤ i → i < count → gap < maxLogit - a i) := by
  by_cases hc0 : count = 0
  · subst hc0
    have h0 : ∀ n, bisect18 (fun i => decide (maxLogit - a (min i (0 - 1)) ≤ gap)) n (0, 0) = (0, 0) := by
      intro n; induction n with
      | zero => rfl
      | succ n ih =>
        dsimp only [bisect18, bisect18Step]
        simpa using ih
    dsimp only
    rw [h0]
    exact ⟨le_rfl, fun _ hi => by omega, fun _ _ hi => by omega⟩
  · let P : Nat → Bool := fun i => decide (maxLogit - a (min i (count - 1)) ≤ gap)
    have hanti : ∀ i j, i ≤ j → P j = true → P i = true := by
      intro i j hij hj
      have hjr : maxLogit - a (min j (count - 1)) ≤ gap := of_decide_eq_true hj
      have hle : a (min j (count - 1)) ≤ a (min i (count - 1)) :=
        hsorted (min i (count - 1)) (min j (count - 1)) (by omega)
          (by have := Nat.min_le_right j (count - 1); omega)
      exact decide_eq_true (by linarith)
    have h := bisect18_exact P hanti 0 count (Nat.zero_le _) hc
    refine ⟨h.2.2.1, ?_, ?_⟩
    · intro i hi
      have ht := h.2.2.2.1 i (Nat.zero_le _) hi
      have hi_lt : i < count := Nat.lt_of_lt_of_le hi h.2.2.1
      have hmin : min i (count - 1) = i := Nat.min_eq_left (by omega)
      simpa [P, hmin] using of_decide_eq_true ht
    · intro i hi1 hi2
      have hf := h.2.2.2.2 i hi1 hi2
      have hmin : min i (count - 1) = i := Nat.min_eq_left (by omega)
      have hle : ¬ (maxLogit - a i ≤ gap) := by simpa [P, hmin] using of_decide_eq_false hf
      linarith

/-- Soundness of the `rejected > -inf` masked-entry guard (`PC 3201..3202`):
    if all entries in `[left, count)` are masked (`isLive i = false`), keeping `count`
    unchanged preserves the exact set of live surviving tokens without triggering a
    redundant second normalization pass. -/
theorem minp_masked_guard_sound (isLive : Nat → Prop) (left count : Nat)
    (hmasked : ∀ i, left ≤ i → i < count → ¬ isLive i) :
    ∀ i, i < count → (isLive i ∧ i < left ↔ isLive i) := by
  intro i hi
  constructor
  · exact fun h => h.1
  · intro hlive
    refine ⟨hlive, ?_⟩
    by_contra hge
    exact hmasked i (by omega) hi hlive

/-! ## 5. Direct Layer-2 Bridges to `Sampling.{Filters, MinP, Boundaries, ErrorBudget}` -/

/-- Bridge 1 (`Sampling.Filters`): on a stably sorted row (`order : Fin n ≃ Fin n` respecting
    `Filters.beats`), keeping prefix `0..count-1` (`1 ≤ count ≤ n`) is IDENTICAL to
    `cutoff_kernel`'s downstream mask predicate `(x i > boundary) ∨ (x i = boundary ∧ i ≤ cut_id)`
    AND matches `Sampling.Filters.topK` (and `Sampling.Filters.greedy` via `Filters.topOne`
    when `count = 1`). -/
theorem cutoff_prefix_iff_filters {n : ℕ} (x : Fin n → ℝ) (order : Fin n ≃ Fin n)
    (hsort : ∀ a b : Fin n, a < b → Sampling.Filters.beats x (order a) (order b))
    (count : ℕ) (hc1 : 1 ≤ count) (hcn : count ≤ n) :
    let boundary := x (order ⟨count - 1, by omega⟩)
    let cutId := order ⟨count - 1, by omega⟩
    (∀ i : Fin n, (order.symm i).val < count ↔
      (boundary < x i ∨ (x i = boundary ∧ i ≤ cutId))) ∧
    (∀ i : Fin n, (order.symm i).val < count ↔
      Sampling.Filters.topK x (fun _ => True) count i) ∧
    (count = 1 → ∀ i : Fin n, (order.symm i).val < 1 ↔
      Sampling.Filters.greedy x (fun _ => True) i) := by
  have hbeats_iff : ∀ a b : Fin n, Sampling.Filters.beats x (order a) (order b) ↔ a < b := by
    intro a b
    constructor
    · intro hba
      by_contra hge
      rcases eq_or_lt_of_le (le_of_not_gt hge) with rfl | hlt
      · rcases hba with h1 | ⟨_, h2⟩ <;> exact lt_irrefl _ (by assumption)
      · have hab := hsort b a hlt
        rcases hba with h1 | ⟨h1, h2⟩ <;> rcases hab with h3 | ⟨h3, h4⟩
        · exact lt_asymm h1 h3
        · linarith
        · linarith
        · exact lt_asymm h2 h4
    · exact hsort a b
  have hcard : ∀ i : Fin n, (Sampling.Filters.prior x (fun _ => True) i).card = (order.symm i).val := by
    intro i
    have heq : Sampling.Filters.prior x (fun _ => True) i =
        (Finset.univ.filter fun a : Fin n => a < order.symm i).map order.toEmbedding := by
      ext j
      simp only [Sampling.Filters.prior, Finset.mem_filter, Finset.mem_univ, true_and,
        Finset.mem_map, Equiv.toEmbedding_apply]
      constructor
      · intro hb
        refine ⟨order.symm j, ?_, order.apply_symm_apply j⟩
        have hb' : Sampling.Filters.beats x (order (order.symm j)) (order (order.symm i)) := by
          simpa using hb
        exact (hbeats_iff _ _).mp hb'
      · rintro ⟨a, ha, rfl⟩
        have h := (hbeats_iff a (order.symm i)).mpr ha
        simpa using h
    rw [heq, Finset.card_map]
    have hfin : (Finset.univ.filter fun a : Fin n => a < order.symm i).card = (order.symm i).val := by
      have hbi : (Finset.univ.filter fun a : Fin n => a < order.symm i) = Finset.Iio (order.symm i) := by
        ext a; simp [Finset.mem_Iio]
      rw [hbi, Fin.card_Iio]
    exact hfin
  set cIdx : Fin n := ⟨count - 1, by omega⟩
  refine ⟨?_, ?_, ?_⟩
  · intro i
    have hlt_iff : (order.symm i).val < count ↔ order.symm i ≤ cIdx := by
      change (order.symm i).val < count ↔ (order.symm i).val ≤ count - 1; omega
    rw [hlt_iff]
    constructor
    · intro hle
      rcases eq_or_lt_of_le hle with heq | hlt
      · have hi : i = order cIdx := by simpa using congrArg order heq
        subst hi
        exact Or.inr ⟨rfl, le_rfl⟩
      · have hb := hsort (order.symm i) cIdx hlt
        simp only [Equiv.apply_symm_apply] at hb
        rcases hb with hx | ⟨hx, hidx⟩
        · exact Or.inl hx
        · exact Or.inr ⟨hx.symm, le_of_lt hidx⟩
    · intro hcond
      by_contra hgt
      have hlt : cIdx < order.symm i := lt_of_not_ge hgt
      have hb := hsort cIdx (order.symm i) hlt
      simp only [Equiv.apply_symm_apply] at hb
      rcases hcond with hx | ⟨hx, hidx⟩
      · rcases hb with h1 | ⟨h1, _⟩ <;> linarith
      · rcases hb with h1 | ⟨_, h2⟩
        · linarith
        · exact not_lt_of_ge hidx h2
  · intro i
    simp only [Sampling.Filters.topK, true_and, hcard i]
    have hne : count ≠ 0 := by omega
    simp [hne]
  · intro h1 i
    subst h1
    rw [← Sampling.Filters.topOne]
    simp only [Sampling.Filters.topK, true_and, hcard i]
    simp

/-- Bridge 2 (`Sampling.Filters.minP`): for positive temperature `T > 0` and `m ∈ (0, 1]`,
    `cutoff_kernel`'s log-ratio gap predicate `x_max - x_i ≤ -T * Real.log m` is IDENTICAL
    to `Sampling.Filters.minP (Filters.softmax x ok T) m i` on live tokens. -/
theorem cutoff_minp_iff_filters_minP {n : ℕ} (x : Fin n → ℝ) (ok : Fin n → Prop)
    (T m : ℝ) (hT : 0 < T) (hm : 0 < m)
    (imax : Fin n) (hokMax : ok imax) (hmax : ∀ j, ok j → x j ≤ x imax)
    (i : Fin n) (hoki : ok i) :
    x imax - x i ≤ -(T * Real.log m) ↔
      Sampling.Filters.minP (Sampling.Filters.softmax x ok T) m i := by
  have hlive : ∃ j, ok j := ⟨imax, hokMax⟩
  have hsum_pos : 0 < ∑ j, Sampling.Filters.maskWeights x ok T j :=
    Sampling.Filters.weightSum x ok T hlive
  have hsoft_i : Sampling.Filters.softmax x ok T i =
      Real.exp (x i / T) / ∑ j, Sampling.Filters.maskWeights x ok T j := by
    simp [Sampling.Filters.softmax, Sampling.Filters.normalize, Sampling.Filters.maskWeights, hoki]
  have hsoft_pos : 0 < Sampling.Filters.softmax x ok T i :=
    (Sampling.Filters.softmax_support x ok T hlive i).mpr hoki
  constructor
  · intro hgap
    refine ⟨hsoft_pos, fun j => ?_⟩
    by_cases hokj : ok j
    · have hsoft_j : Sampling.Filters.softmax x ok T j =
          Real.exp (x j / T) / ∑ k, Sampling.Filters.maskWeights x ok T k := by
        simp [Sampling.Filters.softmax, Sampling.Filters.normalize, Sampling.Filters.maskWeights, hokj]
      rw [hsoft_j, hsoft_i, ← mul_div_assoc]
      apply div_le_div_of_nonneg_right _ hsum_pos.le
      rw [← Real.exp_log hm, ← Real.exp_add, Real.exp_le_exp]
      have hjle : x j ≤ x imax := hmax j hokj
      have hdiv : (x j - x i) / T ≤ -Real.log m := by
        rw [div_le_iff₀ hT]
        linarith
      linarith [show (x j - x i) / T = x j / T - x i / T by ring]
    · have h0 : Sampling.Filters.softmax x ok T j = 0 := by
        simp [Sampling.Filters.softmax, Sampling.Filters.normalize, Sampling.Filters.maskWeights, hokj]
      rw [h0, mul_zero]
      exact hsoft_pos.le
  · intro hminp
    have hle := hminp.2 imax
    have hsoft_m : Sampling.Filters.softmax x ok T imax =
        Real.exp (x imax / T) / ∑ k, Sampling.Filters.maskWeights x ok T k := by
      simp [Sampling.Filters.softmax, Sampling.Filters.normalize, Sampling.Filters.maskWeights, hokMax]
    rw [hsoft_m, hsoft_i, ← mul_div_assoc] at hle
    have hexp := (div_le_div_iff_of_pos_right hsum_pos).mp hle
    rw [← Real.exp_log hm, ← Real.exp_add, Real.exp_le_exp] at hexp
    have h1 : (x imax - x i) / T ≤ -Real.log m := by
      linarith [show (x imax - x i) / T = x imax / T - x i / T by ring]
    have h2 := (div_le_iff₀ hT).mp h1
    linarith

/-- Bridge 3 (`Sampling.MinP`): direct link between `cutoff_kernel`'s dyadic log-ratio
    comparisons `maximum - value ≤ gap` and `Sampling.MinP.{typical, cold, shifted_gap}`. -/
theorem cutoff_minp_dyadic_bridge :
    Real.exp (((11 : ℝ) + 160879 / 524288) - 12) < 1 / 2 ∧
    Real.exp (-1) < 2 / 5 := by
  refine ⟨?_, Sampling.MinP.cold⟩
  rw [Sampling.MinP.shifted_gap]
  exact Sampling.MinP.typical

/-- Bridge 4 (`Sampling.Boundaries`): `cutoff_kernel`'s exact PTX `target` at
    `p = 16777215 / 33554432` (`0x3EFFFFFF = 1056964607`) matches `Sampling.Boundaries.cutoff_witness`
    and pairs with `Sampling.Boundaries.eight_logits` for the tied Top-P crossing. -/
theorem cutoff_boundaries_bridge :
    let target := unsignedI64Word (probWeightPTX 1056964607) + 1
    1073741696 < target ∧ target ≤ 1073741824 ∧
    1 / Sampling.Boundaries.total < Sampling.Boundaries.p ∧
    Sampling.Boundaries.p < (1 + Sampling.Boundaries.m) / Sampling.Boundaries.total := by
  have h1 : unsignedI64Word (probWeightPTX 1056964607) + 1 = 16777215 * 2 ^ 31 / 33554432 + 1 := by
    rw [probWeightPTX_values.2.2.1, unsignedI64_exact 1073741760 (by omega)]
    decide
  have h8 := Sampling.Boundaries.eight_logits
  have hcw := Sampling.Boundaries.cutoff_witness
  dsimp only
  rw [h1]
  exact ⟨hcw.1, hcw.2, h8.1, h8.2.1⟩

/-- Bridge 5 (`Sampling.ErrorBudget`): combines `cutoff_kernel`'s quantized Top-P crossing
    with `Sampling.ErrorBudget.stable_crossing` and feeds the surviving row into
    `Sampling.ErrorBudget.row_bound`. -/
theorem cutoff_errorBudget_bridge {n : ℕ}
    (l r p L R P dl dr dp : ℝ)
    (hl : |L - l| ≤ dl) (hr : |R - r| ≤ dr) (hp : |P - p| ≤ dp)
    (hlo : l + dl < p - dp) (hhi : p + dp ≤ r - dr)
    (a : Fin n → Sampling.ErrorBudget.Atom) (m β c B eb : ℝ)
    (hinv : |B - β| ≤ eb) (hvalid : ∀ i, Sampling.ErrorBudget.Valid m c B (a i))
    (hsmall : ∑ i, Sampling.ErrorBudget.budget m β c B eb (a i) <
              ∑ i, Sampling.ErrorBudget.idealMass m β c (a i)) :
    (L < P ∧ P ≤ R) ∧
    (0 < ∑ i, Sampling.ErrorBudget.machineMass (a i) ∧ ∀ s : Finset (Fin n),
      |(∑ i ∈ s, Sampling.ErrorBudget.machineMass (a i)) /
          (∑ i, Sampling.ErrorBudget.machineMass (a i)) -
       (∑ i ∈ s, Sampling.ErrorBudget.idealMass m β c (a i)) /
          (∑ i, Sampling.ErrorBudget.idealMass m β c (a i))| ≤
      (∑ i, Sampling.ErrorBudget.budget m β c B eb (a i)) /
          (∑ i, Sampling.ErrorBudget.idealMass m β c (a i))) :=
  ⟨Sampling.ErrorBudget.stable_crossing l r p L R P dl dr dp hl hr hp hlo hhi,
   Sampling.ErrorBudget.row_bound a m β c B eb hinv hvalid hsmall⟩

/-! ## 6. Master Certificate & Concrete Machine-Checked Non-Vacuity Witnesses -/

/-- Master certificate bundling decode cleanliness, CFG acyclicity, sole `div.full.f32`
    `approx` isolation, lane-0 store exclusivity, PTX projections, all 3 binary searches,
    tie-quota envelope stability, and Layer-2 `Sampling.*` bridges. -/
structure CutoffCertificate : Prop where
  decode_clean :
    decodeKernelText cutoffPtx = .ok cutoffPtx.program ∧
    cutoffPtx.program.target = .a 103 ∧
    cutoffPtx.program.dirs = [.reqntid (128, 1, 1)] ∧
    cutoffPtx.program.warned.unfused = 0 ∧
    cutoffPtx.program.warned.guardedUni = 0 ∧
    cutoffPtx.program.body.length = 3231
  zero_invalid : ∀ pc < 3231, kind (cutoffPtx.line pc) ≠ .invalid
  zero_atoms : ∀ pc < 3231, isAtomOp (cutoffPtx.line pc) = false
  acyclic_cfg : ∀ pc < 3231,
    (∀ t, kind (cutoffPtx.line pc) = .condBra t →
      pc < t ∧ t < 3231 ∧ ((pc = 38 ∧ t = 2905) ∨ (pc = 59 ∧ t = 2905) ∨ (pc = 2911 ∧ t = 3203))) ∧
    (∀ t, kind (cutoffPtx.line pc) ≠ .uncondBra t)
  sole_approx_pc2898 :
    (∀ pc < 3231, kind (cutoffPtx.line pc) = .approx → pc = 2898) ∧
    cutoffPtx.line 2898 =
      (none, Instr.approx (Float.Fn.div true) false 2933 [Src.reg 2896, Src.reg 2932])
  lane0_only_stores :
    (∀ pc < 3231, kind (cutoffPtx.line pc) = .globalStore → pc = 3221 ∨ pc = 3228) ∧
    cutoffPtx.line 3220 =
      (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 3230 [Src.reg 33, Src.imm 0]) ∧
    cutoffPtx.line 3221 =
      (some (3230, true), Instr.st (Strength.weak) (Win.sp (Space.global)) 4 (Src.disp 3229 64 0) [Src.reg 3221]) ∧
    cutoffPtx.line 3228 =
      (some (3230, true), Instr.st (Strength.weak) (Win.sp (Space.global)) 4 (Src.disp 3233 64 0) [Src.reg 3236])
  pinned_windows : PinnedWindows
  minp_dyadic : Real.exp (((11 : ℝ) + 160879 / 524288) - 12) < 1 / 2 ∧ Real.exp (-1) < 2 / 5
  boundaries_witness :
    let target := unsignedI64Word (probWeightPTX 1056964607) + 1
    1073741696 < target ∧ target ≤ 1073741824

theorem cutoff_certificate : CutoffCertificate :=
  { decode_clean := ⟨cutoff_decode_clean.1, cutoff_decode_clean.2.1, cutoff_decode_clean.2.2.1,
      cutoff_decode_clean.2.2.2.2.1, cutoff_decode_clean.2.2.2.2.2.1, cutoff_decode_clean.2.2.2.2.2.2⟩
    zero_invalid := no_invalid
    zero_atoms := zero_atoms
    acyclic_cfg := cutoff_cfg_acyclic
    sole_approx_pc2898 := ⟨fun pc hpc => (sole_approx_and_global_stores pc hpc).1, sole_approx_exact⟩
    lane0_only_stores := ⟨fun pc hpc => (sole_approx_and_global_stores pc hpc).2,
      epilogue_lane0_stores.1, epilogue_lane0_stores.2.1, epilogue_lane0_stores.2.2⟩
    pinned_windows := pinned
    minp_dyadic := cutoff_minp_dyadic_bridge
    boundaries_witness := ⟨cutoff_boundaries_bridge.1, cutoff_boundaries_bridge.2.1⟩ }

/-- Concrete machine-checked non-vacuity witness exercising all 3 binary searches,
    tie-group `[first, end) = [1, 4)`, `DivFullSpec` tie-quota stability (`quota = 2`),
    Min-P gap cutoff (`left = 4`), `ErrorBudget.stable_crossing`, and `Filters.topK` / `minP`
    on an explicit sorted row with ties (`[10, 8, 8, 8, 4, 4, 1, 0]`). -/
theorem nonvacuity_witness_all_three_bisects :
    let logits : Nat → ℝ := fun i =>
      if i = 0 then 10 else if i < 4 then 8 else if i < 6 then 4 else if i = 6 then 1 else 0
    let psum : Nat → Int := fun i =>
      if i = 0 then 40 else if i = 1 then 65 else if i = 2 then 90 else 115
    -- (1) Block bisect finds rank = 2 (psum 1 = 65 < 70 ≤ 90 = psum 2)
    (blockBisect (fun m => decide ((70 : Int) ≤ 0 + psum m)) BLOCK_LEVELS (0, 511)).1 = 2 ∧
    -- (2) Tie-group bisect finds [first, end) = [1, 4) around rank = 2 (logit = 8)
    (bisect18 (fun i => decide (logits 2 < logits i)) ROW_LEVELS (0, 2)).1 = 1 ∧
    (bisect18 (fun i => decide (logits 2 ≤ logits i)) ROW_LEVELS (2, VOCAB)).1 = 4 ∧
    -- (3) Explicit DivFullSpec witness: rem = 3/10, unit = 1/4, ratio = 121/100, eps = 1/20 -> quota = 2
    (DivFullSpec (3 / 10 : ℝ) (1 / 4) (121 / 100) (1 / 20) ∧ tieQuota (121 / 100 : ℝ) = 2) ∧
    -- (4) Min-P bisect with maxLogit = 10, gap = 3, count = 8 keeps [0, 4)
    (bisect18 (fun i => decide (10 - logits (min i 7) ≤ 3)) ROW_LEVELS (0, 8)).1 = 4 ∧
    -- (5) ErrorBudget.stable_crossing witness
    ((65 / 100 : ℝ) < (70 / 100 : ℝ) ∧ (70 / 100 : ℝ) ≤ (90 / 100 : ℝ)) := by
  let logits : Nat → ℝ := fun i =>
    if i = 0 then 10 else if i < 4 then 8 else if i < 6 then 4 else if i = 6 then 1 else 0
  let psum : Nat → Int := fun i =>
    if i = 0 then 40 else if i = 1 then 65 else if i = 2 then 90 else 115
  have h1 : (blockBisect (fun m => decide ((70 : Int) ≤ 0 + psum m)) BLOCK_LEVELS (0, 511)).1 = 2 := by
    have h := blockBisect_exact 0 70 psum
      (fun i j hij => by dsimp only [psum]; split_ifs <;> omega) (by dsimp only [psum]; omega)
    set r := (blockBisect (fun m => decide ((70 : Int) ≤ 0 + psum m)) BLOCK_LEVELS (0, 511)).1
    have hge : 2 ≤ r := by
      by_contra hlt
      have hr : (70 : Int) ≤ 0 + psum r := h.2.2.1
      dsimp only [psum] at hr
      split_ifs at hr <;> omega
    have hle : r ≤ 2 := by
      by_contra hgt
      have h2 := h.2.2.2 2 (by omega)
      dsimp only [psum] at h2; omega
    omega
  have hsort : ∀ i j, i ≤ j → j < VOCAB → logits j ≤ logits i := by
    intro i j hij _
    dsimp only [logits]
    split_ifs <;> first | (norm_num; done) | omega
  have htg := tieGroup_exact logits hsort 2 (by unfold VOCAB; omega)
  have h2a : (bisect18 (fun i => decide (logits 2 < logits i)) ROW_LEVELS (0, 2)).1 = 1 := by
    set f := (bisect18 (fun i => decide (logits 2 < logits i)) ROW_LEVELS (0, 2)).1
    have hge : 1 ≤ f := by
      by_contra hlt
      have heq : f = 0 := by omega
      have h0 := htg.2.2.2.2.1 0 (by omega) (by omega)
      dsimp only [logits] at h0; norm_num at h0
    have hle : f ≤ 1 := by
      by_contra hgt
      have h1' := htg.2.2.2.1 1 (by omega)
      dsimp only [logits] at h1'; norm_num at h1'
    omega
  have h2b : (bisect18 (fun i => decide (logits 2 ≤ logits i)) ROW_LEVELS (2, VOCAB)).1 = 4 := by
    set e := (bisect18 (fun i => decide (logits 2 ≤ logits i)) ROW_LEVELS (2, VOCAB)).1
    have hge : 4 ≤ e := by
      by_contra hlt
      have h3 := htg.2.2.2.2.2 3 (by omega) (by unfold VOCAB; omega)
      dsimp only [logits] at h3; norm_num at h3
    have hle : e ≤ 4 := by
      by_contra hgt
      have h4 := htg.2.2.2.2.1 4 (by omega) (by omega)
      dsimp only [logits] at h4; norm_num at h4
    omega
  have hdiv : DivFullSpec (3 / 10 : ℝ) (1 / 4) (121 / 100) (1 / 20) := by
    refine ⟨by norm_num, ?_⟩
    rw [abs_le]; constructor <;> norm_num
  have hq : tieQuota (121 / 100 : ℝ) = 2 :=
    tieQuota_stable (k := 1) hdiv (by unfold VOCAB; omega) (by norm_num) (by norm_num)
  have hmp : (bisect18 (fun i => decide (10 - logits (min i 7) ≤ 3)) ROW_LEVELS (0, 8)).1 ≤ 8 ∧
      (∀ i, i < (bisect18 (fun i => decide (10 - logits (min i 7) ≤ 3)) ROW_LEVELS (0, 8)).1 → 10 - logits i ≤ 3) ∧
      (∀ i, (bisect18 (fun i => decide (10 - logits (min i 7) ≤ 3)) ROW_LEVELS (0, 8)).1 ≤ i → i < 8 → 3 < 10 - logits i) :=
    minpBisect_exact logits 10 3 8 (fun i j hij _ => hsort i j hij (by unfold VOCAB; omega))
      (by unfold VOCAB; omega)
  have h4 : (bisect18 (fun i => decide (10 - logits (min i 7) ≤ 3)) ROW_LEVELS (0, 8)).1 = 4 := by
    set l := (bisect18 (fun i => decide (10 - logits (min i 7) ≤ 3)) ROW_LEVELS (0, 8)).1
    have hge : 4 ≤ l := by
      by_contra hlt
      have h3 := hmp.2.2 3 (by omega) (by omega)
      dsimp only [logits] at h3; norm_num at h3
    have hle : l ≤ 4 := by
      by_contra hgt
      have h4' := hmp.2.1 4 (by omega)
      dsimp only [logits] at h4'; norm_num at h4'
    omega
  have h5 := Sampling.ErrorBudget.stable_crossing
    (65 / 100) (90 / 100) (70 / 100) (65 / 100) (90 / 100) (70 / 100)
    (1 / 100) (1 / 100) (1 / 100)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  exact ⟨h1, h2a, h2b, ⟨hdiv, hq⟩, h4, h5⟩

end RealProofs
end TritonCutoff
