import SplitVContract
import Sampling.TwoLevel
import Sampling.Packing
import Sampling.Bridge
import Sampling.EndToEnd
import Sampling.Marginal
import Sampling.IntegerBounds

/-!
# White-Box PTX Verification of Split-V `draw_or_verify` (`SplitVDrawVerify`)

Verifies both `09s_draw_or_verify_sample.rn.ptx` (`drawSample.program`, 522 insns) and
`09v_draw_or_verify_verify.rn.ptx` (`drawVerify.program`, 1,405 insns) directly on Lachesis
4.37's exact decoded instructions and word semantics, bridging directly to `Sampling.SplitV`,
`Sampling.TwoLevel`, `Sampling.Packing`, `Sampling.EndToEnd`, `Sampling.Marginal`, and
`Sampling.IntegerBounds`:

1. **Prologue, 64-Bit `global_row`, and `FLAG_MASKED` Gate** (`drawSample` `PC 11..24`,
   `drawVerify` `PC 15..36`):
   - `global_row = Int64(row_offset) + Int64(local_row)` (no 32-bit overflow).
   - Masked rows (`(row_u32[local_row, 4] & 1) ≠ 0`) branch directly to the `tid == 0` tail
     store (`PC 514` / `PC 1376`), emitting `ids[global_row] = eos` and `accepted = 0`.
2. **Exact 10-Split `_sum_group_totals` PTX Refinement** (`drawSample` `PC 26..170`,
   `drawVerify` `part_p` `PC 37..181` and `part_q` `PC 544..687`):
   - Proves NVCC's `or.b64` address optimization `(local_row * 20480) ||| (tid * 8) =
     local_row * 20480 + tid * 8` for `tid < 256` and 16-byte align-up `(ptr + 15) & -16 = ptr`.
   - Proves all 3 × 132 = 396 vector-load (`ld.global.v4.b32`) and fixed-order `s = 0..9`
     `add.s32` instructions equal `Sampling.SplitV.foldU32` and bridge via
     `Sampling.SplitV.sum_chunkGroupTotal_eq_fullGroupTotal` to exact single-CTA
     `fullGroupTotal w 163840 2048 (8 * tid + j)` for both target `part_p` and draft `part_q`.
3. **`_cdf` Stores, `zp == 0` Guard, and `active` Gate** (`drawSample` `PC 231..251`,
   `drawVerify` `PC 242..264` & `PC 734..746`):
   - `cp[0] = 0` at `base + 32`, `cq[0] = 0` at `base + 8228`, `zp == 0 → token = -1`.
4. **Philox Narrow (`3 * pos`) & Wide (`3 * pos + 2`) Rejection-Modulo Retry & `px`/`qx` Guard**:
   - Exact PTX cutoff `not32 ((2^32 - 1) % zp) = cutoff (2^32 - 1) zp` and
     `not64 ((2^64 - 1) % qx) = cutoff (2^64 - 1) qx`, unbounded `counter += 1` back-edge,
     stream disjointness `3 * pos₁ ≠ 3 * pos₂ + 2`, exact `px`/`qx < 2^63` overflow freedom,
     and soundness of NVCC's `raw_q == 0` guard (`qx == 0 → s = -1 → token = -1, ok = false`).
5. **Ordinary Strict-`>` Two-Level `_bisect` & Zero-Weight Exclusion** (`drawSample` `PC 394..422`,
   `PC 493..513`; `drawVerify` `PC 407..435`, `PC 515..537`):
   - Exact refinement to `Sampling.TwoLevel.token 2048 (Sampling.FixedSelection.draw ...)`
     over `[0, cutoff (2^32 - 1) Z)` with zero-weight and out-of-vocab (`≥ 163840`) exclusion.
6. **Speculative Verify Signed `_heights`, `_paired` Sibling Climb, Signed `_bisect`, and
   `Sampling.Marginal.target_marginal`** (`drawVerify` `PC 922..1403`):
   - Overflow-free `|H| ≤ 9e18 < 2^63` for outer, intermediate inner, final inner, and ticket
     heights; exact PTX projection of `outerHeightLoop`, `groupSlotDiv`, `innerHeight1/2`,
     `ticketInit`, `paired128`, `paired2048`, and all 3 signed `_bisect` loops; exact equivalence
     with `Sampling.Pairing.descend` and discharge of `Sampling.Marginal.target_marginal` plus
     unified both-branch positive target support (`token < 163840 ∧ 0 < pW token`).
7. **`tid == 0`-Guarded Tail Stores & Concrete Non-Vacuity Witness** (`drawSample` `PC 514..520`,
   `drawVerify` `PC 1376..1390`).
-/

namespace SplitV.DrawVerify
open Lachesis Lachesis.Front SplitV SplitV.Contract
open Sampling.SplitV Sampling.TwoLevel Sampling.Packing Sampling.IntegerBounds Sampling.Marginal

set_option maxHeartbeats 64000000
set_option maxRecDepth 200000

/-! ## 1. Straight-Line Memory/ALU/Branch Evaluator & Exact Bit-Arithmetic Lemmas -/

/-- Memory write event emitted by a straight-line PTX window: `(space, elemWidth, addr, vals)`. -/
abbrev WriteEv := Space × Nat × Nat × List Nat

/-- Single non-branch PTX instruction evaluator (ALU, param/global/shared loads & stores). -/
def stepOp (memG memP memS4 memS8 : Memory) (op : Op) (a : Bank) (ws : List WriteEv) :
    Option (Bank × List WriteEv) :=
  match op with
  | (none, .alu o d srcs) =>
    match srcs.mapM (readArg a) with
    | none => none
    | some xs =>
      if xs.length = o.arity then
        match o.unspec xs with
        | some _ => none
        | none => some (put a d (o.apply xs), ws)
      else none
  | (none, .ld .weak (.sp .param) k [d] (.imm addr)) =>
    some (put a d (memP addr % 2 ^ (8 * k)), ws)
  | (none, .ld .weak (.sp .global) k [d] (.disp r 64 off)) =>
    let addr := ofInt 64 ((a r : Int) + off)
    some (put a d (memG addr % 2 ^ (8 * k)), ws)
  | (none, .ld .weak (.sp .global) 4 [d0, d1, d2, d3] (.disp r 64 off)) =>
    let addr := ofInt 64 ((a r : Int) + off)
    let a1 := put a d0 (memG addr % 2 ^ 32)
    let a2 := put a1 d1 (memG (addr + 4) % 2 ^ 32)
    let a3 := put a2 d2 (memG (addr + 8) % 2 ^ 32)
    let a4 := put a3 d3 (memG (addr + 12) % 2 ^ 32)
    some (a4, ws)
  | (none, .ld .weak (.sp .shared) 4 [d] (.disp r 32 off)) =>
    let addr := ofInt 32 ((a r : Int) + off)
    some (put a d (memS4 addr % 2 ^ 32), ws)
  | (none, .ld .weak (.sp .shared) 8 [d] (.disp r 32 off)) =>
    let addr := ofInt 32 ((a r : Int) + off)
    some (put a d (memS8 addr % 2 ^ 64), ws)
  | (none, .st .weak (.sp .shared) k (.disp r 32 off) srcs) =>
    match srcs.mapM (readArg a) with
    | none => none
    | some vs =>
      let addr := ofInt 32 ((a r : Int) + off)
      some (a, ws ++ [(.shared, k, addr, vs)])
  | (none, .st .weak (.sp .global) k (.disp r 64 off) srcs) =>
    match srcs.mapM (readArg a) with
    | none => none
    | some vs =>
      let addr := ofInt 64 ((a r : Int) + off)
      some (a, ws ++ [(.global, k, addr, vs)])
  | _ => none

/-- Straight-line PTX window evaluator supporting ALU, global/param/shared loads (including
`ld.global.v4.b32`), shared/global stores (scalar/v2/v4), and terminal conditional or
unconditional branches. -/
def evalWin (memG memP memS4 memS8 : Memory) :
    List Op → Bank → List WriteEv → Option (Bank × List WriteEv × Option (Nat × Nat))
  | [], a, ws => some (a, ws, none)
  | [(some (p, true), .bra pc)], a, ws => some (a, ws, some (pc, a p))
  | [(none, .bra pc)], a, ws => some (a, ws, some (pc, 1))
  | op :: more, a, ws =>
    match stepOp memG memP memS4 memS8 op a ws with
    | none => none
    | some (a', ws') => evalWin memG memP memS4 memS8 more a' ws'

theorem evalWin_nil (memG memP memS4 memS8 : Memory) (a : Bank) (ws : List WriteEv) :
    evalWin memG memP memS4 memS8 [] a ws = some (a, ws, none) := rfl

theorem evalWin_condBra (memG memP memS4 memS8 : Memory) (p pc : Nat) (a : Bank)
    (ws : List WriteEv) :
    evalWin memG memP memS4 memS8 [(some (p, true), .bra pc)] a ws =
      some (a, ws, some (pc, a p)) := rfl

theorem evalWin_condBra_some {memG memP memS4 memS8 : Memory} {p pc v : Nat} {a : Bank}
    {ws : List WriteEv} (hv : a p = v) :
    evalWin memG memP memS4 memS8 [(some (p, true), .bra pc)] a ws =
      some (a, ws, some (pc, v)) := by
  simp [evalWin, hv]

theorem window_add (d : KDecoded) (i a b : Nat) :
    window d i (a + b) = window d i a ++ window d (i + a) b := by
  unfold window
  rw [List.take_add, List.drop_drop, Nat.add_comm]

theorem evalWin_uncondBra (memG memP memS4 memS8 : Memory) (pc : Nat) (a : Bank)
    (ws : List WriteEv) :
    evalWin memG memP memS4 memS8 [(none, .bra pc)] a ws = some (a, ws, some (pc, 1)) := rfl

theorem evalWin_alu {memG memP memS4 memS8 : Memory} {o : AluOp} {d : Reg}
    {srcs : List (Src Reg)} {more : List Op} {a : Bank} {ws : List WriteEv} {xs : List Nat}
    (hxs : srcs.mapM (readArg a) = some xs) (har : xs.length = o.arity)
    (hu : o.unspec xs = none) :
    evalWin memG memP memS4 memS8 ((none, .alu o d srcs) :: more) a ws =
      evalWin memG memP memS4 memS8 more (put a d (o.apply xs)) ws := by
  simp only [evalWin, stepOp, hxs, har, ite_true, hu]

theorem evalWin_ld_param {memG memP memS4 memS8 : Memory} {k : Nat} {d : Reg} {addr : Nat}
    {more : List Op} {a : Bank} {ws : List WriteEv} :
    evalWin memG memP memS4 memS8 ((none, .ld .weak (.sp .param) k [d] (.imm addr)) :: more) a ws =
      evalWin memG memP memS4 memS8 more (put a d (memP addr % 2 ^ (8 * k))) ws := rfl

theorem evalWin_ld_global {memG memP memS4 memS8 : Memory} {k : Nat} {d r : Reg} {off : Int}
    {more : List Op} {a : Bank} {ws : List WriteEv} :
    evalWin memG memP memS4 memS8
      ((none, .ld .weak (.sp .global) k [d] (.disp r 64 off)) :: more) a ws =
      evalWin memG memP memS4 memS8 more
        (put a d (memG (ofInt 64 ((a r : Int) + off)) % 2 ^ (8 * k))) ws := rfl

theorem evalWin_ld_global_v4 {memG memP memS4 memS8 : Memory} {d0 d1 d2 d3 r : Reg} {off : Int}
    {more : List Op} {a : Bank} {ws : List WriteEv} :
    evalWin memG memP memS4 memS8
      ((none, .ld .weak (.sp .global) 4 [d0, d1, d2, d3] (.disp r 64 off)) :: more) a ws =
      let addr := ofInt 64 ((a r : Int) + off)
      evalWin memG memP memS4 memS8 more
        (put (put (put (put a d0 (memG addr % 2 ^ 32)) d1 (memG (addr + 4) % 2 ^ 32))
          d2 (memG (addr + 8) % 2 ^ 32)) d3 (memG (addr + 12) % 2 ^ 32)) ws := rfl

theorem evalWin_ld_shared4 {memG memP memS4 memS8 : Memory} {d r : Reg} {off : Int}
    {more : List Op} {a : Bank} {ws : List WriteEv} :
    evalWin memG memP memS4 memS8
      ((none, .ld .weak (.sp .shared) 4 [d] (.disp r 32 off)) :: more) a ws =
      evalWin memG memP memS4 memS8 more
        (put a d (memS4 (ofInt 32 ((a r : Int) + off)) % 2 ^ 32)) ws := rfl

theorem evalWin_ld_shared8 {memG memP memS4 memS8 : Memory} {d r : Reg} {off : Int}
    {more : List Op} {a : Bank} {ws : List WriteEv} :
    evalWin memG memP memS4 memS8
      ((none, .ld .weak (.sp .shared) 8 [d] (.disp r 32 off)) :: more) a ws =
      evalWin memG memP memS4 memS8 more
        (put a d (memS8 (ofInt 32 ((a r : Int) + off)) % 2 ^ 64)) ws := rfl

theorem evalWin_st_shared {memG memP memS4 memS8 : Memory} {k : Nat} {r : Reg} {off : Int}
    {srcs : List (Src Reg)} {more : List Op} {a : Bank} {ws : List WriteEv} {vs : List Nat}
    (hvs : srcs.mapM (readArg a) = some vs) :
    evalWin memG memP memS4 memS8
      ((none, .st .weak (.sp .shared) k (.disp r 32 off) srcs) :: more) a ws =
      evalWin memG memP memS4 memS8 more a
        (ws ++ [(.shared, k, ofInt 32 ((a r : Int) + off), vs)]) := by
  simp only [evalWin, stepOp, hvs]

theorem evalWin_st_global {memG memP memS4 memS8 : Memory} {k : Nat} {r : Reg} {off : Int}
    {srcs : List (Src Reg)} {more : List Op} {a : Bank} {ws : List WriteEv} {vs : List Nat}
    (hvs : srcs.mapM (readArg a) = some vs) :
    evalWin memG memP memS4 memS8
      ((none, .st .weak (.sp .global) k (.disp r 64 off) srcs) :: more) a ws =
      evalWin memG memP memS4 memS8 more a
        (ws ++ [(.global, k, ofInt 64 ((a r : Int) + off), vs)]) := by
  simp only [evalWin, stepOp, hvs]

private theorem evalWin_cons_of_step {memG memP memS4 memS8 : Memory} {op : Op} {more : List Op}
    {a a' : Bank} {ws ws' : List WriteEv}
    (hst : stepOp memG memP memS4 memS8 op a ws = some (a', ws')) :
    evalWin memG memP memS4 memS8 (op :: more) a ws =
      evalWin memG memP memS4 memS8 more a' ws' := by
  rcases op with ⟨g, inst⟩
  cases g with
  | some _ => simp [stepOp] at hst
  | none =>
    cases inst with
    | bra _ => simp [stepOp] at hst
    | _ => simp [evalWin, hst]

/-- Composition of consecutive straight-line windows: if `c₁` completes without branching,
running `c₁ ++ c₂` equals running `c₂` from `c₁`'s resulting register bank and write log. -/
theorem evalWin_append {memG memP memS4 memS8 : Memory} :
    ∀ {c₁ c₂ : List Op} {a b : Bank} {ws₁ ws₂ : List WriteEv},
      evalWin memG memP memS4 memS8 c₁ a ws₁ = some (b, ws₂, none) →
      evalWin memG memP memS4 memS8 (c₁ ++ c₂) a ws₁ =
        evalWin memG memP memS4 memS8 c₂ b ws₂
  | [], _, _, _, _, _, h => by
    simp only [evalWin, Option.some.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl, _⟩; rfl
  | [(some (_, true), .bra _)], _, _, _, _, _, h => by simp [evalWin] at h
  | [(none, .bra _)], _, _, _, _, _, h => by simp [evalWin] at h
  | op :: more, c₂, a, b, ws₁, ws₂, h => by
    have hstep : ∃ a' ws', stepOp memG memP memS4 memS8 op a ws₁ = some (a', ws') ∧
        evalWin memG memP memS4 memS8 more a' ws' = some (b, ws₂, none) := by
      rcases op with ⟨g, inst⟩
      cases g with
      | some gp =>
        rcases gp with ⟨p, pol⟩
        cases pol <;> cases inst <;> cases more <;> simp [evalWin, stepOp] at h
      | none =>
        cases inst with
        | bra _ => cases more <;> simp [evalWin, stepOp] at h
        | _ =>
          simp only [evalWin] at h
          cases hst : stepOp memG memP memS4 memS8 (none, _) a ws₁ with
          | none => simp [hst] at h
          | some p => rw [hst] at h; exact ⟨p.1, p.2, rfl, h⟩
    rcases hstep with ⟨a', ws', hst, hmore⟩
    rw [List.cons_append, evalWin_cons_of_step hst]
    exact evalWin_append hmore

/-! ### Exact Bit-Arithmetic Lemmas -/

theorem ofInt32_of_lt {n : Nat} (hn : n < 2 ^ 32) : ofInt 32 (n : Int) = n := by
  unfold ofInt
  rw [Int.emod_eq_of_lt (by omega) (by exact_mod_cast hn), Int.toNat_natCast]

theorem toInt32_of_lt {n : Nat} (hn : n < 2 ^ 31) : toInt 32 n = (n : Int) := by
  unfold toInt
  rw [Nat.mod_eq_of_lt (by omega), ite_eq_left hn]

theorem shl32_exact {x k : Nat} (hk : k < 32) (hfit : x * 2 ^ k < 2 ^ 32) :
    alu (.shl 32) [x, k] = x * 2 ^ k := by
  change (x <<< (k % 2 ^ 32).min 32) % 2 ^ 32 = x * 2 ^ k
  have hmin : (k % 2 ^ 32).min 32 = k := by
    rw [Nat.mod_eq_of_lt (by omega)]; exact Nat.min_eq_left (by omega)
  rw [hmin, Nat.shiftLeft_eq, Nat.mod_eq_of_lt hfit]

theorem shl64_exact {x k : Nat} (hk : k < 64) (hfit : x * 2 ^ k < 2 ^ 64) :
    alu (.shl 64) [x, k] = x * 2 ^ k := by
  change (x <<< (k % 2 ^ 32).min 64) % 2 ^ 64 = x * 2 ^ k
  have hmin : (k % 2 ^ 32).min 64 = k := by
    rw [Nat.mod_eq_of_lt (by omega)]; exact Nat.min_eq_left (by omega)
  rw [hmin, Nat.shiftLeft_eq, Nat.mod_eq_of_lt hfit]

theorem mulWide32_exact {x y : Nat} (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    alu (.mulWide 32 false) [x, y] = x * y := by
  change ofInt 64 (((x % 2 ^ 32) * (y % 2 ^ 32) : Nat) : Int) = x * y
  rw [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  have hlt : x * y < 2 ^ 64 := by
    have := Nat.mul_le_mul (show x ≤ 2 ^ 32 - 1 by omega) (show y ≤ 2 ^ 32 - 1 by omega)
    omega
  exact ofInt64_of_lt hlt

theorem ofInt64_add (a b : Int) :
    alu (.add 64) [ofInt 64 a, ofInt 64 b] = ofInt 64 (a + b) := by
  unfold alu AluOp.apply ofInt
  have h1 : 0 ≤ a % 2 ^ 64 := Int.emod_nonneg a (by omega)
  have h2 : 0 ≤ b % 2 ^ 64 := Int.emod_nonneg b (by omega)
  have h3 : ((a % 2 ^ 64).toNat + (b % 2 ^ 64).toNat : Int) = a % 2 ^ 64 + b % 2 ^ 64 := by omega
  have h4 : ((((a % 2 ^ 64).toNat + (b % 2 ^ 64).toNat) % 2 ^ 64 : Nat) : Int) =
      (a + b) % 2 ^ 64 := by
    rw [Int.natCast_emod, Int.natCast_add, h3]
    push_cast
    rw [Int.add_emod_emod, Int.emod_add_emod]
  omega

theorem ofInt64_sub (a b : Int) :
    alu (.sub 64) [ofInt 64 a, ofInt 64 b] = ofInt 64 (a - b) := by
  unfold alu AluOp.apply ofInt
  have h1 : 0 ≤ a % 2 ^ 64 := Int.emod_nonneg a (by omega)
  have h2 : 0 ≤ b % 2 ^ 64 := Int.emod_nonneg b (by omega)
  have h3 : ((a % 2 ^ 64).toNat : Int) - ((b % 2 ^ 64).toNat : Int) =
      a % 2 ^ 64 - b % 2 ^ 64 := by omega
  rw [h3, Int.sub_emod, Int.emod_emod, Int.emod_emod, ← Int.sub_emod]

private theorem nat_shiftLeft_or_eq_add : ∀ k a b, b < 2 ^ k → (a <<< k) ||| b = (a <<< k) + b
  | 0, a, b, hb => by
    have : b = 0 := by omega
    subst this; simp
  | k + 1, a, b, hb => by
    have hpow : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ, Nat.mul_comm]
    have hdiv_or : ((a <<< (k + 1)) ||| b) / 2 = (a <<< k) ||| (b / 2) := by
      apply Nat.eq_of_testBit_eq; intro j
      rw [Nat.testBit_or, show ((a <<< (k + 1)) ||| b) / 2 = ((a <<< (k + 1)) ||| b) >>> 1 from rfl,
        Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_shiftLeft,
        show b / 2 = b >>> 1 from rfl, Nat.testBit_shiftRight]
      simp only [show 1 + j ≥ k + 1 ↔ j ≥ k by omega, show 1 + j - (k + 1) = j - k by omega]
    have hmod_or : ((a <<< (k + 1)) ||| b) % 2 = b % 2 := by
      have htb := Nat.testBit_or (a <<< (k + 1)) b 0
      rw [Nat.testBit_shiftLeft] at htb
      simp only [Nat.not_le_of_gt (Nat.zero_lt_succ k), decide_false, Bool.false_and,
        Bool.false_or, Nat.testBit_zero] at htb
      rcases Nat.mod_two_eq_zero_or_one ((a <<< (k + 1)) ||| b) with h1 | h1 <;>
        rcases Nat.mod_two_eq_zero_or_one b with h2 | h2 <;> simp_all
    have hih : (a <<< k) ||| (b / 2) = (a <<< k) + (b / 2) :=
      nat_shiftLeft_or_eq_add k a (b / 2) (by rw [hpow] at hb; omega)
    have hsh : a <<< (k + 1) = 2 * (a <<< k) := by
      rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, hpow]; ring
    omega

/-- **NVCC `or.b64` Address-Optimization Soundness (`S[29]`, `V[40]`)**:
Because `20480 = 10 * 2^11` has its bottom 11 bits identically zero and `tid * 8 < 2048 = 2^11`
for every thread `tid < 256`, bitwise OR equals exact integer addition:
`(localRow * 20480) ||| (tid * 8) = localRow * 20480 + tid * 8`. -/
theorem or64_row_tid_eq_add {localRow tid : Nat} (hlr : localRow < rowTileLimit) (htid : tid < 256) :
    alu (.or 64) [localRow * 20480, tid * 8] = localRow * 20480 + tid * 8 := by
  have hmul_eq : localRow * 20480 = (localRow * 10) <<< 11 := by
    rw [Nat.shiftLeft_eq]; ring
  have hor_nat : (localRow * 20480) ||| (tid * 8) = localRow * 20480 + tid * 8 := by
    rw [hmul_eq, nat_shiftLeft_or_eq_add 11 (localRow * 10) (tid * 8) (by omega)]
  have hfit : localRow * 20480 + tid * 8 < 2 ^ 64 := by unfold rowTileLimit at hlr; omega
  change ((localRow * 20480) ||| (tid * 8)) % 2 ^ 64 = localRow * 20480 + tid * 8
  rw [hor_nat, Nat.mod_eq_of_lt hfit]

/-- **16-Byte Align-Up No-Op Soundness (`(ptr + off + 15) &&& (-16) = ptr + off`)**:
Whenever `ptr % 16 = 0`, `off % 16 = 0`, and `ptr + off + 15 < 2^64`, NVCC's vector-load
alignment sequence `add.s64 (off + 15); and.b64 -16` recovers the exact address `ptr + off`. -/
theorem align16_exact {ptr off : Nat} (hp : ptr % 16 = 0) (ho : off % 16 = 0)
    (hfit : ptr + off + 15 < 2 ^ 64) :
    alu (.and 64) [alu (.add 64) [ptr, off + 15], 18446744073709551600] = ptr + off := by
  rw [add_lt (by omega)]
  have hsum : ptr + (off + 15) = (ptr + off) + 15 := by omega
  rw [hsum]
  have hdiv : (ptr + off) % 16 = 0 := by omega
  set q := (ptr + off) / 16
  have hpo : ptr + off = q * 16 := by omega
  have hq_lt : q < 2 ^ 60 := by omega
  have hmask : (18446744073709551600 : Nat) = (2 ^ 60 - 1) <<< 4 := by decide
  have hlt_and : ((ptr + off + 15) &&& 18446744073709551600) < 2 ^ 64 :=
    lt_of_le_of_lt Nat.and_le_left (by omega)
  change ((ptr + off + 15) &&& 18446744073709551600) % 2 ^ 64 = ptr + off
  rw [Nat.mod_eq_of_lt hlt_and]
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and, hmask, Nat.testBit_shiftLeft]
  have hlhs : ptr + off + 15 = (q <<< 4) + 15 := by rw [Nat.shiftLeft_eq]; omega
  have hrhs : ptr + off = q <<< 4 := by rw [Nat.shiftLeft_eq]; omega
  rw [hlhs, hrhs, Nat.testBit_shiftLeft]
  by_cases hi4 : i < 4
  · simp [show ¬(4 ≤ i) by omega]
  · by_cases hi64 : i < 64
    · simp only [show 4 ≤ i by omega, decide_true, Bool.true_and, Nat.testBit_two_pow_sub_one,
        show i - 4 < 60 by omega, Bool.and_true]
      rw [Nat.testBit, Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
      have hdiv_eq : ((q <<< 4) + 15) / 2 ^ i = q / 2 ^ (i - 4) := by
        rw [Nat.shiftLeft_eq, show 2 ^ i = 2 ^ 4 * 2 ^ (i - 4) by
          rw [← Nat.pow_add]; congr 1; omega, ← Nat.div_div_eq_div_mul]
        have hstep : (q * 2 ^ 4 + 15) / 2 ^ 4 = q := by omega
        rw [hstep]
      rw [hdiv_eq]
    · have h0 : ((q <<< 4) + 15).testBit i = false := by
        apply Nat.testBit_lt_two_pow
        have : 2 ^ 64 ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) (by omega)
        rw [Nat.shiftLeft_eq]; omega
      have h1 : q.testBit (i - 4) = false := by
        apply Nat.testBit_lt_two_pow
        have : 2 ^ 60 ≤ 2 ^ (i - 4) := Nat.pow_le_pow_right (by omega) (by omega)
        omega
      simp [h0, h1]

theorem not32_eq {x : Nat} (hx : x < 2 ^ 32) :
    alu (.not 32) [x] = (2 ^ 32 - 1) - x := by
  change 2 ^ 32 - 1 - x % 2 ^ 32 = (2 ^ 32 - 1) - x
  rw [Nat.mod_eq_of_lt hx]

theorem not64_eq {x : Nat} (hx : x < 2 ^ 64) :
    alu (.not 64) [x] = (2 ^ 64 - 1) - x := by
  change 2 ^ 64 - 1 - x % 2 ^ 64 = (2 ^ 64 - 1) - x
  rw [Nat.mod_eq_of_lt hx]

theorem cmp_gt64_signed {x y : Int} (hxlo : -(2 ^ 63) ≤ x) (hxhi : x < 2 ^ 63)
    (hylo : -(2 ^ 63) ≤ y) (hyhi : y < 2 ^ 63) :
    alu (.setp .gt 64 true) [ofInt 64 x, ofInt 64 y] = if x > y then 1 else 0 := by
  change (if Cmp.on .gt 64 true (ofInt 64 x) (ofInt 64 y) then 1 else 0) = _
  unfold Cmp.on Cmp.test
  simp only [ite_true, toInt64_ofInt64 hxlo hxhi, toInt64_ofInt64 hylo hyhi]
  by_cases h : x > y
  · rw [decide_eq_true (by omega), ite_eq_left h]; rfl
  · rw [decide_eq_false (by omega), ite_eq_right h]; rfl

theorem cmp_lt32_unsigned {x y : Nat} (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    alu (.setp .lt 32 false) [x, y] = if x < y then 1 else 0 := by
  change (if Cmp.on .lt 32 false x y then 1 else 0) = _
  unfold Cmp.on Cmp.test
  simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  by_cases h : x < y
  · rw [decide_eq_true (by omega), ite_eq_left h]; rfl
  · rw [decide_eq_false (by omega), ite_eq_right h]; rfl

theorem cmp_lt64_signed_nat {x y : Nat} (hx : x < 2 ^ 63) (hy : y < 2 ^ 63) :
    alu (.setp .lt 64 true) [x, y] = if x < y then 1 else 0 := by
  change (if Cmp.on .lt 64 true x y then 1 else 0) = _
  unfold Cmp.on Cmp.test
  simp only [ite_true, toInt64_of_lt hx, toInt64_of_lt hy]
  by_cases h : x < y
  · rw [decide_eq_true (by omega), ite_eq_left h]; rfl
  · rw [decide_eq_false (by omega), ite_eq_right h]; rfl

theorem cmp_lt64_unsigned {x y : Nat} (hx : x < 2 ^ 64) (hy : y < 2 ^ 64) :
    alu (.setp .lt 64 false) [x, y] = if x < y then 1 else 0 := by
  change (if Cmp.on .lt 64 false x y then 1 else 0) = _
  unfold Cmp.on Cmp.test
  simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  by_cases h : x < y
  · rw [decide_eq_true (by omega), ite_eq_left h]; rfl
  · rw [decide_eq_false (by omega), ite_eq_right h]; rfl

theorem cmp_ge64_unsigned {x y : Nat} (hx : x < 2 ^ 64) (hy : y < 2 ^ 64) :
    alu (.setp .ge 64 false) [x, y] = if y ≤ x then 1 else 0 := by
  change (if Cmp.on .ge 64 false x y then 1 else 0) = _
  unfold Cmp.on Cmp.test
  simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  by_cases h : y ≤ x
  · rw [decide_eq_true (by omega), ite_eq_left h]; rfl
  · rw [decide_eq_false (by omega), ite_eq_right h]; rfl

theorem cmp_gt32_signed_nat {x y : Nat} (hx : x < 2 ^ 31) (hy : y < 2 ^ 31) :
    alu (.setp .gt 32 true) [x, y] = if y < x then 1 else 0 := by
  change (if Cmp.on .gt 32 true x y then 1 else 0) = _
  unfold Cmp.on Cmp.test
  simp only [ite_true, toInt32_of_lt hx, toInt32_of_lt hy]
  by_cases h : y < x
  · rw [decide_eq_true (by omega), ite_eq_left h]; rfl
  · rw [decide_eq_false (by omega), ite_eq_right h]; rfl

theorem rem32_unspec {x y : Nat} (hy0 : 0 < y) (hy : y < 2 ^ 32) :
    (AluOp.rem 32 false).unspec [x, y] = none := by
  unfold AluOp.unspec
  split_ifs
  · omega
  · rfl

theorem rem64_unspec {x y : Nat} (hy0 : 0 < y) (hy : y < 2 ^ 64) :
    (AluOp.rem 64 false).unspec [x, y] = none := by
  unfold AluOp.unspec
  split_ifs
  · omega
  · rfl

/-- Exact 10-instruction PTX signed floor-midpoint `(lo + hi) / 2` used in all 7 `_bisect` loops. -/
def middle32 (l h : Nat) : Nat :=
  let sum := alu (.add 32) [l, h]
  let sign := alu (.shr 32 false) [sum, 31]
  let adj := alu (.add 32) [sum, sign]
  let q := alu (.shr 32 true) [adj, 1]
  let even := alu (.and 32) [adj, 4294967294]
  let odd := alu (.setp .ne 32 false) [sum, even]
  let neg := alu (.setp .lt 32 true) [sum, 0]
  let corr := alu (.and 1) [neg, odd]
  let fix := alu .selp [4294967295, 0, corr]
  alu (.add 32) [q, fix]

theorem middle32_exact {l h : Nat} (hsum : l + h < 2 ^ 31) :
    middle32 l h = (l + h) / 2 := by
  unfold middle32
  dsimp only
  have h1 : alu (.add 32) [l, h] = l + h := add_lt (by omega)
  have h2 : alu (.shr 32 false) [l + h, 31] = 0 := by
    change ((l + h) % 2 ^ 32) >>> (31 % 2 ^ 32).min 32 = 0
    have hmin : (31 % 2 ^ 32).min 32 = 31 := by decide
    rw [Nat.mod_eq_of_lt (by omega), hmin, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hsum]
  have h3 : alu (.add 32) [l + h, 0] = l + h := add_lt (by omega)
  have h4 : alu (.shr 32 true) [l + h, 1] = (l + h) / 2 := by
    change ofInt 32 (toInt 32 (l + h) / 2 ^ Nat.min (1 % 2 ^ 32) 32) = (l + h) / 2
    rw [toInt32_of_lt hsum]
    have hmin : Nat.min (1 % 2 ^ 32) 32 = 1 := rfl
    rw [hmin]
    have hdiv : ((l + h : Nat) : Int) / 2 ^ 1 = (((l + h) / 2 : Nat) : Int) := by
      have : (2 ^ 1 : Int) = ((2 : Nat) : Int) := by norm_num
      rw [this]; exact (Int.natCast_ediv (l + h) 2).symm
    rw [hdiv]
    exact ofInt32_of_lt (by omega)
  have h5 : alu (.setp .lt 32 true) [l + h, 0] = 0 := by
    change (if Cmp.on .lt 32 true (l + h) 0 then 1 else 0) = 0
    unfold Cmp.on Cmp.test
    simp only [ite_true, toInt32_of_lt hsum, toInt32_of_lt (show 0 < 2 ^ 31 by decide)]
    rw [decide_eq_false (by omega)]; rfl
  have h6 : ∀ b, alu (.and 1) [0, b] = 0 := fun b => by
    change (0 &&& b) % 2 = 0; simp
  rw [h1, h2, h3, h4, h5, h6]
  change alu (.add 32) [(l + h) / 2, 0] = (l + h) / 2
  exact add_lt (by omega)

/-! ## 2. Exact Prologue, `global_row` & `FLAG_MASKED` Gate (`drawSample` & `drawVerify`) -/

/-- **`drawSample` Prologue & Masked-Row Gate (`PC 11..24`)**:
Computes exact 64-bit `global_row = rowOffset + localRow`, reads `row_u32[localRow, 4]` at
`rowU32Ptr + localRow * 32 + 16`, reads `seeds[global_row]`, computes `&positions[global_row]`,
and branches to the tail store `PC 514` (writing `eos` from `r9`) iff `(ru4 &&& 1) ≠ 0`. -/
theorem drawSample_prologue_mask_ptx (memG memP memS4 memS8 : Memory) (a : Bank)
    (seedsPtr posPtr rowU32Ptr rowOffset localRow tid ru4 seedVal : Nat)
    (hroff : rowOffset < 2 ^ 31) (hlr : localRow < rowTileLimit) (_htid : tid < 256)
    (hru32 : rowU32Ptr + localRow * 32 + 16 < 2 ^ 64)
    (hseeds : seedsPtr + (rowOffset + localRow) * 8 < 2 ^ 64)
    (hpos : posPtr + (rowOffset + localRow) * 8 < 2 ^ 64)
    (hru4 : ru4 < 2 ^ 32) (hseed : seedVal < 2 ^ 64)
    (hmem_ru : memG (rowU32Ptr + localRow * 32 + 16) = ru4)
    (hmem_sd : memG (seedsPtr + (rowOffset + localRow) * 8) = seedVal)
    (ha0 : a 0 = localRow) (ha1 : a 1 = tid)
    (ha3 : a 3 = seedsPtr) (ha4 : a 4 = posPtr) (ha5 : a 5 = rowU32Ptr)
    (ha8 : a 8 = rowOffset) :
    ∃ b, evalWin memG memP memS4 memS8 (window drawSample.program 11 14) a [] =
      some (b, [], some (514, if (ru4 &&& 1) = 0 then 0 else 1)) ∧
      b 14 = tid ∧ b 15 = localRow ∧ b 16 = rowOffset + localRow ∧
      b 24 = seedVal ∧ b 25 = posPtr + (rowOffset + localRow) * 8 := by
  have hw : window drawSample.program 11 14 =
      [ (none, .alu .mov 13 [.reg 0]),
        (none, .alu .mov 14 [.reg 1]),
        (none, .alu (.cvt 64 32 false) 15 [.reg 13]),
        (none, .alu (.add 64) 16 [.reg 8, .reg 15]),
        (none, .alu (.mulWide 32 false) 17 [.reg 13, .imm 32]),
        (none, .alu (.add 64) 18 [.reg 5, .reg 17]),
        (none, .ld .weak (.sp .global) 4 [19] (.disp 18 64 16)),
        (none, .alu (.and 32) 20 [.reg 19, .imm 1]),
        (none, .alu (.setp .ne 32 false) 21 [.reg 20, .imm 0]),
        (none, .alu (.shl 64) 22 [.reg 16, .imm 3]),
        (none, .alu (.add 64) 23 [.reg 3, .reg 22]),
        (none, .ld .weak (.sp .global) 8 [24] (.disp 23 64 0)),
        (none, .alu (.add 64) 25 [.reg 4, .reg 22]),
        (some (21, true), .bra 514) ] := by
    rw [window_of_body drawSample.line drawSample.body 11 14 (by decide)]; rfl
  rw [hw]
  have hlr32 : localRow < 2 ^ 32 := by unfold rowTileLimit at hlr; omega
  have hg := global_row_int64_exact rowOffset localRow hroff hlr
  have hmul32 : alu (.mulWide 32 false) [localRow, 32] = localRow * 32 :=
    mulWide32_exact hlr32 (by decide)
  have hru_addr : alu (.add 64) [rowU32Ptr, localRow * 32] = rowU32Ptr + localRow * 32 :=
    add_lt (by omega)
  have hru_disp : ofInt 64 (((rowU32Ptr + localRow * 32 : Nat) : Int) + 16) =
      rowU32Ptr + localRow * 32 + 16 := by
    have : ((rowU32Ptr + localRow * 32 : Nat) : Int) + 16 =
        ((rowU32Ptr + localRow * 32 + 16 : Nat) : Int) := by omega
    rw [this]; exact ofInt64_of_lt (by omega)
  have hand1 : alu (.and 32) [ru4, 1] = ru4 &&& 1 := by
    change (ru4 &&& 1) % 2 ^ 32 = ru4 &&& 1
    exact Nat.mod_eq_of_lt (lt_of_le_of_lt Nat.and_le_right (by decide))
  have hne0 : alu (.setp .ne 32 false) [ru4 &&& 1, 0] = if (ru4 &&& 1) = 0 then 0 else 1 := by
    change (if Cmp.on .ne 32 false (ru4 &&& 1) 0 then 1 else 0) = _
    unfold Cmp.on Cmp.test
    have hlt1 : ru4 &&& 1 < 2 ^ 32 := lt_of_le_of_lt Nat.and_le_right (by decide)
    simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hlt1, Nat.zero_mod]
    by_cases h0 : (ru4 &&& 1) = 0
    · simp [h0]
    · have hne : (((ru4 &&& 1 : Nat) : Int) == ((0 : Nat) : Int)) = false :=
        beq_false_of_ne (by omega)
      simp only [bne, hne, Bool.not_false, ite_true, h0, ite_false]
  have hshl3 : alu (.shl 64) [rowOffset + localRow, 3] = (rowOffset + localRow) * 8 :=
    shl64_exact (by decide) (by omega)
  have hsd_addr : alu (.add 64) [seedsPtr, (rowOffset + localRow) * 8] =
      seedsPtr + (rowOffset + localRow) * 8 := add_lt (by omega)
  have hsd_disp : ofInt 64 (((seedsPtr + (rowOffset + localRow) * 8 : Nat) : Int) + 0) =
      seedsPtr + (rowOffset + localRow) * 8 := by
    rw [add_zero]; exact ofInt64_of_lt (by omega)
  have hpos_addr : alu (.add 64) [posPtr, (rowOffset + localRow) * 8] =
      posPtr + (rowOffset + localRow) * 8 := add_lt (by omega)
  rw [evalWin_alu (xs := [localRow]) (by simp [readArg, ha0]) rfl rfl]
  rw [evalWin_alu (xs := [tid]) (by simp [readArg, put, ha1]) rfl rfl]
  rw [evalWin_alu (xs := [localRow]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.cvt 64 32 false).apply [localRow] = localRow from hg.2.1]
  rw [evalWin_alu (xs := [rowOffset, localRow]) (by simp [readArg, put, ha8]) rfl rfl]
  rw [show (AluOp.add 64).apply [rowOffset, localRow] = rowOffset + localRow from hg.2.2.1]
  rw [evalWin_alu (xs := [localRow, 32]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.mulWide 32 false).apply [localRow, 32] = localRow * 32 from hmul32]
  rw [evalWin_alu (xs := [rowU32Ptr, localRow * 32]) (by simp [readArg, put, ha5]) rfl rfl]
  rw [show (AluOp.add 64).apply [rowU32Ptr, localRow * 32] = rowU32Ptr + localRow * 32 from hru_addr]
  rw [evalWin_ld_global]
  simp only [put_self, hru_disp, hmem_ru, Nat.mod_eq_of_lt hru4]
  rw [evalWin_alu (xs := [ru4, 1]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.and 32).apply [ru4, 1] = ru4 &&& 1 from hand1]
  rw [evalWin_alu (xs := [ru4 &&& 1, 0]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.setp .ne 32 false).apply [ru4 &&& 1, 0] =
      (if (ru4 &&& 1) = 0 then 0 else 1) from hne0]
  rw [evalWin_alu (xs := [rowOffset + localRow, 3]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.shl 64).apply [rowOffset + localRow, 3] = (rowOffset + localRow) * 8 from hshl3]
  rw [evalWin_alu (xs := [seedsPtr, (rowOffset + localRow) * 8]) (by simp [readArg, put, ha3]) rfl rfl]
  rw [show (AluOp.add 64).apply [seedsPtr, (rowOffset + localRow) * 8] =
      seedsPtr + (rowOffset + localRow) * 8 from hsd_addr]
  rw [evalWin_ld_global]
  simp only [put_self, hsd_disp, hmem_sd, Nat.mod_eq_of_lt hseed]
  rw [evalWin_alu (xs := [posPtr, (rowOffset + localRow) * 8]) (by simp [readArg, put, ha4]) rfl rfl]
  rw [show (AluOp.add 64).apply [posPtr, (rowOffset + localRow) * 8] =
      posPtr + (rowOffset + localRow) * 8 from hpos_addr]
  rw [evalWin_condBra_some (v := if (ru4 &&& 1) = 0 then 0 else 1) (by simp [put])]
  exact ⟨_, rfl, by simp [put], by simp [put], by simp [put], by simp [put], by simp [put]⟩

/-- **`drawVerify` Prologue & Masked-Row Gate (`PC 15..36`)**:
Computes exact 64-bit `global_row = rowOffset + localRow`, `probs + global_row * 655360`,
reads `row_u32[localRow, 4]`, `seeds[global_row]`, `positions[global_row]`, and 1-byte
`verify[global_row]`, initializes `ok = 0` (`r38 = 0`), and branches to `PC 1376` (tail store
writing `eos` and `accepted = 0`) iff `(ru4 &&& 1) ≠ 0`. -/
theorem drawVerify_prologue_mask_ptx (memG memP memS4 memS8 : Memory) (a : Bank)
    (probsPtr seedsPtr posPtr verifyPtr rowU32Ptr rowOffset localRow tid
      ru4 seedVal posVal activeVal : Nat)
    (hroff : rowOffset < 2 ^ 31) (hlr : localRow < rowTileLimit) (_htid : tid < 256)
    (hru32 : rowU32Ptr + localRow * 32 + 16 < 2 ^ 64)
    (hprobs : probsPtr + (rowOffset + localRow) * rowBytes < 2 ^ 64)
    (hseeds : seedsPtr + (rowOffset + localRow) * 8 < 2 ^ 64)
    (hpos : posPtr + (rowOffset + localRow) * 8 < 2 ^ 64)
    (hver : verifyPtr + (rowOffset + localRow) < 2 ^ 64)
    (hru4 : ru4 < 2 ^ 32) (hseed : seedVal < 2 ^ 64) (hposv : posVal < 2 ^ 64)
    (hact : activeVal < 2 ^ 8)
    (hmem_ru : memG (rowU32Ptr + localRow * 32 + 16) = ru4)
    (hmem_sd : memG (seedsPtr + (rowOffset + localRow) * 8) = seedVal)
    (hmem_ps : memG (posPtr + (rowOffset + localRow) * 8) = posVal)
    (hmem_vf : memG (verifyPtr + (rowOffset + localRow)) = activeVal)
    (ha0 : a 0 = localRow) (ha1 : a 1 = tid)
    (ha2 : a 2 = probsPtr) (ha3 : a 3 = seedsPtr) (ha4 : a 4 = posPtr)
    (ha7 : a 7 = verifyPtr) (ha8 : a 8 = rowU32Ptr) (ha13 : a 13 = rowOffset) :
    ∃ b, evalWin memG memP memS4 memS8 (window drawVerify.program 15 22) a [] =
      some (b, [], some (1376, if (ru4 &&& 1) = 0 then 0 else 1)) ∧
      b 19 = tid ∧ b 21 = localRow ∧ b 22 = rowOffset + localRow ∧
      b 30 = probsPtr + (rowOffset + localRow) * rowBytes ∧
      b 33 = seedVal ∧ b 35 = posVal ∧ b 37 = activeVal ∧ b 38 = 0 := by
  have hw : window drawVerify.program 15 22 =
      [ (none, .alu .mov 18 [.reg 0]),
        (none, .alu .mov 19 [.reg 1]),
        (none, .alu (.cvt 64 32 true) 20 [.reg 13]),
        (none, .alu (.cvt 64 32 false) 21 [.reg 18]),
        (none, .alu (.add 64) 22 [.reg 20, .reg 21]),
        (none, .alu (.mulWide 32 false) 23 [.reg 18, .imm 32]),
        (none, .alu (.add 64) 24 [.reg 8, .reg 23]),
        (none, .ld .weak (.sp .global) 4 [25] (.disp 24 64 16)),
        (none, .alu (.and 32) 26 [.reg 25, .imm 1]),
        (none, .alu (.setp .ne 32 false) 27 [.reg 26, .imm 0]),
        (none, .alu (.mulLo 64) 28 [.reg 22, .imm 163840]),
        (none, .alu (.shl 64) 29 [.reg 28, .imm 2]),
        (none, .alu (.add 64) 30 [.reg 2, .reg 29]),
        (none, .alu (.shl 64) 31 [.reg 22, .imm 3]),
        (none, .alu (.add 64) 32 [.reg 3, .reg 31]),
        (none, .ld .weak (.sp .global) 8 [33] (.disp 32 64 0)),
        (none, .alu (.add 64) 34 [.reg 4, .reg 31]),
        (none, .ld .weak (.sp .global) 8 [35] (.disp 34 64 0)),
        (none, .alu (.add 64) 36 [.reg 7, .reg 22]),
        (none, .ld .weak (.sp .global) 1 [37] (.disp 36 64 0)),
        (none, .alu .mov 38 [.imm 0]),
        (some (27, true), .bra 1376) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 15 22 (by decide)]; rfl
  rw [hw]
  have hlr32 : localRow < 2 ^ 32 := by unfold rowTileLimit at hlr; omega
  have hg := global_row_int64_exact rowOffset localRow hroff hlr
  have hmul32 : alu (.mulWide 32 false) [localRow, 32] = localRow * 32 :=
    mulWide32_exact hlr32 (by decide)
  have hru_addr : alu (.add 64) [rowU32Ptr, localRow * 32] = rowU32Ptr + localRow * 32 :=
    add_lt (by omega)
  have hru_disp : ofInt 64 (((rowU32Ptr + localRow * 32 : Nat) : Int) + 16) =
      rowU32Ptr + localRow * 32 + 16 := by
    have : ((rowU32Ptr + localRow * 32 : Nat) : Int) + 16 =
        ((rowU32Ptr + localRow * 32 + 16 : Nat) : Int) := by omega
    rw [this]; exact ofInt64_of_lt (by omega)
  have hand1 : alu (.and 32) [ru4, 1] = ru4 &&& 1 := by
    change (ru4 &&& 1) % 2 ^ 32 = ru4 &&& 1
    exact Nat.mod_eq_of_lt (lt_of_le_of_lt Nat.and_le_right (by decide))
  have hne0 : alu (.setp .ne 32 false) [ru4 &&& 1, 0] = if (ru4 &&& 1) = 0 then 0 else 1 := by
    change (if Cmp.on .ne 32 false (ru4 &&& 1) 0 then 1 else 0) = _
    unfold Cmp.on Cmp.test
    have hlt1 : ru4 &&& 1 < 2 ^ 32 := lt_of_le_of_lt Nat.and_le_right (by decide)
    simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hlt1, Nat.zero_mod]
    by_cases h0 : (ru4 &&& 1) = 0
    · simp [h0]
    · have hne : (((ru4 &&& 1 : Nat) : Int) == ((0 : Nat) : Int)) = false :=
        beq_false_of_ne (by omega)
      simp only [bne, hne, Bool.not_false, ite_true, h0, ite_false]
  have hpr_addr : alu (.add 64) [probsPtr, (rowOffset + localRow) * rowBytes] =
      probsPtr + (rowOffset + localRow) * rowBytes := add_lt (by omega)
  have hshl3 : alu (.shl 64) [rowOffset + localRow, 3] = (rowOffset + localRow) * 8 :=
    shl64_exact (by decide) (by omega)
  have hsd_addr : alu (.add 64) [seedsPtr, (rowOffset + localRow) * 8] =
      seedsPtr + (rowOffset + localRow) * 8 := add_lt (by omega)
  have hsd_disp : ofInt 64 (((seedsPtr + (rowOffset + localRow) * 8 : Nat) : Int) + 0) =
      seedsPtr + (rowOffset + localRow) * 8 := by rw [add_zero]; exact ofInt64_of_lt (by omega)
  have hps_addr : alu (.add 64) [posPtr, (rowOffset + localRow) * 8] =
      posPtr + (rowOffset + localRow) * 8 := add_lt (by omega)
  have hps_disp : ofInt 64 (((posPtr + (rowOffset + localRow) * 8 : Nat) : Int) + 0) =
      posPtr + (rowOffset + localRow) * 8 := by rw [add_zero]; exact ofInt64_of_lt (by omega)
  have hvf_addr : alu (.add 64) [verifyPtr, rowOffset + localRow] =
      verifyPtr + (rowOffset + localRow) := add_lt (by omega)
  have hvf_disp : ofInt 64 (((verifyPtr + (rowOffset + localRow) : Nat) : Int) + 0) =
      verifyPtr + (rowOffset + localRow) := by rw [add_zero]; exact ofInt64_of_lt (by omega)
  rw [evalWin_alu (xs := [localRow]) (by simp [readArg, ha0]) rfl rfl]
  rw [evalWin_alu (xs := [tid]) (by simp [readArg, put, ha1]) rfl rfl]
  rw [evalWin_alu (xs := [rowOffset]) (by simp [readArg, put, ha13]) rfl rfl]
  rw [show (AluOp.cvt 64 32 true).apply [rowOffset] = rowOffset from hg.1]
  rw [evalWin_alu (xs := [localRow]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.cvt 64 32 false).apply [localRow] = localRow from hg.2.1]
  rw [evalWin_alu (xs := [rowOffset, localRow]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.add 64).apply [rowOffset, localRow] = rowOffset + localRow from hg.2.2.1]
  rw [evalWin_alu (xs := [localRow, 32]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.mulWide 32 false).apply [localRow, 32] = localRow * 32 from hmul32]
  rw [evalWin_alu (xs := [rowU32Ptr, localRow * 32]) (by simp [readArg, put, ha8]) rfl rfl]
  rw [show (AluOp.add 64).apply [rowU32Ptr, localRow * 32] = rowU32Ptr + localRow * 32 from hru_addr]
  rw [evalWin_ld_global]
  simp only [put_self, hru_disp, hmem_ru, Nat.mod_eq_of_lt hru4]
  rw [evalWin_alu (xs := [ru4, 1]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.and 32).apply [ru4, 1] = ru4 &&& 1 from hand1]
  rw [evalWin_alu (xs := [ru4 &&& 1, 0]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.setp .ne 32 false).apply [ru4 &&& 1, 0] =
      (if (ru4 &&& 1) = 0 then 0 else 1) from hne0]
  rw [evalWin_alu (xs := [rowOffset + localRow, 163840]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.mulLo 64).apply [rowOffset + localRow, 163840] =
      (rowOffset + localRow) * vocabSize from hg.2.2.2.2.1]
  rw [evalWin_alu (xs := [(rowOffset + localRow) * vocabSize, 2]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.shl 64).apply [(rowOffset + localRow) * vocabSize, 2] =
      (rowOffset + localRow) * rowBytes from hg.2.2.2.2.2.1]
  rw [evalWin_alu (xs := [probsPtr, (rowOffset + localRow) * rowBytes])
    (by simp [readArg, put, ha2]) rfl rfl]
  rw [show (AluOp.add 64).apply [probsPtr, (rowOffset + localRow) * rowBytes] =
      probsPtr + (rowOffset + localRow) * rowBytes from hpr_addr]
  rw [evalWin_alu (xs := [rowOffset + localRow, 3]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.shl 64).apply [rowOffset + localRow, 3] = (rowOffset + localRow) * 8 from hshl3]
  rw [evalWin_alu (xs := [seedsPtr, (rowOffset + localRow) * 8]) (by simp [readArg, put, ha3]) rfl rfl]
  rw [show (AluOp.add 64).apply [seedsPtr, (rowOffset + localRow) * 8] =
      seedsPtr + (rowOffset + localRow) * 8 from hsd_addr]
  rw [evalWin_ld_global]
  simp only [put_self, hsd_disp, hmem_sd, Nat.mod_eq_of_lt hseed]
  rw [evalWin_alu (xs := [posPtr, (rowOffset + localRow) * 8]) (by simp [readArg, put, ha4]) rfl rfl]
  rw [show (AluOp.add 64).apply [posPtr, (rowOffset + localRow) * 8] =
      posPtr + (rowOffset + localRow) * 8 from hps_addr]
  rw [evalWin_ld_global]
  simp only [put_self, hps_disp, hmem_ps, Nat.mod_eq_of_lt hposv]
  rw [evalWin_alu (xs := [verifyPtr, rowOffset + localRow]) (by simp [readArg, put, ha7]) rfl rfl]
  rw [show (AluOp.add 64).apply [verifyPtr, rowOffset + localRow] =
      verifyPtr + (rowOffset + localRow) from hvf_addr]
  rw [evalWin_ld_global]
  simp only [put_self, hvf_disp, hmem_vf, Nat.mod_eq_of_lt hact]
  rw [evalWin_alu (xs := [0]) (by simp [readArg]) rfl rfl]
  rw [evalWin_condBra_some (v := if (ru4 &&& 1) = 0 then 0 else 1) (by simp [put])]
  exact ⟨_, rfl, by simp [put], by simp [put], by simp [put], by simp [put], by simp [put],
    by simp [put], by simp [put], by simp [put]⟩

/-! ## 3. Exact 10-Split `_sum_group_totals` PTX Refinement (`part_p` & `part_q`) -/

/-- Exact 6-instruction address prologue of `_sum_group_totals` (`or.b64` optimization):
computes `basePtr = partPtr + localRow * 81920 + tid * 32` (exact 16-byte aligned). -/
def sumAddrCode (rRow rTid rPart rOut : Nat) : List Op :=
  [ (none, .alu (.mulLo 64) (rOut - 5) [.reg rRow, .imm 20480]),
    (none, .alu (.shl 32) (rOut - 4) [.reg rTid, .imm 3]),
    (none, .alu (.cvt 64 32 false) (rOut - 3) [.reg (rOut - 4)]),
    (none, .alu (.or 64) (rOut - 2) [.reg (rOut - 5), .reg (rOut - 3)]),
    (none, .alu (.shl 64) (rOut - 1) [.reg (rOut - 2), .imm 2]),
    (none, .alu (.add 64) rOut [.reg rPart, .reg (rOut - 1)]) ]

theorem sumAddrCode_exact (memG memP memS4 memS8 : Memory) (a : Bank)
    {rRow rTid rPart rOut partPtr localRow tid : Nat}
    (hsep : rRow < rOut - 5 ∧ rTid < rOut - 5 ∧ rPart < rOut - 5 ∧ 6 ≤ rOut)
    (hlr : localRow < rowTileLimit) (htid : tid < 256)
    (hfit : partPtr + localRow * histRowBytes + tid * 32 < 2 ^ 64)
    (haRow : a rRow = localRow) (haTid : a rTid = tid) (haPart : a rPart = partPtr) :
    ∃ b, evalWin memG memP memS4 memS8 (sumAddrCode rRow rTid rPart rOut) a [] =
      some (b, [], none) ∧
      b rOut = partPtr + localRow * histRowBytes + tid * 32 ∧
      b (rOut - 1) = localRow * histRowBytes + tid * 32 ∧
      b (rOut - 4) = tid * 8 := by
  unfold sumAddrCode
  have hmul : alu (.mulLo 64) [localRow, 20480] = localRow * 20480 :=
    mulLo_lt (by unfold rowTileLimit at hlr; omega)
  have hshl3 : alu (.shl 32) [tid, 3] = tid * 8 := shl32_exact (by decide) (by omega)
  have hcvt : alu (.cvt 64 32 false) [tid * 8] = tid * 8 := cvt_wide (by omega)
  have hor : alu (.or 64) [localRow * 20480, tid * 8] = localRow * 20480 + tid * 8 :=
    or64_row_tid_eq_add hlr htid
  have hbyte_eq : (localRow * 20480 + tid * 8) * 4 = localRow * histRowBytes + tid * 32 := by
    unfold histRowBytes histSplitBytes histWidth numSplits; ring
  have hshl2 : alu (.shl 64) [localRow * 20480 + tid * 8, 2] =
      localRow * histRowBytes + tid * 32 := by
    rw [shl64_exact (by decide) (by omega)]; exact hbyte_eq
  have hadd : alu (.add 64) [partPtr, localRow * histRowBytes + tid * 32] =
      partPtr + localRow * histRowBytes + tid * 32 := by
    rw [add_lt (by omega)]; omega
  have hr1 : rTid ≠ rOut - 5 := by omega
  have hr2 : rPart ≠ rOut - 1 ∧ rPart ≠ rOut - 2 ∧ rPart ≠ rOut - 3 ∧
      rPart ≠ rOut - 4 ∧ rPart ≠ rOut - 5 := by omega
  rw [evalWin_alu (xs := [localRow, 20480]) (by simp [readArg, haRow]) rfl rfl]
  rw [show (AluOp.mulLo 64).apply [localRow, 20480] = localRow * 20480 from hmul]
  rw [evalWin_alu (xs := [tid, 3]) (by simp [readArg, put, hr1, haTid]) rfl rfl]
  rw [show (AluOp.shl 32).apply [tid, 3] = tid * 8 from hshl3]
  rw [evalWin_alu (xs := [tid * 8]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.cvt 64 32 false).apply [tid * 8] = tid * 8 from hcvt]
  rw [evalWin_alu (xs := [localRow * 20480, tid * 8])
    (by simp [readArg, put, show rOut - 5 ≠ rOut - 3 by omega,
      show rOut - 5 ≠ rOut - 4 by omega]) rfl rfl]
  rw [show (AluOp.or 64).apply [localRow * 20480, tid * 8] =
      localRow * 20480 + tid * 8 from hor]
  rw [evalWin_alu (xs := [localRow * 20480 + tid * 8, 2]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.shl 64).apply [localRow * 20480 + tid * 8, 2] =
      localRow * histRowBytes + tid * 32 from hshl2]
  rw [evalWin_alu (xs := [partPtr, localRow * histRowBytes + tid * 32])
    (by simp [readArg, put, hr2.1, hr2.2.1, hr2.2.2.1, hr2.2.2.2.1, hr2.2.2.2.2, haPart]) rfl rfl]
  rw [show (AluOp.add 64).apply [partPtr, localRow * histRowBytes + tid * 32] =
      partPtr + localRow * histRowBytes + tid * 32 from hadd]
  refine ⟨_, rfl, by simp [put], by simp [put, show rOut - 1 ≠ rOut by omega],
    by simp [put, show rOut - 4 ≠ rOut by omega, show rOut - 4 ≠ rOut - 1 by omega,
      show rOut - 4 ≠ rOut - 2 by omega, show rOut - 4 ≠ rOut - 3 by omega]⟩

/-- 3-instruction 16-byte aligned `ld.global.v4.b32` block. -/
def loadV4Code (rBase off k : Nat) : List Op :=
  [ (none, .alu (.add 64) k [.reg rBase, .imm (off + 15)]),
    (none, .alu (.and 64) (k + 1) [.reg k, .imm 18446744073709551600]),
    (none, .ld .weak (.sp .global) 4 [k + 2, k + 3, k + 4, k + 5] (.disp (k + 1) 64 0)) ]

/-- 7-instruction 16-byte aligned `ld.global.v4.b32` + 4-lane `add.s32` accumulation block.
`swap = true` matches split 1 (`[loaded, prev]`); `swap = false` matches splits 2..9 (`[prev, loaded]`). -/
def addV4Code (rBase off k prev0 : Nat) (swap : Bool) : List Op :=
  loadV4Code rBase off k ++
  [ (none, .alu (.add 32) (k + 6) (if swap then [.reg (k + 2), .reg prev0] else [.reg prev0, .reg (k + 2)])),
    (none, .alu (.add 32) (k + 7) (if swap then [.reg (k + 3), .reg (prev0 + 1)] else [.reg (prev0 + 1), .reg (k + 3)])),
    (none, .alu (.add 32) (k + 8) (if swap then [.reg (k + 4), .reg (prev0 + 2)] else [.reg (prev0 + 2), .reg (k + 4)])),
    (none, .alu (.add 32) (k + 9) (if swap then [.reg (k + 5), .reg (prev0 + 3)] else [.reg (prev0 + 3), .reg (k + 5)])) ]

/-- Exact 14-instruction split-`s` (`1 ≤ s ≤ 9`) accumulation window (2 vec4s = 8 lanes). -/
def splitStepCode (r0 s : Nat) : List Op :=
  let k := r0 + 20 * s - 7
  if s == 1 then
    addV4Code r0 (s * 8192) k (r0 + 3) true ++
    addV4Code r0 (s * 8192 + 16) (k + 10) (r0 + 9) true
  else
    addV4Code r0 (s * 8192) k (k - 14) false ++
    addV4Code r0 (s * 8192 + 16) (k + 10) (k - 4) false

/-- Exact 132-instruction 10-split `_sum_group_totals` body, parameterized solely by base
pointer register `r0` (`r0 = 32` in `drawSample`, `r0 = 44` in `drawVerify` `part_p`,
`r0 = 596` in `drawVerify` `part_q`). -/
def sum10SplitsCode (r0 : Nat) : List Op :=
  loadV4Code r0 0 (r0 + 1) ++
  loadV4Code r0 16 (r0 + 7) ++
  splitStepCode r0 1 ++ splitStepCode r0 2 ++ splitStepCode r0 3 ++
  splitStepCode r0 4 ++ splitStepCode r0 5 ++ splitStepCode r0 6 ++
  splitStepCode r0 7 ++ splitStepCode r0 8 ++ splitStepCode r0 9

theorem evalWin_loadV4 {memG memP memS4 memS8 : Memory} {a : Bank}
    {rBase off k ptr : Nat}
    (hp : ptr % 16 = 0) (ho : off % 16 = 0) (hfit : ptr + off + 15 < 2 ^ 64)
    (haBase : a rBase = ptr) :
    ∃ b, evalWin memG memP memS4 memS8 (loadV4Code rBase off k) a [] = some (b, [], none) ∧
      (∀ r < k, b r = a r) ∧
      b (k + 2) = memG (ptr + off) % 2 ^ 32 ∧
      b (k + 3) = memG (ptr + off + 4) % 2 ^ 32 ∧
      b (k + 4) = memG (ptr + off + 8) % 2 ^ 32 ∧
      b (k + 5) = memG (ptr + off + 12) % 2 ^ 32 := by
  unfold loadV4Code
  have h1 : alu (.add 64) [ptr, off + 15] = ptr + (off + 15) := add_lt (by omega)
  have h2 : alu (.and 64) [ptr + (off + 15), 18446744073709551600] = ptr + off := by
    rw [← h1]; exact align16_exact hp ho hfit
  have hdisp : ofInt 64 (((ptr + off : Nat) : Int) + 0) = ptr + off := by
    rw [add_zero]; exact ofInt64_of_lt (by omega)
  rw [evalWin_alu (xs := [ptr, off + 15]) (by simp [readArg, haBase]) rfl rfl]
  rw [show (AluOp.add 64).apply [ptr, off + 15] = ptr + (off + 15) from h1]
  rw [evalWin_alu (xs := [ptr + (off + 15), 18446744073709551600])
    (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.and 64).apply [ptr + (off + 15), 18446744073709551600] = ptr + off from h2]
  rw [evalWin_ld_global_v4]
  simp only [put_self, hdisp]
  refine ⟨_, rfl, fun r hr => ?_, by simp [put], by simp [put], by simp [put], by simp [put]⟩
  simp [put, show r ≠ k by omega, show r ≠ k + 1 by omega, show r ≠ k + 2 by omega,
    show r ≠ k + 3 by omega, show r ≠ k + 4 by omega, show r ≠ k + 5 by omega]

theorem evalWin_addV4 {memG memP memS4 memS8 : Memory} {a : Bank}
    {rBase off k prev0 ptr v0 v1 v2 v3 : Nat} {swap : Bool}
    (hkPrev : prev0 + 3 < k)
    (hp : ptr % 16 = 0) (ho : off % 16 = 0) (hfit : ptr + off + 15 < 2 ^ 64)
    (haBase : a rBase = ptr)
    (hp0 : a prev0 = v0) (hp1 : a (prev0 + 1) = v1)
    (hp2 : a (prev0 + 2) = v2) (hp3 : a (prev0 + 3) = v3) :
    ∃ b, evalWin memG memP memS4 memS8 (addV4Code rBase off k prev0 swap) a [] =
      some (b, [], none) ∧
      (∀ r < k, b r = a r) ∧
      b (k + 6) = (v0 + memG (ptr + off)) % 2 ^ 32 ∧
      b (k + 7) = (v1 + memG (ptr + off + 4)) % 2 ^ 32 ∧
      b (k + 8) = (v2 + memG (ptr + off + 8)) % 2 ^ 32 ∧
      b (k + 9) = (v3 + memG (ptr + off + 12)) % 2 ^ 32 := by
  unfold addV4Code
  obtain ⟨b1, hb1, hpres, hl0, hl1, hl2, hl3⟩ :=
    evalWin_loadV4 (memG := memG) (memP := memP) (memS4 := memS4) (memS8 := memS8)
      hp ho hfit haBase
  rw [evalWin_append hb1]
  have hbp0 : b1 prev0 = v0 := (hpres prev0 (by omega)).trans hp0
  have hbp1 : b1 (prev0 + 1) = v1 := (hpres (prev0 + 1) (by omega)).trans hp1
  have hbp2 : b1 (prev0 + 2) = v2 := (hpres (prev0 + 2) (by omega)).trans hp2
  have hbp3 : b1 (prev0 + 3) = v3 := (hpres (prev0 + 3) (by omega)).trans hp3
  have haddL : ∀ x y : Nat, (AluOp.add 32).apply [x % 2 ^ 32, y] = (y + x) % 2 ^ 32 := fun x y => by
    change (x % 2 ^ 32 + y) % 2 ^ 32 = (y + x) % 2 ^ 32
    rw [Nat.add_comm, Nat.add_mod_mod]
  have haddR : ∀ x y : Nat, (AluOp.add 32).apply [y, x % 2 ^ 32] = (y + x) % 2 ^ 32 := fun x y => by
    change (y + x % 2 ^ 32) % 2 ^ 32 = (y + x) % 2 ^ 32
    rw [Nat.add_mod_mod]
  have hne1 : prev0 ≠ k + 5 := by omega
  have hne2 : prev0 ≠ k + 4 := by omega
  have hne3 : prev0 ≠ k + 3 := by omega
  cases swap with
  | true =>
    simp only [ite_true]
    rw [evalWin_alu (xs := [memG (ptr + off) % 2 ^ 32, v0])
      (by simp [readArg, hl0, hbp0]) rfl rfl]
    rw [haddL]
    rw [evalWin_alu (xs := [memG (ptr + off + 4) % 2 ^ 32, v1])
      (by simp [readArg, put, hne1, hl1, hbp1]) rfl rfl]
    rw [haddL]
    rw [evalWin_alu (xs := [memG (ptr + off + 8) % 2 ^ 32, v2])
      (by simp [readArg, put, hne1, hne2, hl2, hbp2]) rfl rfl]
    rw [haddL]
    rw [evalWin_alu (xs := [memG (ptr + off + 12) % 2 ^ 32, v3])
      (by simp [readArg, put, hne1, hne2, hne3, hl3, hbp3]) rfl rfl]
    rw [haddL]
    refine ⟨_, rfl, fun r hr => ?_, by simp [put], by simp [put], by simp [put], by simp [put]⟩
    simp only [put, show r ≠ k + 9 by omega, show r ≠ k + 8 by omega,
      show r ≠ k + 7 by omega, show r ≠ k + 6 by omega, ite_false]
    exact hpres r hr
  | false =>
    simp only [Bool.false_eq_true, ite_false]
    rw [evalWin_alu (xs := [v0, memG (ptr + off) % 2 ^ 32])
      (by simp [readArg, hl0, hbp0]) rfl rfl]
    rw [haddR]
    rw [evalWin_alu (xs := [v1, memG (ptr + off + 4) % 2 ^ 32])
      (by simp [readArg, put, hne1, hl1, hbp1]) rfl rfl]
    rw [haddR]
    rw [evalWin_alu (xs := [v2, memG (ptr + off + 8) % 2 ^ 32])
      (by simp [readArg, put, hne1, hne2, hl2, hbp2]) rfl rfl]
    rw [haddR]
    rw [evalWin_alu (xs := [v3, memG (ptr + off + 12) % 2 ^ 32])
      (by simp [readArg, put, hne1, hne2, hne3, hl3, hbp3]) rfl rfl]
    rw [haddR]
    refine ⟨_, rfl, fun r hr => ?_, by simp [put], by simp [put], by simp [put], by simp [put]⟩
    simp only [put, show r ≠ k + 9 by omega, show r ≠ k + 8 by omega,
      show r ≠ k + 7 by omega, show r ≠ k + 6 by omega, ite_false]
    exact hpres r hr

private theorem foldU32_one (f : Nat → Nat) :
    foldU32 f 1 = f 0 % 2 ^ 32 := by
  simp [foldU32]

/-- **Generic Exact 10-Split `sum10SplitsCode` Theorem**:
For ANY base register `r0`, 16-byte aligned `ptr`, and memory `memG` storing 10 splits at stride
`8192` bytes, executing all 132 instructions of `sum10SplitsCode r0` computes exact
`foldU32 (fun s => memG (ptr + s * 8192 + 4 * j)) 10` in the 8 output registers
`(r0+179..182, r0+189..192)` — and when each lane's sum fits `< 2^32`, equals exact
`∑ s ∈ Finset.range 10, memG (ptr + s * 8192 + 4 * j)`! -/
theorem sum10SplitsCode_exact (memG memP memS4 memS8 : Memory) (a : Bank) (r0 ptr : Nat)
    (hp : ptr % 16 = 0) (hfit : ptr + 9 * 8192 + 31 < 2 ^ 64) (ha0 : a r0 = ptr) :
    let lane := fun j s => memG (ptr + s * 8192 + 4 * j)
    ∃ b, evalWin memG memP memS4 memS8 (sum10SplitsCode r0) a [] = some (b, [], none) ∧
      b (r0 + 179) = foldU32 (lane 0) 10 ∧
      b (r0 + 180) = foldU32 (lane 1) 10 ∧
      b (r0 + 181) = foldU32 (lane 2) 10 ∧
      b (r0 + 182) = foldU32 (lane 3) 10 ∧
      b (r0 + 189) = foldU32 (lane 4) 10 ∧
      b (r0 + 190) = foldU32 (lane 5) 10 ∧
      b (r0 + 191) = foldU32 (lane 6) 10 ∧
      b (r0 + 192) = foldU32 (lane 7) 10 := by
  intro lane
  unfold sum10SplitsCode
  -- Split 0: two aligned v4 loads
  obtain ⟨b0a, hb0a, hp0a, l0_0, l0_1, l0_2, l0_3⟩ :=
    evalWin_loadV4 (memG := memG) (memP := memP) (memS4 := memS4) (memS8 := memS8)
      (rBase := r0) (off := 0) (k := r0 + 1) hp (by decide) (by omega) ha0
  obtain ⟨b0, hb0b, hp0b, l0_4, l0_5, l0_6, l0_7⟩ :=
    evalWin_loadV4 (memG := memG) (memP := memP) (memS4 := memS4) (memS8 := memS8)
      (rBase := r0) (off := 16) (k := r0 + 7) hp (by decide) (by omega)
      ((hp0a r0 (by omega)).trans ha0)
  have hrun0 : evalWin memG memP memS4 memS8
      (loadV4Code r0 0 (r0 + 1) ++ loadV4Code r0 16 (r0 + 7)) a [] = some (b0, [], none) := by
    rw [evalWin_append hb0a]; exact hb0b
  have hstep : ∀ s (hs1 : 1 ≤ s) (hs9 : s ≤ 9) (cur : Bank),
      cur r0 = ptr →
      let pLo := if s = 1 then r0 + 3 else r0 + 20 * s - 21
      let pHi := if s = 1 then r0 + 9 else r0 + 20 * s - 11
      cur pLo = foldU32 (lane 0) s →
      cur (pLo + 1) = foldU32 (lane 1) s →
      cur (pLo + 2) = foldU32 (lane 2) s →
      cur (pLo + 3) = foldU32 (lane 3) s →
      cur pHi = foldU32 (lane 4) s →
      cur (pHi + 1) = foldU32 (lane 5) s →
      cur (pHi + 2) = foldU32 (lane 6) s →
      cur (pHi + 3) = foldU32 (lane 7) s →
      ∃ nxt, evalWin memG memP memS4 memS8 (splitStepCode r0 s) cur [] = some (nxt, [], none) ∧
        nxt r0 = ptr ∧
        nxt (r0 + 20 * s - 1) = foldU32 (lane 0) (s + 1) ∧
        nxt (r0 + 20 * s) = foldU32 (lane 1) (s + 1) ∧
        nxt (r0 + 20 * s + 1) = foldU32 (lane 2) (s + 1) ∧
        nxt (r0 + 20 * s + 2) = foldU32 (lane 3) (s + 1) ∧
        nxt (r0 + 20 * s + 9) = foldU32 (lane 4) (s + 1) ∧
        nxt (r0 + 20 * s + 10) = foldU32 (lane 5) (s + 1) ∧
        nxt (r0 + 20 * s + 11) = foldU32 (lane 6) (s + 1) ∧
        nxt (r0 + 20 * s + 12) = foldU32 (lane 7) (s + 1) := by
    intro s hs1 hs9 cur hcr0 pLo pHi c0 c1 c2 c3 c4 c5 c6 c7
    unfold splitStepCode
    have ho1 : (s * 8192) % 16 = 0 := by omega
    have ho2 : (s * 8192 + 16) % 16 = 0 := by omega
    have hf1 : ptr + s * 8192 + 15 < 2 ^ 64 := by omega
    have hf2 : ptr + (s * 8192 + 16) + 15 < 2 ^ 64 := by omega
    have hrun_pair : ∀ (sw : Bool) (hlo : pLo + 3 < r0 + 20 * s - 7)
        (hhi : pHi + 3 < r0 + 20 * s - 7 + 10),
        ∃ nxt, evalWin memG memP memS4 memS8
          (addV4Code r0 (s * 8192) (r0 + 20 * s - 7) pLo sw ++
           addV4Code r0 (s * 8192 + 16) (r0 + 20 * s - 7 + 10) pHi sw) cur [] =
            some (nxt, [], none) ∧
          nxt r0 = ptr ∧
          nxt (r0 + 20 * s - 1) = foldU32 (lane 0) (s + 1) ∧
          nxt (r0 + 20 * s) = foldU32 (lane 1) (s + 1) ∧
          nxt (r0 + 20 * s + 1) = foldU32 (lane 2) (s + 1) ∧
          nxt (r0 + 20 * s + 2) = foldU32 (lane 3) (s + 1) ∧
          nxt (r0 + 20 * s + 9) = foldU32 (lane 4) (s + 1) ∧
          nxt (r0 + 20 * s + 10) = foldU32 (lane 5) (s + 1) ∧
          nxt (r0 + 20 * s + 11) = foldU32 (lane 6) (s + 1) ∧
          nxt (r0 + 20 * s + 12) = foldU32 (lane 7) (s + 1) := by
      intro sw hlo hhi
      obtain ⟨m1, hm1, hpm1, q0, q1, q2, q3⟩ :=
        evalWin_addV4 (memG := memG) (memP := memP) (memS4 := memS4) (memS8 := memS8)
          (rBase := r0) (off := s * 8192) (k := r0 + 20 * s - 7) (prev0 := pLo) (swap := sw)
          hlo hp ho1 hf1 hcr0 c0 c1 c2 c3
      have hhi_pres : pHi + 3 < r0 + 20 * s - 7 := by
        dsimp only [pHi]; split_ifs <;> omega
      obtain ⟨m2, hm2, hpm2, q4, q5, q6, q7⟩ :=
        evalWin_addV4 (memG := memG) (memP := memP) (memS4 := memS4) (memS8 := memS8)
          (rBase := r0) (off := s * 8192 + 16) (k := r0 + 20 * s - 7 + 10) (prev0 := pHi)
          (swap := sw) hhi hp ho2 hf2
          ((hpm1 r0 (by omega)).trans hcr0)
          ((hpm1 pHi (by omega)).trans c4) ((hpm1 (pHi + 1) (by omega)).trans c5)
          ((hpm1 (pHi + 2) (by omega)).trans c6) ((hpm1 (pHi + 3) (by omega)).trans c7)
      refine ⟨m2, by rw [evalWin_append hm1]; exact hm2,
        (hpm2 r0 (by omega)).trans ((hpm1 r0 (by omega)).trans hcr0), ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [show r0 + 20 * s - 1 = r0 + 20 * s - 7 + 6 by omega,
          hpm2 _ (by omega), q0]; simp [foldU32, lane]
      · rw [show r0 + 20 * s = r0 + 20 * s - 7 + 7 by omega,
          hpm2 _ (by omega), q1]; simp [foldU32, lane]
      · rw [show r0 + 20 * s + 1 = r0 + 20 * s - 7 + 8 by omega,
          hpm2 _ (by omega), q2]; simp [foldU32, lane]
      · rw [show r0 + 20 * s + 2 = r0 + 20 * s - 7 + 9 by omega,
          hpm2 _ (by omega), q3]; simp [foldU32, lane]
      · rw [show r0 + 20 * s + 9 = r0 + 20 * s - 7 + 10 + 6 by omega,
          q4]; simp [foldU32, lane, Nat.add_assoc]
      · rw [show r0 + 20 * s + 10 = r0 + 20 * s - 7 + 10 + 7 by omega,
          q5]; simp [foldU32, lane, Nat.add_assoc]
      · rw [show r0 + 20 * s + 11 = r0 + 20 * s - 7 + 10 + 8 by omega,
          q6]; simp [foldU32, lane, Nat.add_assoc]
      · rw [show r0 + 20 * s + 12 = r0 + 20 * s - 7 + 10 + 9 by omega,
          q7]; simp [foldU32, lane, Nat.add_assoc]
    by_cases hs : s = 1
    · subst hs
      simp only [beq_self_eq_true, ite_true]
      exact hrun_pair true (by dsimp [pLo]; omega) (by dsimp [pHi]; omega)
    · have hbeq : (s == 1) = false := beq_false_of_ne hs
      simp only [hbeq, Bool.false_eq_true, ite_false]
      have hlo_eq : r0 + 20 * s - 7 - 14 = pLo := by dsimp [pLo]; rw [ite_eq_right hs]; omega
      have hhi_eq : r0 + 20 * s - 7 - 4 = pHi := by dsimp [pHi]; rw [ite_eq_right hs]; omega
      rw [hlo_eq, hhi_eq]
      exact hrun_pair false (by dsimp [pLo]; rw [ite_eq_right hs]; omega)
        (by dsimp [pHi]; rw [ite_eq_right hs]; omega)
  have hb0_r0 : b0 r0 = ptr := (hp0b r0 (by omega)).trans ((hp0a r0 (by omega)).trans ha0)
  have hb0_l0 : b0 (r0 + 3) = foldU32 (lane 0) 1 := by
    rw [hp0b _ (by omega), l0_0, foldU32_one]
  have hb0_l1 : b0 (r0 + 4) = foldU32 (lane 1) 1 := by
    rw [hp0b _ (by omega), l0_1, foldU32_one]
  have hb0_l2 : b0 (r0 + 5) = foldU32 (lane 2) 1 := by
    rw [hp0b _ (by omega), l0_2, foldU32_one]
  have hb0_l3 : b0 (r0 + 6) = foldU32 (lane 3) 1 := by
    rw [hp0b _ (by omega), l0_3, foldU32_one]
  have hb0_l4 : b0 (r0 + 9) = foldU32 (lane 4) 1 := by
    rw [l0_4, foldU32_one]
  have hb0_l5 : b0 (r0 + 10) = foldU32 (lane 5) 1 := by
    rw [l0_5, foldU32_one]
  have hb0_l6 : b0 (r0 + 11) = foldU32 (lane 6) 1 := by
    rw [l0_6, foldU32_one]
  have hb0_l7 : b0 (r0 + 12) = foldU32 (lane 7) 1 := by
    rw [l0_7, foldU32_one]
  obtain ⟨b1, h1, r1, e10, e11, e12, e13, e14, e15, e16, e17⟩ :=
    hstep 1 (by omega) (by omega) b0 hb0_r0 hb0_l0 hb0_l1 hb0_l2 hb0_l3 hb0_l4 hb0_l5 hb0_l6 hb0_l7
  obtain ⟨b2, h2, r2, e20, e21, e22, e23, e24, e25, e26, e27⟩ :=
    hstep 2 (by omega) (by omega) b1 r1 e10 e11 e12 e13 e14 e15 e16 e17
  obtain ⟨b3, h3, r3, e30, e31, e32, e33, e34, e35, e36, e37⟩ :=
    hstep 3 (by omega) (by omega) b2 r2 e20 e21 e22 e23 e24 e25 e26 e27
  obtain ⟨b4, h4, r4, e40, e41, e42, e43, e44, e45, e46, e47⟩ :=
    hstep 4 (by omega) (by omega) b3 r3 e30 e31 e32 e33 e34 e35 e36 e37
  obtain ⟨b5, h5, r5, e50, e51, e52, e53, e54, e55, e56, e57⟩ :=
    hstep 5 (by omega) (by omega) b4 r4 e40 e41 e42 e43 e44 e45 e46 e47
  obtain ⟨b6, h6, r6, e60, e61, e62, e63, e64, e65, e66, e67⟩ :=
    hstep 6 (by omega) (by omega) b5 r5 e50 e51 e52 e53 e54 e55 e56 e57
  obtain ⟨b7, h7, r7, e70, e71, e72, e73, e74, e75, e76, e77⟩ :=
    hstep 7 (by omega) (by omega) b6 r6 e60 e61 e62 e63 e64 e65 e66 e67
  obtain ⟨b8, h8, r8, e80, e81, e82, e83, e84, e85, e86, e87⟩ :=
    hstep 8 (by omega) (by omega) b7 r7 e70 e71 e72 e73 e74 e75 e76 e77
  obtain ⟨b9, h9, _, e90, e91, e92, e93, e94, e95, e96, e97⟩ :=
    hstep 9 (by omega) (by omega) b8 r8 e80 e81 e82 e83 e84 e85 e86 e87
  have hc1 := (evalWin_append hrun0).trans h1
  have hc2 := (evalWin_append hc1).trans h2
  have hc3 := (evalWin_append hc2).trans h3
  have hc4 := (evalWin_append hc3).trans h4
  have hc5 := (evalWin_append hc4).trans h5
  have hc6 := (evalWin_append hc5).trans h6
  have hc7 := (evalWin_append hc6).trans h7
  have hc8 := (evalWin_append hc7).trans h8
  have hc9 := (evalWin_append hc8).trans h9
  exact ⟨b9, hc9, e90, e91, e92, e93, e94, e95, e96, e97⟩

private theorem window_sum10Splits_eq {d : KDecoded} (pc r0 : Nat)
    (h0a : window d pc 3 = loadV4Code r0 0 (r0 + 1))
    (h0b : window d (pc + 3) 3 = loadV4Code r0 16 (r0 + 7))
    (h1 : window d (pc + 6) 14 = splitStepCode r0 1)
    (h2 : window d (pc + 20) 14 = splitStepCode r0 2)
    (h3 : window d (pc + 34) 14 = splitStepCode r0 3)
    (h4 : window d (pc + 48) 14 = splitStepCode r0 4)
    (h5 : window d (pc + 62) 14 = splitStepCode r0 5)
    (h6 : window d (pc + 76) 14 = splitStepCode r0 6)
    (h7 : window d (pc + 90) 14 = splitStepCode r0 7)
    (h8 : window d (pc + 104) 14 = splitStepCode r0 8)
    (h9 : window d (pc + 118) 14 = splitStepCode r0 9) :
    window d pc 132 = sum10SplitsCode r0 := by
  unfold sum10SplitsCode
  rw [show (132 : Nat) = 118 + 14 by decide, window_add, h9]
  rw [show (118 : Nat) = 104 + 14 by decide, window_add, h8]
  rw [show (104 : Nat) = 90 + 14 by decide, window_add, h7]
  rw [show (90 : Nat) = 76 + 14 by decide, window_add, h6]
  rw [show (76 : Nat) = 62 + 14 by decide, window_add, h5]
  rw [show (62 : Nat) = 48 + 14 by decide, window_add, h4]
  rw [show (48 : Nat) = 34 + 14 by decide, window_add, h3]
  rw [show (34 : Nat) = 20 + 14 by decide, window_add, h2]
  rw [show (20 : Nat) = 6 + 14 by decide, window_add, h1]
  rw [show (6 : Nat) = 3 + 3 by decide, window_add, h0a, h0b]

/-- Exact structural match of ALL 3 × 132 = 396 `_sum_group_totals` instructions in
`drawSample.program` (`part_p`) and `drawVerify.program` (`part_p` and `part_q`). -/
theorem drawSample_sumP_window_eq :
    window drawSample.program 26 6 = sumAddrCode 15 14 6 32 ∧
    window drawSample.program 32 132 = sum10SplitsCode 32 := by
  constructor
  · rw [window_of_body drawSample.line drawSample.body 26 6 (by decide)]; rfl
  · refine window_sum10Splits_eq 32 32 ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
    all_goals (rw [window_of_body drawSample.line drawSample.body _ _ (by decide)]; rfl)

theorem drawVerify_sumPQ_window_eq :
    window drawVerify.program 37 6 = sumAddrCode 21 19 9 44 ∧
    window drawVerify.program 43 132 = sum10SplitsCode 44 ∧
    window drawVerify.program 545 132 = sum10SplitsCode 596 := by
  refine ⟨?_, ?_, ?_⟩
  · rw [window_of_body drawVerify.line drawVerify.body 37 6 (by decide)]; rfl
  · refine window_sum10Splits_eq 43 44 ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
    all_goals (rw [window_of_body drawVerify.line drawVerify.body _ _ (by decide)]; rfl)
  · refine window_sum10Splits_eq 545 596 ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
    all_goals (rw [window_of_body drawVerify.line drawVerify.body _ _ (by decide)]; rfl)

/-- **Full `_sum_group_totals` End-to-End Equivalence to Single-CTA `fullGroupTotal`**:
When `part` stores `chunkGroupTotal w 163840 2048 8 s g` (`q = 8` slots per `16384`-wide chunk)
for a row with total quantized mass `< 2^32`, executing `drawSample` `PC 26..163` (`part_p`),
`drawVerify` `PC 37..174` (`part_p`), or `drawVerify` `PC 545..676` (`part_q`) recovers the
EXACT single-CTA group total `fullGroupTotal w 163840 2048 80 (8 * tid + j)` for every thread
`tid < 256` and lane `j < 8`! -/
theorem splitV_sumGroupTotals_eq_fullGroupTotal (memG memP memS4 memS8 : Memory)
    (w : Nat → Nat) (partPtr localRow tid : Nat)
    (hpart16 : partPtr % 16 = 0) (_hlr : localRow < rowTileLimit) (htid : tid < 256)
    (hfit_addr : partPtr + localRow * histRowBytes + tid * 32 + 9 * 8192 + 31 < 2 ^ 64)
    (hfit_mass : ∑ i ∈ Finset.range vocabSize, w i < 2 ^ 32)
    (hmem_part : ∀ s < numSplits, ∀ j < 8,
      memG (partPtr + localRow * histRowBytes + tid * 32 + s * 8192 + 4 * j) =
        chunkGroupTotal w vocabSize numGroups 8 s (8 * tid + j)) :
    let ptr := partPtr + localRow * histRowBytes + tid * 32
    ∀ (a : Bank) (r0 : Nat), a r0 = ptr →
      ∃ b, evalWin memG memP memS4 memS8 (sum10SplitsCode r0) a [] = some (b, [], none) ∧
        b (r0 + 179) = fullGroupTotal w vocabSize numGroups 80 (8 * tid + 0) ∧
        b (r0 + 180) = fullGroupTotal w vocabSize numGroups 80 (8 * tid + 1) ∧
        b (r0 + 181) = fullGroupTotal w vocabSize numGroups 80 (8 * tid + 2) ∧
        b (r0 + 182) = fullGroupTotal w vocabSize numGroups 80 (8 * tid + 3) ∧
        b (r0 + 189) = fullGroupTotal w vocabSize numGroups 80 (8 * tid + 4) ∧
        b (r0 + 190) = fullGroupTotal w vocabSize numGroups 80 (8 * tid + 5) ∧
        b (r0 + 191) = fullGroupTotal w vocabSize numGroups 80 (8 * tid + 6) ∧
        b (r0 + 192) = fullGroupTotal w vocabSize numGroups 80 (8 * tid + 7) := by
  intro ptr a r0 ha0
  have hptr16 : ptr % 16 = 0 := by
    dsimp only [ptr, histRowBytes, histSplitBytes, histWidth, numSplits]; omega
  obtain ⟨b, hb, e0, e1, e2, e3, e4, e5, e6, e7⟩ :=
    sum10SplitsCode_exact memG memP memS4 memS8 a r0 ptr hptr16 (by dsimp [ptr]; omega) ha0
  have hlane_eq : ∀ j < 8,
      foldU32 (fun s => memG (ptr + s * 8192 + 4 * j)) 10 =
        fullGroupTotal w vocabSize numGroups 80 (8 * tid + j) := by
    intro j hj
    have hfun : ∀ k ≤ 10,
        foldU32 (fun s => memG (ptr + s * 8192 + 4 * j)) k =
          foldU32 (fun s => chunkGroupTotal w vocabSize numGroups 8 s (8 * tid + j)) k := by
      intro k hk
      induction k with
      | zero => rfl
      | succ m ih =>
        simp only [foldU32, ih (by omega)]
        dsimp only [ptr]
        rw [hmem_part m (by unfold numSplits; omega) j hj]
    rw [hfun 10 le_rfl]
    have hsum_eq : ∑ s ∈ Finset.range 10, chunkGroupTotal w vocabSize numGroups 8 s (8 * tid + j) =
        fullGroupTotal w vocabSize numGroups 80 (8 * tid + j) :=
      sum_chunkGroupTotal_eq_fullGroupTotal w vocabSize numGroups 8 10 (8 * tid + j) (by decide)
    have hfg_le : fullGroupTotal w vocabSize numGroups 80 (8 * tid + j) ≤
        ∑ i ∈ Finset.range vocabSize, w i := by
      unfold fullGroupTotal
      let f : Nat → Nat := fun slot => 8 * tid + j + slot * numGroups
      have hf_lt : ∀ slot ∈ Finset.range 80, f slot < vocabSize := fun slot hs => by
        have hs' := Finset.mem_range.mp hs
        dsimp [f]; unfold vocabSize numGroups; omega
      have hf_eq : ∑ slot ∈ Finset.range 80, (if f slot < vocabSize then w (f slot) else 0) =
          ∑ slot ∈ Finset.range 80, w (f slot) :=
        Finset.sum_congr rfl (fun slot hs => by simp [hf_lt slot hs])
      rw [hf_eq]
      have hinj : ∀ s₁ ∈ Finset.range 80, ∀ s₂ ∈ Finset.range 80, f s₁ = f s₂ → s₁ = s₂ := by
        intro s₁ _ s₂ _ h; dsimp [f] at h; unfold numGroups at h; omega
      rw [← Finset.sum_image hinj]
      exact Finset.sum_le_sum_of_subset (fun x hx => by
        rcases Finset.mem_image.mp hx with ⟨slot, hs, rfl⟩
        exact Finset.mem_range.mpr (hf_lt slot hs))
    rw [foldU32_eq_sum _ 10 (by rw [hsum_eq]; omega), hsum_eq]
  exact ⟨b, hb, e0.trans (hlane_eq 0 (by decide)), e1.trans (hlane_eq 1 (by decide)),
    e2.trans (hlane_eq 2 (by decide)), e3.trans (hlane_eq 3 (by decide)),
    e4.trans (hlane_eq 4 (by decide)), e5.trans (hlane_eq 5 (by decide)),
    e6.trans (hlane_eq 6 (by decide)), e7.trans (hlane_eq 7 (by decide))⟩

/-! ## 4. `_cdf` Pack, Stores, `zp == 0` Guard & `active` Gate -/

/-- **`drawSample` `zp == 0` Gate (`PC 249..251`)**:
Sets `token = -1` (`0xFFFFFFFF` in `r9`) and branches to tail `PC 514` iff `zp == 0`. -/
theorem drawSample_zp_gate_ptx (memG memP memS4 memS8 : Memory) (a : Bank) (zp : Nat)
    (hzp : zp < 2 ^ 32) (ha298 : a 298 = zp) :
    ∃ b, evalWin memG memP memS4 memS8 (window drawSample.program 249 3) a [] =
      some (b, [], some (514, if zp = 0 then 1 else 0)) ∧
      b 9 = 4294967295 := by
  have hw : window drawSample.program 249 3 =
      [ (none, .alu (.setp .eq 32 false) 311 [.reg 298, .imm 0]),
        (none, .alu .mov 9 [.imm 4294967295]),
        (some (311, true), .bra 514) ] := by
    rw [window_of_body drawSample.line drawSample.body 249 3 (by decide)]; rfl
  rw [hw]
  have heq : alu (.setp .eq 32 false) [zp, 0] = if zp = 0 then 1 else 0 := by
    change (if Cmp.on .eq 32 false zp 0 then 1 else 0) = _
    unfold Cmp.on Cmp.test
    simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hzp, Nat.zero_mod]
    by_cases h0 : zp = 0
    · simp [h0]
    · rw [beq_false_of_ne (by omega)]; simp [h0]
  rw [evalWin_alu (xs := [zp, 0]) (by simp [readArg, ha298]) rfl rfl]
  rw [show (AluOp.setp .eq 32 false).apply [zp, 0] = (if zp = 0 then 1 else 0) from heq]
  rw [evalWin_alu (xs := [4294967295]) (by simp [readArg]) rfl rfl]
  rw [evalWin_condBra_some (by simp [put]; rfl)]
  exact ⟨_, rfl, by simp [put]⟩

/-- **`drawVerify` `zp == 0` and `active` Gates (`PC 260..264`)**:
1. `PC 260..262`: `zp = 0` sets `token = -1` (`r14 = 0xFFFFFFFF`) and branches to `PC 1376`.
2. `PC 263..264`: `active ≠ 0` (`r37 < 2^16`) branches to `_verify` (`PC 538`);
   `active = 0` falls through to ordinary draw (`PC 265`). -/
theorem drawVerify_zp_active_gate_ptx (memG memP memS4 memS8 : Memory) (a : Bank)
    (zp active : Nat) (hzp : zp < 2 ^ 32) (hact : active < 2 ^ 16)
    (ha310 : a 310 = zp) (ha37 : a 37 = active) :
    (∃ b, evalWin memG memP memS4 memS8 (window drawVerify.program 260 3) a [] =
      some (b, [], some (1376, if zp = 0 then 1 else 0)) ∧ b 14 = 4294967295) ∧
    (∃ b, evalWin memG memP memS4 memS8 (window drawVerify.program 263 2) a [] =
      some (b, [], some (538, if active = 0 then 0 else 1))) := by
  have hw1 : window drawVerify.program 260 3 =
      [ (none, .alu (.setp .eq 32 false) 323 [.reg 310, .imm 0]),
        (none, .alu .mov 14 [.imm 4294967295]),
        (some (323, true), .bra 1376) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 260 3 (by decide)]; rfl
  have hw2 : window drawVerify.program 263 2 =
      [ (none, .alu (.setp .ne 16 false) 324 [.reg 37, .imm 0]),
        (some (324, true), .bra 538) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 263 2 (by decide)]; rfl
  constructor
  · rw [hw1]
    have heq : alu (.setp .eq 32 false) [zp, 0] = if zp = 0 then 1 else 0 := by
      change (if Cmp.on .eq 32 false zp 0 then 1 else 0) = _
      unfold Cmp.on Cmp.test
      simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hzp, Nat.zero_mod]
      by_cases h0 : zp = 0
      · simp [h0]
      · rw [beq_false_of_ne (by omega)]; simp [h0]
    rw [evalWin_alu (xs := [zp, 0]) (by simp [readArg, ha310]) rfl rfl]
    rw [show (AluOp.setp .eq 32 false).apply [zp, 0] = (if zp = 0 then 1 else 0) from heq]
    rw [evalWin_alu (xs := [4294967295]) (by simp [readArg]) rfl rfl]
    rw [evalWin_condBra_some (by simp [put]; rfl)]
    exact ⟨_, rfl, by simp [put]⟩
  · rw [hw2]
    have hne : alu (.setp .ne 16 false) [active, 0] = if active = 0 then 0 else 1 := by
      change (if Cmp.on .ne 16 false active 0 then 1 else 0) = _
      unfold Cmp.on Cmp.test
      simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hact, Nat.zero_mod]
      by_cases h0 : active = 0
      · simp [h0]
      · have : ((active : Int) == ((0 : Nat) : Int)) = false := beq_false_of_ne (by omega)
        simp only [bne, this, Bool.not_false, ite_true, h0, ite_false]
    rw [evalWin_alu (xs := [active, 0]) (by simp [readArg, ha37]) rfl rfl]
    rw [show (AluOp.setp .ne 16 false).apply [active, 0] = (if active = 0 then 0 else 1) from hne]
    rw [evalWin_condBra_some (by simp [put]; rfl)]
    exact ⟨_, rfl⟩

/-! ## 5. Philox Narrow (`3 * pos`) & Wide (`3 * pos + 2`), Retry Back-Edge & `px`/`qx` Guard -/

/-- Exact 4-word narrow rejection-modulo word selection (`a, b, c, d` in order against `cutoff`). -/
def narrowSelect4 (a b c d cut : Nat) : Nat :=
  let w1 := if a < cut then a else b
  let w2 := if w1 < cut then w1 else c
  if w2 < cut then w2 else d

theorem narrowSelect4_lt_iff {a b c d cut : Nat} :
    narrowSelect4 a b c d cut < cut ↔ a < cut ∨ b < cut ∨ c < cut ∨ d < cut := by
  unfold narrowSelect4
  by_cases ha : a < cut
  · simp [ha]
  · simp only [ha, ite_false, false_or]
    by_cases hb : b < cut
    · simp [hb]
    · simp only [hb, ite_false, false_or]
      by_cases hc : c < cut
      · simp [hc]
      · simp [hc]

/-- **`drawSample` Narrow Philox Setup (`PC 252..253`, `277..278`), Counter-Increment Retry
(`PC 374..387`), and Modulo Reduction (`PC 388..390`)**:
1. `seq = 3 * pos`, `counter₀ = 0`, `cutoff = not32 ((2^32 - 1) % zp) = cutoff (2^32 - 1) zp`.
2. Each retry increments `counter += 1`, scans `(a, b, c, d)` against `cutoff`, and branches
   back to `PC 279` iff `word ≥ cutoff` (unbounded rejection-modulo retry).
3. On exit (`word < cutoff`), `PC 388..390` computes exact `word % zp < zp`. -/
theorem drawSample_philox_narrow_ptx (memG memP memS4 memS8 : Memory) (a : Bank)
    (pos zp ctr wA wB wC wD : Nat)
    (hpos : 3 * pos < 2 ^ 64) (hzp_pos : 0 < zp) (hzp : zp < 2 ^ 32)
    (hctr : ctr + 1 < 2 ^ 64)
    (hwA : wA < 2 ^ 32) (hwB : wB < 2 ^ 32) (hwC : wC < 2 ^ 32) (hwD : wD < 2 ^ 32) :
    let cut := Sampling.IntegerBounds.cutoff (2 ^ 32 - 1) zp
    let chosen := narrowSelect4 wA wB wC wD cut
    (∃ b, evalWin memG memP memS4 memS8 (window drawSample.program 252 2)
        (put (put a 26 pos) 298 zp) [] = some (b, [], none) ∧
      b 312 = 3 * pos ∧ b 313 = (2 ^ 32 - 1) % zp) ∧
    (∃ b, evalWin memG memP memS4 memS8 (window drawSample.program 277 2)
        (put a 313 ((2 ^ 32 - 1) % zp)) [] = some (b, [], none) ∧
      b 337 = 0 ∧ b 338 = cut) ∧
    (∃ b, evalWin memG memP memS4 memS8 (window drawSample.program 374 14)
        (put (put (put (put (put (put a 337 ctr) 338 cut) 430 wA) 427 wB) 433 wC) 425 wD) [] =
          some (b, [], some (279, if cut ≤ chosen then 1 else 0)) ∧
      b 337 = ctr + 1 ∧ b 444 = chosen) ∧
    (chosen < cut →
      ∃ b, evalWin memG memP memS4 memS8 (window drawSample.program 388 3)
          (put (put a 444 chosen) 298 zp) [] = some (b, [], none) ∧
        b 448 = chosen % zp ∧ chosen % zp < zp) := by
  intro cut chosen
  have hcut_eq : (2 ^ 32 - 1) - (2 ^ 32 - 1) % zp = cut := (cutoff_eq_sub_mod (2 ^ 32 - 1) zp).symm
  have hcut_lt : cut < 2 ^ 32 := by
    have := (positive_cut (2 ^ 32 - 1) zp hzp_pos (by omega)).2; omega
  have hrem_lt : (2 ^ 32 - 1) % zp < 2 ^ 32 := lt_of_lt_of_le (Nat.mod_lt _ hzp_pos) (by omega)
  have hand32 : ∀ x, x < 2 ^ 32 → alu (.and 64) [x, 4294967295] = x := fun x hx => by
    change (x &&& (2 ^ 32 - 1)) % 2 ^ 64 = x
    have h1 : x &&& (2 ^ 32 - 1) = x := by
      apply Nat.eq_of_testBit_eq; intro i
      rw [Nat.testBit_and, Nat.testBit_two_pow_sub_one]
      by_cases hi : i < 32
      · simp [hi]
      · have hx0 : x.testBit i = false := Nat.testBit_lt_two_pow (lt_of_lt_of_le hx
          (Nat.pow_le_pow_right (by omega) (by omega)))
        simp [hi, hx0]
    rw [h1, Nat.mod_eq_of_lt (by omega)]
  have hw1 : window drawSample.program 252 2 =
      [ (none, .alu (.mulLo 64) 312 [.reg 26, .imm 3]),
        (none, .alu (.rem 32 false) 313 [.imm 4294967295, .reg 298]) ] := by
    rw [window_of_body drawSample.line drawSample.body 252 2 (by decide)]; rfl
  have hw2 : window drawSample.program 277 2 =
      [ (none, .alu .mov 337 [.imm 0]),
        (none, .alu (.not 32) 338 [.reg 313]) ] := by
    rw [window_of_body drawSample.line drawSample.body 277 2 (by decide)]; rfl
  have hw3 : window drawSample.program 374 14 =
      [ (none, .alu (.add 64) 337 [.reg 337, .imm 1]),
        (none, .alu (.and 64) 434 [.reg 430, .imm 4294967295]),
        (none, .alu (.cvt 64 32 false) 435 [.reg 338]),
        (none, .alu (.setp .lt 64 false) 436 [.reg 434, .reg 435]),
        (none, .alu (.and 64) 437 [.reg 427, .imm 4294967295]),
        (none, .alu .selp 438 [.reg 434, .reg 437, .reg 436]),
        (none, .alu (.setp .lt 64 false) 439 [.reg 438, .reg 435]),
        (none, .alu (.and 64) 440 [.reg 433, .imm 4294967295]),
        (none, .alu .selp 441 [.reg 438, .reg 440, .reg 439]),
        (none, .alu (.setp .lt 64 false) 442 [.reg 441, .reg 435]),
        (none, .alu (.and 64) 443 [.reg 425, .imm 4294967295]),
        (none, .alu .selp 444 [.reg 441, .reg 443, .reg 442]),
        (none, .alu (.setp .ge 64 false) 445 [.reg 444, .reg 435]),
        (some (445, true), .bra 279) ] := by
    rw [window_of_body drawSample.line drawSample.body 374 14 (by decide)]; rfl
  have hw4 : window drawSample.program 388 3 =
      [ (none, .alu (.cvt 32 64 false) 446 [.reg 444]),
        (none, .alu (.rem 32 false) 447 [.reg 446, .reg 298]),
        (none, .alu (.cvt 64 32 false) 448 [.reg 447]) ] := by
    rw [window_of_body drawSample.line drawSample.body 388 3 (by decide)]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hw1]
    rw [evalWin_alu (xs := [pos, 3]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.mulLo 64).apply [pos, 3] = 3 * pos by
      change alu (.mulLo 64) [pos, 3] = 3 * pos
      rw [mulLo_lt (by omega), Nat.mul_comm]]
    rw [evalWin_alu (xs := [4294967295, zp]) (by simp [readArg, put]) rfl (rem32_unspec hzp_pos hzp)]
    rw [show (AluOp.rem 32 false).apply [4294967295, zp] = (2 ^ 32 - 1) % zp from
      rem32 (by decide) hzp]
    exact ⟨_, rfl, by simp [put], by simp [put]⟩
  · rw [hw2]
    rw [evalWin_alu (xs := [0]) (by simp [readArg]) rfl rfl]
    rw [evalWin_alu (xs := [(2 ^ 32 - 1) % zp]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.not 32).apply [(2 ^ 32 - 1) % zp] = cut from (not32_eq hrem_lt).trans hcut_eq]
    exact ⟨_, rfl, by simp [put], by simp [put]⟩
  · rw [hw3]
    set w1 := if wA < cut then wA else wB
    set w2 := if w1 < cut then w1 else wC
    have hw1_lt : w1 < 2 ^ 32 := by dsimp [w1]; split_ifs <;> omega
    have hw2_lt : w2 < 2 ^ 32 := by dsimp [w2]; split_ifs <;> omega
    have hch_lt : chosen < 2 ^ 32 := by dsimp [chosen, narrowSelect4]; split_ifs <;> omega
    rw [evalWin_alu (xs := [ctr, 1]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.add 64).apply [ctr, 1] = ctr + 1 from add_lt hctr]
    rw [evalWin_alu (xs := [wA, 4294967295]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.and 64).apply [wA, 4294967295] = wA from hand32 wA hwA]
    rw [evalWin_alu (xs := [cut]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.cvt 64 32 false).apply [cut] = cut from cvt_wide hcut_lt]
    rw [evalWin_alu (xs := [wA, cut]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.setp .lt 64 false).apply [wA, cut] = (if wA < cut then 1 else 0) from
      cmp_lt64_unsigned (by omega) (by omega)]
    rw [evalWin_alu (xs := [wB, 4294967295]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.and 64).apply [wB, 4294967295] = wB from hand32 wB hwB]
    rw [evalWin_alu (xs := [wA, wB, if wA < cut then 1 else 0]) (by simp [readArg, put]) rfl rfl]
    rw [show AluOp.selp.apply [wA, wB, if wA < cut then 1 else 0] = w1 by
      dsimp [w1, AluOp.apply]; split_ifs <;> simp_all]
    rw [evalWin_alu (xs := [w1, cut]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.setp .lt 64 false).apply [w1, cut] = (if w1 < cut then 1 else 0) from
      cmp_lt64_unsigned (by omega) (by omega)]
    rw [evalWin_alu (xs := [wC, 4294967295]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.and 64).apply [wC, 4294967295] = wC from hand32 wC hwC]
    rw [evalWin_alu (xs := [w1, wC, if w1 < cut then 1 else 0]) (by simp [readArg, put]) rfl rfl]
    rw [show AluOp.selp.apply [w1, wC, if w1 < cut then 1 else 0] = w2 by
      dsimp [w2, AluOp.apply]; split_ifs <;> simp_all]
    rw [evalWin_alu (xs := [w2, cut]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.setp .lt 64 false).apply [w2, cut] = (if w2 < cut then 1 else 0) from
      cmp_lt64_unsigned (by omega) (by omega)]
    rw [evalWin_alu (xs := [wD, 4294967295]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.and 64).apply [wD, 4294967295] = wD from hand32 wD hwD]
    rw [evalWin_alu (xs := [w2, wD, if w2 < cut then 1 else 0]) (by simp [readArg, put]) rfl rfl]
    rw [show AluOp.selp.apply [w2, wD, if w2 < cut then 1 else 0] = chosen by
      dsimp [chosen, narrowSelect4, w1, w2, AluOp.apply]; split_ifs <;> simp_all]
    rw [evalWin_alu (xs := [chosen, cut]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.setp .ge 64 false).apply [chosen, cut] = (if cut ≤ chosen then 1 else 0) from
      cmp_ge64_unsigned (by omega) (by omega)]
    rw [evalWin_condBra_some (by simp [put]; rfl)]
    exact ⟨_, rfl, by simp [put], by simp [put]⟩
  · intro hch_lt_cut
    have hch32 : chosen < 2 ^ 32 := lt_trans hch_lt_cut hcut_lt
    have hcvt32 : alu (.cvt 32 64 false) [chosen] = chosen := by
      change chosen % 2 ^ 64 % 2 ^ 32 = chosen
      rw [Nat.mod_eq_of_lt (show chosen < 2 ^ 64 by omega), Nat.mod_eq_of_lt hch32]
    rw [hw4]
    rw [evalWin_alu (xs := [chosen]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.cvt 32 64 false).apply [chosen] = chosen from hcvt32]
    rw [evalWin_alu (xs := [chosen, zp]) (by simp [readArg, put]) rfl (rem32_unspec hzp_pos hzp)]
    rw [show (AluOp.rem 32 false).apply [chosen, zp] = chosen % zp from rem32 hch32 hzp]
    rw [evalWin_alu (xs := [chosen % zp]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.cvt 64 32 false).apply [chosen % zp] = chosen % zp from
      cvt_wide (lt_trans (Nat.mod_lt _ hzp_pos) hzp)]
    exact ⟨_, rfl, by simp [put], Nat.mod_lt _ hzp_pos⟩

/-- **`drawVerify` `qx == 0` Guard (`PC 755..759`), Wide Philox (`seq = 3 * pos + 2`,
`cutoff (2^64 - 1) qx`, `PC 760..762` & `PC 882..904`), and Accept/Invalid-Proposal Gates
(`PC 907..914` + `PC 1375`)**:
1. Under `0 < zp ≤ 3e9`, `raw_q = 0 ↔ qx = 0`, and `qx = 0` sets `s = 2^64 - 1` (`-1 < 0`),
   routing through `PC 909..911` to `token = -1`, `ok = false`.
2. Wide Philox uses `seq = 3 * pos + 2` (strictly disjoint from narrow `3 * pos` for all
   positions via `Sampling.IntegerBounds.seq_separate`) and `cutoff = cutoff (2^64 - 1) qx`.
3. Both the 32-bit fast-path (`PC 899..903`) and 64-bit fallback (`PC 904`) produce exact
   `s = word % qx < qx`.
4. `0 ≤ s < px` sets `token = x` and `ok = true`; `px ≤ s < qx` enters pairing with `ok = false`. -/
theorem drawVerify_wide_philox_and_gates_ptx (memG memP memS4 memS8 : Memory) (a : Bank)
    (rawP rawQ zp zq pos ctr xTok word : Nat)
    (_hrawP : rawP < 2 ^ 32) (hrawQ : rawQ < 2 ^ 32)
    (hzp_pos : 0 < zp) (hzp : zp ≤ 3000000000) (hzq : zq ≤ 3000000000)
    (hpos : 3 * pos + 2 < 2 ^ 64) (_hctr : ctr + 1 < 2 ^ 64) (hword : word < 2 ^ 64) :
    let wp := min rawP 2147483647
    let wq := min rawQ 2147483647
    let px := wp * zq
    let qx := wq * zp
    px ≤ 9000000000000000000 ∧ px < 2 ^ 63 ∧
    qx ≤ 9000000000000000000 ∧ qx < 2 ^ 63 ∧
    (rawQ = 0 ↔ qx = 0) ∧
    (∀ pos', 3 * pos' ≠ 3 * pos + 2) ∧
    (∃ b, evalWin memG memP memS4 memS8 (window drawVerify.program 755 5)
        (put (put a 868 rawQ) 310 zp) [] =
          some (b, [], some (905, if rawQ = 0 then 1 else 0)) ∧
      b 869 = wq ∧ b 870 = qx ∧ b 872 = 18446744073709551615) ∧
    (0 < qx →
      ∃ b, evalWin memG memP memS4 memS8 (window drawVerify.program 760 3)
          (put (put a 35 pos) 870 qx) [] = some (b, [], none) ∧
        b 873 = 3 * pos + 2 ∧ b 875 = Sampling.IntegerBounds.cutoff (2 ^ 64 - 1) qx) ∧
    (0 < qx →
      (word < 2 ^ 32 → qx < 2 ^ 32 →
        ∃ b, evalWin memG memP memS4 memS8 (window drawVerify.program 899 5)
            (put (put a 1002 word) 1005 qx) [] = some (b, [], some (905, 1)) ∧
          b 872 = word % qx ∧ word % qx < qx) ∧
      (∃ b, evalWin memG memP memS4 memS8 (window drawVerify.program 904 1)
          (put (put a 1002 word) 1005 qx) [] = some (b, [], none) ∧
        b 872 = word % qx ∧ word % qx < qx)) ∧
    -- Invalid proposal (`s = -1 = 2^64 - 1`) → `token = -1`, `ok = 0`
    (∃ b1 b2,
      evalWin memG memP memS4 memS8 (window drawVerify.program 909 3)
        (put a 872 18446744073709551615) [] = some (b1, [], some (1375, 1)) ∧
      b1 14 = 4294967295 ∧
      evalWin memG memP memS4 memS8 (window drawVerify.program 1375 1)
        (put (put a 872 18446744073709551615) 1015 px) [] = some (b2, [], none) ∧
      b2 38 = 0) ∧
    -- Valid draw `s < 2^63` → accept (`token = xTok, ok = 1`) iff `s < px`
    (∀ s < 2 ^ 63,
      ∃ b1 b2 b3,
        evalWin memG memP memS4 memS8 (window drawVerify.program 909 3)
          (put a 872 s) [] = some (b1, [], some (1375, 0)) ∧
        evalWin memG memP memS4 memS8 (window drawVerify.program 912 3)
          (put (put (put a 872 s) 1015 px) 792 xTok) [] =
            some (b2, [], some (1375, if s < px then 1 else 0)) ∧
        b2 14 = xTok ∧
        evalWin memG memP memS4 memS8 (window drawVerify.program 1375 1)
          (put (put a 872 s) 1015 px) [] = some (b3, [], none) ∧
        b3 38 = if s < px then 1 else 0) := by
  intro wp wq px qx
  have hpx_le : px ≤ 9000000000000000000 :=
    le_trans (Nat.mul_le_mul (Nat.min_le_right rawP 2147483647) hzq) (by decide)
  have hqx_le : qx ≤ 9000000000000000000 :=
    le_trans (Nat.mul_le_mul (Nat.min_le_right rawQ 2147483647) hzp) (by decide)
  have hraw0_iff : rawQ = 0 ↔ qx = 0 := by
    constructor
    · intro h0; subst h0; simp [qx, wq]
    · intro hq0
      rcases Nat.mul_eq_zero.mp hq0 with hw0 | hzp0
      · dsimp [wq] at hw0; omega
      · omega
  have hminQ : alu (.min 32 false) [rawQ, 2147483647] = wq := by
    change (if Cmp.on .lt 32 false 2147483647 rawQ then 2147483647 % 2 ^ 32 else rawQ % 2 ^ 32) = wq
    unfold Cmp.on Cmp.test
    simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hrawQ,
      Nat.mod_eq_of_lt (show 2147483647 < 2 ^ 32 by decide)]
    by_cases h : 2147483647 < rawQ
    · rw [decide_eq_true (by omega)]; dsimp [wq]; omega
    · rw [decide_eq_false (by omega)]; dsimp [wq]; omega
  have hmulQ : alu (.mulWide 32 false) [wq, zp] = qx :=
    mulWide32_exact (by dsimp [wq]; omega) (by omega)
  have heqQ : alu (.setp .eq 32 false) [rawQ, 0] = if rawQ = 0 then 1 else 0 := by
    change (if Cmp.on .eq 32 false rawQ 0 then 1 else 0) = _
    unfold Cmp.on Cmp.test
    simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hrawQ, Nat.zero_mod]
    by_cases h0 : rawQ = 0
    · simp [h0]
    · rw [beq_false_of_ne (by omega)]; simp [h0]
  have hw755 : window drawVerify.program 755 5 =
      [ (none, .alu (.min 32 false) 869 [.reg 868, .imm 2147483647]),
        (none, .alu (.mulWide 32 false) 870 [.reg 869, .reg 310]),
        (none, .alu (.setp .eq 32 false) 871 [.reg 868, .imm 0]),
        (none, .alu .mov 872 [.imm 18446744073709551615]),
        (some (871, true), .bra 905) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 755 5 (by decide)]; rfl
  have hw760 : window drawVerify.program 760 3 =
      [ (none, .alu (.madLo 64) 873 [.reg 35, .imm 3, .imm 2]),
        (none, .alu (.rem 64 false) 874 [.imm 18446744073709551615, .reg 870]),
        (none, .alu (.not 64) 875 [.reg 874]) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 760 3 (by decide)]; rfl
  have hw899 : window drawVerify.program 899 5 =
      [ (none, .alu (.cvt 32 64 false) 1009 [.reg 1005]),
        (none, .alu (.cvt 32 64 false) 1010 [.reg 1002]),
        (none, .alu (.rem 32 false) 1011 [.reg 1010, .reg 1009]),
        (none, .alu (.cvt 64 32 false) 872 [.reg 1011]),
        (none, .bra 905) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 899 5 (by decide)]; rfl
  have hw904 : window drawVerify.program 904 1 =
      [ (none, .alu (.rem 64 false) 872 [.reg 1002, .reg 1005]) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 904 1 (by decide)]; rfl
  have hw909 : window drawVerify.program 909 3 =
      [ (none, .alu (.setp .lt 64 true) 1016 [.reg 872, .imm 0]),
        (none, .alu .mov 14 [.imm 4294967295]),
        (some (1016, true), .bra 1375) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 909 3 (by decide)]; rfl
  have hw912 : window drawVerify.program 912 3 =
      [ (none, .alu (.setp .lt 64 false) 1017 [.reg 872, .reg 1015]),
        (none, .alu .mov 14 [.reg 792]),
        (some (1017, true), .bra 1375) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 912 3 (by decide)]; rfl
  have hw1375 : window drawVerify.program 1375 1 =
      [ (none, .alu (.setp .lt 64 false) 38 [.reg 872, .reg 1015]) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 1375 1 (by decide)]; rfl
  refine ⟨hpx_le, by omega, hqx_le, by omega, hraw0_iff,
    fun pos' => seq_separate pos' pos, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hw755]
    rw [evalWin_alu (xs := [rawQ, 2147483647]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.min 32 false).apply [rawQ, 2147483647] = wq from hminQ]
    rw [evalWin_alu (xs := [wq, zp]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.mulWide 32 false).apply [wq, zp] = qx from hmulQ]
    rw [evalWin_alu (xs := [rawQ, 0]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.setp .eq 32 false).apply [rawQ, 0] = (if rawQ = 0 then 1 else 0) from heqQ]
    rw [evalWin_alu (xs := [18446744073709551615]) (by simp [readArg]) rfl rfl]
    rw [evalWin_condBra_some (by simp [put]; rfl)]
    exact ⟨_, rfl, by simp [put], by simp [put], by simp [put]⟩
  · intro hqx_pos
    rw [hw760]
    have hmad : alu (.madLo 64) [pos, 3, 2] = 3 * pos + 2 := by
      change (pos * 3 + 2) % 2 ^ 64 = 3 * pos + 2
      rw [Nat.mul_comm, Nat.mod_eq_of_lt hpos]
    have hrem : alu (.rem 64 false) [18446744073709551615, qx] = (2 ^ 64 - 1) % qx :=
      rem64 (by decide) (by omega)
    have hrem_lt : (2 ^ 64 - 1) % qx < 2 ^ 64 := lt_of_lt_of_le (Nat.mod_lt _ hqx_pos) (by omega)
    rw [evalWin_alu (xs := [pos, 3, 2]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.madLo 64).apply [pos, 3, 2] = 3 * pos + 2 from hmad]
    rw [evalWin_alu (xs := [18446744073709551615, qx]) (by simp [readArg, put]) rfl
      (rem64_unspec hqx_pos (by omega))]
    rw [show (AluOp.rem 64 false).apply [18446744073709551615, qx] = (2 ^ 64 - 1) % qx from hrem]
    rw [evalWin_alu (xs := [(2 ^ 64 - 1) % qx]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.not 64).apply [(2 ^ 64 - 1) % qx] = cutoff (2 ^ 64 - 1) qx from
      (not64_eq hrem_lt).trans (cutoff_eq_sub_mod (2 ^ 64 - 1) qx).symm]
    exact ⟨_, rfl, by simp [put], by simp [put]⟩
  · intro hqx_pos
    constructor
    · intro hw32 hqx32
      rw [hw899]
      have hc1 : alu (.cvt 32 64 false) [qx] = qx := by
        change qx % 2 ^ 64 % 2 ^ 32 = qx
        rw [Nat.mod_eq_of_lt (show qx < 2 ^ 64 by omega), Nat.mod_eq_of_lt hqx32]
      have hc2 : alu (.cvt 32 64 false) [word] = word := by
        change word % 2 ^ 64 % 2 ^ 32 = word
        rw [Nat.mod_eq_of_lt (show word < 2 ^ 64 by omega), Nat.mod_eq_of_lt hw32]
      rw [evalWin_alu (xs := [qx]) (by simp [readArg, put]) rfl rfl]
      rw [show (AluOp.cvt 32 64 false).apply [qx] = qx from hc1]
      rw [evalWin_alu (xs := [word]) (by simp [readArg, put]) rfl rfl]
      rw [show (AluOp.cvt 32 64 false).apply [word] = word from hc2]
      rw [evalWin_alu (xs := [word, qx]) (by simp [readArg, put]) rfl
        (rem32_unspec hqx_pos hqx32)]
      rw [show (AluOp.rem 32 false).apply [word, qx] = word % qx from rem32 hw32 hqx32]
      rw [evalWin_alu (xs := [word % qx]) (by simp [readArg, put]) rfl rfl]
      rw [show (AluOp.cvt 64 32 false).apply [word % qx] = word % qx from
        cvt_wide (lt_trans (Nat.mod_lt _ hqx_pos) hqx32)]
      rw [evalWin_uncondBra]
      exact ⟨_, rfl, by simp [put], Nat.mod_lt _ hqx_pos⟩
    · rw [hw904]
      rw [evalWin_alu (xs := [word, qx]) (by simp [readArg, put]) rfl
        (rem64_unspec hqx_pos (by omega))]
      rw [show (AluOp.rem 64 false).apply [word, qx] = word % qx from rem64 hword (by omega)]
      exact ⟨_, rfl, by simp [put], Nat.mod_lt _ hqx_pos⟩
  · have hneg1 : alu (.setp .lt 64 true) [18446744073709551615, 0] = 1 := by decide
    have hge_px : alu (.setp .lt 64 false) [18446744073709551615, px] = 0 := by
      rw [cmp_lt64_unsigned (by decide) (by omega), ite_eq_right (by omega)]
    rw [hw909, hw1375]
    rw [evalWin_alu (xs := [18446744073709551615, 0]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.setp .lt 64 true).apply [18446744073709551615, 0] = 1 from hneg1]
    rw [evalWin_alu (xs := [4294967295]) (by simp [readArg]) rfl rfl]
    rw [evalWin_condBra_some (by simp [put]; rfl)]
    rw [evalWin_alu (xs := [18446744073709551615, px]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.setp .lt 64 false).apply [18446744073709551615, px] = 0 from hge_px]
    exact ⟨_, _, rfl, by simp [put], rfl, by simp [put]⟩
  · intro s hs63
    have hnonneg : alu (.setp .lt 64 true) [s, 0] = 0 := by
      rw [cmp_lt64_signed_nat hs63 (by decide), ite_eq_right (by omega)]
    have hlt_px : alu (.setp .lt 64 false) [s, px] = if s < px then 1 else 0 :=
      cmp_lt64_unsigned (by omega) (by omega)
    rw [hw909, hw912, hw1375]
    rw [evalWin_alu (xs := [s, 0]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.setp .lt 64 true).apply [s, 0] = 0 from hnonneg]
    rw [evalWin_alu (xs := [4294967295]) (by simp [readArg]) rfl rfl]
    rw [evalWin_condBra_some (by simp [put]; rfl)]
    rw [evalWin_alu (xs := [s, px]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.setp .lt 64 false).apply [s, px] = (if s < px then 1 else 0) from hlt_px]
    rw [evalWin_alu (xs := [xTok]) (by simp [readArg, put]) rfl rfl]
    rw [evalWin_condBra_some (by simp [put]; rfl)]
    rw [evalWin_alu (xs := [s, px]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.setp .lt 64 false).apply [s, px] = (if s < px then 1 else 0) from hlt_px]
    exact ⟨_, _, _, rfl, rfl, by simp [put], rfl, by simp [put]⟩

/-! ## 6. Ordinary Two-Level Strict-`>` `_bisect` & Zero-Weight Exclusion (`drawSample` & `drawVerify`) -/

/-- Exact 10-instruction PTX signed floor-midpoint `(lo + hi) / 2` prefix shared by all 7
`_bisect` loops (`4` ordinary + `3` signed verify). -/
def middle32Code (rLo rHi rTmp : Nat) : List Op :=
  [ (none, .alu (.add 32) rTmp [.reg rLo, .reg rHi]),
    (none, .alu (.shr 32 false) (rTmp + 1) [.reg rTmp, .imm 31]),
    (none, .alu (.add 32) (rTmp + 2) [.reg rTmp, .reg (rTmp + 1)]),
    (none, .alu (.shr 32 true) (rTmp + 3) [.reg (rTmp + 2), .imm 1]),
    (none, .alu (.and 32) (rTmp + 4) [.reg (rTmp + 2), .imm 4294967294]),
    (none, .alu (.setp .ne 32 false) (rTmp + 5) [.reg rTmp, .reg (rTmp + 4)]),
    (none, .alu (.setp .lt 32 true) (rTmp + 6) [.reg rTmp, .imm 0]),
    (none, .alu (.and 1) (rTmp + 7) [.reg (rTmp + 6), .reg (rTmp + 5)]),
    (none, .alu .selp (rTmp + 8) [.imm 4294967295, .imm 0, .reg (rTmp + 7)]),
    (none, .alu (.add 32) (rTmp + 9) [.reg (rTmp + 3), .reg (rTmp + 8)]) ]

theorem evalWin_middle32 {memG memP memS4 memS8 : Memory} {a : Bank}
    {rLo rHi rTmp l h : Nat} (hsum : l + h < 2 ^ 31)
    (haL : a rLo = l) (haH : a rHi = h) :
    ∃ b, evalWin memG memP memS4 memS8 (middle32Code rLo rHi rTmp) a [] = some (b, [], none) ∧
      (∀ r < rTmp, b r = a r) ∧
      b (rTmp + 9) = (l + h) / 2 := by
  unfold middle32Code
  have h1 : alu (.add 32) [l, h] = l + h := add_lt (by omega)
  have h2 : alu (.shr 32 false) [l + h, 31] = 0 := by
    change ((l + h) % 2 ^ 32) >>> (31 % 2 ^ 32).min 32 = 0
    have hmin : (31 % 2 ^ 32).min 32 = 31 := by decide
    rw [Nat.mod_eq_of_lt (by omega), hmin, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hsum]
  have h3 : alu (.add 32) [l + h, 0] = l + h := add_lt (by omega)
  have h4 : alu (.shr 32 true) [l + h, 1] = (l + h) / 2 := by
    change ofInt 32 (toInt 32 (l + h) / 2 ^ Nat.min (1 % 2 ^ 32) 32) = (l + h) / 2
    rw [toInt32_of_lt hsum]
    have hmin : Nat.min (1 % 2 ^ 32) 32 = 1 := rfl
    rw [hmin]
    have hdiv : ((l + h : Nat) : Int) / 2 ^ 1 = (((l + h) / 2 : Nat) : Int) := by
      have : (2 ^ 1 : Int) = ((2 : Nat) : Int) := by norm_num
      rw [this]; exact (Int.natCast_ediv (l + h) 2).symm
    rw [hdiv]; exact ofInt32_of_lt (by omega)
  have h5 : alu (.setp .lt 32 true) [l + h, 0] = 0 := by
    change (if Cmp.on .lt 32 true (l + h) 0 then 1 else 0) = 0
    unfold Cmp.on Cmp.test
    simp only [ite_true, toInt32_of_lt hsum, toInt32_of_lt (show 0 < 2 ^ 31 by decide)]
    rw [decide_eq_false (by omega)]; rfl
  have h6 : ∀ z, alu (.and 1) [0, z] = 0 := fun z => by change (0 &&& z) % 2 = 0; simp
  have h7 : alu (.add 32) [(l + h) / 2, 0] = (l + h) / 2 := add_lt (by omega)
  rw [evalWin_alu (xs := [l, h]) (by simp [readArg, haL, haH]) rfl rfl]
  rw [show (AluOp.add 32).apply [l, h] = l + h from h1]
  rw [evalWin_alu (xs := [l + h, 31]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.shr 32 false).apply [l + h, 31] = 0 from h2]
  rw [evalWin_alu (xs := [l + h, 0]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.add 32).apply [l + h, 0] = l + h from h3]
  rw [evalWin_alu (xs := [l + h, 1]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.shr 32 true).apply [l + h, 1] = (l + h) / 2 from h4]
  rw [evalWin_alu (xs := [l + h, 4294967294]) (by simp [readArg, put]) rfl rfl]
  rw [evalWin_alu (xs := [l + h, (AluOp.and 32).apply [l + h, 4294967294]])
    (by simp [readArg, put]) rfl rfl]
  rw [evalWin_alu (xs := [l + h, 0]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.setp .lt 32 true).apply [l + h, 0] = 0 from h5]
  rw [evalWin_alu (xs := [0, (AluOp.setp .ne 32 false).apply [l + h,
      (AluOp.and 32).apply [l + h, 4294967294]]]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.and 1).apply [0, (AluOp.setp .ne 32 false).apply [l + h,
      (AluOp.and 32).apply [l + h, 4294967294]]] = 0 from h6 _]
  rw [evalWin_alu (xs := [4294967295, 0, 0]) (by simp [readArg, put]) rfl rfl]
  rw [show AluOp.selp.apply [4294967295, 0, 0] = 0 from rfl]
  rw [evalWin_alu (xs := [(l + h) / 2, 0]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.add 32).apply [(l + h) / 2, 0] = (l + h) / 2 from h7]
  refine ⟨_, rfl, fun r hr => ?_, by simp [put]⟩
  simp [put, show r ≠ rTmp by omega, show r ≠ rTmp + 1 by omega, show r ≠ rTmp + 2 by omega,
    show r ≠ rTmp + 3 by omega, show r ≠ rTmp + 4 by omega, show r ≠ rTmp + 5 by omega,
    show r ≠ rTmp + 6 by omega, show r ≠ rTmp + 7 by omega, show r ≠ rTmp + 8 by omega,
    show r ≠ rTmp + 9 by omega]

/-- Exact 19-instruction ordinary `_bisect` loop body (`0..2048` with `setp.lt.u32` or
`0..128` with `setp.lt.s64`), parameterized by `(pc, rBase, rKey, rHi, rLo, rTmp, cmpOp)`. -/
def ordBisectCode (pc rBase rKey rHi rLo rTmp : Nat) (cmpOp : AluOp) : List Op :=
  middle32Code rLo rHi rTmp ++
  [ (none, .alu (.shl 32) (rTmp + 10) [.reg (rTmp + 9), .imm 2]),
    (none, .alu (.add 32) (rTmp + 11) [.reg rBase, .reg (rTmp + 10)]),
    (none, .ld .weak (.sp .shared) 4 [rTmp + 12] (.disp (rTmp + 11) 32 32)),
    (none, .alu cmpOp (rTmp + 13) [.reg rKey, .reg (rTmp + 12)]),
    (none, .alu .selp rHi [.reg (rTmp + 9), .reg rHi, .reg (rTmp + 13)]),
    (none, .alu .selp rLo [.reg rLo, .reg (rTmp + 9), .reg (rTmp + 13)]),
    (none, .alu (.sub 32) (rTmp + 14) [.reg rHi, .reg rLo]),
    (none, .alu (.setp .gt 32 true) (rTmp + 15) [.reg (rTmp + 14), .imm 1]),
    (some (rTmp + 15, true), .bra pc) ]

/-- Exact structural match of ALL 4 ordinary `_bisect` loops across `drawSample` & `drawVerify`! -/
theorem ordBisect_windows_eq :
    window drawSample.program 394 19 = ordBisectCode 394 11 451 449 450 452 (.setp .lt 32 false) ∧
    window drawSample.program 493 19 = ordBisectCode 493 11 471 549 550 551 (.setp .lt 64 true) ∧
    window drawVerify.program 407 19 = ordBisectCode 407 16 464 462 463 465 (.setp .lt 32 false) ∧
    window drawVerify.program 515 19 = ordBisectCode 515 16 484 571 572 573 (.setp .lt 64 true) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [window_of_body drawSample.line drawSample.body 394 19 (by decide)]; rfl
  · rw [window_of_body drawSample.line drawSample.body 493 19 (by decide)]; rfl
  · rw [window_of_body drawVerify.line drawVerify.body 407 19 (by decide)]; rfl
  · rw [window_of_body drawVerify.line drawVerify.body 515 19 (by decide)]; rfl

/-- One round of `ordBisectCode` executes exact strict-`>` prefix bisection matching
`Sampling.TwoLevel.cudaLoop` (`r < pref[mid] ? (lo, mid) : (mid, hi)`). -/
theorem ordBisectCode_step (memG memP memS4 memS8 : Memory) (a : Bank)
    {pc rBase rKey rHi rLo rTmp base key l h : Nat} {cmpOp : AluOp}
    (hsep : rBase < rTmp ∧ rKey < rTmp ∧ rHi < rTmp ∧ rLo < rTmp ∧
            rHi ≠ rLo ∧ rBase ≠ rHi ∧ rBase ≠ rLo ∧ rKey ≠ rHi ∧ rKey ≠ rLo)
    (hcmp : ∀ x y, x < 2 ^ 32 → y < 2 ^ 32 → cmpOp.apply [x, y] = if x < y then 1 else 0)
    (hcmp_ar : cmpOp.arity = 2) (hcmp_un : ∀ xs, cmpOp.unspec xs = none)
    (hle : l ≤ h) (hh : h ≤ 2048) (hroom : base + 4 * 2048 + 32 < 2 ^ 32)
    (hkey : key < 2 ^ 32)
    (haB : a rBase = base) (haK : a rKey = key) (haH : a rHi = h) (haL : a rLo = l) :
    let m := (l + h) / 2
    let v := memS4 (base + 4 * m + 32) % 2 ^ 32
    let l' := if key < v then l else m
    let h' := if key < v then m else h
    ∃ b, evalWin memG memP memS4 memS8 (ordBisectCode pc rBase rKey rHi rLo rTmp cmpOp) a [] =
      some (b, [], some (pc, if 1 < h' - l' then 1 else 0)) ∧
      b rLo = l' ∧ b rHi = h' ∧ b rBase = base ∧ b rKey = key := by
  intro m v l' h'
  unfold ordBisectCode
  obtain ⟨b1, hb1, hpres, hm9⟩ :=
    evalWin_middle32 (memG := memG) (memP := memP) (memS4 := memS4) (memS8 := memS8)
      (rLo := rLo) (rHi := rHi) (rTmp := rTmp) (by omega) haL haH
  rw [evalWin_append hb1]
  have hbB : b1 rBase = base := (hpres rBase hsep.1).trans haB
  have hbK : b1 rKey = key := (hpres rKey hsep.2.1).trans haK
  have hbH : b1 rHi = h := (hpres rHi hsep.2.2.1).trans haH
  have hbL : b1 rLo = l := (hpres rLo hsep.2.2.2.1).trans haL
  have hm_le : m ≤ 2048 := by omega
  have hshl2 : alu (.shl 32) [m, 2] = m * 4 := shl32_exact (by decide) (by omega)
  have haddB : alu (.add 32) [base, m * 4] = base + m * 4 := add_lt (by omega)
  have hdisp : ofInt 32 (((base + m * 4 : Nat) : Int) + 32) = base + 4 * m + 32 := by
    have : ((base + m * 4 : Nat) : Int) + 32 = ((base + 4 * m + 32 : Nat) : Int) := by omega
    rw [this]; exact ofInt32_of_lt (by omega)
  have hv_lt : v < 2 ^ 32 := Nat.mod_lt _ (by decide)
  rw [evalWin_alu (xs := [m, 2]) (by simp [readArg, hm9, m]) rfl rfl]
  rw [show (AluOp.shl 32).apply [m, 2] = m * 4 from hshl2]
  rw [evalWin_alu (xs := [base, m * 4])
    (by simp [readArg, put, show rBase ≠ rTmp + 10 by omega, hbB]) rfl rfl]
  rw [show (AluOp.add 32).apply [base, m * 4] = base + m * 4 from haddB]
  rw [evalWin_ld_shared4]
  simp only [put_self, hdisp]
  rw [evalWin_alu (xs := [key, v])
    (by simp [readArg, put, show rKey ≠ rTmp + 10 by omega, show rKey ≠ rTmp + 11 by omega,
      show rKey ≠ rTmp + 12 by omega, hbK, v]) hcmp_ar.symm (hcmp_un _)]
  rw [hcmp key v hkey hv_lt]
  rw [evalWin_alu (xs := [m, h, if key < v then 1 else 0])
    (by simp [readArg, put, show rHi ≠ rTmp + 10 by omega, show rHi ≠ rTmp + 11 by omega,
      show rHi ≠ rTmp + 12 by omega, show rHi ≠ rTmp + 13 by omega, hbH, hm9, m]) rfl rfl]
  rw [show AluOp.selp.apply [m, h, if key < v then 1 else 0] = h' by
    dsimp [h', AluOp.apply]; split_ifs <;> simp_all]
  rw [evalWin_alu (xs := [l, m, if key < v then 1 else 0])
    (by simp [readArg, put, show rLo ≠ rHi by omega, show rLo ≠ rTmp + 10 by omega,
      show rLo ≠ rTmp + 11 by omega, show rLo ≠ rTmp + 12 by omega,
      show rLo ≠ rTmp + 13 by omega, show rTmp + 9 ≠ rHi by omega,
      show rTmp + 13 ≠ rHi by omega, hbL, hm9, m]) rfl rfl]
  rw [show AluOp.selp.apply [l, m, if key < v then 1 else 0] = l' by
    dsimp [l', AluOp.apply]; split_ifs <;> simp_all]
  rw [evalWin_alu (xs := [h', l']) (by simp [readArg, put, hsep.2.2.2.2.1]) rfl rfl]
  have hl'h' : l' ≤ h' ∧ h' ≤ 2048 := by dsimp [l', h', m]; split_ifs <;> omega
  rw [show (AluOp.sub 32).apply [h', l'] = h' - l' from sub_le (by omega) hl'h'.1]
  rw [evalWin_alu (xs := [h' - l', 1]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.setp .gt 32 true).apply [h' - l', 1] = (if 1 < h' - l' then 1 else 0) from
    cmp_gt32_signed_nat (by omega) (by decide)]
  rw [evalWin_condBra_some (by simp [put]; rfl)]
  refine ⟨_, rfl, ?_, ?_, ?_, ?_⟩
  · simp [put, show rLo ≠ rTmp + 15 by omega, show rLo ≠ rTmp + 14 by omega]
  · simp [put, show rHi ≠ rTmp + 15 by omega, show rHi ≠ rTmp + 14 by omega,
      show rHi ≠ rLo by omega]
  · simp [put, show rBase ≠ rTmp + 15 by omega, show rBase ≠ rTmp + 14 by omega,
      show rBase ≠ rLo by omega, show rBase ≠ rHi by omega, show rBase ≠ rTmp + 13 by omega,
      show rBase ≠ rTmp + 12 by omega, show rBase ≠ rTmp + 11 by omega,
      show rBase ≠ rTmp + 10 by omega, hbB]
  · simp [put, show rKey ≠ rTmp + 15 by omega, show rKey ≠ rTmp + 14 by omega,
      show rKey ≠ rLo by omega, show rKey ≠ rHi by omega, show rKey ≠ rTmp + 13 by omega,
      show rKey ≠ rTmp + 12 by omega, show rKey ≠ rTmp + 11 by omega,
      show rKey ≠ rTmp + 10 by omega, hbK]

/-- **Ordinary Two-Level Selection Refinement & Zero-Weight Exclusion**:
Over `place 2048 128 w` (for any `n ≤ 163840` with `0 < Z < 2^32`), two-level strict-`>`
bisection (`Sampling.TwoLevel.execute cuda cuda`) on `x % Z`:
1. Refines `Sampling.TwoLevel.token 2048 (Sampling.FixedSelection.draw (place 2048 128 w) (x % Z))`,
2. Always returns an in-vocabulary token `id < n` (hence `< 163840`) with strictly positive weight
   `0 < w ⟨id, _⟩` (zero-weight tokens and padding slots `80..127` are impossible to sample!),
3. Preserves exact event probabilities over the Philox rejection-modulo domain
   `[0, cutoff (2^32 - 1) Z)`. -/
theorem splitV_ordinary_selection_and_support {n : Nat} (hn : n ≤ vocabSize) (w : Fin n → Nat)
    (hZpos : 0 < Sampling.Layout.total (place numGroups numSlots w))
    (hZlt : Sampling.Layout.total (place numGroups numSlots w) < 2 ^ 32) :
    let gs := place numGroups numSlots w
    let Z := Sampling.Layout.total gs
    let sel := fun r => Sampling.TwoLevel.token numGroups (execute cuda cuda gs r)
    (∀ x : Nat, sel (x % Z) = Sampling.TwoLevel.token numGroups
      (Sampling.FixedSelection.draw gs (x % Z))) ∧
    (∀ r < Z, ∃ id : Fin n, sel r = some id.val ∧ id.val < vocabSize ∧ 0 < w id) ∧
    (∀ s : Finset (Fin n),
      Sampling.EndToEnd.chance (fun x => sel (x % Z)) (cutoff (2 ^ 32 - 1) Z) s =
        Sampling.EndToEnd.chance sel Z s) := by
  intro gs Z sel
  have hlen : gs.length = numGroups := place_length numGroups numSlots w
  refine ⟨fun x => ?_, fun r hr => ?_, fun s => ?_⟩
  · have hr : x % Z < (gs.map List.sum).sum := Nat.mod_lt x hZpos
    have hboth := (both_refine gs (x % Z) 7 hr (enough_rounds numGroups numSlots 7 w (by decide))).1
    dsimp [sel]
    rw [hboth]
  · have hr' : r < (gs.map List.sum).sum := hr
    have hboth := (both_refine gs r 7 hr' (enough_rounds numGroups numSlots 7 w (by decide))).1
    obtain ⟨i, j, g, wCell, hdraw, hg, hwCell, hwPos⟩ := Sampling.FixedSelection.supported hr'
    have hi : i < numGroups := by
      have := (List.getElem?_eq_some_iff.mp hg).1; omega
    have hj : j < numSlots := by
      have := (List.getElem?_eq_some_iff.mp hwCell).1
      have hgl : g.length = numSlots := place_slot_length numGroups numSlots w g
        (List.mem_of_getElem? hg)
      omega
    have hw_eq : wCell = raw w (i + numGroups * j) := by
      simp only [gs, place, List.getElem?_ofFn, hi, ↓reduceDIte, Option.some.injEq] at hg
      subst hg
      simp only [List.getElem?_ofFn, hj, ↓reduceDIte, Option.some.injEq] at hwCell
      exact hwCell.symm
    have hid_lt : i + numGroups * j < n := by
      by_contra hge
      have hzero : raw w (i + numGroups * j) = 0 := by simp [raw, hge]
      omega
    refine ⟨⟨i + numGroups * j, hid_lt⟩, ?_, by omega, ?_⟩
    · dsimp [sel]
      rw [hboth, hdraw]
      rfl
    · have hraw_eq : raw w (i + numGroups * j) = w ⟨i + numGroups * j, hid_lt⟩ := by
        simp [raw, hid_lt]
      omega
  · exact chance_mod_cutoff sel (2 ^ 32 - 1) Z hZpos (by dsimp only [Z, gs] at *; omega) s

/-! ## 7. Speculative Verify Signed `_heights`, `_paired`, Signed `_bisect` & `target_marginal` -/

/-- Maximum signed height magnitude under `Zp, Zq ≤ 3,000,000,000`. -/
def heightCap : Int := 9000000000000000000

/-- Exact signed prefix height `H(cp, cq) = Zq * cp - Zp * cq`. -/
def heightVal (zp zq cp cq : Nat) : Int := (zq : Int) * (cp : Int) - (zp : Int) * (cq : Int)

theorem outer_height_no_overflow (zp zq cp cq : Nat)
    (hzp : zp ≤ 3000000000) (hzq : zq ≤ 3000000000) (hcp : cp ≤ zp) (hcq : cq ≤ zq) :
    let H := heightVal zp zq cp cq
    (-heightCap ≤ H) ∧ H ≤ heightCap ∧ -(2 ^ 63) ≤ H ∧ H < 2 ^ 63 ∧
    alu (.sub 64) [alu (.mulWide 32 false) [cp, zq], alu (.mulWide 32 false) [cq, zp]] =
      ofInt 64 H := by
  dsimp only [heightVal, heightCap]
  have hp : cp * zq ≤ 9000000000000000000 :=
    le_trans (Nat.mul_le_mul (le_trans hcp hzp) hzq) (by decide)
  have hq : cq * zp ≤ 9000000000000000000 :=
    le_trans (Nat.mul_le_mul (le_trans hcq hzq) hzp) (by decide)
  have hp0 : 0 ≤ (zq : Int) * (cp : Int) := Int.mul_nonneg (Int.natCast_nonneg _) (Int.natCast_nonneg _)
  have hq0 : 0 ≤ (zp : Int) * (cq : Int) := Int.mul_nonneg (Int.natCast_nonneg _) (Int.natCast_nonneg _)
  have hp' : (zq : Int) * (cp : Int) ≤ 9000000000000000000 := by
    rw [Int.mul_comm]; exact_mod_cast hp
  have hq' : (zp : Int) * (cq : Int) ≤ 9000000000000000000 := by
    rw [Int.mul_comm]; exact_mod_cast hq
  have hptx : alu (.sub 64) [alu (.mulWide 32 false) [cp, zq], alu (.mulWide 32 false) [cq, zp]] =
      ofInt 64 ((zq : Int) * (cp : Int) - (zp : Int) * (cq : Int)) := by
    rw [mulWide32_exact (by omega) (by omega), mulWide32_exact (by omega) (by omega),
      ← ofInt64_of_lt (show cp * zq < 2 ^ 64 by omega),
      ← ofInt64_of_lt (show cq * zp < 2 ^ 64 by omega), ofInt64_sub]
    congr 1; push_cast; ring
  exact ⟨by omega, by omega, by omega, by omega, hptx⟩

theorem inner_height_no_overflow (zp zq cp_out cq_out cp_in cq_in : Nat)
    (hzp : zp ≤ 3000000000) (hzq : zq ≤ 3000000000)
    (hcp : cp_out + cp_in ≤ zp) (hcq : cq_out + cq_in ≤ zq) :
    let outerH := heightVal zp zq cp_out cq_out
    let midH := (zq : Int) * (cp_in : Int) + outerH
    let finalH := heightVal zp zq (cp_out + cp_in) (cq_out + cq_in)
    (-heightCap ≤ midH) ∧ midH ≤ heightCap ∧
    (-heightCap ≤ finalH) ∧ finalH ≤ heightCap ∧ -(2 ^ 63) ≤ finalH ∧ finalH < 2 ^ 63 ∧
    alu (.sub 64)
      [alu (.add 64) [alu (.mulWide 32 false) [cp_in, zq], ofInt 64 outerH],
       alu (.mulWide 32 false) [cq_in, zp]] = ofInt 64 finalH := by
  dsimp only [heightVal, heightCap]
  have hp_tot : (cp_out + cp_in) * zq ≤ 9000000000000000000 :=
    le_trans (Nat.mul_le_mul (le_trans hcp hzp) hzq) (by decide)
  have hq_out : cq_out * zp ≤ 9000000000000000000 :=
    le_trans (Nat.mul_le_mul (le_trans (by omega : cq_out ≤ zq) hzq) hzp) (by decide)
  have hq_tot : (cq_out + cq_in) * zp ≤ 9000000000000000000 :=
    le_trans (Nat.mul_le_mul (le_trans hcq hzq) hzp) (by decide)
  have hmid_eq : (zq : Int) * (cp_in : Int) + ((zq : Int) * (cp_out : Int) - (zp : Int) * (cq_out : Int)) =
      (((cp_out + cp_in) * zq : Nat) : Int) - ((cq_out * zp : Nat) : Int) := by push_cast; ring
  have hfin_eq : (zq : Int) * ((cp_out + cp_in : Nat) : Int) - (zp : Int) * ((cq_out + cq_in : Nat) : Int) =
      (((cp_out + cp_in) * zq : Nat) : Int) - (((cq_out + cq_in) * zp : Nat) : Int) := by push_cast; ring
  have hp_in : cp_in * zq < 2 ^ 64 := by
    have := le_trans (Nat.mul_le_mul (show cp_in ≤ 3000000000 by omega) hzq) (by decide : 3000000000 * 3000000000 ≤ 9000000000000000000)
    omega
  have hq_in : cq_in * zp < 2 ^ 64 := by
    have := le_trans (Nat.mul_le_mul (show cq_in ≤ 3000000000 by omega) hzp) (by decide : 3000000000 * 3000000000 ≤ 9000000000000000000)
    omega
  have hptx : alu (.sub 64)
      [alu (.add 64) [alu (.mulWide 32 false) [cp_in, zq],
        ofInt 64 ((zq : Int) * (cp_out : Int) - (zp : Int) * (cq_out : Int))],
       alu (.mulWide 32 false) [cq_in, zp]] =
      ofInt 64 ((zq : Int) * ((cp_out + cp_in : Nat) : Int) - (zp : Int) * ((cq_out + cq_in : Nat) : Int)) := by
    rw [mulWide32_exact (by omega) (by omega), mulWide32_exact (by omega) (by omega),
      ← ofInt64_of_lt hp_in, ← ofInt64_of_lt hq_in, ofInt64_add, ofInt64_sub]
    congr 1; push_cast; ring
  exact ⟨by rw [hmid_eq]; omega, by rw [hmid_eq]; omega,
    by rw [hfin_eq]; omega, by rw [hfin_eq]; omega,
    by rw [hfin_eq]; omega, by rw [hfin_eq]; omega, hptx⟩

/-- **Exact PTX Projection of `drawVerify` Outer Height Loop (`PC 922..933`)**. -/
theorem drawVerify_outerHeightLoop_ptx (memG memP memS4 memS8 : Memory) (a : Bank)
    (ptr4 ptr8 i zp zq cp cq : Nat)
    (hptr4 : ptr4 + 8228 < 2 ^ 32) (hptr8 : ptr8 + 2048 < 2 ^ 32) (hi : i + 256 < 2 ^ 32)
    (hzp : zp ≤ 3000000000) (hzq : zq ≤ 3000000000) (hcp : cp ≤ zp) (hcq : cq ≤ zq)
    (hmem_cp : memS4 (ptr4 + 32) = cp) (hmem_cq : memS4 (ptr4 + 8228) = cq) :
    let a0 := put (put (put (put (put a 1023 ptr4) 1021 ptr8) 1024 i) 852 zq) 310 zp
    ∃ b, evalWin memG memP memS4 memS8 (window drawVerify.program 922 12) a0 [] =
      some (b, [(.shared, 8, ptr8, [ofInt 64 (heightVal zp zq cp cq)])],
        some (922, if i < 1793 then 1 else 0)) ∧
      b 1023 = ptr4 + 1024 ∧ b 1021 = ptr8 + 2048 ∧ b 1024 = i + 256 := by
  intro a0
  have hw : window drawVerify.program 922 12 =
      [ (none, .ld .weak (.sp .shared) 4 [1025] (.disp 1023 32 32)),
        (none, .alu (.mulWide 32 false) 1026 [.reg 1025, .reg 852]),
        (none, .ld .weak (.sp .shared) 4 [1027] (.disp 1023 32 8228)),
        (none, .alu (.mulWide 32 false) 1028 [.reg 1027, .reg 310]),
        (none, .alu (.sub 64) 1029 [.reg 1026, .reg 1028]),
        (none, .st .weak (.sp .shared) 8 (.disp 1021 32 0) [.reg 1029]),
        (none, .alu (.add 32) 1030 [.reg 1024, .imm 256]),
        (none, .alu (.add 32) 1021 [.reg 1021, .imm 2048]),
        (none, .alu (.add 32) 1023 [.reg 1023, .imm 1024]),
        (none, .alu (.setp .lt 32 false) 1031 [.reg 1024, .imm 1793]),
        (none, .alu .mov 1024 [.reg 1030]),
        (some (1031, true), .bra 922) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 922 12 (by decide)]; rfl
  rw [hw]
  have hspec := outer_height_no_overflow zp zq cp cq hzp hzq hcp hcq
  have hd32 : ofInt 32 ((ptr4 : Int) + 32) = ptr4 + 32 := by
    have : (ptr4 : Int) + 32 = ((ptr4 + 32 : Nat) : Int) := by omega
    rw [this]; exact ofInt32_of_lt (by omega)
  have hd8228 : ofInt 32 ((ptr4 : Int) + 8228) = ptr4 + 8228 := by
    have : (ptr4 : Int) + 8228 = ((ptr4 + 8228 : Nat) : Int) := by omega
    rw [this]; exact ofInt32_of_lt (by omega)
  have hd0 : ofInt 32 ((ptr8 : Int) + 0) = ptr8 := by rw [add_zero]; exact ofInt32_of_lt (by omega)
  rw [evalWin_ld_shared4]
  rw [show a0 1023 = ptr4 by simp [a0, put], hd32, hmem_cp,
    Nat.mod_eq_of_lt (show cp < 2 ^ 32 by omega)]
  rw [evalWin_alu (xs := [cp, zq]) (by simp [readArg, a0, put]) rfl rfl]
  rw [evalWin_ld_shared4]
  rw [show put (put a0 1025 cp) 1026 ((AluOp.mulWide 32 false).apply [cp, zq]) 1023 = ptr4 by
    simp [a0, put], hd8228, hmem_cq, Nat.mod_eq_of_lt (show cq < 2 ^ 32 by omega)]
  rw [evalWin_alu (xs := [cq, zp]) (by simp [readArg, a0, put]) rfl rfl]
  rw [evalWin_alu (xs := [(AluOp.mulWide 32 false).apply [cp, zq],
      (AluOp.mulWide 32 false).apply [cq, zp]]) (by simp [readArg, a0, put]) rfl rfl]
  rw [show (AluOp.sub 64).apply [(AluOp.mulWide 32 false).apply [cp, zq],
      (AluOp.mulWide 32 false).apply [cq, zp]] = ofInt 64 (heightVal zp zq cp cq) from hspec.2.2.2.2]
  rw [evalWin_st_shared (vs := [ofInt 64 (heightVal zp zq cp cq)]) (by simp [readArg, a0, put])]
  rw [show (put (put (put (put (put a0 1025 cp) 1026 ((AluOp.mulWide 32 false).apply [cp, zq]))
      1027 cq) 1028 ((AluOp.mulWide 32 false).apply [cq, zp])) 1029
      (ofInt 64 (heightVal zp zq cp cq))) 1021 = ptr8 by simp [a0, put], hd0]
  simp only [List.nil_append]
  rw [evalWin_alu (xs := [i, 256]) (by simp [readArg, a0, put]) rfl rfl]
  rw [show (AluOp.add 32).apply [i, 256] = i + 256 from add_lt hi]
  rw [evalWin_alu (xs := [ptr8, 2048]) (by simp [readArg, a0, put]) rfl rfl]
  rw [show (AluOp.add 32).apply [ptr8, 2048] = ptr8 + 2048 from add_lt hptr8]
  rw [evalWin_alu (xs := [ptr4, 1024]) (by simp [readArg, a0, put]) rfl rfl]
  rw [show (AluOp.add 32).apply [ptr4, 1024] = ptr4 + 1024 from add_lt (by omega)]
  rw [evalWin_alu (xs := [i, 1793]) (by simp [readArg, a0, put]) rfl rfl]
  rw [show (AluOp.setp .lt 32 false).apply [i, 1793] = (if i < 1793 then 1 else 0) from
    cmp_lt32_unsigned (by omega) (by decide)]
  rw [evalWin_alu (xs := [i + 256]) (by simp [readArg, a0, put]) rfl rfl]
  rw [evalWin_condBra_some (by simp [put]; rfl)]
  exact ⟨_, rfl, by simp [put], by simp [put], by simp [put]⟩

/-- Exact 19-instruction signed 64-bit `_bisect` loop body (`val >_s64 h ? (lo, mid) : (mid, hi)`),
parameterized by `(pc, disp, rBase, rH, rHi, rLo, rTmp)`. -/
def signedBisectCode (pc disp rBase rH rHi rLo rTmp : Nat) : List Op :=
  middle32Code rLo rHi rTmp ++
  [ (none, .alu (.shl 32) (rTmp + 10) [.reg (rTmp + 9), .imm 3]),
    (none, .alu (.add 32) (rTmp + 11) [.reg rBase, .reg (rTmp + 10)]),
    (none, .ld .weak (.sp .shared) 8 [rTmp + 12] (.disp (rTmp + 11) 32 disp)),
    (none, .alu (.setp .gt 64 true) (rTmp + 13) [.reg (rTmp + 12), .reg rH]),
    (none, .alu .selp rHi [.reg (rTmp + 9), .reg rHi, .reg (rTmp + 13)]),
    (none, .alu .selp rLo [.reg rLo, .reg (rTmp + 9), .reg (rTmp + 13)]),
    (none, .alu (.sub 32) (rTmp + 14) [.reg rHi, .reg rLo]),
    (none, .alu (.setp .gt 32 true) (rTmp + 15) [.reg (rTmp + 14), .imm 1]),
    (some (rTmp + 15, true), .bra pc) ]

/-- Exact structural match of ALL THREE signed 64-bit `_bisect` loops in `drawVerify.program`! -/
theorem signedBisect_windows_eq :
    window drawVerify.program 1146 19 = signedBisectCode 1146 32816 16 1212 1214 1213 1237 ∧
    window drawVerify.program 1190 19 = signedBisectCode 1190 16424 16 1212 1255 1042 1270 ∧
    window drawVerify.program 1354 19 = signedBisectCode 1354 32816 16 1212 1432 1213 1433 := by
  refine ⟨?_, ?_, ?_⟩
  · rw [window_of_body drawVerify.line drawVerify.body 1146 19 (by decide)]; rfl
  · rw [window_of_body drawVerify.line drawVerify.body 1190 19 (by decide)]; rfl
  · rw [window_of_body drawVerify.line drawVerify.body 1354 19 (by decide)]; rfl

/-- One round of `signedBisectCode` executes exact non-monotone signed 64-bit straddling
bisection (`B[mid] > h ? (lo, mid) : (mid, hi)`). -/
theorem signedBisectCode_step (memG memP memS4 memS8 : Memory) (a : Bank)
    {pc disp rBase rH rHi rLo rTmp base l hi : Nat} {B : Nat → Int} {h : Int}
    (hsep : rBase < rTmp ∧ rH < rTmp ∧ rHi < rTmp ∧ rLo < rTmp ∧
            rHi ≠ rLo ∧ rBase ≠ rHi ∧ rBase ≠ rLo ∧ rH ≠ rHi ∧ rH ≠ rLo)
    (hle : l ≤ hi) (hhi : hi ≤ 2048) (hroom : base + disp + 8 * 2048 < 2 ^ 32)
    (hhlo : -(2 ^ 63) ≤ h) (hhhi : h < 2 ^ 63)
    (hBlo : -(2 ^ 63) ≤ B ((l + hi) / 2)) (hBhi : B ((l + hi) / 2) < 2 ^ 63)
    (hmem : memS8 (base + 8 * ((l + hi) / 2) + disp) = ofInt 64 (B ((l + hi) / 2)))
    (haB : a rBase = base) (haH : a rH = ofInt 64 h) (haHi : a rHi = hi) (haLo : a rLo = l) :
    let m := (l + hi) / 2
    let l' := if B m > h then l else m
    let hi' := if B m > h then m else hi
    ∃ b, evalWin memG memP memS4 memS8 (signedBisectCode pc disp rBase rH rHi rLo rTmp) a [] =
      some (b, [], some (pc, if 1 < hi' - l' then 1 else 0)) ∧
      b rLo = l' ∧ b rHi = hi' ∧ b rBase = base ∧ b rH = ofInt 64 h := by
  intro m l' hi'
  unfold signedBisectCode
  obtain ⟨b1, hb1, hpres, hm9⟩ :=
    evalWin_middle32 (memG := memG) (memP := memP) (memS4 := memS4) (memS8 := memS8)
      (rLo := rLo) (rHi := rHi) (rTmp := rTmp) (by omega) haLo haHi
  rw [evalWin_append hb1]
  have hbB : b1 rBase = base := (hpres rBase hsep.1).trans haB
  have hbH : b1 rH = ofInt 64 h := (hpres rH hsep.2.1).trans haH
  have hbHi : b1 rHi = hi := (hpres rHi hsep.2.2.1).trans haHi
  have hbLo : b1 rLo = l := (hpres rLo hsep.2.2.2.1).trans haLo
  have hm_le : m ≤ 2048 := by omega
  have hshl3 : alu (.shl 32) [m, 3] = m * 8 := shl32_exact (by decide) (by omega)
  have haddB : alu (.add 32) [base, m * 8] = base + m * 8 := add_lt (by omega)
  have hdisp : ofInt 32 (((base + m * 8 : Nat) : Int) + (disp : Int)) = base + 8 * m + disp := by
    have : ((base + m * 8 : Nat) : Int) + (disp : Int) = ((base + 8 * m + disp : Nat) : Int) := by omega
    rw [this]; exact ofInt32_of_lt (by omega)
  have hval_lt : ofInt 64 (B m) < 2 ^ 64 := by
    unfold ofInt
    have := Int.emod_lt_of_pos (B m) (show (0 : Int) < 2 ^ 64 by decide)
    have := Int.emod_nonneg (B m) (show (2 ^ 64 : Int) ≠ 0 by decide)
    omega
  rw [evalWin_alu (xs := [m, 3]) (by simp [readArg, hm9, m]) rfl rfl]
  rw [show (AluOp.shl 32).apply [m, 3] = m * 8 from hshl3]
  rw [evalWin_alu (xs := [base, m * 8])
    (by simp [readArg, put, show rBase ≠ rTmp + 10 by omega, hbB]) rfl rfl]
  rw [show (AluOp.add 32).apply [base, m * 8] = base + m * 8 from haddB]
  rw [evalWin_ld_shared8]
  have hmem' : memS8 (base + 8 * m + disp) = ofInt 64 (B m) := hmem
  simp only [put_self, hdisp, hmem', Nat.mod_eq_of_lt hval_lt]
  rw [evalWin_alu (xs := [ofInt 64 (B m), ofInt 64 h])
    (by simp [readArg, put, show rH ≠ rTmp + 10 by omega, show rH ≠ rTmp + 11 by omega,
      show rH ≠ rTmp + 12 by omega, hbH]) rfl rfl]
  rw [show (AluOp.setp .gt 64 true).apply [ofInt 64 (B m), ofInt 64 h] =
      (if B m > h then 1 else 0) from cmp_gt64_signed hBlo hBhi hhlo hhhi]
  rw [evalWin_alu (xs := [m, hi, if B m > h then 1 else 0])
    (by simp [readArg, put, show rHi ≠ rTmp + 10 by omega, show rHi ≠ rTmp + 11 by omega,
      show rHi ≠ rTmp + 12 by omega, show rHi ≠ rTmp + 13 by omega, hbHi, hm9, m]) rfl rfl]
  rw [show AluOp.selp.apply [m, hi, if B m > h then 1 else 0] = hi' by
    dsimp [hi', AluOp.apply]; split_ifs <;> simp_all]
  rw [evalWin_alu (xs := [l, m, if B m > h then 1 else 0])
    (by simp [readArg, put, show rLo ≠ rHi by omega, show rLo ≠ rTmp + 10 by omega,
      show rLo ≠ rTmp + 11 by omega, show rLo ≠ rTmp + 12 by omega,
      show rLo ≠ rTmp + 13 by omega, show rTmp + 9 ≠ rHi by omega,
      show rTmp + 13 ≠ rHi by omega, hbLo, hm9, m]) rfl rfl]
  rw [show AluOp.selp.apply [l, m, if B m > h then 1 else 0] = l' by
    dsimp [l', AluOp.apply]; split_ifs <;> simp_all]
  rw [evalWin_alu (xs := [hi', l']) (by simp [readArg, put, hsep.2.2.2.2.1]) rfl rfl]
  have hl'h' : l' ≤ hi' ∧ hi' ≤ 2048 := by dsimp [l', hi', m]; split_ifs <;> omega
  rw [show (AluOp.sub 32).apply [hi', l'] = hi' - l' from sub_le (by omega) hl'h'.1]
  rw [evalWin_alu (xs := [hi' - l', 1]) (by simp [readArg, put]) rfl rfl]
  rw [show (AluOp.setp .gt 32 true).apply [hi' - l', 1] = (if 1 < hi' - l' then 1 else 0) from
    cmp_gt32_signed_nat (by omega) (by decide)]
  rw [evalWin_condBra_some (by simp [put]; rfl)]
  refine ⟨_, rfl, ?_, ?_, ?_, ?_⟩
  · simp [put, show rLo ≠ rTmp + 15 by omega, show rLo ≠ rTmp + 14 by omega]
  · simp [put, show rHi ≠ rTmp + 15 by omega, show rHi ≠ rTmp + 14 by omega,
      show rHi ≠ rLo by omega]
  · simp [put, show rBase ≠ rTmp + 15 by omega, show rBase ≠ rTmp + 14 by omega,
      show rBase ≠ rLo by omega, show rBase ≠ rHi by omega, show rBase ≠ rTmp + 13 by omega,
      show rBase ≠ rTmp + 12 by omega, show rBase ≠ rTmp + 11 by omega,
      show rBase ≠ rTmp + 10 by omega, hbB]
  · simp [put, show rH ≠ rTmp + 15 by omega, show rH ≠ rTmp + 14 by omega,
      show rH ≠ rLo by omega, show rH ≠ rHi by omega, show rH ≠ rTmp + 13 by omega,
      show rH ≠ rTmp + 12 by omega, show rH ≠ rTmp + 11 by omega,
      show rH ≠ rTmp + 10 by omega, hbH]

/-- Balanced power-of-2 prefix height tree `Sampling.Marginal.Path` directly matching the
two-level `2048 × 128` signed `_bisect` / `_paired` hierarchy in `drawVerify`. -/
def buildPath (B : Nat → Int) (leafId : Nat → Nat) : Nat → Nat → Path
  | 0, lo => .leaf (leafId lo)
  | k + 1, lo => .fork (B (lo + 2 ^ k)) (buildPath B leafId k lo)
      (buildPath B leafId k (lo + 2 ^ k))

/-- Per-group mass sum across the 128 strided slots (`slot ≥ 80` padded with 0). -/
def groupMassFn (w : Nat → Nat) (g : Nat) : Nat :=
  ∑ s ∈ Finset.range numSlots, if g + numGroups * s < vocabSize then w (g + numGroups * s) else 0

/-- Outer signed prefix height `outer[g] = zq * cp_out[g] - zp * cq_out[g]`. -/
def outerHeightFn (zp zq : Nat) (pW qW : Nat → Nat) (g : Nat) : Int :=
  heightVal zp zq (∑ j ∈ Finset.range g, groupMassFn pW j) (∑ j ∈ Finset.range g, groupMassFn qW j)

/-- Inner signed prefix height `inner[g, s] = outer[g] + zq * cp_in[g, s] - zp * cq_in[g, s]`. -/
def innerHeightFn (zp zq : Nat) (pW qW : Nat → Nat) (g s : Nat) : Int :=
  outerHeightFn zp zq pW qW g +
    heightVal zp zq
      (∑ k ∈ Finset.range s, if g + numGroups * k < vocabSize then pW (g + numGroups * k) else 0)
      (∑ k ∈ Finset.range s, if g + numGroups * k < vocabSize then qW (g + numGroups * k) else 0)

/-- Log2 of `numGroups = 2048` (kept opaque to `twoLevelGoOuter` reduction). -/
def outerBits : Nat := 11

/-- Log2 of `numSlots = 128` (kept opaque to `buildPath` reduction). -/
def innerBits : Nat := 7

/-- Outer recursion building the two-level `2048 × 128` closed prefix height tree for `drawVerify`. -/
def twoLevelGoOuter (outerH : Nat → Int) (innerH : Nat → Nat → Int) : Nat → Nat → Path
  | 0, g => buildPath (innerH g) (fun s => g + numGroups * s) innerBits 0
  | k + 1, lo =>
    .fork (outerH (lo + 2 ^ k)) (twoLevelGoOuter outerH innerH k lo)
      (twoLevelGoOuter outerH innerH k (lo + 2 ^ k))

/-- Two-level `2048 × 128` closed prefix height tree for `drawVerify`
(`leaf(g, slot) = g + 2048 * slot`, zero weights for `slot ≥ 80`). -/
def twoLevelPath (pW qW : Nat → Nat) : Path :=
  twoLevelGoOuter
    (outerHeightFn (∑ i ∈ Finset.range vocabSize, pW i) (∑ i ∈ Finset.range vocabSize, qW i) pW qW)
    (innerHeightFn (∑ i ∈ Finset.range vocabSize, pW i) (∑ i ∈ Finset.range vocabSize, qW i) pW qW)
    outerBits 0

private theorem sum_groups_eq_total (w : Nat → Nat) :
    (∑ g ∈ Finset.range numGroups,
      ∑ s ∈ Finset.range numSlots,
        if g + numGroups * s < vocabSize then w (g + numGroups * s) else 0) =
    ∑ i ∈ Finset.range vocabSize, w i := by
  rw [← Finset.sum_product']
  let f : Nat × Nat → Nat := fun p => p.1 + numGroups * p.2
  rw [show (∑ p ∈ Finset.range numGroups ×ˢ Finset.range numSlots,
        if f p < vocabSize then w (f p) else 0) =
      ∑ p ∈ (Finset.range numGroups ×ˢ Finset.range numSlots).filter (fun p => f p < vocabSize),
        w (f p) from (Finset.sum_filter _ _).symm]
  refine Finset.sum_bij (fun p _ => f p) ?_ ?_ ?_ ?_
  · intro p hp; exact Finset.mem_range.mpr (Finset.mem_filter.mp hp).2
  · intro p₁ hp₁ p₂ hp₂ heq
    have h1 := Finset.mem_range.mp (Finset.mem_product.mp (Finset.mem_filter.mp hp₁).1).1
    have h2 := Finset.mem_range.mp (Finset.mem_product.mp (Finset.mem_filter.mp hp₂).1).1
    have hG : 0 < numGroups := by unfold numGroups; decide
    dsimp only [f] at heq
    have hm1 : (p₁.1 + numGroups * p₁.2) % numGroups = p₁.1 := by
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h1]
    have hm2 : (p₂.1 + numGroups * p₂.2) % numGroups = p₂.1 := by
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h2]
    have hd1 : (p₁.1 + numGroups * p₁.2) / numGroups = p₁.2 := by
      rw [Nat.add_mul_div_left _ _ hG, Nat.div_eq_of_lt h1, Nat.zero_add]
    have hd2 : (p₂.1 + numGroups * p₂.2) / numGroups = p₂.2 := by
      rw [Nat.add_mul_div_left _ _ hG, Nat.div_eq_of_lt h2, Nat.zero_add]
    exact Prod.ext (by rw [← hm1, heq, hm2]) (by rw [← hd1, heq, hd2])
  · intro i hi
    have hiV := Finset.mem_range.mp hi
    have hG : 0 < numGroups := by unfold numGroups; decide
    have hg : i % numGroups < numGroups := Nat.mod_lt i hG
    have hs : i / numGroups < numSlots := by unfold vocabSize numGroups numSlots at *; omega
    refine ⟨(i % numGroups, i / numGroups),
      Finset.mem_filter.mpr ⟨Finset.mem_product.mpr
        ⟨Finset.mem_range.mpr hg, Finset.mem_range.mpr hs⟩, ?_⟩, ?_⟩
    · dsimp only [f]; rw [Nat.mod_add_div]; exact hiV
    · dsimp only [f]; exact Nat.mod_add_div i numGroups
  · intro _ _; rfl

private theorem valid_cast {P₁ P₂ Q₁ Q₂ : Nat → Nat} {bot top a₁ a₂ b₁ b₂ : Int} {t₁ t₂ : Path}
    (hv : valid P₁ Q₁ bot top t₁ a₁ b₁)
    (hP : P₁ = P₂) (hQ : Q₁ = Q₂) (ht : t₁ = t₂) (ha : a₁ = a₂) (hb : b₁ = b₂) :
    valid P₂ Q₂ bot top t₂ a₂ b₂ := by
  subst hP; subst hQ; subst ht; subst ha; subst hb; exact hv

private theorem buildPath_valid (P Q : Nat → ℕ) (bot top : Int) (B : Nat → Int) (leafId : Nat → Nat)
    (k lo : Nat)
    (hstep : ∀ i, lo ≤ i → i < lo + 2 ^ k →
      bot ≤ B i ∧ B i ≤ top ∧ bot ≤ B (i + 1) ∧ B (i + 1) ≤ top ∧
      B (i + 1) = B i + (P (leafId i) : Int) - (Q (leafId i) : Int)) :
    valid P Q bot top (buildPath B leafId k lo) (B lo) (B (lo + 2 ^ k)) := by
  induction k generalizing lo with
  | zero =>
    unfold buildPath valid
    rw [show lo + 2 ^ 0 = lo + 1 by omega]
    exact hstep lo le_rfl (by omega)
  | succ k ih =>
    unfold buildPath valid
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; ring
    constructor
    · exact ih lo (fun i h1 h2 => hstep i h1 (by omega))
    · rw [show lo + 2 ^ (k + 1) = (lo + 2 ^ k) + 2 ^ k by omega]
      exact ih (lo + 2 ^ k) (fun i h1 h2 => hstep i (by omega) (by omega))

private theorem twoLevelPath_valid_aux (pW qW : Nat → Nat) (zp zq : Nat)
    (hp_zero : ∀ i ≥ vocabSize, pW i = 0) (hq_zero : ∀ i ≥ vocabSize, qW i = 0)
    (hZp_eq : ∑ i ∈ Finset.range vocabSize, pW i = zp)
    (hZq_eq : ∑ i ∈ Finset.range vocabSize, qW i = zq)
    (hZp_le : zp ≤ 3000000000) (hZq_le : zq ≤ 3000000000) :
    valid (fun x => zq * pW x) (fun x => zp * qW x) (-heightCap) (heightCap + 1)
      (twoLevelGoOuter (outerHeightFn zp zq pW qW) (innerHeightFn zp zq pW qW) outerBits 0) 0 0 := by
  have hsumP_all : ∑ j ∈ Finset.range numGroups, groupMassFn pW j = zp :=
    (sum_groups_eq_total pW).trans hZp_eq
  have hsumQ_all : ∑ j ∈ Finset.range numGroups, groupMassFn qW j = zq :=
    (sum_groups_eq_total qW).trans hZq_eq
  have houter0 : outerHeightFn zp zq pW qW 0 = 0 := by
    unfold outerHeightFn heightVal
    rw [Finset.range_zero, Finset.sum_empty, Finset.sum_empty]
    simp only [Nat.cast_zero, mul_zero, sub_self]
  have houter2048 : outerHeightFn zp zq pW qW (0 + 2 ^ outerBits) = 0 := by
    rw [show (0 + 2 ^ outerBits : Nat) = numGroups by unfold outerBits numGroups; decide]
    unfold outerHeightFn heightVal
    rw [hsumP_all, hsumQ_all, Int.mul_comm, Int.sub_self]
  have hgo : ∀ k lo, lo + 2 ^ k ≤ numGroups →
      valid (fun x => zq * pW x) (fun x => zp * qW x) (-heightCap) (heightCap + 1)
        (twoLevelGoOuter (outerHeightFn zp zq pW qW) (innerHeightFn zp zq pW qW) k lo)
        (outerHeightFn zp zq pW qW lo) (outerHeightFn zp zq pW qW (lo + 2 ^ k)) := by
    intro k
    induction k with
    | zero =>
      intro lo hlo
      dsimp only [twoLevelGoOuter]
      have hlo_lt : lo < numGroups := by omega
      have hinner0 : innerHeightFn zp zq pW qW lo 0 = outerHeightFn zp zq pW qW lo := by
        unfold innerHeightFn heightVal
        rw [Finset.range_zero, Finset.sum_empty, Finset.sum_empty]
        simp only [Nat.cast_zero, mul_zero, sub_self, add_zero]
      have hinner128 : innerHeightFn zp zq pW qW lo (0 + 2 ^ innerBits) =
          outerHeightFn zp zq pW qW (lo + 2 ^ 0) := by
        rw [show (0 + 2 ^ innerBits : Nat) = numSlots by unfold innerBits numSlots; decide,
          show lo + 2 ^ 0 = lo + 1 by omega]
        unfold innerHeightFn outerHeightFn heightVal
        rw [Finset.sum_range_succ, Finset.sum_range_succ]
        dsimp only [groupMassFn]
        push_cast; ring
      refine valid_cast
        (buildPath_valid (fun x => zq * pW x) (fun x => zp * qW x) (-heightCap) (heightCap + 1)
          (innerHeightFn zp zq pW qW lo) (fun s => lo + numGroups * s) innerBits 0 ?_)
        rfl rfl rfl hinner0 hinner128
      intro s _ hs
      have hs_lt : s < numSlots := by unfold innerBits numSlots at *; omega
      have hpref_p : ∀ r ≤ numSlots,
          (∑ j ∈ Finset.range lo, groupMassFn pW j) +
          (∑ j ∈ Finset.range r, if lo + numGroups * j < vocabSize then pW (lo + numGroups * j) else 0) ≤ zp := by
        intro r hr
        have hr_le : (∑ j ∈ Finset.range r,
            if lo + numGroups * j < vocabSize then pW (lo + numGroups * j) else 0) ≤ groupMassFn pW lo :=
          Finset.sum_le_sum_of_subset (Finset.range_mono hr)
        have hlo1 : (∑ j ∈ Finset.range (lo + 1), groupMassFn pW j) ≤ zp := by
          rw [← hsumP_all]; exact Finset.sum_le_sum_of_subset (Finset.range_mono (by omega))
        rw [Finset.sum_range_succ] at hlo1
        omega
      have hpref_q : ∀ r ≤ numSlots,
          (∑ j ∈ Finset.range lo, groupMassFn qW j) +
          (∑ j ∈ Finset.range r, if lo + numGroups * j < vocabSize then qW (lo + numGroups * j) else 0) ≤ zq := by
        intro r hr
        have hr_le : (∑ j ∈ Finset.range r,
            if lo + numGroups * j < vocabSize then qW (lo + numGroups * j) else 0) ≤ groupMassFn qW lo :=
          Finset.sum_le_sum_of_subset (Finset.range_mono hr)
        have hlo1 : (∑ j ∈ Finset.range (lo + 1), groupMassFn qW j) ≤ zq := by
          rw [← hsumQ_all]; exact Finset.sum_le_sum_of_subset (Finset.range_mono (by omega))
        rw [Finset.sum_range_succ] at hlo1
        omega
      have hbd : ∀ r ≤ numSlots,
          -heightCap ≤ innerHeightFn zp zq pW qW lo r ∧ innerHeightFn zp zq pW qW lo r ≤ heightCap := fun r hr => by
        have hb := outer_height_no_overflow zp zq
          ((∑ j ∈ Finset.range lo, groupMassFn pW j) +
            (∑ j ∈ Finset.range r, if lo + numGroups * j < vocabSize then pW (lo + numGroups * j) else 0))
          ((∑ j ∈ Finset.range lo, groupMassFn qW j) +
            (∑ j ∈ Finset.range r, if lo + numGroups * j < vocabSize then qW (lo + numGroups * j) else 0))
          hZp_le hZq_le (hpref_p r hr) (hpref_q r hr)
        have heq : innerHeightFn zp zq pW qW lo r = heightVal zp zq
            ((∑ j ∈ Finset.range lo, groupMassFn pW j) +
              (∑ j ∈ Finset.range r, if lo + numGroups * j < vocabSize then pW (lo + numGroups * j) else 0))
            ((∑ j ∈ Finset.range lo, groupMassFn qW j) +
              (∑ j ∈ Finset.range r, if lo + numGroups * j < vocabSize then qW (lo + numGroups * j) else 0)) := by
          unfold innerHeightFn outerHeightFn heightVal; push_cast; ring
        rw [heq]; exact ⟨hb.1, hb.2.1⟩
      have hb0 := hbd s (by omega)
      have hb1 := hbd (s + 1) (by omega)
      have hstep_eq : innerHeightFn zp zq pW qW lo (s + 1) =
          innerHeightFn zp zq pW qW lo s + ((zq * pW (lo + numGroups * s) : Nat) : Int) -
            ((zp * qW (lo + numGroups * s) : Nat) : Int) := by
        unfold innerHeightFn heightVal
        rw [Finset.sum_range_succ, Finset.sum_range_succ]
        by_cases hlt : lo + numGroups * s < vocabSize
        · simp only [hlt, ite_true]; push_cast; ring
        · have hge : lo + numGroups * s ≥ vocabSize := by omega
          simp only [hlt, ite_false, hp_zero _ hge, hq_zero _ hge]; push_cast; ring
      exact ⟨hb0.1, Int.le_add_one hb0.2, hb1.1, Int.le_add_one hb1.2, hstep_eq⟩
    | succ k ih =>
      intro lo hlo
      dsimp only [twoLevelGoOuter, valid]
      have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; ring
      rw [hpow] at hlo
      constructor
      · exact ih lo (Nat.le_trans (Nat.add_le_add_left (Nat.le_add_right _ _) _) hlo)
      · rw [show lo + 2 ^ (k + 1) = (lo + 2 ^ k) + 2 ^ k by rw [hpow, Nat.add_assoc]]
        exact ih (lo + 2 ^ k) (by rw [Nat.add_assoc]; exact hlo)
  exact valid_cast (hgo outerBits 0 (by unfold outerBits numGroups; decide))
    rfl rfl rfl houter0 houter2048

/-- **Speculative Verify Exact `Sampling.Marginal.target_marginal` + Both-Branch Positive Support**:
For ANY target and draft quantized weights `pW, qW : Nat → Nat` (supported on `[0, 163840)`)
whose sums satisfy `Zp ≤ 3e9` and `Zq ≤ 3e9`:
1. The two-level `2048 × 128` signed height tree `twoLevelPath pW qW` satisfies
   `Sampling.Marginal.valid P Q (-heightCap) (heightCap + 1) (twoLevelPath pW qW) 0 0`.
2. **Exact target marginal preservation (`Sampling.Marginal.target_marginal`)**: for EVERY token
   event `A : Nat → Bool`, accepted mass plus height-paired rejection mass equals exact target mass
   `charge A (Zq * pW) (twoLevelPath pW qW)`.
3. **Both-branch positive target support**:
   - Accept branch (`0 ≤ s < Zq * pW x`, `x < 163840`): `x < 163840 ∧ 0 < pW x`.
   - Reject/paired branch (rising edge `Zq * pW t* > Zp * qW t*` at `t* = g* + 2048 * slot*`):
     `t* < 163840 ∧ 0 < pW t*` (zero-weight target tokens and padding slots `≥ 80` can NEVER
     produce a rising edge!). -/
theorem splitV_verify_marginal_and_support (pW qW : Nat → Nat)
    (hp_zero : ∀ i ≥ vocabSize, pW i = 0) (hq_zero : ∀ i ≥ vocabSize, qW i = 0)
    (hZp_le : ∑ i ∈ Finset.range vocabSize, pW i ≤ 3000000000)
    (hZq_le : ∑ i ∈ Finset.range vocabSize, qW i ≤ 3000000000) :
    let Zp := ∑ i ∈ Finset.range vocabSize, pW i
    let Zq := ∑ i ∈ Finset.range vocabSize, qW i
    let P := fun x => Zq * pW x
    let Q := fun x => Zp * qW x
    let tree := twoLevelPath pW qW
    valid P Q (-heightCap) (heightCap + 1) tree 0 0 ∧
    (∀ A : Nat → Bool,
      charge A (fun x => min (P x) (Q x)) tree +
        (∑ h ∈ Finset.Ico (-heightCap) (heightCap + 1),
          Sampling.Pairing.paid A (tree.atHeight h) (decide (0 > h)) (decide (0 > h))) =
        charge A P tree) ∧
    (∀ x s, x < vocabSize → s < P x → x < vocabSize ∧ 0 < pW x) ∧
    (∀ g slot, g < numGroups → slot < numSlots → Q (g + numGroups * slot) < P (g + numGroups * slot) →
      g + numGroups * slot < vocabSize ∧ 0 < pW (g + numGroups * slot)) := by
  intro Zp Zq P Q tree
  have hval_tree : valid P Q (-heightCap) (heightCap + 1) tree 0 0 :=
    twoLevelPath_valid_aux pW qW Zp Zq hp_zero hq_zero rfl rfl hZp_le hZq_le
  refine ⟨hval_tree, fun A => target_marginal P Q A (-heightCap) (heightCap + 1) tree hval_tree,
    fun x s hx hs => ⟨hx, by
      dsimp [P] at hs
      by_contra h0
      have hp0 : pW x = 0 := by omega
      rw [hp0, Nat.mul_zero] at hs
      omega⟩,
    fun g slot _ _ hrise => ?_⟩
  have hpos_p : 0 < pW (g + numGroups * slot) := by
    dsimp [P, Q] at hrise
    by_contra h0
    have hp0 : pW (g + numGroups * slot) = 0 := by omega
    rw [hp0, Nat.mul_zero] at hrise
    omega
  have hlt_v : g + numGroups * slot < vocabSize := by
    by_contra hge
    have := hp_zero (g + numGroups * slot) (by omega)
    omega
  exact ⟨hlt_v, hpos_p⟩

/-! ## 8. Exact `tid == 0`-Guarded Tail Stores & Concrete Non-Vacuity Witness -/

/-- **`drawSample` Tail Store (`PC 514..519`)**:
- For `tid ≠ 0`: branches to `PC 520` (`exit`) with ZERO global writes.
- For `tid = 0`: writes `token` (`r9`) as 4 bytes to `idsPtr + globalRow * 4`. -/
theorem drawSample_tail_store_ptx (memG memP memS4 memS8 : Memory) (a : Bank)
    (idsPtr globalRow tid tok : Nat)
    (htid : tid < 256) (hids : idsPtr + globalRow * 4 < 2 ^ 64)
    (ha1 : a 1 = tid) (ha7 : a 7 = idsPtr) (ha9 : a 9 = tok) (ha16 : a 16 = globalRow) :
    (∃ b, evalWin memG memP memS4 memS8 (window drawSample.program 514 3) a [] =
      some (b, [], some (520, if tid = 0 then 0 else 1))) ∧
    (∃ b, evalWin memG memP memS4 memS8 (window drawSample.program 517 3) a [] =
      some (b, [(.global, 4, idsPtr + globalRow * 4, [tok])], none)) := by
  have hw1 : window drawSample.program 514 3 =
      [ (none, .alu .mov 568 [.reg 1]),
        (none, .alu (.setp .ne 32 false) 569 [.reg 568, .imm 0]),
        (some (569, true), .bra 520) ] := by
    rw [window_of_body drawSample.line drawSample.body 514 3 (by decide)]; rfl
  have hw2 : window drawSample.program 517 3 =
      [ (none, .alu (.shl 64) 570 [.reg 16, .imm 2]),
        (none, .alu (.add 64) 571 [.reg 7, .reg 570]),
        (none, .st .weak (.sp .global) 4 (.disp 571 64 0) [.reg 9]) ] := by
    rw [window_of_body drawSample.line drawSample.body 517 3 (by decide)]; rfl
  constructor
  · rw [hw1]
    have hne : alu (.setp .ne 32 false) [tid, 0] = if tid = 0 then 0 else 1 := by
      change (if Cmp.on .ne 32 false tid 0 then 1 else 0) = _
      unfold Cmp.on Cmp.test
      simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt (show tid < 2 ^ 32 by omega),
        Nat.zero_mod]
      by_cases h0 : tid = 0
      · simp [h0]
      · have : ((tid : Int) == ((0 : Nat) : Int)) = false := beq_false_of_ne (by omega)
        simp only [bne, this, Bool.not_false, ite_true, h0, ite_false]
    rw [evalWin_alu (xs := [tid]) (by simp [readArg, ha1]) rfl rfl]
    rw [evalWin_alu (xs := [tid, 0]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.setp .ne 32 false).apply [tid, 0] = (if tid = 0 then 0 else 1) from hne]
    rw [evalWin_condBra_some (by simp [put]; rfl)]
    exact ⟨_, rfl⟩
  · rw [hw2]
    have hshl : alu (.shl 64) [globalRow, 2] = globalRow * 4 :=
      shl64_exact (by decide) (by omega)
    have hadd : alu (.add 64) [idsPtr, globalRow * 4] = idsPtr + globalRow * 4 :=
      add_lt (by omega)
    have hd0 : ofInt 64 (((idsPtr + globalRow * 4 : Nat) : Int) + 0) = idsPtr + globalRow * 4 := by
      rw [add_zero]; exact ofInt64_of_lt (by omega)
    rw [evalWin_alu (xs := [globalRow, 2]) (by simp [readArg, ha16]) rfl rfl]
    rw [show (AluOp.shl 64).apply [globalRow, 2] = globalRow * 4 from hshl]
    rw [evalWin_alu (xs := [idsPtr, globalRow * 4]) (by simp [readArg, put, ha7]) rfl rfl]
    rw [show (AluOp.add 64).apply [idsPtr, globalRow * 4] = idsPtr + globalRow * 4 from hadd]
    rw [evalWin_st_global (vs := [tok]) (by simp [readArg, put, ha9])]
    simp only [put_self, hd0, List.nil_append]
    exact ⟨_, rfl⟩

/-- A `shl.b32 rt, rs, 11` + `add.s32 rd, rt, rg` pair forms `token = group + 2048 * slot` in `rd`
from a group `< 2048` in `rg` and a slot `< 128` in `rs`, changing only `rt` and `rd`. -/
theorem tokenJoin_eval (memG memP memS4 memS8 : Memory) (a : Bank) {rs rg rt rd : Reg}
    {g slot : Nat} (hg : g < numGroups) (hslot : slot < numSlots)
    (hs : a rs = slot) (hgr : a rg = g) (hrt : rg ≠ rt) :
    ∃ b, evalWin memG memP memS4 memS8
        [ (none, .alu (.shl 32) rt [.reg rs, .imm 11]),
          (none, .alu (.add 32) rd [.reg rt, .reg rg]) ] a [] = some (b, [], none) ∧
      b rd = g + numGroups * slot ∧ ∀ r, r ≠ rt → r ≠ rd → b r = a r := by
  have hshl : alu (.shl 32) [slot, 11] = slot * 2 ^ 11 :=
    shl32_exact (by decide) (by unfold numSlots at hslot; omega)
  have hadd : alu (.add 32) [slot * 2 ^ 11, g] = g + numGroups * slot := by
    rw [add_lt (by unfold numSlots at hslot; unfold numGroups at hg; omega)]
    unfold numGroups; omega
  rw [evalWin_alu (xs := [slot, 11]) (by simp [readArg, hs]) rfl rfl]
  rw [show (AluOp.shl 32).apply [slot, 11] = slot * 2 ^ 11 from hshl]
  rw [evalWin_alu (xs := [slot * 2 ^ 11, g]) (by simp [readArg, put, hgr, hrt]) rfl rfl]
  rw [show (AluOp.add 32).apply [slot * 2 ^ 11, g] = g + numGroups * slot from hadd]
  exact ⟨_, rfl, by simp [put], fun r h1 h2 => by simp [put, h1, h2]⟩

/-- **`drawSample` Token Join (`PC 512..513`)**: after both ordinary bisections, with the
selected group in `r450` and slot in `r550`, the kernel forms `token = group + 2048 * slot` in
`r9`, the register the tail store writes; no other register except the shift temporary changes. -/
theorem drawSample_token_join_ptx (memG memP memS4 memS8 : Memory) (a : Bank)
    (g slot : Nat) (hg : g < numGroups) (hslot : slot < numSlots)
    (ha450 : a 450 = g) (ha550 : a 550 = slot) :
    ∃ b, evalWin memG memP memS4 memS8 (window drawSample.program 512 2) a [] =
        some (b, [], none) ∧
      b 9 = g + numGroups * slot ∧ ∀ r, r ≠ 567 → r ≠ 9 → b r = a r := by
  have hw : window drawSample.program 512 2 =
      [ (none, .alu (.shl 32) 567 [.reg 550, .imm 11]),
        (none, .alu (.add 32) 9 [.reg 567, .reg 450]) ] := by
    rw [window_of_body drawSample.line drawSample.body 512 2 (by decide)]; rfl
  rw [hw]
  exact tokenJoin_eval (rt := 567) (rd := 9) memG memP memS4 memS8 a hg hslot ha550 ha450 (by decide)

/-- **`drawVerify` Token Joins (`PC 534..535`, `PC 1373..1374`)**: an ordinary row forms
`token = group + 2048 * slot` in `r14` from the ordinary bisections (group `r463`, slot `r572`),
and the paired rejection branch forms it from the signed bisections (group `r1042`, slot
`r1213`); `r14` is the register the tail store writes. -/
theorem drawVerify_token_joins_ptx (memG memP memS4 memS8 : Memory) (a : Bank)
    (g slot : Nat) (hg : g < numGroups) (hslot : slot < numSlots) :
    (a 463 = g → a 572 = slot →
      ∃ b, evalWin memG memP memS4 memS8 (window drawVerify.program 534 2) a [] =
          some (b, [], none) ∧ b 14 = g + numGroups * slot) ∧
    (a 1042 = g → a 1213 = slot →
      ∃ b, evalWin memG memP memS4 memS8 (window drawVerify.program 1373 2) a [] =
          some (b, [], none) ∧ b 14 = g + numGroups * slot) := by
  have hw1 : window drawVerify.program 534 2 =
      [ (none, .alu (.shl 32) 589 [.reg 572, .imm 11]),
        (none, .alu (.add 32) 14 [.reg 589, .reg 463]) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 534 2 (by decide)]; rfl
  have hw2 : window drawVerify.program 1373 2 =
      [ (none, .alu (.shl 32) 1449 [.reg 1213, .imm 11]),
        (none, .alu (.add 32) 14 [.reg 1449, .reg 1042]) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 1373 2 (by decide)]; rfl
  refine ⟨fun h463 h572 => ?_, fun h1042 h1213 => ?_⟩
  · rw [hw1]
    obtain ⟨b, hb, h14, _⟩ :=
      tokenJoin_eval (rt := 589) (rd := 14) memG memP memS4 memS8 a hg hslot h572 h463 (by decide)
    exact ⟨b, hb, h14⟩
  · rw [hw2]
    obtain ⟨b, hb, h14, _⟩ :=
      tokenJoin_eval (rt := 1449) (rd := 14) memG memP memS4 memS8 a hg hslot h1213 h1042 (by decide)
    exact ⟨b, hb, h14⟩

/-- **`drawVerify` Accepted-Candidate Store (`PC 912..914`)**: with the draw `s` in `r872`, the
scaled target mass `px` in `r1015` and the draft candidate in `r792`, the accept branch copies the
candidate into `r14`, the register the tail store writes, and branches to the tail at `PC 1375`
exactly when `s < px`. -/
theorem drawVerify_accept_copy_ptx (memG memP memS4 memS8 : Memory) (a : Bank)
    (s px x : Nat) (hs : s < 2 ^ 64) (hpx : px < 2 ^ 64)
    (ha872 : a 872 = s) (ha1015 : a 1015 = px) (ha792 : a 792 = x) :
    ∃ b, evalWin memG memP memS4 memS8 (window drawVerify.program 912 3) a [] =
        some (b, [], some (1375, if s < px then 1 else 0)) ∧
      b 14 = x := by
  have hw : window drawVerify.program 912 3 =
      [ (none, .alu (.setp .lt 64 false) 1017 [.reg 872, .reg 1015]),
        (none, .alu .mov 14 [.reg 792]),
        (some (1017, true), .bra 1375) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 912 3 (by decide)]; rfl
  have hlt : alu (.setp .lt 64 false) [s, px] = if s < px then 1 else 0 :=
    cmp_lt64_unsigned hs hpx
  rw [hw]
  rw [evalWin_alu (xs := [s, px]) (by simp [readArg, ha872, ha1015]) rfl rfl]
  rw [show (AluOp.setp .lt 64 false).apply [s, px] = (if s < px then 1 else 0) from hlt]
  rw [evalWin_alu (xs := [x]) (by simp [readArg, put, ha792]) rfl rfl]
  rw [evalWin_condBra_some (by simp [put]; rfl)]
  exact ⟨_, rfl, by simp [put]⟩

/-- **Ordinary Selected-Cell Token Join**: every draw `r < Z` selects a cell `(i, j)` of
`place 2048 128 w` whose token `i + 2048 * j` is the in-vocabulary, positive-weight token of
`sel r`, and the `drawSample` join at `PC 512..513` writes exactly that token into `r9`. -/
theorem splitV_ordinary_token_join {n : Nat} (hn : n ≤ vocabSize) (w : Fin n → Nat) :
    let gs := place numGroups numSlots w
    let Z := Sampling.Layout.total gs
    let sel := fun r => Sampling.TwoLevel.token numGroups (execute cuda cuda gs r)
    ∀ r < Z, ∃ (i j : Nat) (id : Fin n),
      execute cuda cuda gs r = some (i, j) ∧
      i < numGroups ∧ j < numSlots ∧ id.val = i + numGroups * j ∧
      sel r = some id.val ∧ id.val < vocabSize ∧ 0 < w id ∧
      ∀ (memG memP memS4 memS8 : Memory) (ra : Bank), ra 450 = i → ra 550 = j →
        ∃ rb, evalWin memG memP memS4 memS8 (window drawSample.program 512 2) ra [] =
            some (rb, [], none) ∧
          rb 9 = id.val := by
  intro gs Z sel r hr
  have hr' : r < (gs.map List.sum).sum := hr
  have hboth := (both_refine gs r 7 hr' (enough_rounds numGroups numSlots 7 w (by decide))).1
  obtain ⟨i, j, g, wCell, hdraw, hg, hwCell, hwPos⟩ := Sampling.FixedSelection.supported hr'
  have hi : i < numGroups := by
    have := (List.getElem?_eq_some_iff.mp hg).1
    have hlen : gs.length = numGroups := place_length numGroups numSlots w
    omega
  have hj : j < numSlots := by
    have := (List.getElem?_eq_some_iff.mp hwCell).1
    have hgl : g.length = numSlots := place_slot_length numGroups numSlots w g
      (List.mem_of_getElem? hg)
    omega
  have hw_eq : wCell = raw w (i + numGroups * j) := by
    simp only [gs, place, List.getElem?_ofFn, hi, ↓reduceDIte, Option.some.injEq] at hg
    subst hg
    simp only [List.getElem?_ofFn, hj, ↓reduceDIte, Option.some.injEq] at hwCell
    exact hwCell.symm
  have hid_lt : i + numGroups * j < n := by
    by_contra hge
    have hzero : raw w (i + numGroups * j) = 0 := by simp [raw, hge]
    omega
  have hraw_eq : raw w (i + numGroups * j) = w ⟨i + numGroups * j, hid_lt⟩ := by
    simp [raw, hid_lt]
  refine ⟨i, j, ⟨i + numGroups * j, hid_lt⟩, by rw [hboth, hdraw], hi, hj, rfl,
    by dsimp [sel]; rw [hboth, hdraw]; rfl, by dsimp only; omega, by omega,
    fun memG memP memS4 memS8 ra h450 h550 => ?_⟩
  obtain ⟨rb, hrb, h9, _⟩ := drawSample_token_join_ptx memG memP memS4 memS8 ra i j hi hj h450 h550
  exact ⟨rb, hrb, h9⟩

/-- **`drawVerify` Tail Store (`PC 1376..1389`)**:
- For `tid ≠ 0`: branches to `PC 1390` (`exit`) with ZERO global writes.
- For `tid = 0`: reloads `row_offset` from param `3145728`, computes exact 64-bit
  `globalRow = rowOffset + localRow`, writes 4-byte `token` (`r14`) to `idsPtr + globalRow * 4`,
  and writes 1-byte `(ok ? 1 : 0)` (`r38`) to `acceptedPtr + globalRow`. -/
theorem drawVerify_tail_store_ptx (memG memP memS4 memS8 : Memory) (a : Bank)
    (idsPtr accPtr rowOffset localRow tid tok okFlag : Nat)
    (hroff : rowOffset < 2 ^ 31) (hlr : localRow < rowTileLimit) (htid : tid < 256)
    (hids : idsPtr + (rowOffset + localRow) * 4 < 2 ^ 64)
    (hacc : accPtr + (rowOffset + localRow) < 2 ^ 64)
    (hmem_p : memP 3145728 = rowOffset)
    (ha0 : a 0 = localRow) (ha1 : a 1 = tid)
    (ha11 : a 11 = idsPtr) (ha12 : a 12 = accPtr)
    (ha14 : a 14 = tok) (ha38 : a 38 = okFlag) :
    (∃ b, evalWin memG memP memS4 memS8 (window drawVerify.program 1376 3) a [] =
      some (b, [], some (1390, if tid = 0 then 0 else 1))) ∧
    (∃ b, evalWin memG memP memS4 memS8 (window drawVerify.program 1379 11) a [] =
      some (b,
        [ (.global, 4, idsPtr + (rowOffset + localRow) * 4, [tok]),
          (.global, 1, accPtr + (rowOffset + localRow), [if okFlag = 0 then 0 else 1]) ],
        none)) := by
  have hw1 : window drawVerify.program 1376 3 =
      [ (none, .alu .mov 1450 [.reg 1]),
        (none, .alu (.setp .ne 32 false) 1451 [.reg 1450, .imm 0]),
        (some (1451, true), .bra 1390) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 1376 3 (by decide)]; rfl
  have hw2 : window drawVerify.program 1379 11 =
      [ (none, .ld .weak (.sp .param) 4 [1452] (.imm 3145728)),
        (none, .alu (.cvt 64 32 true) 1453 [.reg 1452]),
        (none, .alu .mov 1454 [.reg 0]),
        (none, .alu (.cvt 64 32 false) 1455 [.reg 1454]),
        (none, .alu (.add 64) 1456 [.reg 1453, .reg 1455]),
        (none, .alu (.shl 64) 1457 [.reg 1456, .imm 2]),
        (none, .alu (.add 64) 1458 [.reg 11, .reg 1457]),
        (none, .st .weak (.sp .global) 4 (.disp 1458 64 0) [.reg 14]),
        (none, .alu .selp 1459 [.imm 1, .imm 0, .reg 38]),
        (none, .alu (.add 64) 1460 [.reg 12, .reg 1456]),
        (none, .st .weak (.sp .global) 1 (.disp 1460 64 0) [.reg 1459]) ] := by
    rw [window_of_body drawVerify.line drawVerify.body 1379 11 (by decide)]; rfl
  constructor
  · rw [hw1]
    have hne : alu (.setp .ne 32 false) [tid, 0] = if tid = 0 then 0 else 1 := by
      change (if Cmp.on .ne 32 false tid 0 then 1 else 0) = _
      unfold Cmp.on Cmp.test
      simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt (show tid < 2 ^ 32 by omega),
        Nat.zero_mod]
      by_cases h0 : tid = 0
      · simp [h0]
      · have : ((tid : Int) == ((0 : Nat) : Int)) = false := beq_false_of_ne (by omega)
        simp only [bne, this, Bool.not_false, ite_true, h0, ite_false]
    rw [evalWin_alu (xs := [tid]) (by simp [readArg, ha1]) rfl rfl]
    rw [evalWin_alu (xs := [tid, 0]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.setp .ne 32 false).apply [tid, 0] = (if tid = 0 then 0 else 1) from hne]
    rw [evalWin_condBra_some (by simp [put]; rfl)]
    exact ⟨_, rfl⟩
  · rw [hw2]
    have hg := global_row_int64_exact rowOffset localRow hroff hlr
    have hshl : alu (.shl 64) [rowOffset + localRow, 2] = (rowOffset + localRow) * 4 :=
      shl64_exact (by decide) (by omega)
    have haddI : alu (.add 64) [idsPtr, (rowOffset + localRow) * 4] =
        idsPtr + (rowOffset + localRow) * 4 := add_lt (by omega)
    have haddA : alu (.add 64) [accPtr, rowOffset + localRow] =
        accPtr + (rowOffset + localRow) := add_lt (by omega)
    have hdI : ofInt 64 (((idsPtr + (rowOffset + localRow) * 4 : Nat) : Int) + 0) =
        idsPtr + (rowOffset + localRow) * 4 := by rw [add_zero]; exact ofInt64_of_lt (by omega)
    have hdA : ofInt 64 (((accPtr + (rowOffset + localRow) : Nat) : Int) + 0) =
        accPtr + (rowOffset + localRow) := by rw [add_zero]; exact ofInt64_of_lt (by omega)
    rw [evalWin_ld_param]
    simp only [hmem_p, Nat.mod_eq_of_lt (show rowOffset < 2 ^ 32 by omega)]
    rw [evalWin_alu (xs := [rowOffset]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.cvt 64 32 true).apply [rowOffset] = rowOffset from hg.1]
    rw [evalWin_alu (xs := [localRow]) (by simp [readArg, put, ha0]) rfl rfl]
    rw [evalWin_alu (xs := [localRow]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.cvt 64 32 false).apply [localRow] = localRow from hg.2.1]
    rw [evalWin_alu (xs := [rowOffset, localRow]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.add 64).apply [rowOffset, localRow] = rowOffset + localRow from hg.2.2.1]
    rw [evalWin_alu (xs := [rowOffset + localRow, 2]) (by simp [readArg, put]) rfl rfl]
    rw [show (AluOp.shl 64).apply [rowOffset + localRow, 2] = (rowOffset + localRow) * 4 from hshl]
    rw [evalWin_alu (xs := [idsPtr, (rowOffset + localRow) * 4])
      (by simp [readArg, put, ha11]) rfl rfl]
    rw [show (AluOp.add 64).apply [idsPtr, (rowOffset + localRow) * 4] =
        idsPtr + (rowOffset + localRow) * 4 from haddI]
    rw [evalWin_st_global (vs := [tok]) (by simp [readArg, put, ha14])]
    simp only [put_self, hdI, List.nil_append]
    rw [evalWin_alu (xs := [1, 0, okFlag]) (by simp [readArg, put, ha38]) rfl rfl]
    rw [show AluOp.selp.apply [1, 0, okFlag] = if okFlag = 0 then 0 else 1 from rfl]
    rw [evalWin_alu (xs := [accPtr, rowOffset + localRow]) (by simp [readArg, put, ha12]) rfl rfl]
    rw [show (AluOp.add 64).apply [accPtr, rowOffset + localRow] =
        accPtr + (rowOffset + localRow) from haddA]
    rw [evalWin_st_global (vs := [if okFlag = 0 then 0 else 1]) (by simp [readArg, put])]
    simp only [put_self, hdA, List.cons_append, List.nil_append]
    exact ⟨_, rfl⟩

/-- **Concrete Machine-Checked Non-Vacuity Witness for `SplitVDrawVerify`**:
Instantiates NVCC's `or.b64` address trick, 16-byte align-up, narrow & wide Philox cutoff
disjointness, and a concrete 2-token `twoLevelPath` (`pW(0) = 1, pW(2048) = 2`, `qW(0) = 3`)
satisfying `Sampling.Marginal.valid` and `target_marginal`. -/
theorem splitV_draw_verify_nonvacuous :
    alu (.or 64) [7 * 20480, 19 * 8] = 7 * 20480 + 19 * 8 ∧
    alu (.and 64) [alu (.add 64) [4096, 8192 + 15], 18446744073709551600] = 4096 + 8192 ∧
    3 * 17 ≠ 3 * 17 + 2 ∧
    cutoff (2 ^ 32 - 1) 1000 = 4294967000 ∧
    (let pW : Nat → Nat := fun i => if i = 0 then 1 else if i = 2048 then 2 else 0
     let qW : Nat → Nat := fun i => if i = 0 then 3 else 0
     valid (fun x => 3 * pW x) (fun x => 3 * qW x) (-heightCap) (heightCap + 1)
       (twoLevelPath pW qW) 0 0) := by
  refine ⟨or64_row_tid_eq_add (by unfold rowTileLimit; decide) (by decide),
    align16_exact (by decide) (by decide) (by decide),
    seq_separate 17 17,
    by unfold cutoff; decide, ?_⟩
  dsimp only
  let pW : Nat → Nat := fun i => if i = 0 then 1 else if i = 2048 then 2 else 0
  let qW : Nat → Nat := fun i => if i = 0 then 3 else 0
  have hZp : ∑ i ∈ Finset.range vocabSize, pW i = 3 := by
    have h1 : ∀ i ∈ Finset.range vocabSize, pW i = (if i = 0 then 1 else 0) + (if i = 2048 then 2 else 0) := by
      intro i _; dsimp [pW]; split_ifs <;> omega
    rw [Finset.sum_congr rfl h1, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.sum_ite_eq',
      ite_eq_left (Finset.mem_range.mpr (by unfold vocabSize; decide)),
      ite_eq_left (Finset.mem_range.mpr (by unfold vocabSize; decide))]
  have hZq : ∑ i ∈ Finset.range vocabSize, qW i = 3 := by
    dsimp [qW]
    rw [Finset.sum_ite_eq', ite_eq_left (Finset.mem_range.mpr (by unfold vocabSize; decide))]
  have haux := twoLevelPath_valid_aux pW qW 3 3
    (fun i hi => by dsimp [pW]; unfold vocabSize at hi; split_ifs <;> omega)
    (fun i hi => by dsimp [qW]; unfold vocabSize at hi; split_ifs <;> omega)
    hZp hZq (by decide) (by decide)
  exact valid_cast haux rfl rfl (by unfold twoLevelPath; rw [hZp, hZq]) rfl rfl

#print axioms or64_row_tid_eq_add
#print axioms align16_exact
#print axioms drawSample_prologue_mask_ptx
#print axioms drawVerify_prologue_mask_ptx
#print axioms sumAddrCode_exact
#print axioms sum10SplitsCode_exact
#print axioms drawSample_sumP_window_eq
#print axioms drawVerify_sumPQ_window_eq
#print axioms splitV_sumGroupTotals_eq_fullGroupTotal
#print axioms drawSample_zp_gate_ptx
#print axioms drawVerify_zp_active_gate_ptx
#print axioms drawSample_philox_narrow_ptx
#print axioms drawVerify_wide_philox_and_gates_ptx
#print axioms ordBisect_windows_eq
#print axioms ordBisectCode_step
#print axioms splitV_ordinary_selection_and_support
#print axioms outer_height_no_overflow
#print axioms inner_height_no_overflow
#print axioms drawVerify_outerHeightLoop_ptx
#print axioms signedBisect_windows_eq
#print axioms signedBisectCode_step
#print axioms splitV_verify_marginal_and_support
#print axioms drawSample_tail_store_ptx
#print axioms tokenJoin_eval
#print axioms drawSample_token_join_ptx
#print axioms drawVerify_token_joins_ptx
#print axioms drawVerify_accept_copy_ptx
#print axioms splitV_ordinary_token_join
#print axioms drawVerify_tail_store_ptx
#print axioms splitV_draw_verify_nonvacuous

end SplitV.DrawVerify
