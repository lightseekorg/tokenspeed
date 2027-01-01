import TritonCommon
import Sampling.IntegerBounds

/-!
# White-box Lachesis 4.37 proof for `draw_kernel` (`wide=False` and `wide=True`)

Certifies both canonical instantiations of `_draw.py::draw_kernel` compiled for
NVIDIA B300 (`sm_103a`) with `enable_fp_fusion=False`:
* `ptx_nofuse/draw_kernel_wide_false.ptx` (170 decoded instructions, 32-bit draw)
* `ptx_nofuse/draw_kernel_wide_true.ptx` (170 decoded instructions, 64-bit draw)

Bridges the exact decoded PTX cutoff arithmetic, Philox-4x32-10 retry loops,
stream separation (`3 * pos` vs `3 * pos + 2`), and zero-mass guards directly
to `Sampling.IntegerBounds`.
-/

namespace Triton.DrawPhilox
open Lachesis Lachesis.Front Triton Sampling.IntegerBounds

set_option maxHeartbeats 40000000
set_option maxRecDepth 100000

/-! ## Embedded PTX texts and elaboration-time Lachesis decode -/

def drawNarrow : String := include_str "../ptx_nofuse/draw_kernel_wide_false.ptx"
decode_kernel drawNarrow

def drawWide : String := include_str "../ptx_nofuse/draw_kernel_wide_true.ptx"
decode_kernel drawWide

/-! ## Certification, ABI, census, and pure-integer verification -/

theorem drawNarrow_certified : Certified drawNarrow drawNarrow.program :=
  ⟨drawNarrow.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem drawWide_certified : Certified drawWide drawWide.program :=
  ⟨drawWide.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem drawNarrow_census :
    census drawNarrow.program.body =
      { ld := 7, st := 1, alu := 158, unpack := 1, bra := 1, exit := 2, guarded := 2 } := by
  rw [drawNarrow.body]; rfl

theorem drawWide_census :
    census drawWide.program.body =
      { ld := 7, st := 1, alu := 157, bra := 3, exit := 2, guarded := 3 } := by
  rw [drawWide.body]; rfl

theorem drawNarrow_no_float : floatSites drawNarrow.program.body = [] := by
  rw [drawNarrow.body]; rfl

theorem drawWide_no_float : floatSites drawWide.program.body = [] := by
  rw [drawWide.body]; rfl

/-! ## Generic total ALU + unpack checker for Philox key schedule and 10-round body -/

def isTotalIntAlu : AluOp → Bool
  | .mov | .add _ | .sub _ | .mulLo _ | .madLo _ | .mulHi _ _ | .mulWide _ _
  | .and _ | .or _ | .xor _ | .shl _ | .shr _ _ | .min _ _ | .max _ _
  | .selp | .setp _ _ _ | .cvt _ _ _ | .not _ => true
  | _ => false

theorem isTotalIntAlu_unspec {o : AluOp} (h : isTotalIntAlu o = true) (xs : List Nat) :
    o.unspec xs = none := by
  cases o <;> simp [isTotalIntAlu] at h <;> simp [AluOp.unspec, AluOp.lanes]

def isSimpleSrc : Src Reg → Bool
  | .reg _ | .imm _ => true
  | _ => false

def isPureIntOp : Op → Bool
  | (none, .alu o _ srcs) =>
      isTotalIntAlu o && decide (srcs.length = o.arity) && srcs.all isSimpleSrc
  | (none, .unpack _ _ (.reg _)) => true
  | _ => false

private theorem mapM_readArg_simple {srcs : List (Src Reg)}
    (hs : srcs.all isSimpleSrc = true) (a : Bank) :
    ∃ xs, srcs.mapM (readArg a) = some xs ∧ xs.length = srcs.length := by
  induction srcs with
  | nil => exact ⟨[], rfl, rfl⟩
  | cons s rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hs
    obtain ⟨xs, hxs, hlen⟩ := ih hs.2
    cases s with
    | reg r => exact ⟨a r :: xs, by simp [readArg, hxs], by simp [hlen]⟩
    | imm n => exact ⟨n :: xs, by simp [readArg, hxs], by simp [hlen]⟩
    | shared _ | disp _ _ _ => simp [isSimpleSrc] at hs

/-- Every span consisting solely of total integer ALU and `unpack` ops
executes deterministically to completion in `project` without branches or UB. -/
theorem pureInt_project {code : List Op} (hcode : code.all isPureIntOp = true)
    (mem : Memory) (a : Bank) :
    ∃ b, project mem code a = some (b, none) := by
  induction code generalizing a with
  | nil => exact ⟨a, rfl⟩
  | cons op rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hcode
    obtain ⟨hop, hrest⟩ := hcode
    rcases op with ⟨g, inst⟩
    cases g with
    | some _ => simp [isPureIntOp] at hop
    | none =>
      cases inst with
      | alu o d srcs =>
        simp only [isPureIntOp, Bool.and_eq_true, decide_eq_true_eq] at hop
        obtain ⟨⟨htot, harity⟩, hsrcs⟩ := hop
        obtain ⟨xs, hxs, hlen⟩ := mapM_readArg_simple hsrcs a
        have hunspec := isTotalIntAlu_unspec htot xs
        obtain ⟨b, hb⟩ := ih hrest (put a d (o.apply xs))
        rw [project_alu hxs (hlen.trans harity) hunspec]
        exact ⟨b, hb⟩
      | unpack w ds src =>
        cases src with
        | reg r =>
          obtain ⟨b, hb⟩ := ih hrest (unpackInto a w (a r) ds.zipIdx)
          exact ⟨b, hb⟩
        | imm _ | shared _ | disp _ _ _ => simp [isPureIntOp] at hop
      | _ => simp [isPureIntOp] at hop

theorem drawNarrow_keySchedule_pure :
    (window drawNarrow.program 21 28).all isPureIntOp = true := by
  rw [window_of_body drawNarrow.line drawNarrow.body _ _ (by decide)]; rfl

theorem drawNarrow_philoxBody_pure :
    (window drawNarrow.program 49 100).all isPureIntOp = true := by
  rw [window_of_body drawNarrow.line drawNarrow.body _ _ (by decide)]; rfl

theorem drawWide_keySchedule_pure :
    (window drawWide.program 20 27).all isPureIntOp = true := by
  rw [window_of_body drawWide.line drawWide.body _ _ (by decide)]; rfl

theorem drawWide_philoxBody_pure :
    (window drawWide.program 47 94).all isPureIntOp = true := by
  rw [window_of_body drawWide.line drawWide.body _ _ (by decide)]; rfl

theorem drawNarrow_philox_total (mem : Memory) (a : Bank) :
    (∃ b, project mem (window drawNarrow.program 21 28) a = some (b, none)) ∧
    (∃ b, project mem (window drawNarrow.program 49 100) a = some (b, none)) :=
  ⟨pureInt_project drawNarrow_keySchedule_pure mem a,
   pureInt_project drawNarrow_philoxBody_pure mem a⟩

theorem drawWide_philox_total (mem : Memory) (a : Bank) :
    (∃ b, project mem (window drawWide.program 20 27) a = some (b, none)) ∧
    (∃ b, project mem (window drawWide.program 47 94) a = some (b, none)) :=
  ⟨pureInt_project drawWide_keySchedule_pure mem a,
   pureInt_project drawWide_philoxBody_pure mem a⟩

/-! ## Stream separation: narrow `3 * pos` vs wide `3 * pos + 2` -/

def narrowSeqCode : List Op :=
  [(none, .alu (.mulLo 64) 13 [.reg 12, .imm 3])]

def wideSeqCode : List Op :=
  [(none, .alu (.madLo 64) 13 [.reg 12, .imm 3, .imm 2])]

theorem narrowSeq_pinned : window drawNarrow.program 13 1 = narrowSeqCode := by
  rw [window_of_body drawNarrow.line drawNarrow.body _ _ (by decide)]; rfl

theorem wideSeq_pinned : window drawWide.program 13 1 = wideSeqCode := by
  rw [window_of_body drawWide.line drawWide.body _ _ (by decide)]; rfl

theorem narrowSeq_eval (mem : Memory) (a : Bank) {pos : Nat} (h : 3 * pos < 2 ^ 64) :
    result (window drawNarrow.program 13 1) mem (put a 12 pos) 13 = some (3 * pos) := by
  rw [narrowSeq_pinned]
  have hp : project mem narrowSeqCode (put a 12 pos) =
      some (put (put a 12 pos) 13 ((pos * 3) % 2 ^ 64), none) := rfl
  rw [result_of_project hp, put_self, Nat.mul_comm, Nat.mod_eq_of_lt h]

theorem wideSeq_eval (mem : Memory) (a : Bank) {pos : Nat} (h : 3 * pos + 2 < 2 ^ 64) :
    result (window drawWide.program 13 1) mem (put a 12 pos) 13 = some (3 * pos + 2) := by
  rw [wideSeq_pinned]
  have hp : project mem wideSeqCode (put a 12 pos) =
      some (put (put a 12 pos) 13 ((pos * 3 + 2) % 2 ^ 64), none) := rfl
  rw [result_of_project hp, put_self, Nat.mul_comm, Nat.mod_eq_of_lt h]

/-- PTX-to-theory stream separation: `draw_kernel(wide=False)` and
`draw_kernel(wide=True)` write disjoint Philox sequence counters for all
positions in range, directly discharging `Sampling.IntegerBounds.seq_separate`. -/
theorem stream_disjoint (mem : Memory) (a₁ a₂ : Bank) {p₁ p₂ : Nat}
    (h₁ : 3 * p₁ < 2 ^ 64) (h₂ : 3 * p₂ + 2 < 2 ^ 64) :
    result (window drawNarrow.program 13 1) mem (put a₁ 12 p₁) 13 ≠
      result (window drawWide.program 13 1) mem (put a₂ 12 p₂) 13 := by
  rw [narrowSeq_eval mem a₁ h₁, wideSeq_eval mem a₂ h₂]
  intro heq
  exact seq_separate p₁ p₂ (Option.some.inj heq)

/-! ## Exact cutoff windows and `Sampling.IntegerBounds.cutoff` equality -/

private theorem max64_pos {m : Nat} (hpos : 0 < m) (hlt : m < 2 ^ 63) :
    AluOp.apply (.max 64 true) [m, 1] = m := by
  simp only [AluOp.apply, Cmp.on, Cmp.test, ite_true,
    toInt64_of_lt hlt, toInt64_of_lt (show 1 < 2 ^ 63 by decide)]
  have hnot : ¬ ((m : Int) < ((1 : Nat) : Int)) := by omega
  rw [decide_eq_false hnot]
  simp only [Bool.false_eq_true, ite_false]
  exact Nat.mod_eq_of_lt (by omega)

def narrowCutoffCode : List Op := [
  (none, .alu (.max 64 true) 16 [.reg 15, .imm 1]),
  (none, .alu (.cvt 32 64 false) 17 [.reg 16]),
  (none, .alu (.rem 32 false) 18 [.imm 4294967295, .reg 17]),
  (none, .alu (.not 32) 19 [.reg 18])
]

theorem narrowCutoff_pinned : window drawNarrow.program 17 4 = narrowCutoffCode := by
  rw [window_of_body drawNarrow.line drawNarrow.body _ _ (by decide)]; rfl

theorem narrowCutoff_eval (mem : Memory) (a : Bank) {m : Nat}
    (hpos : 0 < m) (hlt : m < 2 ^ 32) :
    ∃ b, project mem (window drawNarrow.program 17 4) (put a 15 m) = some (b, none) ∧
      b 17 = m ∧
      b 19 = Sampling.IntegerBounds.cutoff (2 ^ 32 - 1) m := by
  rw [narrowCutoff_pinned]
  have hm63 : m < 2 ^ 63 := by omega
  have hmax : AluOp.apply (.max 64 true) [m, 1] = m := max64_pos hpos hm63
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
  unfold narrowCutoffCode
  rw [project_alu (xs := [m, 1]) (by simp [readArg, put]) rfl rfl, hmax]
  rw [project_alu (xs := [m]) (by simp [readArg, put]) rfl rfl, hcvt]
  rw [project_alu (xs := [4294967295, m]) (by simp [readArg, put]) rfl (rem_unspec_none hne), hrem]
  rw [project_alu (xs := [(2 ^ 32 - 1) % m]) (by simp [readArg, put]) rfl rfl, hnot]
  rw [project_nil]
  exact ⟨_, rfl, by simp [put], by simp [put]⟩

def wideCutoffCode : List Op := [
  (none, .alu (.max 64 true) 16 [.reg 15, .imm 1]),
  (none, .alu (.rem 64 false) 17 [.imm 18446744073709551615, .reg 16]),
  (none, .alu (.not 64) 18 [.reg 17])
]

theorem wideCutoff_pinned : window drawWide.program 17 3 = wideCutoffCode := by
  rw [window_of_body drawWide.line drawWide.body _ _ (by decide)]; rfl

theorem wideCutoff_eval (mem : Memory) (a : Bank) {m : Nat}
    (hpos : 0 < m) (hlt : m < 2 ^ 63) :
    ∃ b, project mem (window drawWide.program 17 3) (put a 15 m) = some (b, none) ∧
      b 16 = m ∧
      b 18 = Sampling.IntegerBounds.cutoff (2 ^ 64 - 1) m := by
  rw [wideCutoff_pinned]
  have hm64 : m < 2 ^ 64 := by omega
  have hmax : AluOp.apply (.max 64 true) [m, 1] = m := max64_pos hpos hlt
  have hne : m % 2 ^ 64 ≠ 0 := by rw [Nat.mod_eq_of_lt hm64]; omega
  have hrem : AluOp.apply (.rem 64 false) [18446744073709551615, m] = (2 ^ 64 - 1) % m :=
    rem64 (by decide) hm64
  have hrem_lt : (2 ^ 64 - 1) % m < 2 ^ 64 := lt_trans (Nat.mod_lt _ hpos) hm64
  have hnot : AluOp.apply (.not 64) [(2 ^ 64 - 1) % m] =
      Sampling.IntegerBounds.cutoff (2 ^ 64 - 1) m := by
    rw [Sampling.IntegerBounds.cutoff_eq_sub_mod]
    exact not64 hrem_lt
  unfold wideCutoffCode
  rw [project_alu (xs := [m, 1]) (by simp [readArg, put]) rfl rfl, hmax]
  rw [project_alu (xs := [18446744073709551615, m]) (by simp [readArg, put]) rfl (rem_unspec_none hne), hrem]
  rw [project_alu (xs := [(2 ^ 64 - 1) % m]) (by simp [readArg, put]) rfl rfl, hnot]
  rw [project_nil]
  exact ⟨_, rfl, by simp [put], by simp [put]⟩

/-! ## Word selection and rejection retry back-edges -/

def pick4 (w0 w1 w2 w3 attempt : Nat) : Nat :=
  match attempt % 4 with
  | 0 => w0
  | 1 => w1
  | 2 => w2
  | _ => w3

def narrowLatchCode : List Op := [
  (none, .alu (.and 64) 149 [.reg 48, .imm 3]),
  (none, .alu (.setp .eq 64 false) 150 [.reg 149, .imm 0]),
  (none, .alu (.setp .eq 64 false) 151 [.reg 149, .imm 1]),
  (none, .alu (.setp .eq 64 false) 152 [.reg 149, .imm 2]),
  (none, .alu .selp 153 [.reg 147, .reg 148, .reg 152]),
  (none, .alu .selp 154 [.reg 143, .reg 153, .reg 151]),
  (none, .alu .selp 155 [.reg 142, .reg 154, .reg 150]),
  (none, .alu (.add 64) 48 [.reg 48, .imm 1]),
  (none, .alu (.setp .ge 32 false) 156 [.reg 155, .reg 19]),
  (some (156, true), .bra 49)
]

theorem narrowLatch_pinned : window drawNarrow.program 149 10 = narrowLatchCode := by
  rw [window_of_body drawNarrow.line drawNarrow.body _ _ (by decide)]; rfl

private theorem and3_eq_mod4 (x : Nat) : AluOp.apply (.and 64) [x, 3] = x % 4 := by
  change (x &&& 3) % 2 ^ 64 = x % 4
  have e : (3 : Nat) = 2 ^ 2 - 1 := by decide
  rw [e, Nat.and_two_pow_sub_one_eq_mod]
  exact Nat.mod_eq_of_lt (lt_of_lt_of_le (Nat.mod_lt _ (by decide)) (by decide))

private theorem eq64_small {x y : Nat} (hx : x < 4) (hy : y < 4) :
    AluOp.apply (.setp .eq 64 false) [x, y] = if x = y then 1 else 0 := by
  simp only [AluOp.apply, Cmp.on, Cmp.test, Bool.false_eq_true, ite_false,
    Nat.mod_eq_of_lt (show x < 2 ^ 64 by omega),
    Nat.mod_eq_of_lt (show y < 2 ^ 64 by omega), beq_iff_eq, Nat.cast_inj]

theorem narrowLatch_eval (mem : Memory) (a : Bank)
    (hw0 : a 142 < 2 ^ 32) (hw1 : a 143 < 2 ^ 32)
    (hw2 : a 147 < 2 ^ 32) (hw3 : a 148 < 2 ^ 32)
    (hcut : a 19 < 2 ^ 32) :
    ∃ b, project mem (window drawNarrow.program 149 10) a =
        some (b, some (49, if a 19 ≤ pick4 (a 142) (a 143) (a 147) (a 148) (a 48) then 1 else 0)) ∧
      b 155 = pick4 (a 142) (a 143) (a 147) (a 148) (a 48) ∧
      b 48 = (a 48 + 1) % 2 ^ 64 ∧
      b 19 = a 19 ∧ b 17 = a 17 ∧ b 15 = a 15 := by
  rw [narrowLatch_pinned]
  have hm4 : a 48 % 4 < 4 := Nat.mod_lt _ (by decide)
  have hsel :
      AluOp.apply .selp [a 142,
        AluOp.apply .selp [a 143,
          AluOp.apply .selp [a 147, a 148, if a 48 % 4 = 2 then 1 else 0],
          if a 48 % 4 = 1 then 1 else 0],
        if a 48 % 4 = 0 then 1 else 0] =
      pick4 (a 142) (a 143) (a 147) (a 148) (a 48) := by
    unfold pick4
    rcases (show a 48 % 4 = 0 ∨ a 48 % 4 = 1 ∨ a 48 % 4 = 2 ∨ a 48 % 4 = 3 by omega) with
      h | h | h | h <;> simp [h, AluOp.apply]
  have hdraw_lt : pick4 (a 142) (a 143) (a 147) (a 148) (a 48) < 2 ^ 32 := by
    unfold pick4
    rcases (show a 48 % 4 = 0 ∨ a 48 % 4 = 1 ∨ a 48 % 4 = 2 ∨ a 48 % 4 = 3 by omega) with
      h | h | h | h <;> simp only [h] <;> omega
  have hge := setp_ge32 hdraw_lt hcut
  dsimp only [alu] at hge
  unfold narrowLatchCode
  rw [project_alu (xs := [a 48, 3]) (by simp [readArg]) rfl rfl, and3_eq_mod4]
  rw [project_alu (xs := [a 48 % 4, 0]) (by simp [readArg, put]) rfl rfl,
    eq64_small hm4 (by decide)]
  rw [project_alu (xs := [a 48 % 4, 1]) (by simp [readArg, put]) rfl rfl,
    eq64_small hm4 (by decide)]
  rw [project_alu (xs := [a 48 % 4, 2]) (by simp [readArg, put]) rfl rfl,
    eq64_small hm4 (by decide)]
  rw [project_alu (xs := [a 147, a 148, if a 48 % 4 = 2 then 1 else 0]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [a 143, AluOp.apply .selp [a 147, a 148, if a 48 % 4 = 2 then 1 else 0],
    if a 48 % 4 = 1 then 1 else 0]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [a 142, AluOp.apply .selp [a 143,
    AluOp.apply .selp [a 147, a 148, if a 48 % 4 = 2 then 1 else 0],
    if a 48 % 4 = 1 then 1 else 0], if a 48 % 4 = 0 then 1 else 0]) (by simp [readArg, put]) rfl rfl, hsel]
  rw [project_alu (xs := [a 48, 1]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [pick4 (a 142) (a 143) (a 147) (a 148) (a 48), a 19])
    (by simp [readArg, put]) rfl rfl, hge]
  rw [project_bra, put_self]
  exact ⟨_, rfl, by simp [put], by simp [put, AluOp.apply],
    by simp [put], by simp [put], by simp [put]⟩

def pack64 (hi lo : Nat) : Nat := (hi % 2 ^ 32) * 2 ^ 32 + lo % 2 ^ 32

def pick2 (hi0 lo0 hi1 lo1 attempt : Nat) : Nat :=
  if attempt % 2 = 0 then pack64 hi0 lo0 else pack64 hi1 lo1

def wideLatchCode : List Op := [
  (none, .alu (.and 64) 140 [.reg 45, .imm 1]),
  (none, .alu (.setp .ne 64 false) 141 [.reg 140, .imm 0]),
  (none, .alu .selp 142 [.reg 139, .reg 136, .reg 141]),
  (none, .alu .selp 143 [.reg 131, .reg 133, .reg 141]),
  (none, .alu (.shl 64) 144 [.reg 142, .imm 32]),
  (none, .alu (.and 64) 145 [.reg 143, .imm 4294967295]),
  (none, .alu (.or 64) 146 [.reg 144, .reg 145]),
  (none, .alu (.add 64) 45 [.reg 45, .imm 1]),
  (none, .alu (.setp .ge 64 false) 147 [.reg 146, .reg 18]),
  (some (147, true), .bra 47)
]

theorem wideLatch_pinned : window drawWide.program 141 10 = wideLatchCode := by
  rw [window_of_body drawWide.line drawWide.body _ _ (by decide)]; rfl

private theorem and1_eq_mod2 (x : Nat) : AluOp.apply (.and 64) [x, 1] = x % 2 := by
  change (x &&& 1) % 2 ^ 64 = x % 2
  have e : (1 : Nat) = 2 ^ 1 - 1 := by decide
  rw [e, Nat.and_two_pow_sub_one_eq_mod]
  exact Nat.mod_eq_of_lt (lt_of_lt_of_le (Nat.mod_lt _ (by decide)) (by decide))

private theorem ne64_bit {x : Nat} (hx : x < 2) :
    AluOp.apply (.setp .ne 64 false) [x, 0] = x := by
  rcases (show x = 0 ∨ x = 1 by omega) with rfl | rfl <;> decide

private theorem or_div_two (x y : Nat) : (x ||| y) / 2 = x / 2 ||| y / 2 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [← Nat.testBit_succ, Nat.testBit_or, Nat.testBit_or, Nat.testBit_succ, Nat.testBit_succ]

private theorem two_mul_or_mod_two (x y : Nat) : ((2 * x) ||| y) % 2 = y % 2 := by
  have hb : ((2 * x) ||| y).testBit 0 = y.testBit 0 := by
    rw [Nat.testBit_or, Nat.testBit_zero, show (2 * x) % 2 = 0 by omega]; simp
  rw [Nat.testBit_zero, Nat.testBit_zero] at hb
  by_cases h : y % 2 = 1
  · rw [decide_eq_true h] at hb
    exact (of_decide_eq_true hb).trans h.symm
  · have hy0 : y % 2 = 0 := by omega
    rw [decide_eq_false h] at hb
    have h0 : ¬ (((2 * x) ||| y) % 2 = 1) := of_decide_eq_false hb
    omega

private theorem mul_pow2_or_eq_add {a b k : Nat} (hb : b < 2 ^ k) :
    (a * 2 ^ k) ||| b = a * 2 ^ k + b := by
  induction k generalizing b with
  | zero =>
    have hb0 : b = 0 := by omega
    subst hb0; simp
  | succ k ih =>
    have h2 : a * 2 ^ (k + 1) = 2 * (a * 2 ^ k) := by rw [Nat.pow_succ]; ring
    rw [h2]
    have hdiv : ((2 * (a * 2 ^ k)) ||| b) / 2 = a * 2 ^ k + b / 2 := by
      rw [or_div_two, Nat.mul_div_right _ (by decide), ih (by rw [Nat.pow_succ] at hb; omega)]
    have hmod : ((2 * (a * 2 ^ k)) ||| b) % 2 = b % 2 := two_mul_or_mod_two _ _
    have hdm := Nat.div_add_mod ((2 * (a * 2 ^ k)) ||| b) 2
    rw [hdiv, hmod] at hdm
    omega

private theorem shl32_or_lo (hi lo : Nat) :
    AluOp.apply (.or 64)
      [AluOp.apply (.shl 64) [hi, 32], AluOp.apply (.and 64) [lo, 4294967295]] =
      pack64 hi lo := by
  have hshl : AluOp.apply (.shl 64) [hi, 32] = (hi % 2 ^ 32) * 2 ^ 32 := by
    change (hi <<< Nat.min (32 % 2 ^ 32) 64) % 2 ^ 64 = _
    have hm : Nat.min (32 % 2 ^ 32) 64 = 32 := by decide
    rw [hm, Nat.shiftLeft_eq]
    have hpow : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
    rw [hpow, Nat.mul_mod_mul_right]
  have hlo : AluOp.apply (.and 64) [lo, 4294967295] = lo % 2 ^ 32 := and_lo lo
  rw [hshl, hlo]
  change (((hi % 2 ^ 32) * 2 ^ 32) ||| (lo % 2 ^ 32)) % 2 ^ 64 = pack64 hi lo
  have hlt_hi : hi % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
  have hlt_lo : lo % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
  rw [mul_pow2_or_eq_add hlt_lo, Nat.mod_eq_of_lt (by omega)]
  rfl

private theorem pack64_lt (hi lo : Nat) : pack64 hi lo < 2 ^ 64 := by
  unfold pack64
  have h1 : hi % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
  have h2 : lo % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
  omega

theorem wideLatch_eval (mem : Memory) (a : Bank) (hcut : a 18 < 2 ^ 64) :
    ∃ b, project mem (window drawWide.program 141 10) a =
        some (b, some (47, if a 18 ≤ pick2 (a 136) (a 133) (a 139) (a 131) (a 45) then 1 else 0)) ∧
      b 146 = pick2 (a 136) (a 133) (a 139) (a 131) (a 45) ∧
      b 45 = (a 45 + 1) % 2 ^ 64 ∧
      b 18 = a 18 ∧ b 16 = a 16 ∧ b 15 = a 15 := by
  rw [wideLatch_pinned]
  have hm2 : a 45 % 2 < 2 := Nat.mod_lt _ (by decide)
  have hcomb :
      AluOp.apply (.or 64)
        [AluOp.apply (.shl 64) [AluOp.apply .selp [a 139, a 136, a 45 % 2], 32],
         AluOp.apply (.and 64) [AluOp.apply .selp [a 131, a 133, a 45 % 2], 4294967295]] =
      pick2 (a 136) (a 133) (a 139) (a 131) (a 45) := by
    rw [shl32_or_lo]
    unfold pick2
    rcases (show a 45 % 2 = 0 ∨ a 45 % 2 = 1 by omega) with h | h <;> simp [h, AluOp.apply]
  have hdraw_lt : pick2 (a 136) (a 133) (a 139) (a 131) (a 45) < 2 ^ 64 := by
    unfold pick2; split <;> exact pack64_lt _ _
  have hge := setp_ge64 hdraw_lt hcut
  dsimp only [alu] at hge
  unfold wideLatchCode
  rw [project_alu (xs := [a 45, 1]) (by simp [readArg]) rfl rfl, and1_eq_mod2]
  rw [project_alu (xs := [a 45 % 2, 0]) (by simp [readArg, put]) rfl rfl, ne64_bit hm2]
  rw [project_alu (xs := [a 139, a 136, a 45 % 2]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [a 131, a 133, a 45 % 2]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [AluOp.apply .selp [a 139, a 136, a 45 % 2], 32]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [AluOp.apply .selp [a 131, a 133, a 45 % 2], 4294967295]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [AluOp.apply (.shl 64) [AluOp.apply .selp [a 139, a 136, a 45 % 2], 32],
    AluOp.apply (.and 64) [AluOp.apply .selp [a 131, a 133, a 45 % 2], 4294967295]])
    (by simp [readArg, put]) rfl rfl, hcomb]
  rw [project_alu (xs := [a 45, 1]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [pick2 (a 136) (a 133) (a 139) (a 131) (a 45), a 18])
    (by simp [readArg, put]) rfl rfl, hge]
  rw [project_bra, put_self]
  exact ⟨_, rfl, by simp [put], by simp [put, AluOp.apply],
    by simp [put], by simp [put], by simp [put]⟩

/-! ## Post-loop modular reduction and zero-mass `-1` guard -/

def narrowEpilogueCode : List Op := [
  (none, .alu (.rem 32 false) 157 [.reg 155, .reg 17]),
  (none, .alu (.shl 64) 158 [.reg 6, .imm 3]),
  (none, .alu (.add 64) 159 [.reg 2, .reg 158]),
  (none, .alu (.setp .gt 64 true) 160 [.reg 15, .imm 0]),
  (none, .alu (.cvt 64 32 false) 161 [.reg 157]),
  (none, .alu .selp 162 [.reg 161, .imm 18446744073709551615, .reg 160]),
  (none, .alu .mov 163 [.reg 1]),
  (none, .alu (.setp .eq 32 false) 164 [.reg 163, .imm 0])
]

theorem narrowEpilogue_pinned : window drawNarrow.program 159 8 = narrowEpilogueCode := by
  rw [window_of_body drawNarrow.line drawNarrow.body _ _ (by decide)]; rfl

private theorem gt64_zero {m : Nat} (hm : m < 2 ^ 63) :
    AluOp.apply (.setp .gt 64 true) [m, 0] = if 0 < m then 1 else 0 := by
  simp only [AluOp.apply, Cmp.on, Cmp.test, ite_true,
    toInt64_of_lt hm, toInt64_of_lt (show 0 < 2 ^ 63 by decide)]
  by_cases h : 0 < m
  · rw [decide_eq_true (by omega)]; simp [h]
  · rw [decide_eq_false (by omega)]; simp [h]

theorem narrowEpilogue_pos (mem : Memory) (a : Bank) {draw m : Nat}
    (hdraw : draw < 2 ^ 32) (hpos : 0 < m) (hm : m < 2 ^ 32) :
    let a0 := put (put (put a 155 draw) 17 m) 15 m
    result (window drawNarrow.program 159 8) mem a0 162 = some (draw % m) := by
  rw [narrowEpilogue_pinned]
  have hne : m % 2 ^ 32 ≠ 0 := by rw [Nat.mod_eq_of_lt hm]; omega
  have hrem : AluOp.apply (.rem 32 false) [draw, m] = draw % m := rem32 hdraw hm
  have hgt : AluOp.apply (.setp .gt 64 true) [m, 0] = 1 := by
    rw [gt64_zero (by omega), ite_eq_left hpos]
  have hcvt : AluOp.apply (.cvt 64 32 false) [draw % m] = draw % m :=
    cvt_wide (lt_trans (Nat.mod_lt _ hpos) hm)
  have hproj : ∃ b, project mem narrowEpilogueCode (put (put (put a 155 draw) 17 m) 15 m) =
      some (b, none) ∧ b 162 = draw % m := by
    unfold narrowEpilogueCode
    rw [project_alu (xs := [draw, m]) (by simp [readArg, put]) rfl (rem_unspec_none hne), hrem]
    rw [project_alu (xs := [a 6, 3]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [a 2, AluOp.apply (.shl 64) [a 6, 3]]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [m, 0]) (by simp [readArg, put]) rfl rfl, hgt]
    rw [project_alu (xs := [draw % m]) (by simp [readArg, put]) rfl rfl, hcvt]
    rw [project_alu (xs := [draw % m, 18446744073709551615, 1]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [a 1]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [AluOp.apply .mov [a 1], 0]) (by simp [readArg, put]) rfl rfl]
    rw [project_nil]
    exact ⟨_, rfl, by simp [put, AluOp.apply]⟩
  obtain ⟨b, hp, hb⟩ := hproj
  dsimp only
  rw [result_of_project hp, hb]

theorem narrowEpilogue_zero (mem : Memory) (a : Bank) {draw : Nat} :
    let a0 := put (put (put a 155 draw) 17 1) 15 0
    result (window drawNarrow.program 159 8) mem a0 162 = some (2 ^ 64 - 1) := by
  rw [narrowEpilogue_pinned]
  have hne : (1 : Nat) % 2 ^ 32 ≠ 0 := by decide
  have hgt : AluOp.apply (.setp .gt 64 true) [0, 0] = 0 := by decide
  have hproj : ∃ b, project mem narrowEpilogueCode (put (put (put a 155 draw) 17 1) 15 0) =
      some (b, none) ∧ b 162 = 2 ^ 64 - 1 := by
    unfold narrowEpilogueCode
    rw [project_alu (xs := [draw, 1]) (by simp [readArg, put]) rfl (rem_unspec_none hne)]
    rw [project_alu (xs := [a 6, 3]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [a 2, AluOp.apply (.shl 64) [a 6, 3]]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [0, 0]) (by simp [readArg, put]) rfl rfl, hgt]
    rw [project_alu (xs := [AluOp.apply (.rem 32 false) [draw, 1]]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [AluOp.apply (.cvt 64 32 false) [AluOp.apply (.rem 32 false) [draw, 1]],
      18446744073709551615, 0]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [a 1]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [AluOp.apply .mov [a 1], 0]) (by simp [readArg, put]) rfl rfl]
    rw [project_nil]
    exact ⟨_, rfl, by simp [put, AluOp.apply]⟩
  obtain ⟨b, hp, hb⟩ := hproj
  dsimp only
  rw [result_of_project hp, hb]

def wideRemFullCode : List Op :=
  [(none, .alu (.rem 64 false) 151 [.reg 146, .reg 16])]

def wideRemFastCode : List Op := [
  (none, .alu (.cvt 32 64 false) 152 [.reg 16]),
  (none, .alu (.cvt 32 64 false) 153 [.reg 146]),
  (none, .alu (.rem 32 false) 154 [.reg 153, .reg 152]),
  (none, .alu (.cvt 64 32 false) 151 [.reg 154])
]

def wideEpilogueCode : List Op := [
  (none, .alu (.shl 64) 155 [.reg 6, .imm 3]),
  (none, .alu (.add 64) 156 [.reg 2, .reg 155]),
  (none, .alu (.setp .gt 64 true) 157 [.reg 15, .imm 0]),
  (none, .alu .selp 158 [.reg 151, .imm 18446744073709551615, .reg 157]),
  (none, .alu .mov 159 [.reg 1]),
  (none, .alu (.setp .eq 32 false) 160 [.reg 159, .imm 0])
]

theorem wideRemFull_pinned : window drawWide.program 155 1 = wideRemFullCode := by
  rw [window_of_body drawWide.line drawWide.body _ _ (by decide)]; rfl

theorem wideRemFast_pinned : window drawWide.program 157 4 = wideRemFastCode := by
  rw [window_of_body drawWide.line drawWide.body _ _ (by decide)]; rfl

theorem wideEpilogue_pinned : window drawWide.program 161 6 = wideEpilogueCode := by
  rw [window_of_body drawWide.line drawWide.body _ _ (by decide)]; rfl

theorem wideRemFull_eval (mem : Memory) (a : Bank) {draw m : Nat}
    (hdraw : draw < 2 ^ 64) (hpos : 0 < m) (hm : m < 2 ^ 64) :
    result (window drawWide.program 155 1) mem (put (put a 146 draw) 16 m) 151 =
      some (draw % m) := by
  rw [wideRemFull_pinned]
  have hne : m % 2 ^ 64 ≠ 0 := by rw [Nat.mod_eq_of_lt hm]; omega
  have hrem : AluOp.apply (.rem 64 false) [draw, m] = draw % m := rem64 hdraw hm
  have hp : project mem wideRemFullCode (put (put a 146 draw) 16 m) =
      some (put (put (put a 146 draw) 16 m) 151 (draw % m), none) := by
    unfold wideRemFullCode
    rw [project_alu (xs := [draw, m]) (by simp [readArg, put]) rfl (rem_unspec_none hne), hrem]
    rfl
  rw [result_of_project hp, put_self]

/-- When both `draw` and `m` fit in 32 bits, the fast-path `rem 32` branch
computes the exact same `draw % m` as the 64-bit path. -/
theorem wideRemFast_eval (mem : Memory) (a : Bank) {draw m : Nat}
    (hdraw : draw < 2 ^ 32) (hpos : 0 < m) (hm : m < 2 ^ 32) :
    result (window drawWide.program 157 4) mem (put (put a 146 draw) 16 m) 151 =
      some (draw % m) := by
  rw [wideRemFast_pinned]
  have hcm : AluOp.apply (.cvt 32 64 false) [m] = m := by
    change alu (.cvt 32 64 false) [m] = m
    rw [cvt_lo, Nat.mod_eq_of_lt hm]
  have hcd : AluOp.apply (.cvt 32 64 false) [draw] = draw := by
    change alu (.cvt 32 64 false) [draw] = draw
    rw [cvt_lo, Nat.mod_eq_of_lt hdraw]
  have hne : m % 2 ^ 32 ≠ 0 := by rw [Nat.mod_eq_of_lt hm]; omega
  have hrem : AluOp.apply (.rem 32 false) [draw, m] = draw % m := rem32 hdraw hm
  have hcw : AluOp.apply (.cvt 64 32 false) [draw % m] = draw % m :=
    cvt_wide (lt_trans (Nat.mod_lt _ hpos) hm)
  have hproj : ∃ b, project mem wideRemFastCode (put (put a 146 draw) 16 m) =
      some (b, none) ∧ b 151 = draw % m := by
    unfold wideRemFastCode
    rw [project_alu (xs := [m]) (by simp [readArg, put]) rfl rfl, hcm]
    rw [project_alu (xs := [draw]) (by simp [readArg, put]) rfl rfl, hcd]
    rw [project_alu (xs := [draw, m]) (by simp [readArg, put]) rfl (rem_unspec_none hne), hrem]
    rw [project_alu (xs := [draw % m]) (by simp [readArg, put]) rfl rfl, hcw]
    rw [project_nil]
    exact ⟨_, rfl, by simp [put]⟩
  obtain ⟨b, hp, hb⟩ := hproj
  rw [result_of_project hp, hb]

theorem wideEpilogue_eval (mem : Memory) (a : Bank) {r m : Nat} (hm : m < 2 ^ 63) :
    result (window drawWide.program 161 6) mem (put (put a 151 r) 15 m) 158 =
      some (if 0 < m then r else 2 ^ 64 - 1) := by
  rw [wideEpilogue_pinned]
  have hproj : ∃ b, project mem wideEpilogueCode (put (put a 151 r) 15 m) =
      some (b, none) ∧ b 158 = if 0 < m then r else 2 ^ 64 - 1 := by
    unfold wideEpilogueCode
    rw [project_alu (xs := [a 6, 3]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [a 2, AluOp.apply (.shl 64) [a 6, 3]]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [m, 0]) (by simp [readArg, put]) rfl rfl, gt64_zero hm]
    rw [project_alu (xs := [r, 18446744073709551615, if 0 < m then 1 else 0])
      (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [a 1]) (by simp [readArg, put]) rfl rfl]
    rw [project_alu (xs := [AluOp.apply .mov [a 1], 0]) (by simp [readArg, put]) rfl rfl]
    rw [project_nil]
    refine ⟨_, rfl, ?_⟩
    simp only [put, AluOp.apply, ↓reduceIte, Nat.reduceEqDiff]
    by_cases h : 0 < m <;> simp [h]
  obtain ⟨b, hp, hb⟩ := hproj
  rw [result_of_project hp, hb]

/-! ## Direct bridges to `Sampling.IntegerBounds` uniformity and speculative mass bounds -/

/-- Exact zero-bias uniformity of `draw_kernel(wide=False)`: its PTX cutoff
register `r19` preserves every event probability under modular reduction. -/
theorem narrow_cutoff_uniform {n : Nat} (g : Nat → Option Nat)
    (mem : Memory) (a : Bank) {Z : Nat} (hpos : 0 < Z) (hZ : Z < 2 ^ 32)
    (s : Finset (Fin n)) :
    ∃ b, project mem (window drawNarrow.program 17 4) (put a 15 Z) = some (b, none) ∧
      0 < b 19 ∧ b 19 ≤ 2 ^ 32 - 1 ∧
      Sampling.EndToEnd.chance (fun x => g (x % Z)) (b 19) s =
        Sampling.EndToEnd.chance g Z s := by
  obtain ⟨b, hproj, _, hcut⟩ := narrowCutoff_eval mem a hpos hZ
  have hpc := positive_cut (2 ^ 32 - 1) Z hpos (by omega)
  have hch := chance_mod_cutoff g (2 ^ 32 - 1) Z hpos (by omega) s
  exact ⟨b, hproj, hcut ▸ hpc.1, hcut ▸ hpc.2, hcut ▸ hch⟩

/-- Exact zero-bias uniformity of `draw_kernel(wide=True)` across the full
speculative verification product range `Z_p * Z_q ≤ 9 * 10^18 < 2^63`. -/
theorem wide_cutoff_uniform {n : Nat} (g : Nat → Option Nat)
    (mem : Memory) (a : Bank) {Zp Zq : Nat}
    (hpos : 0 < Zp * Zq) (hp : Zp ≤ 3000000000) (hq : Zq ≤ 3000000000)
    (s : Finset (Fin n)) :
    ∃ b, project mem (window drawWide.program 17 3) (put a 15 (Zp * Zq)) = some (b, none) ∧
      0 < b 18 ∧ b 18 ≤ 2 ^ 64 - 1 ∧
      Sampling.EndToEnd.chance (fun x => g (x % (Zp * Zq))) (b 18) s =
        Sampling.EndToEnd.chance g (Zp * Zq) s := by
  have hprod : Zp * Zq ≤ 9000000000000000000 := products Zp Zq hp hq
  have hlt63 : Zp * Zq < 2 ^ 63 := by omega
  obtain ⟨b, hproj, _, hcut⟩ := wideCutoff_eval mem a hpos hlt63
  have hpc := positive_cut (2 ^ 64 - 1) (Zp * Zq) hpos (by omega)
  have hch := chance_mod_cutoff g (2 ^ 64 - 1) (Zp * Zq) hpos (by omega) s
  exact ⟨b, hproj, hcut ▸ hpc.1, hcut ▸ hpc.2, hcut ▸ hch⟩

/-! ## PTX retry-loop back-edge counter advance and `(counter, seq)` disjointness -/

def writesAtLeast (lo : Reg) : Op → Bool
  | (none, .alu _ d _) => decide (lo ≤ d)
  | (none, .unpack _ ds _) => ds.all (fun d => decide (lo ≤ d))
  | _ => false

private theorem unpackInto_preserves {w x lo r : Nat} {ds : List (Reg × Nat)}
    (hds : ds.all (fun p => decide (lo ≤ p.1)) = true) (hr : r < lo) (a : Bank) :
    unpackInto a w x ds r = a r := by
  induction ds generalizing a with
  | nil => rfl
  | cons p rest ih =>
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hds
    unfold unpackInto
    rw [ih hds.2, put_ne a _ (by omega)]

private theorem zipIdx_all_fst {lo : Nat} {ds : List Reg} (k : Nat)
    (h : ds.all (fun d => decide (lo ≤ d)) = true) :
    (ds.zipIdx k).all (fun p => decide (lo ≤ p.1)) = true := by
  induction ds generalizing k with
  | nil => rfl
  | cons d rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    simp only [List.zipIdx_cons, List.all_cons, Bool.and_eq_true]
    exact ⟨h.1, ih (k + 1) h.2⟩

private theorem pureInt_project_step {c1 c2 : List Op} {lo : Nat}
    (hpure : c1.all isPureIntOp = true) (hwr : c1.all (writesAtLeast lo) = true)
    (mem : Memory) (a : Bank) :
    ∃ b1, project mem (c1 ++ c2) a = project mem c2 b1 ∧ ∀ r < lo, b1 r = a r := by
  induction c1 generalizing a with
  | nil => exact ⟨a, rfl, fun _ _ => rfl⟩
  | cons op rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hpure hwr
    obtain ⟨hop, hrest⟩ := hpure
    obtain ⟨hwo, hwrest⟩ := hwr
    rcases op with ⟨g, inst⟩
    cases g with
    | some _ => simp [isPureIntOp] at hop
    | none =>
      cases inst with
      | alu o d srcs =>
        simp only [isPureIntOp, Bool.and_eq_true, decide_eq_true_eq] at hop
        simp only [writesAtLeast, decide_eq_true_eq] at hwo
        obtain ⟨⟨htot, harity⟩, hsrcs⟩ := hop
        obtain ⟨xs, hxs, hlen⟩ := mapM_readArg_simple hsrcs a
        have hunspec := isTotalIntAlu_unspec htot xs
        obtain ⟨b1, hproj, hpres⟩ := ih hrest hwrest (put a d (o.apply xs))
        refine ⟨b1, ?_, fun r hr => (hpres r hr).trans (put_ne a _ (Nat.ne_of_lt (lt_of_lt_of_le hr hwo)))⟩
        simp only [List.cons_append]
        rw [project_alu hxs (hlen.trans harity) hunspec, hproj]
      | unpack w ds src =>
        cases src with
        | reg rs =>
          simp only [writesAtLeast] at hwo
          obtain ⟨b1, hproj, hpres⟩ := ih hrest hwrest (unpackInto a w (a rs) ds.zipIdx)
          refine ⟨b1, ?_, fun r hr =>
            (hpres r hr).trans (unpackInto_preserves (zipIdx_all_fst 0 hwo) hr a)⟩
          simp only [List.cons_append]
          rw [project_unpack, hproj]
        | imm _ | shared _ | disp _ _ _ => simp [isPureIntOp] at hop
      | _ => simp [isPureIntOp] at hop

private theorem window_append (d : KDecoded) (start n m : Nat) :
    window d start (n + m) = window d start n ++ window d (start + n) m := by
  unfold window
  rw [List.take_add, List.drop_drop, Nat.add_comm]

theorem drawNarrow_philoxBody_writes_ge49 :
    (window drawNarrow.program 49 100).all (writesAtLeast 49) = true := by
  rw [window_of_body drawNarrow.line drawNarrow.body _ _ (by decide)]; rfl

theorem drawWide_philoxBody_writes_ge46 :
    (window drawWide.program 47 94).all (writesAtLeast 46) = true := by
  rw [window_of_body drawWide.line drawWide.body _ _ (by decide)]; rfl

private theorem narrowLatch_advances (mem : Memory) (a : Bank) :
    ∃ b pred, project mem (window drawNarrow.program 149 10) a = some (b, some (49, pred)) ∧
      b 48 = (a 48 + 1) % 2 ^ 64 ∧ b 13 = a 13 ∧ b 19 = a 19 ∧ b 17 = a 17 ∧ b 15 = a 15 := by
  rw [narrowLatch_pinned]
  unfold narrowLatchCode
  rw [project_alu (xs := [a 48, 3]) (by simp [readArg]) rfl rfl]
  rw [project_alu (xs := [AluOp.apply (.and 64) [a 48, 3], 0]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [AluOp.apply (.and 64) [a 48, 3], 1]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [AluOp.apply (.and 64) [a 48, 3], 2]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [a 147, a 148,
    AluOp.apply (.setp .eq 64 false) [AluOp.apply (.and 64) [a 48, 3], 2]])
    (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [a 143,
    AluOp.apply .selp [a 147, a 148,
      AluOp.apply (.setp .eq 64 false) [AluOp.apply (.and 64) [a 48, 3], 2]],
    AluOp.apply (.setp .eq 64 false) [AluOp.apply (.and 64) [a 48, 3], 1]])
    (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [a 142,
    AluOp.apply .selp [a 143,
      AluOp.apply .selp [a 147, a 148,
        AluOp.apply (.setp .eq 64 false) [AluOp.apply (.and 64) [a 48, 3], 2]],
      AluOp.apply (.setp .eq 64 false) [AluOp.apply (.and 64) [a 48, 3], 1]],
    AluOp.apply (.setp .eq 64 false) [AluOp.apply (.and 64) [a 48, 3], 0]])
    (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [a 48, 1]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [
    AluOp.apply .selp [a 142,
      AluOp.apply .selp [a 143,
        AluOp.apply .selp [a 147, a 148,
          AluOp.apply (.setp .eq 64 false) [AluOp.apply (.and 64) [a 48, 3], 2]],
        AluOp.apply (.setp .eq 64 false) [AluOp.apply (.and 64) [a 48, 3], 1]],
      AluOp.apply (.setp .eq 64 false) [AluOp.apply (.and 64) [a 48, 3], 0]],
    a 19]) (by simp [readArg, put]) rfl rfl]
  rw [project_bra]
  exact ⟨_, _, rfl, by simp [put, AluOp.apply], by simp [put], by simp [put],
    by simp [put], by simp [put]⟩

private theorem wideLatch_advances (mem : Memory) (a : Bank) :
    ∃ b pred, project mem (window drawWide.program 141 10) a = some (b, some (47, pred)) ∧
      b 45 = (a 45 + 1) % 2 ^ 64 ∧ b 13 = a 13 ∧ b 18 = a 18 ∧ b 16 = a 16 ∧ b 15 = a 15 := by
  rw [wideLatch_pinned]
  unfold wideLatchCode
  rw [project_alu (xs := [a 45, 1]) (by simp [readArg]) rfl rfl]
  rw [project_alu (xs := [AluOp.apply (.and 64) [a 45, 1], 0]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [a 139, a 136,
    AluOp.apply (.setp .ne 64 false) [AluOp.apply (.and 64) [a 45, 1], 0]])
    (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [a 131, a 133,
    AluOp.apply (.setp .ne 64 false) [AluOp.apply (.and 64) [a 45, 1], 0]])
    (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [
    AluOp.apply .selp [a 139, a 136,
      AluOp.apply (.setp .ne 64 false) [AluOp.apply (.and 64) [a 45, 1], 0]],
    32]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [
    AluOp.apply .selp [a 131, a 133,
      AluOp.apply (.setp .ne 64 false) [AluOp.apply (.and 64) [a 45, 1], 0]],
    4294967295]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [
    AluOp.apply (.shl 64) [
      AluOp.apply .selp [a 139, a 136,
        AluOp.apply (.setp .ne 64 false) [AluOp.apply (.and 64) [a 45, 1], 0]],
      32],
    AluOp.apply (.and 64) [
      AluOp.apply .selp [a 131, a 133,
        AluOp.apply (.setp .ne 64 false) [AluOp.apply (.and 64) [a 45, 1], 0]],
      4294967295]]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [a 45, 1]) (by simp [readArg, put]) rfl rfl]
  rw [project_alu (xs := [
    AluOp.apply (.or 64) [
      AluOp.apply (.shl 64) [
        AluOp.apply .selp [a 139, a 136,
          AluOp.apply (.setp .ne 64 false) [AluOp.apply (.and 64) [a 45, 1], 0]],
        32],
      AluOp.apply (.and 64) [
        AluOp.apply .selp [a 131, a 133,
          AluOp.apply (.setp .ne 64 false) [AluOp.apply (.and 64) [a 45, 1], 0]],
        4294967295]],
    a 18]) (by simp [readArg, put]) rfl rfl]
  rw [project_bra]
  exact ⟨_, _, rfl, by simp [put, AluOp.apply], by simp [put], by simp [put],
    by simp [put], by simp [put]⟩

/-- Full decoded PTX retry-loop back-edge theorem for both `draw_kernel`
instantiations (`wide=False` PC `49..158` back-edge `bra 49`, and `wide=True`
PC `47..150` back-edge `bra 47`): each retry iteration advances
`(counter_reg, seq_reg) ↦ ((counter + 1) % 2^64, seq_reg)` without mutating
`seq_reg` (`r13`), cutoff, or mass registers. -/
theorem philoxIter_advances_counter (mem : Memory) (a : Bank) :
    (∃ b pred,
      project mem (window drawNarrow.program 49 110) a = some (b, some (49, pred)) ∧
      (b 48, b 13) = ((a 48 + 1) % 2 ^ 64, a 13) ∧
      b 19 = a 19 ∧ b 17 = a 17 ∧ b 15 = a 15) ∧
    (∃ b pred,
      project mem (window drawWide.program 47 104) a = some (b, some (47, pred)) ∧
      (b 45, b 13) = ((a 45 + 1) % 2 ^ 64, a 13) ∧
      b 18 = a 18 ∧ b 16 = a 16 ∧ b 15 = a 15) := by
  constructor
  · have hwin : window drawNarrow.program 49 110 =
        window drawNarrow.program 49 100 ++ window drawNarrow.program 149 10 :=
      window_append drawNarrow.program 49 100 10
    rw [hwin]
    obtain ⟨b1, hstep, hpres⟩ := pureInt_project_step
      drawNarrow_philoxBody_pure drawNarrow_philoxBody_writes_ge49 mem a
    obtain ⟨b2, pred, hlatch, hc, hs, h19, h17, h15⟩ := narrowLatch_advances mem b1
    rw [hstep, hlatch]
    refine ⟨b2, pred, rfl, ?_, ?_, ?_, ?_⟩
    · rw [hc, hs, hpres 48 (by decide), hpres 13 (by decide)]
    · rw [h19, hpres 19 (by decide)]
    · rw [h17, hpres 17 (by decide)]
    · rw [h15, hpres 15 (by decide)]
  · have hwin : window drawWide.program 47 104 =
        window drawWide.program 47 94 ++ window drawWide.program 141 10 :=
      window_append drawWide.program 47 94 10
    rw [hwin]
    obtain ⟨b1, hstep, hpres⟩ := pureInt_project_step
      drawWide_philoxBody_pure drawWide_philoxBody_writes_ge46 mem a
    obtain ⟨b2, pred, hlatch, hc, hs, h18, h16, h15⟩ := wideLatch_advances mem b1
    rw [hstep, hlatch]
    refine ⟨b2, pred, rfl, ?_, ?_, ?_, ?_⟩
    · rw [hc, hs, hpres 45 (by decide), hpres 13 (by decide)]
    · rw [h18, hpres 18 (by decide)]
    · rw [h16, hpres 16 (by decide)]
    · rw [h15, hpres 15 (by decide)]

/-- Exact PTX `seq` output at PC 13 for `draw_kernel(wide)` at position `pos`. -/
noncomputable def ptxSeq (wide : Bool) (mem : Memory) (a : Bank) (pos : Nat) : Option Nat :=
  match wide with
  | false => result (window drawNarrow.program 13 1) mem (put a 12 pos) 13
  | true => result (window drawWide.program 13 1) mem (put a 12 pos) 13

/-- Global PTX `(counter, seq)` disjointness across all `(pos, counter, wide)`
triples: combining PC-13 stream separation (`3 * pos` vs `3 * pos + 2`) with the
verified back-edge counter advance (`philoxIter_advances_counter`), distinct
`(pos, counter, wide)` inputs never collide on `(counter_reg, seq_reg)`. -/
theorem philox_ptx_counter_seq_disjoint (mem : Memory) (a₁ a₂ : Bank)
    {pos₁ pos₂ ctr₁ ctr₂ : Nat} {wide₁ wide₂ : Bool}
    (hp₁ : 3 * pos₁ + 2 < 2 ^ 64) (hp₂ : 3 * pos₂ + 2 < 2 ^ 64)
    (hc₁ : ctr₁ < 2 ^ 64) (hc₂ : ctr₂ < 2 ^ 64) :
    ((ctr₁ % 2 ^ 64, ptxSeq wide₁ mem a₁ pos₁) = (ctr₂ % 2 ^ 64, ptxSeq wide₂ mem a₂ pos₂)) ↔
      (pos₁ = pos₂ ∧ ctr₁ = ctr₂ ∧ wide₁ = wide₂) := by
  have hseq : ∀ (w : Bool) (a : Bank) (p : Nat), 3 * p + 2 < 2 ^ 64 →
      ptxSeq w mem a p = some (if w then 3 * p + 2 else 3 * p) := by
    intro w a p hp
    cases w
    · simpa [ptxSeq] using narrowSeq_eval mem a (by omega)
    · simpa [ptxSeq] using wideSeq_eval mem a hp
  rw [Nat.mod_eq_of_lt hc₁, Nat.mod_eq_of_lt hc₂,
    hseq wide₁ a₁ pos₁ hp₁, hseq wide₂ a₂ pos₂ hp₂]
  constructor
  · intro heq
    have hctr : ctr₁ = ctr₂ := congrArg Prod.fst heq
    have hs : (if wide₁ then 3 * pos₁ + 2 else 3 * pos₁) =
        (if wide₂ then 3 * pos₂ + 2 else 3 * pos₂) :=
      Option.some.inj (congrArg Prod.snd heq)
    cases wide₁ <;> cases wide₂
    · simp only [Bool.false_eq_true, ite_false] at hs; exact ⟨by omega, hctr, rfl⟩
    · simp only [Bool.false_eq_true, ite_false, ite_true] at hs; exact False.elim (seq_separate pos₁ pos₂ hs)
    · simp only [Bool.false_eq_true, ite_false, ite_true] at hs; exact False.elim (seq_separate pos₂ pos₁ hs.symm)
    · simp only [ite_true] at hs; exact ⟨by omega, hctr, rfl⟩
  · rintro ⟨rfl, rfl, rfl⟩
    rfl

/-! ## Machine-checked non-vacuity witnesses -/

theorem nonvacuity_witness :
    Certified drawNarrow drawNarrow.program ∧
    Certified drawWide drawWide.program ∧
    Sampling.IntegerBounds.cutoff (2 ^ 32 - 1) 2147483647 = 4294967294 ∧
    Sampling.IntegerBounds.cutoff (2 ^ 64 - 1) 9000000000000000000 = 18000000000000000000 ∧
    (∃ b, project (fun _ => 0) (window drawNarrow.program 17 4)
        (put (fun _ => 0) 15 2147483647) = some (b, none) ∧ b 19 = 4294967294) ∧
    (∃ b, project (fun _ => 0) (window drawWide.program 17 3)
        (put (fun _ => 0) 15 9000000000000000000) = some (b, none) ∧
        b 18 = 18000000000000000000) ∧
    (∃ b pred, project (fun _ => 0) (window drawNarrow.program 49 110)
        (put (put (fun _ => 0) 48 5) 13 30) = some (b, some (49, pred)) ∧
        (b 48, b 13) = (6, 30)) ∧
    ((0, ptxSeq false (fun _ => 0) (fun _ => 0) 10) ≠
      (0, ptxSeq true (fun _ => 0) (fun _ => 0) 10)) := by
  obtain ⟨b1, hp1, _, hc1⟩ := narrowCutoff_eval (fun _ => 0) (fun _ => 0)
    (m := 2147483647) (by decide) (by decide)
  obtain ⟨b2, hp2, _, hc2⟩ := wideCutoff_eval (fun _ => 0) (fun _ => 0)
    (m := 9000000000000000000) (by decide) (by decide)
  obtain ⟨⟨bn, pn, hpn, hcsn, _, _, _⟩, _⟩ :=
    philoxIter_advances_counter (fun _ => 0) (put (put (fun _ => 0) 48 5) 13 30)
  have hcsn' : (bn 48, bn 13) = (6, 30) := by
    simpa [put] using hcsn
  have hdisj : (0, ptxSeq false (fun _ => 0) (fun _ => 0) 10) ≠
      (0, ptxSeq true (fun _ => 0) (fun _ => 0) 10) := by
    intro h
    have ⟨_, _, hwf⟩ := (philox_ptx_counter_seq_disjoint (fun _ => 0) (fun _ => 0) (fun _ => 0)
      (pos₁ := 10) (pos₂ := 10) (ctr₁ := 0) (ctr₂ := 0) (wide₁ := false) (wide₂ := true)
      (by decide) (by decide) (by decide) (by decide)).mp h
    cases hwf
  exact ⟨drawNarrow_certified, drawWide_certified, by decide, by decide,
    ⟨b1, hp1, hc1.trans (by decide)⟩, ⟨b2, hp2, hc2.trans (by decide)⟩,
    ⟨bn, pn, hpn, hcsn'⟩, hdisj⟩

#print axioms drawNarrow_certified
#print axioms drawWide_certified
#print axioms drawNarrow_census
#print axioms drawWide_census
#print axioms drawNarrow_philox_total
#print axioms drawWide_philox_total
#print axioms stream_disjoint
#print axioms narrowCutoff_eval
#print axioms wideCutoff_eval
#print axioms narrowLatch_eval
#print axioms wideLatch_eval
#print axioms narrowEpilogue_pos
#print axioms narrowEpilogue_zero
#print axioms wideRemFull_eval
#print axioms wideRemFast_eval
#print axioms wideEpilogue_eval
#print axioms narrow_cutoff_uniform
#print axioms wide_cutoff_uniform
#print axioms philoxIter_advances_counter
#print axioms philox_ptx_counter_seq_disjoint
#print axioms nonvacuity_witness

end Triton.DrawPhilox
