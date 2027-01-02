import ScanCertificate

namespace TS856.Scan
open Lachesis Lachesis.Front TwoLevel
set_option maxHeartbeats 12000000
set_option maxRecDepth 120000

/-!
# Philox rejection-modulo loop and zero-mass exit (PC 5652–5796)

Covers the exact decoded PTX of `sample.rn.ptx` (`rounded.program`, `unfused = 0`)
and `sample.ptx` (`raw.program`) from the post-scan zero-mass check (`checkZ`,
PC 5652–5654) through cutoff computation (PC 5655–5658), Philox key schedule
(PC 5659–5682), 10-round Philox-4x32-10 body (PC 5683–5778), and the 4-word
first-accepted selector + retry back-edge (PC 5779–5790).
-/

/-! ## Exact cutoff arithmetic and zero-bias uniformity -/

def cutoff (z : Nat) : Nat := (2^32 - 1) - (2^32 - 1) % z

theorem cutoff_eq_mul_div (z : Nat) : cutoff z = ((2^32 - 1) / z) * z := by
  unfold cutoff
  have h := Nat.div_add_mod (2^32 - 1) z
  rw [Nat.mul_comm] at h
  omega

theorem cutoff_dvd (z : Nat) : z ∣ cutoff z := by
  rw [cutoff_eq_mul_div]
  exact Nat.dvd_mul_left z _

theorem cutoff_mod (z : Nat) : cutoff z % z = 0 :=
  Nat.mod_eq_zero_of_dvd (cutoff_dvd z)

theorem cutoff_bounds {z : Nat} (hz : 0 < z) (hlim : z < 2^32) :
    z ≤ cutoff z ∧ cutoff z < 2^32 := by
  have hm : (2^32 - 1) % z < z := Nat.mod_lt _ hz
  have hq : 1 ≤ (2^32 - 1) / z := (Nat.le_div_iff_mul_le hz).mpr (by omega)
  constructor
  · rw [cutoff_eq_mul_div]
    calc z = 1 * z := (Nat.one_mul z).symm
      _ ≤ ((2^32 - 1) / z) * z := Nat.mul_le_mul_right z hq
  · unfold cutoff; omega

theorem cutoff_half {z : Nat} (hz : 0 < z) (hlim : z ≤ 2^31) :
    2^31 ≤ cutoff z := by
  have hm : (2^32 - 1) % z < z := Nat.mod_lt _ hz
  unfold cutoff
  omega

private theorem range_block_mod_count (q z r : Nat) (hr : r < z) :
    ((List.range (q * z)).filter (fun w => decide (w % z = r))).length = q := by
  induction q with
  | zero => simp
  | succ k ih =>
    have hsplit : (k + 1) * z = k * z + z := by rw [Nat.succ_mul]
    rw [hsplit, List.range_add, List.filter_append, List.length_append, ih]
    have hmap :
        ((List.range z).map (k * z + ·)).filter (fun w => decide (w % z = r)) =
        ((List.range z).filter (fun j => decide (j = r))).map (k * z + ·) := by
      rw [List.filter_map]
      congr 1
      apply List.filter_congr
      intro j hj
      have hjz : j < z := List.mem_range.mp hj
      have hmod : (k * z + j) % z = j := by
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hjz]
      simp [Function.comp, hmod]
    have hsingle : ((List.range z).filter (fun j => decide (j = r))).length = 1 := by
      have hr_mem : r ∈ List.range z := List.mem_range.mpr hr
      have hnd : (List.range z).Nodup := List.nodup_range
      have hlen : ((List.range z).filter (fun j => decide (j = r))).length =
          (List.range z).count r := by
        rw [List.count_eq_length_filter]
        rfl
      rw [hlen, List.Nodup.count hnd]
      exact ite_eq_left_iff.mpr (fun h => absurd hr_mem h)
    rw [hmap, List.length_map, hsingle]

/-- Exact zero-bias uniformity of rejection modulo: every residue `r < z`
occurs the exact same number of times `(2^32 - 1) / z` among `[0, cutoff z)`. -/
theorem cutoff_uniform_count {z r : Nat} (hr : r < z) :
    ((List.range (cutoff z)).filter (fun w => decide (w % z = r))).length =
      (2^32 - 1) / z := by
  rw [cutoff_eq_mul_div]
  exact range_block_mod_count ((2^32 - 1) / z) z r hr

/-! ## Pure total ALU checker for arbitrary PTX spans -/

def isTotalAlu : AluOp → Bool
  | .mov | .add _ | .sub _ | .mulLo _ | .madLo _ | .mulHi _ _ | .mulWide _ _
  | .and _ | .or _ | .xor _ | .shl _ | .shr _ _ | .min _ _ | .max _ _
  | .selp | .setp _ _ _ | .cvt _ _ _ | .not _ => true
  | _ => false

theorem isTotalAlu_unspec {o : AluOp} (h : isTotalAlu o = true) (xs : List Nat) :
    o.unspec xs = none := by
  cases o <;> simp [isTotalAlu] at h <;> simp [AluOp.unspec, AluOp.lanes]

def srcAllowed (allow : Reg → Bool) : Src Reg → Bool
  | .reg r => allow r
  | .imm _ => true
  | _ => false

def pureAluOp (allow : Reg → Bool) (lo hi : Nat) : TS856.Op → Bool
  | (none, .alu o d srcs) =>
      (isTotalAlu o && decide (srcs.length = o.arity)) &&
      (decide (lo ≤ d ∧ d ≤ hi) && srcs.all (srcAllowed allow))
  | _ => false

private theorem mapM_readArg_some {allow : Reg → Bool} {srcs : List (Src Reg)}
    (hs : srcs.all (srcAllowed allow) = true) (a : Bank) :
    ∃ xs, srcs.mapM (readArg a) = some xs ∧ xs.length = srcs.length := by
  induction srcs with
  | nil => exact ⟨[], rfl, rfl⟩
  | cons s rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hs
    obtain ⟨xs, hxs, hlen⟩ := ih hs.2
    cases s with
    | reg r => exact ⟨a r :: xs, by simp [readArg, hxs], by simp [hlen]⟩
    | imm n => exact ⟨n :: xs, by simp [readArg, hxs], by simp [hlen]⟩
    | _ => simp [srcAllowed] at hs

private theorem mapM_readArg_congr {allow : Reg → Bool} {srcs : List (Src Reg)}
    (hs : srcs.all (srcAllowed allow) = true) {a₁ a₂ : Bank}
    (hagree : ∀ r, allow r = true → a₁ r = a₂ r) :
    srcs.mapM (readArg a₁) = srcs.mapM (readArg a₂) := by
  induction srcs with
  | nil => rfl
  | cons s rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hs
    cases s with
    | reg r =>
      have hr : a₁ r = a₂ r := hagree r hs.1
      simp [readArg, hr, ih hs.2]
    | imm n =>
      simp [readArg, ih hs.2]
    | _ => simp [srcAllowed] at hs

/-- Any straight-line span of pure total ALU instructions projects deterministically
for every bank and memory, preserves all registers outside `[lo, hi]`, and depends
only on registers satisfying `allow`. -/
theorem pureAlu_project {code : List TS856.Op} {allow : Reg → Bool} {lo hi : Nat}
    (hcode : code.all (pureAluOp allow lo hi) = true)
    (mem : Memory) (a : Bank) :
    ∃ b, project mem code a = some (b, none) ∧
      (∀ r, r < lo ∨ hi < r → b r = a r) ∧
      (∀ mem', project mem' code a = some (b, none)) := by
  induction code generalizing a with
  | nil => exact ⟨a, rfl, fun _ _ => rfl, fun _ => rfl⟩
  | cons op rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hcode
    obtain ⟨hop, hrest⟩ := hcode
    cases op with
    | mk g ins =>
      cases g with
      | some _ => simp [pureAluOp] at hop
      | none =>
        cases ins with
        | alu o d srcs =>
          simp only [pureAluOp, Bool.and_eq_true, decide_eq_true_eq] at hop
          obtain ⟨⟨htot, harity⟩, ⟨⟨hlo, hhi⟩, hsrcs⟩⟩ := hop
          obtain ⟨xs, hxs, hlen⟩ := mapM_readArg_some hsrcs a
          have hun : o.unspec xs = none := isTotalAlu_unspec htot xs
          have ha : xs.length = o.arity := hlen.trans harity
          obtain ⟨b, hb, hframe, hindep⟩ := ih hrest (put a d (o.apply xs))
          refine ⟨b, ?_, ?_, ?_⟩
          · simp [project, hxs, guard, ha, hun, hb]
          · intro r hr
            rw [hframe r hr]
            simp only [put]
            have hne : r ≠ d := by
              intro heq
              subst heq
              rcases hr with h | h <;> exact Nat.not_lt.mpr (by assumption) h
            simp [hne]
          · intro mem'
            simp [project, hxs, guard, ha, hun, hindep mem']
        | _ => simp [pureAluOp] at hop

theorem pureAlu_congr {code : List TS856.Op} {allow : Reg → Bool} {lo hi : Nat}
    (hcode : code.all (pureAluOp allow lo hi) = true)
    (mem : Memory) {a₁ a₂ b₁ b₂ : Bank}
    (hagree : ∀ r, allow r = true → a₁ r = a₂ r)
    (h1 : project mem code a₁ = some (b₁, none))
    (h2 : project mem code a₂ = some (b₂, none)) :
    ∀ r, allow r = true → b₁ r = b₂ r := by
  induction code generalizing a₁ a₂ with
  | nil =>
    simp [project] at h1 h2
    subst h1; subst h2
    exact hagree
  | cons op rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hcode
    obtain ⟨hop, hrest⟩ := hcode
    cases op with
    | mk g ins =>
      cases g with
      | some _ => simp [pureAluOp] at hop
      | none =>
        cases ins with
        | alu o d srcs =>
          simp only [pureAluOp, Bool.and_eq_true, decide_eq_true_eq] at hop
          obtain ⟨⟨htot, harity⟩, ⟨_, hsrcs⟩⟩ := hop
          obtain ⟨xs, hxs1, hlen⟩ := mapM_readArg_some hsrcs a₁
          have hxs2 : srcs.mapM (readArg a₂) = some xs :=
            (mapM_readArg_congr hsrcs hagree).symm.trans hxs1
          have hun : o.unspec xs = none := isTotalAlu_unspec htot xs
          have ha : xs.length = o.arity := hlen.trans harity
          simp [project, hxs1, guard, ha, hun] at h1
          simp [project, hxs2, guard, ha, hun] at h2
          apply ih hrest _ h1 h2
          intro r hr
          simp only [put]
          split
          · rfl
          · exact hagree r hr
        | _ => simp [pureAluOp] at hop

/-! ## Both branches of `checkZ` (PC 5652–5654) -/

theorem checkZ_zero_project (a : Bank) (mem : Memory) :
    project mem (window rounded.program 5652 3) (put a 5319 0) =
      some (put (put (put a 5319 0) 5330 1) 11 4294967295, some (5911, 1)) := by
  rw [pinned_rounded.checkZ_eq]
  simp [checkZ, project, put, readArg, guard, AluOp.arity, AluOp.unspec, AluOp.lanes,
    AluOp.apply, Cmp.on, Cmp.test]

theorem checkZ_zero_span {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank)
    (steps : Span env mem (window rounded.program 5652 3) s t)
    (inputs : Extends (put a 5319 0) s) :
    (∀ v, t.regs 11 = some v → v = 4294967295) ∧ t.pc = 5911 := by
  obtain ⟨ext, ex⟩ := TS856.sound steps inputs (checkZ_zero_project a mem)
  refine ⟨fun v hv => (ext 11 v hv).symm, ?_⟩
  simpa [Exit] using ex

theorem checkZ_nonzero_project (a : Bank) (mem : Memory) {z : Nat}
    (hz : 0 < z) (hlim : z < 2^32) :
    project mem (window rounded.program 5652 3) (put a 5319 z) =
      some (put (put (put a 5319 z) 5330 0) 11 4294967295, some (5911, 0)) := by
  rw [pinned_rounded.checkZ_eq]
  have hne : Cmp.on .eq 32 false z 0 = false := by
    simp only [Cmp.on, Cmp.test, Bool.false_eq_true, ite_false,
      Nat.mod_eq_of_lt hlim, Nat.zero_mod]
    exact beq_eq_false_iff_ne.mpr (by omega)
  simp [checkZ, project, put, readArg, guard, AluOp.arity, AluOp.unspec, AluOp.lanes,
    AluOp.apply, hne]

theorem checkZ_nonzero_span {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank) {z : Nat} (hz : 0 < z) (hlim : z < 2^32)
    (steps : Span env mem (window rounded.program 5652 3) s t)
    (inputs : Extends (put a 5319 z) s) :
    t.pc = s.pc + 3 ∧ (∀ v, t.regs 5319 = some v → v = z) := by
  obtain ⟨ext, ex⟩ := TS856.sound steps inputs (checkZ_nonzero_project a mem hz hlim)
  rw [pinned_rounded.checkZ_eq] at ex
  refine ⟨?_, fun v hv => (ext 5319 v hv).symm⟩
  simpa [Exit, checkZ] using ex

/-! ## Cutoff computation PTX (PC 5655–5658) -/

def cutoffCode : List TS856.Op := [
  (none, Instr.alu (AluOp.mulLo 64) 5331 [Src.reg 23, Src.imm 3]),
  (none, Instr.alu (AluOp.rem 32 false) 5332 [Src.imm 4294967295, Src.reg 5319]),
  (none, Instr.alu (AluOp.not 32) 5333 [Src.reg 5332]),
  (none, Instr.alu (AluOp.cvt 64 32 false) 5334 [Src.reg 5333])]

theorem cutoff_pinned_raw : window raw.program 5655 4 = cutoffCode := by
  rw [windows_of raw.line raw.body _ _ (by decide)]
  rfl

theorem cutoff_pinned_rounded : window rounded.program 5655 4 = cutoffCode := by
  rw [window_rounded]
  exact cutoff_pinned_raw

def cutoffBank (a : Bank) (z : Nat) : Bank :=
  let b0 := put a 5319 z
  let b1 := put b0 5331 ((a 23 * 3) % 2^64)
  let b2 := put b1 5332 (4294967295 % z)
  let b3 := put b2 5333 (cutoff z)
  put b3 5334 (cutoff z)

theorem cutoff_project (a : Bank) (mem : Memory) {z : Nat}
    (hz : 0 < z) (hlim : z < 2^32) :
    project mem (window rounded.program 5655 4) (put a 5319 z) =
      some (cutoffBank a z, none) := by
  rw [cutoff_pinned_rounded]
  have hzne : z ≠ 0 := by omega
  have hrem_lt : 4294967295 % z < 2^32 := Nat.lt_trans (Nat.mod_lt _ hz) hlim
  have hcut_lt : cutoff z < 2^32 := (cutoff_bounds hz hlim).2
  have hcut_lt64 : cutoff z < 2^64 := Nat.lt_trans hcut_lt (by decide)
  have hcut_def : 2^32 - 1 - 4294967295 % z = cutoff z := rfl
  simp only [cutoffCode, cutoffBank, project, put, readArg, guard, AluOp.arity,
    AluOp.unspec, AluOp.lanes, AluOp.apply, Option.bind_eq_bind, Option.bind_some,
    Option.pure_def, List.mapM_cons, List.mapM_nil, List.length_cons, List.length_nil,
    Bool.false_eq_true, ite_true, ite_false, Nat.reduceEqDiff,
    Nat.mod_eq_of_lt hlim, hzne, show 4294967295 % 2^32 = 4294967295 by decide,
    Nat.mod_eq_of_lt hrem_lt, hcut_def, Nat.mod_eq_of_lt hcut_lt, Nat.mod_eq_of_lt hcut_lt64]

theorem cutoffBank_5331 (a : Bank) (z : Nat) :
    cutoffBank a z 5331 = (a 23 * 3) % 2^64 := by
  simp [cutoffBank, put]

theorem cutoffBank_5334 (a : Bank) (z : Nat) :
    cutoffBank a z 5334 = cutoff z := by
  simp [cutoffBank, put]

theorem cutoffBank_frame (a : Bank) (z r : Nat) (hr : r < 5331 ∨ 5334 < r) :
    cutoffBank a z r = put a 5319 z r := by
  simp only [cutoffBank, put]
  have h1 : r ≠ 5334 := by omega
  have h2 : r ≠ 5333 := by omega
  have h3 : r ≠ 5332 := by omega
  have h4 : r ≠ 5331 := by omega
  simp [h1, h2, h3, h4]

theorem cutoff_span {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank) {z : Nat} (hz : 0 < z) (hlim : z < 2^32)
    (steps : Span env mem (window rounded.program 5655 4) s t)
    (inputs : Extends (put a 5319 z) s) :
    (∀ v, t.regs 5334 = some v → v = cutoff z) ∧
    (∀ v, t.regs 5331 = some v → v = (a 23 * 3) % 2^64) ∧
    t.pc = s.pc + 4 := by
  obtain ⟨ext, ex⟩ := TS856.sound steps inputs (cutoff_project a mem hz hlim)
  rw [cutoff_pinned_rounded] at ex
  refine ⟨fun v hv => by rw [← ext 5334 v hv, cutoffBank_5334],
    fun v hv => by rw [← ext 5331 v hv, cutoffBank_5331],
    by simpa [Exit, cutoffCode] using ex⟩

/-! ## Philox key schedule (PC 5659–5682) and 10-round body (PC 5683–5778) -/

def philoxAllow (r : Reg) : Bool :=
  decide (r = 21 ∨ r = 23 ∨ r = 5319 ∨ (5331 ≤ r ∧ r ≤ 5464))

theorem philoxKey_pure :
    (window rounded.program 5659 24).all (pureAluOp philoxAllow 5335 5358) = true := by
  rw [window_rounded, windows_of raw.line raw.body _ _ (by decide)]
  rfl

theorem philoxBody_pure :
    (window rounded.program 5683 96).all (pureAluOp philoxAllow 5358 5453) = true := by
  rw [window_rounded, windows_of raw.line raw.body _ _ (by decide)]
  rfl

theorem philoxKey_total (mem : Memory) (a : Bank) :
    ∃ b, project mem (window rounded.program 5659 24) a = some (b, none) ∧
      (∀ r, r < 5335 ∨ 5358 < r → b r = a r) := by
  obtain ⟨b, hp, hf, -⟩ := pureAlu_project philoxKey_pure mem a
  exact ⟨b, hp, hf⟩

theorem philoxBody_total (mem : Memory) (a : Bank) :
    ∃ b, project mem (window rounded.program 5683 96) a = some (b, none) ∧
      (∀ r, r < 5358 ∨ 5453 < r → b r = a r) := by
  obtain ⟨b, hp, hf, -⟩ := pureAlu_project philoxBody_pure mem a
  exact ⟨b, hp, hf⟩

/-! ## 4-word first-accepted selector and retry branch (PC 5779–5790) -/

def philoxPickAlu : List TS856.Op := [
  (none, Instr.alu (AluOp.and 64) 5454 [Src.reg 5450, Src.imm 4294967295]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 64 false) 5455 [Src.reg 5454, Src.reg 5334]),
  (none, Instr.alu (AluOp.and 64) 5456 [Src.reg 5447, Src.imm 4294967295]),
  (none, Instr.alu (AluOp.selp) 5457 [Src.reg 5454, Src.reg 5456, Src.reg 5455]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 64 false) 5458 [Src.reg 5457, Src.reg 5334]),
  (none, Instr.alu (AluOp.and 64) 5459 [Src.reg 5453, Src.imm 4294967295]),
  (none, Instr.alu (AluOp.selp) 5460 [Src.reg 5457, Src.reg 5459, Src.reg 5458]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 64 false) 5461 [Src.reg 5460, Src.reg 5334]),
  (none, Instr.alu (AluOp.and 64) 5462 [Src.reg 5445, Src.imm 4294967295]),
  (none, Instr.alu (AluOp.selp) 5463 [Src.reg 5460, Src.reg 5462, Src.reg 5461]),
  (none, Instr.alu (AluOp.setp (Cmp.ge) 64 false) 5464 [Src.reg 5463, Src.reg 5334])]

def philoxPickCode : List TS856.Op :=
  philoxPickAlu ++ [(some (5464, true), Instr.bra 5683)]

theorem philoxPick_pinned_raw : window raw.program 5779 12 = philoxPickCode := by
  rw [windows_of raw.line raw.body _ _ (by decide)]
  rfl

theorem philoxPick_pinned_rounded : window rounded.program 5779 12 = philoxPickCode := by
  rw [window_rounded]
  exact philoxPick_pinned_raw

def firstAccepted (w0 w1 w2 w3 cut : Nat) : Nat :=
  if w0 < cut then w0
  else if w1 < cut then w1
  else if w2 < cut then w2
  else w3

theorem firstAccepted_lt_2_32 {w0 w1 w2 w3 cut : Nat}
    (h0 : w0 < 2^32) (h1 : w1 < 2^32) (h2 : w2 < 2^32) (h3 : w3 < 2^32) :
    firstAccepted w0 w1 w2 w3 cut < 2^32 := by
  unfold firstAccepted
  split_ifs <;> assumption

theorem firstAccepted_lt_iff (w0 w1 w2 w3 cut : Nat) :
    firstAccepted w0 w1 w2 w3 cut < cut ↔
      w0 < cut ∨ w1 < cut ∨ w2 < cut ∨ w3 < cut := by
  unfold firstAccepted
  split_ifs <;> omega

private theorem mask32_64 (x : Nat) : (x &&& 4294967295) % 2^64 = x % 2^32 := by
  have hm : x &&& 4294967295 = x % 2^32 := Nat.and_two_pow_sub_one_eq_mod x 32
  rw [hm]
  exact Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt x (by decide : 0 < 2^32)) (by decide))

private theorem lt64_eq {x y : Nat} (hx : x < 2^64) (hy : y < 2^64) :
    Cmp.on .lt 64 false x y = decide (x < y) := by
  simp only [Cmp.on, Cmp.test, Bool.false_eq_true, ite_false,
    Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy, Int.ofNat_lt]

private theorem ge64_eq {x y : Nat} (hx : x < 2^64) (hy : y < 2^64) :
    Cmp.on .ge 64 false x y = decide (y ≤ x) := by
  simp only [Cmp.on, Cmp.test, Bool.false_eq_true, ite_false,
    Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy, Int.ofNat_le]

def pickBank (a : Bank) : Bank :=
  let cut := a 5334
  let w0 := a 5450 % 2^32
  let p0 := if w0 < cut then 1 else 0
  let w1 := a 5447 % 2^32
  let s1 := if p0 = 0 then w1 else w0
  let p1 := if s1 < cut then 1 else 0
  let w2 := a 5453 % 2^32
  let s2 := if p1 = 0 then w2 else s1
  let p2 := if s2 < cut then 1 else 0
  let w3 := a 5445 % 2^32
  let s3 := if p2 = 0 then w3 else s2
  let p3 := if cut ≤ s3 then 1 else 0
  put (put (put (put (put (put (put (put (put (put (put a
    5454 w0) 5455 p0) 5456 w1) 5457 s1) 5458 p1) 5459 w2) 5460 s2)
    5461 p2) 5462 w3) 5463 s3) 5464 p3

private theorem selp_lt (x y cut : Nat) :
    (if (if x < cut then (1 : Nat) else 0) = 0 then y else x) =
      if x < cut then x else y := by
  by_cases h : x < cut <;> simp [h]

theorem pickBank_5463 (a : Bank) :
    pickBank a 5463 = firstAccepted (a 5450 % 2^32) (a 5447 % 2^32)
      (a 5453 % 2^32) (a 5445 % 2^32) (a 5334) := by
  unfold pickBank firstAccepted
  simp only [put, Nat.reduceEqDiff, ite_false, ite_true, selp_lt]
  set w0 := a 5450 % 2^32
  set w1 := a 5447 % 2^32
  set w2 := a 5453 % 2^32
  set w3 := a 5445 % 2^32
  set cut := a 5334
  by_cases c0 : w0 < cut
  · simp [c0]
  · by_cases c1 : w1 < cut
    · simp [c0, c1]
    · by_cases c2 : w2 < cut <;> simp [c0, c1, c2]

theorem pickBank_5464 (a : Bank) :
    pickBank a 5464 =
      if firstAccepted (a 5450 % 2^32) (a 5447 % 2^32)
          (a 5453 % 2^32) (a 5445 % 2^32) (a 5334) < a 5334
      then 0 else 1 := by
  have h5463 := pickBank_5463 a
  unfold pickBank at h5463 ⊢
  simp only [put, Nat.reduceEqDiff, ite_false, ite_true] at h5463 ⊢
  rw [h5463]
  set w := firstAccepted (a 5450 % 2^32) (a 5447 % 2^32)
    (a 5453 % 2^32) (a 5445 % 2^32) (a 5334)
  by_cases hlt : w < a 5334
  · have hge : ¬ a 5334 ≤ w := Nat.not_le.mpr hlt
    simp [hlt, hge]
  · have hge : a 5334 ≤ w := Nat.le_of_not_lt hlt
    simp [hlt, hge]

theorem pickBank_frame (a : Bank) (r : Nat) (hr : r < 5454 ∨ 5464 < r) :
    pickBank a r = a r := by
  simp only [pickBank, put]
  have h0 : r ≠ 5464 := by omega
  have h1 : r ≠ 5463 := by omega
  have h2 : r ≠ 5462 := by omega
  have h3 : r ≠ 5461 := by omega
  have h4 : r ≠ 5460 := by omega
  have h5 : r ≠ 5459 := by omega
  have h6 : r ≠ 5458 := by omega
  have h7 : r ≠ 5457 := by omega
  have h8 : r ≠ 5456 := by omega
  have h9 : r ≠ 5455 := by omega
  have h10 : r ≠ 5454 := by omega
  simp [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10]

private theorem put_congr {b₁ b₂ : Bank} {d v₁ v₂ r : Nat}
    (hb : b₁ r = b₂ r) (hv : v₁ = v₂) :
    put b₁ d v₁ r = put b₂ d v₂ r := by
  simp only [put, hb, hv]

theorem pickBank_congr {a₁ a₂ : Bank}
    (hagree : ∀ r, philoxAllow r = true → a₁ r = a₂ r) :
    ∀ r, philoxAllow r = true → pickBank a₁ r = pickBank a₂ r := by
  have h5334 : a₁ 5334 = a₂ 5334 := hagree 5334 (by decide)
  have h5450 : a₁ 5450 = a₂ 5450 := hagree 5450 (by decide)
  have h5447 : a₁ 5447 = a₂ 5447 := hagree 5447 (by decide)
  have h5453 : a₁ 5453 = a₂ 5453 := hagree 5453 (by decide)
  have h5445 : a₁ 5445 = a₂ 5445 := hagree 5445 (by decide)
  intro r hr
  unfold pickBank
  simp only [h5334, h5450, h5447, h5453, h5445]
  repeat apply put_congr _ rfl
  exact hagree r hr

-- Linear step-by-step evaluation of `philoxPickCode` (no exponential `if` expansion).
theorem philoxPick_project (a : Bank) (mem : Memory) (hcut : a 5334 < 2^32) :
    project mem (window rounded.program 5779 12) a =
      some (pickBank a, some (5683, pickBank a 5464)) := by
  rw [philoxPick_pinned_rounded]
  have hcut64 : a 5334 < 2^64 := Nat.lt_trans hcut (by decide)
  set cut := a 5334
  set w0 := a 5450 % 2^32
  set p0 := if w0 < cut then 1 else 0
  set w1 := a 5447 % 2^32
  set s1 := if p0 = 0 then w1 else w0
  set p1 := if s1 < cut then 1 else 0
  set w2 := a 5453 % 2^32
  set s2 := if p1 = 0 then w2 else s1
  set p2 := if s2 < cut then 1 else 0
  set w3 := a 5445 % 2^32
  set s3 := if p2 = 0 then w3 else s2
  set p3 := if cut ≤ s3 then 1 else 0
  have hw0 : w0 < 2^64 := Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide)
  have hw1 : w1 < 2^64 := Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide)
  have hw2 : w2 < 2^64 := Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide)
  have hw3 : w3 < 2^64 := Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide)
  have hs1 : s1 < 2^64 := by dsimp [s1]; split_ifs <;> assumption
  have hs2 : s2 < 2^64 := by dsimp [s2]; split_ifs <;> assumption
  have hs3 : s3 < 2^64 := by dsimp [s3]; split_ifs <;> assumption
  have e0 : (if Cmp.on .lt 64 false w0 cut then 1 else 0) = p0 := by
    rw [lt64_eq hw0 hcut64]; simp [p0]
  have e1 : (if Cmp.on .lt 64 false s1 cut then 1 else 0) = p1 := by
    rw [lt64_eq hs1 hcut64]; simp [p1]
  have e2 : (if Cmp.on .lt 64 false s2 cut then 1 else 0) = p2 := by
    rw [lt64_eq hs2 hcut64]; simp [p2]
  have e3 : (if Cmp.on .ge 64 false s3 cut then 1 else 0) = p3 := by
    rw [ge64_eq hs3 hcut64]; simp [p3]
  have hpick : pickBank a =
      put (put (put (put (put (put (put (put (put (put (put a
        5454 w0) 5455 p0) 5456 w1) 5457 s1) 5458 p1) 5459 w2) 5460 s2)
        5461 p2) 5462 w3) 5463 s3) 5464 p3 := rfl
  rw [hpick]
  unfold philoxPickCode philoxPickAlu
  simp only [List.cons_append, List.nil_append, project, readArg, guard,
    AluOp.arity, AluOp.unspec, AluOp.lanes, AluOp.apply,
    Option.bind_eq_bind, Option.bind_some, Option.pure_def,
    List.mapM_cons, List.mapM_nil, List.length_cons, List.length_nil,
    ite_true]
  simp only [put, Nat.reduceEqDiff, ite_false, ite_true, mask32_64]
  change some (put (put (put (put (put (put (put (put (put (put (put a
      5454 w0) 5455 (if Cmp.on .lt 64 false w0 cut then 1 else 0))
      5456 w1)
      5457 (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0))
      5458 (if Cmp.on .lt 64 false (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0) cut then 1 else 0))
      5459 w2)
      5460 (if (if Cmp.on .lt 64 false (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0) cut then 1 else 0) = 0 then w2 else (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0)))
      5461 (if Cmp.on .lt 64 false (if (if Cmp.on .lt 64 false (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0) cut then 1 else 0) = 0 then w2 else (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0)) cut then 1 else 0))
      5462 w3)
      5463 (if (if Cmp.on .lt 64 false (if (if Cmp.on .lt 64 false (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0) cut then 1 else 0) = 0 then w2 else (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0)) cut then 1 else 0) = 0 then w3 else (if (if Cmp.on .lt 64 false (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0) cut then 1 else 0) = 0 then w2 else (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0))))
      5464 (if Cmp.on .ge 64 false (if (if Cmp.on .lt 64 false (if (if Cmp.on .lt 64 false (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0) cut then 1 else 0) = 0 then w2 else (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0)) cut then 1 else 0) = 0 then w3 else (if (if Cmp.on .lt 64 false (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0) cut then 1 else 0) = 0 then w2 else (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0))) cut then 1 else 0),
    some (5683, if Cmp.on .ge 64 false (if (if Cmp.on .lt 64 false (if (if Cmp.on .lt 64 false (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0) cut then 1 else 0) = 0 then w2 else (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0)) cut then 1 else 0) = 0 then w3 else (if (if Cmp.on .lt 64 false (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0) cut then 1 else 0) = 0 then w2 else (if (if Cmp.on .lt 64 false w0 cut then 1 else 0) = 0 then w1 else w0))) cut then 1 else 0)) = _
  simp only [e0, show (if p0 = 0 then w1 else w0) = s1 from rfl,
    e1, show (if p1 = 0 then w2 else s1) = s2 from rfl,
    e2, show (if p2 = 0 then w3 else s2) = s3 from rfl, e3]

theorem philoxPick_span {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank) (hcut : a 5334 < 2^32)
    (steps : Span env mem (window rounded.program 5779 12) s t)
    (inputs : Extends a s) :
    let w := firstAccepted (a 5450 % 2^32) (a 5447 % 2^32)
      (a 5453 % 2^32) (a 5445 % 2^32) (a 5334)
    (∀ v, t.regs 5463 = some v → v = w) ∧
    t.pc = (if w < a 5334 then s.pc + 12 else 5683) := by
  obtain ⟨ext, ex⟩ := TS856.sound steps inputs (philoxPick_project a mem hcut)
  rw [philoxPick_pinned_rounded] at ex
  dsimp only
  refine ⟨fun v hv => by rw [← ext 5463 v hv, pickBank_5463], ?_⟩
  rw [pickBank_5464] at ex
  by_cases hlt : firstAccepted (a 5450 % 2^32) (a 5447 % 2^32)
      (a 5453 % 2^32) (a 5445 % 2^32) (a 5334) < a 5334 <;>
    simpa [Exit, philoxPickCode, philoxPickAlu, hlt] using ex

/-! ## Multi-iteration Philox loop and CTA uniformity (parameterized by `d : KDecoded`) -/

/-- One full iteration of the decoded Philox loop (PC 5683–5790 = body ++ pick). -/
def philoxIter (d : KDecoded) (mem : Memory) (a : Bank) : Option (Bank × Bool) :=
  match project mem (window d 5683 96) a with
  | some (mid, none) =>
    match project mem (window d 5779 12) mid with
    | some (after, some (_, flag)) => some (after, flag == 0)
    | _ => none
  | _ => none

theorem philoxIter_spec (mem : Memory) (a : Bank) (hcut : a 5334 < 2^32) :
    ∃ b done, philoxIter rounded.program mem a = some (b, done) ∧
      (∀ r, r < 5358 ∨ 5464 < r → b r = a r) ∧
      (done = true → b 5463 < a 5334) ∧
      (done = false → a 5334 ≤ b 5463) ∧
      b 5463 < 2^32 := by
  obtain ⟨mid, hmid, hmid_frame⟩ := philoxBody_total mem a
  have hmid_cut : mid 5334 = a 5334 := hmid_frame 5334 (Or.inl (by decide))
  have hafter := philoxPick_project mid mem (by rw [hmid_cut]; exact hcut)
  let w := firstAccepted (mid 5450 % 2^32) (mid 5447 % 2^32)
    (mid 5453 % 2^32) (mid 5445 % 2^32) (mid 5334)
  refine ⟨pickBank mid, decide (w < a 5334), ?_, ?_, ?_, ?_, ?_⟩
  · unfold philoxIter
    rw [hmid]
    dsimp only
    rw [hafter]
    dsimp only
    rw [pickBank_5464]
    change some (pickBank mid, (if w < mid 5334 then 0 else 1) == 0) =
      some (pickBank mid, decide (w < a 5334))
    rw [hmid_cut]
    by_cases hlt : w < a 5334 <;> simp [hlt]
  · intro r hr
    have hr1 : r < 5454 ∨ 5464 < r := by
      rcases hr with h | h
      · exact Or.inl (Nat.lt_trans h (by decide))
      · exact Or.inr h
    have hr2 : r < 5358 ∨ 5453 < r := by
      rcases hr with h | h
      · exact Or.inl h
      · exact Or.inr (Nat.lt_trans (by decide : 5453 < 5464) h)
    rw [pickBank_frame mid r hr1, hmid_frame r hr2]
  · intro hdone
    rw [pickBank_5463]
    exact of_decide_eq_true hdone
  · intro hdone
    rw [pickBank_5463]
    have hnot : ¬ w < a 5334 := of_decide_eq_false hdone
    exact Nat.le_of_not_lt hnot
  · rw [pickBank_5463]
    exact firstAccepted_lt_2_32 (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
      (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))

/-- Bounded execution of the decoded Philox retry loop starting from post-setup bank `a`. -/
def runPhilox (d : KDecoded) (mem : Memory) : Nat → Bank → Option (Nat × Bank)
  | 0, _ => none
  | fuel + 1, a =>
      match philoxIter d mem a with
      | some (b, true) => some (1, b)
      | some (b, false) =>
          match runPhilox d mem fuel b with
          | some (k, fin) => some (k + 1, fin)
          | none => none
      | none => none

/-- Every terminating run of the decoded Philox loop returns a word `w < cutoff z < 2^32`
whose modulo reduction matches `w % z < z`, and preserves every caller register outside
`[5358, 5464]`. -/
theorem runPhilox_sound (mem : Memory) {fuel iters : Nat} {a fin : Bank} {z : Nat}
    (hz : 0 < z) (hlim : z < 2^32) (hcut : a 5334 = cutoff z)
    (hrun : runPhilox rounded.program mem fuel a = some (iters, fin)) :
    1 ≤ iters ∧ iters ≤ fuel ∧
    fin 5463 < cutoff z ∧
    reduceWord (fin 5463) z = fin 5463 % z ∧
    fin 5463 % z < z ∧
    (∀ r, r < 5358 ∨ 5464 < r → fin r = a r) := by
  induction fuel generalizing a iters with
  | zero => simp [runPhilox] at hrun
  | succ n ih =>
    have hlt32 : a 5334 < 2^32 := by rw [hcut]; exact (cutoff_bounds hz hlim).2
    obtain ⟨b, done, hiter, hframe, hdone, -, -⟩ := philoxIter_spec mem a hlt32
    simp only [runPhilox, hiter] at hrun
    cases done with
    | true =>
      simp only [Option.some.injEq, Prod.mk.injEq] at hrun
      obtain ⟨rfl, rfl⟩ := hrun
      have hblt : b 5463 < cutoff z := hcut ▸ hdone rfl
      have hblt32 : b 5463 < 2^32 := Nat.lt_trans hblt (cutoff_bounds hz hlim).2
      have hconv : convert (b 5463) = b 5463 := by
        unfold convert alu
        change (b 5463 % 2^64) % 2^32 = b 5463
        rw [Nat.mod_eq_of_lt (Nat.lt_trans hblt32 (by decide : 2^32 < 2^64)),
          Nat.mod_eq_of_lt hblt32]
      have hdraw := draw_ok (b 5463) z hz hlim
      rw [hconv] at hdraw
      exact ⟨by omega, by omega, hblt, hdraw.1, hdraw.1 ▸ hdraw.2, hframe⟩
    | false =>
      cases hnext : runPhilox rounded.program mem n b with
      | none => simp [hnext] at hrun
      | some p =>
        simp only [hnext, Option.some.injEq, Prod.mk.injEq] at hrun
        obtain ⟨rfl, rfl⟩ := hrun
        have hbcut : b 5334 = cutoff z := (hframe 5334 (Or.inl (by decide))).trans hcut
        obtain ⟨h1, h2, h3, h4, h5, h6⟩ := ih hbcut hnext
        exact ⟨by omega, by omega, h3, h4, h5, fun r hr => (h6 r hr).trans (hframe r hr)⟩

/-- CTA-uniformity of one decoded Philox iteration: two threads agreeing on `philoxAllow`
registers remain identical on all `philoxAllow` registers and make the identical retry decision. -/
theorem philoxIter_cta_uniform (mem : Memory) {a₁ a₂ : Bank}
    (hagree : ∀ r, philoxAllow r = true → a₁ r = a₂ r)
    (hcut : a₁ 5334 < 2^32) :
    ∃ b₁ b₂ done, philoxIter rounded.program mem a₁ = some (b₁, done) ∧
      philoxIter rounded.program mem a₂ = some (b₂, done) ∧
      (∀ r, philoxAllow r = true → b₁ r = b₂ r) := by
  have hcut_eq : a₁ 5334 = a₂ 5334 := hagree 5334 (by decide)
  obtain ⟨mid₁, hmid₁, hframe₁⟩ := philoxBody_total mem a₁
  obtain ⟨mid₂, hmid₂, hframe₂⟩ := philoxBody_total mem a₂
  have hmid_agree : ∀ r, philoxAllow r = true → mid₁ r = mid₂ r :=
    pureAlu_congr philoxBody_pure mem hagree hmid₁ hmid₂
  have hmid₁_cut : mid₁ 5334 < 2^32 := by
    rw [hframe₁ 5334 (Or.inl (by decide))]; exact hcut
  have hmid₂_cut : mid₂ 5334 < 2^32 := by
    rw [hframe₂ 5334 (Or.inl (by decide)), ← hcut_eq]; exact hcut
  have hb₁ := philoxPick_project mid₁ mem hmid₁_cut
  have hb₂ := philoxPick_project mid₂ mem hmid₂_cut
  have h5450 : mid₁ 5450 = mid₂ 5450 := hmid_agree 5450 (by decide)
  have h5447 : mid₁ 5447 = mid₂ 5447 := hmid_agree 5447 (by decide)
  have h5453 : mid₁ 5453 = mid₂ 5453 := hmid_agree 5453 (by decide)
  have h5445 : mid₁ 5445 = mid₂ 5445 := hmid_agree 5445 (by decide)
  have h5334 : mid₁ 5334 = mid₂ 5334 := hmid_agree 5334 (by decide)
  have hflag_eq : pickBank mid₁ 5464 = pickBank mid₂ 5464 := by
    rw [pickBank_5464, pickBank_5464, h5450, h5447, h5453, h5445, h5334]
  refine ⟨pickBank mid₁, pickBank mid₂, (pickBank mid₁ 5464 == 0), ?_, ?_,
    pickBank_congr hmid_agree⟩
  · unfold philoxIter
    rw [hmid₁]
    dsimp only
    rw [hb₁]
  · unfold philoxIter
    rw [hmid₂]
    dsimp only
    rw [hb₂, hflag_eq]

/-- CTA-uniformity of the full decoded Philox retry loop: if two threads agree on
`(seed, pos, Z)` (`philoxAllow` registers) after key setup, they terminate in the
exact same number of iterations with the exact same accepted draw word `reg 5463`. -/
theorem runPhilox_cta_uniform (mem : Memory) {fuel : Nat} {a₁ a₂ : Bank}
    (hagree : ∀ r, philoxAllow r = true → a₁ r = a₂ r)
    (hcut : a₁ 5334 < 2^32) :
    match runPhilox rounded.program mem fuel a₁, runPhilox rounded.program mem fuel a₂ with
    | none, none => True
    | some (k₁, fin₁), some (k₂, fin₂) =>
        k₁ = k₂ ∧ fin₁ 5463 = fin₂ 5463 ∧ (∀ r, philoxAllow r = true → fin₁ r = fin₂ r)
    | _, _ => False := by
  induction fuel generalizing a₁ a₂ with
  | zero => simp [runPhilox]
  | succ n ih =>
    obtain ⟨b₁, b₂, done, h1, h2, hbagree⟩ := philoxIter_cta_uniform mem hagree hcut
    simp only [runPhilox, h1, h2]
    cases done with
    | true =>
      dsimp only
      exact ⟨rfl, hbagree 5463 (by decide), hbagree⟩
    | false =>
      dsimp only
      have hcut' : b₁ 5334 < 2^32 := by
        obtain ⟨b', _, h1', hfr, -⟩ := philoxIter_spec mem a₁ hcut
        rw [h1] at h1'
        obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj h1')
        rw [hfr 5334 (Or.inl (by decide))]
        exact hcut
      have hnext := ih hbagree hcut'
      cases r1 : runPhilox rounded.program mem n b₁ with
      | none =>
        cases r2 : runPhilox rounded.program mem n b₂ with
        | none => trivial
        | some _ => simp [r1, r2] at hnext
      | some p1 =>
        cases r2 : runPhilox rounded.program mem n b₂ with
        | none => simp [r1, r2] at hnext
        | some p2 =>
          simp only [r1, r2] at hnext ⊢
          obtain ⟨hk, hw, hall⟩ := hnext
          exact ⟨by omega, hw, hall⟩

/-! ## Sequence setup (`seq = 3 * pos`), loop counter advancement (`counter += 1`), and lane disjointness -/

private theorem pureAlu_project_append {code1 code2 : List TS856.Op}
    {allow : Reg → Bool} {lo hi : Nat}
    (hcode1 : code1.all (pureAluOp allow lo hi) = true)
    (mem : Memory) (a b : Bank)
    (h1 : project mem code1 a = some (b, none)) :
    project mem (code1 ++ code2) a = project mem code2 b := by
  induction code1 generalizing a with
  | nil =>
    simp [project] at h1
    subst h1; rfl
  | cons op rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hcode1
    obtain ⟨hop, hrest⟩ := hcode1
    cases op with
    | mk g ins =>
      cases g with
      | some _ => simp [pureAluOp] at hop
      | none =>
        cases ins with
        | alu o d srcs =>
          simp only [pureAluOp, Bool.and_eq_true, decide_eq_true_eq] at hop
          obtain ⟨⟨htot, harity⟩, ⟨_, hsrcs⟩⟩ := hop
          obtain ⟨xs, hxs, hlen⟩ := mapM_readArg_some hsrcs a
          have hun : o.unspec xs = none := isTotalAlu_unspec htot xs
          have ha : xs.length = o.arity := hlen.trans harity
          simp [project, hxs, guard, ha, hun] at h1 ⊢
          exact ih hrest _ h1
        | _ => simp [pureAluOp] at hop

private theorem window_split_rounded (i m n : Nat) (h : i + (m + n) ≤ 5918) :
    window rounded.program i (m + n) =
      window rounded.program i m ++ window rounded.program (i + m) n := by
  rw [window_rounded, window_rounded, window_rounded,
    windows_of raw.line raw.body i (m + n) h,
    windows_of raw.line raw.body i m (by omega),
    windows_of raw.line raw.body (i + m) n (by omega),
    List.range_add, List.map_append, List.map_map]
  congr 1
  apply List.map_congr_left
  intro j _
  simp only [Function.comp_apply, Nat.add_assoc]

/-- Exact PTX instruction at PC 5655 computing `seq = (pos * 3) % 2^64` in `r5331`. -/
def philoxSeqCode : List TS856.Op := [
  (none, Instr.alu (AluOp.mulLo 64) 5331 [Src.reg 23, Src.imm 3])]

/-- Exact PTX instruction at PC 5682 initializing loop `counter = 0` in `r5358`. -/
def philoxCounterInitCode : List TS856.Op := [
  (none, Instr.alu AluOp.mov 5358 [Src.imm 0])]

/-- Exact PTX instruction at PC 5778 incrementing loop `counter := (counter + 1) % 2^64` in `r5358`. -/
def philoxCounterIncCode : List TS856.Op := [
  (none, Instr.alu (AluOp.add 64) 5358 [Src.reg 5358, Src.imm 1])]

theorem philoxSeq_pinned_rounded : window rounded.program 5655 1 = philoxSeqCode := by
  rw [window_rounded, windows_of raw.line raw.body _ _ (by decide)]
  rfl

theorem philoxCounterInit_pinned_rounded : window rounded.program 5682 1 = philoxCounterInitCode := by
  rw [window_rounded, windows_of raw.line raw.body _ _ (by decide)]
  rfl

theorem philoxCounterInc_pinned_rounded : window rounded.program 5778 1 = philoxCounterIncCode := by
  rw [window_rounded, windows_of raw.line raw.body _ _ (by decide)]
  rfl

/-- Decoded PC 5655 computes `r5331 = (pos * 3) % 2^64` (exact `3 * pos` when `3 * pos < 2^64`). -/
theorem philoxSeq_ptx (a : Bank) (mem : Memory) (pos : Nat) :
    project mem (window rounded.program 5655 1) (put a 23 pos) =
      some (put (put a 23 pos) 5331 ((pos * 3) % 2^64), none) := by
  rw [philoxSeq_pinned_rounded]
  rfl

/-- PC 5659..5681 (key schedule before counter init) writes exclusively to `[5335, 5357]`,
    preserving `r5331` (`seq`) and `r5358` (`counter`). -/
theorem philoxKeySched_pure :
    (window rounded.program 5659 23).all (pureAluOp philoxAllow 5335 5357) = true := by
  rw [window_rounded, windows_of raw.line raw.body _ _ (by decide)]
  rfl

/-- Full decoded Philox key setup (PC 5659..5682) initializes `counter` (`r5358`) to `0`
    and leaves `seq` (`r5331`) untouched. -/
theorem philoxKey_sets_counter_zero (mem : Memory) (a : Bank) :
    ∃ b, project mem (window rounded.program 5659 24) a = some (b, none) ∧
      b 5358 = 0 ∧ b 5331 = a 5331 ∧ (∀ r : Nat, r < 5335 ∨ 5358 < r → b r = a r) := by
  obtain ⟨mid, hmid, hmid_frame, -⟩ := pureAlu_project philoxKeySched_pure mem a
  have hsplit : window rounded.program 5659 24 =
      window rounded.program 5659 23 ++ window rounded.program 5682 1 :=
    window_split_rounded 5659 23 1 (by decide)
  refine ⟨put mid 5358 0, ?_, by simp [put], ?_, ?_⟩
  · rw [hsplit, pureAlu_project_append philoxKeySched_pure mem a mid hmid,
      philoxCounterInit_pinned_rounded]
    rfl
  · simp only [put, show (5331 : Nat) ≠ 5358 by decide, ite_false]
    exact hmid_frame 5331 (Or.inl (by decide))
  · intro r hr
    have hne : r ≠ 5358 := by omega
    simp only [put, hne, ite_false]
    exact hmid_frame r (by omega)

/-- The 10-round Philox-4x32-10 body before the counter increment (PC 5683..5777, 95 insns)
    writes exclusively to `[5359, 5453]`, never mutating `r5358` (`counter`), `r5331` (`seq`),
    or key-schedule registers `[5335, 5357]`. -/
theorem philoxRounds_pure :
    (window rounded.program 5683 95).all (pureAluOp philoxAllow 5359 5453) = true := by
  rw [window_rounded, windows_of raw.line raw.body _ _ (by decide)]
  rfl

/-- Decoded Philox body (PC 5683..5778) advances `(counter, seq) ↦ ((counter + 1) % 2^64, seq)`
    and preserves every register outside `[5358, 5453]`. -/
theorem philoxBody_advances_counter (mem : Memory) (a : Bank) :
    ∃ mid, project mem (window rounded.program 5683 96) a = some (mid, none) ∧
      mid 5358 = (a 5358 + 1) % 2^64 ∧
      mid 5331 = a 5331 ∧
      (∀ r : Nat, r < 5358 ∨ 5453 < r → mid r = a r) := by
  obtain ⟨r95, hr95, hr95_frame, -⟩ := pureAlu_project philoxRounds_pure mem a
  have hsplit : window rounded.program 5683 96 =
      window rounded.program 5683 95 ++ window rounded.program 5778 1 :=
    window_split_rounded 5683 95 1 (by decide)
  have h5358 : r95 5358 = a 5358 := hr95_frame 5358 (Or.inl (by decide))
  refine ⟨put r95 5358 ((a 5358 + 1) % 2^64), ?_, by simp [put], ?_, ?_⟩
  · rw [hsplit, pureAlu_project_append philoxRounds_pure mem a r95 hr95,
      philoxCounterInc_pinned_rounded]
    simp only [philoxCounterIncCode, project, readArg, guard, AluOp.arity, AluOp.unspec,
      AluOp.lanes, AluOp.apply, h5358, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
      List.mapM_cons, List.mapM_nil, List.length_cons, List.length_nil, ite_true]
  · simp only [put, show (5331 : Nat) ≠ 5358 by decide, ite_false]
    exact hr95_frame 5331 (Or.inl (by decide))
  · intro r hr
    have hne : r ≠ 5358 := by omega
    simp only [put, hne, ite_false]
    exact hr95_frame r (by omega)

/-- Every decoded Philox retry-loop iteration (PC 5683..5790) advances `counter` (`r5358`)
    by `+1 mod 2^64` without mutating `seq` (`r5331`) or any register outside `[5358, 5464]`. -/
theorem philoxIter_advances_counter (mem : Memory) (a : Bank) (hcut : a 5334 < 2^32) :
    ∃ b done, philoxIter rounded.program mem a = some (b, done) ∧
      b 5358 = (a 5358 + 1) % 2^64 ∧
      b 5331 = a 5331 ∧
      (∀ r : Nat, r < 5358 ∨ 5464 < r → b r = a r) := by
  obtain ⟨mid, hmid, hmid_cnt, hmid_seq, hmid_frame⟩ := philoxBody_advances_counter mem a
  have hmid_cut : mid 5334 = a 5334 := hmid_frame 5334 (Or.inl (by decide))
  have hafter := philoxPick_project mid mem (by rw [hmid_cut]; exact hcut)
  refine ⟨pickBank mid, (pickBank mid 5464 == 0), ?_, ?_, ?_, ?_⟩
  · unfold philoxIter
    rw [hmid]; dsimp only; rw [hafter]
  · rw [pickBank_frame mid 5358 (Or.inl (by decide)), hmid_cnt]
  · rw [pickBank_frame mid 5331 (Or.inl (by decide)), hmid_seq]
  · intro r hr
    rw [pickBank_frame mid r (by omega), hmid_frame r (by omega)]

/-- Multi-iteration counter advancement: after `iters` iterations of `runPhilox`,
    `counter` (`r5358`) equals `(a 5358 + iters) % 2^64` while `seq` (`r5331`) is unchanged. -/
theorem runPhilox_advances_counter (mem : Memory) {fuel iters : Nat} {a fin : Bank}
    (hcut : a 5334 < 2^32)
    (hrun : runPhilox rounded.program mem fuel a = some (iters, fin)) :
    fin 5358 = (a 5358 + iters) % 2^64 ∧ fin 5331 = a 5331 := by
  induction fuel generalizing a iters with
  | zero => simp [runPhilox] at hrun
  | succ n ih =>
    obtain ⟨b, done, hiter, hcnt, hseq, hframe⟩ := philoxIter_advances_counter mem a hcut
    simp only [runPhilox, hiter] at hrun
    cases done with
    | true =>
      simp only [Option.some.injEq, Prod.mk.injEq] at hrun
      obtain ⟨rfl, rfl⟩ := hrun
      exact ⟨hcnt, hseq⟩
    | false =>
      cases hnext : runPhilox rounded.program mem n b with
      | none => simp [hnext] at hrun
      | some p =>
        simp only [hnext, Option.some.injEq, Prod.mk.injEq] at hrun
        obtain ⟨rfl, rfl⟩ := hrun
        have hbcut : b 5334 < 2^32 := by
          rw [hframe 5334 (Or.inl (by decide))]; exact hcut
        obtain ⟨hfin_cnt, hfin_seq⟩ := ih hbcut hnext
        refine ⟨?_, hfin_seq.trans hseq⟩
        rw [hfin_cnt, hcnt, Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, Nat.add_assoc,
          Nat.add_comm 1 p.1]

/-- Exact `(seq, counter)` lane separation across all positions, retry counters, and modes
    (`wide = false`: `seq = (3 * pos) % 2^64`, `wide = true`: `seq = (3 * pos + 2) % 2^64`).
    Because retries advance only the orthogonal `counter` lane while `seq` is immutable inside
    the loop, distinct `(pos, counter, wide)` triples never share a Philox input block. -/
theorem philox_ptx_counter_seq_disjoint
    (p₁ p₂ c₁ c₂ : Nat) (w₁ w₂ : Bool)
    (hp₁ : 3 * p₁ + 2 < 2^64) (hp₂ : 3 * p₂ + 2 < 2^64)
    (_hc₁ : c₁ < 2^64) (_hc₂ : c₂ < 2^64) :
    let seq (p : Nat) (w : Bool) : Nat :=
      if w then (p * 3 + 2) % 2^64 else (p * 3) % 2^64
    (seq p₁ w₁ = seq p₂ w₂ ∧ c₁ = c₂) ↔ (p₁ = p₂ ∧ w₁ = w₂ ∧ c₁ = c₂) := by
  dsimp only
  have h1a : p₁ * 3 < 2^64 := by omega
  have h1b : p₁ * 3 + 2 < 2^64 := by omega
  have h2a : p₂ * 3 < 2^64 := by omega
  have h2b : p₂ * 3 + 2 < 2^64 := by omega
  constructor
  · rintro ⟨hseq, hc⟩
    cases w₁ <;> cases w₂ <;> simp only [Bool.false_eq_true, ite_false, ite_true] at hseq
    · rw [Nat.mod_eq_of_lt h1a, Nat.mod_eq_of_lt h2a] at hseq
      exact ⟨by omega, rfl, hc⟩
    · rw [Nat.mod_eq_of_lt h1a, Nat.mod_eq_of_lt h2b] at hseq
      omega
    · rw [Nat.mod_eq_of_lt h1b, Nat.mod_eq_of_lt h2a] at hseq
      omega
    · rw [Nat.mod_eq_of_lt h1b, Nat.mod_eq_of_lt h2b] at hseq
      exact ⟨by omega, rfl, hc⟩
  · rintro ⟨rfl, rfl, rfl⟩
    exact ⟨rfl, rfl⟩

/-- Concrete machine-checked non-vacuity witness for decoded `sample.rn.ptx` sequence setup
    and retry-loop counter advancement (`pos = 100`, `seq = 300`, `counter : 0 ↦ 1`). -/
theorem philox_counter_seq_nonvacuity :
    ∃ b₀ b₁ b₂ done,
      project (fun _ => 0) (window rounded.program 5655 1) (put (fun _ => 0) 23 100) = some (b₀, none) ∧
      b₀ 5331 = 300 ∧
      project (fun _ => 0) (window rounded.program 5659 24) (put b₀ 5334 2147483648) = some (b₁, none) ∧
      b₁ 5358 = 0 ∧ b₁ 5331 = 300 ∧
      philoxIter rounded.program (fun _ => 0) b₁ = some (b₂, done) ∧
      b₂ 5358 = 1 ∧ b₂ 5331 = 300 := by
  have hseq := philoxSeq_ptx (fun _ => 0) (fun _ => 0) 100
  let b₀ : Bank := put (put (fun _ => 0) 23 100) 5331 ((100 * 3) % 2^64)
  have hb₀_seq : b₀ 5331 = 300 := by simp [b₀, put]
  obtain ⟨b₁, hb₁, hb₁_cnt, hb₁_seq, hb₁_fr⟩ :=
    philoxKey_sets_counter_zero (fun _ => 0) (put b₀ 5334 2147483648)
  have hb₁_seq' : b₁ 5331 = 300 := by
    rw [hb₁_seq]; simp only [put, show (5331 : Nat) ≠ 5334 by decide, ite_false]; exact hb₀_seq
  have hb₁_cut : b₁ 5334 < 2^32 := by
    rw [hb₁_fr 5334 (Or.inl (by decide))]
    simp only [put, ite_true]
    decide
  obtain ⟨b₂, done, hiter, hb₂_cnt, hb₂_seq, -⟩ :=
    philoxIter_advances_counter (fun _ => 0) b₁ hb₁_cut
  exact ⟨b₀, b₁, b₂, done, hseq, hb₀_seq, hb₁, hb₁_cnt, hb₁_seq', hiter,
    by rw [hb₂_cnt, hb₁_cnt]; decide, hb₂_seq.trans hb₁_seq'⟩

#print axioms cutoff_eq_mul_div
#print axioms cutoff_bounds
#print axioms cutoff_half
#print axioms cutoff_uniform_count
#print axioms checkZ_zero_span
#print axioms checkZ_nonzero_span
#print axioms cutoff_pinned_rounded
#print axioms cutoff_span
#print axioms philoxKey_pure
#print axioms philoxBody_pure
#print axioms philoxPick_pinned_rounded
#print axioms philoxPick_span
#print axioms runPhilox_sound
#print axioms philoxIter_cta_uniform
#print axioms runPhilox_cta_uniform
#print axioms philoxSeq_pinned_rounded
#print axioms philoxCounterInit_pinned_rounded
#print axioms philoxCounterInc_pinned_rounded
#print axioms philoxSeq_ptx
#print axioms philoxKeySched_pure
#print axioms philoxKey_sets_counter_zero
#print axioms philoxRounds_pure
#print axioms philoxBody_advances_counter
#print axioms philoxIter_advances_counter
#print axioms runPhilox_advances_counter
#print axioms philox_ptx_counter_seq_disjoint
#print axioms philox_counter_seq_nonvacuity
end TS856.Scan
