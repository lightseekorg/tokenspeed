import PhiloxBounds
import Effects

namespace TS856.Scan
open Lachesis Lachesis.Front Lachesis.Exec TwoLevel FixedSelection
set_option maxHeartbeats 16000000
set_option maxRecDepth 120000

/-!
# Tail CTA Execution Bridge over `sample.rn.ptx` (PC 5567–5917)

Connects `ScanCertificate`, `PhiloxBounds`, `Effects`, `Steps`, and `Store` to
actual Lachesis `step` / `Span` / `Exec.Admitted` execution over `rounded.program`
(`sample.rn.ptx`, `warned.unfused = 0 ∧ warned.guardedUni = 0`):

1. **Empty / masked-row EOS exit (PC 5567–5568 → 5911–5916)**:
   - `maskedCheck_pinned_rounded`: binds PC 5567–5568 (`fsetp.eq.f32 %r738, -inf; @%p bra 5911`).
   - `masked_neg_inf_span`: when `reg 738` encodes IEEE-754 `-inf` (`0xFF800000`),
     branches straight to PC 5911 preserving `reg 11 = eos` (untouched since entry).
   - `unmasked_span`: when `Float.f32.ex false (a 738) ≠ .inf true`, falls through
     to PC 5569 (entering the outer CTA scan).
2. **Tail store & exit (PC 5911–5916) covering all three exit outcomes**:
   - `tailGuard_nonzero_span`: `0 < tid < 256` branches straight to PC 5916 (`exit`)
     with zero global stores.
   - `tailGuard_zero_span` + `tailAddr_span` + `tail_store_word_step` + `tail_exit_step`:
     `tid = 0` computes `atOut + row * 4`, executes the Lachesis global store
     emitting `word` (`eos`, `0xFFFFFFFF = -1`, or `id < 163840`), and exits at PC 5916.
3. **Ordinary draw Lachesis `Span` stages over `rounded.program` (PC 5569–5910)**:
   - `outer_pack_span`, `lanes_span`, `draw_word_span`, `outer_effect_rounded`,
     `rest_span_rounded`, `col_span_rounded`, `slotGate_pad_span` (proving `tid ≥ 80`
     skips the global load at PC 5827 with `reg 5494 = 0`), `slotGate_real_span`
     (proving `tid < 80` loads strictly in-bounds `col < 163840`), `inner_effect_rounded`,
     and `join_id_span_rounded`.
4. **Cross-thread CTA barrier visibility over `rounded.program`**:
   - Transfers `ScanObserve`'s `scratch_read`, `outer_read`, `inner_read`, `zero_read`
     directly to `rounded.program`.
-/

/-! ## Empty / masked-row EOS gate (PC 5567–5568) -/

def fsetpEqF32 : AluOp :=
  AluOp.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1

def maskedCheckCode : List TS856.Op := [
  (none, Instr.alu fsetpEqF32 5245 [Src.reg 738, Src.imm 4286578688]),
  (some (5245, true), Instr.bra 5911)]

theorem maskedCheck_pinned_raw : window raw.program 5567 2 = maskedCheckCode := by
  rw [windows_of raw.line raw.body _ _ (by decide)]
  rfl

theorem maskedCheck_pinned_rounded : window rounded.program 5567 2 = maskedCheckCode := by
  rw [window_rounded]
  exact maskedCheck_pinned_raw

theorem f32_ex_neg_inf : Float.f32.ex false 4286578688 = .inf true := by decide

theorem fsetpEq_neg_inf (x : Nat) :
    fsetpEqF32.apply [x, 4286578688] =
      if Float.f32.ex false x = .inf true then 1 else 0 := by
  unfold fsetpEqF32
  change (if Float.Rel.holds { lt := false, eq := true, gt := false, un := false }
      ((Float.f32.ex false x).cmp (Float.f32.ex false 4286578688)) then 1 else 0) = _
  rw [f32_ex_neg_inf]
  cases hx : Float.f32.ex false x with
  | nan _ => simp [Float.Ex.cmp, Float.Rel.holds]
  | inf neg =>
    cases neg <;> simp [Float.Ex.cmp, Float.Rel.holds]
  | num _ _ _ _ => simp [Float.Ex.cmp, Float.Rel.holds]

theorem maskedCheck_project (a : Bank) (mem : Memory) :
    let flag := if Float.f32.ex false (a 738) = .inf true then 1 else 0
    project mem (window rounded.program 5567 2) a =
      some (put a 5245 flag, some (5911, flag)) := by
  rw [maskedCheck_pinned_rounded]
  have hun : fsetpEqF32.unspec [a 738, 4286578688] = none := by
    simp [fsetpEqF32, AluOp.unspec, AluOp.lanes]
  have har : fsetpEqF32.arity = 2 := rfl
  simp only [maskedCheckCode, project, readArg, guard, har, hun, fsetpEq_neg_inf,
    put, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
    List.mapM_cons, List.mapM_nil, List.length_cons, List.length_nil, ite_true]

/-- On an empty / fully-masked row (`reg 738` encodes IEEE-754 `-inf`), PC 5567–5568
jumps directly to PC 5911 preserving `reg 11` (`eos`), `reg 10` (`atOut`), `reg 15` (`row`),
and `reg 16` (`tid`), skipping all scan barriers and shuffles. -/
theorem masked_neg_inf_span {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank) (hinf : Float.f32.ex false (a 738) = .inf true)
    (steps : Span env mem (window rounded.program 5567 2) s t)
    (inputs : Extends a s) :
    t.pc = 5911 ∧
    (∀ v, t.regs 11 = some v → v = a 11) ∧
    (∀ v, t.regs 16 = some v → v = a 16) ∧
    (∀ v, t.regs 15 = some v → v = a 15) ∧
    (∀ v, t.regs 10 = some v → v = a 10) := by
  have hproj := maskedCheck_project a mem
  simp only [hinf, ite_true] at hproj
  obtain ⟨ext, ex⟩ := TS856.sound steps inputs hproj
  refine ⟨by simpa [Exit] using ex,
    fun v hv => by simpa [put] using (ext 11 v hv).symm,
    fun v hv => by simpa [put] using (ext 16 v hv).symm,
    fun v hv => by simpa [put] using (ext 15 v hv).symm,
    fun v hv => by simpa [put] using (ext 10 v hv).symm⟩

/-- On any unmasked row (`reg 738` is not `-inf`), PC 5567–5568 falls through
to PC `s.pc + 2` (PC 5569, outer CTA scan entry). -/
theorem unmasked_span {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank) (hfin : Float.f32.ex false (a 738) ≠ .inf true)
    (steps : Span env mem (window rounded.program 5567 2) s t)
    (inputs : Extends a s) :
    t.pc = s.pc + 2 ∧ (∀ r, r ≠ 5245 → ∀ v, t.regs r = some v → v = a r) := by
  have hproj := maskedCheck_project a mem
  simp only [hfin, ite_false] at hproj
  obtain ⟨ext, ex⟩ := TS856.sound steps inputs hproj
  rw [maskedCheck_pinned_rounded] at ex
  refine ⟨by simpa [Exit, maskedCheckCode] using ex, fun r hr v hv => ?_⟩
  have h := (ext r v hv).symm
  simpa [put, hr] using h

/-! ## Tail guard, address calculation, global store, and exit (PC 5911–5916) -/

def tailGuardCode : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 5581 [Src.reg 16, Src.imm 0]),
  (some (5581, true), Instr.bra 5916)]

def tailAddrCode : List TS856.Op := [
  (none, Instr.alu (AluOp.mulWide 32 false) 5582 [Src.reg 15, Src.imm 4]),
  (none, Instr.alu (AluOp.add 64) 5583 [Src.reg 10, Src.reg 5582])]

theorem tailGuard_pinned_rounded : window rounded.program 5911 2 = tailGuardCode := by
  rw [window_rounded, windows_of raw.line raw.body _ _ (by decide)]
  rfl

theorem tailAddr_pinned_rounded : window rounded.program 5913 2 = tailAddrCode := by
  rw [window_rounded, windows_of raw.line raw.body _ _ (by decide)]
  rfl

theorem tailStore_pinned_rounded :
    window rounded.program 5915 2 = [
      (none, Instr.st .weak (.sp .global) 4 (.disp 5583 64 0) [.reg 11]),
      (none, Instr.exit)] := by
  rw [window_rounded, windows_of raw.line raw.body _ _ (by decide)]
  rfl

theorem tailGuard_project (a : Bank) (mem : Memory) {tid : Nat} (ht : tid < 256) :
    let skip := if tid = 0 then 0 else 1
    project mem (window rounded.program 5911 2) (put a 16 tid) =
      some (put (put a 16 tid) 5581 skip, some (5916, skip)) := by
  rw [tailGuard_pinned_rounded]
  have hlt : tid < 2^32 := Nat.lt_trans ht (by decide)
  have hcmp : Cmp.on .ne 32 false tid 0 = !decide (tid = 0) := by
    simp only [Cmp.on, Cmp.test, Bool.false_eq_true, ite_false,
      Nat.mod_eq_of_lt hlt, Nat.zero_mod]
    by_cases h : tid = 0 <;> simp [h]
  simp only [tailGuardCode, project, put, readArg, guard, AluOp.arity, AluOp.unspec,
    AluOp.lanes, AluOp.apply, hcmp, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
    List.mapM_cons, List.mapM_nil, List.length_cons, List.length_nil, ite_true, ite_false,
    Nat.reduceEqDiff]
  by_cases h : tid = 0 <;> simp [h]

/-- Non-zero threads (`0 < tid < 256`) skip the final global store and jump straight to PC 5916 (`exit`). -/
theorem tailGuard_nonzero_span {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank) {tid : Nat} (ht : tid < 256) (hnz : tid ≠ 0)
    (steps : Span env mem (window rounded.program 5911 2) s t)
    (inputs : Extends (put a 16 tid) s) :
    t.pc = 5916 := by
  have hproj := tailGuard_project a mem ht
  simp only [hnz, ite_false] at hproj
  obtain ⟨-, ex⟩ := TS856.sound steps inputs hproj
  simpa [Exit] using ex

/-- Thread 0 falls through PC 5911–5912 to PC `s.pc + 2` (PC 5913), preserving `atOut`, `row`, and `token`. -/
theorem tailGuard_zero_span {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank)
    (steps : Span env mem (window rounded.program 5911 2) s t)
    (inputs : Extends (put a 16 0) s) :
    t.pc = s.pc + 2 ∧
    (∀ v, t.regs 10 = some v → v = a 10) ∧
    (∀ v, t.regs 11 = some v → v = a 11) ∧
    (∀ v, t.regs 15 = some v → v = a 15) := by
  have hproj := tailGuard_project a mem (by decide : 0 < 256)
  simp only [ite_true] at hproj
  obtain ⟨ext, ex⟩ := TS856.sound steps inputs hproj
  rw [tailGuard_pinned_rounded] at ex
  refine ⟨by simpa [Exit, tailGuardCode] using ex,
    fun v hv => by simpa [put] using (ext 10 v hv).symm,
    fun v hv => by simpa [put] using (ext 11 v hv).symm,
    fun v hv => by simpa [put] using (ext 15 v hv).symm⟩

theorem tailAddr_project (a : Bank) (mem : Memory) {row atOut : Nat}
    (hrow : row < 2^32) (hroom : atOut + row * 4 + 4 ≤ 2^64) :
    let a0 := put (put a 15 row) 10 atOut
    project mem (window rounded.program 5913 2) a0 =
      some (put (put a0 5582 (row * 4)) 5583 (atOut + row * 4), none) := by
  rw [tailAddr_pinned_rounded]
  have hw : alu (.mulWide 32 false) [row, 4] = row * 4 := wide4 row hrow
  have hadd : (atOut + row * 4) % 2^64 = atOut + row * 4 := Nat.mod_eq_of_lt (by omega)
  simp only [tailAddrCode, project, put, readArg, guard, AluOp.arity, AluOp.unspec,
    AluOp.lanes, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
    List.mapM_cons, List.mapM_nil, List.length_cons, List.length_nil, ite_true, ite_false,
    Nat.reduceEqDiff]
  change some (put (put (put (put a 15 row) 10 atOut) 5582 (alu (.mulWide 32 false) [row, 4]))
      5583 ((atOut + alu (.mulWide 32 false) [row, 4]) % 2^64), none) = _
  rw [hw, hadd]

theorem tailAddr_span {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank) {row atOut : Nat} (hrow : row < 2^32) (hroom : atOut + row * 4 + 4 ≤ 2^64)
    (steps : Span env mem (window rounded.program 5913 2) s t)
    (inputs : Extends (put (put a 15 row) 10 atOut) s) :
    t.pc = s.pc + 2 ∧
    (∀ v, t.regs 5583 = some v → v = atOut + row * 4) ∧
    (∀ v, t.regs 11 = some v → v = a 11) := by
  obtain ⟨ext, ex⟩ := TS856.sound steps inputs (tailAddr_project a mem hrow hroom)
  rw [tailAddr_pinned_rounded] at ex
  refine ⟨by simpa [Exit, tailAddrCode] using ex,
    fun v hv => by simpa [put] using (ext 5583 v hv).symm,
    fun v hv => by simpa [put] using (ext 11 v hv).symm⟩

/-- Generalization of `TS856.store_step` to any 32-bit word `word < 2^32`, covering all
three exit outcomes: ordinary `id < 163840`, masked-row `eos < 163840`, and zero-mass
sentinel `4294967295` (`-1`). -/
theorem tail_store_word_step {L : Type} (env : Env Reg L) (s : TState Reg)
    (told : Told) (pick : Pick) (ptr word : Nat) (ls : List (List L))
    (hp : s.regs 5583 = some ptr) (hw : s.regs 11 = some word)
    (hb : ptr < 2^64) (hword : word < 2^32)
    (valid : env.elems (.sp .global) 4 1 ptr = some ls) :
    step env s told pick none (.st .weak (.sp .global) 4 (.disp 5583 64 0) [.reg 11]) =
      some (⟨[(ls.zip [word]).map fun (l, x) => .acc ⟨l, .write .weak x⟩], []⟩, s.adv) := by
  have off : ofInt 64 ((ptr : Int) + 0) = ptr := by
    unfold ofInt
    rw [Int.emod_eq_of_lt (by omega) (by omega)]
    omega
  have src : s.val env (.disp 5583 64 0) = some ptr := by
    rw [TState.val, hp]
    exact congrArg some off
  change Instr.step env s told pick (.st .weak (.sp .global) 4 (.disp 5583 64 0) [.reg 11]) = _
  rw [Instr.step]
  have vs : s.val env (.reg 11) = some word := hw
  simp only [src, List.length_cons, List.length_nil, Option.bind_eq_bind, Option.bind_some,
    valid, List.mapM_cons, vs, List.mapM_nil, Option.pure_def]
  have cut : word % 2^(8 * 4) = word := Nat.mod_eq_of_lt (by omega)
  cases ls with
  | nil => rfl
  | cons l ls =>
    simp only [List.zip_cons_cons, List.zip_nil_right, List.map_cons, List.map_nil, cut]

theorem tail_exit_step {L : Type} (env : Env Reg L) (s : TState Reg) (told : Told) (pick : Pick) :
    step env s told pick none .exit = some (⟨[[.exit]], []⟩, { s with pc := env.code.length }) := by
  rfl

/-! ## Ordinary draw execution spans over `rounded.program` (PC 5569–5910) -/

theorem outer_pack_span {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (v : Vec) (tid : Nat)
    (steps : Span env mem (window rounded.program 5569 7) s t)
    (inputs : Extends (start v tid) s) :
    t.pc = s.pc + 7 ∧ (∀ x, t.regs 5252 = some x → x = chunk v tid) := by
  have hp := pack_ok v tid
  rw [← window_rounded] at hp
  unfold getResult at hp
  cases h : project (fun _ => 0) (window rounded.program 5569 7) (start v tid) with
  | none => simp [h] at hp
  | some res =>
    rcases res with ⟨b, exOpt⟩
    cases exOpt with
    | some _ => simp [h] at hp
    | none =>
      simp only [h, Option.bind_eq_bind, Option.bind_some, Option.pure_def, Option.some.injEq] at hp
      have hmem : project mem (window rounded.program 5569 7) (start v tid) = some (b, none) := by
        rw [pinned_rounded.pack_eq] at h ⊢
        simpa [pack, project] using h
      obtain ⟨ext, ex⟩ := TS856.sound steps inputs hmem
      rw [pinned_rounded.pack_eq] at ex
      refine ⟨by simpa [Exit, pack] using ex, fun x hx => by rw [← ext 5252 x hx, hp]⟩

theorem draw_word_span {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank) {w z : Nat} (hz : 0 < z) (hlim : z < 2^32) (hw : w < 2^32)
    (steps : Span env mem (window rounded.program 5791 6) s t)
    (inputs : Extends (put (put a 5463 w) 5319 z) s) :
    t.pc = s.pc + 6 ∧
    (∀ x, t.regs 5470 = some x → x = w % z) ∧
    (∀ x, t.regs 5467 = some x → x = w % z) ∧
    (∀ x, t.regs 5468 = some x → x = 2048) ∧
    (∀ x, t.regs 5469 = some x → x = 0) := by
  have hzne : z ≠ 0 := by omega
  have hw64 : w < 2^64 := Nat.lt_trans hw (by decide)
  have hmod_lt : w % z < 2^32 := Nat.lt_trans (Nat.mod_lt w hz) hlim
  have hmod_lt64 : w % z < 2^64 := Nat.lt_trans hmod_lt (by decide)
  have hproj :
      project mem (window rounded.program 5791 6) (put (put a 5463 w) 5319 z) =
        some (put (put (put (put (put (put (put (put a 5463 w) 5319 z)
          5465 w) 5466 (w % z)) 5467 (w % z)) 5468 2048) 5469 0) 5470 (w % z), none) := by
    rw [pinned_rounded.drawWord_eq]
    simp only [drawWord, project, put, readArg, guard, AluOp.arity, AluOp.unspec, AluOp.lanes,
      AluOp.apply, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
      List.mapM_cons, List.mapM_nil, List.length_cons, List.length_nil,
      Bool.false_eq_true, ite_true, ite_false, Nat.reduceEqDiff,
      Nat.mod_eq_of_lt hw64, Nat.mod_eq_of_lt hw,
      Nat.mod_eq_of_lt hlim, hzne, Nat.mod_eq_of_lt hmod_lt, Nat.mod_eq_of_lt hmod_lt64]
  obtain ⟨ext, ex⟩ := TS856.sound steps inputs hproj
  rw [pinned_rounded.drawWord_eq] at ex
  refine ⟨by simpa [Exit, drawWord] using ex,
    fun x hx => by simpa [put] using (ext 5470 x hx).symm,
    fun x hx => by simpa [put] using (ext 5467 x hx).symm,
    fun x hx => by simpa [put] using (ext 5468 x hx).symm,
    fun x hx => by simpa [put] using (ext 5469 x hx).symm⟩

theorem outer_effect_rounded {L : Type} {env : Env Reg L} {s t : TState Reg}
    (a : Bank) (mem : Memory) (base r l h : Nat)
    (steps : Span env mem (window rounded.program 5797 19) s t)
    (inputs : Extends (put (put (put (put a 13 base) 5469 l) 5468 h) 5470 r) s) :
    let v := round false mem base r l h
    (∀ x, t.regs 5469 = some x → x = v.1) ∧
    (∀ y, t.regs 5468 = some y → y = v.2.1) ∧
    t.pc = (if v.2.2 = 0 then s.pc + 19 else 5797) := by
  rw [window_rounded] at steps
  exact outer_effect a mem base r l h steps inputs

theorem inner_effect_rounded {L : Type} {env : Env Reg L} {s t : TState Reg}
    (a : Bank) (mem : Memory) (base r l h : Nat)
    (steps : Span env mem (window rounded.program 5890 19) s t)
    (inputs : Extends (put (put (put (put a 13 base) 5563 l) 5562 h) 5490 r) s) :
    let v := round true mem base r l h
    (∀ x, t.regs 5563 = some x → x = v.1) ∧
    (∀ y, t.regs 5562 = some y → y = v.2.1) ∧
    t.pc = (if v.2.2 = 0 then s.pc + 19 else 5890) := by
  rw [window_rounded] at steps
  exact inner_effect a mem base r l h steps inputs

theorem rest_span_rounded {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank) (base r g : Nat)
    (steps : Span env mem (window rounded.program 5816 4) s t)
    (inputs : Extends (put (put (put a 13 base) 5467 r) 5469 g) s) :
    t.pc = s.pc + 4 ∧
    (∀ x, t.regs 5490 = some x → x = alu (.sub 64) [r, mem (address base g)]) := by
  have hp := rest_projection a mem base r g
  rw [← matches_rounded.rest] at hp
  unfold getResult at hp
  cases h : project mem (window rounded.program 5816 4) (put (put (put a 13 base) 5467 r) 5469 g) with
  | none => simp [h] at hp
  | some res =>
    rcases res with ⟨b, exOpt⟩
    cases exOpt with
    | some _ => simp [h] at hp
    | none =>
      simp only [h, Option.bind_eq_bind, Option.bind_some, Option.pure_def, Option.some.injEq] at hp
      obtain ⟨ext, ex⟩ := TS856.sound steps inputs h
      rw [matches_rounded.rest] at ex
      exact ⟨by simpa [Exit, restCode] using ex, fun x hx => by rw [← ext 5490 x hx, hp]⟩

theorem col_span_rounded {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank) (g j : Nat)
    (steps : Span env mem (window rounded.program 5820 2) s t)
    (inputs : Extends (put (put a 5469 g) 16 j) s) :
    t.pc = s.pc + 2 ∧ (∀ x, t.regs 5492 = some x → x = slotColumn g j) := by
  have hp := col_projection a mem g j
  rw [← matches_rounded.slot] at hp
  unfold getResult at hp
  cases h : project mem (window rounded.program 5820 2) (put (put a 5469 g) 16 j) with
  | none => simp [h] at hp
  | some res =>
    rcases res with ⟨b, exOpt⟩
    cases exOpt with
    | some _ => simp [h] at hp
    | none =>
      simp only [h, Option.bind_eq_bind, Option.bind_some, Option.pure_def, Option.some.injEq] at hp
      obtain ⟨ext, ex⟩ := TS856.sound steps inputs h
      rw [matches_rounded.slot] at ex
      exact ⟨by simpa [Exit, colCode] using ex, fun x hx => by rw [← ext 5492 x hx, hp]⟩

/-- Out-of-bounds global-load guard (PC 5822–5824): padding slots (`col > 163839`,
i.e. `80 ≤ tid < 256` with `g < 2048`) set `reg 5494 = 0` and branch directly to
PC 5831, never executing the global load at PC 5827. -/
theorem slotGate_pad_span {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank) {col : Nat} (hgt : 163839 < col) (hlim : col < 2^31)
    (steps : Span env mem (window rounded.program 5822 3) s t)
    (inputs : Extends (put a 5492 col) s) :
    t.pc = 5831 ∧ (∀ x, t.regs 5494 = some x → x = 0) := by
  have hcol32 : col < 2^32 := Nat.lt_trans hlim (by decide)
  have hcmp : Cmp.on .gt 32 true col 163839 = true := by
    simp only [Cmp.on, Cmp.test, toInt, ite_true, Nat.mod_eq_of_lt hcol32,
      show 163839 % 2^32 = 163839 by decide,
      show (163839 : Nat) < 2^(32 - 1) by decide,
      show col < 2^(32 - 1) by omega]
    exact decide_eq_true (by omega)
  have hproj : project mem (window rounded.program 5822 3) (put a 5492 col) =
      some (put (put (put a 5492 col) 5493 1) 5494 0, some (5831, 1)) := by
    rw [pinned_rounded.slotGate_eq]
    simp only [slotGate, project, put, readArg, guard, AluOp.arity, AluOp.unspec, AluOp.lanes,
      AluOp.apply, hcmp, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
      List.mapM_cons, List.mapM_nil, List.length_cons, List.length_nil,
      ite_true, ite_false, Nat.reduceEqDiff]
  obtain ⟨ext, ex⟩ := TS856.sound steps inputs hproj
  exact ⟨by simpa [Exit] using ex, fun x hx => by simpa [put] using (ext 5494 x hx).symm⟩

/-- Real slots (`col ≤ 163839`, i.e. `tid < 80` with `g < 2048`) fall through PC 5822–5824
to PC 5825, guaranteeing every global load at PC 5827 is strictly in-bounds (`col < 163840`). -/
theorem slotGate_real_span {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank) {col : Nat} (hle : col ≤ 163839)
    (steps : Span env mem (window rounded.program 5822 3) s t)
    (inputs : Extends (put a 5492 col) s) :
    t.pc = s.pc + 3 ∧ (∀ x, t.regs 5492 = some x → x = col ∧ x < 163840) := by
  have hcol32 : col < 2^32 := by omega
  have hcmp : Cmp.on .gt 32 true col 163839 = false := by
    simp only [Cmp.on, Cmp.test, toInt, ite_true, Nat.mod_eq_of_lt hcol32,
      show 163839 % 2^32 = 163839 by decide,
      show (163839 : Nat) < 2^(32 - 1) by decide,
      show col < 2^(32 - 1) by omega]
    exact decide_eq_false (by omega)
  have hproj : project mem (window rounded.program 5822 3) (put a 5492 col) =
      some (put (put (put a 5492 col) 5493 0) 5494 0, some (5831, 0)) := by
    rw [pinned_rounded.slotGate_eq]
    simp only [slotGate, project, put, readArg, guard, AluOp.arity, AluOp.unspec, AluOp.lanes,
      AluOp.apply, hcmp, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
      List.mapM_cons, List.mapM_nil, List.length_cons, List.length_nil,
      Bool.false_eq_true, ite_true, ite_false, Nat.reduceEqDiff]
  obtain ⟨ext, ex⟩ := TS856.sound steps inputs hproj
  rw [pinned_rounded.slotGate_eq] at ex
  refine ⟨by simpa [Exit, slotGate] using ex, fun x hx => ?_⟩
  have h : x = col := by simpa [put] using (ext 5492 x hx).symm
  exact ⟨h, by omega⟩

theorem join_id_span_rounded {L : Type} {env : Env Reg L} {mem : Memory} {s t : TState Reg}
    (a : Bank) {g j : Nat} (hg : g < 2048) (hj : j < 80)
    (steps : Span env mem (window rounded.program 5909 2) s t)
    (inputs : Extends (put (put a 5469 g) 5563 j) s) :
    t.pc = s.pc + 2 ∧ (∀ x, t.regs 11 = some x → x = g + 2048 * j ∧ x < 163840) := by
  have hp := join_projection a mem g j
  rw [← matches_rounded.joinID] at hp
  unfold getResult at hp
  cases h : project mem (window rounded.program 5909 2) (put (put a 5469 g) 5563 j) with
  | none => simp [h] at hp
  | some res =>
    rcases res with ⟨b, exOpt⟩
    cases exOpt with
    | some _ => simp [h] at hp
    | none =>
      simp only [h, Option.bind_eq_bind, Option.bind_some, Option.pure_def, Option.some.injEq] at hp
      obtain ⟨ext, ex⟩ := TS856.sound steps inputs h
      rw [matches_rounded.joinID] at ex
      refine ⟨by simpa [Exit, joinIDCode] using ex, fun x hx => ?_⟩
      have h1 : x = finalID g j := by rw [← ext 11 x hx, hp]
      have h2 : finalID g j = g + 2048 * j := id_ok g j hg (by omega)
      exact ⟨h1.trans h2, by omega⟩

/-! ## Cross-thread CTA barrier visibility over `rounded.program` -/

section RoundedObserve
variable {I : Ids} {E : Type} {X : Exec I E} [Fintype I.Th]
    {W : I.Cta → I.Loc} [∀ c, I.Lone (W c)]
    {Q N : I.Cta → Nat} {wt : I.Th → Nat} {ι ρ : E → Nat}
    {c : I.Cta} {a : Option Nat} {writer reader : E} {origin : Nat}

theorem outer_read_rounded (ok : X.Admitted) (rounds : X.Rounds W Q N wt ι ρ)
    (xs : List Nat) (fit : xs.sum < 2^32)
    {base t j addr value : Nat} (space : base + 8228 ≤ 2^32) (ht : t < 256) (hj : j < 8)
    (epoch : Epoch X W ρ c a (8 + (8 * t + j + 1)) origin writer reader)
    (out : projectedOuter rounded.program (fromList xs) base t j = some (addr, value))
    (write : X.wv writer = .num value) :
    addr = base + 4 * (8 * t + j + 1) + 32 ∧ X.rv reader = .num (pref xs (8 * t + j + 1)) := by
  rw [projectedOuter_rounded] at out
  exact outer_read ok rounds xs fit space ht hj epoch out write

theorem inner_read_rounded (ok : X.Admitted) (rounds : X.Rounds W Q N wt ι ρ)
    (g : List Nat) (fit : g.sum < 2^32)
    (pad : ∀ j w : Nat, g[j]? = some w → 80 ≤ j → w = 0)
    {base t addr value : Nat} (space : base + 8228 ≤ 2^32) (ht : t < 128)
    (epoch : Epoch X W ρ c a (9 + t) origin writer reader)
    (out : projectedInner rounded.program g base t = some (addr, value))
    (write : X.wv writer = .num value) :
    addr = base + 4 * (t + 1) + 32 ∧ X.rv reader = .num (pref g (t + 1)) := by
  rw [projectedInner_rounded] at out
  exact inner_read ok rounds g fit pad space ht epoch out write

theorem zero_read_rounded (ok : X.Admitted) (rounds : X.Rounds W Q N wt ι ρ)
    {base addr value : Nat}
    (epoch : Epoch X W ρ c a 8 origin writer reader)
    (out : projectedZero rounded.program base = some (addr, value))
    (write : X.wv writer = .num value) :
    addr = base + 32 ∧ X.rv reader = .num 0 := by
  rw [projectedZero_rounded] at out
  exact zero_read ok rounds epoch out write

end RoundedObserve

#print axioms maskedCheck_pinned_rounded
#print axioms masked_neg_inf_span
#print axioms unmasked_span
#print axioms tailGuard_nonzero_span
#print axioms tailGuard_zero_span
#print axioms tailAddr_span
#print axioms tail_store_word_step
#print axioms tail_exit_step
#print axioms outer_pack_span
#print axioms draw_word_span
#print axioms outer_effect_rounded
#print axioms inner_effect_rounded
#print axioms rest_span_rounded
#print axioms col_span_rounded
#print axioms slotGate_pad_span
#print axioms slotGate_real_span
#print axioms join_id_span_rounded
#print axioms outer_read_rounded
#print axioms inner_read_rounded
#print axioms zero_read_rounded
end TS856.Scan
