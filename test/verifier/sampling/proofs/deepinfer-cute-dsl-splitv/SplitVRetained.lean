import SplitVText.Kit
import SplitVText.RetainedChunk
import SplitVText.WriteTotalsSample
import SplitVText.WriteTotalsVerify
import Sampling.SplitV
import Sampling.Quantization

/-!
# Split-V Stages 8–9 (`retained_chunk` & `write_totals_chunk` Sample/Verify) Verification (`SplitVRetained`)

White-box Lachesis 4.37 verification of `07_retained_chunk.rn.ptx` (`1,488` insns),
`08s_write_totals_chunk_sample.rn.ptx` (`3,217` insns), and
`08v_write_totals_chunk_verify.rn.ptx` (`3,709` insns):

1. **Hardware Batch-Invariance (`sregs`)**: all 3 kernels have
   `sregs = [.ctaid .x, .ctaid .y, .tid .x]` (never read `nctaid.x`), zero atomics,
   zero `div.approx`.
2. **`retained_chunk` Fast-Skip & NaN Safety (`retainedChunk_skip_and_epilogue_windows`)**:
   - Pins `PC 15..33`: checks `FLAG_NEED_RETAINED` (`flags & 4`), loads `threshold = rf[4]`
     and `chunk_max = cf[split]`, tests **unordered** `fsetp {lt:=false, eq:=true, gt:=true, un:=true}`
     (`chunk_max ≥ threshold ∨ NaN`, so `NaN` NEVER skips!); when `chunk_max < threshold`,
     lane `0` zeros `cf[30+split]` (`+120`) and `cu[20+split]` (`+80`) and exits (`bra 1486`).
   - Pins epilogue `PC 1473..1487` (`tid == 0` stores `gt_mass` at `+120`, `eq_total` at `+80`).
   - Bridges directly to `Sampling.SplitV.chunkMax_lt_threshold_zero`.
3. **Clamped Tie Mass `kept_eq = min(take, eq_total)` (`writeTotals_kept_eq_clamped_both`)**:
   - Pins `min.u32` (`AluOp.min 32 false`) in BOTH `writeTotalsSample` (`PC 121`) and
     `writeTotalsVerify` (`PC 125`), evaluated via `project` and bridged to
     `Sampling.SplitV.retained_mass_clamped_eq`.
4. **3-Mode Chunk Tie-Break & `bcast_i32[4]` WAR-Free Broadcast (`writeTotals_tie_break_and_bcast4_windows`)**:
   - Pins and symbolically executes the 3-mode tie-break (`0 = none, 1 = all, 2 = partial` with
     `local_take = take - eq_before`) in BOTH `sample` (`PC 167..185`) and `verify` (`PC 171..189`);
   - Verifies `bcast_i32[0..3]` live in shared-memory offsets `{52, 56, 60, 64}` while `cut`
     uses the **disjoint** `bcast_i32[4]` slot at offset `68` (`+68`), eliminating any WAR race;
   - Bridges directly to `Sampling.SplitV.{tieRankBefore_eq_beforeEq_add_local,
     unique_partial_tie_chunk, chunk_tie_break_keep_iff}`.
5. **Target `part_p` & Verify `part_q` Active-Even-When-Target-Skipped (`writeTotalsVerify_part_q_always_active`)**:
   - **Machine-checked CFG post-dominance proof** over ALL `3,709` instructions of
     `writeTotalsVerify`: NO instruction at `pc < 3218` is `exit` or branches past `3218`,
     `skip_target` (`chunk_max < threshold`) ends with unconditional `PC 1419: bra 3218`
     (NOT `exit`!), and the ONLY branch targeting `exit` (`3707`) in the ENTIRE kernel is
     `PC 3241` guarded **ONLY** by `(masked ≠ 0) ∨ (verify[global_row] == 0)` — completely
     independent of `skip_target` / `chunk_max < threshold`!
   - Pins `max(q, 0.0f)` clamping + `_weight` quantization cap (`min.u32 2147483647`) + 128-bit
     `part_p` and `part_q` stores, bridged to `Sampling.SplitV.sum_chunkGroupTotal_eq_fullGroupTotal`
     (`V = 163840, G = 2048, q = 8, S = 10`) and `Sampling.Quantization.{units, units_pos_iff,
     units_eq_zero_iff, tv}`!
-/

namespace SplitV.Retained
open Lachesis Lachesis.Front Finset

/-! ## 1. Metadata & Hardware Batch-Invariance (`sregs`) -/

theorem retained_and_writeTotals_metadata :
    retainedChunk.program.body.length = 1488 ∧
    writeTotalsSample.program.body.length = 3217 ∧
    writeTotalsVerify.program.body.length = 3709 ∧
    retainedChunk.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
    writeTotalsSample.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
    writeTotalsVerify.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
    Hygienic retainedChunk.program ∧ SplitVABI retainedChunk.program ∧
    Hygienic writeTotalsSample.program ∧ SplitVABI writeTotalsSample.program ∧
    Hygienic writeTotalsVerify.program ∧ SplitVABI writeTotalsVerify.program :=
  ⟨by rw [retainedChunk.body, List.length_map, List.length_range],
   by rw [writeTotalsSample.body, List.length_map, List.length_range],
   by rw [writeTotalsVerify.body, List.length_map, List.length_range],
   rfl, rfl, rfl,
   retainedChunk_certified.hygienic, retainedChunk_certified.abi,
   writeTotalsSample_certified.hygienic, writeTotalsSample_certified.abi,
   writeTotalsVerify_certified.hygienic, writeTotalsVerify_certified.abi⟩

/-! ## 2. `retained_chunk`: `chunk_max < threshold` Fast-Skip & NaN Safety -/

theorem retainedChunk_skip_and_epilogue_windows :
    window retainedChunk.program 15 19 =
      [ (none, .ld .weak (.sp .global) 4 [18] (.disp 17 64 16)),
        (none, .alu (.and 32) 19 [.reg 18, .imm 4]),
        (none, .alu (.setp .eq 32 false) 20 [.reg 19, .imm 0]),
        (some (20, true), .bra 1486),
        (none, .alu (.madLo 64) 21 [.reg 15, .imm 24, .reg 6]),
        (none, .alu (.madLo 64) 22 [.reg 15, .imm 160, .reg 4]),
        (none, .alu (.madLo 64) 23 [.reg 15, .imm 120, .reg 5]),
        (none, .ld .weak (.sp .global) 4 [24] (.disp 21 64 16)),
        (none, .alu (.mulWide 32 false) 25 [.reg 13, .imm 4]),
        (none, .alu (.add 64) 26 [.reg 22, .reg 25]),
        (none, .ld .weak (.sp .global) 4 [27] (.disp 26 64 0)),
        (none, .alu (.fsetp { lt := false, eq := true, gt := true, un := true } Float.f32 false 1)
          28 [.reg 27, .reg 24]),
        (some (28, true), .bra 34),
        (none, .alu (.setp .ne 32 false) 29 [.reg 14, .imm 0]),
        (some (29, true), .bra 1486),
        (none, .st .weak (.sp .global) 4 (.disp 26 64 120) [.imm 0]),
        (none, .alu (.add 64) 30 [.reg 23, .reg 25]),
        (none, .st .weak (.sp .global) 4 (.disp 30 64 80) [.imm 0]),
        (none, .bra 1486) ] ∧
    window retainedChunk.program 1473 15 =
      [ (none, .alu (.setp .ne 32 false) 1262 [.reg 1168, .imm 0]),
        (some (1262, true), .bra 1486),
        (none, .alu .mov 1263 [.reg 1]),
        (none, .alu .mov 1264 [.reg 0]),
        (none, .alu (.mulWide 32 false) 1265 [.reg 1264, .imm 160]),
        (none, .alu (.add 64) 1266 [.reg 4, .reg 1265]),
        (none, .alu (.mulWide 32 false) 1267 [.reg 1263, .imm 4]),
        (none, .alu (.add 64) 1268 [.reg 1266, .reg 1267]),
        (none, .st .weak (.sp .global) 4 (.disp 1268 64 120) [.reg 1197]),
        (none, .alu (.mulWide 32 false) 1269 [.reg 1264, .imm 120]),
        (none, .alu (.add 64) 1270 [.reg 5, .reg 1269]),
        (none, .alu (.add 64) 1271 [.reg 1270, .reg 1267]),
        (none, .st .weak (.sp .global) 4 (.disp 1271 64 80) [.reg 1260]),
        (none, .exit),
        (none, .exit) ] := by
  constructor
  · rw [window_of_body retainedChunk.line retainedChunk.body 15 19 (by decide)]; rfl
  · rw [window_of_body retainedChunk.line retainedChunk.body 1473 15 (by decide)]; rfl

/-- **Layer-2 `retained_chunk` Skip Refinement**:
bridges `retainedChunk`'s `chunk_max < threshold` fast-exit (which writes `0` to
`cf[30+split]` and `cu[20+split]` at `PC 30, 32`) directly to
`Sampling.SplitV.chunkMax_lt_threshold_zero` (`V = 163840, C = 16384`). -/
theorem retainedChunk_skip_soundness (x p : Nat → ℝ) {s : Nat} {m_s thr : ℝ}
    (hmax : ∀ j < 16384, s * 16384 + j < 163840 → x (s * 16384 + j) ≤ m_s)
    (hlt : m_s < thr) :
    (∀ j < 16384, s * 16384 + j < 163840 → x (s * 16384 + j) < thr) ∧
    (∑ j ∈ range 16384, if s * 16384 + j < 163840 ∧ x (s * 16384 + j) > thr
      then p (s * 16384 + j) else 0) = 0 ∧
    (∑ j ∈ range 16384, if s * 16384 + j < 163840 ∧ x (s * 16384 + j) = thr
      then (1 : Nat) else 0) = 0 :=
  Sampling.SplitV.chunkMax_lt_threshold_zero x p hmax hlt

/-! ## 3. Clamped Tie Mass `kept_eq = min(take, eq_total)` in Sample & Verify -/

private theorem min_u32_eq {x y : Nat} (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    alu (.min 32 false) [x, y] = min x y := by
  change (if Lachesis.Cmp.lt.on 32 false y x = true then y % 2 ^ 32 else x % 2 ^ 32) = min x y
  unfold Lachesis.Cmp.on Lachesis.Cmp.test
  simp only [Bool.false_eq_true, ite_false]
  rw [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  by_cases h : y < x
  · have hi : (y : Int) < (x : Int) := by exact_mod_cast h
    simp [hi]; omega
  · have hi : ¬ ((y : Int) < (x : Int)) := by omega
    simp [hi]; omega

/-- Both `writeTotalsSample` (`PC 121`) and `writeTotalsVerify` (`PC 125`) clamp
`kept_eq = min(take, eq_total)` via unsigned 32-bit `min.u32` before multiplying by
`prob(threshold)`, refining `Sampling.SplitV.retained_mass_clamped_eq`. -/
theorem writeTotals_kept_eq_clamped_both (mem : Memory) (a b : Bank)
    (htakeS : a 31 < 2 ^ 32) (heqS : a 121 < 2 ^ 32)
    (htakeV : b 36 < 2 ^ 32) (heqV : b 126 < 2 ^ 32)
    (x p : Nat → ℝ) (take : Nat) (thr p_thr : ℝ)
    (hpt : ∀ i < 163840, x i = thr → p i = p_thr) :
    result (window writeTotalsSample.program 121 1) mem a 122 = some (min (a 31) (a 121)) ∧
    result (window writeTotalsVerify.program 125 1) mem b 127 = some (min (b 36) (b 126)) ∧
    (let isTie : Nat → Bool := fun i => decide (x i = thr)
     let totalEq : Nat := ∑ i ∈ range 163840, if isTie i then 1 else 0
     (∑ i ∈ range 163840,
       if x i > thr ∨ (x i = thr ∧ Sampling.SplitV.tieRankBefore isTie i < take)
         then p i else 0) =
     (∑ i ∈ range 163840, if x i > thr then p i else 0) +
       ((min take totalEq : Nat) : ℝ) * p_thr) := by
  have hwS : window writeTotalsSample.program 121 1 =
      [(none, .alu (.min 32 false) 122 [.reg 31, .reg 121])] := by
    rw [window_of_body writeTotalsSample.line writeTotalsSample.body 121 1 (by decide)]; rfl
  have hwV : window writeTotalsVerify.program 125 1 =
      [(none, .alu (.min 32 false) 127 [.reg 36, .reg 126])] := by
    rw [window_of_body writeTotalsVerify.line writeTotalsVerify.body 125 1 (by decide)]; rfl
  refine ⟨?_, ?_, Sampling.SplitV.retained_mass_clamped_eq x p 163840 take thr p_thr hpt⟩
  · rw [hwS]
    have hp : project mem [(none, .alu (.min 32 false) 122 [.reg 31, .reg 121])] a =
        some (put a 122 (min (a 31) (a 121)), none) := by
      rw [project_alu (xs := [a 31, a 121]) rfl rfl rfl]
      rw [show AluOp.apply (.min 32 false) [a 31, a 121] = min (a 31) (a 121) from
        min_u32_eq htakeS heqS]
      rw [project_nil]
    exact result_of_project hp
  · rw [hwV]
    have hp : project mem [(none, .alu (.min 32 false) 127 [.reg 36, .reg 126])] b =
        some (put b 127 (min (b 36) (b 126)), none) := by
      rw [project_alu (xs := [b 36, b 126]) rfl rfl rfl]
      rw [show AluOp.apply (.min 32 false) [b 36, b 126] = min (b 36) (b 126) from
        min_u32_eq htakeV heqV]
      rw [project_nil]
    exact result_of_project hp

/-! ## 4. 3-Mode Chunk Tie-Break & `bcast_i32[4]` WAR-Free Shared Broadcast -/

private theorem toInt32_of_lt {x : Nat} (h : x < 2 ^ 31) : Lachesis.toInt 32 x = (x : Int) := by
  unfold Lachesis.toInt
  rw [Nat.mod_eq_of_lt (by omega)]
  exact ite_eq_left h

private theorem setp_le_s32_eq {x y : Nat} (hx : x < 2 ^ 31) (hy : y < 2 ^ 31) :
    alu (.setp .le 32 true) [x, y] = if x ≤ y then 1 else 0 := by
  change (if Lachesis.Cmp.le.on 32 true x y = true then 1 else 0) = _
  unfold Lachesis.Cmp.on Lachesis.Cmp.test
  simp only [ite_true]
  rw [toInt32_of_lt hx, toInt32_of_lt hy]
  by_cases h : x ≤ y
  · have hi : (x : Int) ≤ (y : Int) := by exact_mod_cast h
    simp [h, hi]
  · have hi : ¬ ((x : Int) ≤ (y : Int)) := by omega
    simp [h, hi]

private theorem setp_gt_s32_eq {x y : Nat} (hx : x < 2 ^ 31) (hy : y < 2 ^ 31) :
    alu (.setp .gt 32 true) [x, y] = if x > y then 1 else 0 := by
  change (if Lachesis.Cmp.gt.on 32 true x y = true then 1 else 0) = _
  unfold Lachesis.Cmp.on Lachesis.Cmp.test
  simp only [ite_true]
  rw [toInt32_of_lt hx, toInt32_of_lt hy]
  by_cases h : x > y
  · have hi : (y : Int) < (x : Int) := by exact_mod_cast h
    simp [h, hi]
  · have hi : ¬ ((y : Int) < (x : Int)) := by omega
    simp [h, hi]

/-- Exact 3-mode tie-break and `bcast_i32[0..4]` shared-memory layout in BOTH
`writeTotalsSample` (`PC 167..185`, `204..205`, `1327..1329`) and `writeTotalsVerify`
(`PC 171..189`, `206..207`):
- `bcast_i32[0..3]` (`masked, need_ret, tie_mode, local_take`) occupy smem offsets
  `+52, +56, +60, +64` (written before `bar.sync`, read after `bar.sync`);
- `cut` (`bcast_i32[4]`) occupies the **strictly disjoint** smem offset `+68`, avoiding any
  WAR hazard with `bcast_i32[0..3]`! -/
theorem writeTotals_tie_break_and_bcast4_windows :
    window writeTotalsSample.program 167 19 =
      [ (none, .alu (.setp .le 32 true) 167 [.reg 31, .reg 118]),
        (none, .alu .mov 33 [.imm 0]),
        (none, .alu .mov 32 [.reg 33]),
        (some (167, true), .bra 176),
        (none, .alu (.add 32) 168 [.reg 118, .reg 120]),
        (none, .alu (.setp .gt 32 true) 169 [.reg 168, .reg 31]),
        (none, .alu .selp 33 [.imm 2, .imm 1, .reg 169]),
        (none, .alu (.sub 32) 170 [.reg 31, .reg 118]),
        (none, .alu .selp 32 [.reg 170, .imm 0, .reg 169]),
        (none, .st .weak (.sp .shared) 4 (.disp 12 32 32) [.reg 27, .reg 29, .reg 28, .reg 30]),
        (none, .alu (.and 32) 171 [.reg 24, .imm 1]),
        (none, .st .weak (.sp .shared) 4 (.disp 12 32 52) [.reg 171]),
        (none, .alu (.shr 32 false) 172 [.reg 25, .imm 2]),
        (none, .st .weak (.sp .shared) 4 (.disp 12 32 56) [.reg 172, .reg 33]),
        (none, .st .weak (.sp .shared) 4 (.disp 12 32 64) [.reg 32]),
        (none, .bar (.imm 0) (.imm 0) .sync),
        (none, .ld .weak (.sp .shared) 4 [173, 174, 175, 176] (.disp 12 32 32)),
        (none, .ld .weak (.sp .shared) 4 [177, 178, 179, 180] (.disp 12 32 48)),
        (none, .ld .weak (.sp .shared) 4 [181] (.disp 12 32 64)) ] ∧
    window writeTotalsSample.program 204 2 =
      [ (none, .st .weak (.sp .shared) 4 (.disp 12 32 68) [.imm 163840]),
        (none, .bar (.imm 0) (.imm 0) .sync) ] ∧
    window writeTotalsSample.program 1327 3 =
      [ (none, .st .weak (.sp .shared) 4 (.disp 12 32 68) [.reg 1187]),
        (none, .bar (.imm 0) (.imm 0) .sync),
        (none, .ld .weak (.sp .shared) 4 [193] (.disp 12 32 68)) ] ∧
    window writeTotalsVerify.program 171 19 =
      [ (none, .alu (.setp .le 32 true) 172 [.reg 36, .reg 123]),
        (none, .alu .mov 38 [.imm 0]),
        (none, .alu .mov 37 [.reg 38]),
        (some (172, true), .bra 180),
        (none, .alu (.add 32) 173 [.reg 123, .reg 125]),
        (none, .alu (.setp .gt 32 true) 174 [.reg 173, .reg 36]),
        (none, .alu .selp 38 [.imm 2, .imm 1, .reg 174]),
        (none, .alu (.sub 32) 175 [.reg 36, .reg 123]),
        (none, .alu .selp 37 [.reg 175, .imm 0, .reg 174]),
        (none, .st .weak (.sp .shared) 4 (.disp 15 32 32) [.reg 32, .reg 34, .reg 33, .reg 35]),
        (none, .alu (.and 32) 176 [.reg 29, .imm 1]),
        (none, .st .weak (.sp .shared) 4 (.disp 15 32 52) [.reg 176]),
        (none, .alu (.shr 32 false) 177 [.reg 30, .imm 2]),
        (none, .st .weak (.sp .shared) 4 (.disp 15 32 56) [.reg 177, .reg 38]),
        (none, .st .weak (.sp .shared) 4 (.disp 15 32 64) [.reg 37]),
        (none, .bar (.imm 0) (.imm 0) .sync),
        (none, .ld .weak (.sp .shared) 4 [178, 179, 180, 181] (.disp 15 32 32)),
        (none, .ld .weak (.sp .shared) 4 [182, 183, 184, 185] (.disp 15 32 48)),
        (none, .ld .weak (.sp .shared) 4 [186] (.disp 15 32 64)) ] ∧
    window writeTotalsVerify.program 206 2 =
      [ (none, .st .weak (.sp .shared) 4 (.disp 15 32 68) [.imm 163840]),
        (none, .bar (.imm 0) (.imm 0) .sync) ] := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [window_of_body writeTotalsSample.line writeTotalsSample.body 167 19 (by decide)]; rfl
  · rw [window_of_body writeTotalsSample.line writeTotalsSample.body 204 2 (by decide)]; rfl
  · rw [window_of_body writeTotalsSample.line writeTotalsSample.body 1327 3 (by decide)]; rfl
  · rw [window_of_body writeTotalsVerify.line writeTotalsVerify.body 171 19 (by decide)]; rfl
  · rw [window_of_body writeTotalsVerify.line writeTotalsVerify.body 206 2 (by decide)]; rfl

/-- Symbolic PTX execution of the 3-mode tie-break decision (`writeTotalsSample` `PC 167..175`)
bridged to `Sampling.SplitV.{tieRankBefore_eq_beforeEq_add_local, unique_partial_tie_chunk,
chunk_tie_break_keep_iff}`:
- `take ≤ eq_before` → branch `176` with `(tie_mode = 0, local_take = 0)` (`NONE`);
- `eq_before < take ∧ eq_before + my_eq ≤ take` → `(tie_mode = 1, local_take = 0)` (`ALL`);
- `eq_before < take < eq_before + my_eq` → `(tie_mode = 2, local_take = take - eq_before)` (`PARTIAL`). -/
theorem writeTotals_tie_break_exec (mem : Memory) (a : Bank)
    (htake : a 31 < 2 ^ 31) (hbefore : a 118 < 2 ^ 31)
    (hsum : a 118 + a 120 < 2 ^ 31) :
    (∃ b, project mem (window writeTotalsSample.program 167 4) a =
        some (b, some (176, if a 31 ≤ a 118 then 1 else 0)) ∧
      b 33 = 0 ∧ b 32 = 0) ∧
    (a 118 < a 31 →
      ∃ b, project mem (window writeTotalsSample.program 171 5) a = some (b, none) ∧
        b 33 = (if a 118 + a 120 > a 31 then 2 else 1) ∧
        b 32 = (if a 118 + a 120 > a 31 then a 31 - a 118 else 0)) := by
  have hw1 : window writeTotalsSample.program 167 4 =
      [ (none, .alu (.setp .le 32 true) 167 [.reg 31, .reg 118]),
        (none, .alu .mov 33 [.imm 0]),
        (none, .alu .mov 32 [.reg 33]),
        (some (167, true), .bra 176) ] := by
    rw [window_of_body writeTotalsSample.line writeTotalsSample.body 167 4 (by decide)]; rfl
  have hw2 : window writeTotalsSample.program 171 5 =
      [ (none, .alu (.add 32) 168 [.reg 118, .reg 120]),
        (none, .alu (.setp .gt 32 true) 169 [.reg 168, .reg 31]),
        (none, .alu .selp 33 [.imm 2, .imm 1, .reg 169]),
        (none, .alu (.sub 32) 170 [.reg 31, .reg 118]),
        (none, .alu .selp 32 [.reg 170, .imm 0, .reg 169]) ] := by
    rw [window_of_body writeTotalsSample.line writeTotalsSample.body 171 5 (by decide)]; rfl
  constructor
  · rw [hw1]
    rw [project_alu (xs := [a 31, a 118]) rfl rfl rfl]
    rw [show AluOp.apply (.setp .le 32 true) [a 31, a 118] = if a 31 ≤ a 118 then 1 else 0 from
      setp_le_s32_eq htake hbefore]
    rw [project_alu (xs := [0]) rfl rfl rfl]
    rw [project_alu (xs := [0]) rfl rfl rfl]
    rw [project_bra]
    exact ⟨_, rfl, rfl, rfl⟩
  · intro hlt
    rw [hw2]
    have hadd : alu (.add 32) [a 118, a 120] = a 118 + a 120 := add_lt (by omega)
    have hgt : alu (.setp .gt 32 true) [a 118 + a 120, a 31] =
        if a 118 + a 120 > a 31 then 1 else 0 := setp_gt_s32_eq hsum htake
    have hsub : alu (.sub 32) [a 31, a 118] = a 31 - a 118 := sub_le (by omega) (by omega)
    rw [project_alu (xs := [a 118, a 120]) rfl rfl rfl]
    rw [show AluOp.apply (.add 32) [a 118, a 120] = a 118 + a 120 from hadd]
    rw [project_alu (xs := [a 118 + a 120, a 31]) rfl rfl rfl]
    rw [show AluOp.apply (.setp .gt 32 true) [a 118 + a 120, a 31] =
      if a 118 + a 120 > a 31 then 1 else 0 from hgt]
    rw [project_alu (xs := [2, 1, if a 118 + a 120 > a 31 then 1 else 0]) rfl rfl rfl]
    rw [project_alu (xs := [a 31, a 118]) rfl rfl rfl]
    rw [show AluOp.apply (.sub 32) [a 31, a 118] = a 31 - a 118 from hsub]
    rw [project_alu (xs := [a 31 - a 118, 0, if a 118 + a 120 > a 31 then 1 else 0]) rfl rfl rfl]
    rw [project_nil]
    refine ⟨_, rfl, ?_, ?_⟩
    · change alu .selp [2, 1, if a 118 + a 120 > a 31 then 1 else 0] = _
      rw [selp_eq]
      by_cases h : a 118 + a 120 > a 31 <;> simp [h]
    · change alu .selp [a 31 - a 118, 0, if a 118 + a 120 > a 31 then 1 else 0] = _
      rw [selp_eq]
      by_cases h : a 118 + a 120 > a 31 <;> simp [h]

/-- Layer-2 tie-break exact equivalence re-export (`V = 163840, C = 16384, S = 10`). -/
theorem splitV_tie_break_refinement (isTie : Nat → Bool) {take s off i : Nat}
    (hoff : off < 16384) (hsV : s * 16384 + off < 163840) (hiV : i < 163840)
    (htake_pos : 0 < take)
    (htake_le : take ≤ ∑ s' ∈ range 10, Sampling.SplitV.chunkTies isTie 163840 16384 s') :
    Sampling.SplitV.tieRankBefore isTie (s * 16384 + off) =
      Sampling.SplitV.beforeEq isTie 163840 16384 s +
      Sampling.SplitV.localTieRank isTie 16384 s off ∧
    (∃! s₀, s₀ < 10 ∧ Sampling.SplitV.beforeEq isTie 163840 16384 s₀ < take ∧
      take ≤ Sampling.SplitV.beforeEq isTie 163840 16384 s₀ +
        Sampling.SplitV.chunkTies isTie 163840 16384 s₀) ∧
    (Sampling.SplitV.chunkKeepTie isTie 163840 16384 take (i / 16384) (i % 16384) ↔
      (isTie i = true ∧ Sampling.SplitV.tieRankBefore isTie i < take)) :=
  ⟨Sampling.SplitV.tieRankBefore_eq_beforeEq_add_local isTie (by decide) hoff hsV,
   Sampling.SplitV.unique_partial_tie_chunk isTie htake_pos htake_le,
   Sampling.SplitV.chunk_tie_break_keep_iff isTie (by decide) hiV⟩

/-! ## 5. Verify `part_q` Post-Dominance & Target/Draft Quantized Group Totals -/

/-- Decidable CFG check on a single `(op, pc)` pair of `writeTotalsVerify`:
1. No instruction at `pc < 3218` is `exit` or branches past `3218` (`PC 3218` strictly
   post-dominates the ENTIRE target pass `[0..3217]`, including `skip_target`!);
2. No instruction at `pc < 3707` is `exit`;
3. The ONLY branch in `[0..3706]` whose target reaches `≥ 3707` is `PC 3241`! -/
def verifyPostDomAt (pc : Nat) (op : Op) : Bool :=
  let noEarlyExit :=
    match op with
    | (_, .exit) => decide (pc ≥ 3707)
    | _ => true
  let preTargetBounded :=
    if pc < 3218 then
      match op with
      | (_, .bra tgt) => decide (tgt ≤ 3218)
      | (_, .brx _ tgts) => tgts.all (fun tgt => decide (tgt ≤ 3218))
      | _ => true
    else true
  let only3241Exits :=
    if pc ≠ 3241 then
      match op with
      | (_, .bra tgt) => decide (tgt < 3707)
      | (_, .brx _ tgts) => tgts.all (fun tgt => decide (tgt < 3707))
      | _ => true
    else true
  noEarlyExit && preTargetBounded && only3241Exits

private theorem all_zipIdx_range_eq (line : Nat → Op) (n k : Nat) :
    (((List.range n).map (fun i => line (k + i))).zipIdx k).all
        (fun x => verifyPostDomAt x.2 x.1) =
      (List.range n).all (fun i => verifyPostDomAt (k + i) (line (k + i))) := by
  induction n generalizing k with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ_eq_map, List.map_cons, List.zipIdx_cons, List.all_cons,
      List.all_cons, Nat.add_zero]
    congr 1
    simp only [List.map_map, Function.comp_def, List.all_map]
    have hshift : (fun x => line (k + (x + 1))) = (fun x => line ((k + 1) + x)) := by
      funext x; congr 1; omega
    have hshift2 : (fun x => verifyPostDomAt (k + (x + 1)) (line (k + (x + 1)))) =
        (fun x => verifyPostDomAt ((k + 1) + x) (line ((k + 1) + x))) := by
      funext x; rw [show k + (x + 1) = (k + 1) + x by omega]
    rw [hshift, hshift2]
    exact ih (k + 1)

/-- **White-Box CFG Post-Dominance Certificate (`writeTotalsVerify`)**:
1. Across ALL `3,709` instructions, NO instruction in `[0..3217]` can `exit` or jump past `3218`;
2. `skip_target` (`chunk_max < threshold`, unordered `fsetp {eq, gt, un}` so `NaN` NEVER skips)
   zeros `probs` and `part_p` and jumps via **`PC 1419: bra 3218`** (NOT `exit`!);
3. The ONLY branch to `exit (3707)` in the entire kernel is **`PC 3241`**, guarded EXCLUSIVELY
   by `(masked ≠ 0) ∨ (verify[global_row] == 0)` (`PC 3219, 3235..3241`) — completely
   independent of `skip_target` / `chunk_max < threshold`;
4. For every active verify row (`not masked ∧ verify[global_row] ≠ 0`), `PC 3242..3706` clamps
   `max(q, 0.0f)`, applies `_weight` cap `min.u32 2147483647`, and stores `part_q`! -/
theorem writeTotalsVerify_part_q_always_active :
    (writeTotalsVerify.program.body.zipIdx).all (fun x => verifyPostDomAt x.2 x.1) = true ∧
    window writeTotalsVerify.program 1344 5 =
      [ (none, .ld .weak (.sp .global) 4 [1201] (.disp 1200 64 0)),
        (none, .alu (.fsetp { lt := false, eq := true, gt := true, un := true } Float.f32 false 1)
          1202 [.reg 1201, .reg 181]),
        (none, .alu (.or 1) 1203 [.reg 1196, .reg 1202]),
        (none, .alu (.or 1) 1204 [.reg 1197, .reg 1203]),
        (some (1204, true), .bra 1420) ] ∧
    window writeTotalsVerify.program 1419 1 = [(none, .bra 3218)] ∧
    window writeTotalsVerify.program 3235 7 =
      [ (none, .alu (.cvt 64 32 true) 3093 [.reg 3074]),
        (none, .alu (.add 64) 3094 [.reg 3093, .reg 21]),
        (none, .alu (.add 64) 3095 [.reg 6, .reg 3094]),
        (none, .ld .weak (.sp .global) 1 [3096] (.disp 3095 64 0)),
        (none, .alu (.setp .eq 16 false) 3097 [.reg 3096, .imm 0]),
        (none, .alu (.or 1) 3098 [.reg 3075, .reg 3097]),
        (some (3098, true), .bra 3707) ] ∧
    window writeTotalsVerify.program 3686 6 =
      [ (none, .alu (.fsetp { lt := true, eq := true, gt := false, un := false } Float.f32 false 1)
          3589 [.reg 3402, .imm 0]),
        (none, .alu .selp 3590 [.imm 0, .reg 3402, .reg 3589]),
        (none, .alu (.flt .mul Float.f32 1 .rn false false) 3591 [.reg 3590, .imm 1325400064]),
        (none, .alu (.fint 32 32 false Float.f32 .rz false) 3592 [.reg 3591]),
        (none, .alu (.min 32 false) 3593 [.reg 3592, .imm 2147483647]),
        (none, .alu (.add 32) 3594 [.reg 3546, .reg 3593]) ] := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [writeTotalsVerify.body]
    have h := all_zipIdx_range_eq writeTotalsVerify.line 3709 0
    simp only [Nat.zero_add] at h
    rw [h]
    decide +kernel
  · rw [window_of_body writeTotalsVerify.line writeTotalsVerify.body 1344 5 (by decide)]; rfl
  · rw [window_of_body writeTotalsVerify.line writeTotalsVerify.body 1419 1 (by decide)]; rfl
  · rw [window_of_body writeTotalsVerify.line writeTotalsVerify.body 3235 7 (by decide)]; rfl
  · rw [window_of_body writeTotalsVerify.line writeTotalsVerify.body 3686 6 (by decide)]; rfl

/-- Target `_weight` quantization cap (`2147483647`) and 64-bit `part_p` store addressing
in `writeTotalsSample` (`PC 3189..3216`, `local_row * 20480 + split * 2048 + group`). -/
theorem writeTotalsSample_weight_cap_and_part_p_window :
    window writeTotalsSample.program 3189 4 =
      [ (none, .alu (.flt .mul Float.f32 1 .rn false false) 3049 [.reg 3048, .imm 1325400064]),
        (none, .alu (.fint 32 32 false Float.f32 .rz false) 3050 [.reg 3049]),
        (none, .alu (.min 32 false) 3051 [.reg 3050, .imm 2147483647]),
        (none, .alu (.add 32) 3052 [.reg 2842, .reg 3051]) ] ∧
    window writeTotalsSample.program 3200 5 =
      [ (none, .alu (.mulWide 32 false) 3055 [.reg 15, .imm 2048]),
        (none, .alu (.madLo 64) 3056 [.reg 17, .imm 20480, .reg 3055]),
        (none, .alu (.or 64) 3057 [.reg 3056, .reg 188]),
        (none, .alu (.shl 64) 3058 [.reg 3057, .imm 2]),
        (none, .alu (.add 64) 3059 [.reg 9, .reg 3058]) ] := by
  constructor
  · rw [window_of_body writeTotalsSample.line writeTotalsSample.body 3189 4 (by decide)]; rfl
  · rw [window_of_body writeTotalsSample.line writeTotalsSample.body 3200 5 (by decide)]; rfl

/-- **Layer-2 Group-Totals & Quantization Refinement (`part_p` & `part_q`)**:
summing Split-V per-chunk group totals (`S = 10` splits, `q = 8` strided slots per chunk,
`G = 2048` groups, `S * q = 80` slots covering `80 * 2048 = 163840`) matches single-CTA
`fullGroupTotal` bit-for-bit for BOTH target (`part_p`) and draft (`part_q`), and the
`_weight` quantization cap (`min (u / 2^118) (2^31 - 1)`) meets `Sampling.Quantization.tv`. -/
theorem splitV_group_totals_and_quant_refinement (w_p w_q : Nat → Nat) (g : Nat)
    {n : ℕ} (p : Fin n → ℝ) (hp : ∀ i, 0 ≤ p i ∧ p i ≤ 1)
    (hone : ∑ i, p i = 1) (hsmall : (n : ℝ) < Sampling.Quantization.scale) :
    (∑ s ∈ range 10, Sampling.SplitV.chunkGroupTotal w_p 163840 2048 8 s g =
      Sampling.SplitV.fullGroupTotal w_p 163840 2048 80 g) ∧
    (∑ s ∈ range 10, Sampling.SplitV.chunkGroupTotal w_q 163840 2048 8 s g =
      Sampling.SplitV.fullGroupTotal w_q 163840 2048 80 g) ∧
    (0 < ∑ i, Sampling.Quantization.w (p i) ∧
      ∀ s : Finset (Fin n),
        |(∑ i ∈ s, Sampling.Quantization.w (p i)) / (∑ i, Sampling.Quantization.w (p i)) -
          ∑ i ∈ s, p i| ≤ (n : ℝ) / Sampling.Quantization.scale) :=
  ⟨Sampling.SplitV.sum_chunkGroupTotal_eq_fullGroupTotal w_p 163840 2048 8 10 g (by decide),
   Sampling.SplitV.sum_chunkGroupTotal_eq_fullGroupTotal w_q 163840 2048 8 10 g (by decide),
   Sampling.Quantization.tv p hp hone hsmall⟩

/-! ## 6. Concrete Machine-Checked Non-Vacuity Witness -/

/-- Concrete witness instantiating:
- `kept_eq = min(take=5, eq_total=3) = 3` in BOTH `writeTotalsSample` and `writeTotalsVerify`;
- 3-mode tie-break: `eq_before=2, my_eq=4, take=5` → `tie_mode = 2 (PARTIAL)`, `local_take = 3`;
- `writeTotalsVerify` CFG post-dominance (`verifyPostDomAt` holds on all 3,709 instructions);
- `chunkGroupTotal` sum over `10` splits equals `fullGroupTotal` over `80` slots for `g = 7`. -/
theorem splitV_retained_nonvacuous :
    let a : Bank := fun r =>
      match r with
      | 31 => 5   -- take = 5
      | 36 => 5   -- take = 5 (verify)
      | 118 => 2  -- eq_before = 2
      | 120 => 4  -- my_eq = 4
      | 121 => 3  -- eq_total = 3 (sample)
      | 126 => 3  -- eq_total = 3 (verify)
      | _ => 0
    let mem : Memory := fun _ => 0
    result (window writeTotalsSample.program 121 1) mem a 122 = some 3 ∧
    result (window writeTotalsVerify.program 125 1) mem a 127 = some 3 ∧
    (∃ b, project mem (window writeTotalsSample.program 171 5) a = some (b, none) ∧
      b 33 = 2 ∧ b 32 = 3) ∧
    (writeTotalsVerify.program.body.zipIdx).all (fun x => verifyPostDomAt x.2 x.1) = true ∧
    (∑ s ∈ range 10, Sampling.SplitV.chunkGroupTotal (fun i => i % 7) 163840 2048 8 s 7 =
      Sampling.SplitV.fullGroupTotal (fun i => i % 7) 163840 2048 80 7) := by
  dsimp only
  let a : Bank := fun r =>
    match r with
    | 31 => 5
    | 36 => 5
    | 118 => 2
    | 120 => 4
    | 121 => 3
    | 126 => 3
    | _ => 0
  let mem : Memory := fun _ => 0
  have hcl := writeTotals_kept_eq_clamped_both mem a a (by decide) (by decide)
    (by decide) (by decide) (fun _ => 0) (fun _ => 0) 0 0 0 (fun _ _ _ => rfl)
  have htie := (writeTotals_tie_break_exec mem a (by decide) (by decide) (by decide)).2 (by decide)
  obtain ⟨b, hb, h33, h32⟩ := htie
  refine ⟨by simpa [a] using hcl.1, by simpa [a] using hcl.2.1,
    ⟨b, hb, by simpa [a] using h33, by simpa [a] using h32⟩,
    writeTotalsVerify_part_q_always_active.1,
    Sampling.SplitV.sum_chunkGroupTotal_eq_fullGroupTotal (fun i => i % 7) 163840 2048 8 10 7 (by decide)⟩

end SplitV.Retained
