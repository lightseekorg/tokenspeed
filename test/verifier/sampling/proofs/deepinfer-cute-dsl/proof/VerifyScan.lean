import VerifyPTX
import FilterQuant
import ScanPTX
import ScanStores

/-!
# Slice C1: Draft Totals, Draft CDF Scan, 64-Bit Philox `wide=True` & `px`/`qx` Guard

Proves directly on `verifyRounded.program` (`verify.rn.ptx`, `unfused = 0`):
1. `verifyGate` (`PC 5648..5652`): `zp == 0` sets `token = -1` (`0xFFFFFFFF`) and exits to `6829`;
   otherwise `active ≠ 0` branches to `_verify` (`PC 5909`).
2. `_draft_totals` (`PC 5947..5951`): clamps `v ≤ 0` to `0`, quantizes via `_weight` (`≤ 0x7FFFFFFF`),
   and bounds total draft mass `Zq ≤ 3,000,000,000 < 2^32`.
3. Draft `_cdf` (`PC 6150..6222`): 256-thread two-level CTA scan writing `cq[0] = 0` at `base + 8228`,
   `cq[8*t + j + 1] = pref draft_groups (8*t + j + 1)` at `base + 8228 + 4*(8*t + j + 1)`, and
   returning `Zq = draft_groups.sum` in `r5915`.
4. `px`, `qx`, and NVCC's `raw_q == 0` optimization (`PC 6226..6238`):
   - `px = _weight(p[x]) * zq ≤ 3e9 * (2^31 - 1) < 2^63` (zero signed/unsigned 64-bit overflow),
   - `qx = _weight(q[x]) * zp ≤ 3e9 * (2^31 - 1) < 2^63`,
   - Under `0 < zp ≤ 3e9`, `raw_q == 0 ↔ qx == 0 ↔ toInt 64 qx ≤ 0` (soundness of `PC 6236`).
5. 64-bit Philox `wide=True` (`PC 6239..6241`, `PC 6372..6381`):
   - `seq = pos * 3 + 2` (disjoint from ordinary `3 * pos` for all `pos`),
   - `cutoff = (2^64 - 1) - (2^64 - 1) % qx = ((2^64 - 1) / qx) * qx`, `0 < cutoff ≤ 2^64 - 1`,
   - Both the 32-bit fast-path and 64-bit `rem` branches compute exact `word % qx < qx`.
6. Acceptance / invalid-proposal branches (`PC 6382..6387` + `PC 6828`):
   - `qx = 0 → s = 2^64 - 1` (`toInt 64 s = -1 < 0`) → `token = -1`, `ok = 0`,
   - `0 ≤ s < px` → `token = x`, `ok = 1`,
   - `px ≤ s < qx` → enters pairing fallback with `ok = 0`.
-/

namespace TS856.Verify
open Lachesis Lachesis.Front TwoLevel TS856.Filter TS856.Scan
set_option maxRecDepth 120000
set_option maxHeartbeats 24000000

/-! ## 1. Verify entry gate (`PC 5648..5652`) -/

/-- When `zp = 0` (`r5327 = 0`), `PC 5648..5650` sets `token = -1` (`r15 = 0xFFFFFFFF`)
    and branches to tail store `PC 6829`. -/
theorem verifyGate_zero_zp (a : Bank) :
    (evalAluBra (window verifyRounded.program 5648 3) (put a 5327 0)).map
        (fun r => (r.1 15, r.2)) = some (4294967295, some (6829, 1)) := by
  have hw : window verifyRounded.program 5648 3 = verifyGate.take 3 := by
    have h := pinned.verifyGate_eq
    unfold window at h ⊢
    have h2 : (verifyRounded.program.body.drop 5648).take 3 =
        ((verifyRounded.program.body.drop 5648).take 5).take 3 := by
      rw [List.take_take]; rfl
    rw [h2, h]
  rw [hw]
  rfl

/-- When `zp > 0`, `PC 5651..5652` branches to `_verify` (`PC 5909`) iff `active ≠ 0` (`r29 % 2^16 ≠ 0`). -/
theorem verifyGate_active_branch (a : Bank) (active : Nat) (ha : active < 2 ^ 16) :
    (evalAluBra (window verifyRounded.program 5651 2) (put a 29 active)).map Prod.snd =
      some (some (5909, if active = 0 then 0 else 1)) := by
  have hw : window verifyRounded.program 5651 2 = verifyGate.drop 3 := by
    have h := pinned.verifyGate_eq
    unfold window at h ⊢
    have h2 : (verifyRounded.program.body.drop 5651).take 2 =
        ((verifyRounded.program.body.drop 5648).take 5).drop 3 := by
      rw [List.drop_take, List.drop_drop]
    rw [h2, h]
  rw [hw]
  have hcmp : (AluOp.setp .ne 16 false).apply [active, 0] = if active = 0 then 0 else 1 := by
    change (if Cmp.on .ne 16 false active 0 then 1 else 0) = _
    unfold Cmp.on Cmp.test
    simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt ha, Nat.zero_mod]
    by_cases h : active = 0
    · simp [h]
    · have hne : ((active : Int) == ((0 : Nat) : Int)) = false := beq_false_of_ne (by omega)
      simp only [bne, hne, Bool.not_false, ite_true, h, ite_false]
  change (evalAluBra
      [(none, .alu (.setp .ne 16 false) 5334 [.reg 29, .imm 0]),
       (some (5334, true), .bra 5909)] (put a 29 active)).map Prod.snd = _
  rw [evalAluBra_step _ _ _ _ _ [active, 0] (by simp [readArg, put]) rfl rfl]
  rw [hcmp]
  simp [evalAluBra, put]

/-! ## 2. Draft weight clamping (`PC 5947..5951`) -/

/-- Exact Lachesis `AluOp.apply` semantics of `_draft_totals` element weight:
    `clamped = (v ≤ 0.0f ? 0.0f : v)`, then `_weight(clamped)`. -/
def draftWeightPTX (b : Nat) : Nat :=
  let leZ := alu (.fsetp { lt := true, eq := true, gt := false, un := false } Float.f32 false 1) [b, 0]
  let clamped := alu .selp [0, b, leZ]
  weightPTX clamped

/-- Universal cap: draft element weight NEVER exceeds `2^31 - 1`. -/
theorem draftWeightPTX_cap (b : Nat) : draftWeightPTX b ≤ 2147483647 :=
  weightPTX_cap _

/-- Negative infinity (loader padding on short tiles) maps to `0`. -/
theorem draftWeightPTX_neg_inf : draftWeightPTX 4286578688 = 0 := rfl

/-- On any nonnegative finite `b ≤ 1.0f`, `draftWeightPTX b = weightPTX b = specUnits (f32Units b)`. -/
theorem draftWeightPTX_nonneg (b : Nat) (hb : b ≤ 1065353216) :
    draftWeightPTX b = specUnits (f32Units b) := by
  unfold draftWeightPTX
  by_cases hz : b = 0
  · subst hz; rfl
  · have hnotle : alu (.fsetp { lt := true, eq := true, gt := false, un := false } Float.f32 false 1) [b, 0] = 0 := by
      unfold alu AluOp.apply Float.Rel.holds
      have hzero : Float.f32.ex false 0 = Float.Ex.num false 0 1 (-149) := rfl
      rw [hzero, f32_ex_of_finite_nonneg b (by omega)]
      unfold Float.Ex.cmp Float.Ex.over
      simp only [Bool.false_eq_true, ite_false, Nat.zero_mul, Nat.cast_zero, mul_zero]
      set sig := if b / 2 ^ 23 = 0 then b % 2 ^ 23 else 2 ^ 23 + b % 2 ^ 23
      have hsig_pos : 0 < sig := by
        dsimp only [sig]; by_cases he : b / 2 ^ 23 = 0 <;> simp only [he, ite_true, ite_false] <;> omega
      have hval_pos : (0 : Int) < (1 : Int) * ((sig * 1 * 2 ^ ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) -
          min ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150)) (-149)).toNat : Nat) : Int) := by
        have h2p : 0 < 2 ^ ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) -
            min ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150)) (-149)).toNat := Nat.two_pow_pos _
        have hp : 0 < sig * 1 * 2 ^ ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) -
            min ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150)) (-149)).toNat := by positivity
        omega
      have hcmp_gt : Ord.compare ((1 : Int) * ((sig * 1 * 2 ^ ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150) -
          min ((((max (b / 2 ^ 23) 1 : Nat) : Int) - 150)) (-149)).toNat : Nat) : Int)) 0 = .gt := by
        unfold Ord.compare instOrdInt compareOfLessAndEq
        dsimp only
        rw [ite_eq_right (not_lt_of_gt hval_pos), ite_eq_right (ne_of_gt hval_pos)]
      rw [hcmp_gt]; rfl
    rw [hnotle]
    change weightPTX b = specUnits (f32Units b)
    exact weightPTX_eq_units b hb

/-! ## 3. Draft `_cdf` 256-thread CTA scan (`PC 6150..6222`) -/

def draftStart (v : Vec) (t : Nat) (r : Reg) : Nat :=
  match r with
  | 5806 => v (8 * t)
  | 5812 => v (8 * t + 1)
  | 5818 => v (8 * t + 2)
  | 5824 => v (8 * t + 3)
  | 5830 => v (8 * t + 4)
  | 5836 => v (8 * t + 5)
  | 5842 => v (8 * t + 6)
  | 5848 => v (8 * t + 7)
  | _ => 0

/-- Packing the 8 per-thread draft group weights (`PC 6156..6162`) equals `chunk v t`. -/
theorem draft_pack_ok (v : Vec) (t : Nat) :
    getResult (window verifyRounded.program 6156 7) (fun _ => 0) (draftStart v t) 5862 =
      some (chunk v t) := by
  have hw : window verifyRounded.program 6156 7 = draftCdfPack.drop 6 := by
    have h := pinned.draftCdfPack_eq
    unfold window at h ⊢
    have h2 : (verifyRounded.program.body.drop 6156).take 7 =
        ((verifyRounded.program.body.drop 6150).take 13).drop 6 := by
      rw [List.drop_take, List.drop_drop]
    rw [h2, h]
  rw [hw]
  rfl

/-- Both 5-level warp scans of draft `_cdf` (`PC 6150..6155 ++ 6163..6177` and
    `PC 6181..6187 ++ 6190..6204`) project to `five` (exact 32-lane inclusive warp scan). -/
theorem draft_warps_ok (a : VBank) (v : Vec) :
    output (window verifyRounded.program 6150 6 ++ window verifyRounded.program 6163 15)
      (seedWarp (setV a 5264 (fun j => j)) 5862 v) 5882 = some (five v) ∧
    output (window verifyRounded.program 6181 7 ++ window verifyRounded.program 6190 15)
      (seedWarp (setV a 5264 (fun j => j)) 5890 v) 5910 = some (five v) := by
  have h1 : window verifyRounded.program 6150 6 = draftCdfPack.take 6 := by
    have h := pinned.draftCdfPack_eq
    unfold window at h ⊢
    have h2 : (verifyRounded.program.body.drop 6150).take 6 =
        ((verifyRounded.program.body.drop 6150).take 13).take 6 := by
      rw [List.take_take]; rfl
    rw [h2, h]
  rw [h1, pinned.draftUpA_eq, pinned.draftPredB_eq, pinned.draftUpB_eq]
  exact ⟨rfl, rfl⟩

/-- Combine stage (`PC 6205..6208`): produces exclusive-warp + inclusive-lane prefix in `r5914`
    and CTA total `Zq` in `r5915`. -/
theorem draft_finish_ok (w : Nat) (u v : Vec) :
    let a0 := setV (setV (setV emptyV 757 (fun _ => w)) 5321 (fun _ => predLane w)) 5882 u
    let a1 := setV (setV a0 5910 v) 5884 (fun _ => zeroWarp w)
    output (window verifyRounded.program 6205 4) a1 5914 = some (join w u v) ∧
    output (window verifyRounded.program 6205 4) a1 5915 = some (finalTotal v) := by
  dsimp only
  rw [pinned.draftSumA_eq]
  simp [output, regs, regStep, setV, readV, draftSumA]
  exact ⟨rfl, rfl⟩

/-- `cq[0] = 0` write (`PC 6209..6210`) targets `[base + 8228]` iff `tid = 0`. -/
theorem draft_zero_write (base t : Nat) :
    sends (window verifyRounded.program 6209 2)
      (put (put (fun _ => 0) 17 base) 5883 (skipZero t)) =
      if skipZero t = 0 then some [(base + 8228, [0])] else some [] := by
  rw [pinned.draftLead_eq]
  rfl

/-- Draft `cq[8*t+1 .. 8*t+8]` stores (`PC 6211..6222`) write the exact 8 cumulative sums
    at `[base + groupBase t + 8232 .. + 8260]`. -/
def draftPackedStores (v : Vec) (base t : Nat) : List Burst :=
  let a := plus base (groupBase t)
  [(a + 8232, [written v t 0, written v t 1]),
   (a + 8240, [written v t 2, written v t 3, written v t 4, written v t 5]),
   (a + 8256, [written v t 6, written v t 7])]

theorem draft_group_writes (base t : Nat) (v : Vec) :
    let regs := put (put (put (draftStart v t) 756 (plus base (groupBase t))) 5862 (chunk v t))
                  5914 (cta (chunk v) t)
    sends (window verifyRounded.program 6211 12) regs = some (draftPackedStores v base t) := by
  rw [pinned.draftOutA_eq]
  rfl

theorem draft_field (v : Vec) (base t j : Nat) (hj : j < 8) :
    (flatten (draftPackedStores v base t))[j]? =
      some (plus base (groupBase t) + 8232 + 4 * j, written v t j) := by
  have cases : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6 ∨ j = 7 := by omega
  rcases cases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

/-! ## 4. `px`, `qx` Bounds & Soundness of NVCC's `raw_q == 0` Guard (`PC 6226..6238`) -/

/-- Under `Zp, Zq ≤ 3,000,000,000` and `_weight ≤ 2^31 - 1`, BOTH `px = _weight(p[x]) * Zq`
    and `qx = _weight(q[x]) * Zp` fit strictly below `2^63` (zero unsigned or signed int64 overflow!). -/
theorem px_qx_no_overflow (wp wq zp zq : Nat)
    (hwp : wp ≤ 2147483647) (hwq : wq ≤ 2147483647)
    (hzp : zp ≤ 3000000000) (hzq : zq ≤ 3000000000) :
    wp * zq ≤ 9000000000000000000 ∧ wp * zq < 2 ^ 63 ∧
    wq * zp ≤ 9000000000000000000 ∧ wq * zp < 2 ^ 63 ∧
    alu (.mulWide 32 false) [wp, zq] = wp * zq ∧
    alu (.mulWide 32 false) [wq, zp] = wq * zp ∧
    toInt 64 (wp * zq) = (wp * zq : Int) ∧
    toInt 64 (wq * zp) = (wq * zp : Int) := by
  have hp1 : wp * zq ≤ 2147483647 * 3000000000 := Nat.mul_le_mul hwp hzq
  have hq1 : wq * zp ≤ 2147483647 * 3000000000 := Nat.mul_le_mul hwq hzp
  have hmul : ∀ x y : Nat, x < 2 ^ 32 → y < 2 ^ 32 → alu (.mulWide 32 false) [x, y] = x * y := by
    intro x y hx hy
    change ofInt 64 (((x % 2 ^ 32) * (y % 2 ^ 32) : Nat) : Int) = x * y
    rw [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
    unfold ofInt
    have hlt : x * y < 2 ^ 64 := by
      have := Nat.mul_le_mul (show x ≤ 2 ^ 32 - 1 by omega) (show y ≤ 2 ^ 32 - 1 by omega)
      omega
    rw [Int.emod_eq_of_lt (by omega) (by exact_mod_cast hlt), Int.toNat_natCast]
  have hto : ∀ z : Nat, z < 2 ^ 63 → toInt 64 z = (z : Int) := by
    intro z hz
    unfold toInt
    rw [Nat.mod_eq_of_lt (by omega), ite_eq_left hz]
  refine ⟨by omega, by omega, by omega, by omega,
    hmul wp zq (by omega) (by omega), hmul wq zp (by omega) (by omega),
    hto _ (by omega), hto _ (by omega)⟩

/-- **Soundness of NVCC's `raw_q == 0` guard (`PC 6234..6238`)**:
    Given `0 < zp ≤ 3,000,000,000` and any 32-bit `raw_q < 2^32`,
    testing `raw_q == 0` (`PC 6236`) is EXACTLY equivalent to testing `toInt 64 (min(raw_q, 2^31-1) * zp) ≤ 0`. -/
theorem raw_zero_guard_sound (raw_q zp : Nat) (hraw : raw_q < 2 ^ 32)
    (hzp_pos : 0 < zp) (hzp_le : zp ≤ 3000000000) :
    let wq := min raw_q 2147483647
    let qx := wq * zp
    (raw_q = 0) ↔ toInt 64 qx ≤ 0 := by
  dsimp only
  have hqx_lt : min raw_q 2147483647 * zp < 2 ^ 63 := by
    have := Nat.mul_le_mul (Nat.min_le_right raw_q 2147483647) hzp_le
    omega
  have hto : toInt 64 (min raw_q 2147483647 * zp) = (min raw_q 2147483647 * zp : Nat) := by
    unfold toInt; rw [Nat.mod_eq_of_lt (by omega), ite_eq_left hqx_lt]
  rw [hto]
  constructor
  · intro h0; subst h0; simp
  · intro hle
    have hmul0 : min raw_q 2147483647 * zp = 0 := by omega
    rcases Nat.mul_eq_zero.mp hmul0 with hw0 | hzp0
    · omega
    · omega

/-- Exact PTX execution of `PC 6234..6238` on `verifyRounded.program`. -/
theorem pxQx_guard_ptx (a : Bank) (raw_q zp : Nat) (hraw : raw_q < 2 ^ 32)
    (hzp : zp ≤ 3000000000) :
    (evalAluBra (window verifyRounded.program 6234 5) (put (put a 5935 raw_q) 5327 zp)).map
        (fun r => (r.1 5936, r.1 5937, r.1 5939, r.2)) =
      some (min raw_q 2147483647, min raw_q 2147483647 * zp, 18446744073709551615,
            some (6382, if raw_q = 0 then 1 else 0)) := by
  have hw : window verifyRounded.program 6234 5 = pxQxCompute.drop 8 := by
    have h := pinned.pxQxCompute_eq
    unfold window at h ⊢
    have h2 : (verifyRounded.program.body.drop 6234).take 5 =
        ((verifyRounded.program.body.drop 6226).take 13).drop 8 := by
      rw [List.drop_take, List.drop_drop]
    rw [h2, h]
  rw [hw]
  have hmin : (AluOp.min 32 false).apply [raw_q, 2147483647] = min raw_q 2147483647 := by
    change (if Cmp.on .lt 32 false 2147483647 raw_q then 2147483647 % 2 ^ 32 else raw_q % 2 ^ 32) = _
    unfold Cmp.on Cmp.test
    simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hraw,
      Nat.mod_eq_of_lt (show 2147483647 < 2 ^ 32 by omega)]
    by_cases h : 2147483647 < raw_q
    · rw [decide_eq_true (by omega)]; simp [show min raw_q 2147483647 = 2147483647 by omega]
    · rw [decide_eq_false (by omega)]; simp [show min raw_q 2147483647 = raw_q by omega]
  have hmul : (AluOp.mulWide 32 false).apply [min raw_q 2147483647, zp] = min raw_q 2147483647 * zp :=
    (px_qx_no_overflow 0 (min raw_q 2147483647) zp 0 (by omega) (Nat.min_le_right _ _) hzp (by omega)).2.2.2.2.2.1
  have heq : (AluOp.setp .eq 32 false).apply [raw_q, 0] = if raw_q = 0 then 1 else 0 := by
    change (if Cmp.on .eq 32 false raw_q 0 then 1 else 0) = _
    unfold Cmp.on Cmp.test
    simp only [Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt hraw, Nat.zero_mod]
    by_cases h : raw_q = 0
    · simp [h]
    · rw [beq_false_of_ne (by omega)]; simp [h]
  change (evalAluBra
      [(none, .alu (.min 32 false) 5936 [.reg 5935, .imm 2147483647]),
       (none, .alu (.mulWide 32 false) 5937 [.reg 5936, .reg 5327]),
       (none, .alu (.setp .eq 32 false) 5938 [.reg 5935, .imm 0]),
       (none, .alu .mov 5939 [.imm 18446744073709551615]),
       (some (5938, true), .bra 6382)]
      (put (put a 5935 raw_q) 5327 zp)).map (fun r => (r.1 5936, r.1 5937, r.1 5939, r.2)) = _
  rw [evalAluBra_step _ _ _ _ _ [raw_q, 2147483647] (by simp [readArg, put]) rfl rfl]; rw [hmin]
  rw [evalAluBra_step _ _ _ _ _ [min raw_q 2147483647, zp] (by simp [readArg, put]) rfl rfl]; rw [hmul]
  rw [evalAluBra_step _ _ _ _ _ [raw_q, 0] (by simp [readArg, put]) rfl rfl]; rw [heq]
  rw [evalAluBra_step _ _ _ _ _ [18446744073709551615] (by simp [readArg]) rfl rfl]
  rw [show AluOp.mov.apply [18446744073709551615] = 18446744073709551615 from rfl]
  simp [evalAluBra, put]

/-! ## 5. 64-bit Philox `wide=True` (`PC 6239..6241`, `PC 6372..6381`) -/

/-- Exact PTX execution of `PC 6239..6241` (`seq = pos * 3 + 2`, `cutoff = ~~~((2^64-1) % qx) = (2^64-1)/qx * qx`). -/
theorem philoxWide_setup_ptx (a : Bank) (pos qx : Nat)
    (hpos : pos * 3 + 2 < 2 ^ 64) (hqx_pos : 0 < qx) (hqx_le : qx < 2 ^ 64) :
    (evalAlu (window verifyRounded.program 6239 3) (put (put a 27 pos) 5937 qx)).map
        (fun s => (s 5940, s 5942)) =
      some (pos * 3 + 2, (2 ^ 64 - 1) / qx * qx) := by
  have hw : window verifyRounded.program 6239 3 = philoxWideSetup.take 3 := by
    have h := pinned.philoxWideSetup_eq
    unfold window at h ⊢
    have h2 : (verifyRounded.program.body.drop 6239).take 3 =
        ((verifyRounded.program.body.drop 6239).take 5).take 3 := by
      rw [List.take_take]; rfl
    rw [h2, h]
  rw [hw]
  have hunspec : (AluOp.rem 64 false).unspec [18446744073709551615, qx] = none := by
    simp [AluOp.unspec]; omega
  have hseq : (AluOp.madLo 64).apply [pos, 3, 2] = pos * 3 + 2 := by
    change (pos * 3 + 2) % 2 ^ 64 = pos * 3 + 2
    exact Nat.mod_eq_of_lt hpos
  have hrem_lt : (2 ^ 64 - 1) % qx < 2 ^ 64 := lt_trans (Nat.mod_lt _ hqx_pos) hqx_le
  have hrem : (AluOp.rem 64 false).apply [18446744073709551615, qx] = (2 ^ 64 - 1) % qx := by
    simp only [AluOp.apply, Bool.false_eq_true, ite_false,
      show 18446744073709551615 % 2 ^ 64 = 2 ^ 64 - 1 by norm_num,
      Nat.mod_eq_of_lt hqx_le]
  have hnot : (AluOp.not 64).apply [(2 ^ 64 - 1) % qx] = (2 ^ 64 - 1) / qx * qx := by
    simp only [AluOp.apply, Nat.mod_eq_of_lt hrem_lt]
    have hdm := Nat.div_add_mod (2 ^ 64 - 1) qx
    have hcomm : qx * ((2 ^ 64 - 1) / qx) = (2 ^ 64 - 1) / qx * qx := Nat.mul_comm _ _
    omega
  change (evalAlu
      [(none, .alu (.madLo 64) 5940 [.reg 27, .imm 3, .imm 2]),
       (none, .alu (.rem 64 false) 5941 [.imm 18446744073709551615, .reg 5937]),
       (none, .alu (.not 64) 5942 [.reg 5941])]
      (put (put a 27 pos) 5937 qx)).map (fun s => (s 5940, s 5942)) = _
  rw [evalAlu_step _ _ _ _ _ [pos, 3, 2] (by simp [readArg, put]) rfl rfl]; rw [hseq]
  rw [evalAlu_step _ _ _ _ _ [18446744073709551615, qx] (by simp [readArg, put]) rfl hunspec]; rw [hrem]
  rw [evalAlu_step _ _ _ _ _ [(2 ^ 64 - 1) % qx] (by simp [readArg, put]) rfl rfl]; rw [hnot]
  simp [evalAlu, put]

/-- Sequence separation modulo `2^64` for ordinary (`3 * i`) vs verify (`3 * j + 2`). -/
theorem philox_seq_disjoint_64 (i j : Nat) (hi : 3 * i < 2 ^ 64) (hj : 3 * j + 2 < 2 ^ 64) :
    (3 * i) % 2 ^ 64 ≠ (3 * j + 2) % 2 ^ 64 := by
  rw [Nat.mod_eq_of_lt hi, Nat.mod_eq_of_lt hj]; omega

/-! ### 64-bit Philox counter init & loop back-edge (`PC 6265..6361`) -/

private def isTotalWideAlu : AluOp → Bool
  | .mov | .add _ | .sub _ | .mulLo _ | .madLo _ | .mulHi _ _ | .mulWide _ _
  | .and _ | .or _ | .xor _ | .shl _ | .shr _ _ | .min _ _ | .max _ _
  | .selp | .setp _ _ _ | .cvt _ _ _ | .not _ => true
  | _ => false

private theorem isTotalWideAlu_unspec {o : AluOp} (h : isTotalWideAlu o = true) (xs : List Nat) :
    o.unspec xs = none := by
  cases o <;> simp [isTotalWideAlu] at h <;> simp [AluOp.unspec, AluOp.lanes]

private def wideSrcOk : Src Reg → Bool
  | .reg _ | .imm _ => true
  | _ => false

private def pureWideAluOp (lo hi : Nat) : TS856.Op → Bool
  | (none, .alu o d srcs) =>
      (isTotalWideAlu o && decide (srcs.length = o.arity)) &&
      (decide (lo ≤ d ∧ d ≤ hi) && srcs.all wideSrcOk)
  | _ => false

private theorem wide_readArg_some {srcs : List (Src Reg)}
    (hs : srcs.all wideSrcOk = true) (a : Bank) :
    ∃ xs, srcs.mapM (readArg a) = some xs ∧ xs.length = srcs.length := by
  induction srcs with
  | nil => exact ⟨[], rfl, rfl⟩
  | cons s rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hs
    obtain ⟨xs, hxs, hlen⟩ := ih hs.2
    cases s with
    | reg r => exact ⟨a r :: xs, by simp [readArg, hxs], by simp [hlen]⟩
    | imm n => exact ⟨n :: xs, by simp [readArg, hxs], by simp [hlen]⟩
    | _ => simp [wideSrcOk] at hs

private theorem pureWideAlu_eval {code : List TS856.Op} {lo hi : Nat}
    (hcode : code.all (pureWideAluOp lo hi) = true) (a : Bank) :
    ∃ b, evalAlu code a = some b ∧ (∀ r, r < lo ∨ hi < r → b r = a r) := by
  induction code generalizing a with
  | nil => exact ⟨a, rfl, fun _ _ => rfl⟩
  | cons op rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hcode
    obtain ⟨hop, hrest⟩ := hcode
    cases op with
    | mk g ins =>
      cases g with
      | some _ => simp [pureWideAluOp] at hop
      | none =>
        cases ins with
        | alu o d srcs =>
          simp only [pureWideAluOp, Bool.and_eq_true, decide_eq_true_eq] at hop
          obtain ⟨⟨htot, harity⟩, ⟨⟨hlo, hhi⟩, hsrcs⟩⟩ := hop
          obtain ⟨xs, hxs, hlen⟩ := wide_readArg_some hsrcs a
          have hun : o.unspec xs = none := isTotalWideAlu_unspec htot xs
          have ha : xs.length = o.arity := hlen.trans harity
          obtain ⟨b, hb, hframe⟩ := ih hrest (put a d (o.apply xs))
          refine ⟨b, ?_, ?_⟩
          · rw [evalAlu_step o d srcs rest a xs hxs ha hun]; exact hb
          · intro r hr
            rw [hframe r hr]
            have hne : r ≠ d := by
              intro heq; subst heq
              rcases hr with h | h <;> exact Nat.not_lt.mpr (by assumption) h
            simp only [put, hne, ite_false]
        | _ => simp [pureWideAluOp] at hop

private theorem pureWideAlu_eval_append {code1 code2 : List TS856.Op} {lo hi : Nat}
    (hcode1 : code1.all (pureWideAluOp lo hi) = true) (a b : Bank)
    (h1 : evalAlu code1 a = some b) :
    evalAlu (code1 ++ code2) a = evalAlu code2 b := by
  induction code1 generalizing a with
  | nil =>
    simp [evalAlu] at h1
    subst h1; rfl
  | cons op rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hcode1
    obtain ⟨hop, hrest⟩ := hcode1
    cases op with
    | mk g ins =>
      cases g with
      | some _ => simp [pureWideAluOp] at hop
      | none =>
        cases ins with
        | alu o d srcs =>
          simp only [pureWideAluOp, Bool.and_eq_true, decide_eq_true_eq] at hop
          obtain ⟨⟨htot, harity⟩, ⟨_, hsrcs⟩⟩ := hop
          obtain ⟨xs, hxs, hlen⟩ := wide_readArg_some hsrcs a
          have hun : o.unspec xs = none := isTotalWideAlu_unspec htot xs
          have ha : xs.length = o.arity := hlen.trans harity
          simp only [List.cons_append]
          rw [evalAlu_step o d srcs _ a xs hxs ha hun]
          rw [evalAlu_step o d srcs _ a xs hxs ha hun] at h1
          exact ih hrest _ h1
        | _ => simp [pureWideAluOp] at hop

private theorem verify_window_split (i m n : Nat) (h : i + (m + n) ≤ 6853) :
    window verifyRounded.program i (m + n) =
      window verifyRounded.program i m ++ window verifyRounded.program (i + m) n := by
  rw [windows_eq i (m + n) h, windows_eq i m (by omega), windows_eq (i + m) n (by omega),
    List.range_add, List.map_append, List.map_map]
  congr 1
  apply List.map_congr_left
  intro j _
  simp only [Function.comp_apply, Nat.add_assoc]

/-- Exact decoded PTX at `PC 6265`: initializes wide Philox counter `r5966 = 0`. -/
theorem philoxWide_counter_init_ptx (a : Bank) :
    evalAlu (window verifyRounded.program 6265 1) a = some (put a 5966 0) := by
  have hw : window verifyRounded.program 6265 1 = [(none, Instr.alu AluOp.mov 5966 [Src.imm 0])] := by
    rw [windows_eq 6265 1 (by decide)]; rfl
  rw [hw]; rfl

/-- All 10 Philox rounds of `verify.rn.ptx` (`PC 6266..6360`, 95 insns) write exclusively
    to `[5967, 6061]`, preserving counter `r5966` and sequence `r5940` (`3 * pos + 2`). -/
theorem philoxWide_rounds_pure :
    (window verifyRounded.program 6266 95).all (pureWideAluOp 5967 6061) = true := by
  rw [windows_eq 6266 95 (by decide)]; rfl

/-- Decoded `verify.rn.ptx` Philox loop body (`PC 6266..6361`) advances
    `(counter, seq) = (r5966, r5940) ↦ ((r5966 + 1) % 2^64, r5940)` without mutating `r5940`. -/
theorem philoxWide_counter_inc_ptx (a : Bank) :
    ∃ b, evalAlu (window verifyRounded.program 6266 96) a = some b ∧
      b 5966 = (a 5966 + 1) % 2 ^ 64 ∧
      b 5940 = a 5940 ∧
      (∀ r : Nat, r < 5966 ∨ 6061 < r → b r = a r) := by
  obtain ⟨r95, hr95, hr95_frame⟩ := pureWideAlu_eval philoxWide_rounds_pure a
  have hsplit : window verifyRounded.program 6266 96 =
      window verifyRounded.program 6266 95 ++ window verifyRounded.program 6361 1 :=
    verify_window_split 6266 95 1 (by decide)
  have hinc : window verifyRounded.program 6361 1 =
      [(none, Instr.alu (AluOp.add 64) 5966 [Src.reg 5966, Src.imm 1])] := by
    rw [windows_eq 6361 1 (by decide)]; rfl
  have h5966 : r95 5966 = a 5966 := hr95_frame 5966 (Or.inl (by decide))
  refine ⟨put r95 5966 ((a 5966 + 1) % 2 ^ 64), ?_, by simp [put], ?_, ?_⟩
  · rw [hsplit, pureWideAlu_eval_append philoxWide_rounds_pure a r95 hr95, hinc]
    rw [evalAlu_step _ _ _ _ _ [r95 5966, 1] (by simp [readArg]) rfl rfl]
    simp [evalAlu, AluOp.apply, h5966]
  · simp only [put, show (5940 : Nat) ≠ 5966 by decide, ite_false]
    exact hr95_frame 5940 (Or.inl (by decide))
  · intro r hr
    have hne : r ≠ 5966 := by omega
    simp only [put, hne, ite_false]
    exact hr95_frame r (by omega)

/-- **32-bit fast-path vs 64-bit `rem` equivalence (`PC 6372..6381`)**:
    When `((word ||| qx) &&& 0xFFFFFFFF00000000) == 0`, both `word < 2^32` and `qx < 2^32`,
    so `rem.u32` equals `rem.u64` (`word % qx`). Thus BOTH branches of `PC 6372..6381`
    always produce exact `word % qx < qx`. -/
theorem philoxWide_rem_exact (word qx : Nat) (hw : word < 2 ^ 64) (hqx_pos : 0 < qx) (hqx : qx < 2 ^ 64) :
    let hiMask : Nat := 18446744069414584320
    let fast := ((word ||| qx) % 2 ^ 64 &&& hiMask) % 2 ^ 64 = 0
    (if fast then (word % 2 ^ 32) % (qx % 2 ^ 32) else word % qx) = word % qx ∧
    word % qx < qx := by
  dsimp only
  refine ⟨?_, Nat.mod_lt word hqx_pos⟩
  by_cases hf : ((word ||| qx) % 2 ^ 64 &&& 18446744069414584320) % 2 ^ 64 = 0
  · rw [ite_eq_left hf]
    have hor_lt : word ||| qx < 2 ^ 64 := Nat.or_lt_two_pow hw hqx
    have hand_lt : (word ||| qx) &&& 18446744069414584320 < 2 ^ 64 :=
      lt_of_le_of_lt Nat.and_le_left hor_lt
    rw [Nat.mod_eq_of_lt hor_lt, Nat.mod_eq_of_lt hand_lt] at hf
    -- Show every bit ≥ 32 of word ||| qx is false, hence word < 2^32 and qx < 2^32
    have hlow : ∀ z < 2 ^ 64, (∀ i, 32 ≤ i → i < 64 → z.testBit i = false) → z < 2 ^ 32 := by
      intro z hz hbits
      by_contra hge
      have hdiv : 0 < z / 2 ^ 32 := by omega
      have hlt32 : z / 2 ^ 32 < 2 ^ 32 := by omega
      set k := (z / 2 ^ 32).log2
      have hk_lt : k < 32 := (Nat.log2_lt (by omega)).mpr hlt32
      have htb1 : (z / 2 ^ 32).testBit k = true := Nat.testBit_log2 (by omega)
      have htb2 : z.testBit (32 + k) = (z / 2 ^ 32).testBit k := by
        rw [Nat.testBit, Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow,
            Nat.pow_add, Nat.div_div_eq_div_mul]
      have hfalse := hbits (32 + k) (by omega) (by omega)
      rw [htb2, htb1] at hfalse
      contradiction
    have hmask_bit : ∀ i, 32 ≤ i → i < 64 → (18446744069414584320 : Nat).testBit i = true := by
      intro i hlo hhi
      have hm_eq : (18446744069414584320 : Nat) = (2 ^ 32 - 1) <<< 32 := by norm_num
      rw [hm_eq, Nat.testBit_shiftLeft]
      simp only [show 32 ≤ i by omega, decide_true, Bool.true_and, Nat.testBit_two_pow_sub_one]
      exact decide_eq_true (by omega)
    have hbits_or : ∀ i, 32 ≤ i → i < 64 → (word ||| qx).testBit i = false := by
      intro i hlo hhi
      have h0 : ((word ||| qx) &&& 18446744069414584320).testBit i = false := by
        rw [hf]; simp
      rw [Nat.testBit_and, hmask_bit i hlo hhi, Bool.and_true] at h0
      exact h0
    have hw32 : word < 2 ^ 32 := hlow word hw (fun i hlo hhi => by
      have h := hbits_or i hlo hhi; rw [Nat.testBit_or, Bool.or_eq_false_iff] at h; exact h.1)
    have hqx32 : qx < 2 ^ 32 := hlow qx hqx (fun i hlo hhi => by
      have h := hbits_or i hlo hhi; rw [Nat.testBit_or, Bool.or_eq_false_iff] at h; exact h.2)
    rw [Nat.mod_eq_of_lt hw32, Nat.mod_eq_of_lt hqx32]
  · rw [ite_eq_right hf]

/-! ## 6. Acceptance / Invalid-Proposal Branches (`PC 6382..6387` + `PC 6828`) -/

/-- Exact PTX execution of `PC 6382..6384`: when `s = -1` (`2^64 - 1`, from `qx = 0`),
    sets `token = -1` (`r15 = 0xFFFFFFFF`) and jumps to `PC 6828` where `ok = (s <_u px) = 0`. -/
theorem acceptReject_invalid_ptx (a : Bank) (px : Nat) (hpx : px < 2 ^ 63) :
    (evalAluBra (window verifyRounded.program 6382 3) (put a 5939 18446744073709551615)).map
        (fun r => (r.1 15, r.2)) = some (4294967295, some (6828, 1)) ∧
    alu (.setp .lt 64 false) [18446744073709551615, px] = 0 := by
  have hw : window verifyRounded.program 6382 3 = acceptReject.take 3 := by
    have h := pinned.acceptReject_eq
    unfold window at h ⊢
    have h2 : (verifyRounded.program.body.drop 6382).take 3 =
        ((verifyRounded.program.body.drop 6382).take 6).take 3 := by
      rw [List.take_take]; rfl
    rw [h2, h]
  refine ⟨by rw [hw]; rfl, ?_⟩
  unfold alu AluOp.apply Cmp.on Cmp.test
  simp only [Bool.false_eq_true, ite_false,
    Nat.mod_eq_of_lt (show 18446744073709551615 < 2 ^ 64 by omega),
    Nat.mod_eq_of_lt (show px < 2 ^ 64 by omega)]
  rw [decide_eq_false (by omega)]; rfl

/-- Exact PTX execution of `PC 6385..6387` + `PC 6828`: for `0 ≤ s < 2^63` and `px < 2^63`,
    accepts `token = x` with `ok = 1` iff `s < px`, and falls through to pairing with `ok = 0` iff `px ≤ s`. -/
theorem acceptReject_valid_ptx (a : Bank) (s px x : Nat) (hs : s < 2 ^ 63) (hpx : px < 2 ^ 63) :
    (evalAluBra (window verifyRounded.program 6385 3)
      (put (put (put a 5939 s) 5931 px) 5591 x)).map (fun r => (r.1 15, r.2)) =
      some (x, some (6828, if s < px then 1 else 0)) ∧
    alu (.setp .lt 64 false) [s, px] = if s < px then 1 else 0 := by
  have hw : window verifyRounded.program 6385 3 = acceptReject.drop 3 := by
    have h := pinned.acceptReject_eq
    unfold window at h ⊢
    have h2 : (verifyRounded.program.body.drop 6385).take 3 =
        ((verifyRounded.program.body.drop 6382).take 6).drop 3 := by
      rw [List.drop_take, List.drop_drop]
    rw [h2, h]
  have hcmp : (AluOp.setp .lt 64 false).apply [s, px] = if s < px then 1 else 0 := by
    change (if Cmp.on .lt 64 false s px then 1 else 0) = _
    unfold Cmp.on Cmp.test
    simp only [Bool.false_eq_true, ite_false,
      Nat.mod_eq_of_lt (show s < 2 ^ 64 by omega),
      Nat.mod_eq_of_lt (show px < 2 ^ 64 by omega)]
    by_cases h : s < px
    · rw [decide_eq_true (by omega)]; simp [h]
    · rw [decide_eq_false (by omega)]; simp [h]
  refine ⟨?_, hcmp⟩
  rw [hw]
  change (evalAluBra
      [(none, .alu (.setp .lt 64 false) 6078 [.reg 5939, .reg 5931]),
       (none, .alu .mov 15 [.reg 5591]),
       (some (6078, true), .bra 6828)]
      (put (put (put a 5939 s) 5931 px) 5591 x)).map (fun r => (r.1 15, r.2)) = _
  rw [evalAluBra_step _ _ _ _ _ [s, px] (by simp [readArg, put]) rfl rfl]; rw [hcmp]
  rw [evalAluBra_step _ _ _ _ _ [x] (by simp [readArg, put]) rfl rfl]
  rw [show AluOp.mov.apply [x] = x from rfl]
  simp [evalAluBra, put]

#print axioms verifyGate_zero_zp
#print axioms verifyGate_active_branch
#print axioms draftWeightPTX_cap
#print axioms draftWeightPTX_nonneg
#print axioms draft_pack_ok
#print axioms draft_warps_ok
#print axioms draft_finish_ok
#print axioms draft_zero_write
#print axioms draft_group_writes
#print axioms px_qx_no_overflow
#print axioms raw_zero_guard_sound
#print axioms pxQx_guard_ptx
#print axioms philoxWide_setup_ptx
#print axioms philox_seq_disjoint_64
#print axioms philoxWide_counter_init_ptx
#print axioms philoxWide_rounds_pure
#print axioms philoxWide_counter_inc_ptx
#print axioms philoxWide_rem_exact
#print axioms acceptReject_invalid_ptx
#print axioms acceptReject_valid_ptx
end TS856.Verify
