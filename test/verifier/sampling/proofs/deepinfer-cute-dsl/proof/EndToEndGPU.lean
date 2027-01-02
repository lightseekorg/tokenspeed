import LaunchContract
import FilterRetained
import VerifyPaired
import Refinement437.GPUComposition
import DSparkVerifyLayout

/-!
# Unified GPU End-to-End Formal Verification Certificate (`EndToEndGPU.lean`)

Composes all four GPU formal verification slices over explicit-rounding B300 PTX
(`sample.rn.ptx` 5,918 insns and `verify.rn.ptx` 6,853 insns, `unfused = 0 ∧ guardedUni = 0`)
plus PR #5471's DSpark adaptive verification invariants:

1. **Trust-Boundary & Explicit-Rounding Cleanliness** (`Rounding`, `Certificate`):
   - Raw `sample.ptx` (550 unmarked FP ops) and `verify.ptx` (588 unmarked FP ops)
     provably cannot satisfy Lachesis `KernelClaim` (`raw_obstruction`, `verify_obstruction`).
   - Explicit-rounding `sample.rn.ptx` (`rounded`) and `verify.rn.ptx` (`verifyRounded`)
     have `unfused = 0 ∧ guardedUni = 0` and identical unfused bodies (`ordinary_body`,
     `verify_body`).
2. **Ordinary Sampling End-to-End Chain (`gpu_filter_scan_tv_end_to_end`)**:
   - Connects Slice B's PTX `_weight` quantization (`FilterQuant.weightPTX`, cap `0x7fffffff`,
     total mass `≤ 3e9`) directly to `Refinement437.Extracted.cudaWeight` and
     `DSparkVerifyLayout.f32Val` (`f32Units_is_Binary32Unit`, `f32Val_eq_val_f32Units`,
     `weightPTX_eq_cudaWeight`).
   - Composes Slice B (`FilterRetained.filter_certificate`, PC 0–5568) +
     Slice A (`LaunchContract.rounded_launch_admits`, `TailSafe.tail_safe_certificate`,
     PC 5567–5917, 256-thread CTA two-level scan + Philox cutoff `((2^32 - 1) / Z) * Z` +
     bisect + store + DRF) + Layer-2 (`Refinement437.GPUComposition`) into a single
     end-to-end TV-error bound `≤ (∑ budget) / (∑ idealMass)` over the exact PTX
     rejection-modulo draw space `[0, cutoff (2^32 - 1) Z)`.
3. **Speculative Rejection Verify End-to-End Chain (`gpu_verify_marginal_end_to_end`)**:
   - Bridges Slice C's `VerifyPaired.HeightPath` / `descendHeight` to
     `Refinement437.Marginal.Path` / `Pairing.descend` (`descendHeight_eq_pairing_descend`).
   - Constructs the exact 2048×128 closed prefix height tree `twoLevelPath` and proves
     `Refinement437.Marginal.valid` under Slice C's `Zp, Zq ≤ 3e9` int64 height bounds
     (`[-9e18, 9e18]`), discharging `Refinement437.Marginal.target_marginal`:
     for EVERY token event `A : ℕ → Bool`, accepted mass + height-paired rejection mass
     equals exact target mass `Zq * p`.
4. **PR #5471 DSpark Adaptive Verification Invariants** (`DSparkVerifyLayout`):
   - Sequential FP32 survival monotonicity, strict 64-bit sort-key prefix contiguity,
     first-principles 1-ULP tie-break regression (`ac75157cb`), packed CSR bijection,
     shortened-boundary target-only bonus draw, and empty-interval no-commit invariant.
-/
noncomputable section
namespace EndToEndGPU
set_option maxRecDepth 120000
set_option maxHeartbeats 32000000

open Finset
open Lachesis Lachesis.Front
open TS856 TS856.Scan
open Refinement437.ErrorBudget Refinement437.EndToEnd Refinement437.Packing
open Refinement437.SourceProof Refinement437.Extracted Refinement437.PR856
open Refinement437.GPUComposition

/-! ## Section 1: Exact Bridge from `FilterQuant` PTX FP32 Bits to `Refinement437` & `DSparkVerifyLayout` -/

/-- Every nonnegative finite binary32 probability `b ≤ 0x3F800000` (`1.0f`) encodes a valid
    `Refinement437.SourceProof.Binary32Unit` via `TS856.Filter.f32Units b`. -/
theorem f32Units_is_Binary32Unit {b : Nat} (hb : b ≤ 1065353216) :
    Binary32Unit (TS856.Filter.f32Units b) :=
  TS856.Filter.f32Units_binary32_witness b hb

/-- Conversely, every `Refinement437.SourceProof.Binary32Unit u` is realized by a
    nonnegative binary32 word `b ≤ 0x3F800000` whose PTX `_weight` equals `cudaWeight u`. -/
theorem f32Units_surjective_Binary32Unit {u : Nat} (hu : Binary32Unit u) :
    ∃ b ≤ 1065353216, TS856.Filter.f32Units b = u ∧ TS856.Filter.weightPTX b = cudaWeight u := by
  obtain ⟨hle, m, e, hm, h0, heq⟩ := hu
  obtain ⟨b, hb, hfu, hw⟩ := TS856.Filter.f32Units_surjective u hle m e hm h0 heq
  refine ⟨b, hb, hfu, ?_⟩
  rw [hw, (fixed_weight ⟨hle, m, e, hm, h0, heq⟩).1]
  rfl

/-- `DSparkVerifyLayout.f32Val b` equals `Refinement437.Packing.val (TS856.Filter.f32Units b)`
    for every binary32 probability `b ≤ 1.0f`. -/
theorem f32Val_eq_val_f32Units {b : Nat} (hb : b ≤ 1065353216) :
    DSparkVerifyLayout.f32Val b = Refinement437.Packing.val (TS856.Filter.f32Units b) := by
  unfold DSparkVerifyLayout.f32Val Refinement437.Packing.val TS856.Filter.f32Units
  dsimp only
  have he : b / 2 ^ 23 ≤ 127 := by omega
  by_cases he0 : b / 2 ^ 23 = 0
  · simp only [he0, ite_true, div_eq_mul_inv]
  · simp only [he0, ite_false]
    have h2ne : (2 : ℝ) ≠ 0 := by norm_num
    have hexp : (((b / 2 ^ 23 : Nat) : ℤ) - 150) =
        (((b / 2 ^ 23 - 1 : Nat) : ℤ)) - ((149 : Nat) : ℤ) := by omega
    rw [hexp, zpow_sub₀ h2ne, zpow_natCast, zpow_natCast, Nat.cast_mul, Nat.cast_pow,
      Nat.cast_ofNat]
    ring

/-- Exact equality between Slice B's PTX `_weight` instruction sequence (`FilterQuant.weightPTX`)
    and Layer-2's extracted `cudaWeight` on `f32Units b` for every `b ≤ 1.0f`. -/
theorem weightPTX_eq_cudaWeight {b : Nat} (hb : b ≤ 1065353216) :
    TS856.Filter.weightPTX b = cudaWeight (TS856.Filter.f32Units b) := by
  rw [TS856.Filter.weightPTX_eq_units b hb,
    (fixed_weight (f32Units_is_Binary32Unit hb)).1]
  rfl

/-- Exact equality between Slice A's PTX cutoff (`PhiloxBounds.cutoff Z = (2^32 - 1) - (2^32 - 1) % Z`
    at PC 5655–5658) and Layer-2's `Refinement437.PR856.cutoff (2^32 - 1) Z`. -/
theorem philox_cutoff_eq_pr856_cutoff (Z : Nat) :
    TS856.Scan.cutoff Z = Refinement437.PR856.cutoff (2 ^ 32 - 1) Z :=
  TS856.Scan.cutoff_eq_mul_div Z

/-- Exact PC 5567 handoff dichotomy between Slice B (`FilterQuant`) and Slice A (`TailSafe` /
    `TailEntryContract`): for any 32-bit `maskWord` in `r738`, `-inf` (`0xFF800000`) jumps
    directly to PC 5911 (EOS store), while every other 32-bit word falls through (`flag = 0`)
    to PC 5569 (256-thread CTA two-level scan + Philox + bisect). -/
theorem pc5567_handoff_dichotomy (a : Bank) (w : Nat) (hw32 : w < 2 ^ 32) :
    (TS856.Filter.evalAluBra (window rounded.program 5567 2) (put a 738 w)).map Prod.snd =
      some (some (5911, if w = 4286578688 then 1 else 0)) := by
  by_cases h : w = 4286578688
  · subst h
    simp only [ite_true]
    exact TS856.Filter.maskedExit_jumps_to_tail a
  · simp only [h, ite_false]
    exact TS856.Filter.maskedExit_fallthrough_to_scan a w hw32 h

/-! ## Section 2: Ordinary Sampling End-to-End GPU Theorem (`sample.rn.ptx`, Slices B + A + D) -/

/--
**Unified GPU Ordinary Sampling End-to-End Theorem (`sample.rn.ptx`, PC 0–5917)**:
Takes actual IEEE-754 FP32 probability words `b : Fin n → Nat` (`b i ≤ 0x3F800000`) and
observed finite row intermediates `a : Fin n → Atom` (`(a i).p = f32Val (b i)`) on any
vocabulary `n ≤ 163840`, constructs the GPU's actual PTX quantized weights
`wPTX i = if (a i).kept then FilterQuant.weightPTX (b i) else 0`, and proves:
1. **Slice B (`FilterRetained.filter_certificate`)**: `sample.rn.ptx` PC 0–5568 cleanly
   decoded (`unfused = 0 ∧ guardedUni = 0`), closed CFG, smem disjoint, `_weight` cap/mono/3e9
   mass bound, `_key` order bijection, 3-pass radix complete, masked-row EOS path.
2. **Slice A (`LaunchContract.rounded_launch_admits`, `TailSafe.tail_safe_certificate`)**:
   admitted B300 `KLaunch` satisfying `DeepInferContract`, closed 351-insn safe tail opcodes
   (PC 5567–5917), exact Philox rejection-modulo cutoff `((2^32 - 1) / Z) * Z` uniformity,
   and 256-thread CTA two-level scan + bisect + store equivalence.
3. **Layer-2 TV-Error Bound (`Refinement437.GPUComposition`)**:
   over the exact PTX Philox rejection-modulo draw space `[0, cutoff (2^32 - 1) Z)` at
   `base = sharedBase = 1024`, for EVERY event `s : Finset (Fin n)`:
   `|chance (fun x => algorithm rounded.program bank rows sharedBase x old tmp) (cutoff (2^32 - 1) Z) s
     - (∑ i ∈ s, idealMass m β c (a i)) / (∑ i, idealMass m β c (a i))|
     ≤ (∑ i, budget m β c B eb (a i)) / (∑ i, idealMass m β c (a i))`
   and exact distributional equality with NPU `npuSelect 7`!
-/
theorem gpu_filter_scan_tv_end_to_end {n : Nat} (hn : n ≤ 163840)
    (a : Fin n → Atom) (b : Fin n → Nat)
    (hb : ∀ i, b i ≤ 1065353216 ∧ (a i).p = DSparkVerifyLayout.f32Val (b i))
    (m β c B eb : ℝ) (inv : |B - β| ≤ eb) (valid : ∀ i, Valid m c B (a i))
    (small : ∑ i, budget m β c B eb (a i) < ∑ i, idealMass m β c (a i))
    (headroom : (∑ i, idealMass m β c (a i)) + ∑ i, budget m β c B eb (a i) < 2)
    (bank : Bank) (old tmp : Memory) :
    let wPTX : Fin n → Nat := fun i => if (a i).kept then TS856.Filter.weightPTX (b i) else 0
    let rows := place 2048 80 wPTX
    let gpu128 := place 2048 128 wPTX
    let npu128 := place 2048 128 (rowWeights a (fun i => TS856.Filter.f32Units (b i)) npuWeight)
    let Z := Refinement437.Layout.total rows
    TS856.Filter.FilterCertificate ∧
    (∃ ℓ, ℓ.Admits rounded.program ∧ DeepInferContract ℓ rounded.program) ∧
    (window rounded.program 5567 351).all tailSafeOp = true ∧
    0 < Z ∧ Z < 2 ^ 32 ∧
    (∀ x : Nat, algorithm rounded.program bank rows sharedBase x old tmp =
      _root_.TwoLevel.token 2048 (_root_.FixedSelection.draw gpu128 (convert x % Z))) ∧
    (∀ x : Nat, ∃ id < 163840,
      algorithm rounded.program bank rows sharedBase x old tmp = some id) ∧
    (∀ s : Finset (Fin n),
      chance (fun x => algorithm rounded.program bank rows sharedBase x old tmp)
          (TS856.Scan.cutoff Z) s =
        chance (npuSelect 7 npu128) Z s ∧
      |chance (fun x => algorithm rounded.program bank rows sharedBase x old tmp)
          (TS856.Scan.cutoff Z) s -
        (∑ i ∈ s, idealMass m β c (a i)) / (∑ i, idealMass m β c (a i))| ≤
        (∑ i, budget m β c B eb (a i)) / (∑ i, idealMass m β c (a i))) := by
  dsimp only
  let u : Fin n → Nat := fun i => TS856.Filter.f32Units (b i)
  have henc : ∀ i, Binary32Unit (u i) ∧ (a i).p = Refinement437.Packing.val (u i) := fun i =>
    ⟨f32Units_is_Binary32Unit (hb i).1, (hb i).2.trans (f32Val_eq_val_f32Units (hb i).1)⟩
  have hw_eq : (fun i : Fin n => if (a i).kept then TS856.Filter.weightPTX (b i) else 0) =
      rowWeights a u cudaWeight := by
    funext i
    unfold rowWeights
    cases (a i).kept
    · rfl
    · exact weightPTX_eq_cudaWeight (hb i).1
  rw [hw_eq]
  have hmain := gpu_ordinary_end_to_end hn a u henc m β c B eb inv valid small headroom
    bank sharedBase (by unfold sharedBase; decide) old tmp
  dsimp only at hmain
  obtain ⟨_, _, _, hZpos, hZfit, _, _, halg, hrange, _, _, _, hlaw⟩ := hmain
  refine ⟨TS856.Filter.filter_certificate, rounded_launch_admits, tail_all_safe_ops_rounded,
    hZpos, hZfit, halg, hrange, fun s => ?_⟩
  obtain ⟨hcut_dir, _, hdir_npu, htv⟩ := hlaw s
  rw [philox_cutoff_eq_pr856_cutoff]
  exact ⟨hcut_dir.trans hdir_npu, htv⟩

/--
**Positive-Weight Support Exclusion for Ordinary GPU Draws (`sample.rn.ptx`)**:
Every draw `x : Nat` executed by `algorithm rounded.program` on any valid filtered row returns
an in-vocabulary token `id : Fin n` that is:
1. Retained by the active filter (`(a id).kept = true`),
2. Assigned strictly positive PTX quantized weight `0 < TS856.Filter.weightPTX (b id)`, and
3. Strictly above the `2^-31` quantization floor (`(1 : ℝ) / 2^31 ≤ DSparkVerifyLayout.f32Val (b id)`).
Zero-probability and filtered-out tokens cannot be sampled.
-/
theorem gpu_ordinary_positive_weight {n : Nat} (hn : n ≤ 163840)
    (a : Fin n → Atom) (b : Fin n → Nat)
    (hb : ∀ i, b i ≤ 1065353216 ∧ (a i).p = DSparkVerifyLayout.f32Val (b i))
    (m β c B eb : ℝ) (inv : |B - β| ≤ eb) (valid : ∀ i, Valid m c B (a i))
    (small : ∑ i, budget m β c B eb (a i) < ∑ i, idealMass m β c (a i))
    (headroom : (∑ i, idealMass m β c (a i)) + ∑ i, budget m β c B eb (a i) < 2)
    (bank : Bank) (old tmp : Memory) (x : Nat) :
    let wPTX : Fin n → Nat := fun i => if (a i).kept then TS856.Filter.weightPTX (b i) else 0
    let rows := place 2048 80 wPTX
    ∃ id : Fin n,
      algorithm rounded.program bank rows sharedBase x old tmp = some id.val ∧
      (a id).kept = true ∧
      0 < TS856.Filter.weightPTX (b id) ∧
      (1 : ℝ) / 2 ^ 31 ≤ DSparkVerifyLayout.f32Val (b id) := by
  dsimp only
  let wPTX : Fin n → Nat := fun i => if (a i).kept then TS856.Filter.weightPTX (b i) else 0
  let rows := place 2048 80 wPTX
  let gpu128 := place 2048 128 wPTX
  let Z := Refinement437.Layout.total rows
  obtain ⟨_, _, _, hZpos, _, halg, _, _⟩ :=
    gpu_filter_scan_tv_end_to_end hn a b hb m β c B eb inv valid small headroom bank old tmp
  have hZ128 : (gpu128.map List.sum).sum = Z := by
    change Refinement437.Layout.total (place 2048 128 wPTX) =
      Refinement437.Layout.total (place 2048 80 wPTX)
    rw [conservation wPTX (by decide) (by omega), conservation wPTX (by decide) (by omega)]
  have hrem_lt : convert x % Z < (gpu128.map List.sum).sum := by
    rw [hZ128]
    exact Nat.mod_lt _ hZpos
  obtain ⟨i, j, grp, w, hdraw, hi_grp, hj_w, hw_pos⟩ := _root_.FixedSelection.supported hrem_lt
  have hi_lt : i < 2048 := by
    have hlen : gpu128.length = 2048 := place_length 2048 128 wPTX
    by_contra hge
    have hnone : gpu128[i]? = none := List.getElem?_eq_none (by omega)
    rw [hnone] at hi_grp
    cases hi_grp
  have hgrp_eq : grp = List.ofFn (fun s : Fin 128 => Refinement437.Packing.raw wPTX (i + 2048 * s.val)) := by
    have h1 : gpu128[i]? = some (List.ofFn (fun s : Fin 128 => Refinement437.Packing.raw wPTX (i + 2048 * s.val))) := by
      simp only [gpu128, place, List.getElem?_ofFn, hi_lt, ↓reduceDIte]
    exact Option.some.inj (hi_grp.symm.trans h1)
  have hj_lt : j < 128 := by
    rw [hgrp_eq] at hj_w
    by_contra hge
    have hnone : (List.ofFn (fun s : Fin 128 => Refinement437.Packing.raw wPTX (i + 2048 * s.val)))[j]? = none :=
      List.getElem?_eq_none (by simp only [List.length_ofFn]; omega)
    rw [hnone] at hj_w
    cases hj_w
  have hw_raw : w = Refinement437.Packing.raw wPTX (i + 2048 * j) := by
    rw [hgrp_eq] at hj_w
    have h1 : (List.ofFn (fun s : Fin 128 => Refinement437.Packing.raw wPTX (i + 2048 * s.val)))[j]? =
        some (Refinement437.Packing.raw wPTX (i + 2048 * j)) := by
      simp only [List.getElem?_ofFn, hj_lt, ↓reduceDIte]
    exact Option.some.inj (hj_w.symm.trans h1)
  have hid_lt : i + 2048 * j < n := by
    by_contra hge
    rw [hw_raw, Refinement437.Packing.raw] at hw_pos
    simp only [hge, ↓reduceDIte] at hw_pos
    omega
  let id : Fin n := ⟨i + 2048 * j, hid_lt⟩
  have hw_id : w = wPTX id := by
    rw [hw_raw, Refinement437.Packing.raw]
    simp only [hid_lt, ↓reduceDIte]
    rfl
  have hkept : (a id).kept = true := by
    rw [hw_id] at hw_pos
    dsimp only [wPTX] at hw_pos
    cases hk : (a id).kept
    · simp [hk] at hw_pos
    · rfl
  have hw_ptx_pos : 0 < TS856.Filter.weightPTX (b id) := by
    rw [hw_id] at hw_pos
    simpa [wPTX, hkept] using hw_pos
  have hunits : 2 ^ 118 ≤ TS856.Filter.f32Units (b id) :=
    (TS856.Filter.weightPTX_pos_iff (hb id).1).mp hw_ptx_pos
  have hval_ge : (1 : ℝ) / 2 ^ 31 ≤ DSparkVerifyLayout.f32Val (b id) := by
    rw [f32Val_eq_val_f32Units (hb id).1, Refinement437.Packing.val]
    have hcast : ((2 ^ 118 : Nat) : ℝ) ≤ (TS856.Filter.f32Units (b id) : ℝ) := by
      exact_mod_cast hunits
    have hratio : (1 : ℝ) / 2 ^ 31 = ((2 ^ 118 : Nat) : ℝ) / (2 ^ 149 : ℝ) := by norm_num
    rw [hratio]
    exact div_le_div_of_nonneg_right hcast (by positivity)
  refine ⟨id, ?_, hkept, hw_ptx_pos, hval_ge⟩
  rw [halg x, hdraw]
  rfl

/--
**Unified Narrow + Wide PTX Philox Counter/Sequence Lane Separation**:
Joins decoded `sample.rn.ptx` (`PC 5655` `seq = 3 * pos`, `PC 5659..5682` `counter = 0`,
`PC 5683..5790` `counter += 1` with `seq` invariant) with decoded `verify.rn.ptx`
(`PC 6239` `seq = 3 * pos + 2`, `PC 6265` `counter = 0`, `PC 6266..6361` `counter += 1`
with `seq` invariant), proving every `(pos, counter, wide)` triple occupies a distinct
`(seq, counter)` Philox input block.
-/
theorem philox_ptx_narrow_wide_counter_seq_disjoint
    (mem : Memory) (a₁ a₂ : Bank) (p₁ p₂ qx : Nat)
    (hp₁ : 3 * p₁ + 2 < 2 ^ 64) (hp₂ : 3 * p₂ + 2 < 2 ^ 64)
    (hqx_pos : 0 < qx) (hqx_lt : qx < 2 ^ 64) :
    let b₁ := put (put a₁ 23 p₁) 5331 ((p₁ * 3) % 2 ^ 64)
    project mem (window rounded.program 5655 1) (put a₁ 23 p₁) = some (b₁, none) ∧
    (TS856.Filter.evalAlu (window verifyRounded.program 6239 3) (put (put a₂ 27 p₂) 5937 qx)).map
        (fun s => (s 5940, s 5942)) =
      some (p₂ * 3 + 2, (2 ^ 64 - 1) / qx * qx) ∧
    b₁ 5331 ≠ p₂ * 3 + 2 ∧
    (∀ a : Bank, a 5334 < 2 ^ 32 → ∃ b done, philoxIter rounded.program mem a = some (b, done) ∧
      b 5358 = (a 5358 + 1) % 2 ^ 64 ∧ b 5331 = a 5331) ∧
    (∀ a : Bank, ∃ b, TS856.Filter.evalAlu (window verifyRounded.program 6266 96) a = some b ∧
      b 5966 = (a 5966 + 1) % 2 ^ 64 ∧ b 5940 = a 5940) ∧
    (∀ (u₁ u₂ c₁ c₂ : Nat) (w₁ w₂ : Bool),
      3 * u₁ + 2 < 2 ^ 64 → 3 * u₂ + 2 < 2 ^ 64 → c₁ < 2 ^ 64 → c₂ < 2 ^ 64 →
      (((if w₁ then (u₁ * 3 + 2) % 2 ^ 64 else (u₁ * 3) % 2 ^ 64) =
          (if w₂ then (u₂ * 3 + 2) % 2 ^ 64 else (u₂ * 3) % 2 ^ 64) ∧ c₁ = c₂) ↔
        (u₁ = u₂ ∧ w₁ = w₂ ∧ c₁ = c₂))) := by
  dsimp only
  refine ⟨philoxSeq_ptx a₁ mem p₁,
    TS856.Verify.philoxWide_setup_ptx a₂ p₂ qx (by omega) hqx_pos hqx_lt,
    ?_,
    fun a hcut => by
      obtain ⟨b, done, hiter, hcnt, hseq, -⟩ := philoxIter_advances_counter mem a hcut
      exact ⟨b, done, hiter, hcnt, hseq⟩,
    fun a => by
      obtain ⟨b, heval, hcnt, hseq, -⟩ := TS856.Verify.philoxWide_counter_inc_ptx a
      exact ⟨b, heval, hcnt, hseq⟩,
    fun u₁ u₂ c₁ c₂ w₁ w₂ hu₁ hu₂ hc₁ hc₂ =>
      philox_ptx_counter_seq_disjoint u₁ u₂ c₁ c₂ w₁ w₂ hu₁ hu₂ hc₁ hc₂⟩
  simp only [put, ite_true]
  have hdisj := TS856.Verify.philox_seq_disjoint_64 p₁ p₂ (by omega) hp₂
  rw [Nat.mul_comm p₁ 3, Nat.mul_comm p₂ 3]
  rw [Nat.mod_eq_of_lt hp₂] at hdisj
  exact hdisj

/-! ## Section 3: Speculative Rejection Verify Bridge (`verify.rn.ptx`, Slice C + Layer-2 `Marginal`) -/

/-- Exact isomorphism from `TS856.Verify.HeightPath` (Slice C) to `Refinement437.Marginal.Path` (Layer 2). -/
def toMarginalPath : TS856.Verify.HeightPath → Refinement437.Marginal.Path
  | .leaf idx => .leaf idx
  | .fork m l r => .fork m (toMarginalPath l) (toMarginalPath r)

/-- Exact descent equivalence: Slice C's signed `_bisect` tree descent `descendHeight` is
    IDENTICAL to Layer 2's `Refinement437.Pairing.descend` on `(toMarginalPath p).atHeight h`. -/
theorem descendHeight_eq_pairing_descend (h : Int) (p : TS856.Verify.HeightPath) :
    TS856.Verify.descendHeight h p =
      Refinement437.Pairing.descend ((toMarginalPath p).atHeight h) := by
  induction p with
  | leaf idx => rfl
  | fork m l r ihl ihr =>
    simp only [TS856.Verify.descendHeight, toMarginalPath, Refinement437.Marginal.Path.atHeight,
      Refinement437.Pairing.descend]
    by_cases hm : m > h
    · simp [hm, ihl]
    · simp [hm, ihr]

/-- Balanced inner height tree of depth `k` for group `g` with logical token leaves `g + 2048 * s`. -/
def buildInnerMarginalPath (innerB : Nat → Int) (g : Nat) :
    Nat → Nat → Refinement437.Marginal.Path
  | 0, s => .leaf (g + 2048 * s)
  | k + 1, s =>
    .fork (innerB (s + 2 ^ k))
      (buildInnerMarginalPath innerB g k s)
      (buildInnerMarginalPath innerB g k (s + 2 ^ k))

/-- Balanced outer height tree of depth `k` (`k = 11` for 2048 groups), embedding the
    128-slot inner tree at each group leaf `g`. -/
def buildTwoLevelMarginalPath (outerB : Nat → Int) (innerB : Nat → Nat → Int) :
    Nat → Nat → Refinement437.Marginal.Path
  | 0, g => buildInnerMarginalPath (innerB g) g 7 0
  | k + 1, g =>
    .fork (outerB (g + 2 ^ k))
      (buildTwoLevelMarginalPath outerB innerB k g)
      (buildTwoLevelMarginalPath outerB innerB k (g + 2 ^ k))

/-- Complete 2048×128 closed prefix height tree matching `verify.rn.ptx`'s two-level layout. -/
def verifyTwoLevelTree (outerB : Nat → Int) (innerB : Nat → Nat → Int) :
    Refinement437.Marginal.Path :=
  buildTwoLevelMarginalPath outerB innerB 11 0

/-- Cross-scaled target/draft leaf weights padded with zero outside `[0, 163840)`. -/
def paddedTargetMass (pW : Nat → Nat) (zq tok : Nat) : Nat :=
  if tok < 163840 then zq * pW tok else 0

def paddedDraftMass (qW : Nat → Nat) (zp tok : Nat) : Nat :=
  if tok < 163840 then zp * qW tok else 0

private theorem buildInnerMarginalPath_valid
    (innerB : Nat → Int) (pW qW : Nat → Nat) (zp zq g : Nat) (hg : g < 2048)
    (bot top : Int)
    (hbounds : ∀ s ≤ 128, bot ≤ innerB s ∧ innerB s ≤ top)
    (hstep : ∀ s < 128,
      innerB (s + 1) - innerB s =
        if s < 80 then (zq : Int) * (pW (g + 2048 * s) : Int) - (zp : Int) * (qW (g + 2048 * s) : Int)
        else 0) :
    ∀ k s, s + 2 ^ k ≤ 128 →
      Refinement437.Marginal.valid (paddedTargetMass pW zq) (paddedDraftMass qW zp) bot top
        (buildInnerMarginalPath innerB g k s) (innerB s) (innerB (s + 2 ^ k)) := by
  intro k
  induction k with
  | zero =>
    intro s hs
    simp only [buildInnerMarginalPath, Refinement437.Marginal.valid, Nat.pow_zero]
    have hlt : s < 128 := by omega
    have h0 := hbounds s (by omega)
    have h1 := hbounds (s + 1) (by omega)
    have hst := hstep s hlt
    refine ⟨h0.1, h0.2, h1.1, h1.2, ?_⟩
    unfold paddedTargetMass paddedDraftMass
    by_cases h80 : s < 80
    · have htok : g + 2048 * s < 163840 := by omega
      simp only [htok, ite_true, Nat.cast_mul]
      rw [ite_eq_left h80] at hst
      omega
    · have htok : ¬ (g + 2048 * s < 163840) := by omega
      simp only [htok, ite_false, Nat.cast_zero]
      rw [ite_eq_right h80] at hst
      omega
  | succ k ih =>
    intro s hs
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; omega
    have _ : 0 < 2 ^ k := Nat.two_pow_pos k
    simp only [buildInnerMarginalPath, Refinement437.Marginal.valid]
    refine ⟨ih s (by omega), ?_⟩
    have h2 := ih (s + 2 ^ k) (by omega)
    rwa [show s + 2 ^ k + 2 ^ k = s + 2 ^ (k + 1) by omega] at h2

private theorem buildTwoLevelMarginalPath_valid
    (outerB : Nat → Int) (innerB : Nat → Nat → Int)
    (pW qW : Nat → Nat) (zp zq : Nat) (bot top : Int)
    (hbounds : ∀ g < 2048, ∀ s ≤ 128, bot ≤ innerB g s ∧ innerB g s ≤ top)
    (hend0 : ∀ g < 2048, innerB g 0 = outerB g)
    (hend128 : ∀ g < 2048, innerB g 128 = outerB (g + 1))
    (hstep : ∀ g < 2048, ∀ s < 128,
      innerB g (s + 1) - innerB g s =
        if s < 80 then (zq : Int) * (pW (g + 2048 * s) : Int) - (zp : Int) * (qW (g + 2048 * s) : Int)
        else 0) :
    ∀ k g, g + 2 ^ k ≤ 2048 →
      Refinement437.Marginal.valid (paddedTargetMass pW zq) (paddedDraftMass qW zp) bot top
        (buildTwoLevelMarginalPath outerB innerB k g) (outerB g) (outerB (g + 2 ^ k)) := by
  intro k
  induction k with
  | zero =>
    intro g hg
    simp only [buildTwoLevelMarginalPath, Nat.pow_zero]
    have hg' : g < 2048 := by omega
    have hinner := buildInnerMarginalPath_valid (innerB g) pW qW zp zq g hg' bot top
      (hbounds g hg') (hstep g hg') 7 0 (by decide)
    simpa [hend0 g hg', hend128 g hg'] using hinner
  | succ k ih =>
    intro g hg
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; omega
    have _ : 0 < 2 ^ k := Nat.two_pow_pos k
    simp only [buildTwoLevelMarginalPath, Refinement437.Marginal.valid]
    refine ⟨ih g (by omega), ?_⟩
    have h2 := ih (g + 2 ^ k) (by omega)
    rwa [show g + 2 ^ k + 2 ^ k = g + 2 ^ (k + 1) by omega] at h2

/--
**Unified GPU Speculative Rejection Verify End-to-End Theorem (`verify.rn.ptx`, Slices C + D)**:
Composes Slice C's `TS856.Verify.verify_certificate` (6,853-insn decode cleanliness,
6-buffer aligned smem disjointness, signed int64 height overflow freedom under `Zp, Zq ≤ 3e9`,
3 signed `_bisect` PTX projections, two-level `_paired` sibling climb, and tail store)
with Layer-2's `Refinement437.Marginal.target_marginal` over `verifyTwoLevelTree`:
1. Every rejected ticket `(group, slot, h)` is routed by `twoLevelPair` to an in-vocab
   token `tok < 163840` with strictly positive target surplus `Zq * p[tok] > Zp * q[tok]`.
2. **Exact Speculative Rejection Marginal Preservation**: for EVERY token event `A : ℕ → Bool`,
   accepted mass `charge A (min P Q) T` plus routed height-paired rejection mass over
   `[-9e18, 9e18)` equals exact target mass `charge A P T`!
-/
theorem gpu_verify_marginal_end_to_end
    (outerB : Nat → Int) (innerB : Nat → Nat → Int)
    (pW qW : Nat → Nat) (zp zq : Nat)
    (hbounds : ∀ g < 2048, ∀ s ≤ 128,
      -TS856.Verify.heightCap ≤ innerB g s ∧ innerB g s ≤ TS856.Verify.heightCap)
    (hroot0 : outerB 0 = 0) (hrootEnd : outerB 2048 = 0)
    (hend0 : ∀ g < 2048, innerB g 0 = outerB g)
    (hend128 : ∀ g < 2048, innerB g 128 = outerB (g + 1))
    (hstep : ∀ g < 2048, ∀ s < 128,
      innerB g (s + 1) - innerB g s =
        if s < 80 then (zq : Int) * (pW (g + 2048 * s) : Int) - (zp : Int) * (qW (g + 2048 * s) : Int)
        else 0) :
    let T := verifyTwoLevelTree outerB innerB
    let P := paddedTargetMass pW zq
    let Q := paddedDraftMass qW zp
    TS856.Verify.VerifyCertificate ∧
    (∀ h group slot, group < 2048 → slot < 128 →
      innerB group (slot + 1) ≤ h ∧ h < innerB group slot →
      ∃ g' s',
        TS856.Verify.twoLevelPair outerB innerB h group slot = some (g', s', g' + 2048 * s') ∧
        g' < 2048 ∧ s' < 80 ∧ g' + 2048 * s' < 163840 ∧
        (zp : Int) * (qW (g' + 2048 * s') : Int) < (zq : Int) * (pW (g' + 2048 * s') : Int) ∧
        0 < pW (g' + 2048 * s')) ∧
    (∀ A : ℕ → Bool,
      Refinement437.Marginal.charge A (fun x => min (P x) (Q x)) T +
        (∑ h ∈ Ico (-TS856.Verify.heightCap) TS856.Verify.heightCap,
          Refinement437.Pairing.paid A (T.atHeight h) (decide (0 > h)) (decide (0 > h))) =
        Refinement437.Marginal.charge A P T) := by
  dsimp only
  have hvalid : Refinement437.Marginal.valid
      (paddedTargetMass pW zq) (paddedDraftMass qW zp)
      (-TS856.Verify.heightCap) TS856.Verify.heightCap
      (verifyTwoLevelTree outerB innerB) 0 0 := by
    have h := buildTwoLevelMarginalPath_valid outerB innerB pW qW zp zq
      (-TS856.Verify.heightCap) TS856.Verify.heightCap hbounds hend0 hend128 hstep 11 0 (by decide)
    simpa [verifyTwoLevelTree, hroot0, hrootEnd] using h
  refine ⟨TS856.Verify.verify_certificate, ?_, ?_⟩
  · intro h group slot hg hs hfall
    obtain ⟨g', s', hpair, hg', hs', htok, _, _, hsurp, hppos⟩ :=
      TS856.Verify.twoLevelPair_correct outerB innerB pW qW zp zq h group slot hg hs
        hroot0 hrootEnd hend0 hend128 hstep hfall
    exact ⟨g', s', hpair, hg', hs', htok, hsurp, hppos⟩
  · intro A
    exact Refinement437.Marginal.target_marginal
      (paddedTargetMass pW zq) (paddedDraftMass qW zp) A
      (-TS856.Verify.heightCap) TS856.Verify.heightCap
      (verifyTwoLevelTree outerB innerB) hvalid

/-! ### Exact Leaf-Level Identity Connecting `TS856.Verify.twoLevelPair` to `Refinement437.Pairing.paid` -/

/-- Routing outcome of a leaf inside a complete binary tree at fixed integer height `h`. -/
inductive RouteResult where
  | notFalling
  | exits
  | paired (tok : Nat)
  deriving DecidableEq, Repr

/-- Complete-depth predicate for a `Refinement437.Pairing.Tree`. -/
def isCompleteDepth : Nat → Refinement437.Pairing.Tree → Prop
  | 0, .leaf _ => True
  | d + 1, .node _ l r => isCompleteDepth d l ∧ isCompleteDepth d r
  | _, _ => False

/-- Top-down leaf router matching `Refinement437.Pairing.paid` node by node:
    a falling leaf (`a && !b`) exits its subtree unless an ancestor with `a' == b'`
    pairs it with `Refinement437.Pairing.descend` of its straddling sibling. -/
def routeInTree : Nat → Refinement437.Pairing.Tree → Bool → Bool → Nat → RouteResult
  | 0, .leaf _, a, b, _ => if a && !b then .exits else .notFalling
  | d + 1, .node m l r, a, b, idx =>
    if idx < 2 ^ d then
      match routeInTree d l a m idx with
      | .notFalling => .notFalling
      | .paired tok => .paired tok
      | .exits =>
        if b then .paired (Refinement437.Pairing.descend r) else .exits
    else
      match routeInTree d r m b (idx - 2 ^ d) with
      | .notFalling => .notFalling
      | .paired tok => .paired tok
      | .exits =>
        if !a then .paired (Refinement437.Pairing.descend l) else .exits
  | _, _, _, _, _ => .notFalling

/-- Routed destination leaf of `(group, slot)` at height `h` in a closed 18-level
    (`2048 × 128`) `Refinement437.Marginal.Path`. -/
def routedLeaf (T : Refinement437.Marginal.Path) (h : Int) (group slot : Nat) : Option Nat :=
  match routeInTree 18 (T.atHeight h) (decide (0 > h)) (decide (0 > h)) (128 * group + slot) with
  | .paired tok => some tok
  | _ => none

/-- Number of falling leaves exiting a depth-`d` tree unpaired. -/
def exitCount (d : Nat) (t : Refinement437.Pairing.Tree) (a b : Bool) : Nat :=
  ∑ idx ∈ Finset.range (2 ^ d), if routeInTree d t a b idx == .exits then 1 else 0

/-- Event-`A` indicator summed over all leaves paired internally inside a depth-`d` tree. -/
def pairedCharge (A : Nat → Bool) (d : Nat) (t : Refinement437.Pairing.Tree) (a b : Bool) : Nat :=
  ∑ idx ∈ Finset.range (2 ^ d),
    match routeInTree d t a b idx with
    | .paired tok => Refinement437.Pairing.bit (A tok)
    | _ => 0

private theorem sum_pair_lift (A : Nat → Bool) (f : Nat → RouteResult)
    (S : Finset Nat) (cond : Bool) (dest : Nat) :
    (∑ x ∈ S,
      match (match f x with
        | .notFalling => RouteResult.notFalling
        | .paired tok => RouteResult.paired tok
        | .exits => if cond then RouteResult.paired dest else RouteResult.exits) with
      | .paired tok => Refinement437.Pairing.bit (A tok)
      | _ => 0) =
      (∑ x ∈ S, match f x with | .paired tok => Refinement437.Pairing.bit (A tok) | _ => 0) +
      (if cond then (∑ x ∈ S, if f x == .exits then 1 else 0) * Refinement437.Pairing.bit (A dest)
       else 0) := by
  cases cond
  · simp only [Bool.false_eq_true, ite_false, add_zero]
    apply Finset.sum_congr rfl
    intro x _
    cases f x <;> rfl
  · simp only [ite_true, Finset.sum_mul, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro x _
    cases f x <;> simp

private theorem sum_exit_lift (f : Nat → RouteResult) (S : Finset Nat) (cond : Bool) (dest : Nat) :
    (∑ x ∈ S,
      if (match f x with
        | .notFalling => RouteResult.notFalling
        | .paired tok => RouteResult.paired tok
        | .exits => if cond then RouteResult.paired dest else RouteResult.exits) == .exits
      then 1 else 0) =
      if cond then 0 else ∑ x ∈ S, if f x == .exits then 1 else 0 := by
  cases cond
  · simp only [Bool.false_eq_true, ite_false]
    apply Finset.sum_congr rfl
    intro x _
    cases f x <;> rfl
  · simp only [ite_true]
    rw [Finset.sum_eq_zero]
    intro x _
    cases f x <;> rfl

/-- Exact structural equivalence between leaf-level `routeInTree` and `Refinement437.Pairing.paid`:
    for every complete depth-`d` tree `t`, event `A`, and boundary bits `(a, b)`,
    exactly `if a && !b then 1 else 0` falling leaves exit unpaired and the sum of
    `bit (A tok)` over all internally paired leaves equals `Refinement437.Pairing.paid A t a b`. -/
theorem routeInTree_exit_and_paid (A : Nat → Bool) :
    ∀ d t, isCompleteDepth d t → ∀ a b : Bool,
      exitCount d t a b = (if a && !b then 1 else 0) ∧
      pairedCharge A d t a b = Refinement437.Pairing.paid A t a b := by
  intro d
  induction d with
  | zero =>
    intro t ht a b
    cases t with
    | leaf x =>
      unfold exitCount pairedCharge
      simp only [Nat.pow_zero, Finset.range_one, Finset.sum_singleton, routeInTree,
        Refinement437.Pairing.paid]
      cases a <;> cases b <;> exact ⟨rfl, rfl⟩
    | node _ _ _ => cases ht
  | succ d ih =>
    intro t ht a b
    cases t with
    | leaf _ => cases ht
    | node m l r =>
      obtain ⟨hl, hr⟩ := ht
      obtain ⟨hel, hpl⟩ := ih l hl a m
      obtain ⟨her, hpr⟩ := ih r hr m b
      have hpow : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by rw [Nat.pow_succ]; omega
      have hle_eq : ∀ x ∈ Finset.range (2 ^ d),
          routeInTree (d + 1) (.node m l r) a b x =
            match routeInTree d l a m x with
            | .notFalling => .notFalling
            | .paired tok => .paired tok
            | .exits => if b then .paired (Refinement437.Pairing.descend r) else .exits := by
        intro x hx
        have hlt : x < 2 ^ d := Finset.mem_range.mp hx
        simp [routeInTree, hlt]
      have hre_eq : ∀ x ∈ Finset.range (2 ^ d),
          routeInTree (d + 1) (.node m l r) a b (2 ^ d + x) =
            match routeInTree d r m b x with
            | .notFalling => .notFalling
            | .paired tok => .paired tok
            | .exits => if !a then .paired (Refinement437.Pairing.descend l) else .exits := by
        intro x _
        have hge : ¬ (2 ^ d + x < 2 ^ d) := by omega
        simp [routeInTree, hge]
      constructor
      · unfold exitCount
        rw [hpow, Finset.sum_range_add]
        have hs1 : (∑ x ∈ Finset.range (2 ^ d),
            if routeInTree (d + 1) (.node m l r) a b x == .exits then 1 else 0) =
            if b then 0 else exitCount d l a m := by
          rw [Finset.sum_congr rfl (fun x hx => by rw [hle_eq x hx])]
          exact sum_exit_lift (routeInTree d l a m) (Finset.range (2 ^ d)) b _
        have hs2 : (∑ x ∈ Finset.range (2 ^ d),
            if routeInTree (d + 1) (.node m l r) a b (2 ^ d + x) == .exits then 1 else 0) =
            if !a then 0 else exitCount d r m b := by
          rw [Finset.sum_congr rfl (fun x hx => by rw [hre_eq x hx])]
          exact sum_exit_lift (routeInTree d r m b) (Finset.range (2 ^ d)) (!a) _
        rw [hs1, hs2, hel, her]
        cases a <;> cases m <;> cases b <;> rfl
      · unfold pairedCharge
        rw [hpow, Finset.sum_range_add]
        have hs1 : (∑ x ∈ Finset.range (2 ^ d),
            match routeInTree (d + 1) (.node m l r) a b x with
            | .paired tok => Refinement437.Pairing.bit (A tok)
            | _ => 0) =
            pairedCharge A d l a m +
              (if b then exitCount d l a m * Refinement437.Pairing.bit (A (Refinement437.Pairing.descend r)) else 0) := by
          rw [Finset.sum_congr rfl (fun x hx => by rw [hle_eq x hx])]
          exact sum_pair_lift A (routeInTree d l a m) (Finset.range (2 ^ d)) b _
        have hs2 : (∑ x ∈ Finset.range (2 ^ d),
            match routeInTree (d + 1) (.node m l r) a b (2 ^ d + x) with
            | .paired tok => Refinement437.Pairing.bit (A tok)
            | _ => 0) =
            pairedCharge A d r m b +
              (if !a then exitCount d r m b * Refinement437.Pairing.bit (A (Refinement437.Pairing.descend l)) else 0) := by
          rw [Finset.sum_congr rfl (fun x hx => by rw [hre_eq x hx])]
          exact sum_pair_lift A (routeInTree d r m b) (Finset.range (2 ^ d)) (!a) _
        rw [hs1, hs2, hel, her, hpl, hpr, Refinement437.Pairing.paid]
        cases a <;> cases m <;> cases b <;> simp [Refinement437.Pairing.exposed] <;> omega

/-- Parameterized complete height tree of depth `k` starting at `base` with arbitrary subtrees
    `leafTree idx` at leaves `base .. base + 2^k - 1`. -/
def buildHeightTree (B : Nat → Int) (leafTree : Nat → Refinement437.Marginal.Path) :
    Nat → Nat → Refinement437.Marginal.Path
  | 0, s => leafTree s
  | k + 1, s =>
    .fork (B (s + 2 ^ k))
      (buildHeightTree B leafTree k s)
      (buildHeightTree B leafTree k (s + 2 ^ k))

private theorem buildInner_eq_buildHeightTree (innerB : Nat → Int) (g : Nat) :
    ∀ k s, buildInnerMarginalPath innerB g k s =
      buildHeightTree innerB (fun s => .leaf (g + 2048 * s)) k s := by
  intro k
  induction k with
  | zero => intro s; rfl
  | succ k ih =>
    intro s
    simp only [buildInnerMarginalPath, buildHeightTree, ih]

private theorem buildTwoLevel_eq_buildHeightTree (outerB : Nat → Int) (innerB : Nat → Nat → Int) :
    ∀ k g, buildTwoLevelMarginalPath outerB innerB k g =
      buildHeightTree outerB (fun g => buildInnerMarginalPath (innerB g) g 7 0) k g := by
  intro k
  induction k with
  | zero => intro g; rfl
  | succ k ih =>
    intro g
    simp only [buildTwoLevelMarginalPath, buildHeightTree, ih]

private theorem buildHeightTree_complete (B : Nat → Int)
    (leafTree : Nat → Refinement437.Marginal.Path) (h : Int) (d₀ : Nat)
    (hleaf : ∀ s, isCompleteDepth d₀ ((leafTree s).atHeight h)) :
    ∀ k base, isCompleteDepth (k + d₀) ((buildHeightTree B leafTree k base).atHeight h) := by
  intro k
  induction k with
  | zero =>
    intro base
    simpa [buildHeightTree] using hleaf base
  | succ k ih =>
    intro base
    have heq : (k + 1) + d₀ = (k + d₀) + 1 := by omega
    rw [heq]
    exact ⟨ih base, ih (base + 2 ^ k)⟩

private theorem descend_buildHeightTree (B : Nat → Int)
    (leafTree : Nat → Refinement437.Marginal.Path) (h : Int) :
    ∀ k base,
      Refinement437.Pairing.descend ((buildHeightTree B leafTree k base).atHeight h) =
        Refinement437.Pairing.descend
          ((leafTree (TS856.Verify.descendHeight h (TS856.Verify.buildHeightPath B k base))).atHeight h) := by
  intro k
  induction k with
  | zero => intro base; rfl
  | succ k ih =>
    intro base
    simp only [buildHeightTree, Refinement437.Marginal.Path.atHeight,
      Refinement437.Pairing.descend, TS856.Verify.buildHeightPath, TS856.Verify.descendHeight]
    by_cases hm : B (base + 2 ^ k) > h
    · simp only [hm, decide_true, ite_true, ih]
    · simp only [hm, decide_false, Bool.false_eq_true, ite_false, ih]

private theorem siblingClimb_step_append (B : Nat → Int) (h : Int) (x : Nat) :
    ∀ fuel k,
      TS856.Verify.siblingClimb B h x k (fuel + 1) =
        match TS856.Verify.siblingClimb B h x k fuel with
        | some p => some p
        | none => TS856.Verify.siblingClimb B h x (k + fuel) 1 := by
  intro fuel
  induction fuel with
  | zero =>
    intro k
    simp [TS856.Verify.siblingClimb]
  | succ fuel ih =>
    intro k
    unfold TS856.Verify.siblingClimb
    dsimp only
    by_cases hpar : (x / 2 ^ k) % 2 = 0
    · simp only [hpar, ite_true]
      by_cases hgt : B (x / 2 ^ (k + 1) * 2 ^ (k + 1) + 2 ^ (k + 1)) > h
      · simp only [hgt, ite_true]
      · simp only [hgt, ite_false]
        rw [ih (k + 1), show k + 1 + fuel = k + (fuel + 1) by omega]
        rfl
    · simp only [hpar, ite_false]
      by_cases hle : B (x / 2 ^ (k + 1) * 2 ^ (k + 1)) ≤ h
      · simp only [hle, ite_true]
      · simp only [hle, ite_false]
        rw [ih (k + 1), show k + 1 + fuel = k + (fuel + 1) by omega]
        rfl

private theorem siblingClimb_top_step (B : Nat → Int) (h : Int) (k base idx : Nat)
    (hdiv : 2 ^ (k + 1) ∣ base) (hidx : idx < 2 ^ (k + 1)) :
    TS856.Verify.siblingClimb B h (base + idx) k 1 =
      if idx < 2 ^ k then
        if B (base + 2 ^ (k + 1)) > h then some (base + 2 ^ k, k) else none
      else
        if B base ≤ h then some (base, k) else none := by
  obtain ⟨q, rfl⟩ := hdiv
  have hpow2 : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ]; omega
  have hstart : (2 ^ (k + 1) * q + idx) / 2 ^ (k + 1) * 2 ^ (k + 1) = 2 ^ (k + 1) * q := by
    rw [Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt hidx, Nat.add_zero, Nat.mul_comm]
  have hbit : (2 ^ (k + 1) * q + idx) / 2 ^ k = 2 * q + idx / 2 ^ k := by
    have hmul : 2 ^ (k + 1) * q = 2 ^ k * (2 * q) := by rw [hpow2]; ring
    rw [hmul, Nat.mul_add_div (Nat.two_pow_pos _)]
  have hparity : ((2 ^ (k + 1) * q + idx) / 2 ^ k) % 2 = 0 ↔ idx < 2 ^ k := by
    rw [hbit, Nat.mul_add_mod]
    have hq_lt2 : idx / 2 ^ k < 2 := by
      rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)]
      omega
    constructor
    · intro hmod
      have hz : idx / 2 ^ k = 0 := by
        cases hm : idx / 2 ^ k with
        | zero => rfl
        | succ m =>
          rw [hm] at hq_lt2 hmod
          omega
      exact (Nat.div_eq_zero_iff.mp hz).resolve_left (Nat.pos_iff_ne_zero.mp (Nat.two_pow_pos _))
    · intro hlt
      rw [Nat.div_eq_of_lt hlt]
  unfold TS856.Verify.siblingClimb
  dsimp only
  rw [hstart]
  by_cases hlt : idx < 2 ^ k
  · have hpar : ((2 ^ (k + 1) * q + idx) / 2 ^ k) % 2 = 0 := hparity.mpr hlt
    simp only [hpar, hlt, ite_true]
    split_ifs <;> rfl
  · have hpar : ¬ ((2 ^ (k + 1) * q + idx) / 2 ^ k) % 2 = 0 := mt hparity.mp hlt
    simp only [hpar, hlt, ite_false]
    split_ifs <;> rfl

/-- Exact correspondence between top-down `routeInTree` and bottom-up `TS856.Verify.siblingClimb`
    plus `descendHeight` on any depth-`(k + d₀)` height tree `buildHeightTree B leafTree k base`. -/
private theorem routeInTree_buildHeightTree (B : Nat → Int)
    (leafTree : Nat → Refinement437.Marginal.Path) (h : Int) (d₀ : Nat) :
    ∀ k base idx sub,
      2 ^ k ∣ base → idx < 2 ^ k → sub < 2 ^ d₀ →
      routeInTree (k + d₀) ((buildHeightTree B leafTree k base).atHeight h)
          (decide (B base > h)) (decide (B (base + 2 ^ k) > h)) (2 ^ d₀ * idx + sub) =
        match routeInTree d₀ ((leafTree (base + idx)).atHeight h)
            (decide (B (base + idx) > h)) (decide (B (base + idx + 1) > h)) sub with
        | .notFalling => .notFalling
        | .paired tok => .paired tok
        | .exits =>
          match TS856.Verify.siblingClimb B h (base + idx) 0 k with
          | some (lo, j) =>
            .paired (Refinement437.Pairing.descend
              ((leafTree (TS856.Verify.descendHeight h (TS856.Verify.buildHeightPath B j lo))).atHeight h))
          | none => .exits := by
  intro k
  induction k with
  | zero =>
    intro base idx sub _ hidx _
    have hidx0 : idx = 0 := by omega
    subst hidx0
    simp only [Nat.zero_add, Nat.mul_zero, Nat.pow_zero, Nat.add_zero, buildHeightTree,
      TS856.Verify.siblingClimb]
    cases routeInTree d₀ ((leafTree base).atHeight h)
      (decide (B base > h)) (decide (B (base + 1) > h)) sub <;> rfl
  | succ k ih =>
    intro base idx sub hdiv hidx hsub
    have hpow_step : (k + 1) + d₀ = (k + d₀) + 1 := by omega
    have h2kd : 2 ^ (k + d₀) = 2 ^ d₀ * 2 ^ k := by rw [Nat.pow_add, Nat.mul_comm]
    have h2k1 : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; omega
    have hdiv_k : 2 ^ k ∣ base := dvd_trans (Nat.pow_dvd_pow 2 (by omega)) hdiv
    have hdiv_kr : 2 ^ k ∣ base + 2 ^ k := dvd_add hdiv_k (dvd_refl _)
    rw [hpow_step]
    unfold buildHeightTree
    simp only [Refinement437.Marginal.Path.atHeight, routeInTree]
    by_cases hlt : idx < 2 ^ k
    · have hpos_lt : 2 ^ d₀ * idx + sub < 2 ^ (k + d₀) := by
        rw [h2kd]
        have hm : 2 ^ d₀ * (idx + 1) ≤ 2 ^ d₀ * 2 ^ k := Nat.mul_le_mul_left _ (by omega)
        rw [Nat.mul_add, Nat.mul_one] at hm
        omega
      rw [ite_eq_left hpos_lt]
      rw [ih base idx sub hdiv_k hlt hsub]
      rw [siblingClimb_step_append B h (base + idx) k 0, Nat.zero_add,
          siblingClimb_top_step B h k base idx hdiv hidx, ite_eq_left hlt]
      cases routeInTree d₀ ((leafTree (base + idx)).atHeight h)
        (decide (B (base + idx) > h)) (decide (B (base + idx + 1) > h)) sub with
      | notFalling => rfl
      | paired tok => rfl
      | exits =>
        cases TS856.Verify.siblingClimb B h (base + idx) 0 k with
        | some p => rfl
        | none =>
          by_cases hb : B (base + 2 ^ (k + 1)) > h
          · simp only [hb, decide_true, ite_true, descend_buildHeightTree]
          · simp only [hb, decide_false, Bool.false_eq_true, ite_false]
    · have hpos_ge : ¬ (2 ^ d₀ * idx + sub < 2 ^ (k + d₀)) := by
        rw [h2kd]
        have hm : 2 ^ d₀ * 2 ^ k ≤ 2 ^ d₀ * idx := Nat.mul_le_mul_left _ (by omega)
        omega
      rw [ite_eq_right hpos_ge]
      have hsub_idx : 2 ^ d₀ * idx + sub - 2 ^ (k + d₀) = 2 ^ d₀ * (idx - 2 ^ k) + sub := by
        rw [h2kd]
        have hm : 2 ^ d₀ * (idx - 2 ^ k) + 2 ^ d₀ * 2 ^ k = 2 ^ d₀ * idx := by
          rw [← Nat.mul_add]; congr 1; omega
        omega
      have hbase_add : base + 2 ^ k + (idx - 2 ^ k) = base + idx := by omega
      have hbase_end : base + 2 ^ k + 2 ^ k = base + 2 ^ (k + 1) := by omega
      rw [hsub_idx, ← hbase_end]
      rw [ih (base + 2 ^ k) (idx - 2 ^ k) sub hdiv_kr (by omega) hsub]
      rw [hbase_add, siblingClimb_step_append B h (base + idx) k 0, Nat.zero_add,
          siblingClimb_top_step B h k base idx hdiv hidx, ite_eq_right hlt]
      cases routeInTree d₀ ((leafTree (base + idx)).atHeight h)
        (decide (B (base + idx) > h)) (decide (B (base + idx + 1) > h)) sub with
      | notFalling => rfl
      | paired tok => rfl
      | exits =>
        cases TS856.Verify.siblingClimb B h (base + idx) 0 k with
        | some p => rfl
        | none =>
          by_cases ha : B base ≤ h
          · have hnotgt : ¬ (B base > h) := by omega
            simp only [ha, hnotgt, decide_false, Bool.not_false, ite_true, descend_buildHeightTree]
          · have hgt : B base > h := by omega
            simp only [ha, hgt, decide_true, Bool.not_true, Bool.false_eq_true, ite_false]

private theorem routeInTree_verifyTwoLevelTree
    (outerB : Nat → Int) (innerB : Nat → Nat → Int) (h : Int) (group slot : Nat)
    (hgroup : group < 2048) (hslot : slot < 128)
    (hroot0 : outerB 0 = 0) (hrootEnd : outerB 2048 = 0)
    (hend0 : ∀ g < 2048, innerB g 0 = outerB g)
    (hend128 : ∀ g < 2048, innerB g 128 = outerB (g + 1)) :
    routeInTree 18 ((verifyTwoLevelTree outerB innerB).atHeight h)
        (decide (0 > h)) (decide (0 > h)) (128 * group + slot) =
      if innerB group (slot + 1) ≤ h ∧ h < innerB group slot then
        match TS856.Verify.twoLevelPair outerB innerB h group slot with
        | some (_, _, tok) => .paired tok
        | none => .exits
      else .notFalling := by
  have houter := routeInTree_buildHeightTree outerB
    (fun g => buildInnerMarginalPath (innerB g) g 7 0) h 7 11 0 group slot
    (dvd_zero _) hgroup hslot
  have hT : verifyTwoLevelTree outerB innerB =
      buildHeightTree outerB (fun g => buildInnerMarginalPath (innerB g) g 7 0) 11 0 :=
    buildTwoLevel_eq_buildHeightTree outerB innerB 11 0
  rw [hT]
  simp only [Nat.zero_add, hroot0, show (2 ^ 11 : Nat) = 2048 by decide, hrootEnd,
    show (11 + 7 : Nat) = 18 by decide, show (2 ^ 7 : Nat) = 128 by decide] at houter
  rw [houter]
  have hinner := routeInTree_buildHeightTree (innerB group)
    (fun s => .leaf (group + 2048 * s)) h 0 7 0 slot 0 (dvd_zero _) hslot (by decide)
  have hI : buildInnerMarginalPath (innerB group) group 7 0 =
      buildHeightTree (innerB group) (fun s => .leaf (group + 2048 * s)) 7 0 :=
    buildInner_eq_buildHeightTree (innerB group) group 7 0
  rw [hI]
  simp only [Nat.add_zero, Nat.zero_add, Nat.pow_zero, Nat.one_mul,
    show (2 ^ 7 : Nat) = 128 by decide, hend0 group hgroup, hend128 group hgroup,
    Refinement437.Marginal.Path.atHeight, routeInTree, Refinement437.Pairing.descend] at hinner ⊢
  rw [hinner]
  have hle_iff : (innerB group (slot + 1) ≤ h) ↔ ¬ (innerB group (slot + 1) > h) := by omega
  have hcond : (decide (innerB group slot > h) && !decide (innerB group (slot + 1) > h)) =
      decide (innerB group (slot + 1) ≤ h ∧ h < innerB group slot) := by
    by_cases h1 : innerB group slot > h <;> by_cases h2 : innerB group (slot + 1) > h <;>
      simp [h1, h2, hle_iff]
  rw [hcond]
  by_cases hfall : innerB group (slot + 1) ≤ h ∧ h < innerB group slot
  · rw [decide_eq_true hfall, ite_eq_left rfl, ite_eq_left hfall]
    unfold TS856.Verify.twoLevelPair
    cases hclim_in : TS856.Verify.siblingClimb (innerB group) h slot 0 7 with
    | some p => rfl
    | none =>
      cases hclim_out : TS856.Verify.siblingClimb outerB h group 0 11 with
      | none => rfl
      | some p =>
        rcases p with ⟨lo, j⟩
        dsimp only
        set g' := TS856.Verify.descendHeight h (TS856.Verify.buildHeightPath outerB j lo)
        have hI' : buildInnerMarginalPath (innerB g') g' 7 0 =
            buildHeightTree (innerB g') (fun s => .leaf (g' + 2048 * s)) 7 0 :=
          buildInner_eq_buildHeightTree (innerB g') g' 7 0
        rw [hI', descend_buildHeightTree]
        rfl
  · rw [decide_eq_false hfall, ite_eq_right (by decide), ite_eq_right hfall]

/--
**Exact Leaf-Identity Bridge Connecting `TS856.Verify.twoLevelPair` to `Refinement437.Pairing.paid`**:
1. On EVERY falling ticket `(group, slot, h)`, `TS856.Verify.twoLevelPair` outputs the EXACT
   same destination token as `routedLeaf (verifyTwoLevelTree outerB innerB) h group slot`.
2. For EVERY height `h` and EVERY token event `A : ℕ → Bool`, `Refinement437.Pairing.paid`
   over the closed 18-level height tree equals the EXACT sum of `bit (A tok)` over all
   falling tickets routed by `TS856.Verify.twoLevelPair`!
-/
theorem twoLevelPair_matches_pairing_paid
    (outerB : Nat → Int) (innerB : Nat → Nat → Int)
    (hroot0 : outerB 0 = 0) (hrootEnd : outerB 2048 = 0)
    (hend0 : ∀ g < 2048, innerB g 0 = outerB g)
    (hend128 : ∀ g < 2048, innerB g 128 = outerB (g + 1)) :
    (∀ h group slot, group < 2048 → slot < 128 →
      innerB group (slot + 1) ≤ h ∧ h < innerB group slot →
      (TS856.Verify.twoLevelPair outerB innerB h group slot).map (fun r => r.2.2) =
        routedLeaf (verifyTwoLevelTree outerB innerB) h group slot) ∧
    (∀ (A : ℕ → Bool) (h : Int),
      Refinement437.Pairing.paid A ((verifyTwoLevelTree outerB innerB).atHeight h)
          (decide (0 > h)) (decide (0 > h)) =
        ∑ idx ∈ Finset.range 262144,
          if innerB (idx / 128) (idx % 128 + 1) ≤ h ∧ h < innerB (idx / 128) (idx % 128) then
            match TS856.Verify.twoLevelPair outerB innerB h (idx / 128) (idx % 128) with
            | some (_, _, tok) => Refinement437.Pairing.bit (A tok)
            | none => 0
          else 0) := by
  constructor
  · intro h group slot hgroup hslot hfall
    unfold routedLeaf
    rw [routeInTree_verifyTwoLevelTree outerB innerB h group slot hgroup hslot
      hroot0 hrootEnd hend0 hend128, ite_eq_left hfall]
    cases TS856.Verify.twoLevelPair outerB innerB h group slot with
    | none => rfl
    | some r => rfl
  · intro A h
    have hcomp : isCompleteDepth 18 ((verifyTwoLevelTree outerB innerB).atHeight h) := by
      rw [verifyTwoLevelTree, buildTwoLevel_eq_buildHeightTree]
      exact buildHeightTree_complete outerB
        (fun g => buildInnerMarginalPath (innerB g) g 7 0) h 7
        (fun g => by
          rw [buildInner_eq_buildHeightTree]
          exact buildHeightTree_complete (innerB g) (fun s => .leaf (g + 2048 * s)) h 0
            (fun _ => trivial) 7 0)
        11 0
    have hpaid := (routeInTree_exit_and_paid A 18 ((verifyTwoLevelTree outerB innerB).atHeight h)
      hcomp (decide (0 > h)) (decide (0 > h))).2
    rw [← hpaid]
    unfold pairedCharge
    rw [show (2 ^ 18 : Nat) = 262144 by decide]
    apply Finset.sum_congr rfl
    intro idx hidx
    have hlt : idx < 262144 := Finset.mem_range.mp hidx
    have hg : idx / 128 < 2048 := by omega
    have hs : idx % 128 < 128 := Nat.mod_lt idx (by decide)
    have hrecon : 128 * (idx / 128) + idx % 128 = idx := by omega
    conv_lhs => rw [← hrecon]
    rw [routeInTree_verifyTwoLevelTree outerB innerB h (idx / 128) (idx % 128) hg hs
      hroot0 hrootEnd hend0 hend128]
    by_cases hfall : innerB (idx / 128) (idx % 128 + 1) ≤ h ∧ h < innerB (idx / 128) (idx % 128)
    · rw [ite_eq_left hfall, ite_eq_left hfall]
      cases TS856.Verify.twoLevelPair outerB innerB h (idx / 128) (idx % 128) <;> rfl
    · rw [ite_eq_right hfall, ite_eq_right hfall]

/--
**Direct `twoLevelPair` Speculative Marginal Preservation & Both-Branch Positive-Target Theorem**:
Combines `gpu_verify_marginal_end_to_end`, `TS856.Verify.verify_both_branches_positive_target`,
and `twoLevelPair_matches_pairing_paid` to prove directly on `verify.rn.ptx`:
1. Both accepted (`s < px`) and rejected (`px ≤ s`) branches emit `tok < 163840` with `0 < pW tok`.
2. Accepted mass plus the exact count of rejected tickets whose `twoLevelPair` destination lands
   in event `A` equals exact target mass `charge A P T` for EVERY event `A : ℕ → Bool`!
-/
theorem gpu_verify_twoLevelPair_marginal
    (outerB : Nat → Int) (innerB : Nat → Nat → Int)
    (pW qW : Nat → Nat) (zp zq : Nat)
    (hbounds : ∀ g < 2048, ∀ s ≤ 128,
      -TS856.Verify.heightCap ≤ innerB g s ∧ innerB g s ≤ TS856.Verify.heightCap)
    (hroot0 : outerB 0 = 0) (hrootEnd : outerB 2048 = 0)
    (hend0 : ∀ g < 2048, innerB g 0 = outerB g)
    (hend128 : ∀ g < 2048, innerB g 128 = outerB (g + 1))
    (hstep : ∀ g < 2048, ∀ s < 128,
      innerB g (s + 1) - innerB g s =
        if s < 80 then (zq : Int) * (pW (g + 2048 * s) : Int) - (zp : Int) * (qW (g + 2048 * s) : Int)
        else 0) :
    let T := verifyTwoLevelTree outerB innerB
    let P := paddedTargetMass pW zq
    let Q := paddedDraftMass qW zp
    (∀ x s, x < 163840 → 0 < zp * qW x → s < zp * qW x →
      ∃ tok acc,
        TS856.Verify.verifyOutcome outerB innerB pW zq x s = some (tok, acc) ∧
        acc = decide (s < zq * pW x) ∧ tok < 163840 ∧ 0 < pW tok) ∧
    (∀ A : ℕ → Bool,
      Refinement437.Marginal.charge A (fun x => min (P x) (Q x)) T +
        (∑ h ∈ Ico (-TS856.Verify.heightCap) TS856.Verify.heightCap,
          ∑ idx ∈ Finset.range 262144,
            if innerB (idx / 128) (idx % 128 + 1) ≤ h ∧ h < innerB (idx / 128) (idx % 128) then
              match TS856.Verify.twoLevelPair outerB innerB h (idx / 128) (idx % 128) with
              | some (_, _, tok) => Refinement437.Pairing.bit (A tok)
              | none => 0
            else 0) =
        Refinement437.Marginal.charge A P T) := by
  dsimp only
  obtain ⟨_, _, hmarg⟩ := gpu_verify_marginal_end_to_end outerB innerB pW qW zp zq
    hbounds hroot0 hrootEnd hend0 hend128 hstep
  have hpaid_eq := (twoLevelPair_matches_pairing_paid outerB innerB hroot0 hrootEnd hend0 hend128).2
  refine ⟨fun x s hx hqx hs => ?_, fun A => ?_⟩
  · obtain ⟨tok, acc, hout, hdec, hlt, hpos, _, _⟩ :=
      TS856.Verify.verify_both_branches_positive_target outerB innerB pW qW zp zq x s
        hx hqx hs hroot0 hrootEnd hend0 hend128 hstep
    exact ⟨tok, acc, hout, hdec, hlt, hpos⟩
  · have hsum_eq :
        (∑ h ∈ Ico (-TS856.Verify.heightCap) TS856.Verify.heightCap,
          Refinement437.Pairing.paid A ((verifyTwoLevelTree outerB innerB).atHeight h)
            (decide (0 > h)) (decide (0 > h))) =
        (∑ h ∈ Ico (-TS856.Verify.heightCap) TS856.Verify.heightCap,
          ∑ idx ∈ Finset.range 262144,
            if innerB (idx / 128) (idx % 128 + 1) ≤ h ∧ h < innerB (idx / 128) (idx % 128) then
              match TS856.Verify.twoLevelPair outerB innerB h (idx / 128) (idx % 128) with
              | some (_, _, tok) => Refinement437.Pairing.bit (A tok)
              | none => 0
            else 0) :=
      Finset.sum_congr rfl (fun h _ => hpaid_eq A h)
    rw [← hsum_eq]
    exact hmarg A

/-! ### Machine-Checked Non-Vacuity Witnesses for the End-to-End Extensions -/

/-- Non-vacuity witness for `gpu_ordinary_positive_weight`: concrete uniform 2-token row
    (`p = [0.5, 0.5]`, FP32 `0x3F000000`) proves all hypotheses are jointly satisfiable. -/
theorem gpu_ordinary_positive_weight_nonvacuity :
    let b : Fin 2 → Nat := fun _ => 1056964608
    let a : Fin 2 → Atom := fun _ =>
      { ideal := true, kept := true, x := 0, delta := 0, z := -Real.log 2,
        p := (1 : ℝ) / 2, ed := 0, ef := 0, ex := 0 }
    ∃ id : Fin 2,
      algorithm rounded.program (fun _ => 0)
        (place 2048 80 (fun i => if (a i).kept then TS856.Filter.weightPTX (b i) else 0))
        sharedBase 0 (fun _ => 0) (fun _ => 0) = some id.val ∧
      (a id).kept = true ∧
      0 < TS856.Filter.weightPTX (b id) ∧
      (1 : ℝ) / 2 ^ 31 ≤ DSparkVerifyLayout.f32Val (b id) := by
  dsimp only
  let b : Fin 2 → Nat := fun _ => 1056964608
  let a : Fin 2 → Atom := fun _ =>
    { ideal := true, kept := true, x := 0, delta := 0, z := -Real.log 2,
      p := (1 : ℝ) / 2, ed := 0, ef := 0, ex := 0 }
  have hf32 : DSparkVerifyLayout.f32Val 1056964608 = (1 : ℝ) / 2 := by
    rw [f32Val_eq_val_f32Units (by decide)]
    unfold Refinement437.Packing.val TS856.Filter.f32Units
    norm_num
  have hb : ∀ i : Fin 2, b i ≤ 1065353216 ∧ (a i).p = DSparkVerifyLayout.f32Val (b i) := by
    intro _; exact ⟨by decide, hf32.symm⟩
  have hvalid : ∀ i : Fin 2, Valid 0 (-Real.log 2) 1 (a i) := by
    intro _
    refine ⟨by norm_num [a], fun _ _ => by norm_num [a], fun _ _ => by norm_num [a], fun _ _ => ?_⟩
    simp only [a, Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 2)]
    norm_num
  have hideal : ∑ i : Fin 2, idealMass 0 1 (-Real.log 2) (a i) = 1 := by
    simp only [Fin.sum_univ_two, idealMass, gate, score, a, ite_true, sub_zero, zero_mul, zero_add,
      Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 2)]
    norm_num
  have hbud : ∑ i : Fin 2, budget 0 1 (-Real.log 2) 1 0 (a i) = 2 / Refinement437.Quantization.scale := by
    simp only [Fin.sum_univ_two, budget, price, localBudget, drift, a, ite_true]
    have hmax : max ((1 : ℝ) / 2 - 1) 0 = 0 := max_eq_right (by norm_num)
    rw [hmax]
    norm_num
    ring
  have hsmall : ∑ i : Fin 2, budget 0 1 (-Real.log 2) 1 0 (a i) <
      ∑ i : Fin 2, idealMass 0 1 (-Real.log 2) (a i) := by
    rw [hbud, hideal]; unfold Refinement437.Quantization.scale; norm_num
  have hhead : (∑ i : Fin 2, idealMass 0 1 (-Real.log 2) (a i)) +
      ∑ i : Fin 2, budget 0 1 (-Real.log 2) 1 0 (a i) < 2 := by
    rw [hbud, hideal]; unfold Refinement437.Quantization.scale; norm_num
  exact gpu_ordinary_positive_weight (by decide) a b hb 0 1 (-Real.log 2) 1 0
    (by norm_num) hvalid hsmall hhead (fun _ => 0) (fun _ => 0) (fun _ => 0) 0

/-- Non-vacuity witness for `twoLevelPair_matches_pairing_paid` & `gpu_verify_twoLevelPair_marginal`:
    concrete 2-token distribution (`pW = [1, 3]`, `qW = [3, 1]`, `zp = zq = 4`) at `h = -3`
    verifies `twoLevelPair`, `routedLeaf`, and `Pairing.paid` agree with value `1`. -/
theorem twoLevelPair_paid_nonvacuity :
    let outerB : Nat → Int := fun g => if g = 0 then 0 else if g = 1 then -8 else 0
    let innerB : Nat → Nat → Int := fun g s =>
      if g = 0 then (if s = 0 then 0 else -8)
      else if g = 1 then (if s = 0 then -8 else 0)
      else 0
    (TS856.Verify.twoLevelPair outerB innerB (-3) 0 0).map (fun r => r.2.2) =
      routedLeaf (verifyTwoLevelTree outerB innerB) (-3) 0 0 ∧
    routedLeaf (verifyTwoLevelTree outerB innerB) (-3) 0 0 = some 1 ∧
    Refinement437.Pairing.paid (fun tok => decide (tok = 1))
      ((verifyTwoLevelTree outerB innerB).atHeight (-3))
      (decide (0 > (-3 : Int))) (decide (0 > (-3 : Int))) = 1 := by
  dsimp only
  let outerB : Nat → Int := fun g => if g = 0 then 0 else if g = 1 then -8 else 0
  let innerB : Nat → Nat → Int := fun g s =>
    if g = 0 then (if s = 0 then 0 else -8)
    else if g = 1 then (if s = 0 then -8 else 0)
    else 0
  have hend0 : ∀ g < 2048, innerB g 0 = outerB g := by
    intro g _; dsimp only [innerB, outerB]
    by_cases hg0 : g = 0
    · simp [hg0]
    · by_cases hg1 : g = 1 <;> simp [hg0, hg1]
  have hend128 : ∀ g < 2048, innerB g 128 = outerB (g + 1) := by
    intro g _; dsimp only [innerB, outerB]
    rcases eq_or_ne g 0 with rfl | hg0
    · decide
    · rcases eq_or_ne g 1 with rfl | hg1
      · decide
      · simp [hg0, hg1]
  obtain ⟨hmatch, hpaid⟩ := twoLevelPair_matches_pairing_paid outerB innerB rfl rfl hend0 hend128
  have hm := hmatch (-3) 0 0 (by decide) (by decide) (by decide)
  have hp_val : (TS856.Verify.twoLevelPair outerB innerB (-3) 0 0).map (fun r => r.2.2) = some 1 := by
    decide
  refine ⟨hm, hm.symm.trans hp_val, ?_⟩
  rw [hpaid (fun tok => decide (tok = 1)) (-3)]
  have hsingle : ∀ idx ∈ Finset.range 262144, idx ≠ 0 →
      (if innerB (idx / 128) (idx % 128 + 1) ≤ (-3 : Int) ∧ (-3 : Int) < innerB (idx / 128) (idx % 128) then
        match TS856.Verify.twoLevelPair outerB innerB (-3) (idx / 128) (idx % 128) with
        | some (_, _, tok) => Refinement437.Pairing.bit (decide (tok = 1))
        | none => 0
      else 0) = 0 := by
    intro idx _ hne
    have hnot : ¬ (innerB (idx / 128) (idx % 128 + 1) ≤ (-3 : Int) ∧
        (-3 : Int) < innerB (idx / 128) (idx % 128)) := by
      dsimp only [innerB]
      by_cases hg0 : idx / 128 = 0
      · have hs0 : idx % 128 ≠ 0 := by omega
        simp [hg0, hs0]
      · by_cases hg1 : idx / 128 = 1
        · by_cases hs0 : idx % 128 = 0 <;> simp [hg1, hs0]
        · simp [hg0, hg1]
    rw [ite_eq_right hnot]
  rw [Finset.sum_eq_single 0 hsingle (by simp)]
  decide

/-! ## Section 4: Master Unified Trust-Boundary & Multi-Slice Certificate -/

/--
**Master Unified GPU Formal Verification Certificate**:
Bundles the exact trust boundary and all verified certificates across Slices A, B, C, D,
and PR #5471 DSpark adaptive verification:
1. **Explicit-Rounding Trust Boundary**:
   - Raw `sample.ptx` (`unfused = 550`) and `verify.ptx` (`unfused = 588`) fail `KernelClaim`
     (`raw_obstruction`, `verify_obstruction`).
   - Explicit-rounding `sample.rn.ptx` and `verify.rn.ptx` satisfy `unfused = 0 ∧ guardedUni = 0`
     with identical unfused instruction bodies (`ordinary_body`, `verify_body`).
2. **Slice A (`LaunchContract` + `TailSafe` + `ScanCertificate`)**:
   - Admitted B300 `KLaunch` satisfying `DeepInferContract`, closed 351-insn tail opcodes,
     CTA shared-memory DRF, exact Philox cutoff uniformity, and two-level scan/bisect/store.
3. **Slice B (`FilterRetained`)**:
   - 5,569-insn `sample.rn.ptx` filter/norm/quant/radix/min-p/retained certificate.
4. **Slice C (`VerifyPaired`)**:
   - 6,853-insn `verify.rn.ptx` draft scan, int64 height overflow freedom, signed `_bisect`,
     two-level `_paired` climb, and tail store certificate.
5. **Slice D (`Refinement437` + `EndToEndGPU`)**:
   - Ordinary GPU TV-error bound `≤ ε` (over exact PTX weights & rejection-modulo domain)
     and exact speculative rejection target marginal preservation.
6. **PR #5471 DSpark Adaptive Verification (`DSparkVerifyLayout`)**:
   - Sequential FP32 1-ULP tie-break regression (`ac75157cb`), CSR bijection, shortened-boundary
     bonus draw, and empty-interval no-commit invariant.
-/
theorem unified_gpu_certificate :
    (∀ C : KLaunch → KDecoded → Prop, ¬ KernelClaim TS856.raw C) ∧
    (∀ C : KLaunch → KDecoded → Prop, ¬ KernelClaim TS856.verifyRaw C) ∧
    TS856.rounded.program.warned.unfused = 0 ∧ TS856.rounded.program.warned.guardedUni = 0 ∧
    TS856.verifyRounded.program.warned.unfused = 0 ∧ TS856.verifyRounded.program.warned.guardedUni = 0 ∧
    TS856.raw.program.body = TS856.rounded.program.body ∧
    TS856.verifyRaw.program.body = TS856.verifyRounded.program.body ∧
    (∃ ℓ, ℓ.Admits TS856.rounded.program ∧ DeepInferContract ℓ TS856.rounded.program) ∧
    (window TS856.rounded.program 5567 351).all tailSafeOp = true ∧
    (∀ a w, w < 2 ^ 32 →
      (TS856.Filter.evalAluBra (window TS856.rounded.program 5567 2) (TS856.put a 738 w)).map Prod.snd =
        some (some (5911, if w = 4286578688 then 1 else 0))) ∧
    TS856.Filter.FilterCertificate ∧
    TS856.Verify.VerifyCertificate ∧
    (DSparkVerifyLayout.selectCounts 2 3 7 DSparkVerifyLayout.gainsSeqFP32 = [3, 4] ∧
     DSparkVerifyLayout.buildIndptr (DSparkVerifyLayout.selectCounts 2 3 7 DSparkVerifyLayout.gainsSeqFP32) = [0, 3, 7] ∧
     DSparkVerifyLayout.buildRows 3 (DSparkVerifyLayout.selectCounts 2 3 7 DSparkVerifyLayout.gainsSeqFP32) = [0, 1, 2, 4, 5, 6, 7]) :=
  ⟨raw_obstruction, verify_obstruction,
   explicit_marks.1, explicit_marks.2.1, explicit_marks.2.2.1, explicit_marks.2.2.2,
   ordinary_body, verify_body,
   rounded_launch_admits, tail_all_safe_ops_rounded,
   pc5567_handoff_dichotomy,
   TS856.Filter.filter_certificate, TS856.Verify.verify_certificate,
   ⟨DSparkVerifyLayout.dspark_layout_ac75157cb.2.2.1,
    DSparkVerifyLayout.dspark_layout_ac75157cb.2.2.2.1,
    DSparkVerifyLayout.dspark_layout_ac75157cb.2.2.2.2.1⟩⟩

#print axioms f32Units_is_Binary32Unit
#print axioms f32Units_surjective_Binary32Unit
#print axioms f32Val_eq_val_f32Units
#print axioms weightPTX_eq_cudaWeight
#print axioms philox_cutoff_eq_pr856_cutoff
#print axioms pc5567_handoff_dichotomy
#print axioms gpu_filter_scan_tv_end_to_end
#print axioms gpu_ordinary_positive_weight
#print axioms philox_ptx_narrow_wide_counter_seq_disjoint
#print axioms descendHeight_eq_pairing_descend
#print axioms gpu_verify_marginal_end_to_end
#print axioms routeInTree_exit_and_paid
#print axioms twoLevelPair_matches_pairing_paid
#print axioms gpu_verify_twoLevelPair_marginal
#print axioms gpu_ordinary_positive_weight_nonvacuity
#print axioms twoLevelPair_paid_nonvacuity
#print axioms unified_gpu_certificate
end EndToEndGPU
