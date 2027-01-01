import TritonCommon
import TritonDrawPhilox
import TritonDrawGrouped
import TritonDrawPairing
import TritonMath
import TritonTransformLSE
import TritonTransformQuantile
import TritonTransformCutoff
import Sampling.GumbelRace
import Sampling.EndToEnd
import Sampling.Packing
import Sampling.ErrorBudget
import Sampling.Quantization
import Sampling.FixedSelection
import Sampling.TwoLevel
import Sampling.Marginal
import Sampling.IntegerBounds
import Sampling.VerifyLayout
import Sampling.Filters
import Sampling.MinP
import Sampling.Boundaries

/-!
# Route-1 Track C: End-to-End White-Box Certificate for DeepInfer Triton Sampling

Composes all eight white-box Lachesis 4.37 Triton PTX verification modules
(`TritonCommon`, `TritonDrawPhilox`, `TritonDrawGrouped`, `TritonDrawPairing`,
`TritonMath`, `TritonTransformLSE`, `TritonTransformQuantile`,
`TritonTransformCutoff`) with the `Sampling.*` Layer-2 theory into one unified
end-to-end certificate covering all 11 B300 (`sm_103a`, `enable_fp_fusion=False`)
Triton kernels in `ptx_nofuse/*.ptx`:

1. **`triton_all11_ptx_hygiene`**: Unified ABI, decode cleanliness, zero-atomic,
   and exact `approx`-isolation certificate across all 11 kernels (pinning the
   exact 2 `div.full.f32` `approx` sites: `lse_kernel` PC 15 and `cutoff_kernel`
   PC 2898, and zero `approx` sites across the remaining 9 kernels).
2. **`triton_ordinary_end_to_end_tv`**: Full ordinary sampling pipeline composing
   explicit `DivFullErrorEnvelope` (`lse_kernel` PC 15) and `DivFullSpec`
   (`cutoff_kernel` PC 2898) hypotheses with `fixedPTX` quantization, strided
   `2048 × 80 → 2048 × 128` two-level packing, the `grouped_draw_kernel` PTX
   rejection-modulo cutoff, retry latch and remainder, exact parity with `FixedSelection.draw` /
   `cuda`, end-to-end TV error bound against ideal real softmax, and positive
   weight / non-padding support exclusion (`tok < 163840`, `0 < fixedPTX (b tok)`,
   `2^(-31) ≤ f32Val (b tok)`).
3. **`triton_verify_end_to_end_marginal`**: Full speculative verification pipeline
   composing 64-bit signed height overflow freedom, `draw_kernel(wide=True)` PTX
   rejection-modulo cutoff uniformity, two-stage `tree_kernel` (11 rounds) +
   `slot_kernel` (7 rounds) descent refinement to `Sampling.Pairing.descend`,
   exact target marginal preservation (`Sampling.Marginal.target_marginal`), and
   unified accept + reject positive target support (`tok < 163840 ∧ 0 < pW tok`).
4. **`triton_philox_end_to_end_disjoint`**: Multi-round Philox PRNG counter
   back-edge advancement, PTX `(counter, seq)` disjointness across narrow/wide
   streams, draft-key separation, multi-round target/draft position uniqueness,
   and single-attempt rejection-modulo retry bounds (`< 7 / 10`).
5. **`triton_negative_controls`**: Machine-checked negative controls covering
   the `>=` vs `>` boundary failure, `max_model_len ≥ 10000019` draft collision,
   FP32 `0.25 + 2^(-27)` sequential stall vs exact integer accumulation, and
   tail-reach below `10^(-7)` vs Gumbel lower-clamp winner flips.
6. **Master certificate & concrete machine-checked non-vacuity witnesses**
   instantiating every master theorem on concrete non-trivial rows.

### Explicit Verification Boundary (TCB)
* Compiled PTX inputs are the 11 `ptx_nofuse/*.ptx` artifacts exported from
  Triton with `enable_fp_fusion=False` on NVIDIA B300 (`sm_103a`, `.reqntid 128`).
* The 2 `div.full.f32` instructions (`lse_kernel` PC 15 and `cutoff_kernel`
  PC 2898) are carried as explicit mathematical hypotheses (`DivFullErrorEnvelope`
  and `DivFullSpec`) — never postulated.
* Instruction-level PTX proofs establish decoded window projections (`Triton.project`
  / `TritonTransform.Math.evalAlu` / `TritonCutoff` CFG & window checks) rather
  than full multi-thread CTA `Exec.Realizes` traces; host PyTorch glue
  (`torch.sort`, `torch.cumsum`, `_local_heights`) is specified via explicit
  functional preconditions.
-/

namespace TritonEndToEnd

open Finset
open Lachesis

set_option maxRecDepth 8000
set_option maxHeartbeats 8000000

/-! ## 1. Cross-Module Definitional Coherence & All-11 PTX Hygiene -/

/-- Track A (`Triton.DrawGrouped.f32Units`) and Layer-2
(`Sampling.VerifyLayout.f32Units`) are definitionally identical. -/
theorem f32Units_coherence :
    Triton.DrawGrouped.f32Units = Sampling.VerifyLayout.f32Units := by
  funext b
  rfl

/-- Track A's real interpretation `Triton.DrawGrouped.f32Val` coincides with
Layer-2's `Sampling.VerifyLayout.f32Val` on all finite probabilities `≤ 1.0f`. -/
theorem f32Val_coherence {b : Nat} (hb : b ≤ 1065353216) :
    Triton.DrawGrouped.f32Val b = Sampling.VerifyLayout.f32Val b := by
  unfold Triton.DrawGrouped.f32Val
  rw [f32Units_coherence]
  exact (Sampling.VerifyLayout.f32Val_eq_val_units hb).symm

/-- Track A's `_fixed` PTX quantization (`Triton.DrawGrouped.fixedPTX`) coincides
with Track B1's capped `probWeightPTX` and Layer-2's `Sampling.Quantization.units`
on all finite probabilities `≤ 1.0f`. -/
theorem fixedPTX_coherence {b : Nat} (hb : b ≤ 1065353216) :
    Triton.DrawGrouped.fixedPTX b =
      min (TritonTransform.Math.probWeightPTX b) (2 ^ 31 - 1) ∧
    Triton.DrawGrouped.fixedPTX b =
      Sampling.Quantization.units (Sampling.VerifyLayout.f32Units b) := by
  have h1 := Triton.DrawGrouped.fixedPTX_eq_units b hb
  have h2 := TritonTransform.Math.probWeightPTX_cap_eq_units b hb
  rw [f32Units_coherence] at h1
  exact ⟨h1.trans h2.symm, h1⟩

/-- ABI & hygiene certificates for the 5 transform kernels, matching Track A's
`Triton.Certified` schema (`sm_103a`, `.reqntid 128`, `unfused = 0`,
`guardedUni = 0`, `peers = false`, `paired = false`). -/
theorem lse_certified :
    Triton.Certified TritonTransform.LSE.lseText TritonTransform.LSE.lseText.program :=
  ⟨TritonTransform.LSE.lseText.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem filterStats_certified :
    Triton.Certified TritonTransform.LSE.filterStatsText
      TritonTransform.LSE.filterStatsText.program :=
  ⟨TritonTransform.LSE.filterStatsText.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem quantileParts_certified :
    Triton.Certified TritonTransform.Quantile.quantilePartsText
      TritonTransform.Quantile.quantilePartsText.program :=
  ⟨TritonTransform.Quantile.quantilePartsText.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem probabilities_certified :
    Triton.Certified TritonTransform.Quantile.probabilitiesText
      TritonTransform.Quantile.probabilitiesText.program :=
  ⟨TritonTransform.Quantile.probabilitiesText.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem cutoff_certified :
    Triton.Certified TritonCutoff.cutoffPtx TritonCutoff.cutoffPtx.program :=
  ⟨TritonCutoff.cutoffPtx.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

/-- Direct proof that `cutoff_kernel.ptx` has zero atomic instructions across
all 3,231 decoded PCs (immediate from `TritonCutoff.no_invalid`). -/
theorem cutoff_zero_atoms :
    ∀ pc < 3231, TritonTransform.LSE.isAtomOp (TritonCutoff.cutoffPtx.line pc) = false := by
  intro pc hpc
  have h := TritonCutoff.no_invalid pc hpc
  cases hline : TritonCutoff.cutoffPtx.line pc with
  | mk g ins =>
    cases ins <;> simp [TritonTransform.LSE.isAtomOp]
    rw [hline] at h
    exact h (by simp [TritonCutoff.kind])

/-- **Unified 11-Kernel PTX Hygiene, ABI, Zero-Atomic, and `approx`-Isolation Theorem**:
certifies every kernel in `ptx_nofuse/*.ptx` (`sm_103a`, `.reqntid 128`,
`unfused = 0`, `guardedUni = 0`, zero atomics), and proves that across all 11
decoded PTX bodies there are **exactly two** `approx` sites:
* `lse_kernel.ptx` PC 15: `div.full.f32 r16, r15, r14`
* `cutoff_kernel.ptx` PC 2898: `div.full.f32 r2933, r2896, r2932`
with zero `approx` instructions in all other 9 kernels. -/
theorem triton_all11_ptx_hygiene :
    -- (A) All 11 kernels satisfy `Triton.Certified` (decoded, sm_103a, .reqntid 128, unfused=0, guardedUni=0)
    (Triton.Certified Triton.DrawPhilox.drawNarrow Triton.DrawPhilox.drawNarrow.program ∧
     Triton.Certified Triton.DrawPhilox.drawWide Triton.DrawPhilox.drawWide.program ∧
     Triton.Certified Triton.DrawGrouped.groupMass Triton.DrawGrouped.groupMass.program ∧
     Triton.Certified Triton.DrawGrouped.groupedDraw Triton.DrawGrouped.groupedDraw.program ∧
     Triton.Certified Triton.DrawPairing.treeKern Triton.DrawPairing.treeKern.program ∧
     Triton.Certified Triton.DrawPairing.slotKern Triton.DrawPairing.slotKern.program ∧
     Triton.Certified TritonTransform.LSE.lseText TritonTransform.LSE.lseText.program ∧
     Triton.Certified TritonTransform.LSE.filterStatsText
       TritonTransform.LSE.filterStatsText.program ∧
     Triton.Certified TritonTransform.Quantile.quantilePartsText
       TritonTransform.Quantile.quantilePartsText.program ∧
     Triton.Certified TritonTransform.Quantile.probabilitiesText
       TritonTransform.Quantile.probabilitiesText.program ∧
     Triton.Certified TritonCutoff.cutoffPtx TritonCutoff.cutoffPtx.program) ∧
    -- (B) Zero atomics across all 11 kernels
    ((Triton.census Triton.DrawPhilox.drawNarrow.program.body).atom = 0 ∧
     (Triton.census Triton.DrawPhilox.drawWide.program.body).atom = 0 ∧
     (Triton.census Triton.DrawGrouped.groupMass.program.body).atom = 0 ∧
     (Triton.census Triton.DrawGrouped.groupedDraw.program.body).atom = 0 ∧
     (Triton.census Triton.DrawPairing.treeKern.program.body).atom = 0 ∧
     (Triton.census Triton.DrawPairing.slotKern.program.body).atom = 0 ∧
     TritonTransform.LSE.matchingPCs TritonTransform.LSE.isAtomOp
       TritonTransform.LSE.lseText.program.body = [] ∧
     TritonTransform.LSE.matchingPCs TritonTransform.LSE.isAtomOp
       TritonTransform.LSE.filterStatsText.program.body = [] ∧
     TritonTransform.Quantile.matchingPCs TritonTransform.Quantile.isAtomOp
       TritonTransform.Quantile.quantilePartsText.program.body = [] ∧
     TritonTransform.Quantile.matchingPCs TritonTransform.Quantile.isAtomOp
       TritonTransform.Quantile.probabilitiesText.program.body = [] ∧
     (∀ pc < 3231, TritonTransform.LSE.isAtomOp (TritonCutoff.cutoffPtx.line pc) = false)) ∧
    -- (C) Exact `approx` isolation: 0 in 9 kernels; sole PC 15 in `lse_kernel`; sole PC 2898 in `cutoff_kernel`
    ((Triton.census Triton.DrawPhilox.drawNarrow.program.body).approx = 0 ∧
     (Triton.census Triton.DrawPhilox.drawWide.program.body).approx = 0 ∧
     (Triton.census Triton.DrawGrouped.groupMass.program.body).approx = 0 ∧
     (Triton.census Triton.DrawGrouped.groupedDraw.program.body).approx = 0 ∧
     (Triton.census Triton.DrawPairing.treeKern.program.body).approx = 0 ∧
     (Triton.census Triton.DrawPairing.slotKern.program.body).approx = 0 ∧
     TritonTransform.LSE.matchingPCs TritonTransform.LSE.isApproxOp
       TritonTransform.LSE.filterStatsText.program.body = [] ∧
     TritonTransform.Quantile.matchingPCs TritonTransform.Quantile.isApproxOp
       TritonTransform.Quantile.quantilePartsText.program.body = [] ∧
     TritonTransform.Quantile.matchingPCs TritonTransform.Quantile.isApproxOp
       TritonTransform.Quantile.probabilitiesText.program.body = [] ∧
     (TritonTransform.LSE.matchingPCs TritonTransform.LSE.isApproxOp
        TritonTransform.LSE.lseText.program.body = [15] ∧
      TritonTransform.LSE.lseText.line 15 =
        (none, .approx (.div true) false 16 [.reg 15, .reg 14])) ∧
     ((∀ pc < 3231, TritonCutoff.kind (TritonCutoff.cutoffPtx.line pc) = .approx → pc = 2898) ∧
      TritonCutoff.cutoffPtx.line 2898 =
        (none, Instr.approx (Float.Fn.div true) false 2933 [Src.reg 2896, Src.reg 2932]))) := by
  have hLSE := TritonTransform.LSE.lse_decode_clean
  have hFS := TritonTransform.LSE.filterStats_decode_clean
  have hQP := TritonTransform.Quantile.quantileParts_decode_clean
  have hPR := TritonTransform.Quantile.probabilities_decode_clean
  have hCC := TritonCutoff.cutoff_certificate
  refine ⟨⟨Triton.DrawPhilox.drawNarrow_certified, Triton.DrawPhilox.drawWide_certified,
      Triton.DrawGrouped.groupMass_certified, Triton.DrawGrouped.groupedDraw_certified,
      Triton.DrawPairing.treeKern_certified, Triton.DrawPairing.slotKern_certified,
      lse_certified, filterStats_certified, quantileParts_certified, probabilities_certified,
      cutoff_certified⟩,
    ⟨by rw [Triton.DrawPhilox.drawNarrow_census],
     by rw [Triton.DrawPhilox.drawWide_census],
     by rw [Triton.DrawGrouped.groupMass_census],
     by rw [Triton.DrawGrouped.groupedDraw_census],
     by rw [Triton.DrawPairing.treeKern_census],
     by rw [Triton.DrawPairing.slotKern_census],
     hLSE.2.2.2.2.2.2.2.1,
     hFS.2.2.2.2.2.2.1,
     hQP.2.2.2.2.2.2.1,
     hPR.2.2.2.2.2.2.1,
     cutoff_zero_atoms⟩,
    ⟨by rw [Triton.DrawPhilox.drawNarrow_census],
     by rw [Triton.DrawPhilox.drawWide_census],
     by rw [Triton.DrawGrouped.groupMass_census],
     by rw [Triton.DrawGrouped.groupedDraw_census],
     by rw [Triton.DrawPairing.treeKern_census],
     by rw [Triton.DrawPairing.slotKern_census],
     hFS.2.2.2.2.2.2.2.1,
     hQP.2.2.2.2.2.2.2.1,
     hPR.2.2.2.2.2.2.2.1,
     ⟨hLSE.2.2.2.2.2.2.2.2.1, TritonTransform.LSE.lse_sole_approx_pc15⟩,
     hCC.sole_approx_pc2898⟩⟩

/-! ## 2. Ordinary Sampling End-to-End TV Error & Support Exclusion -/

/-- Helper bridging `Triton.DrawGrouped.fixedPTX` weights over a 163,840-token
row directly to `Sampling.EndToEnd.LayoutOK` on the canonical `2048 × 128`
strided layout. -/
theorem triton_layout_ok_of_fixedPTX
    (a : Fin 163840 → Sampling.ErrorBudget.Atom) (b : Nat → Nat)
    (hb : ∀ i < 163840, b i ≤ 1065353216)
    (hzero : ∀ i : Fin 163840, (a i).kept = false → b i.val = 0)
    (hprob : ∀ i : Fin 163840, (a i).kept = true →
      (a i).p = Sampling.VerifyLayout.f32Val (b i.val)) :
    Sampling.EndToEnd.LayoutOK a
      (Sampling.Packing.place 2048 128 (fun i : Fin 163840 => Triton.DrawGrouped.fixedPTX (b i.val))) := by
  apply Sampling.Packing.valid_layout a (fun i => Triton.DrawGrouped.fixedPTX (b i.val))
    (by decide) (by decide)
  intro i
  have hbi := hb i.val i.isLt
  have hfix := (fixedPTX_coherence hbi).2
  cases hk : (a i).kept
  · have hb0 : b i.val = 0 := hzero i hk
    rw [hb0]
    have hf0 : Triton.DrawGrouped.fixedPTX 0 = 0 := by
      rw [(fixedPTX_coherence (by decide : 0 ≤ 1065353216)).2]
      unfold Sampling.Quantization.units Sampling.VerifyLayout.f32Units
      decide
    simp [hf0, Sampling.ErrorBudget.machineMass, Sampling.ErrorBudget.gate, hk]
  · rw [hfix]
    have hp := hprob i hk
    have hfv := Sampling.VerifyLayout.f32Val_eq_val_units hbi
    unfold Sampling.ErrorBudget.machineMass Sampling.ErrorBudget.gate
    simp only [hk, ite_true, hp, hfv]
    exact Sampling.Packing.quant_bridge (Sampling.VerifyLayout.f32Units (b i.val))

/-- Explicit row-level error-budget margin hypotheses (`small` and `headroom`)
matching `Sampling.EndToEnd.end_to_end_two_level`. Bundling them in a `Prop`
structure keeps `Fin 163840` sums atomic under Lean 4.37 `whnf`. -/
structure RowMargin {n : Nat} (a : Fin n → Sampling.ErrorBudget.Atom)
    (m β c B eb : ℝ) : Prop where
  small :
    (∑ i, Sampling.ErrorBudget.budget m β c B eb (a i)) <
      (∑ i, Sampling.ErrorBudget.idealMass m β c (a i))
  headroom :
    (∑ i, Sampling.ErrorBudget.idealMass m β c (a i)) +
      (∑ i, Sampling.ErrorBudget.budget m β c B eb (a i)) < 2

private theorem end_to_end_two_level_margin {n : Nat}
    (a : Fin n → Sampling.ErrorBudget.Atom) (m β c B eb : ℝ)
    (inv : |B - β| ≤ eb) (valid : ∀ i, Sampling.ErrorBudget.Valid m c B (a i))
    (hm : RowMargin a m β c B eb)
    (gs : Sampling.TwoLevel.Groups) (levels : Nat)
    (layout : Sampling.EndToEnd.LayoutOK a gs)
    (depth : ∀ g ∈ gs, g.length ≤ 2 ^ levels) :
    let f₁ := fun r => Sampling.TwoLevel.token gs.length
      (Sampling.TwoLevel.execute Sampling.TwoLevel.cuda Sampling.TwoLevel.cuda gs r)
    let f₂ := fun r => Sampling.TwoLevel.token gs.length
      (Sampling.TwoLevel.execute Sampling.TwoLevel.ascendGroup
        (Sampling.TwoLevel.ascendSlot levels) gs r)
    0 < Sampling.Layout.total gs ∧ Sampling.Layout.total gs < 2 ^ 32 ∧ ∀ s : Finset (Fin n),
    Sampling.EndToEnd.chance f₁ (Sampling.Layout.total gs) s =
      Sampling.EndToEnd.chance f₂ (Sampling.Layout.total gs) s ∧
    |Sampling.EndToEnd.chance f₁ (Sampling.Layout.total gs) s -
      (∑ i ∈ s, Sampling.ErrorBudget.idealMass m β c (a i)) /
        (∑ i, Sampling.ErrorBudget.idealMass m β c (a i))| ≤
      (∑ i, Sampling.ErrorBudget.budget m β c B eb (a i)) /
        (∑ i, Sampling.ErrorBudget.idealMass m β c (a i)) :=
  Sampling.EndToEnd.end_to_end_two_level a m β c B eb inv valid hm.small hm.headroom
    gs levels layout depth

/-- **Full Ordinary Sampling End-to-End TV Error & Support Exclusion Theorem**:
chains all ordinary sampling stages (`lse_kernel` → `cutoff_kernel` →
`probabilities_kernel` → `group_mass_kernel` → `draw_kernel(wide=False)` →
`grouped_draw_kernel`) under explicit `DivFullErrorEnvelope` (PC 15) and
`DivFullSpec` (PC 2898) hypotheses (zero axioms):
1. Proves `0 < Z < 2^32`, exact conservation `total gs = Z`, non-wrapping 32-bit
   prefix accumulation `foldr add32 0 = Z`, and exact `2048 × 80 → 2048 × 128`
   zero-padding equivalence.
2. Proves `cutoff_kernel` tie-quota stability (`tieQuota ratio = k + 1`) and
   retained mass coverage (`targetMass - eps * unit ≤ beforeMass + (k + 1) * unit`).
3. Proves that the inlined draw of `grouped_draw_kernel.ptx`, the kernel ordinary sampling
   launches, evaluates at PC 19..22 to a cutoff `b_draw 21 ∈ [1, 2^32 - 1]` on which Triton's
   two-level `ascendGroup / ascendSlot 7` selector agrees **identically** with CUDA's
   `cuda / cuda` selector and achieves the exact end-to-end total-variation error
   bound against ideal real softmax (`β = 1 / f32Val tempBits`) for **every**
   event `s : Finset (Fin 163840)`; its retry latch (PC 151..160) leaves the loop exactly on
   a word below the cutoff, and its remainder (PC 161..165) reduces that word modulo `Z`.
4. Proves that every draw `r < Z` selects `(i, j)` whose PTX token-join output
   `tok = i + 2048 * j` (`grouped_draw_kernel.ptx` PC 452..458) satisfies
   `tok < 163840`, `0 < fixedPTX (b tok)`, and `(1 : ℝ) / 2^31 ≤ f32Val (b tok)`. -/
theorem triton_ordinary_end_to_end_tv
    -- `lse_kernel` PC 15 `div.full.f32` explicit hypothesis
    (tempBits invBits : Nat) (eb : ℝ)
    (hdiv_lse : TritonTransform.Math.DivFullErrorEnvelope tempBits invBits eb)
    -- `cutoff_kernel` PC 2898 `div.full.f32` explicit hypothesis
    (beforeMass targetMass unit ratio eps : ℝ) (k : Nat)
    (hdiv_cutoff : TritonCutoff.DivFullSpec (targetMass - beforeMass) unit ratio eps)
    (hk_lt : k < TritonCutoff.VOCAB)
    (hcut_lo : (k : ℝ) < (targetMass - beforeMass) / unit - eps)
    (hcut_hi : (targetMass - beforeMass) / unit + eps ≤ (k + 1 : ℝ))
    -- Row error budget & binding to `probabilities_kernel` binary32 outputs `b`
    (a : Fin 163840 → Sampling.ErrorBudget.Atom) (b : Nat → Nat) (m c : ℝ)
    (hb : ∀ i < 163840, b i ≤ 1065353216)
    (hzero : ∀ i : Fin 163840, (a i).kept = false → b i.val = 0)
    (hprob : ∀ i : Fin 163840, (a i).kept = true →
      (a i).p = Sampling.VerifyLayout.f32Val (b i.val))
    (hvalid : ∀ i, Sampling.ErrorBudget.Valid m c (Sampling.VerifyLayout.f32Val invBits) (a i))
    (hmargin : RowMargin a m (1 / Sampling.VerifyLayout.f32Val tempBits) c
      (Sampling.VerifyLayout.f32Val invBits) eb) :
    let w : Fin 163840 → Nat := fun i => Triton.DrawGrouped.fixedPTX (b i.val)
    let Z : Nat := ∑ i : Fin 163840, w i
    let gs : Sampling.TwoLevel.Groups := Sampling.Packing.place 2048 128 w
    let f_triton : Nat → Option Nat := fun r =>
      Sampling.TwoLevel.token 2048
        (Sampling.TwoLevel.execute Sampling.TwoLevel.ascendGroup
          (Sampling.TwoLevel.ascendSlot 7) gs r)
    let f_cuda : Nat → Option Nat := fun r =>
      Sampling.TwoLevel.token 2048
        (Sampling.TwoLevel.execute Sampling.TwoLevel.cuda Sampling.TwoLevel.cuda gs r)
    let β : ℝ := 1 / Sampling.VerifyLayout.f32Val tempBits
    let B : ℝ := Sampling.VerifyLayout.f32Val invBits
    -- (1) Mass conservation, non-wrapping 32-bit scan, and exact padding
    (0 < Z ∧ Z < 2 ^ 32 ∧ Sampling.Layout.total gs = Z ∧
     (List.ofFn w).foldr Sampling.IntegerBounds.add32 0 = Z ∧
     (Sampling.Packing.place 2048 80 w).map
       (fun g => g.take 80 ++ List.replicate 48 (0 : Nat)) = gs) ∧
    -- (2) `cutoff_kernel` PC 2898 tie-quota stability & mass coverage
    (TritonCutoff.tieQuota ratio = k + 1 ∧
     targetMass - eps * unit ≤ beforeMass + (TritonCutoff.tieQuota ratio : ℝ) * unit) ∧
    -- (3) PTX `grouped_draw_kernel` PC 19..22 cutoff + exact parity + end-to-end TV bound, with the
    --     retry latch (PC 151..160) accepting exactly the words below the cutoff and the
    --     remainder (PC 161..165) reducing the accepted word modulo `Z`
    ((∀ (mem : Triton.Memory) (a_reg : Triton.Bank),
      ∃ b_draw,
        Triton.project mem (Triton.window Triton.DrawGrouped.groupedDraw.program 19 4)
          (Triton.put a_reg 11 Z) = some (b_draw, none) ∧
        0 < b_draw 21 ∧ b_draw 21 ≤ 2 ^ 32 - 1 ∧
        ∀ s : Finset (Fin 163840),
          Sampling.EndToEnd.chance (fun x => f_triton (x % Z)) (b_draw 21) s =
            Sampling.EndToEnd.chance (fun x => f_cuda (x % Z)) (b_draw 21) s ∧
          |Sampling.EndToEnd.chance (fun x => f_triton (x % Z)) (b_draw 21) s -
            (∑ i ∈ s, Sampling.ErrorBudget.idealMass m β c (a i)) /
              (∑ i, Sampling.ErrorBudget.idealMass m β c (a i))| ≤
            (∑ i, Sampling.ErrorBudget.budget m β c B eb (a i)) /
              (∑ i, Sampling.ErrorBudget.idealMass m β c (a i))) ∧
     (∀ (mem : Triton.Memory) (a_l : Triton.Bank),
        a_l 144 < 2 ^ 32 → a_l 145 < 2 ^ 32 → a_l 149 < 2 ^ 32 → a_l 150 < 2 ^ 32 →
        a_l 21 < 2 ^ 32 →
        ∃ b, Triton.project mem (Triton.window Triton.DrawGrouped.groupedDraw.program 151 10) a_l =
            some (b, some (51, if a_l 21 ≤ Triton.DrawPhilox.pick4 (a_l 144) (a_l 145) (a_l 149)
              (a_l 150) (a_l 50) then 1 else 0)) ∧
          b 157 = Triton.DrawPhilox.pick4 (a_l 144) (a_l 145) (a_l 149) (a_l 150) (a_l 50)) ∧
     (∀ (mem : Triton.Memory) (a_r : Triton.Bank) (word : Nat), word < 2 ^ 32 →
        a_r 157 = word → a_r 19 = Z →
        ∃ b, Triton.project mem (Triton.window Triton.DrawGrouped.groupedDraw.program 161 5) a_r =
            some (b, none) ∧ b 163 = word % Z)) ∧
    -- (4) Positive-weight & non-padding support exclusion + PTX join window PC 452..458
    (∀ r < Z,
      ∃ i j, i < 2048 ∧ j < 128 ∧
        Sampling.TwoLevel.execute Sampling.TwoLevel.ascendGroup
          (Sampling.TwoLevel.ascendSlot 7) gs r = some (i, j) ∧
        let tok := i + 2048 * j
        tok < 163840 ∧
        0 < Triton.DrawGrouped.fixedPTX (b tok) ∧
        (1 : ℝ) / 2 ^ 31 ≤ Triton.DrawGrouped.f32Val (b tok) ∧
        (∀ mem a_join,
          Triton.result (Triton.window Triton.DrawGrouped.groupedDraw.program 452 7) mem
            (Triton.put (Triton.put (Triton.put a_join 268 i) 432 j) 11 Z) 438 = some tok)) := by
  intro w Z gs f_triton f_cuda β B
  have hlayout : Sampling.EndToEnd.LayoutOK a gs :=
    triton_layout_ok_of_fixedPTX a b hb hzero hprob
  have hdepth : ∀ g ∈ gs, g.length ≤ 2 ^ 7 :=
    Sampling.Packing.enough_rounds 2048 128 7 w (by decide)
  have hcons : Sampling.Layout.total gs = Z :=
    Sampling.Packing.conservation w (by decide) (by decide)
  have hlen : gs.length = 2048 := Sampling.Packing.place_length 2048 128 w
  obtain ⟨hpos_tot, hlt_tot, he2e⟩ :=
    end_to_end_two_level_margin a m (1 / Sampling.VerifyLayout.f32Val tempBits) c
      (Sampling.VerifyLayout.f32Val invBits) eb
      hdiv_lse.abs_err hvalid hmargin gs 7 hlayout hdepth
  have hpos_Z : 0 < Z := hcons ▸ hpos_tot
  have hlt_Z : Z < 2 ^ 32 := hcons ▸ hlt_tot
  have hscan : (List.ofFn w).foldr Sampling.IntegerBounds.add32 0 = Z := by
    rw [Sampling.IntegerBounds.scan32, List.sum_ofFn]
    exact Nat.mod_eq_of_lt hlt_Z
  have hpad : (Sampling.Packing.place 2048 80 w).map
      (fun g => g.take 80 ++ List.replicate 48 (0 : Nat)) = gs :=
    (Triton.DrawGrouped.grouped_twoLevel_refines w 0 hpos_Z).1
  have hquota : TritonCutoff.tieQuota ratio = k + 1 :=
    TritonCutoff.tieQuota_stable hdiv_cutoff hk_lt (by linarith) hcut_hi
  have hratio_le_vocab : ratio ≤ (TritonCutoff.VOCAB : ℝ) := by
    have h1 := (abs_le.mp hdiv_cutoff.2).2
    have h2 : ((k + 1 : Nat) : ℝ) ≤ (TritonCutoff.VOCAB : ℝ) := by exact_mod_cast hk_lt
    push_cast at h2
    linarith
  have hcov : targetMass - eps * unit ≤ beforeMass + (TritonCutoff.tieQuota ratio : ℝ) * unit :=
    TritonCutoff.tieQuota_mass_coverage hdiv_cutoff hratio_le_vocab
  refine ⟨⟨hpos_Z, hlt_Z, hcons, hscan, hpad⟩, ⟨hquota, hcov⟩, ⟨?_, ?_, ?_⟩, ?_⟩
  · intro mem a_reg
    obtain ⟨b_draw, hproj, hcut_pos, hcut_le, _⟩ :=
      Triton.DrawGrouped.grouped_cutoff_uniform f_triton mem a_reg hpos_Z hlt_Z (∅ : Finset (Fin 163840))
    refine ⟨b_draw, hproj, hcut_pos, hcut_le, fun s => ?_⟩
    obtain ⟨b1, hproj1, _, _, hch_triton⟩ :=
      Triton.DrawGrouped.grouped_cutoff_uniform f_triton mem a_reg hpos_Z hlt_Z s
    obtain ⟨b2, hproj2, _, _, hch_cuda⟩ :=
      Triton.DrawGrouped.grouped_cutoff_uniform f_cuda mem a_reg hpos_Z hlt_Z s
    have hb1 : b1 = b_draw := (Prod.mk.inj (Option.some.inj (hproj1.symm.trans hproj))).1
    have hb2 : b2 = b_draw := (Prod.mk.inj (Option.some.inj (hproj2.symm.trans hproj))).1
    rw [hb1] at hch_triton
    rw [hb2] at hch_cuda
    obtain ⟨hpar, htv⟩ := he2e s
    rw [hlen, hcons] at hpar htv
    rw [hch_triton, hch_cuda]
    exact ⟨hpar.symm, by rw [← hpar]; exact htv⟩
  · intro mem a_l h0 h1 h2 h3 hc
    obtain ⟨b, hb, h157, _⟩ := Triton.DrawGrouped.groupedLatch_eval mem a_l h0 h1 h2 h3 hc
    exact ⟨b, hb, h157⟩
  · intro mem a_r word hword h157 h19
    exact Triton.DrawGrouped.groupedRem_eval mem a_r hword hpos_Z hlt_Z h157 h19
  · intro r hr
    exact Triton.DrawGrouped.grouped_ordinary_positive_weight b hb r hr

/-! ## 3. Speculative Verification End-to-End Target Marginal & Positive Support -/

/-- Structural bridge deriving `Sampling.Marginal.valid` on `heightPath H d base`
directly from the discrete leaf height recurrence `H (l + 1) = H l + P - Q` and
range bounds `bot ≤ H l ≤ top`. -/
theorem heightPath_valid_of_step (P Q : ℕ → ℕ) (H : Nat → Int) (bot top : Int) :
    ∀ (d base : Nat),
      (∀ l, base ≤ l → l ≤ base + 2 ^ d → bot ≤ H l ∧ H l ≤ top) →
      (∀ l, base ≤ l → l < base + 2 ^ d →
        H (l + 1) = H l + (P (Triton.DrawPairing.tokOfLeaf l) : Int) -
          (Q (Triton.DrawPairing.tokOfLeaf l) : Int)) →
      Sampling.Marginal.valid P Q bot top
        (Triton.DrawPairing.heightPath H d base) (H base) (H (base + 2 ^ d))
  | 0, base, hbounds, hstep => by
    have hb0 := hbounds base le_rfl (by omega)
    have hb1 := hbounds (base + 1) (by omega) (by simp)
    have hs := hstep base le_rfl (by simp)
    exact ⟨hb0.1, hb0.2, hb1.1, hb1.2, hs⟩
  | d + 1, base, hbounds, hstep => by
    have hpow : base + 2 ^ (d + 1) = (base + 2 ^ d) + 2 ^ d := by
      rw [Nat.pow_succ]; omega
    constructor
    · exact heightPath_valid_of_step P Q H bot top d base
        (fun l h1 h2 => hbounds l h1 (by omega))
        (fun l h1 h2 => hstep l h1 (by omega))
    · rw [hpow]
      exact heightPath_valid_of_step P Q H bot top d (base + 2 ^ d)
        (fun l h1 h2 => hbounds l (by omega) (by omega))
        (fun l h1 h2 => hstep l (by omega) (by omega))

/-- **Full Speculative Verification End-to-End Target Marginal & Both-Branch
Support Theorem**: composes 64-bit signed height overflow freedom,
`draw_kernel(wide=True)` PTX rejection-modulo uniformity of each live candidate's
rejection draw (modulus `Zp * qW x`; a candidate with zero draft weight is outside it), two-stage
`tree_kernel` (11 rounds) + `slot_kernel` (7 rounds) refinement to
`Sampling.Pairing.descend`, exact target marginal preservation
(`Sampling.Marginal.target_marginal`), and unified accept + reject positive
target support (`tok < 163840 ∧ 0 < pW tok`) with `slot_kernel` PC 146..154
PTX token emission. -/
theorem triton_verify_end_to_end_marginal
    (pW qW : Nat → Nat) (Zp Zq : Nat) (H : Nat → Int) (bot top : Int)
    (hZp_pos : 0 < Zp)
    (hZp_cap : Zp ≤ 3000000000) (hZq_cap : Zq ≤ 3000000000)
    (hp_pad : ∀ t ≥ 163840, pW t = 0)
    (h0 : H 0 = 0) (hN : H 262144 = 0)
    (hbounds : ∀ l ≤ 262144, bot ≤ H l ∧ H l ≤ top)
    (hstep : ∀ l < 262144,
      H (l + 1) = H l + (Zq * pW (Triton.DrawPairing.tokOfLeaf l) : Int) -
        (Zp * qW (Triton.DrawPairing.tokOfLeaf l) : Int)) :
    -- (1) Signed int64 overflow freedom for cross-products and prefix heights
    (Zp * Zq ≤ 9000000000000000000 ∧
     (∀ p q : Int,
       (0 ≤ p ∧ p ≤ 9000000000000000000) →
       (0 ≤ q ∧ q ≤ 9000000000000000000) →
       -(2 ^ 63) ≤ p - q ∧ p - q < 2 ^ 63)) ∧
    -- (2) PTX `draw_kernel(wide=True)` PC 17..19 cutoff + exact zero-bias 64-bit uniformity of
    --     the rejection draw of every live candidate `x`, whose modulus is `Zp * qW x`
    (∀ x, 0 < qW x → qW x ≤ Zq → ∀ (mem : Triton.Memory) (a_reg : Triton.Bank),
      ∃ b_wide,
        Triton.project mem (Triton.window Triton.DrawPhilox.drawWide.program 17 3)
          (Triton.put a_reg 15 (Zp * qW x)) = some (b_wide, none) ∧
        0 < b_wide 18 ∧ b_wide 18 ≤ 2 ^ 64 - 1 ∧
        ∀ {n : Nat} (g : Nat → Option Nat) (s : Finset (Fin n)),
          Sampling.EndToEnd.chance (fun r => g (r % (Zp * qW x))) (b_wide 18) s =
            Sampling.EndToEnd.chance g (Zp * qW x) s) ∧
    -- (3) Exact two-stage `tree_kernel` (11) + `slot_kernel` (7) refinement to `Pairing.descend`
    (∀ h : Int,
      (Triton.DrawPairing.bisectIter 1 H h 7
        (Triton.DrawPairing.bisectIter 128 (fun g => H (g * 128)) h 11 (0, 262144))).1 / 128 +
      ((Triton.DrawPairing.bisectIter 1 H h 7
        (Triton.DrawPairing.bisectIter 128 (fun g => H (g * 128)) h 11 (0, 262144))).1 % 128) * 2048 =
        Sampling.Pairing.descend ((Triton.DrawPairing.heightPath H 18 0).atHeight h)) ∧
    -- (4) Exact target marginal preservation for every event `A : ℕ → Bool`
    (∀ A : ℕ → Bool,
      Sampling.Marginal.charge A (fun t => min (Zq * pW t) (Zp * qW t))
        (Triton.DrawPairing.heightPath H 18 0) +
      (∑ h ∈ Finset.Ico bot top,
        Sampling.Pairing.paid A ((Triton.DrawPairing.heightPath H 18 0).atHeight h)
          (decide (0 > h)) (decide (0 > h))) =
      Sampling.Marginal.charge A (fun t => Zq * pW t)
        (Triton.DrawPairing.heightPath H 18 0)) ∧
    -- (5) Unified accept + reject positive target support + `slot_kernel` PC 146..154 emission
    (∀ x s : Nat, x < 163840 → s < Zp * qW x →
      let h := H (Triton.DrawPairing.leafOfTok x + 1) + ((s : Int) - (Zq * pW x : Int))
      ∃ d base, d ≤ 18 ∧ base + 2 ^ d ≤ 262144 ∧
        (s < Zq * pW x → d = 0 ∧ base = Triton.DrawPairing.leafOfTok x) ∧
        let lo := (Triton.DrawPairing.bisectIter 1 H h 7
          (Triton.DrawPairing.bisectIter 128 (fun g => H (g * 128)) h 11
            (base, base + 2 ^ d))).1
        let tok := Triton.DrawPairing.tokOfLeaf lo
        lo < 262144 ∧
        tok < 163840 ∧
        0 < pW tok ∧
        (s < Zq * pW x → tok = x) ∧
        (Zq * pW x ≤ s → Zp * qW tok < Zq * pW tok) ∧
        (∀ mem a_slot,
          Triton.result (Triton.window Triton.DrawPairing.slotKern.program 146 9) mem
            (Triton.put (Triton.put (Triton.put a_slot 131 lo) 20 (lo / 128)) 14 1) 145 =
            some tok)) := by
  have hvalid : Sampling.Marginal.valid (fun t => Zq * pW t) (fun t => Zp * qW t)
      bot top (Triton.DrawPairing.heightPath H 18 0) 0 0 := by
    have hv := heightPath_valid_of_step (fun t => Zq * pW t) (fun t => Zp * qW t) H bot top 18 0
      (fun l _ h2 => hbounds l (by simpa using h2))
      (fun l _ h2 => hstep l (by simpa using h2))
    simpa [h0, hN] using hv
  refine ⟨⟨Sampling.IntegerBounds.products Zp Zq hZp_cap hZq_cap,
      fun p q hp hq => Sampling.IntegerBounds.height_range p q hp hq⟩,
    ?_,
    fun h => Triton.DrawPairing.triton_tree_slot_eq_descend H h,
    fun A => Triton.DrawPairing.triton_pairing_marginal (fun t => Zq * pW t) (fun t => Zp * qW t)
      A H bot top hvalid,
    fun x s hx hs => Triton.DrawPairing.triton_verify_both_branches_positive_target
      pW qW Zp Zq x s H hp_pad hx hs h0 hN hstep⟩
  intro x hqx hqx_le mem a_reg
  have hcand_pos : 0 < Zp * qW x := Nat.mul_pos hZp_pos hqx
  have hqx_cap : qW x ≤ 3000000000 := le_trans hqx_le hZq_cap
  obtain ⟨b_wide, hproj, hpos, hle, _⟩ :=
    Triton.DrawPhilox.wide_cutoff_uniform (n := 1) (fun _ => none) mem a_reg
      hcand_pos hZp_cap hqx_cap (∅ : Finset (Fin 1))
  refine ⟨b_wide, hproj, hpos, hle, fun g s => ?_⟩
  obtain ⟨b', hproj', _, _, hch⟩ :=
    Triton.DrawPhilox.wide_cutoff_uniform g mem a_reg hcand_pos hZp_cap hqx_cap s
  have hbeq : b' = b_wide := (Prod.mk.inj (Option.some.inj (hproj'.symm.trans hproj))).1
  rwa [hbeq] at hch

/-! ## 4. Multi-Round Philox PRNG Disjointness & Retry Termination Bounds -/

/-- **End-to-End Philox PRNG Stream Separation & Retry Termination Theorem**:
combines PTX loop-back-edge counter advancement (`draw_kernel_wide_false.ptx`
PC 49..158 and `draw_kernel_wide_true.ptx` PC 47..150), PTX `(counter, seq)`
injectivity across narrow (`3 * pos`) and wide (`3 * pos + 2`) streams, draft
key separation (`seed + 1000000007`), multi-round emitted/draft position
uniqueness, pairwise PTX `(counter, seq)` separation across distinct emitted
positions, and single-attempt rejection-modulo retry rate bounds (`< 7 / 10`). -/
theorem triton_philox_end_to_end_disjoint
    (mem : Triton.Memory) (a a₁ a₂ : Triton.Bank)
    (f₀ W seed Z : Nat) (acc : List Nat)
    (hpos : ∀ x ∈ acc, 1 ≤ x)
    (hbound : f₀ + acc.sum < 10000019)
    (hseed : seed < 2 ^ 64)
    (hZ_pos : 0 < Z) (hZ_cap : Z ≤ 3000000000) :
    -- (1) PTX retry-loop back-edge strictly advances 64-bit counter while preserving seq/cutoff/total
    ((∃ b pred,
        Triton.project mem (Triton.window Triton.DrawPhilox.drawNarrow.program 49 110) a =
          some (b, some (49, pred)) ∧
        (b 48, b 13) = ((a 48 + 1) % 2 ^ 64, a 13) ∧
        b 19 = a 19 ∧ b 17 = a 17 ∧ b 15 = a 15) ∧
     (∃ b pred,
        Triton.project mem (Triton.window Triton.DrawPhilox.drawWide.program 47 104) a =
          some (b, some (47, pred)) ∧
        (b 45, b 13) = ((a 45 + 1) % 2 ^ 64, a 13) ∧
        b 18 = a 18 ∧ b 16 = a 16 ∧ b 15 = a 15)) ∧
    -- (2) PTX `(counter, seq)` injectivity across `(pos, ctr, wide)`
    (∀ {pos₁ pos₂ ctr₁ ctr₂ : Nat} {wide₁ wide₂ : Bool},
      3 * pos₁ + 2 < 2 ^ 64 → 3 * pos₂ + 2 < 2 ^ 64 →
      ctr₁ < 2 ^ 64 → ctr₂ < 2 ^ 64 →
      ((ctr₁ % 2 ^ 64, Triton.DrawPhilox.ptxSeq wide₁ mem a₁ pos₁) =
        (ctr₂ % 2 ^ 64, Triton.DrawPhilox.ptxSeq wide₂ mem a₂ pos₂) ↔
        pos₁ = pos₂ ∧ ctr₁ = ctr₂ ∧ wide₁ = wide₂)) ∧
    -- (3) Multi-round target stream strictly increasing + target & draft streams Nodup + draft key distinct
    ((Sampling.IntegerBounds.emittedPositions f₀ acc).Pairwise (· < ·) ∧
     (Sampling.IntegerBounds.emittedPositions f₀ acc).Nodup ∧
     (Sampling.IntegerBounds.draftPositions f₀ acc W).Nodup ∧
     (seed + 1000000007) % 2 ^ 64 ≠ seed) ∧
    -- (4) Direct composition: any two distinct emitted positions in `[f₀, f₀ + acc.sum]` have
    -- disjoint PTX `(counter, seq)` pairs across all retry counters and narrow/wide modes
    (∀ {pos₁ pos₂ ctr₁ ctr₂ : Nat} {wide₁ wide₂ : Bool},
      pos₁ ∈ Sampling.IntegerBounds.emittedPositions f₀ acc →
      pos₂ ∈ Sampling.IntegerBounds.emittedPositions f₀ acc →
      pos₁ ≠ pos₂ → ctr₁ < 2 ^ 64 → ctr₂ < 2 ^ 64 →
      (ctr₁ % 2 ^ 64, Triton.DrawPhilox.ptxSeq wide₁ mem a₁ pos₁) ≠
        (ctr₂ % 2 ^ 64, Triton.DrawPhilox.ptxSeq wide₂ mem a₂ pos₂)) ∧
    -- (5) Single-attempt rejection-modulo retry probability bounds (`≤ Z / 2^32` and `< 7 / 10`)
    (((2 ^ 32 : ℝ) - (Sampling.IntegerBounds.cutoff (2 ^ 32 - 1) Z : ℝ)) / 2 ^ 32 ≤
        (Z : ℝ) / 2 ^ 32 ∧
     ((2 ^ 32 : ℝ) - (Sampling.IntegerBounds.cutoff (2 ^ 32 - 1) Z : ℝ)) / 2 ^ 32 < 7 / 10 ∧
     ((2 ^ 32 : ℝ) - (Sampling.IntegerBounds.cutoff (2 ^ 32) Z : ℝ)) / 2 ^ 32 <
        (Z : ℝ) / 2 ^ 32) := by
  have hupper : ∀ f (xs : List Nat) x,
      x ∈ Sampling.IntegerBounds.emittedPositions f xs → x ≤ f + xs.sum := by
    intro f xs
    induction xs generalizing f with
    | nil => simp [Sampling.IntegerBounds.emittedPositions]
    | cons u rest ih =>
      intro x hx
      simp only [Sampling.IntegerBounds.emittedPositions, List.mem_append,
        List.mem_map, List.mem_range] at hx
      simp only [List.sum_cons]
      rcases hx with ⟨j, hj, rfl⟩ | hx
      · omega
      · have hr := ih (f + u) x hx
        omega
  have hmono := Sampling.IntegerBounds.emitted_positions_strict_mono f₀ acc W hpos hbound
  refine ⟨Triton.DrawPhilox.philoxIter_advances_counter mem a,
    fun hp₁ hp₂ hc₁ hc₂ =>
      Triton.DrawPhilox.philox_ptx_counter_seq_disjoint mem a₁ a₂ hp₁ hp₂ hc₁ hc₂,
    ⟨Sampling.IntegerBounds.emittedPositions_pairwise_lt f₀ acc,
     hmono.1, hmono.2, Sampling.IntegerBounds.draft_key seed hseed⟩,
    ?_,
    Sampling.IntegerBounds.rejection_modulo_retry_bound Z hZ_pos hZ_cap⟩
  intro pos₁ pos₂ ctr₁ ctr₂ wide₁ wide₂ hm₁ hm₂ hne hc₁ hc₂ heq
  have hp₁ : 3 * pos₁ + 2 < 2 ^ 64 := by
    have := hupper f₀ acc pos₁ hm₁; omega
  have hp₂ : 3 * pos₂ + 2 < 2 ^ 64 := by
    have := hupper f₀ acc pos₂ hm₂; omega
  have h := (Triton.DrawPhilox.philox_ptx_counter_seq_disjoint mem a₁ a₂ hp₁ hp₂ hc₁ hc₂).mp heq
  exact hne h.1

/-! ## 5. Machine-Checked Negative Controls -/

/-- Buggy variant of `Sampling.TwoLevel.ascendGroup` that replaces strict `>`
(`pref xs (j + 1) > r`) with non-strict `≥` (`pref xs (j + 1) ≥ r`). -/
def ascendGroupBuggyGE (xs : List Nat) (r : Nat) : Nat :=
  let last := xs.length - 1
  (List.range xs.length).foldr
    (fun j acc => min (if Sampling.TwoLevel.pref xs (j + 1) ≥ r then j else last) acc) last

/-- **Unified Negative Controls Theorem** demonstrating why each invariant is
tight and load-bearing:
1. **`>=` vs `>` boundary failure**: on `[0, 1]` at draw `r = 0`, changing
   `pref > r` to `pref ≥ r` selects zero-weight token `0`, whereas the verified
   strict-`>` selector (`ascendGroup` / `FixedSelection.draw`) selects weight-1
   token `1`.
2. **Draft-position modulus collision**: at `max_model_len = 10000019`,
   `(pos=10000019, step=0)` collides identically with `(pos=0, step=1)`.
3. **FP32 sequential accumulation stall vs exact integer weights**:
   `0.25 + 2^(-27)` rounds back to `0.25` (`0x3E800000`) under IEEE-754 RNE,
   while 31-bit integer quantization assigns `2^(-27)` exact weight `16`
   (`1024 * 16 = 16384`).
4. **Sub-`10^(-7)` tail support vs Gumbel lower clamp**: every binary32
   probability in `[2^(-31), 10^(-7)]` receives positive weight in `[1, 215]`
   (and `units u = 0 ↔ val u < 2^(-31)`), whereas clamping Gumbel uniforms at
   `10^(-7)` reverses the race winner. -/
theorem triton_negative_controls :
    -- (1) `>=` vs `>` boundary failure on `[0, 1]` at `r = 0`
    (ascendGroupBuggyGE [0, 1] 0 = 0 ∧
     ([0, 1] : List Nat)[ascendGroupBuggyGE [0, 1] 0]? = some 0 ∧
     Sampling.TwoLevel.ascendGroup [0, 1] 0 = 1 ∧
     Sampling.FixedSelection.draw [[0, 1]] 0 = some (0, 1)) ∧
    -- (2) `max_model_len ≥ 10000019` draft-position collision
    ((10000019 : Nat) + (0 + 1) * 10000019 = 0 + (1 + 1) * 10000019) ∧
    -- (3) FP32 `0.25 + 2^(-27)` stall vs exact 31-bit integer accumulation
    (Sampling.VerifyLayout.IsRNE 0x3E800000 ((1 : ℝ) / 4 + (1 : ℝ) / 2 ^ 27) ∧
     Sampling.Quantization.units (2 ^ 122) = 16 ∧
     1024 * Sampling.Quantization.units (2 ^ 122) = 16384) ∧
    -- (4) Tail-reach below `10^(-7)` vs Gumbel lower clamp winner flip
    ((∀ {u : Nat}, Sampling.Quantization.Binary32Unit u →
        (1 : ℝ) / 2 ^ 31 ≤ Sampling.Quantization.val u →
        Sampling.Quantization.val u ≤ 1 / 10000000 →
        1 ≤ Sampling.Quantization.units u ∧ (Sampling.Quantization.units u : ℝ) ≤ 215) ∧
     (∀ {u : Nat}, Sampling.Quantization.Binary32Unit u →
        (Sampling.Quantization.units u = 0 ↔
          Sampling.Quantization.val u < (1 : ℝ) / 2 ^ 31)) ∧
     (Real.log (2 : ℝ) + Sampling.Gumbel.noise (1 / 16777216) <
        Sampling.Gumbel.noise (5305 / 16777216) ∧
      ¬ (Real.log (2 : ℝ) + Sampling.Gumbel.noise (1 / 10000000) <
        Sampling.Gumbel.noise (5305 / 16777216)))) :=
  ⟨⟨by decide, by decide, by decide, by decide⟩,
   Sampling.IntegerBounds.outside_domain_collision,
   Sampling.VerifyLayout.fp32_seq_stall_vs_int_exact,
   ⟨fun hu hlo hhi =>
      Sampling.Quantization.deepinfer_tail_strictly_deeper_than_gumbel_clamp hu hlo hhi,
    fun hu => Sampling.Quantization.units_eq_zero_iff hu,
    Sampling.Gumbel.lower_clamp_changes_winner⟩⟩

/-! ## 6. Master End-to-End Certificate & Concrete Non-Vacuity Witnesses -/

/-- Concrete 2-active-token row (`p(0) = p(1) = 0.5f = 0x3F000000`, all other
163,838 tokens masked out) instantiating `triton_ordinary_end_to_end_tv` with
`temp = 1.0f`, `c = -log 2`, `Z = 2^31`, and `DivFullSpec` tie-quota `2`. -/
noncomputable def witnessAtom (i : Fin 163840) : Sampling.ErrorBudget.Atom :=
  if i.val < 2 then
    { ideal := true, kept := true, x := 0, delta := 0, z := -Real.log 2,
      p := (1 : ℝ) / 2, ed := 0, ef := 0, ex := 0 }
  else
    { ideal := false, kept := false, x := 0, delta := 0, z := 0,
      p := 0, ed := 0, ef := 0, ex := 0 }

def witnessBits (i : Nat) : Nat :=
  if i < 2 then 1056964608 else 0

theorem nonvacuity_ordinary_end_to_end :
    let w : Fin 163840 → Nat := fun i => Triton.DrawGrouped.fixedPTX (witnessBits i.val)
    let Z : Nat := ∑ i : Fin 163840, w i
    let gs : Sampling.TwoLevel.Groups := Sampling.Packing.place 2048 128 w
    let f_triton : Nat → Option Nat := fun r =>
      Sampling.TwoLevel.token 2048
        (Sampling.TwoLevel.execute Sampling.TwoLevel.ascendGroup
          (Sampling.TwoLevel.ascendSlot 7) gs r)
    Z = 2 ^ 31 ∧
    TritonCutoff.tieQuota (121 / 100 : ℝ) = 2 ∧
    (∃ b_draw,
      Triton.project (fun _ => 0) (Triton.window Triton.DrawGrouped.groupedDraw.program 19 4)
        (Triton.put (fun _ => 0) 11 Z) = some (b_draw, none) ∧
      0 < b_draw 21 ∧ b_draw 21 ≤ 2 ^ 32 - 1 ∧
      |Sampling.EndToEnd.chance (fun x => f_triton (x % Z)) (b_draw 21)
          ({⟨0, by decide⟩} : Finset (Fin 163840)) - (1 : ℝ) / 2| ≤
        (2 : ℝ) / 2147483648) ∧
    (∃ i j, i < 2048 ∧ j < 128 ∧
      Sampling.TwoLevel.execute Sampling.TwoLevel.ascendGroup
        (Sampling.TwoLevel.ascendSlot 7) gs 0 = some (i, j) ∧
      i + 2048 * j < 163840 ∧
      0 < Triton.DrawGrouped.fixedPTX (witnessBits (i + 2048 * j)) ∧
      (1 : ℝ) / 2 ^ 31 ≤ Triton.DrawGrouped.f32Val (witnessBits (i + 2048 * j))) := by
  intro w Z gs f_triton
  have h1 : Sampling.VerifyLayout.f32Val 1065353216 = 1 := Sampling.VerifyLayout.f32Val_one
  have hhalf : Sampling.VerifyLayout.f32Val 1056964608 = (1 : ℝ) / 2 := by
    unfold Sampling.VerifyLayout.f32Val
    norm_num
  have hdiv_cut : TritonCutoff.DivFullSpec ((3 / 10 : ℝ) - 0) (1 / 4) (121 / 100) (1 / 20) := by
    refine ⟨by norm_num, ?_⟩
    rw [abs_le]
    constructor <;> norm_num
  have hb : ∀ i < 163840, witnessBits i ≤ 1065353216 := by
    intro i _; unfold witnessBits; split_ifs <;> decide
  have hzero : ∀ i : Fin 163840, (witnessAtom i).kept = false → witnessBits i.val = 0 := by
    intro i hk
    unfold witnessAtom at hk
    unfold witnessBits
    by_cases hlt : i.val < 2
    · simp [hlt] at hk
    · simp [hlt]
  have hprob : ∀ i : Fin 163840, (witnessAtom i).kept = true →
      (witnessAtom i).p = Sampling.VerifyLayout.f32Val (witnessBits i.val) := by
    intro i hk
    unfold witnessAtom at hk ⊢
    unfold witnessBits
    by_cases hlt : i.val < 2
    · simp only [hlt, ite_true, hhalf]
    · simp [hlt] at hk
  have hexp_neg_log2 : Real.exp (-Real.log 2) = (1 : ℝ) / 2 := by
    rw [Real.exp_neg, Real.exp_log (by norm_num), one_div]
  have hvalid : ∀ i : Fin 163840,
      Sampling.ErrorBudget.Valid 0 (-Real.log 2)
        (Sampling.VerifyLayout.f32Val 1065353216) (witnessAtom i) := by
    intro i
    rw [h1]
    unfold witnessAtom
    by_cases hlt : i.val < 2
    · simp only [hlt, ite_true]
      refine ⟨by norm_num, fun _ _ => by norm_num, fun _ _ => by simp, fun _ _ => ?_⟩
      rw [hexp_neg_log2]
      norm_num
    · simp only [hlt, ite_false]
      exact ⟨le_rfl, fun h _ => by simp at h, fun h _ => by simp at h, fun h _ => by simp at h⟩
  let S2 : Finset (Fin 163840) := {⟨0, by decide⟩, ⟨1, by decide⟩}
  have hmemS2 : ∀ i : Fin 163840, i ∈ S2 ↔ i.val < 2 := by
    intro ⟨v, hv⟩
    simp only [S2, Finset.mem_insert, Finset.mem_singleton, Fin.mk.injEq]
    omega
  have hideal_term : ∀ i : Fin 163840,
      Sampling.ErrorBudget.idealMass 0 (1 / Sampling.VerifyLayout.f32Val 1065353216)
        (-Real.log 2) (witnessAtom i) = if i ∈ S2 then (1 : ℝ) / 2 else 0 := by
    intro i
    simp only [h1, hmemS2]
    unfold Sampling.ErrorBudget.idealMass Sampling.ErrorBudget.gate
      Sampling.ErrorBudget.score witnessAtom
    by_cases hlt : i.val < 2
    · simp only [hlt, ite_true, sub_zero, zero_mul, zero_add, hexp_neg_log2]
    · simp only [hlt, ite_false, Bool.false_eq_true]
  have hbud_term : ∀ i : Fin 163840,
      Sampling.ErrorBudget.budget 0 (1 / Sampling.VerifyLayout.f32Val 1065353216)
        (-Real.log 2) (Sampling.VerifyLayout.f32Val 1065353216) 0 (witnessAtom i) =
      if i ∈ S2 then (1 : ℝ) / 2147483648 else 0 := by
    intro i
    simp only [h1, hmemS2]
    unfold Sampling.ErrorBudget.budget Sampling.ErrorBudget.price
      Sampling.ErrorBudget.localBudget Sampling.ErrorBudget.drift
      Sampling.ErrorBudget.score Sampling.Quantization.scale witnessAtom
    by_cases hlt : i.val < 2
    · simp only [hlt, ite_true]
      norm_num
    · simp only [hlt, ite_false, Bool.false_eq_true]
  have hsum_ideal :
      (∑ i : Fin 163840,
        Sampling.ErrorBudget.idealMass 0 (1 / Sampling.VerifyLayout.f32Val 1065353216)
          (-Real.log 2) (witnessAtom i)) = 1 := by
    simp_rw [hideal_term, ← Finset.sum_filter, Finset.filter_mem_eq_inter, Finset.univ_inter]
    rw [Finset.sum_pair (by decide : (⟨0, by decide⟩ : Fin 163840) ≠ ⟨1, by decide⟩)]
    norm_num
  have hsum_bud :
      (∑ i : Fin 163840,
        Sampling.ErrorBudget.budget 0 (1 / Sampling.VerifyLayout.f32Val 1065353216)
          (-Real.log 2) (Sampling.VerifyLayout.f32Val 1065353216) 0 (witnessAtom i)) =
      (2 : ℝ) / 2147483648 := by
    simp_rw [hbud_term, ← Finset.sum_filter, Finset.filter_mem_eq_inter, Finset.univ_inter]
    rw [Finset.sum_pair (by decide : (⟨0, by decide⟩ : Fin 163840) ≠ ⟨1, by decide⟩)]
    norm_num
  have hmargin : RowMargin witnessAtom 0 (1 / Sampling.VerifyLayout.f32Val 1065353216)
      (-Real.log 2) (Sampling.VerifyLayout.f32Val 1065353216) 0 :=
    ⟨by rw [hsum_bud, hsum_ideal]; norm_num, by rw [hsum_ideal, hsum_bud]; norm_num⟩
  have hmain := triton_ordinary_end_to_end_tv
    1065353216 1065353216 0 TritonTransform.Math.div_full_one_witness
    0 (3 / 10) (1 / 4) (121 / 100) (1 / 20) 1 hdiv_cut (by unfold TritonCutoff.VOCAB; omega)
    (by norm_num) (by norm_num)
    witnessAtom witnessBits 0 (-Real.log 2) hb hzero hprob hvalid hmargin
  have hfix_half : Triton.DrawGrouped.fixedPTX 1056964608 = 2 ^ 30 := by
    rw [(fixedPTX_coherence (by decide : 1056964608 ≤ 1065353216)).2]
    unfold Sampling.Quantization.units Sampling.VerifyLayout.f32Units
    decide
  have hfix_zero : Triton.DrawGrouped.fixedPTX 0 = 0 := by
    rw [(fixedPTX_coherence (by decide : 0 ≤ 1065353216)).2]
    unfold Sampling.Quantization.units Sampling.VerifyLayout.f32Units
    decide
  have hZ : Z = 2 ^ 31 := by
    change (∑ i : Fin 163840, Triton.DrawGrouped.fixedPTX (witnessBits i.val)) = 2 ^ 31
    have hterm : ∀ i : Fin 163840,
        Triton.DrawGrouped.fixedPTX (witnessBits i.val) = if i ∈ S2 then 2 ^ 30 else 0 := by
      intro i
      simp only [hmemS2]
      unfold witnessBits
      by_cases hlt : i.val < 2
      · simp only [hlt, ite_true, hfix_half]
      · simp only [hlt, ite_false, hfix_zero]
    simp_rw [hterm, ← Finset.sum_filter, Finset.filter_mem_eq_inter, Finset.univ_inter]
    rw [Finset.sum_pair (by decide : (⟨0, by decide⟩ : Fin 163840) ≠ ⟨1, by decide⟩)]
    decide
  obtain ⟨⟨hpos_Z, _, _, _, _⟩, ⟨hquota, _⟩, ⟨hdraw_all, _, _⟩, hsupp_all⟩ := hmain
  obtain ⟨b_draw, hproj, hcut_pos, hcut_le, htv_all⟩ := hdraw_all (fun _ => 0) (fun _ => 0)
  have htv0 := (htv_all ({⟨0, by decide⟩} : Finset (Fin 163840))).2
  rw [Finset.sum_singleton, hideal_term ⟨0, by decide⟩,
    ite_eq_left (show (⟨0, by decide⟩ : Fin 163840) ∈ S2 by simp [S2]),
    hsum_ideal, hsum_bud, div_one, div_one] at htv0
  obtain ⟨i, j, hi, hj, hexec, htok, hpos_w, hval_w, _⟩ := hsupp_all 0 hpos_Z
  exact ⟨hZ, hquota, ⟨b_draw, hproj, hcut_pos, hcut_le, htv0⟩,
    ⟨i, j, hi, hj, hexec, htok, hpos_w, hval_w⟩⟩

/-- Concrete 2-token speculative verify instance (`pW = [1, 3, 0, ...]`,
`qW = [3, 1, 0, ...]`, `Zp = Zq = 4`, `H ∈ [-8, 0]`) instantiating
`triton_verify_end_to_end_marginal` across BOTH the accept branch (`s = 2 → tok = 0`)
and the reject branch (`s = 7 → tok = 1`) plus exact target marginal conservation. -/
theorem nonvacuity_verify_end_to_end :
    let pW : Nat → Nat := fun t => if t = 0 then 1 else if t = 1 then 3 else 0
    let qW : Nat → Nat := fun t => if t = 0 then 3 else if t = 1 then 1 else 0
    let H : Nat → Int := fun l => if l = 0 then 0 else if l ≤ 128 then -8 else 0
    -- Wide PTX cutoff window evaluates on candidate `0`'s modulus `Zp * qW 0 = 12`
    (∃ b_wide,
      Triton.project (fun _ => 0) (Triton.window Triton.DrawPhilox.drawWide.program 17 3)
        (Triton.put (fun _ => 0) 15 12) = some (b_wide, none) ∧
      0 < b_wide 18 ∧ b_wide 18 ≤ 2 ^ 64 - 1) ∧
    -- Target marginal equality for event `A = (· == 1)`
    (Sampling.Marginal.charge (fun t => decide (t = 1)) (fun t => min (4 * pW t) (4 * qW t))
        (Triton.DrawPairing.heightPath H 18 0) +
      (∑ h ∈ Finset.Ico (-8 : Int) (0 : Int),
        Sampling.Pairing.paid (fun t => decide (t = 1))
          ((Triton.DrawPairing.heightPath H 18 0).atHeight h)
          (decide (0 > h)) (decide (0 > h))) =
      Sampling.Marginal.charge (fun t => decide (t = 1)) (fun t => 4 * pW t)
        (Triton.DrawPairing.heightPath H 18 0)) ∧
    -- Accept branch (`x = 0, s = 2 < 4`): returns `tok = 0` with `0 < pW 0`
    (∃ d base, d ≤ 18 ∧ base + 2 ^ d ≤ 262144 ∧
      let h := H (Triton.DrawPairing.leafOfTok 0 + 1) + ((2 : Int) - (4 * pW 0 : Int))
      let lo := (Triton.DrawPairing.bisectIter 1 H h 7
        (Triton.DrawPairing.bisectIter 128 (fun g => H (g * 128)) h 11 (base, base + 2 ^ d))).1
      Triton.DrawPairing.tokOfLeaf lo = 0 ∧ 0 < pW 0) ∧
    -- Reject branch (`x = 0, s = 7 ∈ [4, 12)`): routes strictly to `tok = 1` with `0 < pW 1`
    (∃ d base, d ≤ 18 ∧ base + 2 ^ d ≤ 262144 ∧
      let h := H (Triton.DrawPairing.leafOfTok 0 + 1) + ((7 : Int) - (4 * pW 0 : Int))
      let lo := (Triton.DrawPairing.bisectIter 1 H h 7
        (Triton.DrawPairing.bisectIter 128 (fun g => H (g * 128)) h 11 (base, base + 2 ^ d))).1
      Triton.DrawPairing.tokOfLeaf lo = 1 ∧ 0 < pW 1) := by
  intro pW qW H
  have hp_pad : ∀ t ≥ 163840, pW t = 0 := by
    intro t ht; dsimp only [pW]; split_ifs <;> omega
  have h0 : H 0 = 0 := rfl
  have hN : H 262144 = 0 := rfl
  have hbounds : ∀ l ≤ 262144, (-8 : Int) ≤ H l ∧ H l ≤ 0 := by
    intro l _; dsimp only [H]; split_ifs <;> omega
  have hstep : ∀ l < 262144,
      H (l + 1) = H l + (4 * pW (Triton.DrawPairing.tokOfLeaf l) : Int) -
        (4 * qW (Triton.DrawPairing.tokOfLeaf l) : Int) := by
    intro l hl
    unfold Triton.DrawPairing.tokOfLeaf
    dsimp only [H, pW, qW]
    by_cases hl0 : l = 0
    · subst hl0; decide
    · by_cases hl128 : l = 128
      · subst hl128; decide
      · have hne0 : l / 128 + l % 128 * 2048 ≠ 0 := by omega
        have hne1 : l / 128 + l % 128 * 2048 ≠ 1 := by omega
        simp only [hl0, hne0, hne1, ite_false]
        by_cases hle127 : l ≤ 127
        · have h1 : l ≤ 128 := by omega
          have h2 : l + 1 ≤ 128 := by omega
          have h3 : l + 1 ≠ 0 := by omega
          simp only [h1, h2, h3, ite_true, ite_false]; omega
        · have h1 : ¬ (l ≤ 128) := by omega
          have h2 : ¬ (l + 1 ≤ 128) := by omega
          have h3 : l + 1 ≠ 0 := by omega
          simp only [h1, h2, h3, ite_false]; omega
  obtain ⟨_, hwide_all, _, hmarg_all, hbranch_all⟩ :=
    triton_verify_end_to_end_marginal pW qW 4 4 H (-8) 0
      (by decide) (by decide) (by decide) hp_pad h0 hN hbounds hstep
  obtain ⟨b_wide, hproj, hpos, hle, _⟩ := hwide_all 0 (by decide) (by decide) (fun _ => 0) (fun _ => 0)
  have hmarg := hmarg_all (fun t => decide (t = 1))
  obtain ⟨d1, base1, hd1, hb1, _, _, _, hpos1, hacc1, _, _⟩ :=
    hbranch_all 0 2 (by decide) (by decide)
  obtain ⟨d2, base2, hd2, hb2, _, _, _, hpos2, _, hrej2, _⟩ :=
    hbranch_all 0 7 (by decide) (by decide)
  have htok1 := hacc1 (by decide)
  have huniq : ∀ t, 4 * qW t < 4 * pW t → t = 1 := by
    intro t ht
    dsimp only [pW, qW] at ht
    split_ifs at ht <;> omega
  have htok2 := huniq _ (hrej2 (by decide))
  refine ⟨⟨b_wide, hproj, hpos, hle⟩, hmarg,
    ⟨d1, base1, hd1, hb1, by simpa using htok1, by rw [htok1] at hpos1; exact hpos1⟩,
    ⟨d2, base2, hd2, hb2, by simpa using htok2, by rw [htok2] at hpos2; exact hpos2⟩⟩

/-- Concrete multi-round speculative decode trace (`f₀ = 100`, `acc = [3, 1, 4]`,
`W = 4`, `seed = 42`, `Z = 2^31`) instantiating `triton_philox_end_to_end_disjoint`. -/
theorem nonvacuity_philox_end_to_end :
    (Sampling.IntegerBounds.emittedPositions 100 [3, 1, 4]).Pairwise (· < ·) ∧
    (Sampling.IntegerBounds.emittedPositions 100 [3, 1, 4]).Nodup ∧
    (Sampling.IntegerBounds.draftPositions 100 [3, 1, 4] 4).Nodup ∧
    (0 % 2 ^ 64, Triton.DrawPhilox.ptxSeq false (fun _ => 0) (fun _ => 0) 101) ≠
      (0 % 2 ^ 64, Triton.DrawPhilox.ptxSeq true (fun _ => 0) (fun _ => 0) 108) ∧
    ((2 ^ 32 : ℝ) - (Sampling.IntegerBounds.cutoff (2 ^ 32 - 1) (2 ^ 31) : ℝ)) / 2 ^ 32 <
      7 / 10 := by
  have h := triton_philox_end_to_end_disjoint (fun _ => 0) (fun _ => 0) (fun _ => 0) (fun _ => 0)
    100 4 42 (2 ^ 31) [3, 1, 4]
    (by intro x hx; simp at hx; rcases hx with rfl | rfl | rfl <;> decide)
    (by decide) (by decide) (by decide) (by decide)
  have h101 : 101 ∈ Sampling.IntegerBounds.emittedPositions 100 [3, 1, 4] := by decide
  have h108 : 108 ∈ Sampling.IntegerBounds.emittedPositions 100 [3, 1, 4] := by decide
  exact ⟨h.2.2.1.1, h.2.2.1.2.1, h.2.2.1.2.2.1,
    h.2.2.2.1 h101 h108 (by decide) (by decide) (by decide),
    h.2.2.2.2.2.1⟩

/-- Top-level master certificate summarizing all 11-kernel hygiene, negative
controls, and concrete non-vacuity witnesses across ordinary sampling,
speculative verification, and multi-round Philox PRNG streams. -/
structure TritonEndToEndCertificate : Prop where
  all11_hygiene :
    (Triton.Certified Triton.DrawPhilox.drawNarrow Triton.DrawPhilox.drawNarrow.program ∧
     Triton.Certified Triton.DrawPhilox.drawWide Triton.DrawPhilox.drawWide.program ∧
     Triton.Certified Triton.DrawGrouped.groupMass Triton.DrawGrouped.groupMass.program ∧
     Triton.Certified Triton.DrawGrouped.groupedDraw Triton.DrawGrouped.groupedDraw.program ∧
     Triton.Certified Triton.DrawPairing.treeKern Triton.DrawPairing.treeKern.program ∧
     Triton.Certified Triton.DrawPairing.slotKern Triton.DrawPairing.slotKern.program ∧
     Triton.Certified TritonTransform.LSE.lseText TritonTransform.LSE.lseText.program ∧
     Triton.Certified TritonTransform.LSE.filterStatsText
       TritonTransform.LSE.filterStatsText.program ∧
     Triton.Certified TritonTransform.Quantile.quantilePartsText
       TritonTransform.Quantile.quantilePartsText.program ∧
     Triton.Certified TritonTransform.Quantile.probabilitiesText
       TritonTransform.Quantile.probabilitiesText.program ∧
     Triton.Certified TritonCutoff.cutoffPtx TritonCutoff.cutoffPtx.program)
  exact_two_approx_sites :
    TritonTransform.LSE.matchingPCs TritonTransform.LSE.isApproxOp
      TritonTransform.LSE.lseText.program.body = [15] ∧
    (∀ pc < 3231, TritonCutoff.kind (TritonCutoff.cutoffPtx.line pc) = .approx → pc = 2898)
  vocab_quantization_bound :
    (163840 : ℝ) < Sampling.Quantization.scale ∧
    (163840 : ℝ) / Sampling.Quantization.scale < (1 : ℝ) / 13107
  cutoff_cert : TritonCutoff.CutoffCertificate
  negative_controls_ok :
    ascendGroupBuggyGE [0, 1] 0 = 0 ∧
    Sampling.TwoLevel.ascendGroup [0, 1] 0 = 1 ∧
    (10000019 : Nat) + (0 + 1) * 10000019 = 0 + (1 + 1) * 10000019 ∧
    Sampling.VerifyLayout.IsRNE 0x3E800000 ((1 : ℝ) / 4 + (1 : ℝ) / 2 ^ 27)
  nonvacuity_ordinary :
    (∑ i : Fin 163840, Triton.DrawGrouped.fixedPTX (witnessBits i.val)) = 2 ^ 31 ∧
    TritonCutoff.tieQuota (121 / 100 : ℝ) = 2
  nonvacuity_verify :
    ∃ b_wide,
      Triton.project (fun _ => 0) (Triton.window Triton.DrawPhilox.drawWide.program 17 3)
        (Triton.put (fun _ => 0) 15 12) = some (b_wide, none) ∧
      0 < b_wide 18 ∧ b_wide 18 ≤ 2 ^ 64 - 1
  nonvacuity_philox :
    (Sampling.IntegerBounds.emittedPositions 100 [3, 1, 4]).Nodup ∧
    (Sampling.IntegerBounds.draftPositions 100 [3, 1, 4] 4).Nodup

theorem triton_end_to_end_certificate : TritonEndToEndCertificate := by
  rcases triton_all11_ptx_hygiene with
    ⟨hAll11, _, _, _, _, _, _, _, _, _, _, ⟨hLseApprox, _⟩, ⟨hCutApprox, _⟩⟩
  exact
    { all11_hygiene := hAll11
      exact_two_approx_sites := ⟨hLseApprox, hCutApprox⟩
      vocab_quantization_bound := TritonTransform.Quantile.deepinfer_vocab_quantization_bound
      cutoff_cert := TritonCutoff.cutoff_certificate
      negative_controls_ok :=
        ⟨triton_negative_controls.1.1, triton_negative_controls.1.2.2.1,
         triton_negative_controls.2.1, triton_negative_controls.2.2.1.1⟩
      nonvacuity_ordinary := ⟨nonvacuity_ordinary_end_to_end.1, nonvacuity_ordinary_end_to_end.2.1⟩
      nonvacuity_verify := nonvacuity_verify_end_to_end.1
      nonvacuity_philox := ⟨nonvacuity_philox_end_to_end.2.1, nonvacuity_philox_end_to_end.2.2.1⟩ }

end TritonEndToEnd
