module

public import Sampling.IntegerBounds
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring

@[expose] public section
noncomputable section

/-!
# Deterministic Multi-CTA Split-V Invariants (`Sampling.SplitV`)

Hardware-agnostic Layer-2 mathematical invariants for deterministic multi-CTA Split-V
GPU/NPU sampling and speculative verification:

1. **Contiguous Chunk Partition & Associative `uint32` Sums** (`splitCount`, `chunkSum`,
   `sum_chunkSum_eq_total`, `chunkSum_no_wrap`, `privatized_hist_merge_exact`).
2. **Per-Group Chunk Totals Equivalence** (`chunkGroupTotal`,
   `sum_chunkGroupTotal_eq_fullGroupTotal`): proves Split-V per-chunk group totals
   `∑_{s < S} part[s, g]` match single-CTA `totals[g]` bit-for-bit for both target
   and draft distributions, enabling verbatim reuse of `Sampling.TwoLevel`,
   `Sampling.Packing`, `Sampling.Bridge`, `Sampling.Marginal`, and `Sampling.EndToEnd`.
3. **Chunked Online-Softmax Exact Real Identity** (`chunk_online_softmax_exact`).
4. **Log-Threshold `-22.0` Exp-Skip Soundness** (`exp_neg22_mul_scale_lt_two_thirds`,
   `exp_skip_mass_zero_approx`): proves `⌊y · 2^31⌋ = 0` for all `z ≤ -22` even under
   generous `ex2.approx` relative error (`≤ 50%`).
5. **Chunk-Max Threshold Skip** (`chunkMax_lt_threshold_zero`).
6. **Chunked Tie-Break Exclusive Prefix Equivalence** (`unique_partial_tie_chunk`,
   `chunk_tie_break_keep_iff`, `retained_mass_clamped_eq`): proves bit-exact equivalence
   to sequential global tie-breaking and exact `kept_eq = min(take, total_eq)` mass formula.
7. **Batch-Invariance (`rl-bitwise`) Determinism** (`splitV_row_batch_invariant`).
8. **Concrete Non-Vacuity Witness** (`splitV_nonvacuous`).
-/

namespace Sampling.SplitV
open Finset Sampling.IntegerBounds

/-! ## 1. Static Split-V Partition & Associative Integer Sums -/

/-- Static number of chunks of width `C` covering vocabulary `V` (depends ONLY on `V, C`). -/
def splitCount (V C : Nat) : Nat := (V + C - 1) / C

theorem le_splitCount_mul {V C : Nat} (hC : 0 < C) : V ≤ splitCount V C * C := by
  unfold splitCount
  cases V with
  | zero => exact Nat.zero_le _
  | succ n =>
    have h := Nat.lt_div_mul_add (a := n + C) hC
    have heq : n + 1 + C - 1 = n + C := by omega
    rw [heq]
    have hdiv : (n + C) / C * C + C > n + C := by
      have := Nat.div_add_mod (n + C) C
      have hmod : (n + C) % C < C := Nat.mod_lt _ hC
      rw [Nat.mul_comm] at this
      omega
    omega

/-- Sum of an integer array `w` over chunk `s` of width `C` clipped to `[0, V)`. -/
def chunkSum (w : Nat → Nat) (V C s : Nat) : Nat :=
  ∑ j ∈ range C, if s * C + j < V then w (s * C + j) else 0

/-- Exact partition bijection: summing `chunkSum` over `s ∈ range S` equals `∑ i ∈ range V, w i`
whenever `0 < C` and `V ≤ S * C`. -/
theorem sum_chunkSum_eq_total (w : Nat → Nat) {V C S : Nat} (hC : 0 < C) (hV : V ≤ S * C) :
    ∑ s ∈ range S, chunkSum w V C s = ∑ i ∈ range V, w i := by
  unfold chunkSum
  rw [← Finset.sum_product']
  let f : Nat × Nat → Nat := fun p => p.1 * C + p.2
  have h1 :
      ∑ p ∈ range S ×ˢ range C, (if f p < V then w (f p) else 0) =
        ∑ p ∈ (range S ×ˢ range C).filter (fun p => f p < V), w (f p) := by
    rw [Finset.sum_filter]
  rw [h1]
  refine Finset.sum_bij (fun p _ => f p) ?_ ?_ ?_ ?_
  · intro p hp
    exact Finset.mem_range.mpr (Finset.mem_filter.mp hp).2
  · intro p₁ hp₁ p₂ hp₂ heq
    have hlt₁ : p₁.2 < C := Finset.mem_range.mp (Finset.mem_product.mp (Finset.mem_filter.mp hp₁).1).2
    have hlt₂ : p₂.2 < C := Finset.mem_range.mp (Finset.mem_product.mp (Finset.mem_filter.mp hp₂).1).2
    have hdiv₁ : (p₁.1 * C + p₁.2) / C = p₁.1 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hC, Nat.div_eq_of_lt hlt₁, Nat.zero_add]
    have hdiv₂ : (p₂.1 * C + p₂.2) / C = p₂.1 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hC, Nat.div_eq_of_lt hlt₂, Nat.zero_add]
    have hmod₁ : (p₁.1 * C + p₁.2) % C = p₁.2 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlt₁]
    have hmod₂ : (p₂.1 * C + p₂.2) % C = p₂.2 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlt₂]
    dsimp only [f] at heq
    exact Prod.ext (by rw [← hdiv₁, heq, hdiv₂]) (by rw [← hmod₁, heq, hmod₂])
  · intro i hi
    have hiV : i < V := Finset.mem_range.mp hi
    have hq : i / C < S := Nat.div_lt_of_lt_mul (lt_of_lt_of_le hiV (by rwa [Nat.mul_comm]))
    have hr : i % C < C := Nat.mod_lt i hC
    have hrecon : i / C * C + i % C = i := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod i C
    refine ⟨(i / C, i % C), Finset.mem_filter.mpr
      ⟨Finset.mem_product.mpr ⟨Finset.mem_range.mpr hq, Finset.mem_range.mpr hr⟩, ?_⟩, ?_⟩
    · dsimp only [f]; rw [hrecon]; exact hiV
    · dsimp only [f]; exact hrecon
  · intro p _; rfl

/-- Zero `uint32` wrap at every chunk and every prefix whenever the total fits in `uint32`. -/
theorem chunkPrefix_no_wrap (w : Nat → Nat) {V C S k : Nat} (hC : 0 < C) (hV : V ≤ S * C)
    (hk : k ≤ S) (hfit : ∑ i ∈ range V, w i < 2 ^ 32) :
    (∑ s ∈ range k, chunkSum w V C s) < 2 ^ 32 ∧
      (∑ s ∈ range k, chunkSum w V C s) % 2 ^ 32 = ∑ s ∈ range k, chunkSum w V C s := by
  have hle : ∑ s ∈ range k, chunkSum w V C s ≤ ∑ s ∈ range S, chunkSum w V C s :=
    Finset.sum_le_sum_of_subset (Finset.range_mono hk)
  rw [sum_chunkSum_eq_total w hC hV] at hle
  have hlt : ∑ s ∈ range k, chunkSum w V C s < 2 ^ 32 := lt_of_le_of_lt hle hfit
  exact ⟨hlt, Nat.mod_eq_of_lt hlt⟩

theorem chunkSum_no_wrap (w : Nat → Nat) {V C S s : Nat} (hC : 0 < C) (hV : V ≤ S * C)
    (hs : s < S) (hfit : ∑ i ∈ range V, w i < 2 ^ 32) :
    chunkSum w V C s < 2 ^ 32 := by
  have hle : chunkSum w V C s ≤ ∑ s' ∈ range S, chunkSum w V C s' :=
    Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr hs)
  rw [sum_chunkSum_eq_total w hC hV] at hle
  exact lt_of_le_of_lt hle hfit

/-- Deterministic `uint32` fold across `s = 0..S-1` equals the exact natural sum with zero wrap. -/
def foldU32 (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => (foldU32 f n + f n) % 2 ^ 32

theorem foldU32_eq_sum (f : Nat → Nat) (n : Nat) (hfit : ∑ i ∈ range n, f i < 2 ^ 32) :
    foldU32 f n = ∑ i ∈ range n, f i := by
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [Finset.sum_range_succ] at hfit ⊢
    rw [foldU32, ih (by omega), Nat.mod_eq_of_lt hfit]

/-- `P`-way warp-group privatized histogram merge (e.g. `P = 2` or `P = 4` in `radix_hist_chunk`
digit 0) followed by cross-split `s = 0..S-1` `uint32` sum equals the exact global bucket sum. -/
theorem privatized_hist_merge_exact {S P : Nat} (priv : Nat → Nat → Nat)
    (hfit : ∑ s ∈ range S, ∑ p ∈ range P, priv s p < 2 ^ 32) :
    foldU32 (fun s => foldU32 (fun p => priv s p) P) S =
      ∑ s ∈ range S, ∑ p ∈ range P, priv s p := by
  have hinner : ∀ s < S, foldU32 (fun p => priv s p) P = ∑ p ∈ range P, priv s p := by
    intro s hs
    apply foldU32_eq_sum
    have hle : ∑ p ∈ range P, priv s p ≤ ∑ s' ∈ range S, ∑ p ∈ range P, priv s' p :=
      Finset.single_le_sum (f := fun s' => ∑ p ∈ range P, priv s' p)
        (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr hs)
    exact lt_of_le_of_lt hle hfit
  have hfold_eq : ∀ k ≤ S, foldU32 (fun s => foldU32 (fun p => priv s p) P) k =
      foldU32 (fun s => ∑ p ∈ range P, priv s p) k := by
    intro k hk
    induction k with
    | zero => rfl
    | succ m ih =>
      simp only [foldU32, ih (by omega), hinner m (by omega)]
  rw [hfold_eq S (le_refl S)]
  exact foldU32_eq_sum _ S hfit

/-! ## 2. Per-Group Partial Totals Equivalence (Target `part_p` & Draft `part_q`) -/

/-- Partial group total for group `g < G` accumulated inside chunk `s` of width `C = q * G`. -/
def chunkGroupTotal (w : Nat → Nat) (V G q s g : Nat) : Nat :=
  ∑ t ∈ range q, if g + (s * q + t) * G < V then w (g + (s * q + t) * G) else 0

/-- Full-vocabulary group total for group `g < G` across `S * q` strided slots. -/
def fullGroupTotal (w : Nat → Nat) (V G totalSlots g : Nat) : Nat :=
  ∑ slot ∈ range totalSlots, if g + slot * G < V then w (g + slot * G) else 0

/-- **Bit-Exact Group-Totals Invariance**:
Summing Split-V per-chunk group totals `chunkGroupTotal w V G q s g` over `s = 0..S-1`
produces the **exact same** integer group total as single-CTA `totals[g]` for every group `g`.
Hence all downstream `TwoLevel`, `FixedSelection`, `Packing`, `Bridge`, and `Marginal`
theorems hold verbatim for both `part_p` (ordinary/target) and `part_q` (draft verify)! -/
theorem sum_chunkGroupTotal_eq_fullGroupTotal (w : Nat → Nat) (V G q S g : Nat) (hq : 0 < q) :
    ∑ s ∈ range S, chunkGroupTotal w V G q s g = fullGroupTotal w V G (S * q) g := by
  unfold chunkGroupTotal fullGroupTotal
  rw [← Finset.sum_product']
  refine Finset.sum_bij (fun p _ => p.1 * q + p.2) ?_ ?_ ?_ ?_
  · intro p hp
    obtain ⟨hs, ht⟩ := Finset.mem_product.mp hp
    have hs' : p.1 < S := Finset.mem_range.mp hs
    have ht' : p.2 < q := Finset.mem_range.mp ht
    have hmul : (p.1 + 1) * q ≤ S * q := Nat.mul_le_mul_right q (by omega)
    rw [Nat.add_mul, Nat.one_mul] at hmul
    exact Finset.mem_range.mpr (by omega)
  · intro p₁ hp₁ p₂ hp₂ heq
    have ht₁ : p₁.2 < q := Finset.mem_range.mp (Finset.mem_product.mp hp₁).2
    have ht₂ : p₂.2 < q := Finset.mem_range.mp (Finset.mem_product.mp hp₂).2
    have hd₁ : (p₁.1 * q + p₁.2) / q = p₁.1 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hq, Nat.div_eq_of_lt ht₁, Nat.zero_add]
    have hd₂ : (p₂.1 * q + p₂.2) / q = p₂.1 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hq, Nat.div_eq_of_lt ht₂, Nat.zero_add]
    have hm₁ : (p₁.1 * q + p₁.2) % q = p₁.2 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ht₁]
    have hm₂ : (p₂.1 * q + p₂.2) % q = p₂.2 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ht₂]
    exact Prod.ext (by rw [← hd₁, heq, hd₂]) (by rw [← hm₁, heq, hm₂])
  · intro slot hslot
    have hlt : slot < S * q := Finset.mem_range.mp hslot
    have hdiv : slot / q < S := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hmod : slot % q < q := Nat.mod_lt slot hq
    refine ⟨(slot / q, slot % q),
      Finset.mem_product.mpr ⟨Finset.mem_range.mpr hdiv, Finset.mem_range.mpr hmod⟩, ?_⟩
    rw [Nat.mul_comm]; exact Nat.div_add_mod slot q
  · intro p _; rfl

/-! ## 3. Chunked Online-Softmax Exact Real Identity -/

/-- Exact real-valued chunk exp-sum relative to chunk shift `m s`. -/
def chunkExpSum (x : Nat → ℝ) (m : Nat → ℝ) (inv : ℝ) (V C s : Nat) : ℝ :=
  ∑ j ∈ range C, if s * C + j < V then Real.exp ((x (s * C + j) - m s) * inv) else 0

/-- **Chunked Online-Softmax Exact Real Identity**:
Re-scaling each chunk's exp-sum by `exp((m s - M) * inv)` and summing across `s = 0..S-1`
equals the exact full-vocabulary shifted exp-sum `∑ i < V, exp((x i - M) * inv)`.
Finite-precision FP32 rounding of `M` and `offset = -log(total)` is then bounded directly
by `Sampling.ErrorBudget.row_bound`. -/
theorem chunk_online_softmax_exact (x : Nat → ℝ) (m : Nat → ℝ) (M inv : ℝ)
    {V C S : Nat} (hC : 0 < C) (hV : V ≤ S * C) :
    ∑ s ∈ range S, Real.exp ((m s - M) * inv) * chunkExpSum x m inv V C s =
      ∑ i ∈ range V, Real.exp ((x i - M) * inv) := by
  have hstep : ∀ s, Real.exp ((m s - M) * inv) * chunkExpSum x m inv V C s =
      ∑ j ∈ range C, if s * C + j < V then Real.exp ((x (s * C + j) - M) * inv) else 0 := by
    intro s
    unfold chunkExpSum
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    split
    · rw [← Real.exp_add]; congr 1; ring
    · simp
  simp_rw [hstep]
  rw [← Finset.sum_product']
  let f : Nat × Nat → Nat := fun p => p.1 * C + p.2
  have h1 :
      ∑ p ∈ range S ×ˢ range C, (if f p < V then Real.exp ((x (f p) - M) * inv) else 0) =
        ∑ p ∈ (range S ×ˢ range C).filter (fun p => f p < V),
          Real.exp ((x (f p) - M) * inv) := by
    rw [Finset.sum_filter]
  rw [h1]
  refine Finset.sum_bij (fun p _ => f p) ?_ ?_ ?_ ?_
  · intro p hp
    exact Finset.mem_range.mpr (Finset.mem_filter.mp hp).2
  · intro p₁ hp₁ p₂ hp₂ heq
    have hlt₁ : p₁.2 < C := Finset.mem_range.mp (Finset.mem_product.mp (Finset.mem_filter.mp hp₁).1).2
    have hlt₂ : p₂.2 < C := Finset.mem_range.mp (Finset.mem_product.mp (Finset.mem_filter.mp hp₂).1).2
    have hdiv₁ : (p₁.1 * C + p₁.2) / C = p₁.1 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hC, Nat.div_eq_of_lt hlt₁, Nat.zero_add]
    have hdiv₂ : (p₂.1 * C + p₂.2) / C = p₂.1 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hC, Nat.div_eq_of_lt hlt₂, Nat.zero_add]
    have hmod₁ : (p₁.1 * C + p₁.2) % C = p₁.2 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlt₁]
    have hmod₂ : (p₂.1 * C + p₂.2) % C = p₂.2 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlt₂]
    dsimp only [f] at heq
    exact Prod.ext (by rw [← hdiv₁, heq, hdiv₂]) (by rw [← hmod₁, heq, hmod₂])
  · intro i hi
    have hiV : i < V := Finset.mem_range.mp hi
    have hq : i / C < S := Nat.div_lt_of_lt_mul (lt_of_lt_of_le hiV (by rwa [Nat.mul_comm]))
    have hr : i % C < C := Nat.mod_lt i hC
    have hrecon : i / C * C + i % C = i := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod i C
    refine ⟨(i / C, i % C), Finset.mem_filter.mpr
      ⟨Finset.mem_product.mpr ⟨Finset.mem_range.mpr hq, Finset.mem_range.mpr hr⟩, ?_⟩, ?_⟩
    · dsimp only [f]; rw [hrecon]; exact hiV
    · dsimp only [f]; exact hrecon
  · intro p _; rfl

/-! ## 4. `-22.0` Exp-Skip Soundness Under `ex2.approx` Error -/

/-- Lower bound `65 / 24 ≤ exp 1` from the 5-term Taylor sum `1 + 1 + 1/2 + 1/6 + 1/24`. -/
private theorem exp_one_ge_65_div_24 : (65 / 24 : ℝ) ≤ Real.exp 1 := by
  have h := Real.sum_le_exp_of_nonneg (show (0 : ℝ) ≤ 1 by norm_num) 5
  have hsum : (∑ i ∈ range 5, (1 : ℝ) ^ i / (i.factorial : ℝ)) = 65 / 24 := by
    simp [Finset.sum_range_succ, Nat.factorial]
    norm_num
  linarith

/-- `exp(-22) * 2^31 < 2/3` (in fact `≈ 0.599`), leaving >50% headroom for `ex2.approx`. -/
theorem exp_neg22_mul_scale_lt_two_thirds :
    Real.exp (-22 : ℝ) * (2 ^ 31 : ℝ) < (2 / 3 : ℝ) := by
  have h22 : ((65 / 24 : ℝ) ^ 22) ≤ Real.exp 22 := by
    have hpow := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 65 / 24) exp_one_ge_65_div_24 22
    rw [← Real.exp_natCast_mul] at hpow
    simpa using hpow
  have hnum : (3 / 2 : ℝ) * (2 ^ 31 : ℝ) < (65 / 24 : ℝ) ^ 22 := by norm_num
  have hexp_pos : (0 : ℝ) < Real.exp 22 := Real.exp_pos 22
  have hlt : (3 / 2 : ℝ) * (2 ^ 31 : ℝ) < Real.exp 22 := lt_of_lt_of_le hnum h22
  rw [Real.exp_neg]
  have hinv : (Real.exp 22)⁻¹ * (2 ^ 31 : ℝ) = (2 ^ 31 : ℝ) / Real.exp 22 := by ring
  rw [hinv, div_lt_iff₀ hexp_pos]
  linarith

/-- **Exact `-22.0` Exp-Skip Soundness (with 50% `ex2.approx` Margin)**:
Whenever `z ≤ -22` and `0 ≤ y ≤ (3/2) * exp(z)` (covering exact `Real.exp` and hardware
`ex2.approx.f32` with >50% headroom), `y * 2^31 < 1` so `⌊y * 2^31⌋ = 0`.
Skipping `exp` and `masses[bucket] += weight` in `radix_hist_chunk` (while keeping
`counts[bucket] += 1` unconditional!) changes ZERO histogram mass bits. -/
theorem exp_skip_mass_zero_approx {z y : ℝ} (hz : z ≤ -22)
    (_hy_lo : 0 ≤ y) (hy_hi : y ≤ (3 / 2 : ℝ) * Real.exp z) :
    y * (2 ^ 31 : ℝ) < 1 ∧ Nat.floor (y * (2 ^ 31 : ℝ)) = 0 := by
  have hexp : Real.exp z ≤ Real.exp (-22 : ℝ) := Real.exp_le_exp.mpr hz
  have hy_bound : y * (2 ^ 31 : ℝ) < 1 := by
    have h1 : y * (2 ^ 31 : ℝ) ≤ (3 / 2 : ℝ) * (Real.exp (-22 : ℝ) * (2 ^ 31 : ℝ)) := by
      have := mul_le_mul_of_nonneg_right (hy_hi.trans (mul_le_mul_of_nonneg_left hexp (by norm_num)))
        (by positivity : (0 : ℝ) ≤ 2 ^ 31)
      linarith
    have h2 := exp_neg22_mul_scale_lt_two_thirds
    linarith
  exact ⟨hy_bound, Nat.floor_eq_zero.mpr hy_bound⟩

/-! ## 5. Chunk-Max Threshold Skip Lemma -/

/-- If every valid entry `i` in chunk `s` satisfies `x i ≤ m_s` and `m_s < thr`, then
chunk `s` contributes `0` strictly-above mass, `0` ties, and `0` kept probabilities. -/
theorem chunkMax_lt_threshold_zero (x p : Nat → ℝ) {V C s : Nat} {m_s thr : ℝ}
    (hmax : ∀ j < C, s * C + j < V → x (s * C + j) ≤ m_s) (hlt : m_s < thr) :
    (∀ j < C, s * C + j < V → x (s * C + j) < thr) ∧
    (∑ j ∈ range C, if s * C + j < V ∧ x (s * C + j) > thr then p (s * C + j) else 0) = 0 ∧
    (∑ j ∈ range C, if s * C + j < V ∧ x (s * C + j) = thr then (1 : Nat) else 0) = 0 := by
  have hall : ∀ j < C, s * C + j < V → x (s * C + j) < thr := fun j hj hltV =>
    lt_of_le_of_lt (hmax j hj hltV) hlt
  refine ⟨hall, ?_, ?_⟩
  · apply Finset.sum_eq_zero
    intro j hj
    have hjC : j < C := Finset.mem_range.mp hj
    split
    · rename_i hcond
      linarith [hall j hjC hcond.1]
    · rfl
  · apply Finset.sum_eq_zero
    intro j hj
    have hjC : j < C := Finset.mem_range.mp hj
    split
    · rename_i hcond
      linarith [hall j hjC hcond.1]
    · rfl

/-! ## 6. Chunked Tie-Break Exclusive Prefix Equivalence -/

/-- Number of tied indices (`isTie i = true`) inside chunk `s` of width `C` clipped to `[0, V)`. -/
def chunkTies (isTie : Nat → Bool) (V C s : Nat) : Nat :=
  chunkSum (fun i => if isTie i then 1 else 0) V C s

/-- Exclusive prefix of tie counts across chunks `0..s-1`. -/
def beforeEq (isTie : Nat → Bool) (V C s : Nat) : Nat :=
  ∑ j ∈ range s, chunkTies isTie V C j

/-- Number of ties strictly before index `i` (`j < i`). -/
def tieRankBefore (isTie : Nat → Bool) (i : Nat) : Nat :=
  ∑ j ∈ range i, if isTie j then 1 else 0

/-- Local number of ties strictly before offset `off` inside chunk `s`. -/
def localTieRank (isTie : Nat → Bool) (C s off : Nat) : Nat :=
  ∑ j ∈ range off, if isTie (s * C + j) then 1 else 0

/-- Exact decomposition: global `tieRankBefore` at `i = s * C + off < V` equals
`beforeEq s + localTieRank s off`! -/
theorem tieRankBefore_eq_beforeEq_add_local (isTie : Nat → Bool) {V C s off : Nat}
    (hC : 0 < C) (_hoff : off < C) (hiV : s * C + off < V) :
    tieRankBefore isTie (s * C + off) =
      beforeEq isTie V C s + localTieRank isTie C s off := by
  unfold tieRankBefore beforeEq chunkTies localTieRank
  have hle : s * C ≤ V := by omega
  have hfirst : ∑ j ∈ range s, chunkSum (fun k => if isTie k then 1 else 0) V C j =
      ∑ k ∈ range (s * C), if isTie k then 1 else 0 := by
    have hclip : ∀ j < s,
        chunkSum (fun k => if isTie k then 1 else 0) V C j =
          chunkSum (fun k => if isTie k then 1 else 0) (s * C) C j := by
      intro j hj
      unfold chunkSum
      apply Finset.sum_congr rfl
      intro r hr
      have hrC : r < C := Finset.mem_range.mp hr
      have hmul : (j + 1) * C ≤ s * C := Nat.mul_le_mul_right C (by omega)
      rw [Nat.add_mul, Nat.one_mul] at hmul
      have hltSC : j * C + r < s * C := by omega
      have hltV : j * C + r < V := lt_of_lt_of_le hltSC hle
      simp [hltSC, hltV]
    rw [Finset.sum_congr rfl (fun j hj => hclip j (Finset.mem_range.mp hj))]
    exact sum_chunkSum_eq_total (fun k => if isTie k then 1 else 0) hC (le_refl (s * C))
  rw [hfirst, Finset.sum_range_add]

/-- **Unique Partial Tie Chunk**:
Whenever `0 < take ≤ ∑_{s < S} chunkTies s`, there is a UNIQUE chunk `s* < S` such that
`beforeEq s* < take ∧ take ≤ beforeEq s* + chunkTies s*`. -/
theorem unique_partial_tie_chunk (isTie : Nat → Bool) {V C S take : Nat}
    (htake_pos : 0 < take)
    (htake_le : take ≤ ∑ s ∈ range S, chunkTies isTie V C s) :
    ∃! s, s < S ∧ beforeEq isTie V C s < take ∧
      take ≤ beforeEq isTie V C s + chunkTies isTie V C s := by
  have hmono : ∀ a b, a ≤ b → beforeEq isTie V C a ≤ beforeEq isTie V C b := fun a b hab =>
    Finset.sum_le_sum_of_subset (Finset.range_mono hab)
  have hstep : ∀ s, beforeEq isTie V C (s + 1) = beforeEq isTie V C s + chunkTies isTie V C s := by
    intro s; unfold beforeEq; rw [Finset.sum_range_succ]
  -- Existence by induction on S
  have hex : ∃ s, s < S ∧ beforeEq isTie V C s < take ∧
      take ≤ beforeEq isTie V C s + chunkTies isTie V C s := by
    induction S with
    | zero => simp at htake_le; omega
    | succ m ih =>
      rw [Finset.sum_range_succ] at htake_le
      by_cases hprev : take ≤ ∑ s ∈ range m, chunkTies isTie V C s
      · obtain ⟨s, hs, h1, h2⟩ := ih hprev
        exact ⟨s, by omega, h1, h2⟩
      · exact ⟨m, by omega, by unfold beforeEq; omega, by unfold beforeEq; exact htake_le⟩
  obtain ⟨s, hs, h1, h2⟩ := hex
  refine ⟨s, ⟨hs, h1, h2⟩, ?_⟩
  rintro s' ⟨_, h1', h2'⟩
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have := hmono (s' + 1) s (by omega)
    rw [hstep] at this
    omega
  · have := hmono (s + 1) s' (by omega)
    rw [hstep] at this
    omega

/-- Chunked 3-mode tie-keep predicate (`ALL` / `NONE` / `PARTIAL local_take`). -/
def chunkKeepTie (isTie : Nat → Bool) (V C take s off : Nat) : Prop :=
  isTie (s * C + off) = true ∧
    (beforeEq isTie V C s + chunkTies isTie V C s ≤ take ∨
      (beforeEq isTie V C s < take ∧
        localTieRank isTie C s off < take - beforeEq isTie V C s))

/-- **Bit-Exact Tie-Break Equivalence**:
The 3-mode Split-V tie predicate (`ALL` / `NONE` / `PARTIAL` with `local_take = take - beforeEq s`)
keeps the **exact same set of tied indices** as sequential global `tieRankBefore i < take`! -/
theorem chunk_tie_break_keep_iff (isTie : Nat → Bool) {V C take i : Nat}
    (hC : 0 < C) (hiV : i < V) :
    chunkKeepTie isTie V C take (i / C) (i % C) ↔
      (isTie i = true ∧ tieRankBefore isTie i < take) := by
  have hoff : i % C < C := Nat.mod_lt i hC
  have hrecon : i / C * C + i % C = i := by rw [Nat.mul_comm]; exact Nat.div_add_mod i C
  have hrank : tieRankBefore isTie i =
      beforeEq isTie V C (i / C) + localTieRank isTie C (i / C) (i % C) := by
    conv_lhs => rw [← hrecon]
    exact tieRankBefore_eq_beforeEq_add_local isTie hC hoff (by rwa [hrecon])
  have hloc_lt : isTie i = true →
      localTieRank isTie C (i / C) (i % C) + 1 ≤ chunkTies isTie V C (i / C) := by
    intro hti
    unfold localTieRank chunkTies chunkSum
    have hsplit : ∑ j ∈ range (i % C + 1),
        (if i / C * C + j < V then (if isTie (i / C * C + j) then 1 else 0) else 0) ≤
        ∑ j ∈ range C,
        (if i / C * C + j < V then (if isTie (i / C * C + j) then 1 else 0) else 0) :=
      Finset.sum_le_sum_of_subset (Finset.range_mono (by omega))
    rw [Finset.sum_range_succ] at hsplit
    have hpref : ∑ j ∈ range (i % C),
        (if i / C * C + j < V then (if isTie (i / C * C + j) then 1 else 0) else 0) =
        ∑ j ∈ range (i % C), if isTie (i / C * C + j) then 1 else 0 := by
      apply Finset.sum_congr rfl
      intro j hj
      have hj' : j < i % C := Finset.mem_range.mp hj
      have hltV : i / C * C + j < V := by omega
      simp [hltV]
    rw [hpref, hrecon] at hsplit
    simp only [hiV, hti, ite_true] at hsplit
    exact hsplit
  unfold chunkKeepTie
  rw [hrecon, hrank]
  constructor
  · rintro ⟨hti, hall | ⟨hgt, hloc⟩⟩
    · have := hloc_lt hti
      exact ⟨hti, by omega⟩
    · exact ⟨hti, by omega⟩
  · rintro ⟨hti, hlt⟩
    refine ⟨hti, ?_⟩
    by_cases hall : beforeEq isTie V C (i / C) + chunkTies isTie V C (i / C) ≤ take
    · exact Or.inl hall
    · exact Or.inr ⟨by omega, by omega⟩

/-- **Clamped Kept-Tie Mass Identity (`kept_eq = min take totalEq`)**:
When all indices `i < V` with `x i = thr` share probability `p_thr`, the total retained
probability over `{i < V | x i > thr ∨ (x i = thr ∧ tieRankBefore i < take)}` equals
`(∑_{x i > thr} p i) + (min take totalEq : ℝ) * p_thr`. -/
theorem retained_mass_clamped_eq (x p : Nat → ℝ) (V take : Nat) (thr p_thr : ℝ)
    (hpt : ∀ i < V, x i = thr → p i = p_thr) :
    let isTie : Nat → Bool := fun i => decide (x i = thr)
    let totalEq : Nat := ∑ i ∈ range V, if isTie i then 1 else 0
    (∑ i ∈ range V,
      if x i > thr ∨ (x i = thr ∧ tieRankBefore isTie i < take) then p i else 0) =
    (∑ i ∈ range V, if x i > thr then p i else 0) +
      ((min take totalEq : Nat) : ℝ) * p_thr := by
  intro isTie totalEq
  -- Split into strictly-greater and kept-ties (disjoint sets)
  have hsplit : ∀ i ∈ range V,
      (if x i > thr ∨ (x i = thr ∧ tieRankBefore isTie i < take) then p i else 0) =
      (if x i > thr then p i else 0) +
      (if x i = thr ∧ tieRankBefore isTie i < take then p_thr else 0) := by
    intro i hi
    have hiV : i < V := Finset.mem_range.mp hi
    by_cases hgt : x i > thr
    · have hne : x i ≠ thr := ne_of_gt hgt
      simp [hgt, hne]
    · by_cases heq : x i = thr
      · by_cases hrk : tieRankBefore isTie i < take
        · simp [heq, hrk, hpt i hiV heq]
        · simp [heq, hrk]
      · simp [hgt, heq]
  rw [Finset.sum_congr rfl hsplit, Finset.sum_add_distrib]
  congr 1
  -- Count how many ties in range V have tieRankBefore < take: exactly min take totalEq!
  have hcard :
      ((range V).filter (fun i => x i = thr ∧ tieRankBefore isTie i < take)).card =
        min take totalEq := by
    have hgen : ∀ n,
        ((range n).filter (fun i => isTie i = true ∧ tieRankBefore isTie i < take)).card =
          min take (∑ i ∈ range n, if isTie i then 1 else 0) := by
      intro n
      induction n with
      | zero => simp
      | succ m ih =>
        rw [Finset.sum_range_succ, Finset.range_add_one, Finset.filter_insert]
        have hsum_eq : (∑ i ∈ range m, if isTie i then 1 else 0) = tieRankBefore isTie m := rfl
        by_cases hm : isTie m = true
        · simp only [hm, ite_true, true_and]
          by_cases hlt : tieRankBefore isTie m < take
          · rw [ite_eq_left hlt, Finset.card_insert_of_notMem (by simp), ih, hsum_eq]
            omega
          · rw [ite_eq_right hlt, ih, hsum_eq]
            omega
        · simp only [hm, false_and, ↓reduceIte, Bool.false_eq_true]
          exact ih
    have hfilt :
        (range V).filter (fun i => x i = thr ∧ tieRankBefore isTie i < take) =
        (range V).filter (fun i => isTie i = true ∧ tieRankBefore isTie i < take) := by
      apply Finset.filter_congr
      intro i _; simp [isTie]
    rw [hfilt]
    exact hgen V
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, hcard]

/-! ## 7. Batch-Invariance (`rl-bitwise`) Determinism -/

/-- **Row-Level `rl-bitwise` Batch-Invariance Theorem**:
When split count `S = splitCount V C` depends ONLY on static `(V, C)` (never on batch
size `B`), any multi-CTA Split-V pipeline where Stage-1 depends only on `(rowData r, s)`
and Stage-2 merges `s = 0..S-1` deterministically produces bit-identical results for
matching rows `r₁ < B₁` and `r₂ < B₂`, completely independent of `B₁` and `B₂`. -/
theorem splitV_row_batch_invariant {RowData ChunkOut RowOut : Type*}
    (V C : Nat)
    (stage1 : RowData → Nat → ChunkOut)
    (stage2 : (Nat → ChunkOut) → Nat → RowOut)
    {B₁ B₂ : Nat} (batch₁ : Fin B₁ → RowData) (batch₂ : Fin B₂ → RowData)
    (r₁ : Fin B₁) (r₂ : Fin B₂) (hrow : batch₁ r₁ = batch₂ r₂) :
    stage2 (fun s => stage1 (batch₁ r₁) s) (splitCount V C) =
      stage2 (fun s => stage1 (batch₂ r₂) s) (splitCount V C) := by
  rw [hrow]

/-! ## 8. Concrete Machine-Checked Non-Vacuity Witness -/

/-- Concrete witness instantiating `V = 163840`, `G = 2048` for BOTH `CHUNK_V = 16384 (S = 10)`
and `CHUNK_V = 8192 (S = 20)`, the `-22.0` exp-skip bound, and a 2-chunk tie-break example. -/
theorem splitV_nonvacuous :
    splitCount 163840 16384 = 10 ∧
    10 * 16384 = 163840 ∧
    splitCount 163840 8192 = 20 ∧
    20 * 8192 = 163840 ∧
    Real.exp (-22 : ℝ) * (2 ^ 31 : ℝ) < (2 / 3 : ℝ) ∧
    Nat.floor (Real.exp (-22 : ℝ) * (2 ^ 31 : ℝ)) = 0 ∧
    (let isTie : Nat → Bool := fun i => decide (i = 1 ∨ i = 2 ∨ i = 5)
     beforeEq isTie 8 4 0 = 0 ∧ beforeEq isTie 8 4 1 = 2 ∧
     chunkKeepTie isTie 8 4 3 1 1 ∧ ¬ chunkKeepTie isTie 8 4 2 1 1) := by
  refine ⟨by decide, by decide, by decide, by decide,
    exp_neg22_mul_scale_lt_two_thirds,
    (exp_skip_mass_zero_approx (le_refl _) (Real.exp_nonneg _) (by linarith [Real.exp_pos (-22 : ℝ)])).2,
    ?_⟩
  dsimp only
  have h0 : beforeEq (fun i => decide (i = 1 ∨ i = 2 ∨ i = 5)) 8 4 0 = 0 := by decide
  have h1 : beforeEq (fun i => decide (i = 1 ∨ i = 2 ∨ i = 5)) 8 4 1 = 2 := by decide
  refine ⟨h0, h1, ?_, ?_⟩
  · have hiff := chunk_tie_break_keep_iff (fun i => decide (i = 1 ∨ i = 2 ∨ i = 5))
      (V := 8) (C := 4) (take := 3) (i := 5) (by decide) (by decide)
    exact hiff.mpr ⟨by decide, by decide⟩
  · have hiff := chunk_tie_break_keep_iff (fun i => decide (i = 1 ∨ i = 2 ∨ i = 5))
      (V := 8) (C := 4) (take := 2) (i := 5) (by decide) (by decide)
    intro h
    have ⟨_, hlt⟩ := hiff.mp h
    have hrank : tieRankBefore (fun i => decide (i = 1 ∨ i = 2 ∨ i = 5)) 5 = 2 := by decide
    omega

#print axioms le_splitCount_mul
#print axioms sum_chunkSum_eq_total
#print axioms chunkPrefix_no_wrap
#print axioms chunkSum_no_wrap
#print axioms foldU32_eq_sum
#print axioms privatized_hist_merge_exact
#print axioms sum_chunkGroupTotal_eq_fullGroupTotal
#print axioms chunk_online_softmax_exact
#print axioms exp_neg22_mul_scale_lt_two_thirds
#print axioms exp_skip_mass_zero_approx
#print axioms chunkMax_lt_threshold_zero
#print axioms tieRankBefore_eq_beforeEq_add_local
#print axioms unique_partial_tie_chunk
#print axioms chunk_tie_break_keep_iff
#print axioms retained_mass_clamped_eq
#print axioms splitV_row_batch_invariant
#print axioms splitV_nonvacuous

end Sampling.SplitV
end
