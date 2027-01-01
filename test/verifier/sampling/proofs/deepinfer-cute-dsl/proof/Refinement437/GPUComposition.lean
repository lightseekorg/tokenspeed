import ScanCertificate
import Refinement437.Composition
import Refinement437.Contract856
import Refinement437.Marginal
import Refinement437.MinP
import Refinement437.Boundaries
import Refinement437.Checks

/-!
Core Layer-1 × Layer-2 End-to-End Composition for B300 `sample.rn.ptx`:
Connects `TS856.Scan.rounded_scan_certificate` (decoded `sample.rn.ptx` with
`unfused = 0 ∧ guardedUni = 0`, 256-thread two-level CTA parallel scan,
modulo draw, bisect selection, tail store window, and 349-insn CFG) directly
to `Refinement437`'s Mathlib TV-error, modular-rejection uniformity, and
cross-backend (GPU vs NPU) equivalence theorems.
-/
noncomputable section
namespace Refinement437.GPUComposition
set_option maxRecDepth 80000
set_option maxHeartbeats 12000000

open Finset
open Lachesis Lachesis.Front
open TS856 TS856.Scan
open Refinement437.ErrorBudget Refinement437.EndToEnd Refinement437.Packing
open Refinement437.SourceProof Refinement437.Extracted Refinement437.PR856

/-- Symbolic helper: length of `place G S w` is `G`. -/
theorem place_length {n : Nat} (G S : Nat) (w : Fin n → Nat) :
    (place G S w).length = G := by
  simp only [place, List.length_ofFn]

/-- Symbolic helper: every group in `place G S w` has length `S`. -/
theorem place_slot_length {n : Nat} (G S : Nat) (w : Fin n → Nat) :
    ∀ g ∈ place G S w, g.length = S := by
  intro g hg
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hg
  simp only [List.length_ofFn]

/-- Symbolic helper: zero-padding each `S`-slot group by `pad` zeros agrees with `place G (S + pad) w`
    whenever `n ≤ G * S`. -/
theorem pad_place_eq_place {n : Nat} (G S pad : Nat) (hn : n ≤ G * S) (w : Fin n → Nat) :
    (place G S w).map (fun g => g.take S ++ List.replicate pad (0 : Nat)) =
      place G (S + pad) w := by
  unfold place
  rw [List.map_ofFn]
  apply List.ext_getElem
  · simp only [List.length_ofFn]
  · intro g hg1 hg2
    simp only [List.length_ofFn] at hg1
    simp only [List.getElem_ofFn, Function.comp_apply]
    have htake : (List.ofFn fun j : Fin S => Packing.raw w (g + G * j.val)).take S =
        List.ofFn fun j : Fin S => Packing.raw w (g + G * j.val) := by
      rw [List.take_of_length_le (by simp only [List.length_ofFn]; exact le_rfl)]
    rw [htake]
    apply List.ext_getElem
    · simp only [List.length_append, List.length_ofFn, List.length_replicate]
    · intro j hj1 hj2
      simp only [List.length_ofFn] at hj2
      simp only [List.getElem_ofFn]
      by_cases hS : j < S
      · rw [List.getElem_append_left (by simp only [List.length_ofFn]; exact hS), List.getElem_ofFn]
      · rw [List.getElem_append_right (by simp only [List.length_ofFn]; omega)]
        simp only [List.length_ofFn, List.getElem_replicate]
        unfold Packing.raw
        have hmul : G * S ≤ G * j := Nat.mul_le_mul_left G (by omega)
        have hge : ¬ (g + G * j < n) := by omega
        simp only [hge, ↓reduceDIte]

/-- Symbolic cell lookup inside `place G S w`. -/
theorem place_cell_eq {n : Nat} (G S : Nat) (w : Fin n → Nat)
    (hG : 0 < G) (hn : n ≤ S * G) (i : Fin n) :
    ∃ g, (place G S w)[i.val % G]? = some g ∧ g[i.val / G]? = some (w i) := by
  have hg : i.val % G < G := Nat.mod_lt i.val hG
  have hs : i.val / G < S := (Nat.div_lt_iff_lt_mul hG).mpr (lt_of_lt_of_le i.isLt hn)
  refine ⟨List.ofFn (fun j : Fin S => Packing.raw w (i.val % G + G * j.val)), ?_, ?_⟩
  · simp only [place, List.getElem?_ofFn, hg, ↓reduceDIte]
  · simp only [List.getElem?_ofFn, hs, ↓reduceDIte, Nat.mod_add_div, Packing.raw, i.isLt]

/-- For any vocabulary `n ≤ 163840 = 2048 * 80`, zero-padding each 80-slot group
    to 128 slots (`TS856.Scan.fill`) yields the exact same table as `Packing.place 2048 128`. -/
theorem fill_place_80_eq_place_128 {n : Nat} (hn : n ≤ 163840) (w : Fin n → Nat) :
    TS856.Scan.fill (place 2048 80 w) = place 2048 128 w := by
  have h := pad_place_eq_place 2048 80 48 (by omega) w
  have hfn : (fun g : List Nat => g.take 80 ++ List.replicate 48 (0 : Nat)) = TS856.Scan.zeroPad := rfl
  have hsum : (80 + 48 : Nat) = 128 := rfl
  rw [hfn, hsum] at h
  exact h

/-- `place 2048 80 w` satisfies `TS856.Scan.Row` whenever its total mass lies in `(0, 2^32)`. -/
theorem place_2048_80_row {n : Nat} (w : Fin n → Nat)
    (hpos : 0 < Refinement437.Layout.total (place 2048 80 w))
    (hfit : Refinement437.Layout.total (place 2048 80 w) < 2 ^ 32) :
    TS856.Scan.Row (place 2048 80 w) :=
  ⟨place_length 2048 80 w, place_slot_length 2048 80 w, hpos, hfit⟩

/-- `convert x = x` for every 32-bit unsigned draw `x < 2^32`. -/
theorem convert_eq_self {x : Nat} (hx : x < 2 ^ 32) : TS856.Scan.convert x = x := by
  change (x % 2 ^ 64) % 2 ^ 32 = x
  rw [Nat.mod_eq_of_lt (by omega : x < 2 ^ 64), Nat.mod_eq_of_lt hx]

/-- Exact preimage multiplicity of modular reduction `x ↦ x % Z` on `[0, cutoff M Z)`
    for any modulus bound `Z ≤ M ≤ 2^32` (covers both `M = 2^32` in `Contract856` and
    `M = 2^32 - 1` in B300 PTX `PhiloxBounds.cutoff` at PC 5655–5658). -/
theorem occurrences_mod_cutoff (g : Nat → Option Nat) (M Z id : Nat)
    (hpos : 0 < Z) (hZM : Z ≤ M) (hM : M ≤ 2 ^ 32) :
    occurrences (fun x => g (TS856.Scan.convert x % Z)) (cutoff M Z) id =
      (M / Z) * occurrences g Z id := by
  unfold occurrences
  let q := M / Z
  let S := (Finset.range Z).filter fun r => g r = some id
  let T := (Finset.range (cutoff M Z)).filter fun x =>
    g (TS856.Scan.convert x % Z) = some id
  change T.card = q * S.card
  have hbij : T.card = (Finset.range q ×ˢ S).card := by
    refine Finset.card_bij (fun x _ => (x / Z, x % Z)) ?_ ?_ ?_
    · intro x hx
      obtain ⟨hxlt, hxg⟩ := Finset.mem_filter.mp hx
      have hxlt' : x < cutoff M Z := Finset.mem_range.mp hxlt
      have hcut_le : cutoff M Z ≤ M := (positive_cut M Z hpos hZM).2
      have hconv : TS856.Scan.convert x = x := convert_eq_self (by omega)
      rw [hconv] at hxg
      have hr : x % Z < Z := Nat.mod_lt x hpos
      have hq : x / Z < q := by
        have hres := (residue M Z x (x % Z) hpos hr).mp ⟨hxlt', rfl⟩
        obtain ⟨j, hj, heq⟩ := hres
        have hdiv : x / Z = j := by
          rw [heq, Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hpos,
            Nat.div_eq_of_lt hr, Nat.zero_add]
        rw [hdiv]
        exact hj
      exact Finset.mem_product.mpr ⟨Finset.mem_range.mpr hq,
        Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hr, hxg⟩⟩
    · intro x _ y _ hxy
      have hd : x / Z = y / Z := (Prod.mk.inj hxy).1
      have hm : x % Z = y % Z := (Prod.mk.inj hxy).2
      rw [← Nat.div_add_mod x Z, ← Nat.div_add_mod y Z, hd, hm]
    · intro p hp
      obtain ⟨hj, hrS⟩ := Finset.mem_product.mp hp
      obtain ⟨hr, hgr⟩ := Finset.mem_filter.mp hrS
      have hj' : p.1 < q := Finset.mem_range.mp hj
      have hr' : p.2 < Z := Finset.mem_range.mp hr
      let x := p.1 * Z + p.2
      have hx_res := (residue M Z x p.2 hpos hr').mpr ⟨p.1, hj', rfl⟩
      have hcut_le : cutoff M Z ≤ M := (positive_cut M Z hpos hZM).2
      have hconv : TS856.Scan.convert x = x := convert_eq_self (by omega)
      refine ⟨x, Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hx_res.1, ?_⟩, ?_⟩
      · rw [hconv, hx_res.2]; exact hgr
      · apply Prod.ext
        · change (p.1 * Z + p.2) / Z = p.1
          rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hpos,
            Nat.div_eq_of_lt hr', Nat.zero_add]
        · exact hx_res.2
  rw [hbij, Finset.card_product, Finset.card_range]

/-- Modular rejection (`x ∈ [0, cutoff M Z)`) preserves exact event probabilities
    without bias for every event `s : Finset (Fin n)` and any `Z ≤ M ≤ 2^32`. -/
theorem chance_mod_cutoff {n : Nat} (g : Nat → Option Nat) (M Z : Nat)
    (hpos : 0 < Z) (hZM : Z ≤ M) (hM : M ≤ 2 ^ 32) (s : Finset (Fin n)) :
    chance (fun x => g (TS856.Scan.convert x % Z)) (cutoff M Z) s =
      chance g Z s := by
  unfold chance
  have hqpos : (0 : ℝ) < (M / Z : Nat) := by
    exact_mod_cast Nat.div_pos hZM hpos
  have hcut : (cutoff M Z : ℝ) = ((M / Z : Nat) : ℝ) * (Z : ℝ) := by
    unfold cutoff
    push_cast
    rfl
  have hnum : (∑ i ∈ s, (occurrences (fun x => g (TS856.Scan.convert x % Z))
      (cutoff M Z) i.val : ℝ)) =
      ((M / Z : Nat) : ℝ) * (∑ i ∈ s, (occurrences g Z i.val : ℝ)) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [occurrences_mod_cutoff g M Z i.val hpos hZM hM, Nat.cast_mul]
  rw [hnum, hcut, mul_div_mul_left _ _ hqpos.ne']

/-- Abstract-table helper (keeps `rows` and `gpu128` opaque so Lean never unfolds `List.ofFn 2048`):
    connects `TS856.Scan.algorithm rounded.program` to `EndToEnd.chance` on both `[0, cutoff (2^32) Z)`
    and `[0, Z)`. -/
theorem gpu_algorithm_law_abstract {n : Nat}
    (a : Fin n → Atom) (rows gpu128 : _root_.TwoLevel.Groups)
    (hrow : TS856.Scan.Row rows)
    (hfill : TS856.Scan.fill rows = gpu128)
    (hlen : gpu128.length = 2048)
    (hZ128 : Refinement437.Layout.total gpu128 = Refinement437.Layout.total rows)
    (hok : LayoutOK a gpu128)
    (bank : Bank) (base : Nat) (space : base + 8228 ≤ 2 ^ 32) (old tmp : Memory)
    (s : Finset (Fin n)) :
    let Z := Refinement437.Layout.total rows
    chance (fun x => algorithm rounded.program bank rows base x old tmp) (cutoff (2 ^ 32 - 1) Z) s =
      (∑ i ∈ s, machineMass (a i)) / (∑ i, machineMass (a i)) ∧
    chance (fun x => algorithm rounded.program bank rows base x old tmp) (cutoff (2 ^ 32) Z) s =
      (∑ i ∈ s, machineMass (a i)) / (∑ i, machineMass (a i)) ∧
    chance (fun r => algorithm rounded.program bank rows base r old tmp) Z s =
      (∑ i ∈ s, machineMass (a i)) / (∑ i, machineMass (a i)) := by
  dsimp only
  set Z := Refinement437.Layout.total rows
  have hZpos : 0 < Z := hrow.nonzero
  have hZfit : Z < 2 ^ 32 := hrow.fits
  have halg_x : ∀ x : Nat, algorithm rounded.program bank rows base x old tmp =
      _root_.TwoLevel.token 2048 (_root_.FixedSelection.draw gpu128 (convert x % Z)) := by
    intro x
    rw [← hfill]
    exact (rounded_result bank hrow base x space old tmp).1
  let g := fun r => _root_.TwoLevel.token 2048 (_root_.FixedSelection.draw gpu128 r)
  have hg_law : chance g Z s = (∑ i ∈ s, machineMass (a i)) / (∑ i, machineMass (a i)) := by
    rw [← hZ128]
    exact EndToEnd.law a hok g (fun r _ => by simp only [g, hlen]) s
  have hdirect : chance (fun r => algorithm rounded.program bank rows base r old tmp) Z s =
      chance g Z s := by
    unfold chance occurrences
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    congr 1
    apply congrArg Finset.card
    apply Finset.filter_congr
    intro r hr
    have hrZ : r < Z := Finset.mem_range.mp hr
    have hmod : convert r % Z = r := by
      rw [convert_eq_self (lt_trans hrZ hZfit), Nat.mod_eq_of_lt hrZ]
    dsimp only
    rw [halg_x r, hmod]
  have hf : (fun x => algorithm rounded.program bank rows base x old tmp) =
      (fun x => g (convert x % Z)) := funext halg_x
  have hcut_ptx : chance (fun x => algorithm rounded.program bank rows base x old tmp)
      (cutoff (2 ^ 32 - 1) Z) s = chance g Z s := by
    rw [hf]
    exact chance_mod_cutoff g (2 ^ 32 - 1) Z hZpos (by omega) (by decide) s
  have hcut : chance (fun x => algorithm rounded.program bank rows base x old tmp)
      (cutoff (2 ^ 32) Z) s = chance g Z s := by
    rw [hf]
    exact chance_mod_cutoff g (2 ^ 32) Z hZpos (by omega) le_rfl s
  exact ⟨hcut_ptx.trans hg_law, hcut.trans hg_law, hdirect.trans hg_law⟩

/-- Abstract-table core of the GPU ordinary end-to-end theorem. Keeping `rows`, `gpu128`,
    `npu128` as variables prevents Lean from ever unfolding `List.ofFn 2048`. -/
theorem gpu_ordinary_core {n : Nat}
    (a : Fin n → Atom) (rows gpu128 npu128 : _root_.TwoLevel.Groups)
    (m β c B eb : ℝ) (inv : |B - β| ≤ eb) (valid : ∀ i, Valid m c B (a i))
    (small : ∑ i, budget m β c B eb (a i) < ∑ i, idealMass m β c (a i))
    (hrow : TS856.Scan.Row rows)
    (hfill : TS856.Scan.fill rows = gpu128)
    (hlen : gpu128.length = 2048)
    (hZ128 : Refinement437.Layout.total gpu128 = Refinement437.Layout.total rows)
    (hnpu_eq : npu128 = gpu128)
    (hok128 : LayoutOK a gpu128)
    (hdepth128 : ∀ g ∈ gpu128, g.length ≤ 2 ^ 7)
    (bank : Bank) (base : Nat) (space : base + 8228 ≤ 2 ^ 32) (old tmp : Memory) :
    let Z := Refinement437.Layout.total rows
    decodeKernelText rounded = .ok rounded.program ∧
    rounded.program.warned.unfused = 0 ∧
    rounded.program.warned.guardedUni = 0 ∧
    0 < Z ∧ Z < 2 ^ 32 ∧
    Refinement437.Layout.total gpu128 = Z ∧
    Refinement437.Layout.total npu128 = Z ∧
    (∀ x : Nat, algorithm rounded.program bank rows base x old tmp =
      _root_.TwoLevel.token 2048 (_root_.FixedSelection.draw gpu128 (convert x % Z))) ∧
    (∀ x : Nat, ∃ id < 163840, algorithm rounded.program bank rows base x old tmp = some id) ∧
    (∀ r < Z, algorithm rounded.program bank rows base r old tmp = cudaSelect gpu128 r ∧
      algorithm rounded.program bank rows base r old tmp = npuSelect 7 npu128 r) ∧
    window rounded.program 5911 6 = tailCode ∧
    (window rounded.program 5569 349).map Flow.kind =
      (List.range 349).map (fun i => Flow.expected (5569 + i)) ∧
    (∀ s : Finset (Fin n),
      chance (fun x => algorithm rounded.program bank rows base x old tmp) (cutoff (2 ^ 32 - 1) Z) s =
        chance (fun r => algorithm rounded.program bank rows base r old tmp) Z s ∧
      chance (fun x => algorithm rounded.program bank rows base x old tmp) (cutoff (2 ^ 32) Z) s =
        chance (fun r => algorithm rounded.program bank rows base r old tmp) Z s ∧
      chance (fun r => algorithm rounded.program bank rows base r old tmp) Z s =
        chance (npuSelect 7 npu128) Z s ∧
      |chance (fun x => algorithm rounded.program bank rows base x old tmp) (cutoff (2 ^ 32 - 1) Z) s -
        (∑ i ∈ s, idealMass m β c (a i)) / (∑ i, idealMass m β c (a i))| ≤
        (∑ i, budget m β c B eb (a i)) / (∑ i, idealMass m β c (a i))) := by
  dsimp only
  set Z := Refinement437.Layout.total rows
  have hZpos : 0 < Z := hrow.nonzero
  have hZfit : Z < 2 ^ 32 := hrow.fits
  have hZnpu : Refinement437.Layout.total npu128 = Z := by rw [hnpu_eq]; exact hZ128
  have halg_x : ∀ x : Nat, algorithm rounded.program bank rows base x old tmp =
      _root_.TwoLevel.token 2048 (_root_.FixedSelection.draw gpu128 (convert x % Z)) := by
    intro x
    rw [← hfill]
    exact (rounded_result bank hrow base x space old tmp).1
  have hrange_x : ∀ x : Nat, ∃ id < 163840,
      algorithm rounded.program bank rows base x old tmp = some id :=
    fun x => (rounded_result bank hrow base x space old tmp).2
  have hpt : ∀ r < Z, algorithm rounded.program bank rows base r old tmp = cudaSelect gpu128 r ∧
      algorithm rounded.program bank rows base r old tmp = npuSelect 7 npu128 r := by
    intro r hr
    have hlt128 : r < (gpu128.map List.sum).sum := by rw [← hZ128] at hr; exact hr
    have href := selector_refinement gpu128 r 7 hlt128 hdepth128
    rw [hlen] at href
    have hmod : convert r % Z = r := by
      rw [convert_eq_self (lt_trans hr hZfit), Nat.mod_eq_of_lt hr]
    refine ⟨by rw [halg_x r, hmod, href.1], by rw [hnpu_eq, halg_x r, hmod, href.2]⟩
  have hbound := row_bound a m β c B eb inv valid small
  refine ⟨rounded.decoded, explicit_marks.1, explicit_marks.2.1,
    hZpos, hZfit, hZ128, hZnpu, halg_x, hrange_x, hpt,
    tail_rounded, flow_decoded_rounded, ?_⟩
  intro s
  obtain ⟨hcut_ptx, hcut_law, hdir_law⟩ :=
    gpu_algorithm_law_abstract a rows gpu128 hrow hfill hlen hZ128 hok128 bank base space old tmp s
  have hnpu_law : chance (npuSelect 7 npu128) Z s =
      (∑ i ∈ s, machineMass (a i)) / (∑ i, machineMass (a i)) := by
    rw [hnpu_eq, ← hZ128]
    exact EndToEnd.law a hok128 (npuSelect 7 gpu128)
      (fun r hr => (selector_refinement gpu128 r 7 hr hdepth128).2) s
  exact ⟨hcut_ptx.trans hdir_law.symm, hcut_law.trans hdir_law.symm, hdir_law.trans hnpu_law.symm,
    by rw [hcut_ptx]; exact hbound.2 s⟩

/--
**Layer-1 × Layer-2 End-to-End GPU Ordinary Sampling Theorem (`sample.rn.ptx`)**:
Starting from observed finite intermediates `a` with binary32 encodings `u` and
explicit ideal/kept masks over any vocabulary `n ≤ 163840`:
1. `sample.rn.ptx` (`rounded`) decodes cleanly in Lachesis with zero unmarked FP
   rounding warnings (`unfused = 0 ∧ guardedUni = 0`).
2. The actual B300 256-thread CTA two-level scan + modulo draw + bisect algorithm
   (`TS856.Scan.algorithm rounded.program`) returns a valid in-range token `< 163840`,
   matches `cudaSelect` and `npuSelect 7` pointwise on `[0, Z)`, and binds the tail
   store window (PC 5911–5916) and full 349-insn CFG (PC 5569–5917).
3. Over `[0, Z)`, the exact PTX Philox rejection-modulo domain `[0, cutoff (2^32 - 1) Z)`,
   and the `2^32` rejection-modulo domain `[0, cutoff (2^32) Z)`, the GPU kernel's exact
   event probability deviates from the real-valued ideal softmax law by at most
   `(∑ budget) / (∑ idealMass)` in TV, and equals the NPU two-level selector law on every
   event `s : Finset (Fin n)`.
-/
theorem gpu_ordinary_end_to_end {n : Nat} (hn : n ≤ 163840)
    (a : Fin n → Atom) (u : Fin n → Nat)
    (enc : ∀ i, Binary32Unit (u i) ∧ (a i).p = Packing.val (u i))
    (m β c B eb : ℝ) (inv : |B - β| ≤ eb) (valid : ∀ i, Valid m c B (a i))
    (small : ∑ i, budget m β c B eb (a i) < ∑ i, idealMass m β c (a i))
    (headroom : (∑ i, idealMass m β c (a i)) + ∑ i, budget m β c B eb (a i) < 2)
    (bank : Bank) (base : Nat) (space : base + 8228 ≤ 2 ^ 32) (old tmp : Memory) :
    let w := rowWeights a u cudaWeight
    let rows := place 2048 80 w
    let gpu128 := place 2048 128 w
    let npu128 := place 2048 128 (rowWeights a u npuWeight)
    let Z := Refinement437.Layout.total rows
    decodeKernelText rounded = .ok rounded.program ∧
    rounded.program.warned.unfused = 0 ∧
    rounded.program.warned.guardedUni = 0 ∧
    0 < Z ∧ Z < 2 ^ 32 ∧
    Refinement437.Layout.total gpu128 = Z ∧
    Refinement437.Layout.total npu128 = Z ∧
    (∀ x : Nat, algorithm rounded.program bank rows base x old tmp =
      _root_.TwoLevel.token 2048 (_root_.FixedSelection.draw gpu128 (convert x % Z))) ∧
    (∀ x : Nat, ∃ id < 163840, algorithm rounded.program bank rows base x old tmp = some id) ∧
    (∀ r < Z, algorithm rounded.program bank rows base r old tmp = cudaSelect gpu128 r ∧
      algorithm rounded.program bank rows base r old tmp = npuSelect 7 npu128 r) ∧
    window rounded.program 5911 6 = tailCode ∧
    (window rounded.program 5569 349).map Flow.kind =
      (List.range 349).map (fun i => Flow.expected (5569 + i)) ∧
    (∀ s : Finset (Fin n),
      chance (fun x => algorithm rounded.program bank rows base x old tmp) (cutoff (2 ^ 32 - 1) Z) s =
        chance (fun r => algorithm rounded.program bank rows base r old tmp) Z s ∧
      chance (fun x => algorithm rounded.program bank rows base x old tmp) (cutoff (2 ^ 32) Z) s =
        chance (fun r => algorithm rounded.program bank rows base r old tmp) Z s ∧
      chance (fun r => algorithm rounded.program bank rows base r old tmp) Z s =
        chance (npuSelect 7 npu128) Z s ∧
      |chance (fun x => algorithm rounded.program bank rows base x old tmp) (cutoff (2 ^ 32 - 1) Z) s -
        (∑ i ∈ s, idealMass m β c (a i)) / (∑ i, idealMass m β c (a i))| ≤
        (∑ i, budget m β c B eb (a i)) / (∑ i, idealMass m β c (a i))) := by
  have hcomp := Refinement437.Composition.ordinary a u 2048 80 7
    (by decide) (by omega) (by decide) enc m β c B eb inv valid small headroom
  dsimp only [Refinement437.Composition.table] at hcomp
  obtain ⟨hZpos, hZfit, _, _, _⟩ := hcomp
  obtain ⟨hconv, hok128, _⟩ := bind_weights (G := 2048) (S := 128) a u enc (by decide) (by omega)
  have hZ128 : Refinement437.Layout.total (place 2048 128 (rowWeights a u cudaWeight)) =
      Refinement437.Layout.total (place 2048 80 (rowWeights a u cudaWeight)) := by
    rw [conservation (rowWeights a u cudaWeight) (by decide) (by omega),
        conservation (rowWeights a u cudaWeight) (by decide) (by omega)]
  have hnpu_eq : place 2048 128 (rowWeights a u npuWeight) =
      place 2048 128 (rowWeights a u cudaWeight) := congrArg (place 2048 128) hconv.symm
  exact gpu_ordinary_core a
    (place 2048 80 (rowWeights a u cudaWeight))
    (place 2048 128 (rowWeights a u cudaWeight))
    (place 2048 128 (rowWeights a u npuWeight))
    m β c B eb inv valid small
    (place_2048_80_row (rowWeights a u cudaWeight) hZpos hZfit)
    (fill_place_80_eq_place_128 hn (rowWeights a u cudaWeight))
    (place_length 2048 128 (rowWeights a u cudaWeight))
    hZ128 hnpu_eq hok128
    (enough_rounds 2048 128 7 (rowWeights a u cudaWeight) (by decide))
    bank base space old tmp

/-- Abstract-table core of the pure quantization TV-error theorem. -/
theorem gpu_quantization_core {n : Nat} (hn : n ≤ 163840)
    (u : Fin n → Nat) (enc : ∀ i, Binary32Unit (u i))
    (one : ∑ i : Fin n, Packing.val (u i) = 1)
    (w : Fin n → Nat) (hw_eq : ∀ i, w i = cudaWeight (u i))
    (rows gpu128 : _root_.TwoLevel.Groups)
    (hrow : TS856.Scan.Row rows)
    (hfill : TS856.Scan.fill rows = gpu128)
    (hlen : gpu128.length = 2048)
    (hZ128 : Refinement437.Layout.total gpu128 = Refinement437.Layout.total rows)
    (hZsum : Refinement437.Layout.total rows = ∑ i : Fin n, w i)
    (hcells : ∀ i : Fin n, ∃ g, gpu128[i.val % 2048]? = some g ∧ g[i.val / 2048]? = some (w i))
    (bank : Bank) (base : Nat) (space : base + 8228 ≤ 2 ^ 32) (old tmp : Memory) :
    let Z := Refinement437.Layout.total rows
    decodeKernelText rounded = .ok rounded.program ∧
    rounded.program.warned.unfused = 0 ∧
    rounded.program.warned.guardedUni = 0 ∧
    0 < Z ∧ Z < 2 ^ 32 ∧
    ∀ s : Finset (Fin n),
      |chance (fun x => algorithm rounded.program bank rows base x old tmp) (cutoff (2 ^ 32 - 1) Z) s -
        ∑ i ∈ s, Packing.val (u i)| ≤ (n : ℝ) / Refinement437.Quantization.scale := by
  dsimp only
  set Z := Refinement437.Layout.total rows
  have hp : ∀ i : Fin n, 0 ≤ Packing.val (u i) ∧ Packing.val (u i) ≤ 1 := by
    intro i
    have hu : u i ≤ 2 ^ 149 := (enc i).1
    unfold Packing.val
    exact ⟨by positivity, (div_le_one (by positivity)).mpr (by exact_mod_cast hu)⟩
  have hsmall : (n : ℝ) < Refinement437.Quantization.scale := by
    unfold Refinement437.Quantization.scale
    have : (n : ℝ) ≤ 163840 := by exact_mod_cast hn
    linarith
  obtain ⟨_, htv⟩ := Refinement437.Quantization.tv (fun i => Packing.val (u i)) hp one hsmall
  have hwi : ∀ i : Fin n, (w i : ℝ) = Refinement437.Quantization.w (Packing.val (u i)) := by
    intro i
    have hfw := (fixed_weight (enc i)).1
    have hqb := quant_bridge (u i)
    unfold scaled at hqb
    rw [mul_div_cancel₀ _ (show Refinement437.Quantization.scale ≠ 0 by
      unfold Refinement437.Quantization.scale; norm_num)] at hqb
    rw [hw_eq i, hfw, hqb]
  have hZreal : (Z : ℝ) = ∑ i : Fin n, Refinement437.Quantization.w (Packing.val (u i)) := by
    rw [hZsum, Nat.cast_sum]
    exact Finset.sum_congr rfl (fun i _ => hwi i)
  have hZpos : 0 < Z := hrow.nonzero
  have hZfit : Z < 2 ^ 32 := hrow.fits
  have halg_x : ∀ x : Nat, algorithm rounded.program bank rows base x old tmp =
      _root_.TwoLevel.token 2048 (_root_.FixedSelection.draw gpu128 (convert x % Z)) := by
    intro x
    rw [← hfill]
    exact (rounded_result bank hrow base x space old tmp).1
  refine ⟨rounded.decoded, explicit_marks.1, explicit_marks.2.1, hZpos, hZfit, fun s => ?_⟩
  let g := fun r => _root_.TwoLevel.token 2048 (_root_.FixedSelection.draw gpu128 r)
  have hf1 : (fun x => algorithm rounded.program bank rows base x old tmp) =
      (fun x => g (convert x % Z)) := funext halg_x
  rw [hf1, chance_mod_cutoff g (2 ^ 32 - 1) Z hZpos (by omega) (by decide) s]
  have hch_eq : chance g Z s =
      (∑ i ∈ s, Refinement437.Quantization.w (Packing.val (u i))) /
      (∑ i : Fin n, Refinement437.Quantization.w (Packing.val (u i))) := by
    unfold chance
    rw [hZreal]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    obtain ⟨grp, hg, hw_at⟩ := hcells i
    have hhit := EndToEnd.hit_count hg hw_at g (fun r _ => by simp only [g, hlen])
    rw [hlen, Refinement437.Layout.token_roundtrip, hZ128] at hhit
    rw [hhit, hwi i]
  rw [hch_eq]
  exact htv s

/--
**Pure Quantization TV-Error Specialization for B300 `sample.rn.ptx`**:
Given any normalized binary32 probability distribution `p i = Packing.val (u i)` (`∑ i, p i = 1`)
on vocabulary `n ≤ 163840`, the decoded B300 GPU scan+bisect kernel over the exact PTX
Philox modular-rejection draw space `[0, cutoff (2^32 - 1) Z)` has total variation error
at most `n / 2^31` (`≤ 163840 / 2^31`).
-/
theorem gpu_quantization_tv_bound {n : Nat} (hn : n ≤ 163840)
    (u : Fin n → Nat) (enc : ∀ i, Binary32Unit (u i))
    (one : ∑ i : Fin n, Packing.val (u i) = 1)
    (bank : Bank) (base : Nat) (space : base + 8228 ≤ 2 ^ 32) (old tmp : Memory) :
    let w := fun i : Fin n => cudaWeight (u i)
    let rows := place 2048 80 w
    let Z := Refinement437.Layout.total rows
    decodeKernelText rounded = .ok rounded.program ∧
    rounded.program.warned.unfused = 0 ∧
    rounded.program.warned.guardedUni = 0 ∧
    0 < Z ∧ Z < 2 ^ 32 ∧
    ∀ s : Finset (Fin n),
      |chance (fun x => algorithm rounded.program bank rows base x old tmp) (cutoff (2 ^ 32 - 1) Z) s -
        ∑ i ∈ s, Packing.val (u i)| ≤ (n : ℝ) / Refinement437.Quantization.scale := by
  let w := fun i : Fin n => cudaWeight (u i)
  have hp : ∀ i : Fin n, 0 ≤ Packing.val (u i) ∧ Packing.val (u i) ≤ 1 := by
    intro i
    have hu : u i ≤ 2 ^ 149 := (enc i).1
    unfold Packing.val
    exact ⟨by positivity, (div_le_one (by positivity)).mpr (by exact_mod_cast hu)⟩
  have hsmall : (n : ℝ) < Refinement437.Quantization.scale := by
    unfold Refinement437.Quantization.scale
    have : (n : ℝ) ≤ 163840 := by exact_mod_cast hn
    linarith
  obtain ⟨hwpos, _⟩ := Refinement437.Quantization.tv (fun i => Packing.val (u i)) hp one hsmall
  have hwi : ∀ i : Fin n, (w i : ℝ) = Refinement437.Quantization.w (Packing.val (u i)) := by
    intro i
    have hfw := (fixed_weight (enc i)).1
    have hqb := quant_bridge (u i)
    unfold scaled at hqb
    rw [mul_div_cancel₀ _ (show Refinement437.Quantization.scale ≠ 0 by
      unfold Refinement437.Quantization.scale; norm_num)] at hqb
    change (cudaWeight (u i) : ℝ) = _
    rw [hfw, hqb]
  have hZsum : Refinement437.Layout.total (place 2048 80 w) = ∑ i : Fin n, w i :=
    conservation w (by decide) (by omega)
  have hZreal : (Refinement437.Layout.total (place 2048 80 w) : ℝ) =
      ∑ i : Fin n, Refinement437.Quantization.w (Packing.val (u i)) := by
    rw [hZsum, Nat.cast_sum]
    exact Finset.sum_congr rfl (fun i _ => hwi i)
  have hZle : (Refinement437.Layout.total (place 2048 80 w) : ℝ) ≤ Refinement437.Quantization.scale := by
    rw [hZreal]
    have hm := (Refinement437.Quantization.mass_error (fun i => Packing.val (u i)) hp univ).2.1
    rw [one, mul_one] at hm
    exact hm
  have hZpos : 0 < Refinement437.Layout.total (place 2048 80 w) := by
    have : (0 : ℝ) < Refinement437.Layout.total (place 2048 80 w) := by rw [hZreal]; exact hwpos
    exact_mod_cast this
  have hZfit : Refinement437.Layout.total (place 2048 80 w) < 2 ^ 32 := by
    have : (Refinement437.Layout.total (place 2048 80 w) : ℝ) < (2 ^ 32 : Nat) := by
      unfold Refinement437.Quantization.scale at hZle
      push_cast
      linarith
    exact_mod_cast this
  have hZ128 : Refinement437.Layout.total (place 2048 128 w) =
      Refinement437.Layout.total (place 2048 80 w) := by
    rw [conservation w (by decide) (by omega), hZsum]
  exact gpu_quantization_core hn u enc one w (fun _ => rfl)
    (place 2048 80 w) (place 2048 128 w)
    (place_2048_80_row w hZpos hZfit)
    (fill_place_80_eq_place_128 hn w)
    (place_length 2048 128 w)
    hZ128 hZsum
    (place_cell_eq 2048 128 w (by decide) (by omega))
    bank base space old tmp

#print axioms pad_place_eq_place
#print axioms fill_place_80_eq_place_128
#print axioms occurrences_mod_cutoff
#print axioms chance_mod_cutoff
#print axioms gpu_algorithm_law_abstract
#print axioms gpu_ordinary_end_to_end
#print axioms gpu_quantization_tv_bound
end Refinement437.GPUComposition
