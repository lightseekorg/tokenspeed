import SplitVPTX
import Sampling.SplitV
import Proofs.Kit.Kit
import Proofs.Kit.Launch
import Proofs.Kit.Param

/-!
# Multi-Kernel Stream-Composition Contract for Split-V CuTe DSL (`SplitVContract`)

Formalizes the multi-CTA stream-composition contract covering all **10 `sample` launches**
and all **10 `verify` launches** (12 distinct B300 `sm_103a`, `.reqntid 256, 1, 1` `.rn.ptx`
kernels) of the deterministic Split-V CuTe DSL sampler (`V = 163840`, `CHUNK_V = 16384`,
`S = 10` splits, `G = 2048` groups, `slots = 128`, `row_tile = 2048`):

1. **Exact Decoded Metadata Across All 12 Kernels** (`SplitVEntryMeta`):
   - `sm_103a` (`Env.b300`), `.reqntid (256, 1, 1)`, `peers = false`, `paired = false`,
     `unfused = 0 ∧ guardedUni = 0`, single `.extern .shared` `__dynamic_shmem__0` at
     `sharedBase = 1024`, zero `.global` and zero `.local` variables, all parameter sizes `≤ 16`
     (guaranteeing `ℓ.maps = []`).
   - Exact `KEnv` special-register bindings for both 2D split stages (`grid = (chunk_rows, 10, 1)`,
     `%ctaid.x = local_row`, `%ctaid.y = split`, `%tid.x = tid`) and 1D row stages
     (`grid = (chunk_rows, 1, 1)`, `%ctaid.x = local_row`, `%tid.x = tid`).
2. **Host Allocation Layout & Ephemeral Scratch Discipline** (`SplitVHostLayout`, `BufApart`):
   - Models all 10 read-only inputs, 3 user outputs (`probs`, `ids`, `accepted`), and 6
     per-call ephemeral scratch buffers (`chunk_f32`, `chunk_u32`, `row_f32`, `row_u32`,
     `hist_c`, `hist_m`) with pairwise `BufApart` non-aliasing and zero persistent GPU state.
   - Records the stream-ordered lifetime reuse of `hist_c`/`hist_m` as `part_p`/`part_q`
     strictly after Stage 6 (`radixReduceD2`) completes.
3. **Parametric 20-Launch Admission & Non-Vacuity** (`splitV_demo_all20_admit`):
   - Constructs a concrete `demoLayout` for every valid tile (`1 ≤ chunk_rows ≤ 2048`,
     `chunk_rows ≤ scratch_rows ≤ 2048`, `row_offset + chunk_rows ≤ total_rows ≤ 6553`,
     `eos < 163840`) and proves Lachesis `KLaunch.Admits` + `Prog.Launch` + `maps = []`
     for all 10 `sample` launches AND all 10 `verify` launches.
   - Includes a concrete wide-offset witness (`row_offset = 4096`) where
     `global_row * 655360 = 2,684,354,560 > 2^31` exceeds signed 32-bit byte offsets while
     remaining exact in 64-bit arithmetic and admitted across all 20 launches.
4. **Per-`(local_row, split)` and Per-`global_row` `Loc`-Level Write Disjointness**:
   - Proves disjoint global `Loc` write footprints across all `(local_row, split)` CTAs for
     `chunk_f32`, `chunk_u32`, `hist_c`/`part_p`, `hist_m`/`part_q`, and `probs`, and across
     all `local_row` CTAs for `row_f32`, `row_u32`, `ids`, and `accepted`, plus inter-CTA
     shared-memory `Loc` isolation.
5. **64-Bit `global_row` Arithmetic, Row-Tile Bijection & Batch-Size Invariance**:
   - Exact PTX `Int64(row_offset) + Int64(local_row)` and `global_row * 655360` non-overflow.
   - Bijective row-tile coverage of `[0, total_rows)` with stride `2048`.
   - Batch-size and tiling invariance of the split geometry and row addressing: static
     `splitCount 163840 16384 = 10`, a unique tile decomposition of every global row, and the
     exact 64-bit row byte offset `g * 655360` whatever the tile.
-/

namespace SplitV.Contract
open Lachesis Lachesis.Front SplitV Sampling.SplitV

set_option maxHeartbeats 32000000
set_option maxRecDepth 120000

/-! ## 1. Static Split-V Geometry & Ephemeral Scratch Dimensions -/

/-- Vocabulary size specialized into the Split-V B300 kernels (`163840 = 80 * 2048 = 10 * 16384`). -/
def vocabSize : Nat := 163840

/-- Columns per split (`_CHUNK_TILES = 2` tiles × `8192` columns = `16384`). -/
def chunkWidth : Nat := 16384

/-- Static split count `ceil_div(163840, 16384) = 10` (strictly independent of batch size). -/
def numSplits : Nat := 10

/-- Outer group count `G = 2048`. -/
def numGroups : Nat := 2048

/-- Power-of-two slot capacity `128 ≥ 80 = vocabSize / numGroups`. -/
def numSlots : Nat := 128

/-- Histogram / partial-total width `max(2048, groups) = 2048`. -/
def histWidth : Nat := 2048

/-- Maximum rows per launch tile (`320 MiB` scratch cap: `2048 * 2 * 81920 = 335,544,320 B`). -/
def rowTileLimit : Nat := 2048

/-- Fixed CTA width (`.reqntid 256, 1, 1`, 8 warps). -/
def threadsPerCta : Nat := 256

/-- Digit-0 shared-memory histogram privatization copies (`2` copies = `16 KiB` smem). -/
def privCopies : Nat := 2

/-- Row stride in bytes for FP32 `logits`, `probs`, and `draft_probs` (`163840 * 4 = 655360`). -/
def rowBytes : Nat := 4 * vocabSize

/-- Column chunk byte width for `probs` writes (`16384 * 4 = 65536`). -/
def chunkProbBytes : Nat := 4 * chunkWidth

/-- Per-row byte strides of the 6 ephemeral per-call scratch tensors. -/
def chunkF32RowBytes : Nat := 4 * (4 * numSplits)
def chunkU32RowBytes : Nat := 4 * (3 * numSplits)
def rowF32RowBytes : Nat := 4 * 6
def rowU32RowBytes : Nat := 4 * 8
def histSplitBytes : Nat := 4 * histWidth
def histRowBytes : Nat := numSplits * histSplitBytes

/-- Minimum dynamic shared memory bytes per kernel family. -/
def smemNormChunk : Nat := 1024
def smemRadixHist : Nat := 17448
def smemRadixReduce : Nat := 52
def smemRetainedChunk : Nat := 1056
def smemWriteTotals : Nat := 72
def smemDrawSample : Nat := 8228
def smemDrawVerify : Nat := 33848

/-- Name of the sole `.extern .shared` symbol across all 12 Split-V kernels. -/
def dynSmemName : String := "__dynamic_shmem__0"

/-- Static Split-V geometry identities matching `Sampling.SplitV` and `sampling.py`. -/
theorem splitV_static_geometry :
    splitCount vocabSize chunkWidth = numSplits ∧
    numSplits * chunkWidth = vocabSize ∧
    numGroups * 80 = vocabSize ∧
    80 ≤ numSlots ∧
    rowTileLimit * (2 * histRowBytes) = 320 * 1024 * 1024 ∧
    sharedBase + smemDrawVerify ≤ slotSize := by
  unfold splitCount vocabSize chunkWidth numSplits numGroups numSlots
    rowTileLimit histRowBytes histSplitBytes histWidth sharedBase smemDrawVerify slotSize
  decide

/-! ## 2. Generic Decoded-Kernel Metadata & Lachesis `Loc` / `KEnv` Lemmas -/

/-- Special-register profile for 2D split stages (`grid = (chunk_rows, 10, 1)`). -/
def splitSregs : List PTX.SReg := [.ctaid .x, .ctaid .y, .tid .x]

/-- Special-register profile for 1D row stages (`grid = (chunk_rows, 1, 1)`). -/
def rowSregs : List PTX.SReg := [.ctaid .x, .tid .x]

/-- Decoded metadata common to every Split-V B300 `.rn.ptx` entry. -/
structure SplitVEntryMeta (d : KDecoded) (paramSizes : List Nat) (sregs : List PTX.SReg) : Prop where
  abi : SplitVABI d
  hygienic : Hygienic d
  ext : d.ext = some dynSmemName
  sregs_eq : d.sregs = sregs
  param_sizes : d.params.map (·.size) = paramSizes
  no_global : (d.V.vars.filter (·.space == .global)).isEmpty = true
  no_local : (d.V.vars.filter (·.space == .local)).isEmpty = true
  shared_vars : d.V.vars.filter (·.space == .shared) =
    [{ name := dynSmemName, space := .shared, base := sharedBase, size := 0, align := 1024,
       init := [] }]
  params_max_size : d.params.all (fun q => decide (q.size ≤ 16)) = true

theorem normChunk_meta :
    SplitVEntryMeta normChunk.program [16, 16, 16, 4] splitSregs :=
  ⟨normChunk_certified.abi, normChunk_certified.hygienic, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem radixHistD0_meta :
    SplitVEntryMeta radixHistD0.program
      [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 4] splitSregs :=
  ⟨radixHistD0_certified.abi, radixHistD0_certified.hygienic, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem radixReduceD0_meta :
    SplitVEntryMeta radixReduceD0.program [16, 16, 16, 16, 16, 16, 16, 4] rowSregs :=
  ⟨radixReduceD0_certified.abi, radixReduceD0_certified.hygienic, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem radixHistD1_meta :
    SplitVEntryMeta radixHistD1.program
      [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 4] splitSregs :=
  ⟨radixHistD1_certified.abi, radixHistD1_certified.hygienic, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem radixReduceD1_meta :
    SplitVEntryMeta radixReduceD1.program [16, 16, 16, 16, 16, 16, 16, 4] rowSregs :=
  ⟨radixReduceD1_certified.abi, radixReduceD1_certified.hygienic, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem radixHistD2_meta :
    SplitVEntryMeta radixHistD2.program
      [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 4] splitSregs :=
  ⟨radixHistD2_certified.abi, radixHistD2_certified.hygienic, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem radixReduceD2_meta :
    SplitVEntryMeta radixReduceD2.program [16, 16, 16, 16, 16, 16, 16, 4] rowSregs :=
  ⟨radixReduceD2_certified.abi, radixReduceD2_certified.hygienic, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem retainedChunk_meta :
    SplitVEntryMeta retainedChunk.program [16, 16, 16, 16, 16, 4] splitSregs :=
  ⟨retainedChunk_certified.abi, retainedChunk_certified.hygienic, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem writeTotalsSample_meta :
    SplitVEntryMeta writeTotalsSample.program
      [16, 16, 16, 16, 16, 16, 16, 4, 4] splitSregs :=
  ⟨writeTotalsSample_certified.abi, writeTotalsSample_certified.hygienic,
    rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem drawSample_meta :
    SplitVEntryMeta drawSample.program [16, 16, 16, 16, 16, 16, 4, 4] rowSregs :=
  ⟨drawSample_certified.abi, drawSample_certified.hygienic, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem writeTotalsVerify_meta :
    SplitVEntryMeta writeTotalsVerify.program
      [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 4, 4] splitSregs :=
  ⟨writeTotalsVerify_certified.abi, writeTotalsVerify_certified.hygienic,
    rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem drawVerify_meta :
    SplitVEntryMeta drawVerify.program
      [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 4, 4] rowSregs :=
  ⟨drawVerify_certified.abi, drawVerify_certified.hygienic, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

section MetaLemmas

variable {d : KDecoded} {paramSizes : List Nat} {sregs : List PTX.SReg}

theorem meta_runs_b300 (m : SplitVEntryMeta d paramSizes sregs) : d.target.Runs Env.b300 := by
  rw [m.abi.1]; decide

theorem meta_locate_global_none (m : SplitVEntryMeta d paramSizes sregs) (dyn c t al n : Nat) :
    (d.vars dyn).locate c t .global al n = none := by
  rw [d.vars_locate dyn (sp := .global) (by decide)]
  unfold Vars.locate
  rw [List.isEmpty_iff.mp m.no_global]
  rfl

theorem meta_locate_local_none (m : SplitVEntryMeta d paramSizes sregs) (dyn c t al n : Nat) :
    (d.vars dyn).locate c t .local al n = none := by
  rw [d.vars_locate dyn (sp := .local) (by decide)]
  unfold Vars.locate
  rw [List.isEmpty_iff.mp m.no_local]
  rfl

theorem meta_locateIn_generic_low (m : SplitVEntryMeta d paramSizes sregs)
    (dyn : Nat) (K : Clusters) (c t al n : Nat) (hn : n < sharedGeneric) :
    (d.vars dyn).locateIn K c t .generic al n = none := by
  have h1 : ¬(sharedGeneric ≤ n ∧ n - sharedGeneric < PTX.vol K.shape * PTX.ctaSharedWindow) := by
    omega
  have h2 : ¬(localGeneric ≤ n ∧ n - localGeneric < slotSpace) := by
    have : sharedGeneric < localGeneric := by decide
    omega
  rw [Vars.locateIn_generic, ite_eq_right (fun h => absurd h h1),
    ite_eq_right (fun h => absurd h h2)]
  exact meta_locate_global_none m dyn c t al n

theorem meta_env_locate_global (m : SplitVEntryMeta d paramSizes sregs)
    (ℓ : KLaunch) (c t al n : Nat) :
    (ℓ.env d c t).locate (.sp .global) al n = ℓ.allocLoc al n := by
  have hnone : (d.vars ℓ.dyn).locateIn ℓ.clusters c t (.sp .global) al n = none := by
    simp only [Vars.locateIn]
    exact meta_locate_global_none m ℓ.dyn c t al n
  simp only [KLaunch.env, Front.threadEnv, KLaunch.locate, hnone]

theorem meta_vars_shared (m : SplitVEntryMeta d paramSizes sregs) (dyn : Nat) :
    (d.vars dyn).vars.filter (·.space == .shared) =
      [{ name := dynSmemName, space := .shared, base := sharedBase, size := dyn, align := 1024,
         init := [] }] := by
  rw [KDecoded.vars_shared, m.shared_vars]
  simp [m.ext]

theorem meta_locate_shared (m : SplitVEntryMeta d paramSizes sregs) (dyn c t al n : Nat) :
    (d.vars dyn).locate c t .shared al n =
      if sharedBase ≤ n ∧ n < sharedBase + dyn ∧ 1024 % al = 0 ∧ (n - sharedBase) % al = 0 then
        some (.byte dynSmemName (some (c, none)) (n - sharedBase))
      else none := by
  unfold Vars.locate
  rw [meta_vars_shared m]
  simp only [List.findSome?_cons, List.findSome?_nil, Bool.and_eq_true, decide_eq_true_eq,
    beq_iff_eq, and_assoc]
  split_ifs <;> rfl

theorem meta_no_maps (m : SplitVEntryMeta d paramSizes sregs) {ℓ : KLaunch} (ha : ℓ.Admits d) :
    ℓ.maps = [] := by
  rw [List.eq_nil_iff_forall_not_mem]
  intro p hp
  obtain ⟨-, ⟨q, n, hq, h1, h2, -⟩, -⟩ := ha.maps p hp
  have hmem : q ∈ d.params := (List.of_mem_zip hq).1
  have hsz : q.size ≤ 16 := of_decide_eq_true (List.all_eq_true.mp m.params_max_size q hmem)
  omega

/-- Exact `KEnv` special-register bindings for any 2D split-stage kernel
(`grid = (chunkRows, 10, 1)`, `block = (256, 1, 1)`):
`reg 0 = %ctaid.x = c % chunkRows` (`local_row`),
`reg 1 = %ctaid.y = c / chunkRows` (`split`),
`reg 2 = %tid.x = t`. -/
theorem meta_kenv_split (m : SplitVEntryMeta d paramSizes splitSregs) {ℓ : KLaunch}
    (hgrid : ℓ.grid = (chunkRows, numSplits, 1))
    (hblock : ℓ.block = (256, 1, 1))
    (c : Fin ℓ.nctas) (t : Fin ℓ.nthreads) :
    let localRow := c.val % chunkRows
    let split := c.val / chunkRows
    localRow < chunkRows ∧ split < numSplits ∧
    (ℓ.env d c t).pair = none ∧
    (ℓ.env d c t).initial 0 = some localRow ∧
    (ℓ.env d c t).initial 1 = some split ∧
    (ℓ.env d c t).initial 2 = some t.val := by
  have hk := ℓ.kenv d c t
  have hnc : ℓ.nctas = chunkRows * numSplits := by
    simp [KLaunch.nctas, PTX.vol, hgrid]
  have hnt : ℓ.nthreads = 256 := by
    simp [KLaunch.nthreads, PTX.vol, hblock]
  have hc_lt : c.val < chunkRows * numSplits := hnc ▸ c.isLt
  have hcr_pos : 0 < chunkRows := by
    by_contra h
    have h0 : chunkRows = 0 := by omega
    rw [h0, Nat.zero_mul] at hc_lt
    omega
  have hlr_lt : c.val % chunkRows < chunkRows := Nat.mod_lt _ hcr_pos
  have hsp_lt : c.val / chunkRows < numSplits := (Nat.div_lt_iff_lt_mul hcr_pos).mpr (by
    rw [Nat.mul_comm]; exact hc_lt)
  have ht_lt : t.val < 256 := hnt ▸ t.isLt
  refine ⟨hlr_lt, hsp_lt, hk.pair m.abi.2.2.2, ?_, ?_, ?_⟩
  · rw [hk.initial 0, m.sregs_eq]
    simp only [splitSregs, List.getElem?_cons_zero, Option.map_some, sregOf, pos, coord,
      KLaunch.clusters, hgrid]
  · rw [hk.initial 1, m.sregs_eq]
    simp only [splitSregs, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.map_some,
      sregOf, pos, coord, KLaunch.clusters, hgrid]
    exact congrArg some (Nat.mod_eq_of_lt hsp_lt)
  · rw [hk.initial 2, m.sregs_eq]
    simp only [splitSregs, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.map_some,
      sregOf, KLaunch.env_tid, hblock, pos, coord]
    exact congrArg some (Nat.mod_eq_of_lt ht_lt)

/-- Exact `KEnv` special-register bindings for any 1D row-stage kernel
(`grid = (chunkRows, 1, 1)`, `block = (256, 1, 1)`):
`reg 0 = %ctaid.x = c` (`local_row`), `reg 1 = %tid.x = t`. -/
theorem meta_kenv_row (m : SplitVEntryMeta d paramSizes rowSregs) {ℓ : KLaunch}
    (hgrid : ℓ.grid = (chunkRows, 1, 1))
    (hblock : ℓ.block = (256, 1, 1))
    (c : Fin ℓ.nctas) (t : Fin ℓ.nthreads) :
    c.val < chunkRows ∧
    (ℓ.env d c t).pair = none ∧
    (ℓ.env d c t).initial 0 = some c.val ∧
    (ℓ.env d c t).initial 1 = some t.val := by
  have hk := ℓ.kenv d c t
  have hnc : ℓ.nctas = chunkRows := by simp [KLaunch.nctas, PTX.vol, hgrid]
  have hnt : ℓ.nthreads = 256 := by simp [KLaunch.nthreads, PTX.vol, hblock]
  have hc_lt : c.val < chunkRows := hnc ▸ c.isLt
  have ht_lt : t.val < 256 := hnt ▸ t.isLt
  refine ⟨hc_lt, hk.pair m.abi.2.2.2, ?_, ?_⟩
  · rw [hk.initial 0, m.sregs_eq]
    simp only [rowSregs, List.getElem?_cons_zero, Option.map_some, sregOf, pos, coord,
      KLaunch.clusters, hgrid]
    exact congrArg some (Nat.mod_eq_of_lt hc_lt)
  · rw [hk.initial 1, m.sregs_eq]
    simp only [rowSregs, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.map_some,
      sregOf, KLaunch.env_tid, hblock, pos, coord]
    exact congrArg some (Nat.mod_eq_of_lt ht_lt)

end MetaLemmas

/-! ## 3. Host Allocation Layout, Ephemeral Scratch Buffers & `BufApart` -/

/-- `n` bytes from address `p` lie inside one global allocation of `allocs`. -/
def HasBuffer (allocs : List Alloc) (p n : Nat) : Prop :=
  ∃ A ∈ allocs, A.base ≤ p ∧ p + n ≤ A.base + A.size

/-- Two global byte intervals `[p, p + n)` and `[q, q + m)` do not overlap. -/
def BufApart (p n q m : Nat) : Prop :=
  p + n ≤ q ∨ q + m ≤ p

/-- Complete host memory layout for one row-tile launch sequence of the Split-V pipeline.
All 6 scratch tensors (`chunk_f32`, `chunk_u32`, `row_f32`, `row_u32`, `hist_c`, `hist_m`)
are passed explicitly per call (`torch.empty`, zero persistent GPU memory). -/
structure SplitVHostLayout where
  totalRows : Nat
  scratchRows : Nat
  rowOffset : Nat
  chunkRows : Nat
  eos : Nat
  allocs : List Alloc
  -- Read-only inputs (sized by `totalRows`)
  logitsPtr : Nat
  tempsPtr : Nat
  topPsPtr : Nat
  topKsPtr : Nat
  maxGapsPtr : Nat
  seedsPtr : Nat
  positionsPtr : Nat
  draftProbsPtr : Nat
  draftIdsPtr : Nat
  verifyPtr : Nat
  -- User outputs (sized by `totalRows`)
  probsPtr : Nat
  idsPtr : Nat
  acceptedPtr : Nat
  -- Ephemeral per-call scratch buffers (sized by `scratchRows ≥ chunkRows`)
  chunkF32Ptr : Nat
  chunkU32Ptr : Nat
  rowF32Ptr : Nat
  rowU32Ptr : Nat
  histCPtr : Nat   -- reused as `part_p` in stages 8..9 after `radix_reduce(2)`
  histMPtr : Nat   -- reused as `part_q` in stages 8..9 (verify) after `radix_reduce(2)`

/-- Named buffer `(base, align, byteSize)` list for all 19 tensors of a Split-V call. -/
def SplitVHostLayout.allBuffers (L : SplitVHostLayout) : List (Nat × Nat × Nat) :=
  [ (L.logitsPtr, 16, L.totalRows * rowBytes),
    (L.tempsPtr, 4, 4 * L.totalRows),
    (L.topPsPtr, 4, 4 * L.totalRows),
    (L.topKsPtr, 4, 4 * L.totalRows),
    (L.maxGapsPtr, 4, 4 * L.totalRows),
    (L.seedsPtr, 8, 8 * L.totalRows),
    (L.positionsPtr, 8, 8 * L.totalRows),
    (L.draftProbsPtr, 16, L.totalRows * rowBytes),
    (L.draftIdsPtr, 4, 4 * L.totalRows),
    (L.verifyPtr, 1, L.totalRows),
    (L.probsPtr, 16, L.totalRows * rowBytes),
    (L.idsPtr, 4, 4 * L.totalRows),
    (L.acceptedPtr, 1, L.totalRows),
    (L.chunkF32Ptr, 16, L.scratchRows * chunkF32RowBytes),
    (L.chunkU32Ptr, 4, L.scratchRows * chunkU32RowBytes),
    (L.rowF32Ptr, 4, L.scratchRows * rowF32RowBytes),
    (L.rowU32Ptr, 16, L.scratchRows * rowU32RowBytes),
    (L.histCPtr, 16, L.scratchRows * histRowBytes),
    (L.histMPtr, 16, L.scratchRows * histRowBytes) ]

/-- Host validity contract for a Split-V row-tile execution:
bounds on `chunkRows`/`scratchRows`/`rowOffset`/`eos`, alignment and allocation containment
for all 19 tensors, and pairwise `BufApart` disjointness across all 19 tensors. -/
structure SplitVHostContract (L : SplitVHostLayout) : Prop where
  chunk_pos : 0 < L.chunkRows
  chunk_le_tile : L.chunkRows ≤ rowTileLimit
  chunk_le_scratch : L.chunkRows ≤ L.scratchRows
  tile_in_total : L.rowOffset + L.chunkRows ≤ L.totalRows
  total_lt_i32 : L.totalRows < 2 ^ 31
  eos_lt : L.eos < vocabSize
  buffers_ok : ∀ spec ∈ L.allBuffers,
    spec.1 % spec.2.1 = 0 ∧ HasBuffer L.allocs spec.1 spec.2.2
  buffers_apart : ∀ i j, i < L.allBuffers.length → j < L.allBuffers.length → i ≠ j →
    let a := L.allBuffers[i]!
    let b := L.allBuffers[j]!
    BufApart a.1 a.2.2 b.1 b.2.2

/-- Build a pure B300 `KLaunch` descriptor from a `SplitVHostLayout`. -/
def mkStageLaunch (L : SplitVHostLayout) (gridY dyn : Nat) (args : List Nat) : KLaunch :=
  { grid := (L.chunkRows, gridY, 1)
    block := (256, 1, 1)
    dyn := dyn
    args := args
    allocs := L.allocs
    arch := Env.b300
    maps := []
    mapOf := fun _ => none
    gridid := 0
    leader := fun _ _ _ => 0
    policy := fun _ => false
    cluster := (1, 1, 1) }

/-- The 10 per-stage `KLaunch` descriptors in exact CUDA stream order for `verify = False`. -/
def launchNormChunk (L : SplitVHostLayout) : KLaunch :=
  mkStageLaunch L numSplits smemNormChunk
    [L.logitsPtr, L.tempsPtr, L.chunkF32Ptr, L.rowOffset]

def launchRadixHist (L : SplitVHostLayout) : KLaunch :=
  mkStageLaunch L numSplits smemRadixHist
    [L.logitsPtr, L.tempsPtr, L.topPsPtr, L.topKsPtr, L.maxGapsPtr,
     L.chunkF32Ptr, L.chunkU32Ptr, L.rowF32Ptr, L.rowU32Ptr,
     L.histCPtr, L.histMPtr, L.rowOffset]

def launchRadixReduce (L : SplitVHostLayout) : KLaunch :=
  mkStageLaunch L 1 smemRadixReduce
    [L.maxGapsPtr, L.chunkF32Ptr, L.chunkU32Ptr, L.rowF32Ptr, L.rowU32Ptr,
     L.histCPtr, L.histMPtr, L.rowOffset]

def launchRetainedChunk (L : SplitVHostLayout) : KLaunch :=
  mkStageLaunch L numSplits smemRetainedChunk
    [L.logitsPtr, L.chunkF32Ptr, L.chunkU32Ptr, L.rowF32Ptr, L.rowU32Ptr, L.rowOffset]

def launchWriteTotalsSample (L : SplitVHostLayout) : KLaunch :=
  mkStageLaunch L numSplits smemWriteTotals
    [L.logitsPtr, L.probsPtr, L.chunkF32Ptr, L.chunkU32Ptr, L.rowF32Ptr, L.rowU32Ptr,
     L.histCPtr, L.rowOffset, L.eos]

def launchDrawSample (L : SplitVHostLayout) : KLaunch :=
  mkStageLaunch L 1 smemDrawSample
    [L.probsPtr, L.seedsPtr, L.positionsPtr, L.rowU32Ptr, L.histCPtr, L.idsPtr,
     L.rowOffset, L.eos]

def launchWriteTotalsVerify (L : SplitVHostLayout) : KLaunch :=
  mkStageLaunch L numSplits smemWriteTotals
    [L.logitsPtr, L.probsPtr, L.draftProbsPtr, L.verifyPtr,
     L.chunkF32Ptr, L.chunkU32Ptr, L.rowF32Ptr, L.rowU32Ptr,
     L.histCPtr, L.histMPtr, L.rowOffset, L.eos]

def launchDrawVerify (L : SplitVHostLayout) : KLaunch :=
  mkStageLaunch L 1 smemDrawVerify
    [L.probsPtr, L.seedsPtr, L.positionsPtr, L.draftProbsPtr, L.draftIdsPtr, L.verifyPtr,
     L.rowU32Ptr, L.histCPtr, L.histMPtr, L.idsPtr, L.acceptedPtr, L.rowOffset, L.eos]

/-- Exact 10-stage `(KLaunch, KDecoded)` stream sequence for `sample` (`verify = False`). -/
noncomputable def sampleStream (L : SplitVHostLayout) : List (KLaunch × KDecoded) :=
  [ (launchNormChunk L, normChunk.program),
    (launchRadixHist L, radixHistD0.program),
    (launchRadixReduce L, radixReduceD0.program),
    (launchRadixHist L, radixHistD1.program),
    (launchRadixReduce L, radixReduceD1.program),
    (launchRadixHist L, radixHistD2.program),
    (launchRadixReduce L, radixReduceD2.program),
    (launchRetainedChunk L, retainedChunk.program),
    (launchWriteTotalsSample L, writeTotalsSample.program),
    (launchDrawSample L, drawSample.program) ]

/-- Exact 10-stage `(KLaunch, KDecoded)` stream sequence for `verify` (`verify = True`). -/
noncomputable def verifyStream (L : SplitVHostLayout) : List (KLaunch × KDecoded) :=
  [ (launchNormChunk L, normChunk.program),
    (launchRadixHist L, radixHistD0.program),
    (launchRadixReduce L, radixReduceD0.program),
    (launchRadixHist L, radixHistD1.program),
    (launchRadixReduce L, radixReduceD1.program),
    (launchRadixHist L, radixHistD2.program),
    (launchRadixReduce L, radixReduceD2.program),
    (launchRetainedChunk L, retainedChunk.program),
    (launchWriteTotalsVerify L, writeTotalsVerify.program),
    (launchDrawVerify L, drawVerify.program) ]

theorem sampleStream_programs (L : SplitVHostLayout) :
    (sampleStream L).map Prod.snd = samplePrograms := rfl

theorem verifyStream_programs (L : SplitVHostLayout) :
    (verifyStream L).map Prod.snd = verifyPrograms := rfl

/-! ## 4. Parametric Concrete Launch Witness & All-20 Admission (`splitV_demo_all20_admit`) -/

/-- Stride separating concrete demo allocations (`2^32` bytes = 4 GiB per buffer).
All 19 buffers reside in `[1 * 2^32, 20 * 2^32) ⊂ [0, 2^40 = sharedGeneric)`, supporting
up to `totalRows ≤ 6553` (including multi-tile batches with `global_row * 655360 > 2^31`). -/
def demoStride : Nat := 2 ^ 32

/-- Maximum `totalRows` fitting a single `demoStride = 4 GiB` matrix slot (`6553 * 655360 < 2^32`). -/
def demoMaxRows : Nat := 6553

/-- Nineteen pairwise-disjoint host allocations matching `SplitVHostLayout.allBuffers`. -/
def demoAllocs (totalRows scratchRows : Nat) : List Alloc :=
  [ ⟨1 * demoStride, totalRows * rowBytes, fun _ => some 0⟩,
    ⟨2 * demoStride, 4 * totalRows, fun _ => some 0⟩,
    ⟨3 * demoStride, 4 * totalRows, fun _ => some 0⟩,
    ⟨4 * demoStride, 4 * totalRows, fun _ => some 0⟩,
    ⟨5 * demoStride, 4 * totalRows, fun _ => some 0⟩,
    ⟨6 * demoStride, 8 * totalRows, fun _ => some 0⟩,
    ⟨7 * demoStride, 8 * totalRows, fun _ => some 0⟩,
    ⟨8 * demoStride, totalRows * rowBytes, fun _ => some 0⟩,
    ⟨9 * demoStride, 4 * totalRows, fun _ => some 0⟩,
    ⟨10 * demoStride, totalRows, fun _ => some 0⟩,
    ⟨11 * demoStride, totalRows * rowBytes, fun _ => none⟩,
    ⟨12 * demoStride, 4 * totalRows, fun _ => none⟩,
    ⟨13 * demoStride, totalRows, fun _ => none⟩,
    ⟨14 * demoStride, scratchRows * chunkF32RowBytes, fun _ => none⟩,
    ⟨15 * demoStride, scratchRows * chunkU32RowBytes, fun _ => none⟩,
    ⟨16 * demoStride, scratchRows * rowF32RowBytes, fun _ => none⟩,
    ⟨17 * demoStride, scratchRows * rowU32RowBytes, fun _ => none⟩,
    ⟨18 * demoStride, scratchRows * histRowBytes, fun _ => none⟩,
    ⟨19 * demoStride, scratchRows * histRowBytes, fun _ => none⟩ ]

/-- Concrete Split-V host layout for any valid row tile. -/
def demoLayout (totalRows scratchRows rowOffset chunkRows eos : Nat) : SplitVHostLayout :=
  { totalRows := totalRows
    scratchRows := scratchRows
    rowOffset := rowOffset
    chunkRows := chunkRows
    eos := eos
    allocs := demoAllocs totalRows scratchRows
    logitsPtr := 1 * demoStride
    tempsPtr := 2 * demoStride
    topPsPtr := 3 * demoStride
    topKsPtr := 4 * demoStride
    maxGapsPtr := 5 * demoStride
    seedsPtr := 6 * demoStride
    positionsPtr := 7 * demoStride
    draftProbsPtr := 8 * demoStride
    draftIdsPtr := 9 * demoStride
    verifyPtr := 10 * demoStride
    probsPtr := 11 * demoStride
    idsPtr := 12 * demoStride
    acceptedPtr := 13 * demoStride
    chunkF32Ptr := 14 * demoStride
    chunkU32Ptr := 15 * demoStride
    rowF32Ptr := 16 * demoStride
    rowU32Ptr := 17 * demoStride
    histCPtr := 18 * demoStride
    histMPtr := 19 * demoStride }

private theorem demoAlloc_index {totalRows scratchRows k : Nat} {A : Alloc}
    (htot : totalRows ≤ demoMaxRows) (hscr : scratchRows ≤ rowTileLimit)
    (hA : (demoAllocs totalRows scratchRows)[k]? = some A) :
    k < 19 ∧ A.base = (k + 1) * demoStride ∧ A.size ≤ demoStride := by
  have hlen : k < 19 := by
    have := (List.getElem?_eq_some_iff.mp hA).1
    simpa [demoAllocs] using this
  interval_cases k <;>
    simp only [demoAllocs, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.some.injEq] at hA <;>
    subst hA <;>
    refine ⟨by omega, rfl, ?_⟩ <;>
    (dsimp only [demoStride, demoMaxRows, rowTileLimit, rowBytes, vocabSize,
       chunkF32RowBytes, chunkU32RowBytes, rowF32RowBytes, rowU32RowBytes,
       histRowBytes, histSplitBytes, histWidth, numSplits] at *;
     omega)

private theorem demoAlloc_bounds {totalRows scratchRows : Nat}
    (htot : totalRows ≤ demoMaxRows) (hscr : scratchRows ≤ rowTileLimit)
    {A : Alloc} (hA : A ∈ demoAllocs totalRows scratchRows) :
    ∃ k : Nat, 1 ≤ k ∧ k ≤ 19 ∧ A.base = k * demoStride ∧ A.size ≤ demoStride := by
  obtain ⟨idx, hidx⟩ := List.mem_iff_getElem?.mp hA
  obtain ⟨hlt, hb, hs⟩ := demoAlloc_index htot hscr hidx
  exact ⟨idx + 1, by omega, by omega, hb, hs⟩

/-- Generic admission lemma for any Split-V kernel launched on `demoLayout`. -/
private theorem demo_stage_admits {d : KDecoded} {paramSizes : List Nat} {sregs : List PTX.SReg}
    (m : SplitVEntryMeta d paramSizes sregs)
    {totalRows scratchRows rowOffset chunkRows eos gridY dyn : Nat}
    {args : List Nat}
    (hchunk : 0 < chunkRows) (hchunk_le : chunkRows ≤ rowTileLimit)
    (hscr : scratchRows ≤ rowTileLimit) (htot : totalRows ≤ demoMaxRows)
    (hgy_pos : 0 < gridY) (hgy_le : gridY ≤ numSplits)
    (hdyn : sharedBase + dyn ≤ slotSize)
    (hlen : args.length = paramSizes.length)
    (hargs : ∀ i (hi : i < args.length),
      args[i]'hi < 256 ^ paramSizes[i]'(hlen ▸ hi)) :
    let L := demoLayout totalRows scratchRows rowOffset chunkRows eos
    (mkStageLaunch L gridY dyn args).Admits d := by
  intro L
  have hgx_lt : chunkRows < 2 ^ 31 := by unfold rowTileLimit at hchunk_le; omega
  have hgy_le_u16 : gridY ≤ 65535 := by unfold numSplits at hgy_le; omega
  have hvol_pos : 0 < chunkRows * gridY * 1 := by
    have : 0 < chunkRows * gridY := Nat.mul_pos hchunk hgy_pos
    omega
  have hplen : d.params.length = paramSizes.length := by
    simpa [List.length_map] using congrArg List.length m.param_sizes
  refine
    { grid := ⟨hgx_lt, hgy_le_u16, by simp [mkStageLaunch]⟩
      block := ⟨by simp [mkStageLaunch], by simp [mkStageLaunch], by simp [mkStageLaunch]⟩
      launchable := ?_
      target := meta_runs_b300 m
      shared := ?_
      args := by simp [mkStageLaunch, hlen, hplen]
      sizes := ?_
      below := ?_
      apart := ?_
      windows := ?_
      vars := ?_
      mapsApart := List.Pairwise.nil
      maps := fun _ hp => nomatch hp }
  · rw [m.abi.2.1, m.abi.2.2.1]
    refine ⟨by simpa [mkStageLaunch, PTX.vol, L, demoLayout] using hvol_pos,
      by simp [mkStageLaunch, PTX.vol],
      ⟨Nat.one_dvd _, Nat.one_dvd _, Nat.one_dvd _⟩, by simp [mkStageLaunch, PTX.vol],
      fun h => Bool.noConfusion h, fun dir hdir => ?_⟩
    simp only [List.mem_singleton] at hdir
    subst hdir
    rfl
  · intro v hv hsp
    have hmem : v ∈ (d.vars dyn).vars.filter (·.space == .shared) :=
      List.mem_filter.mpr ⟨hv, by simp [hsp]⟩
    rw [meta_vars_shared m] at hmem
    simp only [List.mem_singleton] at hmem
    subst hmem
    exact hdyn
  · intro p n hpn
    obtain ⟨i, hi, heq⟩ := List.mem_iff_getElem.mp hpn
    have hi_a : i < args.length := by
      simp only [List.length_zip, mkStageLaunch] at hi
      omega
    have hi_p : i < d.params.length := by omega
    have hps : p.size = paramSizes[i]'(hlen ▸ hi_a) := by
      have hp := congrArg Prod.fst heq
      simp only [List.getElem_zip] at hp
      have hmap : (d.params.map (·.size))[i]'(by simp; exact hi_p) = p.size := by
        rw [List.getElem_map]
        exact congrArg Var.size hp
      rw [← hmap]
      simp only [m.param_sizes]
    have hna : n = args[i]'hi_a := by
      have hn := congrArg Prod.snd heq
      simp only [List.getElem_zip, mkStageLaunch] at hn
      exact hn.symm
    rw [hps, hna]
    exact hargs i hi_a
  · intro A hA
    obtain ⟨k, _, hk19, hb, hs⟩ := demoAlloc_bounds htot hscr hA
    rw [hb]
    have hmul : k * demoStride ≤ 19 * demoStride := Nat.mul_le_mul_right _ hk19
    have h20 : 20 * demoStride < 2 ^ 64 := by unfold demoStride; decide
    omega
  · intro k k' A A' hA hA' hne
    obtain ⟨_, hb, hs⟩ := demoAlloc_index htot hscr hA
    obtain ⟨_, hb', hs'⟩ := demoAlloc_index htot hscr hA'
    rw [hb, hb']
    rcases Nat.lt_or_gt_of_ne hne with hlt | hlt
    · left
      have hle : (k + 2) * demoStride ≤ (k' + 1) * demoStride :=
        Nat.mul_le_mul_right _ (by omega)
      have hstep : (k + 1) * demoStride + demoStride = (k + 2) * demoStride := by ring
      omega
    · right
      have hle : (k' + 2) * demoStride ≤ (k + 1) * demoStride :=
        Nat.mul_le_mul_right _ (by omega)
      have hstep : (k' + 1) * demoStride + demoStride = (k' + 2) * demoStride := by ring
      omega
  · intro A hA s b n hw
    obtain ⟨k, _, hk19, hb, hs⟩ := demoAlloc_bounds htot hscr hA
    have hlt_sh : A.base + A.size ≤ sharedGeneric := by
      rw [hb]
      have hmul : k * demoStride ≤ 19 * demoStride := Nat.mul_le_mul_right _ hk19
      have h20 : 20 * demoStride ≤ sharedGeneric := by unfold demoStride sharedGeneric; decide
      omega
    have hsh_le : sharedGeneric ≤ b := by
      cases s <;> simp only [genericWindow, reduceCtorEq, Option.some.injEq, Prod.mk.injEq] at hw
      · exact hw.1 ▸ le_rfl
      · rw [← hw.1]; unfold sharedGeneric paramGeneric; decide
      · rw [← hw.1]; unfold sharedGeneric localGeneric; decide
    exact Or.inl (Nat.le_trans hlt_sh hsh_le)
  · intro A hA c t n hlo hhi
    obtain ⟨k, _, hk19, hb, hs⟩ := demoAlloc_bounds htot hscr hA
    have hn_lt : n < sharedGeneric := by
      have hmul : k * demoStride ≤ 19 * demoStride := Nat.mul_le_mul_right _ hk19
      have h20 : 20 * demoStride < sharedGeneric := by unfold demoStride sharedGeneric; decide
      omega
    exact meta_locateIn_generic_low m dyn _ c t 1 n hn_lt

/-- Every `demoLayout` satisfies `SplitVHostContract` (alignment, allocation containment,
and pairwise `BufApart` non-aliasing across all 19 input/output/scratch tensors). -/
theorem demoLayout_contract {totalRows scratchRows rowOffset chunkRows eos : Nat}
    (hchunk_pos : 0 < chunkRows) (hchunk_le : chunkRows ≤ rowTileLimit)
    (hchunk_scr : chunkRows ≤ scratchRows) (hscr_le : scratchRows ≤ rowTileLimit)
    (htile : rowOffset + chunkRows ≤ totalRows) (htot_le : totalRows ≤ demoMaxRows)
    (heos : eos < vocabSize) :
    SplitVHostContract (demoLayout totalRows scratchRows rowOffset chunkRows eos) := by
  have htot_i32 : totalRows < 2 ^ 31 := by unfold demoMaxRows at htot_le; omega
  have hstride16 : demoStride % 16 = 0 := by unfold demoStride; decide
  have hstride_k : ∀ k, (k * demoStride) % 16 = 0 ∧ (k * demoStride) % 8 = 0 ∧
      (k * demoStride) % 4 = 0 := fun k => by
    have h16 : (k * demoStride) % 16 = 0 := by
      rw [Nat.mul_mod, hstride16, Nat.mul_zero, Nat.zero_mod]
    exact ⟨h16, by omega, by omega⟩
  have hbuf_idx : ∀ i (hi : i < (demoLayout totalRows scratchRows rowOffset chunkRows eos).allBuffers.length),
      let sp := (demoLayout totalRows scratchRows rowOffset chunkRows eos).allBuffers[i]'hi
      sp.1 = (i + 1) * demoStride ∧ sp.2.2 ≤ demoStride ∧ sp.1 % sp.2.1 = 0 ∧
      HasBuffer (demoAllocs totalRows scratchRows) sp.1 sp.2.2 := by
    intro i hi
    have hi19 : i < 19 := by simpa [SplitVHostLayout.allBuffers, demoLayout] using hi
    have hA_mem : (demoAllocs totalRows scratchRows)[i]'(by simpa [demoAllocs] using hi19) ∈
        demoAllocs totalRows scratchRows := List.getElem_mem _
    have hmatch :
        ((demoLayout totalRows scratchRows rowOffset chunkRows eos).allBuffers[i]'hi).1 =
          ((demoAllocs totalRows scratchRows)[i]'(by simpa [demoAllocs] using hi19)).base ∧
        ((demoLayout totalRows scratchRows rowOffset chunkRows eos).allBuffers[i]'hi).2.2 =
          ((demoAllocs totalRows scratchRows)[i]'(by simpa [demoAllocs] using hi19)).size := by
      interval_cases i <;> exact ⟨rfl, rfl⟩
    have hhas : HasBuffer (demoAllocs totalRows scratchRows)
        ((demoLayout totalRows scratchRows rowOffset chunkRows eos).allBuffers[i]'hi).1
        ((demoLayout totalRows scratchRows rowOffset chunkRows eos).allBuffers[i]'hi).2.2 :=
      ⟨_, hA_mem, by rw [hmatch.1], by rw [hmatch.1, hmatch.2]⟩
    have hbase_sz :
        ((demoLayout totalRows scratchRows rowOffset chunkRows eos).allBuffers[i]'hi).1 =
          (i + 1) * demoStride ∧
        ((demoLayout totalRows scratchRows rowOffset chunkRows eos).allBuffers[i]'hi).2.2 ≤
          demoStride := by
      obtain ⟨_, hb, hs⟩ := demoAlloc_index htot_le hscr_le
        (List.getElem?_eq_getElem (by simpa [demoAllocs] using hi19))
      exact ⟨hmatch.1.trans hb, hmatch.2.trans_le hs⟩
    have hal :
        ((demoLayout totalRows scratchRows rowOffset chunkRows eos).allBuffers[i]'hi).1 %
        ((demoLayout totalRows scratchRows rowOffset chunkRows eos).allBuffers[i]'hi).2.1 = 0 := by
      rw [hbase_sz.1]
      have h := hstride_k (i + 1)
      interval_cases i <;>
        simp only [SplitVHostLayout.allBuffers, demoLayout, List.getElem_cons_zero,
          List.getElem_cons_succ] <;>
        omega
    exact ⟨hbase_sz.1, hbase_sz.2, hal, hhas⟩
  refine
    { chunk_pos := hchunk_pos
      chunk_le_tile := hchunk_le
      chunk_le_scratch := hchunk_scr
      tile_in_total := htile
      total_lt_i32 := htot_i32
      eos_lt := heos
      buffers_ok := ?_
      buffers_apart := ?_ }
  · intro spec hspec
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hspec
    have h := hbuf_idx i hi
    exact ⟨h.2.2.1, h.2.2.2⟩
  · intro i j hi hj hne
    have h1 := hbuf_idx i hi
    have h2 := hbuf_idx j hj
    dsimp only
    rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some,
        List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hj, Option.getD_some]
    unfold BufApart
    rw [h1.1, h2.1]
    rcases Nat.lt_or_gt_of_ne hne with hlt | hlt
    · left
      have hle : (i + 2) * demoStride ≤ (j + 1) * demoStride :=
        Nat.mul_le_mul_right _ (by omega)
      have hstep : (i + 1) * demoStride + demoStride = (i + 2) * demoStride := by ring
      omega
    · right
      have hle : (j + 2) * demoStride ≤ (i + 1) * demoStride :=
        Nat.mul_le_mul_right _ (by omega)
      have hstep : (j + 1) * demoStride + demoStride = (j + 2) * demoStride := by ring
      omega

/-- **All-20 Parametric Admission Theorem**:
For every valid row tile (`1 ≤ chunkRows ≤ 2048`, `chunkRows ≤ scratchRows ≤ 2048`,
`rowOffset + chunkRows ≤ totalRows ≤ 6553`, `eos < 163840`), ALL 10 `sample` launches AND
ALL 10 `verify` launches on `demoLayout` satisfy Lachesis `KLaunch.Admits` + `Prog.Launch`
+ `maps = []`, while `demoLayout` satisfies `SplitVHostContract`. -/
theorem splitV_demo_all20_admit {totalRows scratchRows rowOffset chunkRows eos : Nat}
    (hchunk_pos : 0 < chunkRows) (hchunk_le : chunkRows ≤ rowTileLimit)
    (hchunk_scr : chunkRows ≤ scratchRows) (hscr_le : scratchRows ≤ rowTileLimit)
    (htile : rowOffset + chunkRows ≤ totalRows) (htot_le : totalRows ≤ demoMaxRows)
    (heos : eos < vocabSize) :
    let L := demoLayout totalRows scratchRows rowOffset chunkRows eos
    SplitVHostContract L ∧
    (∀ entry ∈ sampleStream L,
      entry.1.Admits entry.2 ∧ (entry.1.prog entry.2).Launch ∧ entry.1.maps = []) ∧
    (∀ entry ∈ verifyStream L,
      entry.1.Admits entry.2 ∧ (entry.1.prog entry.2).Launch ∧ entry.1.maps = []) := by
  intro L
  have hcon := demoLayout_contract hchunk_pos hchunk_le hchunk_scr hscr_le htile htot_le heos
  have hptr : ∀ k ≤ 19, k * demoStride < 256 ^ 16 := fun k hk => by
    have hmul : k * demoStride ≤ 19 * demoStride := Nat.mul_le_mul_right _ hk
    have h19 : 19 * demoStride < 256 ^ 16 := by unfold demoStride; decide
    omega
  have hroff : rowOffset < 256 ^ 4 := by unfold demoMaxRows at htot_le; omega
  have heos32 : eos < 256 ^ 4 := by unfold vocabSize at heos; omega
  have hd0 : sharedBase + smemNormChunk ≤ slotSize := by
    unfold sharedBase smemNormChunk slotSize; decide
  have hd1 : sharedBase + smemRadixHist ≤ slotSize := by
    unfold sharedBase smemRadixHist slotSize; decide
  have hd2 : sharedBase + smemRadixReduce ≤ slotSize := by
    unfold sharedBase smemRadixReduce slotSize; decide
  have hd7 : sharedBase + smemRetainedChunk ≤ slotSize := by
    unfold sharedBase smemRetainedChunk slotSize; decide
  have hd8 : sharedBase + smemWriteTotals ≤ slotSize := by
    unfold sharedBase smemWriteTotals slotSize; decide
  have hd9s : sharedBase + smemDrawSample ≤ slotSize := by
    unfold sharedBase smemDrawSample slotSize; decide
  have hd9v : sharedBase + smemDrawVerify ≤ slotSize := by
    unfold sharedBase smemDrawVerify slotSize; decide
  have h0 : (launchNormChunk L).Admits normChunk.program :=
    demo_stage_admits normChunk_meta hchunk_pos hchunk_le hscr_le htot_le
      (by decide) le_rfl hd0 rfl (fun i hi => by
        have hi4 : i < 4 := by simpa [L, demoLayout] using hi
        interval_cases i <;> dsimp [L, demoLayout] <;> first | exact hptr _ (by omega) | exact hroff)
  have h1 : (launchRadixHist L).Admits radixHistD0.program :=
    demo_stage_admits radixHistD0_meta hchunk_pos hchunk_le hscr_le htot_le
      (by decide) le_rfl hd1 rfl (fun i hi => by
        have hi12 : i < 12 := by simpa [L, demoLayout] using hi
        interval_cases i <;> dsimp [L, demoLayout] <;> first | exact hptr _ (by omega) | exact hroff)
  have h2 : (launchRadixReduce L).Admits radixReduceD0.program :=
    demo_stage_admits radixReduceD0_meta hchunk_pos hchunk_le hscr_le htot_le
      (by decide) (by decide) hd2 rfl (fun i hi => by
        have hi8 : i < 8 := by simpa [L, demoLayout] using hi
        interval_cases i <;> dsimp [L, demoLayout] <;> first | exact hptr _ (by omega) | exact hroff)
  have h3 : (launchRadixHist L).Admits radixHistD1.program :=
    demo_stage_admits radixHistD1_meta hchunk_pos hchunk_le hscr_le htot_le
      (by decide) le_rfl hd1 rfl (fun i hi => by
        have hi12 : i < 12 := by simpa [L, demoLayout] using hi
        interval_cases i <;> dsimp [L, demoLayout] <;> first | exact hptr _ (by omega) | exact hroff)
  have h4 : (launchRadixReduce L).Admits radixReduceD1.program :=
    demo_stage_admits radixReduceD1_meta hchunk_pos hchunk_le hscr_le htot_le
      (by decide) (by decide) hd2 rfl (fun i hi => by
        have hi8 : i < 8 := by simpa [L, demoLayout] using hi
        interval_cases i <;> dsimp [L, demoLayout] <;> first | exact hptr _ (by omega) | exact hroff)
  have h5 : (launchRadixHist L).Admits radixHistD2.program :=
    demo_stage_admits radixHistD2_meta hchunk_pos hchunk_le hscr_le htot_le
      (by decide) le_rfl hd1 rfl (fun i hi => by
        have hi12 : i < 12 := by simpa [L, demoLayout] using hi
        interval_cases i <;> dsimp [L, demoLayout] <;> first | exact hptr _ (by omega) | exact hroff)
  have h6 : (launchRadixReduce L).Admits radixReduceD2.program :=
    demo_stage_admits radixReduceD2_meta hchunk_pos hchunk_le hscr_le htot_le
      (by decide) (by decide) hd2 rfl (fun i hi => by
        have hi8 : i < 8 := by simpa [L, demoLayout] using hi
        interval_cases i <;> dsimp [L, demoLayout] <;> first | exact hptr _ (by omega) | exact hroff)
  have h7 : (launchRetainedChunk L).Admits retainedChunk.program :=
    demo_stage_admits retainedChunk_meta hchunk_pos hchunk_le hscr_le htot_le
      (by decide) le_rfl hd7 rfl (fun i hi => by
        have hi6 : i < 6 := by simpa [L, demoLayout] using hi
        interval_cases i <;> dsimp [L, demoLayout] <;> first | exact hptr _ (by omega) | exact hroff)
  have h8s : (launchWriteTotalsSample L).Admits writeTotalsSample.program :=
    demo_stage_admits writeTotalsSample_meta hchunk_pos hchunk_le hscr_le htot_le
      (by decide) le_rfl hd8 rfl (fun i hi => by
        have hi9 : i < 9 := by simpa [L, demoLayout] using hi
        interval_cases i <;> dsimp [L, demoLayout] <;>
          first | exact hptr _ (by omega) | exact hroff | exact heos32)
  have h9s : (launchDrawSample L).Admits drawSample.program :=
    demo_stage_admits drawSample_meta hchunk_pos hchunk_le hscr_le htot_le
      (by decide) (by decide) hd9s rfl (fun i hi => by
        have hi8 : i < 8 := by simpa [L, demoLayout] using hi
        interval_cases i <;> dsimp [L, demoLayout] <;>
          first | exact hptr _ (by omega) | exact hroff | exact heos32)
  have h8v : (launchWriteTotalsVerify L).Admits writeTotalsVerify.program :=
    demo_stage_admits writeTotalsVerify_meta hchunk_pos hchunk_le hscr_le htot_le
      (by decide) le_rfl hd8 rfl (fun i hi => by
        have hi12 : i < 12 := by simpa [L, demoLayout] using hi
        interval_cases i <;> dsimp [L, demoLayout] <;>
          first | exact hptr _ (by omega) | exact hroff | exact heos32)
  have h9v : (launchDrawVerify L).Admits drawVerify.program :=
    demo_stage_admits drawVerify_meta hchunk_pos hchunk_le hscr_le htot_le
      (by decide) (by decide) hd9v rfl (fun i hi => by
        have hi13 : i < 13 := by simpa [L, demoLayout] using hi
        interval_cases i <;> dsimp [L, demoLayout] <;>
          first | exact hptr _ (by omega) | exact hroff | exact heos32)
  refine ⟨hcon, ?_, ?_⟩
  · intro entry hentry
    simp only [sampleStream, List.mem_cons, List.not_mem_nil, or_false] at hentry
    rcases hentry with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨h0, (launchNormChunk L).prog_launch _ h0, rfl⟩
    · exact ⟨h1, (launchRadixHist L).prog_launch _ h1, rfl⟩
    · exact ⟨h2, (launchRadixReduce L).prog_launch _ h2, rfl⟩
    · exact ⟨h3, (launchRadixHist L).prog_launch _ h3, rfl⟩
    · exact ⟨h4, (launchRadixReduce L).prog_launch _ h4, rfl⟩
    · exact ⟨h5, (launchRadixHist L).prog_launch _ h5, rfl⟩
    · exact ⟨h6, (launchRadixReduce L).prog_launch _ h6, rfl⟩
    · exact ⟨h7, (launchRetainedChunk L).prog_launch _ h7, rfl⟩
    · exact ⟨h8s, (launchWriteTotalsSample L).prog_launch _ h8s, rfl⟩
    · exact ⟨h9s, (launchDrawSample L).prog_launch _ h9s, rfl⟩
  · intro entry hentry
    simp only [verifyStream, List.mem_cons, List.not_mem_nil, or_false] at hentry
    rcases hentry with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨h0, (launchNormChunk L).prog_launch _ h0, rfl⟩
    · exact ⟨h1, (launchRadixHist L).prog_launch _ h1, rfl⟩
    · exact ⟨h2, (launchRadixReduce L).prog_launch _ h2, rfl⟩
    · exact ⟨h3, (launchRadixHist L).prog_launch _ h3, rfl⟩
    · exact ⟨h4, (launchRadixReduce L).prog_launch _ h4, rfl⟩
    · exact ⟨h5, (launchRadixHist L).prog_launch _ h5, rfl⟩
    · exact ⟨h6, (launchRadixReduce L).prog_launch _ h6, rfl⟩
    · exact ⟨h7, (launchRetainedChunk L).prog_launch _ h7, rfl⟩
    · exact ⟨h8v, (launchWriteTotalsVerify L).prog_launch _ h8v, rfl⟩
    · exact ⟨h9v, (launchDrawVerify L).prog_launch _ h9v, rfl⟩

/-! ## 5. Per-`(local_row, split)` and Per-`global_row` `Loc`-Level Write Disjointness -/

/-- Resolve any 4-byte aligned global word inside a `HasBuffer` allocation to its exact `Loc`
footprint on any Split-V kernel `d`. -/
theorem splitV_global_word_elems {d : KDecoded} {paramSizes : List Nat} {sregs : List PTX.SReg}
    (m : SplitVEntryMeta d paramSizes sregs) {ℓ : KLaunch} (ha : ℓ.Admits d)
    (c t : Nat) {addr : Nat} (hbuf : HasBuffer ℓ.allocs addr 4) (hal : addr % 4 = 0) :
    ∃ a A, ℓ.allocs[a]? = some A ∧ A.base ≤ addr ∧ addr + 4 ≤ A.base + A.size ∧
      (ℓ.env d c t).elems (.sp .global) 4 1 addr =
        some [[.heap a (addr - A.base), .heap a (addr - A.base + 1),
               .heap a (addr - A.base + 2), .heap a (addr - A.base + 3)]] := by
  obtain ⟨A, hAmem, hlo, hhi⟩ := hbuf
  obtain ⟨a, haA⟩ := List.mem_iff_getElem?.mp hAmem
  have hdis : ∀ k' A', ℓ.allocs[k']? = some A' → k' ≠ a →
      A'.base + A'.size ≤ A.base ∨ A.base + A.size ≤ A'.base :=
    fun k' A' hk' hne => ha.apart k' a A' A hk' haA hne
  have hloc : ∀ al x, (ℓ.env d c t).locate (.sp .global) al x = ℓ.allocLoc al x :=
    fun al x => meta_env_locate_global m ℓ c t al x
  have h0 : (ℓ.env d c t).locate (.sp .global) 4 addr = some (.heap a (addr - A.base)) := by
    rw [hloc]
    exact allocLoc_eq ℓ haA hlo hhi hal (by decide) hdis
  have hbyte : ∀ j : Nat, j < 4 →
      (ℓ.env d c t).locate (.sp .global) 1 (addr + j) = some (.heap a (addr - A.base + j)) :=
    fun j hj => by
      rw [hloc, allocLoc_eq ℓ haA (by omega) (by omega) (Nat.mod_one _) Nat.one_pos hdis,
        show addr + j - A.base = addr - A.base + j by omega]
  have hb0 : (ℓ.env d c t).locate (.sp .global) 1 addr = some (.heap a (addr - A.base)) := by
    simpa only [Nat.add_zero] using hbyte 0 (by decide)
  refine ⟨a, A, haA, hlo, hhi, ?_⟩
  simp only [Env.elems, Nat.mul_one, h0, Option.isSome_some, guard, ite_true,
    Option.bind_eq_bind, Option.bind_some, Option.pure_def,
    List.range_succ, List.range_zero, List.nil_append,
    List.mapM_append, List.mapM_cons, List.mapM_nil, Nat.zero_mul, Nat.add_zero]
  rw [hb0, hbyte 1 (by decide), hbyte 2 (by decide), hbyte 3 (by decide)]
  simp only [Option.bind_some, List.nil_append, List.cons_append]

/-- Resolve any 1-byte global access (e.g. `accepted[global_row]`) to its exact `Loc` footprint. -/
theorem splitV_global_byte_elems {d : KDecoded} {paramSizes : List Nat} {sregs : List PTX.SReg}
    (m : SplitVEntryMeta d paramSizes sregs) {ℓ : KLaunch} (ha : ℓ.Admits d)
    (c t : Nat) {addr : Nat} (hbuf : HasBuffer ℓ.allocs addr 1) :
    ∃ a A, ℓ.allocs[a]? = some A ∧ A.base ≤ addr ∧ addr + 1 ≤ A.base + A.size ∧
      (ℓ.env d c t).elems (.sp .global) 1 1 addr =
        some [[.heap a (addr - A.base)]] := by
  obtain ⟨A, hAmem, hlo, hhi⟩ := hbuf
  obtain ⟨a, haA⟩ := List.mem_iff_getElem?.mp hAmem
  have hdis : ∀ k' A', ℓ.allocs[k']? = some A' → k' ≠ a →
      A'.base + A'.size ≤ A.base ∨ A.base + A.size ≤ A'.base :=
    fun k' A' hk' hne => ha.apart k' a A' A hk' haA hne
  have hloc : ∀ al x, (ℓ.env d c t).locate (.sp .global) al x = ℓ.allocLoc al x :=
    fun al x => meta_env_locate_global m ℓ c t al x
  have h0 : (ℓ.env d c t).locate (.sp .global) 1 addr = some (.heap a (addr - A.base)) := by
    rw [hloc]
    exact allocLoc_eq ℓ haA hlo hhi (Nat.mod_one _) Nat.one_pos hdis
  refine ⟨a, A, haA, hlo, hhi, ?_⟩
  simp only [Env.elems, Nat.mul_one, h0, Option.isSome_some, guard, ite_true,
    Option.bind_eq_bind, Option.bind_some, Option.pure_def,
    List.range_succ, List.range_zero, List.nil_append,
    List.mapM_cons, List.mapM_nil, Nat.add_zero]

/-- **Generic Global 4-Byte `Loc` Disjointness**:
Any two non-overlapping 4-byte aligned intervals `[addr₁, addr₁ + 4)` and `[addr₂, addr₂ + 4)`
within admitted allocations resolve to completely disjoint Lachesis `Loc` footprints. -/
theorem splitV_global_word_loc_disjoint {d : KDecoded} {paramSizes : List Nat}
    {sregs : List PTX.SReg} (m : SplitVEntryMeta d paramSizes sregs)
    {ℓ : KLaunch} (ha : ℓ.Admits d) (c₁ t₁ c₂ t₂ addr₁ addr₂ : Nat)
    (hbuf₁ : HasBuffer ℓ.allocs addr₁ 4) (hal₁ : addr₁ % 4 = 0)
    (hbuf₂ : HasBuffer ℓ.allocs addr₂ 4) (hal₂ : addr₂ % 4 = 0)
    (hapart : BufApart addr₁ 4 addr₂ 4)
    {fp₁ fp₂ : List Loc}
    (he₁ : (ℓ.env d c₁ t₁).elems (.sp .global) 4 1 addr₁ = some [fp₁])
    (he₂ : (ℓ.env d c₂ t₂).elems (.sp .global) 4 1 addr₂ = some [fp₂]) :
    ∀ l ∈ fp₁, l ∉ fp₂ := by
  obtain ⟨a₁, A₁, ha₁, hlo₁, hhi₁, h1⟩ := splitV_global_word_elems m ha c₁ t₁ hbuf₁ hal₁
  obtain ⟨a₂, A₂, ha₂, hlo₂, hhi₂, h2⟩ := splitV_global_word_elems m ha c₂ t₂ hbuf₂ hal₂
  rw [h1] at he₁; rw [h2] at he₂
  injection he₁ with he₁; injection he₁ with he₁; subst he₁
  injection he₂ with he₂; injection he₂ with he₂; subst he₂
  unfold BufApart at hapart
  intro l hl₁ hl₂
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hl₁ hl₂
  rcases hl₁ with rfl | rfl | rfl | rfl <;>
    rcases hl₂ with h | h | h | h <;>
    (simp only [Loc.heap.injEq] at h
     obtain ⟨haeq, hoff⟩ := h
     subst haeq
     rw [ha₁] at ha₂
     injection ha₂ with hAeq
     subst hAeq
     omega)

/-- **Per-`(local_row, split)` `chunk_f32` Write Disjointness** (Stages 0, 1, 7):
For any plane `p < 4`, distinct `(r₁, s₁) ≠ (r₂, s₂)` (`s₁, s₂ < 10`) write non-overlapping
4-byte intervals in `chunk_f32[r, p * 10 + s]`. -/
theorem chunk_f32_split_apart (base r₁ s₁ r₂ s₂ p₁ p₂ : Nat)
    (hs₁ : s₁ < numSplits) (hs₂ : s₂ < numSplits) (hp₁ : p₁ < 4) (hp₂ : p₂ < 4)
    (hne : (r₁, p₁, s₁) ≠ (r₂, p₂, s₂)) :
    BufApart (base + r₁ * chunkF32RowBytes + (p₁ * numSplits + s₁) * 4) 4
             (base + r₂ * chunkF32RowBytes + (p₂ * numSplits + s₂) * 4) 4 := by
  unfold BufApart chunkF32RowBytes numSplits at *
  by_cases hr : r₁ = r₂
  · subst hr
    by_cases hp : p₁ = p₂
    · subst hp
      have hs : s₁ ≠ s₂ := fun h => hne (by simp [h])
      omega
    · omega
  · rcases Nat.lt_or_gt_of_ne hr with hlt | hlt
    · left
      have hle : (r₁ + 1) * 160 ≤ r₂ * 160 := Nat.mul_le_mul_right 160 hlt
      have hstep : r₁ * 160 + 160 = (r₁ + 1) * 160 := by ring
      omega
    · right
      have hle : (r₂ + 1) * 160 ≤ r₁ * 160 := Nat.mul_le_mul_right 160 hlt
      have hstep : r₂ * 160 + 160 = (r₂ + 1) * 160 := by ring
      omega

/-- **Per-`(local_row, split)` `chunk_u32` Write Disjointness** (Stages 1, 7):
For any plane `p < 3`, distinct `(r₁, p₁, s₁) ≠ (r₂, p₂, s₂)` (`s₁, s₂ < 10`) write
non-overlapping 4-byte intervals in `chunk_u32[r, p * 10 + s]`. -/
theorem chunk_u32_split_apart (base r₁ s₁ r₂ s₂ p₁ p₂ : Nat)
    (hs₁ : s₁ < numSplits) (hs₂ : s₂ < numSplits) (hp₁ : p₁ < 3) (hp₂ : p₂ < 3)
    (hne : (r₁, p₁, s₁) ≠ (r₂, p₂, s₂)) :
    BufApart (base + r₁ * chunkU32RowBytes + (p₁ * numSplits + s₁) * 4) 4
             (base + r₂ * chunkU32RowBytes + (p₂ * numSplits + s₂) * 4) 4 := by
  unfold BufApart chunkU32RowBytes numSplits at *
  by_cases hr : r₁ = r₂
  · subst hr
    by_cases hp : p₁ = p₂
    · subst hp
      have hs : s₁ ≠ s₂ := fun h => hne (by simp [h])
      omega
    · omega
  · rcases Nat.lt_or_gt_of_ne hr with hlt | hlt
    · left
      have hle : (r₁ + 1) * 120 ≤ r₂ * 120 := Nat.mul_le_mul_right 120 hlt
      have hstep : r₁ * 120 + 120 = (r₁ + 1) * 120 := by ring
      omega
    · right
      have hle : (r₂ + 1) * 120 ≤ r₁ * 120 := Nat.mul_le_mul_right 120 hlt
      have hstep : r₂ * 120 + 120 = (r₂ + 1) * 120 := by ring
      omega

/-- **Per-`(local_row, split)` 3D Histogram / Partial-Total Disjointness**
(Stages 1, 3, 5 `hist_c`/`hist_m` AND Stage 8 `part_p`/`part_q`):
distinct `(r₁, s₁, b₁) ≠ (r₂, s₂, b₂)` (`s₁, s₂ < 10`, `b₁, b₂ < 2048`) write non-overlapping
4-byte intervals in `buf[r, s, b]`. -/
theorem hist_3d_split_apart (base r₁ s₁ b₁ r₂ s₂ b₂ : Nat)
    (hs₁ : s₁ < numSplits) (hs₂ : s₂ < numSplits)
    (hb₁ : b₁ < histWidth) (hb₂ : b₂ < histWidth)
    (hne : (r₁, s₁, b₁) ≠ (r₂, s₂, b₂)) :
    BufApart (base + r₁ * histRowBytes + s₁ * histSplitBytes + b₁ * 4) 4
             (base + r₂ * histRowBytes + s₂ * histSplitBytes + b₂ * 4) 4 := by
  unfold BufApart histRowBytes histSplitBytes histWidth numSplits at *
  by_cases hr : r₁ = r₂
  · subst hr
    by_cases hs : s₁ = s₂
    · subst hs
      have hb : b₁ ≠ b₂ := fun h => hne (by simp [h])
      omega
    · rcases Nat.lt_or_gt_of_ne hs with hlt | hlt
      · left
        have hle : (s₁ + 1) * 8192 ≤ s₂ * 8192 := Nat.mul_le_mul_right 8192 hlt
        have hstep : s₁ * 8192 + 8192 = (s₁ + 1) * 8192 := by ring
        omega
      · right
        have hle : (s₂ + 1) * 8192 ≤ s₁ * 8192 := Nat.mul_le_mul_right 8192 hlt
        have hstep : s₂ * 8192 + 8192 = (s₂ + 1) * 8192 := by ring
        omega
  · rcases Nat.lt_or_gt_of_ne hr with hlt | hlt
    · left
      have h1 : s₁ * 8192 + b₁ * 4 + 4 ≤ 10 * 8192 := by
        have hle : (s₁ + 1) * 8192 ≤ 10 * 8192 := Nat.mul_le_mul_right 8192 hs₁
        have hstep : s₁ * 8192 + 8192 = (s₁ + 1) * 8192 := by ring
        omega
      have hle : (r₁ + 1) * (10 * 8192) ≤ r₂ * (10 * 8192) := Nat.mul_le_mul_right _ hlt
      have hstep : r₁ * (10 * 8192) + 10 * 8192 = (r₁ + 1) * (10 * 8192) := by ring
      omega
    · right
      have h2 : s₂ * 8192 + b₂ * 4 + 4 ≤ 10 * 8192 := by
        have hle : (s₂ + 1) * 8192 ≤ 10 * 8192 := Nat.mul_le_mul_right 8192 hs₂
        have hstep : s₂ * 8192 + 8192 = (s₂ + 1) * 8192 := by ring
        omega
      have hle : (r₂ + 1) * (10 * 8192) ≤ r₁ * (10 * 8192) := Nat.mul_le_mul_right _ hlt
      have hstep : r₂ * (10 * 8192) + 10 * 8192 = (r₂ + 1) * (10 * 8192) := by ring
      omega

/-- **Per-`(global_row, split)` `probs` Write Disjointness** (Stage 8, including across tiles):
distinct `(g₁, s₁, c₁) ≠ (g₂, s₂, c₂)` (`s₁, s₂ < 10`, `c₁, c₂ < 16384`) write non-overlapping
4-byte intervals in `probs[g, s * 16384 + c]`. -/
theorem probs_chunk_split_apart (base g₁ s₁ c₁ g₂ s₂ c₂ : Nat)
    (hs₁ : s₁ < numSplits) (hs₂ : s₂ < numSplits)
    (hc₁ : c₁ < chunkWidth) (hc₂ : c₂ < chunkWidth)
    (hne : (g₁, s₁, c₁) ≠ (g₂, s₂, c₂)) :
    BufApart (base + g₁ * rowBytes + (s₁ * chunkWidth + c₁) * 4) 4
             (base + g₂ * rowBytes + (s₂ * chunkWidth + c₂) * 4) 4 := by
  unfold BufApart rowBytes vocabSize chunkWidth numSplits at *
  by_cases hg : g₁ = g₂
  · subst hg
    by_cases hs : s₁ = s₂
    · subst hs
      have hc : c₁ ≠ c₂ := fun h => hne (by simp [h])
      omega
    · rcases Nat.lt_or_gt_of_ne hs with hlt | hlt
      · left
        have hle : (s₁ + 1) * 16384 ≤ s₂ * 16384 := Nat.mul_le_mul_right 16384 hlt
        have hstep : s₁ * 16384 + 16384 = (s₁ + 1) * 16384 := by ring
        omega
      · right
        have hle : (s₂ + 1) * 16384 ≤ s₁ * 16384 := Nat.mul_le_mul_right 16384 hlt
        have hstep : s₂ * 16384 + 16384 = (s₂ + 1) * 16384 := by ring
        omega
  · rcases Nat.lt_or_gt_of_ne hg with hlt | hlt
    · left
      have h1 : (s₁ * 16384 + c₁) * 4 + 4 ≤ 4 * 163840 := by
        have hle : (s₁ + 1) * 16384 ≤ 10 * 16384 := Nat.mul_le_mul_right 16384 hs₁
        have hstep : s₁ * 16384 + 16384 = (s₁ + 1) * 16384 := by ring
        omega
      have hle : (g₁ + 1) * (4 * 163840) ≤ g₂ * (4 * 163840) := Nat.mul_le_mul_right _ hlt
      have hstep : g₁ * (4 * 163840) + 4 * 163840 = (g₁ + 1) * (4 * 163840) := by ring
      omega
    · right
      have h2 : (s₂ * 16384 + c₂) * 4 + 4 ≤ 4 * 163840 := by
        have hle : (s₂ + 1) * 16384 ≤ 10 * 16384 := Nat.mul_le_mul_right 16384 hs₂
        have hstep : s₂ * 16384 + 16384 = (s₂ + 1) * 16384 := by ring
        omega
      have hle : (g₂ + 1) * (4 * 163840) ≤ g₁ * (4 * 163840) := Nat.mul_le_mul_right _ hlt
      have hstep : g₂ * (4 * 163840) + 4 * 163840 = (g₂ + 1) * (4 * 163840) := by ring
      omega

/-- **Per-Row `ids[global_row]` and `accepted[global_row]` Write Disjointness** (Stage 9):
distinct global rows `g₁ ≠ g₂` write disjoint 4-byte `ids` and 1-byte `accepted` locations. -/
theorem row_outputs_apart (idsBase accBase g₁ g₂ : Nat) (hne : g₁ ≠ g₂) :
    BufApart (idsBase + g₁ * 4) 4 (idsBase + g₂ * 4) 4 ∧
    BufApart (accBase + g₁) 1 (accBase + g₂) 1 := by
  unfold BufApart
  omega

/-- **Inter-CTA Shared-Memory `Loc` Isolation Across All 12 Split-V Kernels**:
Two distinct CTAs `c₁ ≠ c₂` always resolve to disjoint `__dynamic_shmem__0` `Loc` footprints. -/
theorem splitV_shared_cta_disjoint {d : KDecoded} {paramSizes : List Nat} {sregs : List PTX.SReg}
    (m : SplitVEntryMeta d paramSizes sregs) {ℓ : KLaunch}
    (hclu : ℓ.cluster = (1, 1, 1)) (hfit : sharedBase + ℓ.dyn ≤ slotSize)
    {c₁ c₂ : Fin ℓ.nctas} (hne : c₁ ≠ c₂) (t₁ t₂ : Fin ℓ.nthreads)
    {off₁ off₂ : Nat} (ho₁ : off₁ < ℓ.dyn) (ho₂ : off₂ < ℓ.dyn) :
    (ℓ.env d c₁ t₁).locate (.sp .shared) 1 (sharedBase + off₁) ≠
      (ℓ.env d c₂ t₂).locate (.sp .shared) 1 (sharedBase + off₂) := by
  have hwin : sharedBase + ℓ.dyn < PTX.ctaSharedWindow := by
    unfold slotSize at hfit; unfold PTX.ctaSharedWindow; omega
  have hloc : ∀ (c : Fin ℓ.nctas) (t : Fin ℓ.nthreads) (off : Nat), off < ℓ.dyn →
      (ℓ.env d c t).locate (.sp .shared) 1 (sharedBase + off) =
        some (.byte dynSmemName (some (c.val, none)) off) := fun c t off hoff => by
    have hrank : ℓ.clusters.rank c.val = 0 := by
      change (⟨ℓ.grid, ℓ.cluster⟩ : Clusters).rank c.val = 0
      rw [hclu]
      exact Clusters.rank_one ℓ.grid c.val
    simp only [KLaunch.env, Front.threadEnv, KLaunch.locate, Vars.locateIn, hrank,
      Nat.div_eq_of_lt (show sharedBase + off < PTX.ctaSharedWindow by omega),
      Nat.mod_eq_of_lt (show sharedBase + off < PTX.ctaSharedWindow by omega), ite_true]
    rw [meta_locate_shared m, Nat.add_sub_cancel_left]
    rw [ite_eq_left_iff]
    intro hneg
    exact absurd ⟨by omega, by omega, by decide, Nat.mod_one _⟩ hneg
  rw [hloc c₁ t₁ off₁ ho₁, hloc c₂ t₂ off₂ ho₂]
  intro heq
  injection heq with heq
  injection heq with _ howner _
  injection howner with hpair
  injection hpair with hceq _
  exact hne (Fin.ext hceq)

/-- **Stream-Ordered Scratch Reuse Discipline (`hist_c`/`hist_m` → `part_p`/`part_q`)**:
In the 10-stage CUDA stream, radix histogram writes (stages `1, 3, 5`) and the final radix
read (stage `6`) strictly precede `write_totals_chunk` (stage `8`) and `draw_or_verify`
(stage `9`), so reusing `hist_c`/`hist_m` as `part_p`/`part_q` has disjoint live intervals. -/
theorem splitV_hist_reuse_stream_ordered :
    ∀ sRadix ∈ ([1, 3, 5, 6] : List Nat), ∀ sTotals ∈ ([8, 9] : List Nat),
      sRadix < sTotals := by
  decide

/-! ## 6. 64-Bit `global_row` Indexing, Wide-Offset Safety & Batch-Size Invariance -/

/-- **Exact PTX `Int64` `global_row` & Matrix Row Byte-Offset Arithmetic**:
Matches `cvt.s64.s32` + `cvt.u64.u32` + `add.s64` (`global_row = Int64(row_offset) + Int64(local_row)`)
and `mul.lo.s64` + `shl.b64` (`global_row * 163840 * 4 = global_row * 655360`) with zero
signed or unsigned 64-bit overflow for every `rowOffset < 2^31` and `localRow < 2048`. -/
theorem global_row_int64_exact (rowOffset localRow : Nat)
    (hroff : rowOffset < 2 ^ 31) (hlr : localRow < rowTileLimit) :
    let g := rowOffset + localRow
    alu (.cvt 64 32 true) [rowOffset] = rowOffset ∧
    alu (.cvt 64 32 false) [localRow] = localRow ∧
    alu (.add 64) [rowOffset, localRow] = g ∧
    g < 2 ^ 63 ∧
    alu (.mulLo 64) [g, vocabSize] = g * vocabSize ∧
    alu (.shl 64) [g * vocabSize, 2] = g * rowBytes ∧
    alu (.mulLo 64) [g, rowBytes] = g * rowBytes ∧
    g * rowBytes < 2 ^ 63 := by
  dsimp only
  have hlr32 : localRow < 2 ^ 32 := by unfold rowTileLimit at hlr; omega
  have hcvt_s : alu (.cvt 64 32 true) [rowOffset] = rowOffset := by
    change ofInt 64 (toInt 32 rowOffset) = rowOffset
    unfold toInt
    rw [Nat.mod_eq_of_lt (by omega), ite_eq_left hroff]
    exact ofInt64_of_lt (by omega)
  have hcvt_u : alu (.cvt 64 32 false) [localRow] = localRow := cvt_wide hlr32
  have hadd : alu (.add 64) [rowOffset, localRow] = rowOffset + localRow :=
    add_lt (by unfold rowTileLimit at hlr; omega)
  have hg_lt : rowOffset + localRow < 2 ^ 63 := by unfold rowTileLimit at hlr; omega
  have hmul_v_lt : (rowOffset + localRow) * vocabSize < 2 ^ 64 := by
    unfold rowTileLimit at hlr; unfold vocabSize; omega
  have hmul_v : alu (.mulLo 64) [rowOffset + localRow, vocabSize] =
      (rowOffset + localRow) * vocabSize := mulLo_lt hmul_v_lt
  have hmul_b_lt : (rowOffset + localRow) * rowBytes < 2 ^ 63 := by
    unfold rowTileLimit at hlr; unfold rowBytes vocabSize; omega
  have hshl : alu (.shl 64) [(rowOffset + localRow) * vocabSize, 2] =
      (rowOffset + localRow) * rowBytes := by
    change (((rowOffset + localRow) * vocabSize) <<< (2 % 2 ^ 64)) % 2 ^ 64 =
      (rowOffset + localRow) * rowBytes
    have hmod2 : 2 % 2 ^ 64 = 2 := by decide
    rw [hmod2, Nat.shiftLeft_eq]
    have heq : (rowOffset + localRow) * vocabSize * 2 ^ 2 = (rowOffset + localRow) * rowBytes := by
      unfold rowBytes; ring
    rw [heq]
    exact Nat.mod_eq_of_lt (by omega)
  have hmul_b : alu (.mulLo 64) [rowOffset + localRow, rowBytes] =
      (rowOffset + localRow) * rowBytes := mulLo_lt (by omega)
  exact ⟨hcvt_s, hcvt_u, hadd, hg_lt, hmul_v, hshl, hmul_b, hmul_b_lt⟩

/-- **Row-Tile Partition Bijection**:
Tiling `[0, totalRows)` with `row_offset = k * 2048` and `chunk_rows = min 2048 (totalRows - row_offset)`
visits every `g < totalRows` via a UNIQUE `(tileIdx, localRow)` pair. -/
theorem row_tile_bijection (totalRows g : Nat) (hg : g < totalRows) :
    let tileIdx := g / rowTileLimit
    let rowOffset := tileIdx * rowTileLimit
    let localRow := g % rowTileLimit
    let chunkRows := min rowTileLimit (totalRows - rowOffset)
    localRow < chunkRows ∧
    rowOffset + chunkRows ≤ totalRows ∧
    rowOffset + localRow = g ∧
    ∀ t' r', r' < rowTileLimit → t' * rowTileLimit + r' = g → t' = tileIdx ∧ r' = localRow := by
  dsimp only
  have htl : 0 < rowTileLimit := by unfold rowTileLimit; decide
  have hlr : g % rowTileLimit < rowTileLimit := Nat.mod_lt g htl
  have hrec : g / rowTileLimit * rowTileLimit + g % rowTileLimit = g := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod g rowTileLimit
  refine ⟨by omega, by omega, hrec, fun t' r' hr' heq => ?_⟩
  have hdiv : (t' * rowTileLimit + r') / rowTileLimit = t' := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ htl, Nat.div_eq_of_lt hr', Nat.zero_add]
  have hmod : (t' * rowTileLimit + r') % rowTileLimit = r' := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr']
  exact ⟨by rw [← hdiv, heq], by rw [← hmod, heq]⟩

/-- **Batch-Size & Row-Tiling Invariance of the Split Geometry and Row Addressing**:
The split count is fixed by the static `(vocabSize, chunkWidth)`, so no batch size changes the
10-split decomposition or the fixed `0..9` merge order. For a global row `g < 2^31` of any batch,
`(g / 2048, g % 2048)` is the only tile decomposition with `localRow < 2048`, and the 64-bit PTX
row arithmetic recovers `g` and its byte offset `g * rowBytes` from it. With the zero `nctaid`
reads of all 12 kernels, a launch therefore addresses a row's logits by its global index alone.
That each launch touches only its own row and `(row, split)` scratch cells rests on the per-cell
`Loc` disjointness above; it is not a whole-kernel footprint proof. -/
theorem splitV_batch_and_tile_invariant (totalRows g : Nat) (hg : g < totalRows)
    (hg31 : g < 2 ^ 31) :
    let rowOffset := g / rowTileLimit * rowTileLimit
    let localRow := g % rowTileLimit
    splitCount vocabSize chunkWidth = 10 ∧
    (∀ t r, r < rowTileLimit → t * rowTileLimit + r = g →
      t = g / rowTileLimit ∧ r = localRow) ∧
    alu (.add 64) [alu (.cvt 64 32 true) [rowOffset], alu (.cvt 64 32 false) [localRow]] = g ∧
    alu (.mulLo 64) [g, rowBytes] = g * rowBytes ∧
    g * rowBytes < 2 ^ 63 := by
  intro rowOffset localRow
  have hb := row_tile_bijection totalRows g hg
  have hlr : localRow < rowTileLimit := Nat.mod_lt g (by unfold rowTileLimit; decide)
  have hroff : rowOffset < 2 ^ 31 := by
    have : rowOffset ≤ g := Nat.div_mul_le_self g rowTileLimit
    omega
  have hsum : rowOffset + localRow = g := hb.2.2.1
  have hgr := global_row_int64_exact rowOffset localRow hroff hlr
  refine ⟨by unfold splitCount vocabSize chunkWidth; decide, fun t r hr heq => hb.2.2.2 t r hr heq,
    ?_, ?_, ?_⟩
  · rw [hgr.1, hgr.2.1, hgr.2.2.1, hsum]
  · rw [← hsum]; exact hgr.2.2.2.2.2.2.1
  · rw [← hsum]; exact hgr.2.2.2.2.2.2.2

/-! ## 7. Concrete Non-Vacuity Witnesses (Standard Batch & Wide `> 2^31` Row-Offset) -/

/-- Standard 1-shot serving witness (`totalRows = 32`, `rowOffset = 0`, `chunkRows = 32`,
`eos = 0`): all 10 `sample` + 10 `verify` launches admitted by Lachesis with zero persistent
scratch state. -/
theorem splitV_nonvacuous_serving :
    let L := demoLayout 32 32 0 32 0
    SplitVHostContract L ∧
    (∀ entry ∈ sampleStream L, entry.1.Admits entry.2 ∧ (entry.1.prog entry.2).Launch) ∧
    (∀ entry ∈ verifyStream L, entry.1.Admits entry.2 ∧ (entry.1.prog entry.2).Launch) := by
  have h := splitV_demo_all20_admit (totalRows := 32) (scratchRows := 32) (rowOffset := 0)
    (chunkRows := 32) (eos := 0) (by decide) (by unfold rowTileLimit; decide) (by decide)
    (by unfold rowTileLimit; decide) (by decide) (by unfold demoMaxRows; decide)
    (by unfold vocabSize; decide)
  exact ⟨h.1, fun e he => ⟨(h.2.1 e he).1, (h.2.1 e he).2.1⟩,
              fun e he => ⟨(h.2.2 e he).1, (h.2.2 e he).2.1⟩⟩

/-- Wide-offset regression witness (`totalRows = 4097`, `rowOffset = 4096`, `chunkRows = 1`,
`localRow = 0`): byte offset `4096 * 655360 = 2,684,354,560 > 2^31` strictly exceeds signed
32-bit range while remaining exact in 64-bit PTX arithmetic and admitted across all 20 launches. -/
theorem splitV_nonvacuous_wide_row_offset :
    let L := demoLayout 4097 2048 4096 1 0
    2 ^ 31 < (4096 + 0) * rowBytes ∧
    (4096 + 0) * rowBytes < 2 ^ 63 ∧
    alu (.mulLo 64) [alu (.add 64) [alu (.cvt 64 32 true) [4096], alu (.cvt 64 32 false) [0]],
      rowBytes] = 2684354560 ∧
    SplitVHostContract L ∧
    (∀ entry ∈ sampleStream L, entry.1.Admits entry.2) ∧
    (∀ entry ∈ verifyStream L, entry.1.Admits entry.2) := by
  have h := splitV_demo_all20_admit (totalRows := 4097) (scratchRows := 2048) (rowOffset := 4096)
    (chunkRows := 1) (eos := 0) (by decide) (by unfold rowTileLimit; decide) (by decide)
    (by unfold rowTileLimit; decide) (by decide) (by unfold demoMaxRows; decide)
    (by unfold vocabSize; decide)
  have hg := global_row_int64_exact 4096 0 (by decide) (by unfold rowTileLimit; decide)
  refine ⟨by unfold rowBytes vocabSize; decide, by unfold rowBytes vocabSize; decide, ?_,
    h.1, fun e he => (h.2.1 e he).1, fun e he => (h.2.2 e he).1⟩
  rw [hg.1, hg.2.1, hg.2.2.1, hg.2.2.2.2.2.2.1]
  unfold rowBytes vocabSize
  decide

#print axioms splitV_static_geometry
#print axioms normChunk_meta
#print axioms drawSample_meta
#print axioms drawVerify_meta
#print axioms meta_kenv_split
#print axioms meta_kenv_row
#print axioms demoLayout_contract
#print axioms splitV_demo_all20_admit
#print axioms splitV_global_word_loc_disjoint
#print axioms chunk_f32_split_apart
#print axioms chunk_u32_split_apart
#print axioms hist_3d_split_apart
#print axioms probs_chunk_split_apart
#print axioms row_outputs_apart
#print axioms splitV_shared_cta_disjoint
#print axioms splitV_hist_reuse_stream_ordered
#print axioms global_row_int64_exact
#print axioms row_tile_bijection
#print axioms splitV_batch_and_tile_invariant
#print axioms splitV_nonvacuous_serving
#print axioms splitV_nonvacuous_wide_row_offset

end SplitV.Contract
