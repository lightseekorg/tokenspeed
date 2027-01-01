import TailSafe
import Proofs.Kit.Kit
import Proofs.Kit.Launch
import Proofs.Kit.Param

namespace TS856.Scan
open Lachesis Lachesis.Front Lachesis.Exec TwoLevel FixedSelection
set_option maxHeartbeats 16000000
set_option maxRecDepth 120000

/-!
# Multi-Thread Launch Contract and Tail Execution Bridge for `sample.rn.ptx`

Connects Slice A (`TailSafe.lean`, `ScanExec.lean`, `PhiloxBounds.lean`,
`ScanCertificate.lean`) to Lachesis's multi-thread launch layer (`KLaunch`,
`KEnv`, `KLaunch.prog`, `KLaunch.locate`, `Exec.Admitted`, `Exec.Rounds`,
`Prog.Met`) for `sample.rn.ptx` (`rounded.program`):

1. **Exact decoded metadata of `sample.rn.ptx` (`rounded.program`)**:
   - `sm_103a` (B300 / `Env.b300 = 103`), `.reqntid 256, 1, 1`, `peers = false`,
     `paired = false`, `warned.unfused = 0 ∧ warned.guardedUni = 0`,
     `sregs = [.ctaid .x, .tid .x]`, 10 parameters (9 16-byte CuTe tensor
     descriptors + 4-byte `eos`), 1 `.extern .shared` array `__dynamic_shmem__0`
     at `sharedBase = 1024`, zero `.global` and zero `.local` variables.
2. **Host launch contract (`DeepInferContract`)**:
   - Purely host/launch-level contract matching `sampling.py`'s ABI:
     grid `(B, 1, 1)` with `0 < B`, block `(256, 1, 1)`, cluster `(1, 1, 1)`,
     `25684 ≤ dyn` with `1024 + dyn ≤ slotSize`, `eos < 163840`, aligned
     written input buffers (`logits`, `temperatures`, `top_ps`, `top_ks`,
     `max_gaps`, `seeds`, `positions`), aligned output buffers (`probs`, `ids`),
     and output-vs-input / output-vs-output non-aliasing.
3. **Parametric non-vacuity (`demoLaunch_admits`, `rounded_launch_admits`)**:
   - Proves `(demoLaunch B eos).Admits rounded.program ∧ DeepInferContract (demoLaunch B eos) rounded.program`
     for every `1 ≤ B ≤ 4096` and `eos < 163840`, discharging the `KernelClaim`
     existential launch witness (`∃ ℓ, ℓ.Admits rounded.program ∧ DeepInferContract ℓ rounded.program`).
4. **General `KLaunch` / `KEnv` / `Loc`-level address validity & isolation**:
   - `(ℓ.prog rounded.program).Launch` (`rounded_prog_launch`), `ℓ.maps = []` (`rounded_no_maps`),
     `KEnv` and exact initial special registers (`%ctaid.x = c`, `%tid.x = t`).
   - Exact `Loc`-level global output validity (`rounded_ids_elems`), inter-CTA
     `Loc` disjointness (`rounded_ids_loc_disjoint`), and `Loc`-discharged final
     store step (`rounded_ids_store_step`) for all three exit outcomes (`eos`,
     `0xFFFFFFFF`, `id < 163840`).
   - Exact `Loc`-level global probability load validity (`rounded_probs_elems`)
     for all `col < 163840`, inter-CTA `probs` disjointness, and `probs`/`ids`
     `Loc` disjointness (`rounded_probs_ids_loc_disjoint`).
   - Exact `Loc`-level dynamic shared-memory validity (`rounded_shared_elems`),
     intra-CTA thread uniformity, and inter-CTA shared `Loc` isolation
     (`rounded_shared_cta_disjoint`).
5. **Explicit PC 5567 handoff contract (`TailEntryContract`) & bridge
   (`tail_launch_bridge`)**:
   - States the exact register/memory precondition at PC 5567 that Slice B
     (PC 0–5566, `Filter*`) supplies, and packages the complete Slice-A +
     Lachesis launch guarantees from PC 5567 through `exit` (PC 5916).

## Scope & Remaining Obligations for Full PC 0–5917 `KernelClaim`
This module discharges the host/launch layer (`KLaunch.Admits`, `Prog.Launch`,
`KEnv`, `Loc`-level global/shared resolution and disjointness) and connects it
to the verified PC 5567–5917 tail (`TailSafe`). Full end-to-end
`KernelClaim rounded DeepInferContract` additionally requires:
- Slice B's PC 0–5566 execution/safety walk establishing `TailEntryContract` at
  PC 5567 (including `_normalizer`, `_threshold` atomic shared histogram,
  `_min_p_floor`, `_retained`, and final `probs` write + group totals), and
- Whole-kernel Lachesis `Prog.Safe` + `Realizable` composition across PC 0–5917
  (plus addressing the upstream `sample.ptx` vs `sample.rn.ptx` unmarked-FP
  rounding gap at the CuTe DSL compiler boundary).
-/

/-! ## Constants & Host Contract Accessors -/

/-- Vocabulary size specialized into `sample.rn.ptx` (`163840 = 80 * 2048`). -/
def vocabSize : Nat := 163840

/-- Row stride in bytes for FP32 `logits` and `probs` (`163840 * 4 = 655360`). -/
def rowBytes : Nat := 4 * vocabSize

/-- Minimum dynamic shared memory required by `sample.rn.ptx` (bytes):
`scratch[8]*4 + cp[2049]*4 + reduction[256]*4 + counts[2048]*4 + masses[2048]*4
+ scratch2[8]*4 + state[4]*4 = 25684`. Tail PC 5567–5917 uses offsets `[0, 8228)`. -/
def minDynSmem : Nat := 25684

/-- Tail dynamic shared memory footprint in bytes (`scratch[8]*4 + cp[2049]*4 = 8228`). -/
def tailSmemBytes : Nat := 8228

/-- Name of the sole `.extern .shared` array in `sample.rn.ptx`. -/
def dynSmemName : String := "__dynamic_shmem__0"

/-- Batch size (one CTA per row in `grid.x`). -/
def batchSize (ℓ : KLaunch) : Nat := ℓ.grid.1

/-- Low 64-bit pointer stored in a 16-byte CuTe tensor descriptor parameter. -/
def ptrArg (ℓ : KLaunch) (i : Nat) : Nat := (ℓ.args.getD i 0) % 2 ^ 64

def logitsPtr (ℓ : KLaunch) : Nat := ptrArg ℓ 0
def tempsPtr (ℓ : KLaunch) : Nat := ptrArg ℓ 1
def topPsPtr (ℓ : KLaunch) : Nat := ptrArg ℓ 2
def topKsPtr (ℓ : KLaunch) : Nat := ptrArg ℓ 3
def maxGapsPtr (ℓ : KLaunch) : Nat := ptrArg ℓ 4
def probsPtr (ℓ : KLaunch) : Nat := ptrArg ℓ 5
def seedsPtr (ℓ : KLaunch) : Nat := ptrArg ℓ 6
def positionsPtr (ℓ : KLaunch) : Nat := ptrArg ℓ 7
def idsPtr (ℓ : KLaunch) : Nat := ptrArg ℓ 8
def eosArg (ℓ : KLaunch) : Nat := ℓ.args.getD 9 0

/-- `n` bytes from address `p` lie inside one global allocation of `ℓ`. -/
def HasBuffer (ℓ : KLaunch) (p n : Nat) : Prop :=
  ∃ A ∈ ℓ.allocs, A.base ≤ p ∧ p + n ≤ A.base + A.size

/-- `n` bytes from address `p` lie inside one global allocation and are host-initialized. -/
def HasWritten (ℓ : KLaunch) (p n : Nat) : Prop :=
  ∃ A ∈ ℓ.allocs, A.base ≤ p ∧ p + n ≤ A.base + A.size ∧
    ∀ j < n, (A.init (p - A.base + j)).isSome

/-- Two global byte intervals `[p, p + n)` and `[q, q + m)` do not overlap. -/
def BufApart (p n q m : Nat) : Prop :=
  p + n ≤ q ∨ q + m ≤ p

/-- Read-only host input buffers `(base, alignment, byteLength)` of `sample.rn.ptx`. -/
def inputSpecs (ℓ : KLaunch) : List (Nat × Nat × Nat) :=
  [ (logitsPtr ℓ, 16, batchSize ℓ * rowBytes),
    (tempsPtr ℓ, 4, 4 * batchSize ℓ),
    (topPsPtr ℓ, 4, 4 * batchSize ℓ),
    (topKsPtr ℓ, 4, 4 * batchSize ℓ),
    (maxGapsPtr ℓ, 4, 4 * batchSize ℓ),
    (seedsPtr ℓ, 8, 8 * batchSize ℓ),
    (positionsPtr ℓ, 8, 8 * batchSize ℓ) ]

/-- Kernel-written global output buffers `(base, alignment, byteLength)` of `sample.rn.ptx`. -/
def outputSpecs (ℓ : KLaunch) : List (Nat × Nat × Nat) :=
  [ (probsPtr ℓ, 16, batchSize ℓ * rowBytes),
    (idsPtr ℓ, 4, 4 * batchSize ℓ) ]

/-- Host contract for `sample.rn.ptx` (`draw_rows`, `vocab = 163840`, non-verify mode).
States only host/launch premises (shape, dynamic shared bytes, EOS range, buffer
bounds/alignment/initialization, and output non-aliasing), never code or run properties. -/
structure DeepInferContract (ℓ : KLaunch) (_d : KDecoded) : Prop where
  batch_pos : 0 < ℓ.grid.1
  grid_yz : ℓ.grid.2 = (1, 1)
  block_shape : ℓ.block = (256, 1, 1)
  cluster_shape : ℓ.cluster = (1, 1, 1)
  dyn_min : minDynSmem ≤ ℓ.dyn
  dyn_fit : sharedBase + ℓ.dyn ≤ slotSize
  eos_lt : eosArg ℓ < vocabSize
  inputs_ok : ∀ spec ∈ inputSpecs ℓ,
    spec.1 % spec.2.1 = 0 ∧ HasWritten ℓ spec.1 spec.2.2
  outputs_ok : ∀ spec ∈ outputSpecs ℓ,
    spec.1 % spec.2.1 = 0 ∧ HasBuffer ℓ spec.1 spec.2.2
  outputs_apart :
    BufApart (probsPtr ℓ) (batchSize ℓ * rowBytes) (idsPtr ℓ) (4 * batchSize ℓ)
  outputs_apart_inputs : ∀ o ∈ outputSpecs ℓ, ∀ x ∈ inputSpecs ℓ,
    BufApart o.1 o.2.2 x.1 x.2.2

/-! ## Exact Decoded Metadata of `sample.rn.ptx` (`rounded.program`) -/

theorem rounded_target : rounded.program.target = .a 103 := by rfl
theorem rounded_runs_b300 : rounded.program.target.Runs Env.b300 := by decide
theorem rounded_dirs : rounded.program.dirs = [.reqntid (256, 1, 1)] := by rfl
theorem rounded_peers : rounded.program.peers = false := by rfl
theorem rounded_paired : rounded.program.paired = false := by rfl
theorem rounded_ext : rounded.program.ext = some dynSmemName := by rfl
theorem rounded_sregs : rounded.program.sregs = [.ctaid .x, .tid .x] := by rfl
theorem rounded_params_len : rounded.program.params.length = 10 := by rfl
theorem rounded_params_sizes :
    rounded.program.params.map (·.size) = [16, 16, 16, 16, 16, 16, 16, 16, 16, 4] := by rfl
theorem rounded_params_bases :
    rounded.program.params.map (·.base) =
      [262144, 524288, 786432, 1048576, 1310720, 1572864, 1835008, 2097152, 2359296, 2621440] := by
  rfl
theorem rounded_params_nodup : (rounded.program.params.map (·.name)).Nodup := by decide
theorem rounded_no_global : (rounded.program.V.vars.filter (·.space == .global)).isEmpty = true := by
  rfl
theorem rounded_no_local : (rounded.program.V.vars.filter (·.space == .local)).isEmpty = true := by
  rfl
theorem rounded_shared_vars :
    rounded.program.V.vars.filter (·.space == .shared) =
      [{ name := dynSmemName, space := .shared, base := sharedBase, size := 0, align := 1024,
         init := [] }] := by
  rfl
theorem rounded_nonshared_all_param :
    (rounded.program.V.vars.filter (·.space != .shared)).all (·.space == .param) = true := by
  rfl
theorem rounded_params_max_size :
    rounded.program.params.all (fun q => decide (q.size ≤ 16)) = true := by
  rfl

/-- `rounded.program` declares no `.global` variables, so `Vars.locate` in `.global` is always `none`. -/
theorem rounded_locate_global_none (dyn c t al n : Nat) :
    (rounded.program.vars dyn).locate c t .global al n = none := by
  rw [rounded.program.vars_locate dyn (sp := .global) (by decide)]
  unfold Vars.locate
  rw [List.isEmpty_iff.mp rounded_no_global]
  rfl

/-- `rounded.program` declares no `.local` variables. -/
theorem rounded_locate_local_none (dyn c t al n : Nat) :
    (rounded.program.vars dyn).locate c t .local al n = none := by
  rw [rounded.program.vars_locate dyn (sp := .local) (by decide)]
  unfold Vars.locate
  rw [List.isEmpty_iff.mp rounded_no_local]
  rfl

/-- Generic lookup below `sharedGeneric` never hits any declared variable of `rounded.program`. -/
theorem rounded_locateIn_generic_low (dyn : Nat) (K : Clusters) (c t al n : Nat)
    (hn : n < sharedGeneric) :
    (rounded.program.vars dyn).locateIn K c t .generic al n = none := by
  have h1 : ¬(sharedGeneric ≤ n ∧ n - sharedGeneric < PTX.vol K.shape * PTX.ctaSharedWindow) := by
    omega
  have h2 : ¬(localGeneric ≤ n ∧ n - localGeneric < slotSpace) := by
    have : sharedGeneric < localGeneric := by decide
    omega
  rw [Vars.locateIn_generic, ite_eq_right (fun h => absurd h h1),
    ite_eq_right (fun h => absurd h h2)]
  exact rounded_locate_global_none dyn c t al n

/-- Global-window lookup in `rounded.program` always delegates directly to `ℓ.allocLoc`. -/
theorem rounded_env_locate_global (ℓ : KLaunch) (c t al n : Nat) :
    (ℓ.env rounded.program c t).locate (.sp .global) al n = ℓ.allocLoc al n := by
  have hnone : (rounded.program.vars ℓ.dyn).locateIn ℓ.clusters c t (.sp .global) al n = none := by
    simp only [Vars.locateIn]
    exact rounded_locate_global_none ℓ.dyn c t al n
  simp only [KLaunch.env, Front.threadEnv, KLaunch.locate, hnone]

/-- Exact shared-memory variable list after sizing `__dynamic_shmem__0` to `dyn` bytes. -/
theorem rounded_vars_shared (dyn : Nat) :
    (rounded.program.vars dyn).vars.filter (·.space == .shared) =
      [{ name := dynSmemName, space := .shared, base := sharedBase, size := dyn, align := 1024,
         init := [] }] := by
  rw [KDecoded.vars_shared, rounded_shared_vars]
  simp [rounded_ext]

/-- Exact shared-memory byte lookup in `rounded.program` for CTA `c`, thread `t`. -/
theorem rounded_locate_shared (dyn c t al n : Nat) :
    (rounded.program.vars dyn).locate c t .shared al n =
      if sharedBase ≤ n ∧ n < sharedBase + dyn ∧ 1024 % al = 0 ∧ (n - sharedBase) % al = 0 then
        some (.byte dynSmemName (some (c, none)) (n - sharedBase))
      else none := by
  unfold Vars.locate
  rw [rounded_vars_shared]
  simp only [List.findSome?_cons, List.findSome?_nil, Bool.and_eq_true, decide_eq_true_eq,
    beq_iff_eq, and_assoc]
  split_ifs <;> rfl

/-! ## Parametric Concrete Launch Witness & Non-Vacuity (`demoLaunch_admits`) -/

/-- Stride separating concrete demo allocations (`2^32` bytes = 4 GiB per buffer;
holds up to `B = 4096` rows of `163840 * 4 = 655360` bytes while keeping all 9
buffers strictly below `sharedGeneric = 2^40`). -/
def demoStride : Nat := 2 ^ 32

/-- Nine pairwise-disjoint host allocations for `B` rows (`logits`, `temperatures`,
`top_ps`, `top_ks`, `max_gaps`, `probs`, `seeds`, `positions`, `ids`). -/
def demoAllocs (B : Nat) : List Alloc :=
  [ ⟨1 * demoStride, B * rowBytes, fun _ => some 0⟩,
    ⟨2 * demoStride, 4 * B, fun _ => some 0⟩,
    ⟨3 * demoStride, 4 * B, fun _ => some 0⟩,
    ⟨4 * demoStride, 4 * B, fun _ => some 0⟩,
    ⟨5 * demoStride, 4 * B, fun _ => some 0⟩,
    ⟨6 * demoStride, B * rowBytes, fun _ => none⟩,
    ⟨7 * demoStride, 8 * B, fun _ => some 0⟩,
    ⟨8 * demoStride, 8 * B, fun _ => some 0⟩,
    ⟨9 * demoStride, 4 * B, fun _ => none⟩ ]

/-- Concrete B300 launch of `sample.rn.ptx` for batch size `B` and EOS token `eos`. -/
def demoLaunch (B eos : Nat) : KLaunch :=
  { grid := (B, 1, 1)
    block := (256, 1, 1)
    dyn := minDynSmem
    args :=
      [ 1 * demoStride, 2 * demoStride, 3 * demoStride, 4 * demoStride,
        5 * demoStride, 6 * demoStride, 7 * demoStride, 8 * demoStride,
        9 * demoStride, eos ]
    allocs := demoAllocs B
    arch := Env.b300
    maps := []
    mapOf := fun _ => none
    gridid := 0
    leader := fun _ _ _ => 0
    policy := fun _ => false
    cluster := (1, 1, 1) }

private theorem demoAlloc_bounds {B : Nat} (hBmax : B ≤ 4096) {A : Alloc}
    (hA : A ∈ demoAllocs B) :
    ∃ k : Nat, 1 ≤ k ∧ k ≤ 9 ∧ A.base = k * demoStride ∧ A.size ≤ demoStride := by
  simp only [demoAllocs, List.mem_cons, List.not_mem_nil, or_false] at hA
  rcases hA with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact ⟨1, by omega, by omega, rfl, by dsimp only; unfold rowBytes vocabSize demoStride; omega⟩
  · exact ⟨2, by omega, by omega, rfl, by dsimp only; unfold demoStride; omega⟩
  · exact ⟨3, by omega, by omega, rfl, by dsimp only; unfold demoStride; omega⟩
  · exact ⟨4, by omega, by omega, rfl, by dsimp only; unfold demoStride; omega⟩
  · exact ⟨5, by omega, by omega, rfl, by dsimp only; unfold demoStride; omega⟩
  · exact ⟨6, by omega, by omega, rfl, by dsimp only; unfold rowBytes vocabSize demoStride; omega⟩
  · exact ⟨7, by omega, by omega, rfl, by dsimp only; unfold demoStride; omega⟩
  · exact ⟨8, by omega, by omega, rfl, by dsimp only; unfold demoStride; omega⟩
  · exact ⟨9, by omega, by omega, rfl, by dsimp only; unfold demoStride; omega⟩

private theorem demoAlloc_index {B k : Nat} {A : Alloc} (hBmax : B ≤ 4096)
    (hA : (demoAllocs B)[k]? = some A) :
    A.base = (k + 1) * demoStride ∧ A.size ≤ demoStride := by
  have hlen : k < 9 := by
    have := (List.getElem?_eq_some_iff.mp hA).1
    simpa [demoAllocs] using this
  interval_cases k <;> simp only [demoAllocs, List.getElem?_cons_zero, List.getElem?_cons_succ,
    Option.some.injEq] at hA <;> subst hA <;>
    exact ⟨rfl, by dsimp only; unfold demoStride; (try unfold rowBytes vocabSize); omega⟩

/-- Every `demoLaunch B eos` (`1 ≤ B ≤ 4096`, `eos < 163840`) satisfies both
Lachesis's `KLaunch.Admits rounded.program` and `DeepInferContract`. -/
theorem demoLaunch_admits (B eos : Nat) (hB : 0 < B) (hBmax : B ≤ 4096)
    (heos : eos < vocabSize) :
    (demoLaunch B eos).Admits rounded.program ∧
      DeepInferContract (demoLaunch B eos) rounded.program := by
  have hgrid_lt : B < 2 ^ 31 := by omega
  have hrow_le : B * rowBytes ≤ demoStride := by unfold rowBytes vocabSize demoStride; omega
  have hshared_fit : sharedBase + minDynSmem ≤ slotSize := by
    unfold sharedBase minDynSmem slotSize; decide
  have hadm : (demoLaunch B eos).Admits rounded.program := by
    refine
      { grid := ⟨hgrid_lt, by simp [demoLaunch], by simp [demoLaunch]⟩
        block := ⟨by simp [demoLaunch], by simp [demoLaunch], by simp [demoLaunch]⟩
        launchable := ?_
        target := rounded_runs_b300
        shared := ?_
        args := by simp [demoLaunch, rounded_params_len]
        sizes := ?_
        below := ?_
        apart := ?_
        windows := ?_
        vars := ?_
        mapsApart := List.Pairwise.nil
        maps := fun _ hp => nomatch hp }
    · rw [rounded_dirs, rounded_peers]
      refine ⟨by simpa [demoLaunch, PTX.vol] using hB, by simp [demoLaunch, PTX.vol],
        ⟨Nat.one_dvd _, Nat.one_dvd _, Nat.one_dvd _⟩, by simp [demoLaunch, PTX.vol],
        fun h => Bool.noConfusion h, fun d hd => ?_⟩
      simp only [List.mem_singleton] at hd
      subst hd
      rfl
    · intro v hv hsp
      have hmem : v ∈ (rounded.program.vars minDynSmem).vars.filter (·.space == .shared) :=
        List.mem_filter.mpr ⟨hv, by simp [hsp]⟩
      rw [rounded_vars_shared] at hmem
      simp only [List.mem_singleton] at hmem
      subst hmem
      exact hshared_fit
    · intro p n hpn
      have hzip := List.mem_iff_getElem.mp hpn
      obtain ⟨i, hi, heq⟩ := hzip
      have hlen_p : rounded.program.params.length = 10 := rounded_params_len
      have hi10 : i < 10 := by
        simp only [List.length_zip, demoLaunch, hlen_p, List.length_cons, List.length_nil] at hi
        omega
      have hsz_list := rounded_params_sizes
      have hpi : p.size = ([16, 16, 16, 16, 16, 16, 16, 16, 16, 4])[i]'(by simpa using hi10) := by
        have h1 : (rounded.program.params.map (·.size))[i]'(by simp [hlen_p]; exact hi10) = p.size := by
          rw [List.getElem_map]
          have hp := congrArg Prod.fst heq
          simp only [List.getElem_zip] at hp
          exact congrArg Var.size hp
        rw [← h1]
        simp only [hsz_list]
      have hni : n = ((demoLaunch B eos).args)[i]'(by simp [demoLaunch]; exact hi10) := by
        have hn := congrArg Prod.snd heq
        simp only [List.getElem_zip] at hn
        exact hn.symm
      rw [hpi, hni]
      interval_cases i <;>
        simp only [demoLaunch, List.getElem_cons_zero, List.getElem_cons_succ] <;>
        first
        | (unfold demoStride; decide)
        | (unfold vocabSize at heos; omega)
    · intro A hA
      obtain ⟨k, _, hk9, hb, hs⟩ := demoAlloc_bounds hBmax hA
      rw [hb]
      have : k * demoStride + A.size ≤ 10 * demoStride := by
        have hmul : k * demoStride ≤ 9 * demoStride := Nat.mul_le_mul_right _ hk9
        omega
      have h10 : 10 * demoStride < 2 ^ 64 := by unfold demoStride; decide
      omega
    · intro k k' A A' hA hA' hne
      obtain ⟨hb, hs⟩ := demoAlloc_index hBmax hA
      obtain ⟨hb', hs'⟩ := demoAlloc_index hBmax hA'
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
      obtain ⟨k, _, hk9, hb, hs⟩ := demoAlloc_bounds hBmax hA
      have hlt_sh : A.base + A.size ≤ sharedGeneric := by
        rw [hb]
        have hmul : k * demoStride ≤ 9 * demoStride := Nat.mul_le_mul_right _ hk9
        have h10 : 10 * demoStride ≤ sharedGeneric := by unfold demoStride sharedGeneric; decide
        omega
      have hsh_le : sharedGeneric ≤ b := by
        cases s <;> simp only [genericWindow, reduceCtorEq, Option.some.injEq, Prod.mk.injEq] at hw
        · exact hw.1 ▸ le_rfl
        · rw [← hw.1]; unfold sharedGeneric paramGeneric; decide
        · rw [← hw.1]; unfold sharedGeneric localGeneric; decide
      exact Or.inl (Nat.le_trans hlt_sh hsh_le)
    · intro A hA c t n hlo hhi
      obtain ⟨k, _, hk9, hb, hs⟩ := demoAlloc_bounds hBmax hA
      have hn_lt : n < sharedGeneric := by
        have hmul : k * demoStride ≤ 9 * demoStride := Nat.mul_le_mul_right _ hk9
        have h10 : 10 * demoStride < sharedGeneric := by unfold demoStride sharedGeneric; decide
        omega
      exact rounded_locateIn_generic_low minDynSmem _ c t 1 n hn_lt
  have hmod : ∀ k : Nat, k ≤ 9 → (k * demoStride) % 2 ^ 64 = k * demoStride := fun k hk => by
    apply Nat.mod_eq_of_lt
    have hmul : k * demoStride ≤ 9 * demoStride := Nat.mul_le_mul_right _ hk
    have h9 : 9 * demoStride < 2 ^ 64 := by unfold demoStride; decide
    omega
  have hcon : DeepInferContract (demoLaunch B eos) rounded.program := by
    refine
      { batch_pos := hB
        grid_yz := rfl
        block_shape := rfl
        cluster_shape := rfl
        dyn_min := le_rfl
        dyn_fit := hshared_fit
        eos_lt := heos
        inputs_ok := ?_
        outputs_ok := ?_
        outputs_apart := ?_
        outputs_apart_inputs := ?_ }
    · intro spec hspec
      simp only [inputSpecs, logitsPtr, tempsPtr, topPsPtr, topKsPtr, maxGapsPtr, seedsPtr,
        positionsPtr, ptrArg, batchSize, demoLaunch, List.getD_cons_zero, List.getD_cons_succ,
        List.mem_cons, List.not_mem_nil, or_false] at hspec
      rcases hspec with rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · refine ⟨by dsimp only; rw [hmod 1 (by omega)]; unfold demoStride; decide,
          ⟨⟨1 * demoStride, B * rowBytes, fun _ => some 0⟩, by simp [demoLaunch, demoAllocs],
           by dsimp only; rw [hmod 1 (by omega)], by dsimp only; rw [hmod 1 (by omega)],
           fun _ _ => rfl⟩⟩
      · refine ⟨by dsimp only; rw [hmod 2 (by omega)]; unfold demoStride; decide,
          ⟨⟨2 * demoStride, 4 * B, fun _ => some 0⟩, by simp [demoLaunch, demoAllocs],
           by dsimp only; rw [hmod 2 (by omega)], by dsimp only; rw [hmod 2 (by omega)],
           fun _ _ => rfl⟩⟩
      · refine ⟨by dsimp only; rw [hmod 3 (by omega)]; unfold demoStride; decide,
          ⟨⟨3 * demoStride, 4 * B, fun _ => some 0⟩, by simp [demoLaunch, demoAllocs],
           by dsimp only; rw [hmod 3 (by omega)], by dsimp only; rw [hmod 3 (by omega)],
           fun _ _ => rfl⟩⟩
      · refine ⟨by dsimp only; rw [hmod 4 (by omega)]; unfold demoStride; decide,
          ⟨⟨4 * demoStride, 4 * B, fun _ => some 0⟩, by simp [demoLaunch, demoAllocs],
           by dsimp only; rw [hmod 4 (by omega)], by dsimp only; rw [hmod 4 (by omega)],
           fun _ _ => rfl⟩⟩
      · refine ⟨by dsimp only; rw [hmod 5 (by omega)]; unfold demoStride; decide,
          ⟨⟨5 * demoStride, 4 * B, fun _ => some 0⟩, by simp [demoLaunch, demoAllocs],
           by dsimp only; rw [hmod 5 (by omega)], by dsimp only; rw [hmod 5 (by omega)],
           fun _ _ => rfl⟩⟩
      · refine ⟨by dsimp only; rw [hmod 7 (by omega)]; unfold demoStride; decide,
          ⟨⟨7 * demoStride, 8 * B, fun _ => some 0⟩, by simp [demoLaunch, demoAllocs],
           by dsimp only; rw [hmod 7 (by omega)], by dsimp only; rw [hmod 7 (by omega)],
           fun _ _ => rfl⟩⟩
      · refine ⟨by dsimp only; rw [hmod 8 (by omega)]; unfold demoStride; decide,
          ⟨⟨8 * demoStride, 8 * B, fun _ => some 0⟩, by simp [demoLaunch, demoAllocs],
           by dsimp only; rw [hmod 8 (by omega)], by dsimp only; rw [hmod 8 (by omega)],
           fun _ _ => rfl⟩⟩
    · intro spec hspec
      simp only [outputSpecs, probsPtr, idsPtr, ptrArg, batchSize, demoLaunch,
        List.getD_cons_zero, List.getD_cons_succ, List.mem_cons, List.not_mem_nil, or_false] at hspec
      rcases hspec with rfl | rfl
      · refine ⟨by dsimp only; rw [hmod 6 (by omega)]; unfold demoStride; decide,
          ⟨⟨6 * demoStride, B * rowBytes, fun _ => none⟩, by simp [demoLaunch, demoAllocs],
           by dsimp only; rw [hmod 6 (by omega)], by dsimp only; rw [hmod 6 (by omega)]⟩⟩
      · refine ⟨by dsimp only; rw [hmod 9 (by omega)]; unfold demoStride; decide,
          ⟨⟨9 * demoStride, 4 * B, fun _ => none⟩, by simp [demoLaunch, demoAllocs],
           by dsimp only; rw [hmod 9 (by omega)], by dsimp only; rw [hmod 9 (by omega)]⟩⟩
    · unfold BufApart probsPtr idsPtr ptrArg batchSize demoLaunch
      simp only [List.getD_cons_zero, List.getD_cons_succ]
      rw [hmod 6 (by omega), hmod 9 (by omega)]
      left
      unfold demoStride at hrow_le ⊢
      omega
    · intro o ho x hx
      simp only [outputSpecs, inputSpecs, probsPtr, idsPtr, logitsPtr, tempsPtr, topPsPtr,
        topKsPtr, maxGapsPtr, seedsPtr, positionsPtr, ptrArg, batchSize, demoLaunch,
        List.getD_cons_zero, List.getD_cons_succ, List.mem_cons, List.not_mem_nil, or_false] at ho hx
      rcases ho with rfl | rfl <;>
        rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        unfold BufApart <;>
        simp only [hmod 1 (by omega), hmod 2 (by omega), hmod 3 (by omega), hmod 4 (by omega),
          hmod 5 (by omega), hmod 6 (by omega), hmod 7 (by omega), hmod 8 (by omega),
          hmod 9 (by omega)] <;>
        (unfold demoStride at hrow_le ⊢; omega)
  exact ⟨hadm, hcon⟩

/-- Non-vacuity witness for `KernelClaim rounded DeepInferContract`: a real B300
32-row launch admitted by Lachesis and satisfying `DeepInferContract`. -/
theorem rounded_launch_admits :
    ∃ ℓ : KLaunch, ℓ.Admits rounded.program ∧ DeepInferContract ℓ rounded.program :=
  ⟨demoLaunch 32 0, demoLaunch_admits 32 0 (by decide) (by decide) (by unfold vocabSize; decide)⟩

/-! ## General Launch & `KEnv` Properties for Any Admitted Launch -/

/-- No tensor maps can be passed to `sample.rn.ptx`, because every parameter is at
most 16 bytes wide (a tensor map requires 128 bytes inside a parameter). -/
theorem rounded_no_maps {ℓ : KLaunch} (ha : ℓ.Admits rounded.program) : ℓ.maps = [] := by
  rw [List.eq_nil_iff_forall_not_mem]
  intro p hp
  obtain ⟨-, ⟨q, n, hq, h1, h2, -⟩, -⟩ := ha.maps p hp
  have hmem : q ∈ rounded.program.params := (List.of_mem_zip hq).1
  have hsz : q.size ≤ 16 := of_decide_eq_true (List.all_eq_true.mp rounded_params_max_size q hmem)
  omega

/-- Every launch admitted by `rounded.program` and `DeepInferContract` satisfies
Lachesis's `Prog.Launch`, has 256 threads per CTA, `B` CTAs, and zero tensor maps. -/
theorem rounded_prog_launch {ℓ : KLaunch} (ha : ℓ.Admits rounded.program)
    (hc : DeepInferContract ℓ rounded.program) :
    (ℓ.prog rounded.program).Launch ∧
    ℓ.nthreads = 256 ∧
    ℓ.nctas = ℓ.grid.1 ∧
    ℓ.maps = [] := by
  refine ⟨ℓ.prog_launch rounded.program ha, ?_, ?_, rounded_no_maps ha⟩
  · simp [KLaunch.nthreads, PTX.vol, hc.block_shape]
  · simp [KLaunch.nctas, PTX.vol, hc.grid_yz]

/-- Every thread environment `(c, t)` of an admitted launch of `sample.rn.ptx`
satisfies `KEnv`, has no CTA pair, runs `rounded.program.body`, and initializes
registers `0` and `1` to `%ctaid.x = c` and `%tid.x = t`. -/
theorem rounded_kenv {ℓ : KLaunch} (_ha : ℓ.Admits rounded.program)
    (hc : DeepInferContract ℓ rounded.program) (c : Fin ℓ.nctas) (t : Fin ℓ.nthreads) :
    KEnv (ℓ.env rounded.program c t) rounded.program
      (sregOf ℓ.clusters ℓ.block ℓ.gridid c (ℓ.env rounded.program c t)) ∧
    (ℓ.env rounded.program c t).pair = none ∧
    (ℓ.env rounded.program c t).tid = t.val ∧
    (ℓ.env rounded.program c t).initial 0 = some c.val ∧
    (ℓ.env rounded.program c t).initial 1 = some t.val := by
  have hk := ℓ.kenv rounded.program c t
  have hnc : ℓ.nctas = ℓ.grid.1 := by simp [KLaunch.nctas, PTX.vol, hc.grid_yz]
  have hnt : ℓ.nthreads = 256 := by simp [KLaunch.nthreads, PTX.vol, hc.block_shape]
  have hc_lt : c.val < ℓ.grid.1 := hnc ▸ c.isLt
  have ht_lt : t.val < 256 := hnt ▸ t.isLt
  refine ⟨hk, hk.pair rounded_paired, rfl, ?_, ?_⟩
  · rw [hk.initial 0, rounded_sregs]
    simp only [List.getElem?_cons_zero, Option.map_some, sregOf, pos, coord, KLaunch.clusters]
    exact congrArg some (Nat.mod_eq_of_lt hc_lt)
  · rw [hk.initial 1, rounded_sregs]
    simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.map_some, sregOf,
      KLaunch.env_tid, hc.block_shape, pos, coord]
    exact congrArg some (Nat.mod_eq_of_lt ht_lt)

/-! ## `Loc`-Level Global Output & Probability Validity and Inter-CTA Disjointness -/

/-- Helper: resolve a single 4-byte aligned global access inside an allocation to its
exact 4-byte `Loc` footprint in `ℓ.env rounded.program c t`. -/
theorem rounded_global_word_elems {ℓ : KLaunch} (ha : ℓ.Admits rounded.program)
    (c t : Nat) {addr : Nat} (hbuf : HasBuffer ℓ addr 4) (hal : addr % 4 = 0) :
    ∃ a A, ℓ.allocs[a]? = some A ∧ A.base ≤ addr ∧ addr + 4 ≤ A.base + A.size ∧
      (ℓ.env rounded.program c t).elems (.sp .global) 4 1 addr =
        some [[.heap a (addr - A.base), .heap a (addr - A.base + 1),
               .heap a (addr - A.base + 2), .heap a (addr - A.base + 3)]] := by
  obtain ⟨A, hAmem, hlo, hhi⟩ := hbuf
  obtain ⟨a, haA⟩ := List.mem_iff_getElem?.mp hAmem
  have hdis : ∀ k' A', ℓ.allocs[k']? = some A' → k' ≠ a →
      A'.base + A'.size ≤ A.base ∨ A.base + A.size ≤ A'.base :=
    fun k' A' hk' hne => ha.apart k' a A' A hk' haA hne
  have hloc : ∀ al m, (ℓ.env rounded.program c t).locate (.sp .global) al m = ℓ.allocLoc al m :=
    fun al m => rounded_env_locate_global ℓ c t al m
  have h0 : (ℓ.env rounded.program c t).locate (.sp .global) 4 addr =
      some (.heap a (addr - A.base)) := by
    rw [hloc]
    exact allocLoc_eq ℓ haA hlo hhi hal (by decide) hdis
  have hbyte : ∀ j : Nat, j < 4 →
      (ℓ.env rounded.program c t).locate (.sp .global) 1 (addr + j) =
        some (.heap a (addr - A.base + j)) := fun j hj => by
    rw [hloc, allocLoc_eq ℓ haA (by omega) (by omega) (Nat.mod_one _) Nat.one_pos hdis,
      show addr + j - A.base = addr - A.base + j by omega]
  have hb0 : (ℓ.env rounded.program c t).locate (.sp .global) 1 addr =
      some (.heap a (addr - A.base)) := by
    simpa only [Nat.add_zero] using hbyte 0 (by decide)
  refine ⟨a, A, haA, hlo, hhi, ?_⟩
  simp only [Env.elems, Nat.mul_one, h0, Option.isSome_some, guard, ite_true,
    Option.bind_eq_bind, Option.bind_some, Option.pure_def,
    List.range_succ, List.range_zero, List.nil_append,
    List.mapM_append, List.mapM_cons, List.mapM_nil, Nat.zero_mul, Nat.add_zero]
  rw [hb0, hbyte 1 (by decide), hbyte 2 (by decide), hbyte 3 (by decide)]
  simp only [Option.bind_some, List.nil_append, List.cons_append]

/-- **Global output store address validity at `Loc` level**: for every CTA `c`,
`ids[c]` at `idsPtr ℓ + c * 4` resolves to a valid 4-byte global `Loc` footprint
inside the `ids` allocation, with `idsPtr ℓ + c * 4 + 4 < 2^64`. -/
theorem rounded_ids_elems {ℓ : KLaunch} (ha : ℓ.Admits rounded.program)
    (hc : DeepInferContract ℓ rounded.program) (c : Fin ℓ.nctas) :
    ∃ a A, ℓ.allocs[a]? = some A ∧
      A.base ≤ idsPtr ℓ + c.val * 4 ∧
      idsPtr ℓ + c.val * 4 + 4 ≤ A.base + A.size ∧
      idsPtr ℓ + c.val * 4 + 4 ≤ 2 ^ 64 ∧
      (ℓ.env rounded.program c 0).elems (.sp .global) 4 1 (idsPtr ℓ + c.val * 4) =
        some [[.heap a (idsPtr ℓ + c.val * 4 - A.base),
               .heap a (idsPtr ℓ + c.val * 4 - A.base + 1),
               .heap a (idsPtr ℓ + c.val * 4 - A.base + 2),
               .heap a (idsPtr ℓ + c.val * 4 - A.base + 3)]] := by
  have hnc : ℓ.nctas = ℓ.grid.1 := by simp [KLaunch.nctas, PTX.vol, hc.grid_yz]
  have hids_spec : (idsPtr ℓ, 4, 4 * batchSize ℓ) ∈ outputSpecs ℓ := by
    simp [outputSpecs]
  obtain ⟨hal, hbuf⟩ := hc.outputs_ok _ hids_spec
  dsimp only at hal hbuf
  have hc_lt : c.val < batchSize ℓ := by unfold batchSize; rw [← hnc]; exact c.isLt
  have hsub : HasBuffer ℓ (idsPtr ℓ + c.val * 4) 4 := by
    obtain ⟨A, hA, hlo, hhi⟩ := hbuf
    exact ⟨A, hA, by omega, by omega⟩
  have hal_c : (idsPtr ℓ + c.val * 4) % 4 = 0 := by omega
  obtain ⟨a, A, haA, hlo, hhi, helems⟩ := rounded_global_word_elems ha c 0 hsub hal_c
  have hbelow := ha.below A (List.mem_of_getElem? haA)
  exact ⟨a, A, haA, hlo, hhi, by omega, helems⟩

/-- **Inter-CTA `Loc`-level disjointness of final `ids[row]` stores**: distinct CTAs
`c₁ ≠ c₂` write completely disjoint 4-byte `Loc` footprints (zero inter-CTA global
WW data races). -/
theorem rounded_ids_loc_disjoint {ℓ : KLaunch} (ha : ℓ.Admits rounded.program)
    (hc : DeepInferContract ℓ rounded.program) {c₁ c₂ : Fin ℓ.nctas} (hne : c₁ ≠ c₂)
    {fp₁ fp₂ : List Loc}
    (h₁ : (ℓ.env rounded.program c₁ 0).elems (.sp .global) 4 1 (idsPtr ℓ + c₁.val * 4) = some [fp₁])
    (h₂ : (ℓ.env rounded.program c₂ 0).elems (.sp .global) 4 1 (idsPtr ℓ + c₂.val * 4) = some [fp₂]) :
    ∀ l ∈ fp₁, l ∉ fp₂ := by
  obtain ⟨a₁, A₁, ha₁, hlo₁, hhi₁, -, he₁⟩ := rounded_ids_elems ha hc c₁
  obtain ⟨a₂, A₂, ha₂, hlo₂, hhi₂, -, he₂⟩ := rounded_ids_elems ha hc c₂
  rw [he₁] at h₁
  rw [he₂] at h₂
  injection h₁ with hfp₁
  injection hfp₁ with hfp₁
  injection h₂ with hfp₂
  injection hfp₂ with hfp₂
  subst hfp₁; subst hfp₂
  have hcne : c₁.val ≠ c₂.val := fun h => hne (Fin.ext h)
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

/-- **Discharged final global store step at PC 5915**: instantiates `tail_store_word_step`
directly on `(ℓ.env rounded.program c 0)` using `rounded_ids_elems` — no unverified
`env.elems` premise remains. Covers all three exit outcomes (`word < 2^32`):
- `eosArg ℓ < 163840` (masked / empty row)
- `4294967295` (`0xFFFFFFFF`, zero quantized mass)
- `id < 163840` (ordinary two-level draw). -/
theorem rounded_ids_store_step {ℓ : KLaunch} (ha : ℓ.Admits rounded.program)
    (hc : DeepInferContract ℓ rounded.program) (c : Fin ℓ.nctas)
    (s : TState Reg) (told : Told) (pick : Pick) (word : Nat)
    (hp : s.regs 5583 = some (idsPtr ℓ + c.val * 4))
    (hw : s.regs 11 = some word) (hword : word < 2 ^ 32) :
    ∃ a A, ℓ.allocs[a]? = some A ∧
      let fp : List Loc :=
        [.heap a (idsPtr ℓ + c.val * 4 - A.base),
         .heap a (idsPtr ℓ + c.val * 4 - A.base + 1),
         .heap a (idsPtr ℓ + c.val * 4 - A.base + 2),
         .heap a (idsPtr ℓ + c.val * 4 - A.base + 3)]
      step (ℓ.env rounded.program c 0) s told pick none
        (.st .weak (.sp .global) 4 (.disp 5583 64 0) [.reg 11]) =
        some (⟨[[.acc ⟨fp, .write .weak word⟩]], []⟩, s.adv) := by
  obtain ⟨a, A, haA, hlo, hhi, h64, helems⟩ := rounded_ids_elems ha hc c
  have hstep := tail_store_word_step (ℓ.env rounded.program c 0) s told pick
    (idsPtr ℓ + c.val * 4) word _ hp hw (by omega) hword helems
  refine ⟨a, A, haA, ?_⟩
  simpa using hstep

/-- **Global `probs[c, col]` load address validity at `Loc` level**: for every CTA `c`,
thread `t`, and in-bounds column `col < vocabSize` (guaranteed by `slotGate_pad_span`
for `t < 80` and `g < 2048`), `probs[c, col]` resolves to 4 valid global `Loc` bytes
inside CTA `c`'s private row slice of `probs`. -/
theorem rounded_probs_elems {ℓ : KLaunch} (ha : ℓ.Admits rounded.program)
    (hc : DeepInferContract ℓ rounded.program) (c : Fin ℓ.nctas) (t : Fin ℓ.nthreads)
    {col : Nat} (hcol : col < vocabSize) :
    let addr := probsPtr ℓ + c.val * rowBytes + col * 4
    ∃ a A, ℓ.allocs[a]? = some A ∧
      A.base ≤ addr ∧ addr + 4 ≤ A.base + A.size ∧ addr + 4 ≤ 2 ^ 64 ∧
      (ℓ.env rounded.program c t).elems (.sp .global) 4 1 addr =
        some [[.heap a (addr - A.base), .heap a (addr - A.base + 1),
               .heap a (addr - A.base + 2), .heap a (addr - A.base + 3)]] := by
  have hnc : ℓ.nctas = ℓ.grid.1 := by simp [KLaunch.nctas, PTX.vol, hc.grid_yz]
  have hprobs_spec : (probsPtr ℓ, 16, batchSize ℓ * rowBytes) ∈ outputSpecs ℓ := by
    simp [outputSpecs]
  obtain ⟨hal16, hbuf⟩ := hc.outputs_ok _ hprobs_spec
  dsimp only at hal16 hbuf
  have hc_lt : c.val < batchSize ℓ := by unfold batchSize; rw [← hnc]; exact c.isLt
  have hmul_le : (c.val + 1) * rowBytes ≤ batchSize ℓ * rowBytes :=
    Nat.mul_le_mul_right rowBytes hc_lt
  have hcol_bytes : col * 4 + 4 ≤ rowBytes := by unfold rowBytes; omega
  have hsub : HasBuffer ℓ (probsPtr ℓ + c.val * rowBytes + col * 4) 4 := by
    obtain ⟨A, hA, hlo, hhi⟩ := hbuf
    have hexp : c.val * rowBytes + rowBytes = (c.val + 1) * rowBytes := by
      rw [Nat.add_mul, Nat.one_mul]
    exact ⟨A, hA, by omega, by omega⟩
  have hrow4 : rowBytes % 4 = 0 := by unfold rowBytes; omega
  have hal4 : (probsPtr ℓ + c.val * rowBytes + col * 4) % 4 = 0 := by
    have h1 : probsPtr ℓ % 4 = 0 := by omega
    have h2 : (c.val * rowBytes) % 4 = 0 := by
      rw [Nat.mul_mod, hrow4, Nat.mul_zero, Nat.zero_mod]
    omega
  obtain ⟨a, A, haA, hlo, hhi, helems⟩ := rounded_global_word_elems ha c t hsub hal4
  have hbelow := ha.below A (List.mem_of_getElem? haA)
  exact ⟨a, A, haA, hlo, hhi, by omega, helems⟩

/-- **`probs` loads and `ids` stores are disjoint at `Loc` level across all CTAs**:
no byte read from `probs[c₁, col]` aliases any byte written to `ids[c₂]`. -/
theorem rounded_probs_ids_loc_disjoint {ℓ : KLaunch} (ha : ℓ.Admits rounded.program)
    (hc : DeepInferContract ℓ rounded.program) (c₁ c₂ : Fin ℓ.nctas) (t : Fin ℓ.nthreads)
    {col : Nat} (hcol : col < vocabSize) {fpP fpI : List Loc}
    (hP : (ℓ.env rounded.program c₁ t).elems (.sp .global) 4 1
      (probsPtr ℓ + c₁.val * rowBytes + col * 4) = some [fpP])
    (hI : (ℓ.env rounded.program c₂ 0).elems (.sp .global) 4 1
      (idsPtr ℓ + c₂.val * 4) = some [fpI]) :
    ∀ l ∈ fpP, l ∉ fpI := by
  have hnc : ℓ.nctas = ℓ.grid.1 := by simp [KLaunch.nctas, PTX.vol, hc.grid_yz]
  have hc1 : c₁.val < batchSize ℓ := by unfold batchSize; rw [← hnc]; exact c₁.isLt
  have hc2 : c₂.val < batchSize ℓ := by unfold batchSize; rw [← hnc]; exact c₂.isLt
  have hmul1 : (c₁.val + 1) * rowBytes ≤ batchSize ℓ * rowBytes :=
    Nat.mul_le_mul_right rowBytes hc1
  have hexp1 : c₁.val * rowBytes + rowBytes = (c₁.val + 1) * rowBytes := by
    rw [Nat.add_mul, Nat.one_mul]
  have hcol_b : col * 4 + 4 ≤ rowBytes := by unfold rowBytes; omega
  obtain ⟨a₁, A₁, ha₁, hlo₁, hhi₁, -, he₁⟩ := rounded_probs_elems ha hc c₁ t hcol
  obtain ⟨a₂, A₂, ha₂, hlo₂, hhi₂, -, he₂⟩ := rounded_ids_elems ha hc c₂
  rw [he₁] at hP
  rw [he₂] at hI
  injection hP with hfpP
  injection hfpP with hfpP
  injection hI with hfpI
  injection hfpI with hfpI
  subst hfpP; subst hfpI
  have hapart := hc.outputs_apart
  unfold BufApart at hapart
  intro l hlP hlI
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hlP hlI
  rcases hlP with rfl | rfl | rfl | rfl <;>
    rcases hlI with h | h | h | h <;>
    (simp only [Loc.heap.injEq] at h
     obtain ⟨haeq, hoff⟩ := h
     subst haeq
     rw [ha₁] at ha₂
     injection ha₂ with hAeq
     subst hAeq
     omega)

/-! ## `Loc`-Level Dynamic Shared-Memory Validity & Per-CTA Isolation -/

/-- Exact 4-byte shared-memory `Loc` footprint for offset `off` inside CTA `c`'s
`__dynamic_shmem__0` array. -/
def sharedWordLocs (c off : Nat) : List Loc :=
  [.byte dynSmemName (some (c, none)) off,
   .byte dynSmemName (some (c, none)) (off + 1),
   .byte dynSmemName (some (c, none)) (off + 2),
   .byte dynSmemName (some (c, none)) (off + 3)]

/-- **Dynamic shared-memory 4-byte access validity at `Loc` level**: for any CTA `c`,
any thread `t`, and any 4-byte-aligned offset `off` with `off + 4 ≤ ℓ.dyn` (covering
every tail scratch/CDF address `1024 + off` with `off + 4 ≤ 8228 ≤ 25684 ≤ ℓ.dyn`),
`env.elems (.sp .shared) 4 1 (sharedBase + off)` resolves to `sharedWordLocs c off`
independently of `t`. -/
theorem rounded_shared_elems {ℓ : KLaunch} (_ha : ℓ.Admits rounded.program)
    (hc : DeepInferContract ℓ rounded.program) (c : Fin ℓ.nctas) (t : Fin ℓ.nthreads)
    {off : Nat} (hoff : off + 4 ≤ ℓ.dyn) (hal : off % 4 = 0) :
    (ℓ.env rounded.program c t).elems (.sp .shared) 4 1 (sharedBase + off) =
      some [sharedWordLocs c.val off] := by
  have hfit : sharedBase + ℓ.dyn ≤ slotSize := hc.dyn_fit
  have hwin : sharedBase + ℓ.dyn < PTX.ctaSharedWindow := by
    unfold slotSize at hfit
    unfold PTX.ctaSharedWindow
    omega
  have hrank : ℓ.clusters.rank c.val = 0 := by
    change (⟨ℓ.grid, ℓ.cluster⟩ : Clusters).rank c.val = 0
    rw [hc.cluster_shape]
    exact Clusters.rank_one ℓ.grid c.val
  have hloc : ∀ al m, m < PTX.ctaSharedWindow →
      (ℓ.env rounded.program c t).locate (.sp .shared) al m =
        if sharedBase ≤ m ∧ m < sharedBase + ℓ.dyn ∧ 1024 % al = 0 ∧ (m - sharedBase) % al = 0 then
          some (.byte dynSmemName (some (c.val, none)) (m - sharedBase))
        else none := fun al m hm => by
    simp only [KLaunch.env, Front.threadEnv, KLaunch.locate, Vars.locateIn, hrank]
    simp only [Nat.div_eq_of_lt hm, ite_true, Nat.mod_eq_of_lt hm]
    exact rounded_locate_shared ℓ.dyn c.val t.val al m
  have h0 : (ℓ.env rounded.program c t).locate (.sp .shared) 4 (sharedBase + off) =
      some (.byte dynSmemName (some (c.val, none)) off) := by
    rw [hloc 4 (sharedBase + off) (by omega), Nat.add_sub_cancel_left]
    rw [ite_eq_left_iff]
    intro hneg
    exact absurd ⟨by omega, by omega, by decide, hal⟩ hneg
  have hbyte : ∀ j : Nat, j < 4 →
      (ℓ.env rounded.program c t).locate (.sp .shared) 1 (sharedBase + off + j) =
        some (.byte dynSmemName (some (c.val, none)) (off + j)) := fun j hj => by
    rw [hloc 1 (sharedBase + off + j) (by omega),
      show sharedBase + off + j - sharedBase = off + j by omega]
    rw [ite_eq_left_iff]
    intro hneg
    exact absurd ⟨by omega, by omega, by decide, Nat.mod_one _⟩ hneg
  have hb0 : (ℓ.env rounded.program c t).locate (.sp .shared) 1 (sharedBase + off) =
      some (.byte dynSmemName (some (c.val, none)) off) := by
    simpa only [Nat.add_zero] using hbyte 0 (by decide)
  simp only [Env.elems, Nat.mul_one, h0, Option.isSome_some, guard, ite_true,
    Option.bind_eq_bind, Option.bind_some, Option.pure_def,
    List.range_succ, List.range_zero, List.nil_append,
    List.mapM_append, List.mapM_cons, List.mapM_nil, Nat.zero_mul, Nat.add_zero]
  rw [hb0, hbyte 1 (by decide), hbyte 2 (by decide), hbyte 3 (by decide)]
  simp only [Option.bind_some, List.nil_append, List.cons_append,
    sharedWordLocs]

/-- **Tail shared addresses are always in-bounds**: any 4-byte-aligned tail offset
`off` with `off + 4 ≤ tailSmemBytes` (`8228`) satisfies `off + 4 ≤ ℓ.dyn`. -/
theorem tail_shared_elems {ℓ : KLaunch} (ha : ℓ.Admits rounded.program)
    (hc : DeepInferContract ℓ rounded.program) (c : Fin ℓ.nctas) (t : Fin ℓ.nthreads)
    {off : Nat} (hoff : off + 4 ≤ tailSmemBytes) (hal : off % 4 = 0) :
    (ℓ.env rounded.program c t).elems (.sp .shared) 4 1 (sharedBase + off) =
      some [sharedWordLocs c.val off] := by
  have hmin : minDynSmem ≤ ℓ.dyn := hc.dyn_min
  have htail : tailSmemBytes ≤ minDynSmem := by unfold tailSmemBytes minDynSmem; decide
  exact rounded_shared_elems ha hc c t (by omega) hal

/-- **Inter-CTA dynamic shared-memory isolation at `Loc` level**: distinct CTAs `c₁ ≠ c₂`
map every shared word to disjoint `Loc` footprints. -/
theorem rounded_shared_cta_disjoint {c₁ c₂ off₁ off₂ : Nat} (hne : c₁ ≠ c₂) :
    ∀ l ∈ sharedWordLocs c₁ off₁, l ∉ sharedWordLocs c₂ off₂ := by
  intro l h₁ h₂
  simp only [sharedWordLocs, List.mem_cons, List.not_mem_nil, or_false] at h₁ h₂
  rcases h₁ with rfl | rfl | rfl | rfl <;>
    rcases h₂ with h | h | h | h <;>
    (simp only [Loc.byte.injEq, Option.some.injEq, Prod.mk.injEq, true_and, and_true] at h
     exact hne h.1)

/-- **Intra-CTA thread uniformity of shared-memory `Loc`s**: every thread in CTA `c`
maps `sharedBase + off` to the identical `sharedWordLocs c off`. -/
theorem rounded_shared_thread_uniform {ℓ : KLaunch} (ha : ℓ.Admits rounded.program)
    (hc : DeepInferContract ℓ rounded.program) (c : Fin ℓ.nctas) (t₁ t₂ : Fin ℓ.nthreads)
    {off : Nat} (hoff : off + 4 ≤ ℓ.dyn) (hal : off % 4 = 0) :
    (ℓ.env rounded.program c t₁).elems (.sp .shared) 4 1 (sharedBase + off) =
      (ℓ.env rounded.program c t₂).elems (.sp .shared) 4 1 (sharedBase + off) := by
  rw [rounded_shared_elems ha hc c t₁ hoff hal, rounded_shared_elems ha hc c t₂ hoff hal]

/-! ## Explicit PC 5567 Handoff Contract for Slice B (`Filter*`) -/

/-- **Exact PC 5567 entry precondition (`TailEntryContract`)** that Slice B
(PC 0–5566, `Filter*`) must establish for CTA `c` upon completing `filter_logits`:
1. All 256 threads of CTA `c` stand at PC 5567 (`fsetp.eq.f32 %r738, -inf`).
2. CTA-uniform ABI registers hold the launch arguments and row pointers:
   `reg 10 = idsPtr ℓ`, `reg 11 = eosArg ℓ`, `reg 13 = sharedBase (1024)`,
   `reg 15 = c`, `reg 16 = t`, `reg 18 = probsPtr ℓ + c * rowBytes`,
   `reg 21 = seed`, `reg 23 = pos`, `reg 738 = maskWord`.
3. Shared-store base address registers hold `reg 750 = sharedBase + groupBase t`
   and `reg 42 = sharedBase + slotBase t`.
4. Per-thread quantized group-weight registers (`5058, 5084, 5110, 5136, 5163,
   5189, 5215, 5241`) hold the 8 group sums `v (8 * t + j)` for `j ∈ 0..7`. -/
structure TailEntryContract (ℓ : KLaunch) (c : Fin ℓ.nctas)
    (st : Fin ℓ.nthreads → TState Reg) (seed pos maskWord : Nat) (v : Vec) : Prop where
  at_entry : ∀ t, (st t).pc = 5567
  ids_reg : ∀ t, (st t).regs 10 = some (idsPtr ℓ)
  eos_reg : ∀ t, (st t).regs 11 = some (eosArg ℓ)
  base_reg : ∀ t, (st t).regs 13 = some sharedBase
  row_reg : ∀ t, (st t).regs 15 = some c.val
  tid_reg : ∀ t, (st t).regs 16 = some t.val
  probs_reg : ∀ t, (st t).regs 18 = some (probsPtr ℓ + c.val * rowBytes)
  seed_reg : ∀ t, (st t).regs 21 = some seed
  pos_reg : ∀ t, (st t).regs 23 = some pos
  mask_reg : ∀ t, (st t).regs 738 = some maskWord
  group_base_reg : ∀ t, (st t).regs 750 = some (plus sharedBase (groupBase t.val))
  slot_base_reg : ∀ t, (st t).regs 42 = some (plus sharedBase (slotBase t.val))
  w0 : ∀ t, (st t).regs 5058 = some (v (8 * t.val))
  w1 : ∀ t, (st t).regs 5084 = some (v (8 * t.val + 1))
  w2 : ∀ t, (st t).regs 5110 = some (v (8 * t.val + 2))
  w3 : ∀ t, (st t).regs 5136 = some (v (8 * t.val + 3))
  w4 : ∀ t, (st t).regs 5163 = some (v (8 * t.val + 4))
  w5 : ∀ t, (st t).regs 5189 = some (v (8 * t.val + 5))
  w6 : ∀ t, (st t).regs 5215 = some (v (8 * t.val + 6))
  w7 : ∀ t, (st t).regs 5241 = some (v (8 * t.val + 7))

/-- Concrete non-vacuity witness showing `TailEntryContract` is satisfiable for every
launch `ℓ`, CTA `c`, PRNG `(seed, pos)`, `maskWord`, and weight vector `v`. -/
def demoTailEntryState (ℓ : KLaunch) (c : Fin ℓ.nctas)
    (seed pos maskWord : Nat) (v : Vec) (t : Fin ℓ.nthreads) : TState Reg :=
  { pc := 5567
    regs := fun r => match r with
      | 10 => some (idsPtr ℓ)
      | 11 => some (eosArg ℓ)
      | 13 => some sharedBase
      | 15 => some c.val
      | 16 => some t.val
      | 18 => some (probsPtr ℓ + c.val * rowBytes)
      | 21 => some seed
      | 23 => some pos
      | 42 => some (plus sharedBase (slotBase t.val))
      | 738 => some maskWord
      | 750 => some (plus sharedBase (groupBase t.val))
      | 5058 => some (v (8 * t.val))
      | 5084 => some (v (8 * t.val + 1))
      | 5110 => some (v (8 * t.val + 2))
      | 5136 => some (v (8 * t.val + 3))
      | 5163 => some (v (8 * t.val + 4))
      | 5189 => some (v (8 * t.val + 5))
      | 5215 => some (v (8 * t.val + 6))
      | 5241 => some (v (8 * t.val + 7))
      | _ => none }

theorem demoTailEntry_satisfies (ℓ : KLaunch) (c : Fin ℓ.nctas)
    (seed pos maskWord : Nat) (v : Vec) :
    TailEntryContract ℓ c (demoTailEntryState ℓ c seed pos maskWord v) seed pos maskWord v :=
  { at_entry := fun _ => rfl
    ids_reg := fun _ => rfl
    eos_reg := fun _ => rfl
    base_reg := fun _ => rfl
    row_reg := fun _ => rfl
    tid_reg := fun _ => rfl
    probs_reg := fun _ => rfl
    seed_reg := fun _ => rfl
    pos_reg := fun _ => rfl
    mask_reg := fun _ => rfl
    group_base_reg := fun _ => rfl
    slot_base_reg := fun _ => rfl
    w0 := fun _ => rfl
    w1 := fun _ => rfl
    w2 := fun _ => rfl
    w3 := fun _ => rfl
    w4 := fun _ => rfl
    w5 := fun _ => rfl
    w6 := fun _ => rfl
    w7 := fun _ => rfl }

/-- Register bank extending any thread state `s` with the 8 outer-scan weight
registers `v (8 * tid + j)` while preserving every other live register of `s`
(including all ABI and shared-base pointers). -/
def packBank (s : TState Reg) (v : Vec) (tid : Nat) : Bank := fun r =>
  match r with
  | 5058 => v (8 * tid)
  | 5084 => v (8 * tid + 1)
  | 5110 => v (8 * tid + 2)
  | 5136 => v (8 * tid + 3)
  | 5163 => v (8 * tid + 4)
  | 5189 => v (8 * tid + 5)
  | 5215 => v (8 * tid + 6)
  | 5241 => v (8 * tid + 7)
  | _ => (s.regs r).getD 0

/-- Every thread state satisfying `TailEntryContract` unconditionally satisfies
`Extends (packBank (st t) v t.val) (st t)` while preserving all live ABI/pointer
registers. -/
theorem TailEntryContract.extends_pack_input {ℓ : KLaunch} {c : Fin ℓ.nctas}
    {st : Fin ℓ.nthreads → TState Reg} {seed pos maskWord : Nat} {v : Vec}
    (h : TailEntryContract ℓ c st seed pos maskWord v) (t : Fin ℓ.nthreads) :
    Extends (packBank (st t) v t.val) (st t) := by
  intro r val hr
  unfold packBank
  split
  · rw [h.w0 t] at hr; cases hr; rfl
  · rw [h.w1 t] at hr; cases hr; rfl
  · rw [h.w2 t] at hr; cases hr; rfl
  · rw [h.w3 t] at hr; cases hr; rfl
  · rw [h.w4 t] at hr; cases hr; rfl
  · rw [h.w5 t] at hr; cases hr; rfl
  · rw [h.w6 t] at hr; cases hr; rfl
  · rw [h.w7 t] at hr; cases hr; rfl
  · rw [hr]; rfl

/-- Executing the outer-pack PTX window (PC 5569–5575) on `rounded.program` from any
state satisfying `TailEntryContract` advances `pc` by 7 and writes `chunk v t.val`
into register `5252`. -/
theorem TailEntryContract.outer_pack_span_entry {L : Type} {env : Env Reg L} {mem : Memory}
    {ℓ : KLaunch} {c : Fin ℓ.nctas} {st : Fin ℓ.nthreads → TState Reg}
    {seed pos maskWord : Nat} {v : Vec} {t' : TState Reg}
    (h : TailEntryContract ℓ c st seed pos maskWord v) (t : Fin ℓ.nthreads)
    (steps : Span env mem (window rounded.program 5569 7) (st t) t') :
    t'.pc = (st t).pc + 7 ∧ (∀ x, t'.regs 5252 = some x → x = chunk v t.val) := by
  have hproj : ∃ b, project mem (window rounded.program 5569 7) (packBank (st t) v t.val) =
      some (b, none) ∧ b 5252 = chunk v t.val := by
    rw [pinned_rounded.pack_eq]
    exact ⟨_, rfl, rfl⟩
  obtain ⟨b, hb, h5252⟩ := hproj
  obtain ⟨ext, ex⟩ := TS856.sound steps (h.extends_pack_input t) hb
  rw [pinned_rounded.pack_eq] at ex
  refine ⟨by simpa [Exit, pack] using ex, fun x hx => by rw [← ext 5252 x hx, h5252]⟩

/-! ## Master Tail Launch Bridge (`tail_launch_bridge`) -/

/-- **Tail Launch Bridge over `sample.rn.ptx` (`rounded.program`)**:
For every admitted launch `ℓ` satisfying `DeepInferContract ℓ rounded.program`
and every admitted execution `X` of `ℓ.prog rounded.program` with barrier rounds
`X.Rounds` and warp meetings `Prog.Met`:
1. `(ℓ.prog rounded.program).Launch`, `ℓ.nthreads = 256`, `ℓ.nctas = ℓ.grid.1`,
   `ℓ.maps = []`, `unfused = 0 ∧ guardedUni = 0`, `peers = false ∧ paired = false`.
2. Every thread's `KEnv` initializes `%ctaid.x = c` and `%tid.x = t` with no pair.
3. All tail global stores (`ids[c]` by `tid = 0`), global loads (`probs[c, col]`
   for `col < 163840`), and dynamic shared accesses (`[1024, 1024 + 8228)`) resolve
   to valid `Loc` footprints that are pairwise disjoint across distinct CTAs and
   between `probs` and `ids`.
4. Shared-memory RW and cross-round WW pairs in `X` are strictly ordered by
   `X.Cause` (zero shared data races under `X.Admitted` + `X.Rounds`).
5. Slice A's exact functional certificate (`tail_safe_certificate`) holds at
   `base = sharedBase = 1024` (`1024 + 8228 ≤ 2^32`), yielding zero-bias
   rejection-modulo uniformity and `algorithm ... = token 2048 (draw (fill rows) (convert x % Z)) < 163840`. -/
theorem tail_launch_bridge {ℓ : KLaunch} (ha : ℓ.Admits rounded.program)
    (hc : DeepInferContract ℓ rounded.program)
    {E : Type} {X : Exec (ids (Fin ℓ.nctas × Fin ℓ.nthreads) Nat Nat Loc) E}
    {runs : Fin ℓ.nctas × Fin ℓ.nthreads → List (StepOut Loc)}
    (_hmet : (ℓ.prog rounded.program).Met runs)
    (hok : X.Admitted)
    {W : Nat → Loc} [∀ c, (ids (Fin ℓ.nctas × Fin ℓ.nthreads) Nat Nat Loc).Lone (W c)]
    {Q N : Nat → Nat} {wt : Fin ℓ.nctas × Fin ℓ.nthreads → Nat} {ι ρ : E → Nat}
    (hrounds : X.Rounds W Q N wt ι ρ)
    (a : Bank) {rows : Groups} (row : Row rows) (x : Nat) (old tmp : Memory) :
    (ℓ.prog rounded.program).Launch ∧
    ℓ.nthreads = 256 ∧
    ℓ.nctas = ℓ.grid.1 ∧
    ℓ.maps = [] ∧
    (∃ d, decodeKernelText rounded = .ok d ∧
      d.warned.unfused = 0 ∧ d.warned.guardedUni = 0 ∧
      d.peers = false ∧ d.paired = false ∧
      (window d 5567 351).all tailSafeOp = true ∧
      algorithm d a rows sharedBase x old tmp =
        token 2048 (draw (fill rows) (convert x % (rows.map List.sum).sum)) ∧
      (∃ id < vocabSize, algorithm d a rows sharedBase x old tmp = some id)) ∧
    (∀ c : Fin ℓ.nctas,
      (∀ (s : TState Reg) (told : Told) (pick : Pick) (word : Nat),
        s.regs 5583 = some (idsPtr ℓ + c.val * 4) → s.regs 11 = some word → word < 2 ^ 32 →
        ∃ al A, ℓ.allocs[al]? = some A ∧
          let fp : List Loc :=
            [.heap al (idsPtr ℓ + c.val * 4 - A.base),
             .heap al (idsPtr ℓ + c.val * 4 - A.base + 1),
             .heap al (idsPtr ℓ + c.val * 4 - A.base + 2),
             .heap al (idsPtr ℓ + c.val * 4 - A.base + 3)]
          step (ℓ.env rounded.program c 0) s told pick none
            (.st .weak (.sp .global) 4 (.disp 5583 64 0) [.reg 11]) =
            some (⟨[[.acc ⟨fp, .write .weak word⟩]], []⟩, s.adv)) ∧
      (∀ t : Fin ℓ.nthreads, ∀ col < vocabSize,
        ((ℓ.env rounded.program c t).elems (.sp .global) 4 1
          (probsPtr ℓ + c.val * rowBytes + col * 4)).isSome) ∧
      (∀ t : Fin ℓ.nthreads, ∀ off, off + 4 ≤ tailSmemBytes → off % 4 = 0 →
        (ℓ.env rounded.program c t).elems (.sp .shared) 4 1 (sharedBase + off) =
          some [sharedWordLocs c.val off])) ∧
    (∀ c : Nat, ∀ aOpt : Option Nat, ∀ idx origin store load other : Nat, ∀ w r : E,
      Ordinary X W c aOpt w → Ordinary X W c aOpt r →
      ReadsAt idx store load → WritesAt idx other →
      ρ w = origin + other → ρ r = origin + load →
      X.Cause w r ∨ X.Cause r w) := by
  obtain ⟨hpl, hnt, hnc, hnm⟩ := rounded_prog_launch ha hc
  obtain ⟨d, hdec, hunf, hguni, hsafe, -, -, -, -, -, halg, hrange⟩ :=
    tail_safe_certificate a row sharedBase x (by unfold sharedBase; decide) old tmp
  have hdeq : d = rounded.program := by
    have h := rounded.decoded
    rw [hdec] at h
    exact Except.ok.inj h
  refine ⟨hpl, hnt, hnc, hnm,
    ⟨d, hdec, hunf, hguni, hdeq ▸ rounded_peers, hdeq ▸ rounded_paired, hsafe, halg, hrange⟩,
    fun c => ⟨fun s told pick word hp hw hword => rounded_ids_store_step ha hc c s told pick word hp hw hword,
      fun t col hcol => by
        obtain ⟨_, _, _, _, _, _, he⟩ := rounded_probs_elems ha hc c t hcol
        simp [he],
      fun t off hoff hal => tail_shared_elems ha hc c t hoff hal⟩,
    fun c aOpt idx origin store load other w r hw hr hread hwrite hwp hrp =>
      tail_shared_rw_ordered hok hrounds hw hr hread hwrite hwp hrp⟩

#print axioms rounded_target
#print axioms rounded_dirs
#print axioms rounded_peers
#print axioms rounded_paired
#print axioms rounded_ext
#print axioms rounded_sregs
#print axioms demoLaunch_admits
#print axioms rounded_launch_admits
#print axioms rounded_no_maps
#print axioms rounded_prog_launch
#print axioms rounded_kenv
#print axioms rounded_ids_elems
#print axioms rounded_ids_loc_disjoint
#print axioms rounded_ids_store_step
#print axioms rounded_probs_elems
#print axioms rounded_probs_ids_loc_disjoint
#print axioms rounded_shared_elems
#print axioms tail_shared_elems
#print axioms rounded_shared_cta_disjoint
#print axioms rounded_shared_thread_uniform
#print axioms demoTailEntry_satisfies
#print axioms TailEntryContract.extends_pack_input
#print axioms TailEntryContract.outer_pack_span_entry
#print axioms tail_launch_bridge
end TS856.Scan
