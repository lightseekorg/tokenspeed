import ScanPublish
import ScanWindows
namespace TS856.Scan
open Lachesis Lachesis.Front TwoLevel FixedSelection
set_option maxHeartbeats 2500000

-- Replace the earlier "valid r" premise by an arbitrary RNG word.
-- This proves range, not statistical independence or termination of Philox.
def convert (x : Nat) := alu (.cvt 32 64 false) [x]
def reduceWord (x z : Nat) :=
  let y := alu (.rem 32 false) [convert x,z]
  convert (alu (.cvt 64 32 false) [y])

theorem draw_ok (x z : Nat) (nz : 0 < z) (lim : z < 2^32) :
    reduceWord x z = convert x % z ∧ reduceWord x z < z := by
  have c : convert x < 2^32 := Nat.mod_lt _ (by decide : 0 < 2^32)
  have rem : alu (.rem 32 false) [convert x,z] = convert x % z := by
    change (convert x % 2^32) % (z % 2^32) = _
    rw [Nat.mod_eq_of_lt c,Nat.mod_eq_of_lt lim]
  let y := convert x % z
  have hy : y < z := Nat.mod_lt _ nz
  have up : alu (.cvt 64 32 false) [y] = y := by
    change (y % 2^32) % 2^64 = _
    rw [Nat.mod_eq_of_lt (by omega : y < 2^32),Nat.mod_eq_of_lt (by omega : y < 2^64)]
  have down : convert y = y := by
    change (y % 2^64) % 2^32 = _
    rw [Nat.mod_eq_of_lt (by omega : y < 2^64),Nat.mod_eq_of_lt (by omega : y < 2^32)]
  unfold reduceWord
  rw [rem]
  change convert (alu (.cvt 64 32 false) [y]) = y ∧ convert (alu (.cvt 64 32 false) [y]) < z
  rw [up,down]
  exact ⟨rfl,hy⟩

theorem draw_register (a : Bank) (x z : Nat) (nz : 0 < z) (lim : z < 2^32) :
    getResult (window raw.program 5791 6) (fun _ => 0) (put (put a 5463 x) 5319 z) 5470 =
      some (convert x % z) := by
  rw [pinned.drawWord_eq, ← (draw_ok x z nz lim).1]
  have ne : z ≠ 0 := by omega
  change z < 4294967296 at lim
  simp [getResult,drawWord,project,put,readArg,guard,AluOp.arity,
    AluOp.unspec,AluOp.lanes, Nat.mod_eq_of_lt lim, ne, convert, reduceWord, alu]

def zeroPad (g : List Nat) := g.take 80 ++ List.replicate 48 (0:Nat)

-- Build the actual zero extension even if stale words follow slot 79.
theorem pad_value (g : List Nat) (size : g.length = 80) :
    (zeroPad g).length = 128 ∧ (zeroPad g).sum = g.sum ∧
    ∀ j w : Nat, (zeroPad g)[j]? = some w → 80 ≤ j → w=0 := by
  have take : g.take 80 = g := by rw [← size,List.take_length]
  unfold zeroPad
  rw [take]
  refine ⟨by simp only [List.length_append, List.length_replicate,size],?_,?_⟩
  · simp only [List.sum_append,List.sum_replicate_nat,Nat.mul_zero,Nat.add_zero]
  · intro j w hw hj
    have ge : g.length ≤ j := by omega
    rw [List.getElem?_append_right ge] at hw
    obtain ⟨hb,hv⟩ := List.getElem?_eq_some_iff.mp hw
    exact hv.symm.trans (List.getElem_replicate hb)

structure Row (rows : Groups) : Prop where
  groups : rows.length = 2048
  realSlots : ∀ g ∈ rows, List.length g = 80
  nonzero : 0 < (rows.map List.sum).sum
  fits : (rows.map List.sum).sum < 2^32

def fill (rows : Groups) := rows.map zeroPad
def weights (rows : Groups) := (fill rows).map List.sum

theorem sizes {rows : Groups} (row : Row rows) :
    (fill rows).length = 2048 ∧ weights rows = rows.map List.sum := by
  refine ⟨by simp [fill,row.groups], ?_⟩
  unfold weights fill
  rw [List.map_map]
  exact List.map_congr_left fun g hg => (pad_value g (row.realSlots g hg)).2.1

def firstTable (rows : Groups) (base : Nat) (old : Memory) :=
  writeOuter base (weights rows) old

def secondTable (rows : Groups) (base : Nat) (old scratchData : Memory) (i : Nat) :=
  writeInner base ((fill rows)[i]?.getD [])
    (clobber base scratchData (firstTable rows base old))

def sampleWord (rows : Groups) (x : Nat) := reduceWord x (totalWord (weights rows))

theorem all_inputs {rows : Groups} (row : Row rows) (base x : Nat)
    (space : base+8228 ≤ 2^32) (old scratchData : Memory) :
    Inputs (fill rows) (firstTable rows base old) (secondTable rows base old scratchData)
      base (sampleWord rows x) := by
  obtain ⟨shape,eq⟩ := sizes row
  have size : (weights rows).length = 2048 := by simp only [weights,List.length_map,shape]
  have pos : 0 < (weights rows).sum := by rw [eq]; exact row.nonzero
  have fit : (weights rows).sum < 2^32 := by rw [eq]; exact row.fits
  have padded (i : Nat) (g : List Nat) (hg : (fill rows)[i]? = some g) :
      g.length = 128 ∧ ∀ j w : Nat, g[j]? = some w → 80 ≤ j → w = 0 := by
    unfold fill at hg
    rw [List.getElem?_map] at hg
    obtain ⟨l,atL,rfl⟩ := Option.map_eq_some_iff.mp hg
    obtain ⟨hidx,hv⟩ := List.getElem?_eq_some_iff.mp atL
    have h := pad_value l (row.realSlots l (hv ▸ List.getElem_mem hidx))
    exact ⟨h.1,h.2.2⟩
  refine ⟨shape,fun i g hg => (padded i g hg).1,fun i g j w hg => (padded i g hg).2 j w, fit,?_,
    reads_outer _ _ _ space size fit, ?_⟩
  · unfold sampleWord
    rw [totalWord_ok _ fit size]
    exact (draw_ok _ _ pos fit).2
  · intro i g hg
    have gf : g.sum < 2^32 := by
      have b := congrArg List.sum (List.take_append_drop (i+1) (weights rows))
      unfold weights at b
      rw [List.sum_append,List.take_add_one,List.getElem?_map,hg] at b
      simp only [Option.map_some,Option.toList_some,List.sum_append,List.sum_singleton] at b
      unfold weights at fit
      omega
    unfold secondTable
    rw [hg,Option.getD_some]
    apply reads_inner _ _ _ space (padded i g hg).1 gf (padded i g hg).2
    simp [clobber, firstTable, writeOuter]

-- Both CDFs, the padding, the draw bound and the mass are internal now.
def scanned (d : KDecoded) (a : Bank) (rows : Groups) (base x : Nat)
    (old scratchData : Memory) :=
  choose d a (firstTable rows base old) (secondTable rows base old scratchData)
    base (sampleWord rows x)

theorem selection {rows : Groups} (row : Row rows) (base x : Nat)
    (space : base+8228 ≤ 2^32) (a : Bank) (old scratchData : Memory) :
    scanned raw.program a rows base x old scratchData =
      token 2048 (draw (fill rows) (convert x % (rows.map List.sum).sum)) ∧
    ∃ id < 163840, scanned raw.program a rows base x old scratchData = some id := by
  have h := all_inputs row base x space old scratchData
  obtain ⟨value,range⟩ := TS856.refine matches_raw a h
  refine ⟨?_,range⟩
  have val : sampleWord rows x = convert x % (rows.map List.sum).sum := by
    unfold sampleWord
    rw [(sizes row).2, totalWord_ok _ row.fits (by rw [List.length_map,row.groups])]
    exact (draw_ok _ _ row.nonzero row.fits).1
  unfold scanned
  rw [value,val]

#print axioms selection
end TS856.Scan
