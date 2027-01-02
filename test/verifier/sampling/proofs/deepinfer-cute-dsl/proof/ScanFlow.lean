import ScanWindows
namespace TS856.Scan.Flow
open Lachesis Lachesis.Front
set_option maxRecDepth 120000
set_option maxHeartbeats 32000000

inductive Kind where
  | localOp | sync | shuffle | load | store | globalOp | stop | invalid
  | branch (pc : Nat)
  deriving DecidableEq, Repr

def kind : TS856.Op → Kind
  | (none, .alu ..) => .localOp
  | (none, .bar (.imm 0) (.imm 0) .sync) => .sync
  | (none, .shfl _ _ _ _ _ _ (.imm 4294967295)) => .shuffle
  | (none, .ld .weak (.sp .shared) 4 _ _) => .load
  | (none, .st .weak (.sp .shared) 4 _ _) => .store
  | (none, .ld .weak (.sp .global) 4 _ _) => .globalOp
  | (none, .st .weak (.sp .global) 4 _ _) => .globalOp
  | (some (_,true), .bra pc) => .branch pc
  | (none, .exit) => .stop
  | _ => .invalid

def expected (i : Nat) : Kind :=
  match i with
  | 5578 => .shuffle
  | 5582 => .shuffle
  | 5586 => .shuffle
  | 5590 => .shuffle
  | 5594 => .shuffle
  | 5598 => .sync
  | 5600 => .branch 5604
  | 5603 => .store
  | 5609 => .sync
  | 5613 => .load
  | 5614 => .shuffle
  | 5617 => .shuffle
  | 5620 => .shuffle
  | 5623 => .shuffle
  | 5626 => .shuffle
  | 5631 => .shuffle
  | 5635 => .shuffle
  | 5637 => .branch 5639
  | 5638 => .store
  | 5641 => .store
  | 5644 => .store
  | 5649 => .store
  | 5650 => .store
  | 5651 => .sync
  | 5654 => .branch 5911
  | 5790 => .branch 5683
  | 5809 => .load
  | 5815 => .branch 5797
  | 5818 => .load
  | 5824 => .branch 5831
  | 5827 => .globalOp
  | 5837 => .shuffle
  | 5840 => .shuffle
  | 5843 => .shuffle
  | 5846 => .shuffle
  | 5849 => .shuffle
  | 5852 => .sync
  | 5853 => .branch 5857
  | 5856 => .store
  | 5863 => .sync
  | 5864 => .load
  | 5865 => .shuffle
  | 5868 => .shuffle
  | 5871 => .shuffle
  | 5874 => .shuffle
  | 5877 => .shuffle
  | 5880 => .shuffle
  | 5883 => .shuffle
  | 5885 => .branch 5887
  | 5886 => .store
  | 5887 => .sync
  | 5902 => .load
  | 5908 => .branch 5890
  | 5912 => .branch 5916
  | 5915 => .globalOp
  | 5916 => .stop
  | 5917 => .stop
  | _ => .localOp

theorem decoded : (window raw.program 5569 349).map kind =
    (List.range 349).map (fun i => expected (5569+i)) := by
  rw [windows_of raw.line raw.body _ _ (by decide)]
  rfl

def syncs : List Nat := [5598, 5609, 5651, 5852, 5863, 5887]
def shuffles : List Nat := [5578, 5582, 5586, 5590, 5594, 5614, 5617, 5620, 5623, 5626, 5631, 5635, 5837, 5840, 5843, 5846, 5849, 5865, 5868, 5871, 5874, 5877, 5880, 5883]
def writes : List Nat := [5603, 5638, 5641, 5644, 5649, 5650, 5856, 5886]
def reads : List Nat := [5613, 5809, 5818, 5864, 5902]
#print axioms decoded
end TS856.Scan.Flow
