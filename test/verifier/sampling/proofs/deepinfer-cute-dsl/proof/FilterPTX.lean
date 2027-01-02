import RoundedText
import Binding

namespace TS856.Filter
open Lachesis Lachesis.Front
set_option maxRecDepth 200000
set_option maxHeartbeats 64000000

inductive Kind where
  | localOp | approx | unpack | sync | shuffle
  | sharedLoad | sharedStore | sharedAtom
  | globalLoad | globalStore | paramLoad
  | condBra (pc : Nat) | uncondBra (pc : Nat)
  | stop | invalid
  deriving DecidableEq, Repr

def kind : TS856.Op → Kind
  | (none, .alu ..) => .localOp
  | (none, .approx ..) => .approx
  | (none, .unpack ..) => .unpack
  | (none, .bar (.imm 0) (.imm 0) .sync) => .sync
  | (none, .shfl _ _ _ _ _ _ (.imm 4294967295)) => .shuffle
  | (none, .ld .weak (.sp .shared) _ _ _) => .sharedLoad
  | (none, .st .weak (.sp .shared) _ _ _) => .sharedStore
  | (none, .atom (.strong (.relaxed, .relaxed) .gpu) (.sp .shared) 4 (.alu (.add 32)) _ _ _) => .sharedAtom
  | (none, .ld .weak (.sp .global) _ _ _) => .globalLoad
  | (none, .st .weak (.sp .global) _ _ _) => .globalStore
  | (none, .ld .weak (.sp .param) _ _ _) => .paramLoad
  | (some (_, true), .bra pc) => .condBra pc
  | (none, .bra pc) => .uncondBra pc
  | (none, .exit) => .stop
  | _ => .invalid

theorem windows_eq (i len : Nat) (h : i + len ≤ 5918) :
    window rounded.program i len = (List.range len).map (fun j => rounded.line (i + j)) := by
  unfold window; rw [rounded.body]
  apply List.ext_getElem
  · simp; omega
  · intro j h1 h2; simp

def chunkKinds_0 : List Kind := [
  .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad, .localOp, .shuffle,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .globalLoad, .localOp, .localOp, .localOp,
  .globalLoad, .localOp, .globalLoad, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .unpack, .unpack, .localOp,
  .localOp, .globalLoad, .unpack, .unpack, .localOp, .localOp, .globalLoad, .unpack, .unpack, .localOp, .localOp, .globalLoad,
  .unpack, .unpack, .localOp, .localOp, .globalLoad, .unpack, .unpack, .localOp, .localOp, .globalLoad, .unpack, .unpack,
  .localOp, .localOp, .globalLoad, .unpack, .unpack, .localOp, .localOp, .globalLoad, .unpack, .unpack, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .localOp,
  .localOp, .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .sync, .sharedStore,
  .sync, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx
]
private theorem flow_chunk_0 : (window rounded.program 0 512).map kind = chunkKinds_0 := by
  rw [windows_eq 0 512 (by decide)]
  rfl

def chunkKinds_1 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .sync,
  .sharedStore, .sync, .sharedLoad, .localOp, .shuffle, .localOp, .shuffle, .localOp, .shuffle, .localOp, .shuffle, .localOp,
  .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .localOp, .localOp, .condBra 49, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 4664,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2346, .localOp, .localOp, .localOp, .condBra 2346,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 788, .sharedStore, .sharedStore, .sharedStore,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore,
  .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sync, .localOp, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .globalLoad, .localOp,
  .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 880, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 880, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 916, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 916, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 952, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 952, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 988, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 988, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1024, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1024, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom
]
private theorem flow_chunk_1 : (window rounded.program 512 512).map kind = chunkKinds_1 := by
  rw [windows_eq 512 512 (by decide)]
  rfl

def chunkKinds_2 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1060, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1060, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1096, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1096, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1132, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1132, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1168, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1168, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1204, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1204, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1240, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1240, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1276, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1276, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1312, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1312, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1348, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1348, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1384, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1384, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1420, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1420, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1456, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1456, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1492, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1492, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1528, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1528, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp
]
private theorem flow_chunk_2 : (window rounded.program 1024 512).map kind = chunkKinds_2 := by
  rw [windows_eq 1024 512 (by decide)]
  rfl

def chunkKinds_3 : List Kind := [
  .localOp, .localOp, .condBra 1564, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1564, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 1600, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1600, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 1636, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1636, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 1672, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1672, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 1708, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1708, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 1744, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1744, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 1780, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1780, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 1816, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1816, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 1852, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1852, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 1888, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1888, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 1924, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1924, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 1960, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1960, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 1996, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1996, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .condBra 821, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .sync, .sharedLoad, .sharedLoad, .sharedLoad, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .sharedLoad,
  .localOp, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedLoad, .localOp, .sharedLoad,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .sync, .condBra 2047, .sharedStore, .localOp
]
private theorem flow_chunk_3 : (window rounded.program 1536 512).map kind = chunkKinds_3 := by
  rw [windows_eq 1536 512 (by decide)]
  rfl

def chunkKinds_4 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedLoad, .shuffle, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .localOp, .shuffle, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .sync, .condBra 2094, .sharedStore, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sync, .sharedLoad, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2292, .sharedLoad,
  .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2146, .localOp, .localOp, .sharedStore, .localOp, .localOp,
  .sharedStore, .sharedStore, .sharedLoad, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 2167, .localOp, .localOp, .localOp, .sharedStore, .localOp, .localOp, .sharedStore, .sharedStore, .sharedLoad,
  .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2188,
  .localOp, .localOp, .localOp, .sharedStore, .localOp, .localOp, .sharedStore, .sharedStore, .sharedLoad, .sharedLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2209, .localOp, .localOp, .localOp,
  .sharedStore, .localOp, .localOp, .sharedStore, .sharedStore, .sharedLoad, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2229, .localOp, .localOp, .sharedStore, .localOp, .localOp, .sharedStore,
  .sharedStore, .sharedLoad, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .condBra 2250, .localOp, .localOp, .localOp, .sharedStore, .localOp, .localOp, .sharedStore, .sharedStore, .sharedLoad, .sharedLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2271, .localOp,
  .localOp, .localOp, .sharedStore, .localOp, .localOp, .sharedStore, .sharedStore, .sharedLoad, .sharedLoad, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2292, .localOp, .localOp, .localOp, .sharedStore,
  .localOp, .localOp, .sharedStore, .sharedStore, .localOp, .sync, .sharedLoad, .sharedLoad, .localOp, .localOp, .localOp, .localOp,
  .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 800, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .condBra 2346, .localOp, .localOp, .localOp, .localOp, .condBra 2346, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .condBra 2841, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .globalLoad, .localOp,
  .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .condBra 2389, .localOp,
  .localOp, .localOp, .localOp, .localOp, .uncondBra 2391, .localOp, .localOp, .localOp, .localOp, .condBra 2400, .localOp, .localOp,
  .localOp, .localOp, .localOp, .uncondBra 2402, .localOp, .localOp, .localOp, .localOp, .condBra 2411, .localOp, .localOp, .localOp,
  .localOp, .localOp, .uncondBra 2413, .localOp, .localOp, .localOp, .localOp, .condBra 2422, .localOp, .localOp, .localOp, .localOp,
  .localOp, .uncondBra 2424, .localOp, .localOp, .localOp, .localOp, .condBra 2433, .localOp, .localOp, .localOp, .localOp, .localOp,
  .uncondBra 2435, .localOp, .localOp, .localOp, .localOp, .condBra 2444, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2446,
  .localOp, .localOp, .localOp, .localOp, .condBra 2455, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2457, .localOp,
  .localOp, .localOp, .localOp, .condBra 2466, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2468, .localOp, .localOp,
  .localOp, .localOp, .condBra 2477, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2479, .localOp, .localOp, .localOp,
  .localOp, .condBra 2488, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2490, .localOp, .localOp, .localOp, .localOp,
  .condBra 2499, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2501, .localOp, .localOp, .localOp, .localOp, .condBra 2510,
  .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2512, .localOp, .localOp, .localOp, .localOp, .condBra 2521, .localOp,
  .localOp, .localOp, .localOp, .localOp, .uncondBra 2523, .localOp, .localOp, .localOp, .localOp, .condBra 2532, .localOp, .localOp,
  .localOp, .localOp, .localOp, .uncondBra 2534, .localOp, .localOp, .localOp, .localOp, .condBra 2543, .localOp, .localOp, .localOp,
  .localOp, .localOp, .uncondBra 2545, .localOp, .localOp, .localOp, .localOp, .condBra 2554, .localOp, .localOp, .localOp, .localOp,
  .localOp, .uncondBra 2556, .localOp, .localOp, .localOp, .localOp, .condBra 2565, .localOp
]
private theorem flow_chunk_4 : (window rounded.program 2048 512).map kind = chunkKinds_4 := by
  rw [windows_eq 2048 512 (by decide)]
  rfl

def chunkKinds_5 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .uncondBra 2567, .localOp, .localOp, .localOp, .localOp, .condBra 2576, .localOp, .localOp,
  .localOp, .localOp, .localOp, .uncondBra 2578, .localOp, .localOp, .localOp, .localOp, .condBra 2587, .localOp, .localOp, .localOp,
  .localOp, .localOp, .uncondBra 2589, .localOp, .localOp, .localOp, .localOp, .condBra 2598, .localOp, .localOp, .localOp, .localOp,
  .localOp, .uncondBra 2600, .localOp, .localOp, .localOp, .localOp, .condBra 2609, .localOp, .localOp, .localOp, .localOp, .localOp,
  .uncondBra 2611, .localOp, .localOp, .localOp, .localOp, .condBra 2620, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2622,
  .localOp, .localOp, .localOp, .localOp, .condBra 2631, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2633, .localOp,
  .localOp, .localOp, .localOp, .condBra 2642, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2644, .localOp, .localOp,
  .localOp, .localOp, .condBra 2653, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2655, .localOp, .localOp, .localOp,
  .localOp, .condBra 2664, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2666, .localOp, .localOp, .localOp, .localOp,
  .condBra 2675, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2677, .localOp, .localOp, .localOp, .localOp, .condBra 2686,
  .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2688, .localOp, .localOp, .localOp, .localOp, .condBra 2697, .localOp,
  .localOp, .localOp, .localOp, .localOp, .uncondBra 2699, .localOp, .localOp, .localOp, .localOp, .condBra 2708, .localOp, .localOp,
  .localOp, .localOp, .localOp, .uncondBra 2710, .localOp, .localOp, .localOp, .localOp, .condBra 2719, .localOp, .localOp, .localOp,
  .localOp, .localOp, .uncondBra 2721, .localOp, .localOp, .localOp, .localOp, .condBra 2730, .localOp, .localOp, .localOp, .localOp,
  .localOp, .uncondBra 2732, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2357, .sync, .sharedStore, .sync, .sharedLoad,
  .localOp, .localOp, .localOp, .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .localOp, .localOp, .localOp,
  .sync, .sharedStore, .sync, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedStore,
  .sync, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .localOp,
  .localOp, .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 4664,
  .sync, .localOp, .condBra 2852, .sharedStore, .localOp, .condBra 3401, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .globalLoad, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad,
  .localOp, .condBra 2900, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .condBra 2916, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 2932, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .condBra 2948, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .condBra 2964, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 2980, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .condBra 2996, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3012, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3028, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .condBra 3044, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3060, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3076, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp
]
private theorem flow_chunk_5 : (window rounded.program 2560 512).map kind = chunkKinds_5 := by
  rw [windows_eq 2560 512 (by decide)]
  rfl

def chunkKinds_6 : List Kind := [
  .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3092, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3108, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .condBra 3124, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3140, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3156, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .condBra 3172, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3188, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3204, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .condBra 3220, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3236, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3252, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .condBra 3268, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3284, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3300, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .condBra 3316, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3332, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3348, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .condBra 3364, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3380, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3396, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .condBra 4611, .uncondBra 2861, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .globalLoad, .localOp,
  .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .sync, .condBra 3487, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .sync, .sharedLoad, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .shuffle, .localOp, .localOp,
  .localOp, .localOp, .condBra 3523, .localOp, .condBra 3522, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .condBra 3550, .localOp, .condBra 3549, .localOp, .sharedStore, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3577, .localOp, .condBra 3576, .localOp, .sharedStore,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp
]
private theorem flow_chunk_6 : (window rounded.program 3072 512).map kind = chunkKinds_6 := by
  rw [windows_eq 3072 512 (by decide)]
  rfl

def chunkKinds_7 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp,
  .localOp, .localOp, .condBra 3604, .localOp, .condBra 3603, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3631, .localOp, .condBra 3630, .localOp, .sharedStore, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3658, .localOp, .condBra 3657, .localOp,
  .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3685,
  .localOp, .condBra 3684, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp,
  .localOp, .localOp, .condBra 3712, .localOp, .condBra 3711, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .sync, .condBra 3779, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedLoad,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .condBra 3815, .localOp,
  .condBra 3814, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .condBra 3842, .localOp, .condBra 3841, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .condBra 3869, .localOp, .condBra 3868, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3896, .localOp, .condBra 3895, .localOp, .sharedStore, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3923, .localOp, .condBra 3922,
  .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .condBra 3950, .localOp, .condBra 3949, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .condBra 3977, .localOp, .condBra 3976, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4004, .localOp, .condBra 4003, .localOp, .sharedStore, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .sync, .condBra 4071, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .sync, .sharedLoad, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle
]
private theorem flow_chunk_7 : (window rounded.program 3584 512).map kind = chunkKinds_7 := by
  rw [windows_eq 3584 512 (by decide)]
  rfl

def chunkKinds_8 : List Kind := [
  .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .condBra 4107, .localOp, .condBra 4106, .sharedStore, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4134, .localOp, .condBra 4133, .localOp,
  .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4161,
  .localOp, .condBra 4160, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp,
  .localOp, .localOp, .condBra 4188, .localOp, .condBra 4187, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4215, .localOp, .condBra 4214, .localOp, .sharedStore, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4242, .localOp, .condBra 4241, .localOp,
  .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4269,
  .localOp, .condBra 4268, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp,
  .localOp, .localOp, .condBra 4296, .localOp, .condBra 4295, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .sync, .condBra 4363, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedLoad,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .condBra 4399, .localOp,
  .condBra 4398, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .condBra 4426, .localOp, .condBra 4425, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .condBra 4453, .localOp, .condBra 4452, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4480, .localOp, .condBra 4479, .localOp, .sharedStore, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4507, .localOp, .condBra 4506,
  .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .condBra 4534, .localOp, .condBra 4533, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .condBra 4561, .localOp, .condBra 4560, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4588, .localOp, .condBra 4587, .localOp, .sharedStore, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp
]
private theorem flow_chunk_8 : (window rounded.program 4096 512).map kind = chunkKinds_8 := by
  rw [windows_eq 4096 512 (by decide)]
  rfl

def chunkKinds_9 : List Kind := [
  .localOp, .localOp, .condBra 3409, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .sync, .sharedStore, .sync, .sharedLoad,
  .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .shuffle, .localOp, .shuffle, .localOp, .shuffle, .localOp,
  .shuffle, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp,
  .globalLoad, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp,
  .globalLoad, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp,
  .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp,
  .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .globalStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp
]
private theorem flow_chunk_9 : (window rounded.program 4608 512).map kind = chunkKinds_9 := by
  rw [windows_eq 4608 512 (by decide)]
  rfl

def chunkKinds_10 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .globalStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalStore,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalStore, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalStore,
  .localOp, .localOp, .condBra 4669, .localOp, .condBra 5911
]
private theorem flow_chunk_10 : (window rounded.program 5120 449).map kind = chunkKinds_10 := by
  rw [windows_eq 5120 449 (by decide)]
  rfl

def expectedList : List Kind := ((((((((((([] ++ chunkKinds_0) ++ chunkKinds_1) ++ chunkKinds_2) ++ chunkKinds_3) ++ chunkKinds_4) ++ chunkKinds_5) ++ chunkKinds_6) ++ chunkKinds_7) ++ chunkKinds_8) ++ chunkKinds_9) ++ chunkKinds_10)

private theorem window_append (d : KDecoded) (a m n : Nat) (h : a + m ≤ d.body.length) :
    window d a (m + n) = window d a m ++ window d (a + m) n := by
  unfold window
  apply List.ext_getElem
  · simp; omega
  · intro j h1 h2
    simp only [List.getElem_take, List.getElem_drop, List.getElem_append]
    by_cases hjm : j < (List.take m (List.drop a d.body)).length
    · simp only [hjm, dite_eq_left]
    · simp only [hjm, dite_eq_right, not_false_eq_true]
      have hlen : (List.take m (List.drop a d.body)).length = m := by simp; omega
      congr 1; omega

theorem decoded_flow : (window rounded.program 0 5569).map kind = expectedList := by
  have hlen : rounded.program.body.length = 5918 := by rw [rounded.body]; simp
  have hstep : ∀ (a m n : Nat) (xs ys : List Kind), a + m ≤ 5918 →
      (window rounded.program a m).map kind = xs →
      (window rounded.program (a + m) n).map kind = ys →
      (window rounded.program a (m + n)).map kind = xs ++ ys := by
    intro a m n xs ys hle hm hn
    rw [window_append _ a m n (by omega), List.map_append, hm, hn]
  have h0 : (window rounded.program 0 0).map kind = [] := rfl
  have h1 := hstep 0 0 512 _ _ (by decide) h0 flow_chunk_0
  have h2 := hstep 0 512 512 _ _ (by decide) h1 flow_chunk_1
  have h3 := hstep 0 1024 512 _ _ (by decide) h2 flow_chunk_2
  have h4 := hstep 0 1536 512 _ _ (by decide) h3 flow_chunk_3
  have h5 := hstep 0 2048 512 _ _ (by decide) h4 flow_chunk_4
  have h6 := hstep 0 2560 512 _ _ (by decide) h5 flow_chunk_5
  have h7 := hstep 0 3072 512 _ _ (by decide) h6 flow_chunk_6
  have h8 := hstep 0 3584 512 _ _ (by decide) h7 flow_chunk_7
  have h9 := hstep 0 4096 512 _ _ (by decide) h8 flow_chunk_8
  have h10 := hstep 0 4608 512 _ _ (by decide) h9 flow_chunk_9
  have h11 := hstep 0 5120 449 _ _ (by decide) h10 flow_chunk_10
  exact h11

theorem expectedList_length : expectedList.length = 5569 := by
  have h := congrArg List.length decoded_flow
  rw [windows_eq 0 5569 (by decide)] at h
  simpa using h.symm

theorem all_valid_kinds : expectedList.all (fun k => decide (k ≠ .invalid)) = true := by
  unfold expectedList
  simp only [List.all_append, Bool.and_eq_true, List.all_nil, true_and]
  repeat (first | refine ⟨?_, ?_⟩ | decide)

theorem no_invalid (pc : Nat) (hpc : pc < 5569) : kind (rounded.line pc) ≠ .invalid := by
  have h := congrArg (fun l => l[pc]?) decoded_flow
  rw [windows_eq 0 5569 (by decide)] at h
  simp only [List.getElem?_map, List.getElem?_range hpc, Option.map_some, Nat.zero_add] at h
  have hmem : expectedList[pc]? = some (kind (rounded.line pc)) := h.symm
  have hin : kind (rounded.line pc) ∈ expectedList := List.mem_of_getElem? hmem
  exact of_decide_eq_true ((List.all_eq_true.mp all_valid_kinds) _ hin)

def paramClamp : List TS856.Op := [
  (none, Instr.alu (AluOp.add 32) 32 [Src.reg 31, Src.imm 4294803456]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 false) 33 [Src.reg 32, Src.imm 4294803457]),
  (none, Instr.alu (AluOp.selp) 34 [Src.imm 163841, Src.reg 31, Src.reg 33]),
  (none, Instr.alu (AluOp.fsetp { lt := true, eq := true, gt := false, un := false } Float.f32 false 1) 35 [Src.reg 27, Src.imm 0]),
  (none, Instr.alu (AluOp.selp) 36 [Src.imm 1, Src.reg 34, Src.reg 35]),
  (none, Instr.alu (AluOp.flt (Float.Arith.div) Float.f32 1 (Float.Mode.rn) false false) 37 [Src.imm 1065353216, Src.reg 27]),
  (none, Instr.alu (AluOp.selp) 38 [Src.imm 1065353216, Src.reg 37, Src.reg 35])
]

def bflyAddrs : List TS856.Op := [
  (none, Instr.alu (AluOp.shl 32) 41 [Src.reg 16, Src.imm 2]),
  (none, Instr.alu (AluOp.add 32) 42 [Src.reg 13, Src.reg 41]),
  (none, Instr.alu (AluOp.xor 32) 43 [Src.reg 41, Src.imm 512]),
  (none, Instr.alu (AluOp.add 32) 44 [Src.reg 13, Src.reg 43]),
  (none, Instr.alu (AluOp.xor 32) 45 [Src.reg 41, Src.imm 256]),
  (none, Instr.alu (AluOp.add 32) 46 [Src.reg 13, Src.reg 45]),
  (none, Instr.alu (AluOp.xor 32) 47 [Src.reg 41, Src.imm 128]),
  (none, Instr.alu (AluOp.add 32) 48 [Src.reg 13, Src.reg 47])
]

def normExit : List TS856.Op := [
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1) 737 [Src.reg 715, Src.imm 0]),
  (none, Instr.alu (AluOp.selp) 738 [Src.imm 4286578688, Src.reg 736, Src.reg 737]),
  (none, Instr.alu (AluOp.flt (Float.Arith.neg) Float.f32 1 (Float.Mode.rn) false false) 739 [Src.reg 738]),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1) 740 [Src.reg 738, Src.imm 4286578688]),
  (none, Instr.alu (AluOp.add 64) 741 [Src.reg 6, Src.reg 25]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.global)) 4 [742] (Src.disp 741 64 0)),
  (none, Instr.alu (AluOp.fsetp { lt := true, eq := false, gt := false, un := false } Float.f32 false 1) 743 [Src.reg 29, Src.imm 1065353216]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 744 [Src.reg 36, Src.imm 163840]),
  (none, Instr.alu (AluOp.or 1) 745 [Src.reg 743, Src.reg 744]),
  (none, Instr.alu (AluOp.not 1) 746 [Src.reg 745]),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := false, un := true } Float.f32 false 1) 747 [Src.reg 742, Src.imm 2139095040]),
  (none, Instr.alu (AluOp.and 1) 748 [Src.reg 746, Src.reg 747]),
  (none, Instr.alu (AluOp.shl 32) 749 [Src.reg 39, Src.imm 2]),
  (none, Instr.alu (AluOp.add 32) 750 [Src.reg 13, Src.reg 749]),
  (none, Instr.alu (AluOp.mov) 751 [Src.imm 163840]),
  (none, Instr.alu (AluOp.mov) 752 [Src.imm 4286578688]),
  (none, Instr.alu (AluOp.or 1) 753 [Src.reg 740, Src.reg 748]),
  (some (753, true), Instr.bra 4664)
]

def filterGate : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 754 [Src.reg 36, Src.imm 1]),
  (none, Instr.alu (AluOp.and 32) 755 [Src.reg 41, Src.imm 28]),
  (none, Instr.alu (AluOp.add 32) 756 [Src.reg 13, Src.reg 755]),
  (none, Instr.alu (AluOp.mov) 757 [Src.imm 163840]),
  (none, Instr.alu (AluOp.mov) 758 [Src.imm 1]),
  (none, Instr.alu (AluOp.mov) 759 [Src.imm 4286578688]),
  (none, Instr.alu (AluOp.mov) 752 [Src.reg 51]),
  (some (754, true), Instr.bra 2346),
  (none, Instr.alu (AluOp.mov) 758 [Src.imm 163840]),
  (none, Instr.alu (AluOp.mov) 752 [Src.reg 759]),
  (none, Instr.alu (AluOp.mov) 757 [Src.reg 758]),
  (some (746, true), Instr.bra 2346)
]

def skipP : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 760 [Src.reg 36, Src.imm 163840]),
  (none, Instr.alu (AluOp.fsetp { lt := true, eq := false, gt := false, un := false } Float.f32 false 1) 761 [Src.reg 29, Src.imm 1065353216]),
  (none, Instr.alu (AluOp.flt (Float.Arith.fma) Float.f32 1 (Float.Mode.rn) false false) 762 [Src.reg 739, Src.imm 1002150045, Src.imm 1056964608]),
  (none, Instr.alu (AluOp.fcvt (CvtSrc.flt Float.f32) Float.f32 1 1 (Float.Mode.rn) false true false) 763 [Src.reg 762]),
  (none, Instr.alu (AluOp.mov) 764 [Src.imm 1262485505]),
  (none, Instr.alu (AluOp.mov) 765 [Src.imm 1132199936]),
  (none, Instr.alu (AluOp.flt (Float.Arith.fma) Float.f32 1 (Float.Mode.rm) false false) 766 [Src.reg 763, Src.reg 765, Src.reg 764]),
  (none, Instr.alu (AluOp.flt (Float.Arith.add) Float.f32 1 (Float.Mode.rn) false false) 767 [Src.reg 766, Src.imm 3409969279]),
  (none, Instr.alu (AluOp.flt (Float.Arith.neg) Float.f32 1 (Float.Mode.rn) false false) 768 [Src.reg 767]),
  (none, Instr.alu (AluOp.flt (Float.Arith.fma) Float.f32 1 (Float.Mode.rn) false false) 769 [Src.reg 739, Src.imm 1069066811, Src.reg 768]),
  (none, Instr.alu (AluOp.flt (Float.Arith.fma) Float.f32 1 (Float.Mode.rn) false false) 770 [Src.reg 739, Src.imm 849703008, Src.reg 769]),
  (none, Instr.alu (AluOp.shl 32) 771 [Src.reg 766, Src.imm 23]),
  (none, Instr.approx (Float.Fn.ex2) true 772 [Src.reg 770]),
  (none, Instr.alu (AluOp.flt (Float.Arith.mul) Float.f32 1 (Float.Mode.rn) false false) 773 [Src.reg 772, Src.reg 771]),
  (none, Instr.alu (AluOp.flt (Float.Arith.mul) Float.f32 1 (Float.Mode.rn) false false) 774 [Src.reg 773, Src.imm 1325400064]),
  (none, Instr.alu (AluOp.flt (Float.Arith.rint) Float.f32 1 (Float.Mode.rp) false false) 775 [Src.reg 774]),
  (none, Instr.alu (AluOp.fint 64 64 false Float.f32 (Float.Mode.rz) false) 776 [Src.reg 775]),
  (none, Instr.alu (AluOp.cvt 64 32 false) 777 [Src.reg 36]),
  (none, Instr.alu (AluOp.mulLo 64) 778 [Src.reg 776, Src.reg 777]),
  (none, Instr.alu (AluOp.flt (Float.Arith.mul) Float.f32 1 (Float.Mode.rn) false false) 779 [Src.reg 29, Src.imm 1325400064]),
  (none, Instr.alu (AluOp.fint 64 64 false Float.f32 (Float.Mode.rz) false) 780 [Src.reg 779]),
  (none, Instr.alu (AluOp.add 64) 781 [Src.reg 780, Src.imm 1]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 64 false) 782 [Src.reg 778, Src.reg 781]),
  (none, Instr.alu (AluOp.selp) 783 [Src.imm 1065353216, Src.reg 29, Src.reg 782]),
  (none, Instr.alu (AluOp.selp) 784 [Src.reg 783, Src.reg 29, Src.reg 760]),
  (none, Instr.alu (AluOp.selp) 29 [Src.reg 784, Src.reg 29, Src.reg 761]),
  (none, Instr.alu (AluOp.fsetp { lt := true, eq := false, gt := false, un := false } Float.f32 false 1) 785 [Src.reg 29, Src.imm 1065353216]),
  (none, Instr.alu (AluOp.flt (Float.Arith.mul) Float.f32 1 (Float.Mode.rn) false false) 786 [Src.reg 29, Src.imm 1325400064]),
  (none, Instr.alu (AluOp.fint 32 32 false Float.f32 (Float.Mode.rz) false) 787 [Src.reg 786]),
  (none, Instr.alu (AluOp.add 32) 788 [Src.reg 787, Src.imm 1]),
  (none, Instr.alu (AluOp.selp) 789 [Src.reg 788, Src.imm 4294967295, Src.reg 785]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 790 [Src.reg 16, Src.imm 0]),
  (some (790, true), Instr.bra 788),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 13 32 25668) [Src.imm 0]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 13 32 25672) [Src.reg 36, Src.reg 789]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 13 32 25680) [Src.imm 0])
]

def radixShift : List TS856.Op := [
  (none, Instr.alu (AluOp.madLo 32) 804 [Src.reg 803, Src.imm 4294967285, Src.imm 22])
]

def keyCode : List TS856.Op := [
  (none, Instr.alu (AluOp.xor 32) 854 [Src.reg 809, Src.imm 2147483647]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 855 [Src.reg 809, Src.imm 2147483648]),
  (none, Instr.alu (AluOp.selp) 856 [Src.reg 809, Src.reg 854, Src.reg 855]),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1) 857 [Src.reg 809, Src.imm 0]),
  (none, Instr.alu (AluOp.selp) 858 [Src.imm 2147483647, Src.reg 856, Src.reg 857])
]

def bucketCode : List TS856.Op := [
  (none, Instr.alu (AluOp.shr 32 false) 859 [Src.reg 858, Src.reg 804]),
  (none, Instr.alu (AluOp.and 32) 860 [Src.reg 858, Src.reg 801]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 861 [Src.reg 860, Src.reg 802]),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := false, un := true } Float.f32 false 1) 862 [Src.reg 809, Src.imm 4286578688]),
  (none, Instr.alu (AluOp.or 1) 863 [Src.reg 862, Src.reg 861]),
  (some (863, true), Instr.bra 880),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := true, un := true } Float.f32 false 1) 864 [Src.reg 29, Src.imm 1065353216]),
  (none, Instr.alu (AluOp.shl 32) 865 [Src.reg 859, Src.imm 2]),
  (none, Instr.alu (AluOp.and 32) 866 [Src.reg 865, Src.imm 8188]),
  (none, Instr.alu (AluOp.add 32) 867 [Src.reg 13, Src.reg 866]),
  (none, Instr.alu (AluOp.add 32) 868 [Src.reg 867, Src.imm 9252]),
  (none, Instr.atom (Strength.strong (Rd.relaxed, Wr.relaxed) (Scope.gpu)) (Win.sp (Space.shared)) 4 (AtomOp.alu (AluOp.add 32)) 869 (Src.disp 868 32 0) [Src.imm 1]),
  (some (864, true), Instr.bra 880)
]

def radixUpdate : List TS856.Op := [
  (none, Instr.alu (AluOp.fsetp { lt := true, eq := false, gt := false, un := true } Float.f32 false 1) 2225 [Src.reg 29, Src.imm 1065353216]),
  (none, Instr.bar (Src.imm 0) (Src.imm 0) (BarForm.sync)),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [2226] (Src.disp 13 32 25668)),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [34, 789] (Src.disp 13 32 25672)),
  (none, Instr.alu (AluOp.mov) 2227 [Src.imm 2047]),
  (none, Instr.alu (AluOp.shl 32) 2228 [Src.reg 2227, Src.reg 804]),
  (none, Instr.alu (AluOp.or 32) 801 [Src.reg 2228, Src.reg 801]),
  (none, Instr.alu (AluOp.add 32) 800 [Src.reg 803, Src.imm 1]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [2229] (Src.disp 13 32 25680)),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 2230 [Src.reg 34, Src.reg 2229]),
  (none, Instr.alu (AluOp.or 1) 2231 [Src.reg 2225, Src.reg 2230]),
  (none, Instr.alu (AluOp.not 32) 2232 [Src.reg 801]),
  (none, Instr.alu (AluOp.selp) 2233 [Src.imm 0, Src.reg 2232, Src.reg 2231]),
  (none, Instr.alu (AluOp.or 32) 802 [Src.reg 2233, Src.reg 2226]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 false) 2234 [Src.reg 803, Src.imm 2]),
  (none, Instr.alu (AluOp.and 1) 2235 [Src.reg 2231, Src.reg 2234]),
  (some (2235, true), Instr.bra 800)
]

def unkeyCode : List TS856.Op := [
  (none, Instr.alu (AluOp.xor 32) 2236 [Src.reg 802, Src.imm 2147483647]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 2237 [Src.reg 802, Src.imm 0]),
  (none, Instr.alu (AluOp.selp) 2238 [Src.reg 802, Src.reg 2236, Src.reg 2237])
]

def thresholdDone : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 2239 [Src.reg 2229, Src.imm 0]),
  (none, Instr.alu (AluOp.mov) 757 [Src.imm 0]),
  (none, Instr.alu (AluOp.mov) 752 [Src.reg 759]),
  (none, Instr.alu (AluOp.mov) 758 [Src.reg 34]),
  (some (2239, true), Instr.bra 2346),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := true, un := true } Float.f32 false 1) 2240 [Src.reg 29, Src.imm 1065353216]),
  (none, Instr.alu (AluOp.mov) 752 [Src.reg 2238]),
  (none, Instr.alu (AluOp.mov) 758 [Src.reg 34]),
  (none, Instr.alu (AluOp.mov) 757 [Src.reg 2229]),
  (some (2240, true), Instr.bra 2346)
]

def minpGate : List TS856.Op := [
  (none, Instr.alu (AluOp.flt (Float.Arith.sub) Float.f32 1 (Float.Mode.rn) false false) 2262 [Src.reg 51, Src.reg 752]),
  (none, Instr.alu (AluOp.fsetp { lt := true, eq := true, gt := false, un := true } Float.f32 false 1) 2263 [Src.reg 2262, Src.reg 742]),
  (some (2263, true), Instr.bra 2841)
]

def minpExit : List TS856.Op := [
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1) 2635 [Src.reg 2634, Src.imm 0]),
  (none, Instr.alu (AluOp.selp) 2636 [Src.imm 4286578688, Src.reg 2589, Src.reg 2635]),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := false, gt := true, un := false } Float.f32 false 1) 2637 [Src.reg 2636, Src.reg 752]),
  (none, Instr.alu (AluOp.selp) 752 [Src.reg 2636, Src.reg 752, Src.reg 2637]),
  (none, Instr.alu (AluOp.selp) 758 [Src.imm 163840, Src.reg 758, Src.reg 2637]),
  (none, Instr.alu (AluOp.selp) 757 [Src.imm 163840, Src.reg 757, Src.reg 2637])
]

def retainedGate : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 true) 2638 [Src.reg 36, Src.imm 163839]),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := true, un := true } Float.f32 false 1) 2639 [Src.reg 29, Src.imm 1065353216]),
  (none, Instr.alu (AluOp.and 1) 2640 [Src.reg 2639, Src.reg 2638]),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := false, un := true } Float.f32 false 1) 2641 [Src.reg 752, Src.imm 4286578688]),
  (none, Instr.alu (AluOp.mov) 751 [Src.imm 163840]),
  (none, Instr.alu (AluOp.and 1) 2642 [Src.reg 2640, Src.reg 2641]),
  (some (2642, true), Instr.bra 4664),
  (none, Instr.bar (Src.imm 0) (Src.imm 0) (BarForm.sync)),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 2643 [Src.reg 16, Src.imm 0]),
  (some (2643, true), Instr.bra 2852),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 13 32 25668) [Src.imm 163840]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 2644 [Src.reg 758, Src.reg 757]),
  (some (2644, true), Instr.bra 3401)
]

def writeSelect : List TS856.Op := [
  (none, Instr.alu (AluOp.selp) 4413 [Src.reg 4412, Src.imm 0, Src.reg 4398]),
  (none, Instr.alu (AluOp.selp) 4414 [Src.reg 4412, Src.reg 4413, Src.reg 4395]),
  (none, Instr.alu (AluOp.selp) 4415 [Src.reg 4414, Src.reg 4394, Src.reg 4333])
]

def weightCode : List TS856.Op := [
  (none, Instr.alu (AluOp.flt (Float.Arith.mul) Float.f32 1 (Float.Mode.rn) false false) 4418 [Src.reg 4415, Src.imm 1325400064]),
  (none, Instr.alu (AluOp.fint 32 32 false Float.f32 (Float.Mode.rz) false) 4419 [Src.reg 4418]),
  (none, Instr.alu (AluOp.min 32 false) 4420 [Src.reg 4419, Src.imm 2147483647])
]

def eosSelect : List TS856.Op := [
  (none, Instr.alu (AluOp.add 32) 4422 [Src.reg 4335, Src.imm 1]),
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 4423 [Src.reg 4422, Src.reg 11]),
  (none, Instr.alu (AluOp.selp) 4424 [Src.imm 1065353216, Src.imm 0, Src.reg 4423])
]

def maskedExit : List TS856.Op := [
  (none, Instr.alu (AluOp.add 32) 4328 [Src.reg 4328, Src.imm 1]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 5244 [Src.reg 4328, Src.imm 20]),
  (some (5244, true), Instr.bra 4669),
  (none, Instr.alu (AluOp.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1) 5245 [Src.reg 738, Src.imm 4286578688]),
  (some (5245, true), Instr.bra 5911)
]

structure Pinned (d : KDecoded) : Prop where
  paramClamp_eq : window d 29 7 = paramClamp
  bflyAddrs_eq : window d 38 8 = bflyAddrs
  normExit_eq : window d 722 18 = normExit
  filterGate_eq : window d 740 12 = filterGate
  skipP_eq : window d 752 36 = skipP
  radixShift_eq : window d 801 1 = radixShift
  keyCode_eq : window d 844 5 = keyCode
  bucketCode_eq : window d 849 13 = bucketCode
  radixUpdate_eq : window d 2292 17 = radixUpdate
  unkeyCode_eq : window d 2309 3 = unkeyCode
  thresholdDone_eq : window d 2312 10 = thresholdDone
  minpGate_eq : window d 2346 3 = minpGate
  minpExit_eq : window d 2835 6 = minpExit
  retainedGate_eq : window d 2841 13 = retainedGate
  writeSelect_eq : window d 4725 3 = writeSelect
  weightCode_eq : window d 4729 3 = weightCode
  eosSelect_eq : window d 4733 3 = eosSelect
  maskedExit_eq : window d 5564 5 = maskedExit

theorem pinned : Pinned rounded.program := by
  constructor
  all_goals rw [windows_eq _ _ (by decide)]
  all_goals rfl

theorem rounded_clean :
    rounded.program.warned.unfused = 0 ∧ rounded.program.warned.guardedUni = 0 := ⟨rfl, rfl⟩

def countKind (p : Kind → Bool) : Nat := expectedList.countP p

private theorem countKind_eq (p : Kind → Bool) :
    countKind p =
    chunkKinds_0.countP p + chunkKinds_1.countP p + chunkKinds_2.countP p +
    chunkKinds_3.countP p + chunkKinds_4.countP p + chunkKinds_5.countP p +
    chunkKinds_6.countP p + chunkKinds_7.countP p + chunkKinds_8.countP p +
    chunkKinds_9.countP p + chunkKinds_10.countP p := by
  simp [countKind, expectedList, List.countP_append]; omega

theorem filter_counts :
    countKind (· == .sync) = 46 ∧
    countKind (· == .sharedAtom) = 64 ∧
    countKind (· == .shuffle) = 98 ∧
    countKind (· == .paramLoad) = 10 ∧
    countKind (· == .globalLoad) = 54 ∧
    countKind (· == .globalStore) = 8 ∧
    countKind (· == .approx) = 163 ∧
    countKind (· == .stop) = 0 := by
  simp only [countKind_eq]
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩

def branchTargetOk : Kind → Bool
  | .condBra pc | .uncondBra pc => decide (pc < 5569 ∨ pc = 5911)
  | _ => true

theorem filter_cfg_closed : expectedList.all branchTargetOk = true := by
  unfold expectedList
  simp only [List.all_append, Bool.and_eq_true, List.all_nil, true_and]
  repeat (first | refine ⟨?_, ?_⟩ | decide)

structure SmemLayout where
  drawScratchLo : Nat := 0
  drawScratchHi : Nat := 32
  drawCpLo      : Nat := 32
  drawCpHi      : Nat := 8228
  reductionLo   : Nat := 8228
  reductionHi   : Nat := 9252
  countsLo      : Nat := 9252
  countsHi      : Nat := 17444
  massesLo      : Nat := 17444
  massesHi      : Nat := 25636
  filterScrLo   : Nat := 25636
  filterScrHi   : Nat := 25668
  stateLo       : Nat := 25668
  stateHi       : Nat := 25684

def smemLayout : SmemLayout := {}

theorem smem_disjoint :
    let L := smemLayout
    L.drawScratchLo < L.drawScratchHi ∧ L.drawScratchHi ≤ L.drawCpLo ∧
    L.drawCpLo < L.drawCpHi ∧ L.drawCpHi ≤ L.reductionLo ∧
    L.reductionLo < L.reductionHi ∧ L.reductionHi ≤ L.countsLo ∧
    L.countsLo < L.countsHi ∧ L.countsHi ≤ L.massesLo ∧
    L.massesLo < L.massesHi ∧ L.massesHi ≤ L.filterScrLo ∧
    L.filterScrLo < L.filterScrHi ∧ L.filterScrHi ≤ L.stateLo ∧
    L.stateLo < L.stateHi ∧
    L.reductionHi - L.reductionLo = 256 * 4 ∧
    L.countsHi - L.countsLo = 2048 * 4 ∧
    L.massesHi - L.massesLo = 2048 * 4 ∧
    L.filterScrHi - L.filterScrLo = 8 * 4 ∧
    L.stateHi - L.stateLo = 4 * 4 := by decide

#print axioms rounded_clean
#print axioms filter_counts
#print axioms filter_cfg_closed
#print axioms smem_disjoint
#print axioms decoded_flow
#print axioms no_invalid
#print axioms pinned
end TS856.Filter
