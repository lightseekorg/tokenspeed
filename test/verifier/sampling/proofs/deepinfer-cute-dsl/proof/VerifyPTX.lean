import VerifyRoundedText
import Binding

namespace TS856.Verify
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

theorem windows_eq (i len : Nat) (h : i + len ≤ 6853) :
    window verifyRounded.program i len = (List.range len).map (fun j => verifyRounded.line (i + j)) := by
  unfold window; rw [verifyRounded.body]
  apply List.ext_getElem
  · simp; omega
  · intro j h1 h2; simp

def chunkKinds_0 : List Kind := [
  .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad, .paramLoad,
  .paramLoad, .paramLoad, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp,
  .globalLoad, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .globalLoad, .localOp, .globalLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .globalLoad, .unpack, .unpack, .localOp, .localOp, .globalLoad, .unpack, .unpack, .localOp, .localOp,
  .globalLoad, .unpack, .unpack, .localOp, .localOp, .globalLoad, .unpack, .unpack, .localOp, .localOp, .globalLoad, .unpack,
  .unpack, .localOp, .localOp, .globalLoad, .unpack, .unpack, .localOp, .localOp, .globalLoad, .unpack, .unpack, .localOp,
  .localOp, .globalLoad, .unpack, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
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
  .sync, .sharedStore, .sync, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .sync, .sharedStore, .sync, .sharedLoad,
  .localOp, .localOp, .localOp, .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .localOp, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp
]
private theorem flow_chunk_0 : (window verifyRounded.program 0 512).map kind = chunkKinds_0 := by
  rw [windows_eq 0 512 (by decide)]
  rfl

def chunkKinds_1 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp,
  .sync, .sharedStore, .sync, .sharedLoad, .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .shuffle, .localOp,
  .shuffle, .localOp, .shuffle, .localOp, .shuffle, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 55,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 4660, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2344, .localOp, .localOp, .localOp, .condBra 2344, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 797, .sharedStore, .sharedStore, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedStore, .sharedStore,
  .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore, .sharedStore,
  .sharedStore, .sharedStore, .sync, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp,
  .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 888, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 888, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 924, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 924, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 960, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 960, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 996, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 996, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 1032, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1032, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp
]
private theorem flow_chunk_1 : (window verifyRounded.program 512 512).map kind = chunkKinds_1 := by
  rw [windows_eq 512 512 (by decide)]
  rfl

def chunkKinds_2 : List Kind := [
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1068, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1068, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1104, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1104, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1140, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1140, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1176, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1176, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1212, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1212, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1248, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1248, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1284, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1284, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1320, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1320, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1356, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1356, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1392, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1392, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1428, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1428, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1464, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1464, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1500, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1500, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1536, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sharedAtom, .condBra 1536, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom
]
private theorem flow_chunk_2 : (window verifyRounded.program 1024 512).map kind = chunkKinds_2 := by
  rw [windows_eq 1024 512 (by decide)]
  rfl

def chunkKinds_3 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1572, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1572, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1608, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1608, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1644, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1644, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1680, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1680, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1716, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1716, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1752, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1752, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1788, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1788, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1824, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1824, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1860, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1860, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1896, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1896, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1932, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1932, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 1968, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 1968, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2004, .localOp,
  .localOp, .localOp, .localOp, .localOp, .sharedAtom, .condBra 2004, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .sharedAtom,
  .localOp, .localOp, .localOp, .condBra 829, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedLoad,
  .sharedLoad, .localOp, .localOp, .sharedLoad, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .sharedLoad, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle
]
private theorem flow_chunk_3 : (window verifyRounded.program 1536 512).map kind = chunkKinds_3 := by
  rw [windows_eq 1536 512 (by decide)]
  rfl

def chunkKinds_4 : List Kind := [
  .localOp, .localOp, .sync, .condBra 2053, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .sync, .sharedLoad, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .shuffle, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .sync, .condBra 2100, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedLoad,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .condBra 2291, .sharedLoad, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp,
  .condBra 2151, .localOp, .localOp, .localOp, .localOp, .sharedStore, .sharedStore, .localOp, .sharedLoad, .sharedLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2172, .localOp, .localOp, .localOp,
  .localOp, .localOp, .sharedStore, .sharedStore, .sharedLoad, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .condBra 2192, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedStore, .sharedStore,
  .sharedLoad, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .condBra 2212, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedStore, .sharedStore, .sharedLoad, .sharedLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2231, .localOp, .localOp, .localOp,
  .localOp, .sharedStore, .sharedStore, .sharedLoad, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .condBra 2251, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedStore, .sharedStore, .sharedLoad,
  .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2271,
  .localOp, .localOp, .localOp, .localOp, .localOp, .sharedStore, .sharedStore, .sharedLoad, .sharedLoad, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2291, .localOp, .localOp, .localOp, .localOp,
  .localOp, .sharedStore, .sharedStore, .localOp, .sync, .sharedLoad, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 808, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 2344, .localOp, .localOp, .localOp, .localOp, .condBra 2344, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2839, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .globalLoad, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .condBra 2387, .localOp, .localOp, .localOp,
  .localOp, .localOp, .uncondBra 2389, .localOp, .localOp, .localOp, .localOp, .condBra 2398, .localOp, .localOp, .localOp, .localOp,
  .localOp, .uncondBra 2400, .localOp, .localOp, .localOp, .localOp, .condBra 2409, .localOp, .localOp, .localOp, .localOp, .localOp,
  .uncondBra 2411, .localOp, .localOp, .localOp, .localOp, .condBra 2420, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2422,
  .localOp, .localOp, .localOp, .localOp, .condBra 2431, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2433, .localOp,
  .localOp, .localOp, .localOp, .condBra 2442, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2444, .localOp, .localOp,
  .localOp, .localOp, .condBra 2453, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2455, .localOp, .localOp, .localOp,
  .localOp, .condBra 2464, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2466, .localOp, .localOp, .localOp, .localOp,
  .condBra 2475, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2477, .localOp, .localOp, .localOp, .localOp, .condBra 2486,
  .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2488, .localOp, .localOp, .localOp, .localOp, .condBra 2497, .localOp,
  .localOp, .localOp, .localOp, .localOp, .uncondBra 2499, .localOp, .localOp, .localOp, .localOp, .condBra 2508, .localOp, .localOp,
  .localOp, .localOp, .localOp, .uncondBra 2510, .localOp, .localOp, .localOp, .localOp, .condBra 2519, .localOp, .localOp, .localOp,
  .localOp, .localOp, .uncondBra 2521, .localOp, .localOp, .localOp, .localOp, .condBra 2530, .localOp, .localOp, .localOp, .localOp,
  .localOp, .uncondBra 2532, .localOp, .localOp, .localOp, .localOp, .condBra 2541, .localOp, .localOp, .localOp, .localOp, .localOp,
  .uncondBra 2543, .localOp, .localOp, .localOp, .localOp, .condBra 2552, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2554,
  .localOp, .localOp, .localOp, .localOp, .condBra 2563, .localOp, .localOp, .localOp
]
private theorem flow_chunk_4 : (window verifyRounded.program 2048 512).map kind = chunkKinds_4 := by
  rw [windows_eq 2048 512 (by decide)]
  rfl

def chunkKinds_5 : List Kind := [
  .localOp, .localOp, .uncondBra 2565, .localOp, .localOp, .localOp, .localOp, .condBra 2574, .localOp, .localOp, .localOp, .localOp,
  .localOp, .uncondBra 2576, .localOp, .localOp, .localOp, .localOp, .condBra 2585, .localOp, .localOp, .localOp, .localOp, .localOp,
  .uncondBra 2587, .localOp, .localOp, .localOp, .localOp, .condBra 2596, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2598,
  .localOp, .localOp, .localOp, .localOp, .condBra 2607, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2609, .localOp,
  .localOp, .localOp, .localOp, .condBra 2618, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2620, .localOp, .localOp,
  .localOp, .localOp, .condBra 2629, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2631, .localOp, .localOp, .localOp,
  .localOp, .condBra 2640, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2642, .localOp, .localOp, .localOp, .localOp,
  .condBra 2651, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2653, .localOp, .localOp, .localOp, .localOp, .condBra 2662,
  .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2664, .localOp, .localOp, .localOp, .localOp, .condBra 2673, .localOp,
  .localOp, .localOp, .localOp, .localOp, .uncondBra 2675, .localOp, .localOp, .localOp, .localOp, .condBra 2684, .localOp, .localOp,
  .localOp, .localOp, .localOp, .uncondBra 2686, .localOp, .localOp, .localOp, .localOp, .condBra 2695, .localOp, .localOp, .localOp,
  .localOp, .localOp, .uncondBra 2697, .localOp, .localOp, .localOp, .localOp, .condBra 2706, .localOp, .localOp, .localOp, .localOp,
  .localOp, .uncondBra 2708, .localOp, .localOp, .localOp, .localOp, .condBra 2717, .localOp, .localOp, .localOp, .localOp, .localOp,
  .uncondBra 2719, .localOp, .localOp, .localOp, .localOp, .condBra 2728, .localOp, .localOp, .localOp, .localOp, .localOp, .uncondBra 2730,
  .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 2355, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .localOp,
  .localOp, .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .sync, .sharedStore,
  .sync, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedStore, .sync, .sharedLoad,
  .localOp, .localOp, .localOp, .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .localOp, .localOp, .localOp,
  .sync, .sharedStore, .sync, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 4660, .sync, .localOp,
  .condBra 2850, .sharedStore, .localOp, .condBra 3399, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp,
  .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .condBra 2898,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .condBra 2914, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 2930, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 2946,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .condBra 2962, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 2978, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 2994,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .condBra 3010, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3026, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3042,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .condBra 3058, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3074, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp
]
private theorem flow_chunk_5 : (window verifyRounded.program 2560 512).map kind = chunkKinds_5 := by
  rw [windows_eq 2560 512 (by decide)]
  rfl

def chunkKinds_6 : List Kind := [
  .approx, .localOp, .localOp, .condBra 3090, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3106, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3122,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .condBra 3138, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3154, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3170,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .condBra 3186, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3202, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3218,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .condBra 3234, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3250, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3266,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .condBra 3282, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3298, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3314,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .condBra 3330, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3346, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3362,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .condBra 3378, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .condBra 3394, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp,
  .localOp, .condBra 4607, .uncondBra 2859, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .globalLoad, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .sync, .condBra 3483, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedLoad,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .condBra 3519, .localOp,
  .condBra 3518, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp,
  .condBra 3546, .localOp, .condBra 3545, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .condBra 3573, .localOp, .condBra 3572, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp
]
private theorem flow_chunk_6 : (window verifyRounded.program 3072 512).map kind = chunkKinds_6 := by
  rw [windows_eq 3072 512 (by decide)]
  rfl

def chunkKinds_7 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3600, .localOp,
  .condBra 3599, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp,
  .localOp, .condBra 3627, .localOp, .condBra 3626, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .condBra 3654, .localOp, .condBra 3653, .localOp, .sharedStore, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3681, .localOp, .condBra 3680, .localOp, .sharedStore,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3708, .localOp,
  .condBra 3707, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .sync, .condBra 3775, .sharedStore, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedLoad, .shuffle, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle,
  .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .condBra 3811, .localOp, .condBra 3810, .sharedStore, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3838, .localOp, .condBra 3837, .localOp,
  .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3865,
  .localOp, .condBra 3864, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp,
  .localOp, .localOp, .condBra 3892, .localOp, .condBra 3891, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3919, .localOp, .condBra 3918, .localOp, .sharedStore, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3946, .localOp, .condBra 3945, .localOp,
  .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 3973,
  .localOp, .condBra 3972, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp,
  .localOp, .localOp, .condBra 4000, .localOp, .condBra 3999, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .sync, .condBra 4067, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedLoad,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .shuffle, .localOp, .localOp
]
private theorem flow_chunk_7 : (window verifyRounded.program 3584 512).map kind = chunkKinds_7 := by
  rw [windows_eq 3584 512 (by decide)]
  rfl

def chunkKinds_8 : List Kind := [
  .localOp, .localOp, .condBra 4103, .localOp, .condBra 4102, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .condBra 4130, .localOp, .condBra 4129, .localOp, .sharedStore, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4157, .localOp, .condBra 4156, .localOp, .sharedStore,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4184, .localOp,
  .condBra 4183, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp,
  .localOp, .condBra 4211, .localOp, .condBra 4210, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .condBra 4238, .localOp, .condBra 4237, .localOp, .sharedStore, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4265, .localOp, .condBra 4264, .localOp, .sharedStore,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4292, .localOp,
  .condBra 4291, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .sync, .condBra 4359, .sharedStore, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedLoad, .shuffle, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle,
  .localOp, .shuffle, .localOp, .localOp, .localOp, .localOp, .condBra 4395, .localOp, .condBra 4394, .sharedStore, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4422, .localOp, .condBra 4421, .localOp,
  .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4449,
  .localOp, .condBra 4448, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp,
  .localOp, .localOp, .condBra 4476, .localOp, .condBra 4475, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4503, .localOp, .condBra 4502, .localOp, .sharedStore, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4530, .localOp, .condBra 4529, .localOp,
  .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .condBra 4557,
  .localOp, .condBra 4556, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp,
  .localOp, .localOp, .condBra 4584, .localOp, .condBra 4583, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 3405, .sync
]
private theorem flow_chunk_8 : (window verifyRounded.program 4096 512).map kind = chunkKinds_8 := by
  rw [windows_eq 4096 512 (by decide)]
  rfl

def chunkKinds_9 : List Kind := [
  .sharedStore, .sync, .sharedLoad, .localOp, .sync, .sharedStore, .sync, .sharedLoad, .localOp, .sync, .sharedStore, .sync,
  .sharedLoad, .localOp, .shuffle, .localOp, .shuffle, .localOp, .shuffle, .localOp, .shuffle, .localOp, .shuffle, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .globalLoad, .localOp,
  .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .globalLoad, .localOp,
  .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .globalLoad, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp,
  .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .globalStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .unpack,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx,
  .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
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
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp
]
private theorem flow_chunk_9 : (window verifyRounded.program 4608 512).map kind = chunkKinds_9 := by
  rw [windows_eq 4608 512 (by decide)]
  rfl

def chunkKinds_10 : List Kind := [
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
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalStore, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .approx, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .globalStore, .localOp, .localOp,
  .condBra 4666, .localOp, .localOp, .condBra 6829, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .sync, .localOp, .condBra 5600, .sharedStore,
  .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .localOp, .localOp, .localOp, .sharedLoad, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .localOp, .shuffle
]
private theorem flow_chunk_10 : (window verifyRounded.program 5120 512).map kind = chunkKinds_10 := by
  rw [windows_eq 5120 512 (by decide)]
  rfl

def chunkKinds_11 : List Kind := [
  .localOp, .condBra 5635, .sharedStore, .localOp, .localOp, .sharedStore, .localOp, .localOp, .sharedStore, .localOp, .localOp, .localOp,
  .localOp, .sharedStore, .sharedStore, .sync, .localOp, .localOp, .condBra 6829, .localOp, .condBra 5909, .localOp, .localOp, .localOp,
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
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .condBra 5681, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .localOp,
  .localOp, .condBra 5795, .localOp, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 5829, .localOp,
  .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .sync, .condBra 5853, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync,
  .sharedLoad, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .condBra 5883, .sharedStore, .sync,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 5886, .localOp, .localOp, .localOp,
  .uncondBra 6829, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad,
  .localOp, .localOp, .globalLoad, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp, .localOp, .globalLoad, .localOp,
  .localOp, .globalLoad, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .unpack, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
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
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp
]
private theorem flow_chunk_11 : (window verifyRounded.program 5632 512).map kind = chunkKinds_11 := by
  rw [windows_eq 5632 512 (by decide)]
  rfl

def chunkKinds_12 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 5923, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .sync, .condBra 6181,
  .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedLoad, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .condBra 6211, .sharedStore, .localOp, .localOp, .localOp, .sharedStore, .localOp,
  .localOp, .localOp, .localOp, .sharedStore, .localOp, .sharedStore, .sync, .localOp, .localOp, .globalLoad, .localOp, .localOp,
  .localOp, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 6382, .localOp,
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
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 6266,
  .localOp, .localOp, .localOp, .condBra 6381, .localOp, .localOp, .localOp, .localOp, .uncondBra 6382, .localOp, .localOp, .localOp,
  .condBra 6828, .localOp, .localOp, .condBra 6828, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedLoad, .localOp, .sharedLoad,
  .localOp, .localOp, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 6393, .sync, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .condBra 6428, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .sync, .condBra 6452, .sharedStore, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .sync, .sharedLoad, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .condBra 6482, .sharedStore, .localOp, .sync, .localOp, .condBra 6492, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .sync, .condBra 6516, .sharedStore,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync, .sharedLoad, .shuffle, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp,
  .shuffle, .localOp, .localOp, .shuffle, .condBra 6546, .sharedStore, .sync, .localOp, .condBra 6560, .localOp, .localOp, .sharedLoad,
  .sharedLoad, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .sharedStore, .sync, .localOp, .localOp, .sharedLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 6584, .localOp,
  .localOp, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .uncondBra 6591, .localOp, .localOp, .sharedLoad, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 6569, .localOp, .localOp, .condBra 6618, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedLoad,
  .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 6599, .localOp, .condBra 6826, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .condBra 6839, .localOp, .localOp, .localOp, .sharedLoad, .localOp, .localOp, .localOp,
  .localOp, .uncondBra 6846, .localOp, .localOp, .localOp, .condBra 6662, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedLoad
]
private theorem flow_chunk_12 : (window verifyRounded.program 6144 512).map kind = chunkKinds_12 := by
  rw [windows_eq 6144 512 (by decide)]
  rfl

def chunkKinds_13 : List Kind := [
  .localOp, .localOp, .localOp, .localOp, .localOp, .condBra 6643, .localOp, .localOp, .localOp, .condBra 6672, .localOp, .localOp,
  .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .sync, .condBra 6696, .sharedStore, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sync,
  .sharedLoad, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp,
  .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .condBra 6726, .sharedStore, .localOp, .sync,
  .localOp, .condBra 6736, .localOp, .localOp, .globalLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .sync, .condBra 6760, .sharedStore, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .sync, .sharedLoad, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle,
  .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle, .localOp, .localOp, .shuffle,
  .condBra 6790, .sharedStore, .localOp, .sync, .condBra 6804, .localOp, .localOp, .sharedLoad, .sharedLoad, .localOp, .sharedLoad, .localOp,
  .localOp, .localOp, .localOp, .sharedStore, .sync, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .localOp,
  .localOp, .condBra 6807, .localOp, .localOp, .localOp, .localOp, .condBra 6838, .localOp, .localOp, .localOp, .globalStore, .localOp,
  .localOp, .globalStore, .stop, .localOp, .localOp, .sharedLoad, .localOp, .localOp, .localOp, .localOp, .localOp, .localOp,
  .localOp, .localOp, .condBra 6623, .uncondBra 6638, .stop
]
private theorem flow_chunk_13 : (window verifyRounded.program 6656 197).map kind = chunkKinds_13 := by
  rw [windows_eq 6656 197 (by decide)]
  rfl

def expectedList : List Kind := (((((((((((((([] ++ chunkKinds_0) ++ chunkKinds_1) ++ chunkKinds_2) ++ chunkKinds_3) ++ chunkKinds_4) ++ chunkKinds_5) ++ chunkKinds_6) ++ chunkKinds_7) ++ chunkKinds_8) ++ chunkKinds_9) ++ chunkKinds_10) ++ chunkKinds_11) ++ chunkKinds_12) ++ chunkKinds_13)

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

theorem decoded_flow : (window verifyRounded.program 0 6853).map kind = expectedList := by
  have hlen : verifyRounded.program.body.length = 6853 := by rw [verifyRounded.body]; simp
  have hstep : ∀ (a m n : Nat) (xs ys : List Kind), a + m ≤ 6853 →
      (window verifyRounded.program a m).map kind = xs →
      (window verifyRounded.program (a + m) n).map kind = ys →
      (window verifyRounded.program a (m + n)).map kind = xs ++ ys := by
    intro a m n xs ys hle hm hn
    rw [window_append _ a m n (by omega), List.map_append, hm, hn]
  have h0 : (window verifyRounded.program 0 0).map kind = [] := rfl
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
  have h11 := hstep 0 5120 512 _ _ (by decide) h10 flow_chunk_10
  have h12 := hstep 0 5632 512 _ _ (by decide) h11 flow_chunk_11
  have h13 := hstep 0 6144 512 _ _ (by decide) h12 flow_chunk_12
  have h14 := hstep 0 6656 197 _ _ (by decide) h13 flow_chunk_13
  exact h14

theorem expectedList_length : expectedList.length = 6853 := by
  have h := congrArg List.length decoded_flow
  rw [windows_eq 0 6853 (by decide)] at h
  simpa using h.symm

theorem all_valid_kinds : expectedList.all (fun k => decide (k ≠ .invalid)) = true := by
  unfold expectedList
  simp only [List.all_append, Bool.and_eq_true, List.all_nil, true_and]
  repeat (first | refine ⟨?_, ?_⟩ | decide)

theorem no_invalid (pc : Nat) (hpc : pc < 6853) : kind (verifyRounded.line pc) ≠ .invalid := by
  have h := congrArg (fun l => l[pc]?) decoded_flow
  rw [windows_eq 0 6853 (by decide)] at h
  simp only [List.getElem?_map, List.getElem?_range hpc, Option.map_some, Nat.zero_add] at h
  have hmem : expectedList[pc]? = some (kind (verifyRounded.line pc)) := h.symm
  have hin : kind (verifyRounded.line pc) ∈ expectedList := List.mem_of_getElem? hmem
  exact of_decide_eq_true ((List.all_eq_true.mp all_valid_kinds) _ hin)

def verifyGate : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 5338 [Src.reg 5327, Src.imm 0]),
  (none, Instr.alu (AluOp.mov) 15 [Src.imm 4294967295]),
  (some (5338, true), Instr.bra 6829),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 16 false) 5339 [Src.reg 29, Src.imm 0]),
  (some (5339, true), Instr.bra 5909)
]

def draftWeight : List TS856.Op := [
  (none, Instr.alu (AluOp.fsetp { lt := true, eq := true, gt := false, un := false } Float.f32 false 1) 5651 [Src.reg 5604, Src.imm 0]),
  (none, Instr.alu (AluOp.selp) 5652 [Src.imm 0, Src.reg 5604, Src.reg 5651]),
  (none, Instr.alu (AluOp.flt (Float.Arith.mul) Float.f32 1 (Float.Mode.rn) false false) 5653 [Src.reg 5652, Src.imm 1325400064]),
  (none, Instr.alu (AluOp.fint 32 32 false Float.f32 (Float.Mode.rz) false) 5654 [Src.reg 5653]),
  (none, Instr.alu (AluOp.min 32 false) 5655 [Src.reg 5654, Src.imm 2147483647])
]

def draftCdfPack : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 5850 [Src.reg 5264, Src.imm 31]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5851 [Src.reg 5264, Src.imm 15]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5852 [Src.reg 5264, Src.imm 7]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5853 [Src.reg 5264, Src.imm 3]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5854 [Src.reg 5264, Src.imm 1]),
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 5855 [Src.reg 5264, Src.imm 0]),
  (none, Instr.alu (AluOp.add 32) 5856 [Src.reg 5812, Src.reg 5806]),
  (none, Instr.alu (AluOp.add 32) 5857 [Src.reg 5856, Src.reg 5818]),
  (none, Instr.alu (AluOp.add 32) 5858 [Src.reg 5857, Src.reg 5824]),
  (none, Instr.alu (AluOp.add 32) 5859 [Src.reg 5858, Src.reg 5830]),
  (none, Instr.alu (AluOp.add 32) 5860 [Src.reg 5859, Src.reg 5836]),
  (none, Instr.alu (AluOp.add 32) 5861 [Src.reg 5860, Src.reg 5842]),
  (none, Instr.alu (AluOp.add 32) 5862 [Src.reg 5861, Src.reg 5848])
]

def draftUpA : List TS856.Op := [
  (none, Instr.shfl (ShflMode.up) 5863 5864 (Src.reg 5862) (Src.imm 1) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5865 [Src.imm 0, Src.reg 5863, Src.reg 5855]),
  (none, Instr.alu (AluOp.add 32) 5866 [Src.reg 5865, Src.reg 5862]),
  (none, Instr.shfl (ShflMode.up) 5867 5868 (Src.reg 5866) (Src.imm 2) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5869 [Src.reg 5867, Src.imm 0, Src.reg 5854]),
  (none, Instr.alu (AluOp.add 32) 5870 [Src.reg 5866, Src.reg 5869]),
  (none, Instr.shfl (ShflMode.up) 5871 5872 (Src.reg 5870) (Src.imm 4) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5873 [Src.reg 5871, Src.imm 0, Src.reg 5853]),
  (none, Instr.alu (AluOp.add 32) 5874 [Src.reg 5870, Src.reg 5873]),
  (none, Instr.shfl (ShflMode.up) 5875 5876 (Src.reg 5874) (Src.imm 8) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5877 [Src.reg 5875, Src.imm 0, Src.reg 5852]),
  (none, Instr.alu (AluOp.add 32) 5878 [Src.reg 5874, Src.reg 5877]),
  (none, Instr.shfl (ShflMode.up) 5879 5880 (Src.reg 5878) (Src.imm 16) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5881 [Src.reg 5879, Src.imm 0, Src.reg 5851]),
  (none, Instr.alu (AluOp.add 32) 5882 [Src.reg 5878, Src.reg 5881])
]

def draftSendA : List TS856.Op := [
  (none, Instr.bar (Src.imm 0) (Src.imm 0) (BarForm.sync)),
  (some (5850, true), Instr.bra 6181),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 759 32 0) [Src.reg 5882])
]

def draftPredB : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 5883 [Src.reg 20, Src.imm 0]),
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 5884 [Src.reg 757, Src.imm 0]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5885 [Src.reg 5264, Src.imm 15]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5886 [Src.reg 5264, Src.imm 7]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5887 [Src.reg 5264, Src.imm 3]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5888 [Src.reg 5264, Src.imm 1]),
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 5889 [Src.reg 5264, Src.imm 0])
]

def draftExchA : List TS856.Op := [
  (none, Instr.bar (Src.imm 0) (Src.imm 0) (BarForm.sync)),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [5890] (Src.disp 5298 32 0))
]

def draftUpB : List TS856.Op := [
  (none, Instr.shfl (ShflMode.up) 5891 5892 (Src.reg 5890) (Src.imm 1) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5893 [Src.imm 0, Src.reg 5891, Src.reg 5889]),
  (none, Instr.alu (AluOp.add 32) 5894 [Src.reg 5893, Src.reg 5890]),
  (none, Instr.shfl (ShflMode.up) 5895 5896 (Src.reg 5894) (Src.imm 2) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5897 [Src.reg 5895, Src.imm 0, Src.reg 5888]),
  (none, Instr.alu (AluOp.add 32) 5898 [Src.reg 5894, Src.reg 5897]),
  (none, Instr.shfl (ShflMode.up) 5899 5900 (Src.reg 5898) (Src.imm 4) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5901 [Src.reg 5899, Src.imm 0, Src.reg 5887]),
  (none, Instr.alu (AluOp.add 32) 5902 [Src.reg 5898, Src.reg 5901]),
  (none, Instr.shfl (ShflMode.up) 5903 5904 (Src.reg 5902) (Src.imm 8) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5905 [Src.reg 5903, Src.imm 0, Src.reg 5886]),
  (none, Instr.alu (AluOp.add 32) 5906 [Src.reg 5902, Src.reg 5905]),
  (none, Instr.shfl (ShflMode.up) 5907 5908 (Src.reg 5906) (Src.imm 16) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5909 [Src.reg 5907, Src.imm 0, Src.reg 5885]),
  (none, Instr.alu (AluOp.add 32) 5910 [Src.reg 5906, Src.reg 5909])
]

def draftSumA : List TS856.Op := [
  (none, Instr.shfl (ShflMode.idx) 5911 5912 (Src.reg 5910) (Src.reg 5321) (Src.imm 31) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5913 [Src.imm 0, Src.reg 5911, Src.reg 5884]),
  (none, Instr.alu (AluOp.add 32) 5914 [Src.reg 5913, Src.reg 5882]),
  (none, Instr.shfl (ShflMode.idx) 5915 5916 (Src.reg 5910) (Src.imm 7) (Src.imm 31) (Src.imm 4294967295))
]

def draftLead : List TS856.Op := [
  (some (5883, true), Instr.bra 6211),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 17 32 8228) [Src.imm 0])
]

def draftOutA : List TS856.Op := [
  (none, Instr.alu (AluOp.sub 32) 5917 [Src.reg 5914, Src.reg 5862]),
  (none, Instr.alu (AluOp.add 32) 5918 [Src.reg 5917, Src.reg 5806]),
  (none, Instr.alu (AluOp.add 32) 5919 [Src.reg 5918, Src.reg 5812]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 756 32 8232) [Src.reg 5918, Src.reg 5919]),
  (none, Instr.alu (AluOp.add 32) 5920 [Src.reg 5919, Src.reg 5818]),
  (none, Instr.alu (AluOp.add 32) 5921 [Src.reg 5920, Src.reg 5824]),
  (none, Instr.alu (AluOp.add 32) 5922 [Src.reg 5921, Src.reg 5830]),
  (none, Instr.alu (AluOp.add 32) 5923 [Src.reg 5922, Src.reg 5836]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 756 32 8240) [Src.reg 5920, Src.reg 5921, Src.reg 5922, Src.reg 5923]),
  (none, Instr.alu (AluOp.add 32) 5924 [Src.reg 5923, Src.reg 5842]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 756 32 8256) [Src.reg 5924, Src.reg 5914]),
  (none, Instr.bar (Src.imm 0) (Src.imm 0) (BarForm.sync))
]

def pxQxCompute : List TS856.Op := [
  (none, Instr.alu (AluOp.flt (Float.Arith.mul) Float.f32 1 (Float.Mode.rn) false false) 5928 [Src.reg 5927, Src.imm 1325400064]),
  (none, Instr.alu (AluOp.fint 32 32 false Float.f32 (Float.Mode.rz) false) 5929 [Src.reg 5928]),
  (none, Instr.alu (AluOp.min 32 false) 5930 [Src.reg 5929, Src.imm 2147483647]),
  (none, Instr.alu (AluOp.mulWide 32 false) 5931 [Src.reg 5930, Src.reg 5915]),
  (none, Instr.alu (AluOp.add 64) 5932 [Src.reg 5588, Src.reg 5925]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.global)) 4 [5933] (Src.disp 5932 64 0)),
  (none, Instr.alu (AluOp.flt (Float.Arith.mul) Float.f32 1 (Float.Mode.rn) false false) 5934 [Src.reg 5933, Src.imm 1325400064]),
  (none, Instr.alu (AluOp.fint 32 32 false Float.f32 (Float.Mode.rz) false) 5935 [Src.reg 5934]),
  (none, Instr.alu (AluOp.min 32 false) 5936 [Src.reg 5935, Src.imm 2147483647]),
  (none, Instr.alu (AluOp.mulWide 32 false) 5937 [Src.reg 5936, Src.reg 5327]),
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 5938 [Src.reg 5935, Src.imm 0]),
  (none, Instr.alu (AluOp.mov) 5939 [Src.imm 18446744073709551615]),
  (some (5938, true), Instr.bra 6382)
]

def philoxWideSetup : List TS856.Op := [
  (none, Instr.alu (AluOp.madLo 64) 5940 [Src.reg 27, Src.imm 3, Src.imm 2]),
  (none, Instr.alu (AluOp.rem 64 false) 5941 [Src.imm 18446744073709551615, Src.reg 5937]),
  (none, Instr.alu (AluOp.not 64) 5942 [Src.reg 5941]),
  (none, Instr.alu (AluOp.shr 64 false) 5943 [Src.reg 25, Src.imm 32]),
  (none, Instr.alu (AluOp.and 64) 5944 [Src.reg 5940, Src.imm 4294967295])
]

def philoxWideRem : List TS856.Op := [
  (none, Instr.alu (AluOp.or 64) 6071 [Src.reg 6069, Src.reg 5937]),
  (none, Instr.alu (AluOp.and 64) 6072 [Src.reg 6071, Src.imm 18446744069414584320]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 64 false) 6073 [Src.reg 6072, Src.imm 0]),
  (some (6073, true), Instr.bra 6381),
  (none, Instr.alu (AluOp.cvt 32 64 false) 6074 [Src.reg 5937]),
  (none, Instr.alu (AluOp.cvt 32 64 false) 6075 [Src.reg 6069]),
  (none, Instr.alu (AluOp.rem 32 false) 6076 [Src.reg 6075, Src.reg 6074]),
  (none, Instr.alu (AluOp.cvt 64 32 false) 5939 [Src.reg 6076]),
  (none, Instr.bra 6382),
  (none, Instr.alu (AluOp.rem 64 false) 5939 [Src.reg 6069, Src.reg 5937])
]

def acceptReject : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.lt) 64 true) 6077 [Src.reg 5939, Src.imm 0]),
  (none, Instr.alu (AluOp.mov) 15 [Src.imm 4294967295]),
  (some (6077, true), Instr.bra 6828),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 64 false) 6078 [Src.reg 5939, Src.reg 5931]),
  (none, Instr.alu (AluOp.mov) 15 [Src.reg 5591]),
  (some (6078, true), Instr.bra 6828)
]

def outerHeightInit : List TS856.Op := [
  (none, Instr.alu (AluOp.add 32) 6079 [Src.reg 46, Src.reg 17]),
  (none, Instr.alu (AluOp.add 32) 6080 [Src.reg 6079, Src.imm 16424]),
  (none, Instr.alu (AluOp.shl 32) 6081 [Src.reg 20, Src.imm 2]),
  (none, Instr.alu (AluOp.add 32) 6082 [Src.reg 17, Src.reg 6081]),
  (none, Instr.alu (AluOp.mov) 6083 [Src.reg 20])
]

def outerHeightLoop : List TS856.Op := [
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [6084] (Src.disp 6082 32 32)),
  (none, Instr.alu (AluOp.mulWide 32 false) 6085 [Src.reg 6084, Src.reg 5915]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [6086] (Src.disp 6082 32 8228)),
  (none, Instr.alu (AluOp.mulWide 32 false) 6087 [Src.reg 6086, Src.reg 5327]),
  (none, Instr.alu (AluOp.sub 64) 6088 [Src.reg 6085, Src.reg 6087]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 8 (Src.disp 6080 32 0) [Src.reg 6088]),
  (none, Instr.alu (AluOp.add 32) 6089 [Src.reg 6083, Src.imm 256]),
  (none, Instr.alu (AluOp.add 32) 6080 [Src.reg 6080, Src.imm 2048]),
  (none, Instr.alu (AluOp.add 32) 6082 [Src.reg 6082, Src.imm 1024]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 false) 6090 [Src.reg 6083, Src.imm 1793]),
  (none, Instr.alu (AluOp.mov) 6083 [Src.reg 6089]),
  (some (6090, true), Instr.bra 6393)
]

def groupSlotDiv : List TS856.Op := [
  (none, Instr.alu (AluOp.shr 32 true) 6091 [Src.reg 5591, Src.imm 31]),
  (none, Instr.alu (AluOp.shr 32 false) 6092 [Src.reg 6091, Src.imm 21]),
  (none, Instr.alu (AluOp.add 32) 6093 [Src.reg 5591, Src.reg 6092]),
  (none, Instr.alu (AluOp.and 32) 6094 [Src.reg 6093, Src.imm 4294965248]),
  (none, Instr.alu (AluOp.sub 32) 6095 [Src.reg 5591, Src.reg 6094]),
  (none, Instr.alu (AluOp.shr 32 true) 6096 [Src.reg 6093, Src.imm 11]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 6097 [Src.reg 5591, Src.reg 6094]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 6098 [Src.reg 5591, Src.imm 0]),
  (none, Instr.alu (AluOp.and 1) 6099 [Src.reg 6098, Src.reg 6097]),
  (none, Instr.alu (AluOp.selp) 6100 [Src.imm 4294967295, Src.imm 0, Src.reg 6099])
]

def innerHeight1 : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 6238 [Src.reg 20, Src.imm 128]),
  (some (6238, true), Instr.bra 6560),
  (none, Instr.alu (AluOp.shl 32) 6239 [Src.reg 6095, Src.imm 3]),
  (none, Instr.alu (AluOp.add 32) 6240 [Src.reg 17, Src.reg 6239]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 8 [6241] (Src.disp 6240 32 16424)),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [6242] (Src.disp 48 32 32)),
  (none, Instr.alu (AluOp.mulWide 32 false) 6243 [Src.reg 6242, Src.reg 5915]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [6244] (Src.disp 48 32 8228)),
  (none, Instr.alu (AluOp.mulWide 32 false) 6245 [Src.reg 6244, Src.reg 5327]),
  (none, Instr.alu (AluOp.add 64) 6246 [Src.reg 6243, Src.reg 6241]),
  (none, Instr.alu (AluOp.sub 64) 6247 [Src.reg 6246, Src.reg 6245]),
  (none, Instr.alu (AluOp.add 32) 6248 [Src.reg 48, Src.reg 6081]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 8 (Src.disp 6248 32 32816) [Src.reg 6247])
]

def ticketInit : List TS856.Op := [
  (none, Instr.alu (AluOp.shl 32) 6249 [Src.reg 6101, Src.imm 3]),
  (none, Instr.alu (AluOp.add 32) 6250 [Src.reg 17, Src.reg 6249]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 8 [6251] (Src.disp 6250 32 32824)),
  (none, Instr.alu (AluOp.sub 64) 6252 [Src.reg 5939, Src.reg 5931]),
  (none, Instr.alu (AluOp.add 64) 6253 [Src.reg 6251, Src.reg 6252]),
  (none, Instr.alu (AluOp.mov) 6254 [Src.imm 4294967295]),
  (none, Instr.alu (AluOp.mov) 6255 [Src.imm 0]),
  (none, Instr.alu (AluOp.mov) 6256 [Src.imm 1])
]

def innerClimbBody : List TS856.Op := [
  (none, Instr.alu (AluOp.shl 32) 6257 [Src.reg 6256, Src.imm 1]),
  (none, Instr.alu (AluOp.neg 32) 6258 [Src.reg 6257]),
  (none, Instr.alu (AluOp.and 32) 6259 [Src.reg 6101, Src.reg 6258]),
  (none, Instr.alu (AluOp.and 32) 6260 [Src.reg 6256, Src.reg 6101]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 6261 [Src.reg 6260, Src.imm 0]),
  (some (6261, true), Instr.bra 6584),
  (none, Instr.alu (AluOp.add 32) 6262 [Src.reg 6259, Src.reg 6257]),
  (none, Instr.alu (AluOp.shl 32) 6263 [Src.reg 6262, Src.imm 3]),
  (none, Instr.alu (AluOp.add 32) 6264 [Src.reg 17, Src.reg 6263]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 8 [6265] (Src.disp 6264 32 32816)),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 64 true) 6266 [Src.reg 6265, Src.reg 6253]),
  (none, Instr.alu (AluOp.sub 32) 6267 [Src.reg 6262, Src.reg 6256]),
  (none, Instr.alu (AluOp.selp) 6254 [Src.reg 6267, Src.reg 6254, Src.reg 6266]),
  (none, Instr.alu (AluOp.selp) 6255 [Src.reg 6262, Src.reg 6255, Src.reg 6266]),
  (none, Instr.bra 6591),
  (none, Instr.alu (AluOp.shl 32) 6268 [Src.reg 6259, Src.imm 3]),
  (none, Instr.alu (AluOp.add 32) 6269 [Src.reg 17, Src.reg 6268]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 8 [6270] (Src.disp 6269 32 32816)),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 64 true) 6271 [Src.reg 6270, Src.reg 6253]),
  (none, Instr.alu (AluOp.selp) 6254 [Src.reg 6254, Src.reg 6259, Src.reg 6271]),
  (none, Instr.alu (AluOp.add 32) 6272 [Src.reg 6259, Src.reg 6256]),
  (none, Instr.alu (AluOp.selp) 6255 [Src.reg 6255, Src.reg 6272, Src.reg 6271]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 6273 [Src.reg 6257, Src.imm 128]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 6274 [Src.reg 6254, Src.imm 0]),
  (none, Instr.alu (AluOp.and 1) 6275 [Src.reg 6274, Src.reg 6273]),
  (none, Instr.alu (AluOp.mov) 6256 [Src.reg 6257]),
  (some (6275, true), Instr.bra 6569)
]

def innerClimbExit : List TS856.Op := [
  (none, Instr.alu (AluOp.sub 32) 6276 [Src.reg 6255, Src.reg 6254]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 6277 [Src.reg 6276, Src.imm 2]),
  (some (6277, true), Instr.bra 6618)
]

def innerBisect1 : List TS856.Op := [
  (none, Instr.alu (AluOp.add 32) 6278 [Src.reg 6254, Src.reg 6255]),
  (none, Instr.alu (AluOp.shr 32 false) 6279 [Src.reg 6278, Src.imm 31]),
  (none, Instr.alu (AluOp.add 32) 6280 [Src.reg 6278, Src.reg 6279]),
  (none, Instr.alu (AluOp.shr 32 true) 6281 [Src.reg 6280, Src.imm 1]),
  (none, Instr.alu (AluOp.and 32) 6282 [Src.reg 6280, Src.imm 4294967294]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 6283 [Src.reg 6278, Src.reg 6282]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 6284 [Src.reg 6278, Src.imm 0]),
  (none, Instr.alu (AluOp.and 1) 6285 [Src.reg 6284, Src.reg 6283]),
  (none, Instr.alu (AluOp.selp) 6286 [Src.imm 4294967295, Src.imm 0, Src.reg 6285]),
  (none, Instr.alu (AluOp.add 32) 6287 [Src.reg 6281, Src.reg 6286]),
  (none, Instr.alu (AluOp.shl 32) 6288 [Src.reg 6287, Src.imm 3]),
  (none, Instr.alu (AluOp.add 32) 6289 [Src.reg 17, Src.reg 6288]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 8 [6290] (Src.disp 6289 32 32816)),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 64 true) 6291 [Src.reg 6290, Src.reg 6253]),
  (none, Instr.alu (AluOp.selp) 6255 [Src.reg 6287, Src.reg 6255, Src.reg 6291]),
  (none, Instr.alu (AluOp.selp) 6254 [Src.reg 6254, Src.reg 6287, Src.reg 6291]),
  (none, Instr.alu (AluOp.sub 32) 6292 [Src.reg 6255, Src.reg 6254]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 true) 6293 [Src.reg 6292, Src.imm 1]),
  (some (6293, true), Instr.bra 6599)
]

def innerTargetGate : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 true) 6294 [Src.reg 6254, Src.imm 4294967295]),
  (some (6294, true), Instr.bra 6826)
]

def outerClimbInit : List TS856.Op := [
  (none, Instr.alu (AluOp.mov) 6295 [Src.imm 4294967295]),
  (none, Instr.alu (AluOp.mov) 6296 [Src.imm 0]),
  (none, Instr.alu (AluOp.mov) 6297 [Src.imm 1])
]

def outerClimbHead : List TS856.Op := [
  (none, Instr.alu (AluOp.shl 32) 6298 [Src.reg 6297, Src.imm 1]),
  (none, Instr.alu (AluOp.neg 32) 6299 [Src.reg 6298]),
  (none, Instr.alu (AluOp.and 32) 6300 [Src.reg 6095, Src.reg 6299]),
  (none, Instr.alu (AluOp.and 32) 6301 [Src.reg 6297, Src.reg 6095]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 6302 [Src.reg 6301, Src.imm 0]),
  (some (6302, true), Instr.bra 6839),
  (none, Instr.alu (AluOp.add 32) 6303 [Src.reg 6300, Src.reg 6298]),
  (none, Instr.alu (AluOp.shl 32) 6304 [Src.reg 6303, Src.imm 3]),
  (none, Instr.alu (AluOp.add 32) 6305 [Src.reg 17, Src.reg 6304]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 8 [6306] (Src.disp 6305 32 16424)),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 64 true) 6307 [Src.reg 6306, Src.reg 6253]),
  (none, Instr.alu (AluOp.sub 32) 6308 [Src.reg 6303, Src.reg 6297]),
  (none, Instr.alu (AluOp.selp) 6295 [Src.reg 6308, Src.reg 6295, Src.reg 6307]),
  (none, Instr.alu (AluOp.selp) 6296 [Src.reg 6303, Src.reg 6296, Src.reg 6307]),
  (none, Instr.bra 6846)
]

def outerClimbRight : List TS856.Op := [
  (none, Instr.alu (AluOp.shl 32) 6497 [Src.reg 6300, Src.imm 3]),
  (none, Instr.alu (AluOp.add 32) 6498 [Src.reg 17, Src.reg 6497]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 8 [6499] (Src.disp 6498 32 16424)),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 64 true) 6500 [Src.reg 6499, Src.reg 6253]),
  (none, Instr.alu (AluOp.selp) 6295 [Src.reg 6295, Src.reg 6300, Src.reg 6500]),
  (none, Instr.alu (AluOp.add 32) 6501 [Src.reg 6300, Src.reg 6297]),
  (none, Instr.alu (AluOp.selp) 6296 [Src.reg 6296, Src.reg 6501, Src.reg 6500]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 6502 [Src.reg 6298, Src.imm 2048]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 6503 [Src.reg 6295, Src.imm 0]),
  (none, Instr.alu (AluOp.and 1) 6504 [Src.reg 6503, Src.reg 6502]),
  (none, Instr.alu (AluOp.mov) 6297 [Src.reg 6298]),
  (some (6504, true), Instr.bra 6623),
  (none, Instr.bra 6638)
]

def outerBisectGate : List TS856.Op := [
  (none, Instr.alu (AluOp.sub 32) 6309 [Src.reg 6296, Src.reg 6295]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 6310 [Src.reg 6309, Src.imm 2]),
  (none, Instr.alu (AluOp.mov) 6095 [Src.reg 6295]),
  (some (6310, true), Instr.bra 6662),
  (none, Instr.alu (AluOp.mov) 6095 [Src.reg 6295])
]

def outerBisect : List TS856.Op := [
  (none, Instr.alu (AluOp.add 32) 6311 [Src.reg 6095, Src.reg 6296]),
  (none, Instr.alu (AluOp.shr 32 false) 6312 [Src.reg 6311, Src.imm 31]),
  (none, Instr.alu (AluOp.add 32) 6313 [Src.reg 6311, Src.reg 6312]),
  (none, Instr.alu (AluOp.shr 32 true) 6314 [Src.reg 6313, Src.imm 1]),
  (none, Instr.alu (AluOp.and 32) 6315 [Src.reg 6313, Src.imm 4294967294]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 6316 [Src.reg 6311, Src.reg 6315]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 6317 [Src.reg 6311, Src.imm 0]),
  (none, Instr.alu (AluOp.and 1) 6318 [Src.reg 6317, Src.reg 6316]),
  (none, Instr.alu (AluOp.selp) 6319 [Src.imm 4294967295, Src.imm 0, Src.reg 6318]),
  (none, Instr.alu (AluOp.add 32) 6320 [Src.reg 6314, Src.reg 6319]),
  (none, Instr.alu (AluOp.shl 32) 6321 [Src.reg 6320, Src.imm 3]),
  (none, Instr.alu (AluOp.add 32) 6322 [Src.reg 17, Src.reg 6321]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 8 [6323] (Src.disp 6322 32 16424)),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 64 true) 6324 [Src.reg 6323, Src.reg 6253]),
  (none, Instr.alu (AluOp.selp) 6296 [Src.reg 6320, Src.reg 6296, Src.reg 6324]),
  (none, Instr.alu (AluOp.selp) 6095 [Src.reg 6095, Src.reg 6320, Src.reg 6324]),
  (none, Instr.alu (AluOp.sub 32) 6325 [Src.reg 6296, Src.reg 6095]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 true) 6326 [Src.reg 6325, Src.imm 1]),
  (some (6326, true), Instr.bra 6643)
]

def innerHeight2 : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 6462 [Src.reg 20, Src.imm 128]),
  (none, Instr.bar (Src.imm 0) (Src.imm 0) (BarForm.sync)),
  (some (6462, true), Instr.bra 6804),
  (none, Instr.alu (AluOp.shl 32) 6463 [Src.reg 6095, Src.imm 3]),
  (none, Instr.alu (AluOp.add 32) 6464 [Src.reg 17, Src.reg 6463]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 8 [6465] (Src.disp 6464 32 16424)),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [6466] (Src.disp 48 32 32)),
  (none, Instr.alu (AluOp.mulWide 32 false) 6467 [Src.reg 6466, Src.reg 5915]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [6468] (Src.disp 48 32 8228)),
  (none, Instr.alu (AluOp.mulWide 32 false) 6469 [Src.reg 6468, Src.reg 5327]),
  (none, Instr.alu (AluOp.add 64) 6470 [Src.reg 6467, Src.reg 6465]),
  (none, Instr.alu (AluOp.sub 64) 6471 [Src.reg 6470, Src.reg 6469]),
  (none, Instr.alu (AluOp.add 32) 6472 [Src.reg 48, Src.reg 6081]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 8 (Src.disp 6472 32 32816) [Src.reg 6471])
]

def finalBisectInit : List TS856.Op := [
  (none, Instr.alu (AluOp.mov) 6473 [Src.imm 128]),
  (none, Instr.alu (AluOp.mov) 6254 [Src.imm 0])
]

def finalBisect : List TS856.Op := [
  (none, Instr.alu (AluOp.add 32) 6474 [Src.reg 6254, Src.reg 6473]),
  (none, Instr.alu (AluOp.shr 32 false) 6475 [Src.reg 6474, Src.imm 31]),
  (none, Instr.alu (AluOp.add 32) 6476 [Src.reg 6474, Src.reg 6475]),
  (none, Instr.alu (AluOp.shr 32 true) 6477 [Src.reg 6476, Src.imm 1]),
  (none, Instr.alu (AluOp.and 32) 6478 [Src.reg 6476, Src.imm 4294967294]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 6479 [Src.reg 6474, Src.reg 6478]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 6480 [Src.reg 6474, Src.imm 0]),
  (none, Instr.alu (AluOp.and 1) 6481 [Src.reg 6480, Src.reg 6479]),
  (none, Instr.alu (AluOp.selp) 6482 [Src.imm 4294967295, Src.imm 0, Src.reg 6481]),
  (none, Instr.alu (AluOp.add 32) 6483 [Src.reg 6477, Src.reg 6482]),
  (none, Instr.alu (AluOp.shl 32) 6484 [Src.reg 6483, Src.imm 3]),
  (none, Instr.alu (AluOp.add 32) 6485 [Src.reg 17, Src.reg 6484]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 8 [6486] (Src.disp 6485 32 32816)),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 64 true) 6487 [Src.reg 6486, Src.reg 6253]),
  (none, Instr.alu (AluOp.selp) 6473 [Src.reg 6483, Src.reg 6473, Src.reg 6487]),
  (none, Instr.alu (AluOp.selp) 6254 [Src.reg 6254, Src.reg 6483, Src.reg 6487]),
  (none, Instr.alu (AluOp.sub 32) 6488 [Src.reg 6473, Src.reg 6254]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 true) 6489 [Src.reg 6488, Src.imm 1]),
  (some (6489, true), Instr.bra 6807)
]

def verifyTail : List TS856.Op := [
  (none, Instr.alu (AluOp.shl 32) 6490 [Src.reg 6254, Src.imm 11]),
  (none, Instr.alu (AluOp.add 32) 15 [Src.reg 6490, Src.reg 6095]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 64 false) 5256 [Src.reg 5939, Src.reg 5931]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 6491 [Src.reg 20, Src.imm 0]),
  (some (6491, true), Instr.bra 6838),
  (none, Instr.alu (AluOp.cvt 64 32 false) 6492 [Src.reg 19]),
  (none, Instr.alu (AluOp.mulWide 32 false) 6493 [Src.reg 19, Src.imm 4]),
  (none, Instr.alu (AluOp.add 64) 6494 [Src.reg 13, Src.reg 6493]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.global)) 4 (Src.disp 6494 64 0) [Src.reg 15]),
  (none, Instr.alu (AluOp.selp) 6495 [Src.imm 1, Src.imm 0, Src.reg 5256]),
  (none, Instr.alu (AluOp.add 64) 6496 [Src.reg 14, Src.reg 6492]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.global)) 1 (Src.disp 6496 64 0) [Src.reg 6495]),
  (none, Instr.exit)
]

structure Pinned (d : KDecoded) : Prop where
  verifyGate_eq : window d 5648 5 = verifyGate
  draftWeight_eq : window d 5947 5 = draftWeight
  draftCdfPack_eq : window d 6150 13 = draftCdfPack
  draftUpA_eq : window d 6163 15 = draftUpA
  draftSendA_eq : window d 6178 3 = draftSendA
  draftPredB_eq : window d 6181 7 = draftPredB
  draftExchA_eq : window d 6188 2 = draftExchA
  draftUpB_eq : window d 6190 15 = draftUpB
  draftSumA_eq : window d 6205 4 = draftSumA
  draftLead_eq : window d 6209 2 = draftLead
  draftOutA_eq : window d 6211 12 = draftOutA
  pxQxCompute_eq : window d 6226 13 = pxQxCompute
  philoxWideSetup_eq : window d 6239 5 = philoxWideSetup
  philoxWideRem_eq : window d 6372 10 = philoxWideRem
  acceptReject_eq : window d 6382 6 = acceptReject
  outerHeightInit_eq : window d 6388 5 = outerHeightInit
  outerHeightLoop_eq : window d 6393 12 = outerHeightLoop
  groupSlotDiv_eq : window d 6406 10 = groupSlotDiv
  innerHeight1_eq : window d 6547 13 = innerHeight1
  ticketInit_eq : window d 6561 8 = ticketInit
  innerClimbBody_eq : window d 6569 27 = innerClimbBody
  innerClimbExit_eq : window d 6596 3 = innerClimbExit
  innerBisect1_eq : window d 6599 19 = innerBisect1
  innerTargetGate_eq : window d 6618 2 = innerTargetGate
  outerClimbInit_eq : window d 6620 3 = outerClimbInit
  outerClimbHead_eq : window d 6623 15 = outerClimbHead
  outerClimbRight_eq : window d 6839 13 = outerClimbRight
  outerBisectGate_eq : window d 6638 5 = outerBisectGate
  outerBisect_eq : window d 6643 19 = outerBisect
  innerHeight2_eq : window d 6790 14 = innerHeight2
  finalBisectInit_eq : window d 6805 2 = finalBisectInit
  finalBisect_eq : window d 6807 19 = finalBisect
  verifyTail_eq : window d 6826 13 = verifyTail

theorem pinned : Pinned verifyRounded.program := by
  constructor
  all_goals rw [windows_eq _ _ (by decide)]
  all_goals rfl

theorem verify_rounded_clean :
    verifyRounded.program.warned.unfused = 0 ∧ verifyRounded.program.warned.guardedUni = 0 := ⟨rfl, rfl⟩

def countKind (p : Kind → Bool) : Nat := expectedList.countP p

private theorem countKind_eq (p : Kind → Bool) :
    countKind p =
    chunkKinds_0.countP p + chunkKinds_1.countP p + chunkKinds_2.countP p +
    chunkKinds_3.countP p + chunkKinds_4.countP p + chunkKinds_5.countP p +
    chunkKinds_6.countP p + chunkKinds_7.countP p + chunkKinds_8.countP p +
    chunkKinds_9.countP p + chunkKinds_10.countP p + chunkKinds_11.countP p +
    chunkKinds_12.countP p + chunkKinds_13.countP p := by
  simp [countKind, expectedList, List.countP_append]; omega

theorem verify_counts :
    countKind (· == .sync) = 70 ∧
    countKind (· == .sharedAtom) = 64 ∧
    countKind (· == .shuffle) = 182 ∧
    countKind (· == .paramLoad) = 14 ∧
    countKind (· == .globalLoad) = 71 ∧
    countKind (· == .globalStore) = 10 ∧
    countKind (· == .approx) = 163 ∧
    countKind (· == .stop) = 2 := by
  simp only [countKind_eq]
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩

def branchInBounds : Kind → Bool
  | .condBra pc | .uncondBra pc => decide (pc < 6853)
  | _ => true

theorem verify_cfg_closed : expectedList.all branchInBounds = true := by
  unfold expectedList
  simp only [List.all_append, Bool.and_eq_true, List.all_nil, true_and]
  repeat (first | refine ⟨?_, ?_⟩ | decide)

structure VerifySmem where
  scratchLo : Nat := 0
  scratchHi : Nat := 32
  cpLo      : Nat := 32
  cpHi      : Nat := 8228
  cqLo      : Nat := 8228
  cqHi      : Nat := 16424
  outerLo   : Nat := 16424
  outerHi   : Nat := 32816
  innerLo   : Nat := 32816
  innerHi   : Nat := 33848
  filterLo  : Nat := 33848
  filterHi  : Nat := 51304

def verifySmem : VerifySmem := {}

theorem verify_smem_disjoint :
    let S := verifySmem
    S.scratchLo < S.scratchHi ∧ S.scratchHi ≤ S.cpLo ∧
    S.cpLo < S.cpHi ∧ S.cpHi ≤ S.cqLo ∧
    S.cqLo < S.cqHi ∧ S.cqHi ≤ S.outerLo ∧
    S.outerLo < S.outerHi ∧ S.outerHi ≤ S.innerLo ∧
    S.innerLo < S.innerHi ∧ S.innerHi ≤ S.filterLo ∧
    S.filterLo < S.filterHi ∧
    S.cpHi - S.cpLo = 2049 * 4 ∧
    S.cqHi - S.cqLo = 2049 * 4 ∧
    S.outerHi - S.outerLo = 2049 * 8 ∧
    S.innerHi - S.innerLo = 129 * 8 ∧
    S.outerLo % 8 = 0 ∧ S.innerLo % 8 = 0 := by decide

#print axioms verify_rounded_clean
#print axioms verify_counts
#print axioms verify_cfg_closed
#print axioms verify_smem_disjoint
#print axioms decoded_flow
#print axioms no_invalid
#print axioms pinned
end TS856.Verify
