from inspect_scan import decode
from pathlib import Path
import re
rows=decode('ptx/sample.ptx.scan')
def instruction(i):
 s=rows[i]
 if 'Instr.bra ' in s:return '.branch '+re.search(r'Instr.bra (\d+)',s)[1]
 if 'Instr.shfl ' in s:return '.shuffle'
 if 'Instr.bar ' in s:return '.sync'
 if 'Space.shared' in s:return '.load' if 'Instr.ld ' in s else '.store'
 if 'Space.global' in s:return '.globalOp'
 if 'Instr.exit' in s:return '.stop'
 assert 'Instr.alu ' in s,s
 return '.localOp'
lines=['import ScanWindows','namespace TS856.Scan.Flow','open Lachesis Lachesis.Front','set_option maxRecDepth 120000','set_option maxHeartbeats 32000000','''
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
  match i with''']
def pcs(k):return [i for i in range(5569,5918) if instruction(i)==k]
for i in range(5569,5918):
 k=instruction(i)
 if k!='.localOp':lines.append(f'  | {i} => {k}')
lines+=['  | _ => .localOp','', 'theorem decoded : (window raw.program 5569 349).map kind =',
 '    (List.range 349).map (fun i => expected (5569+i)) := by',
 '  rw [windows_of raw.line raw.body _ _ (by decide)]','  rfl','',
 'def syncs : List Nat := '+str(pcs('.sync')),'def shuffles : List Nat := '+str(pcs('.shuffle')),
 'def writes : List Nat := '+str(pcs('.store')),'def reads : List Nat := '+str(pcs('.load')),
 '#print axioms decoded','end TS856.Scan.Flow']
Path('proof/ScanFlow.lean').write_text('\n'.join(lines)+'\n')
