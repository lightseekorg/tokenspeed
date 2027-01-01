import Front.Prog
import Loop
namespace TS856
open Lachesis Lachesis.Front
abbrev Op := Guard Reg × Instr Reg

def outerCode : List Op := [
  (none, Instr.alu (AluOp.add 32) 5471 [Src.reg 5469, Src.reg 5468]),
  (none, Instr.alu (AluOp.shr 32 false) 5472 [Src.reg 5471, Src.imm 31]),
  (none, Instr.alu (AluOp.add 32) 5473 [Src.reg 5471, Src.reg 5472]),
  (none, Instr.alu (AluOp.shr 32 true) 5474 [Src.reg 5473, Src.imm 1]),
  (none, Instr.alu (AluOp.and 32) 5475 [Src.reg 5473, Src.imm 4294967294]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 5476 [Src.reg 5471, Src.reg 5475]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 5477 [Src.reg 5471, Src.imm 0]),
  (none, Instr.alu (AluOp.and 1) 5478 [Src.reg 5477, Src.reg 5476]),
  (none, Instr.alu (AluOp.selp) 5479 [Src.imm 4294967295, Src.imm 0, Src.reg 5478]),
  (none, Instr.alu (AluOp.add 32) 5480 [Src.reg 5474, Src.reg 5479]),
  (none, Instr.alu (AluOp.shl 32) 5481 [Src.reg 5480, Src.imm 2]),
  (none, Instr.alu (AluOp.add 32) 5482 [Src.reg 13, Src.reg 5481]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [5483] (Src.disp 5482 32 32)),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 false) 5484 [Src.reg 5470, Src.reg 5483]),
  (none, Instr.alu (AluOp.selp) 5468 [Src.reg 5480, Src.reg 5468, Src.reg 5484]),
  (none, Instr.alu (AluOp.selp) 5469 [Src.reg 5469, Src.reg 5480, Src.reg 5484]),
  (none, Instr.alu (AluOp.sub 32) 5485 [Src.reg 5468, Src.reg 5469]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 true) 5486 [Src.reg 5485, Src.imm 1]),
  (some (5486, true), Instr.bra 5797)]

def restCode : List Op := [
  (none, Instr.alu (AluOp.shl 32) 5487 [Src.reg 5469, Src.imm 2]),
  (none, Instr.alu (AluOp.add 32) 5488 [Src.reg 13, Src.reg 5487]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [5489] (Src.disp 5488 32 32)),
  (none, Instr.alu (AluOp.sub 64) 5490 [Src.reg 5467, Src.reg 5489])]

def colCode : List Op := [
  (none, Instr.alu (AluOp.shl 32) 5491 [Src.reg 16, Src.imm 11]),
  (none, Instr.alu (AluOp.add 32) 5492 [Src.reg 5469, Src.reg 5491])]

def innerCode : List Op := [
  (none, Instr.alu (AluOp.add 32) 5564 [Src.reg 5563, Src.reg 5562]),
  (none, Instr.alu (AluOp.shr 32 false) 5565 [Src.reg 5564, Src.imm 31]),
  (none, Instr.alu (AluOp.add 32) 5566 [Src.reg 5564, Src.reg 5565]),
  (none, Instr.alu (AluOp.shr 32 true) 5567 [Src.reg 5566, Src.imm 1]),
  (none, Instr.alu (AluOp.and 32) 5568 [Src.reg 5566, Src.imm 4294967294]),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 5569 [Src.reg 5564, Src.reg 5568]),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 32 true) 5570 [Src.reg 5564, Src.imm 0]),
  (none, Instr.alu (AluOp.and 1) 5571 [Src.reg 5570, Src.reg 5569]),
  (none, Instr.alu (AluOp.selp) 5572 [Src.imm 4294967295, Src.imm 0, Src.reg 5571]),
  (none, Instr.alu (AluOp.add 32) 5573 [Src.reg 5567, Src.reg 5572]),
  (none, Instr.alu (AluOp.shl 32) 5574 [Src.reg 5573, Src.imm 2]),
  (none, Instr.alu (AluOp.add 32) 5575 [Src.reg 13, Src.reg 5574]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [5576] (Src.disp 5575 32 32)),
  (none, Instr.alu (AluOp.setp (Cmp.lt) 64 true) 5577 [Src.reg 5490, Src.reg 5576]),
  (none, Instr.alu (AluOp.selp) 5562 [Src.reg 5573, Src.reg 5562, Src.reg 5577]),
  (none, Instr.alu (AluOp.selp) 5563 [Src.reg 5563, Src.reg 5573, Src.reg 5577]),
  (none, Instr.alu (AluOp.sub 32) 5578 [Src.reg 5562, Src.reg 5563]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 true) 5579 [Src.reg 5578, Src.imm 1]),
  (some (5579, true), Instr.bra 5890)]

def joinIDCode : List Op := [
  (none, Instr.alu (AluOp.shl 32) 5580 [Src.reg 5563, Src.imm 11]),
  (none, Instr.alu (AluOp.add 32) 11 [Src.reg 5580, Src.reg 5469])]

end TS856
