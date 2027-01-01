import Binding
namespace TS856.Scan
open Lachesis Lachesis.Front
set_option maxRecDepth 80000
set_option maxHeartbeats 20000000

def offset8 : List TS856.Op := [
  (none, Instr.alu (AluOp.shl 32) 39 [Src.reg 16, Src.imm 3])]

def offset4 : List TS856.Op := [
  (none, Instr.alu (AluOp.shl 32) 41 [Src.reg 16, Src.imm 2]),
  (none, Instr.alu (AluOp.add 32) 42 [Src.reg 13, Src.reg 41])]

def offset32 : List TS856.Op := [
  (none, Instr.alu (AluOp.shl 32) 749 [Src.reg 39, Src.imm 2]),
  (none, Instr.alu (AluOp.add 32) 750 [Src.reg 13, Src.reg 749])]

def pack : List TS856.Op := [
  (none, Instr.alu (AluOp.add 32) 5246 [Src.reg 5084, Src.reg 5058]),
  (none, Instr.alu (AluOp.add 32) 5247 [Src.reg 5246, Src.reg 5110]),
  (none, Instr.alu (AluOp.add 32) 5248 [Src.reg 5247, Src.reg 5136]),
  (none, Instr.alu (AluOp.add 32) 5249 [Src.reg 5248, Src.reg 5163]),
  (none, Instr.alu (AluOp.add 32) 5250 [Src.reg 5249, Src.reg 5189]),
  (none, Instr.alu (AluOp.add 32) 5251 [Src.reg 5250, Src.reg 5215]),
  (none, Instr.alu (AluOp.add 32) 5252 [Src.reg 5251, Src.reg 5241])]

def lanes : List TS856.Op := [
  (none, Instr.alu (AluOp.and 32) 5253 [Src.reg 16, Src.imm 31]),
  (none, Instr.alu (AluOp.shr 32 false) 5254 [Src.reg 16, Src.imm 5])]

def upA : List TS856.Op := [
  (none, Instr.shfl (ShflMode.up) 5255 5256 (Src.reg 5252) (Src.imm 1) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 5257 [Src.reg 5253, Src.imm 0]),
  (none, Instr.alu (AluOp.selp) 5258 [Src.imm 0, Src.reg 5255, Src.reg 5257]),
  (none, Instr.alu (AluOp.add 32) 5259 [Src.reg 5258, Src.reg 5252]),
  (none, Instr.shfl (ShflMode.up) 5260 5261 (Src.reg 5259) (Src.imm 2) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5262 [Src.reg 5253, Src.imm 1]),
  (none, Instr.alu (AluOp.selp) 5263 [Src.reg 5260, Src.imm 0, Src.reg 5262]),
  (none, Instr.alu (AluOp.add 32) 5264 [Src.reg 5259, Src.reg 5263]),
  (none, Instr.shfl (ShflMode.up) 5265 5266 (Src.reg 5264) (Src.imm 4) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5267 [Src.reg 5253, Src.imm 3]),
  (none, Instr.alu (AluOp.selp) 5268 [Src.reg 5265, Src.imm 0, Src.reg 5267]),
  (none, Instr.alu (AluOp.add 32) 5269 [Src.reg 5264, Src.reg 5268]),
  (none, Instr.shfl (ShflMode.up) 5270 5271 (Src.reg 5269) (Src.imm 8) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5272 [Src.reg 5253, Src.imm 7]),
  (none, Instr.alu (AluOp.selp) 5273 [Src.reg 5270, Src.imm 0, Src.reg 5272]),
  (none, Instr.alu (AluOp.add 32) 5274 [Src.reg 5269, Src.reg 5273]),
  (none, Instr.shfl (ShflMode.up) 5275 5276 (Src.reg 5274) (Src.imm 16) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5277 [Src.reg 5253, Src.imm 15]),
  (none, Instr.alu (AluOp.selp) 5278 [Src.reg 5275, Src.imm 0, Src.reg 5277]),
  (none, Instr.alu (AluOp.add 32) 5279 [Src.reg 5274, Src.reg 5278])]

def sendA : List TS856.Op := [
  (none, Instr.bar (Src.imm 0) (Src.imm 0) (BarForm.sync)),
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 5280 [Src.reg 5253, Src.imm 31]),
  (some (5280, true), Instr.bra 5604),
  (none, Instr.alu (AluOp.shl 32) 5281 [Src.reg 5254, Src.imm 2]),
  (none, Instr.alu (AluOp.add 32) 5282 [Src.reg 13, Src.reg 5281]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 5282 32 0) [Src.reg 5279])]

def predB : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5283 [Src.reg 5253, Src.imm 15]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5284 [Src.reg 5253, Src.imm 7]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5285 [Src.reg 5253, Src.imm 3]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5286 [Src.reg 5253, Src.imm 1]),
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 5287 [Src.reg 5253, Src.imm 0])]

def exchangeA : List TS856.Op := [
  (none, Instr.bar (Src.imm 0) (Src.imm 0) (BarForm.sync)),
  (none, Instr.alu (AluOp.shl 32) 5288 [Src.reg 16, Src.imm 2]),
  (none, Instr.alu (AluOp.and 32) 5289 [Src.reg 5288, Src.imm 28]),
  (none, Instr.alu (AluOp.add 32) 5290 [Src.reg 13, Src.reg 5289]),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [5291] (Src.disp 5290 32 0))]

def upB : List TS856.Op := [
  (none, Instr.shfl (ShflMode.up) 5292 5293 (Src.reg 5291) (Src.imm 1) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5294 [Src.imm 0, Src.reg 5292, Src.reg 5287]),
  (none, Instr.alu (AluOp.add 32) 5295 [Src.reg 5294, Src.reg 5291]),
  (none, Instr.shfl (ShflMode.up) 5296 5297 (Src.reg 5295) (Src.imm 2) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5298 [Src.reg 5296, Src.imm 0, Src.reg 5286]),
  (none, Instr.alu (AluOp.add 32) 5299 [Src.reg 5295, Src.reg 5298]),
  (none, Instr.shfl (ShflMode.up) 5300 5301 (Src.reg 5299) (Src.imm 4) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5302 [Src.reg 5300, Src.imm 0, Src.reg 5285]),
  (none, Instr.alu (AluOp.add 32) 5303 [Src.reg 5299, Src.reg 5302]),
  (none, Instr.shfl (ShflMode.up) 5304 5305 (Src.reg 5303) (Src.imm 8) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5306 [Src.reg 5304, Src.imm 0, Src.reg 5284]),
  (none, Instr.alu (AluOp.add 32) 5307 [Src.reg 5303, Src.reg 5306]),
  (none, Instr.shfl (ShflMode.up) 5308 5309 (Src.reg 5307) (Src.imm 16) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5310 [Src.reg 5308, Src.imm 0, Src.reg 5283]),
  (none, Instr.alu (AluOp.add 32) 5311 [Src.reg 5307, Src.reg 5310])]

def sumA : List TS856.Op := [
  (none, Instr.alu (AluOp.max 32 false) 5312 [Src.reg 5254, Src.imm 1]),
  (none, Instr.alu (AluOp.add 32) 5313 [Src.reg 5312, Src.imm 4294967295]),
  (none, Instr.shfl (ShflMode.idx) 5314 5315 (Src.reg 5311) (Src.reg 5313) (Src.imm 31) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 5316 [Src.reg 5254, Src.imm 0]),
  (none, Instr.alu (AluOp.selp) 5317 [Src.imm 0, Src.reg 5314, Src.reg 5316]),
  (none, Instr.alu (AluOp.add 32) 5318 [Src.reg 5317, Src.reg 5279]),
  (none, Instr.shfl (ShflMode.idx) 5319 5320 (Src.reg 5311) (Src.imm 7) (Src.imm 31) (Src.imm 4294967295))]

def lead : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 5321 [Src.reg 16, Src.imm 0]),
  (some (5321, true), Instr.bra 5639),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 13 32 32) [Src.imm 0])]

def outA : List TS856.Op := [
  (none, Instr.alu (AluOp.sub 32) 5322 [Src.reg 5318, Src.reg 5252]),
  (none, Instr.alu (AluOp.add 32) 5323 [Src.reg 5322, Src.reg 5058]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 750 32 36) [Src.reg 5323]),
  (none, Instr.alu (AluOp.add 32) 5324 [Src.reg 5323, Src.reg 5084]),
  (none, Instr.alu (AluOp.add 32) 5325 [Src.reg 5324, Src.reg 5110]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 750 32 40) [Src.reg 5324, Src.reg 5325]),
  (none, Instr.alu (AluOp.add 32) 5326 [Src.reg 5325, Src.reg 5136]),
  (none, Instr.alu (AluOp.add 32) 5327 [Src.reg 5326, Src.reg 5163]),
  (none, Instr.alu (AluOp.add 32) 5328 [Src.reg 5327, Src.reg 5189]),
  (none, Instr.alu (AluOp.add 32) 5329 [Src.reg 5328, Src.reg 5215]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 750 32 48) [Src.reg 5326, Src.reg 5327, Src.reg 5328, Src.reg 5329]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 750 32 64) [Src.reg 5318]),
  (none, Instr.bar (Src.imm 0) (Src.imm 0) (BarForm.sync))]

def checkZ : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 5330 [Src.reg 5319, Src.imm 0]),
  (none, Instr.alu (AluOp.mov) 11 [Src.imm 4294967295]),
  (some (5330, true), Instr.bra 5911)]

def drawWord : List TS856.Op := [
  (none, Instr.alu (AluOp.cvt 32 64 false) 5465 [Src.reg 5463]),
  (none, Instr.alu (AluOp.rem 32 false) 5466 [Src.reg 5465, Src.reg 5319]),
  (none, Instr.alu (AluOp.cvt 64 32 false) 5467 [Src.reg 5466]),
  (none, Instr.alu (AluOp.mov) 5468 [Src.imm 2048]),
  (none, Instr.alu (AluOp.mov) 5469 [Src.imm 0]),
  (none, Instr.alu (AluOp.cvt 32 64 false) 5470 [Src.reg 5467])]

def slotGate : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 true) 5493 [Src.reg 5492, Src.imm 163839]),
  (none, Instr.alu (AluOp.mov) 5494 [Src.imm 0]),
  (some (5493, true), Instr.bra 5831)]

def predC : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.ne) 32 false) 5500 [Src.reg 5253, Src.imm 31]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5501 [Src.reg 5253, Src.imm 15]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5502 [Src.reg 5253, Src.imm 7]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5503 [Src.reg 5253, Src.imm 3]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5504 [Src.reg 5253, Src.imm 1]),
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 5505 [Src.reg 5253, Src.imm 0])]

def upC : List TS856.Op := [
  (none, Instr.shfl (ShflMode.up) 5506 5507 (Src.reg 5494) (Src.imm 1) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5508 [Src.imm 0, Src.reg 5506, Src.reg 5505]),
  (none, Instr.alu (AluOp.add 32) 5509 [Src.reg 5508, Src.reg 5494]),
  (none, Instr.shfl (ShflMode.up) 5510 5511 (Src.reg 5509) (Src.imm 2) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5512 [Src.reg 5510, Src.imm 0, Src.reg 5504]),
  (none, Instr.alu (AluOp.add 32) 5513 [Src.reg 5509, Src.reg 5512]),
  (none, Instr.shfl (ShflMode.up) 5514 5515 (Src.reg 5513) (Src.imm 4) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5516 [Src.reg 5514, Src.imm 0, Src.reg 5503]),
  (none, Instr.alu (AluOp.add 32) 5517 [Src.reg 5513, Src.reg 5516]),
  (none, Instr.shfl (ShflMode.up) 5518 5519 (Src.reg 5517) (Src.imm 8) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5520 [Src.reg 5518, Src.imm 0, Src.reg 5502]),
  (none, Instr.alu (AluOp.add 32) 5521 [Src.reg 5517, Src.reg 5520]),
  (none, Instr.shfl (ShflMode.up) 5522 5523 (Src.reg 5521) (Src.imm 16) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5524 [Src.reg 5522, Src.imm 0, Src.reg 5501]),
  (none, Instr.alu (AluOp.add 32) 5525 [Src.reg 5521, Src.reg 5524])]

def sendC : List TS856.Op := [
  (none, Instr.bar (Src.imm 0) (Src.imm 0) (BarForm.sync)),
  (some (5500, true), Instr.bra 5857),
  (none, Instr.alu (AluOp.shl 32) 5526 [Src.reg 5254, Src.imm 2]),
  (none, Instr.alu (AluOp.add 32) 5527 [Src.reg 13, Src.reg 5526]),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 5527 32 0) [Src.reg 5525])]

def predD : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 5528 [Src.reg 5254, Src.imm 0]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5529 [Src.reg 5253, Src.imm 15]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5530 [Src.reg 5253, Src.imm 7]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5531 [Src.reg 5253, Src.imm 3]),
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5532 [Src.reg 5253, Src.imm 1]),
  (none, Instr.alu (AluOp.setp (Cmp.eq) 32 false) 5533 [Src.reg 5253, Src.imm 0])]

def exchangeC : List TS856.Op := [
  (none, Instr.bar (Src.imm 0) (Src.imm 0) (BarForm.sync)),
  (none, Instr.ld (Strength.weak) (Win.sp (Space.shared)) 4 [5534] (Src.disp 5290 32 0))]

def upD : List TS856.Op := [
  (none, Instr.shfl (ShflMode.up) 5535 5536 (Src.reg 5534) (Src.imm 1) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5537 [Src.imm 0, Src.reg 5535, Src.reg 5533]),
  (none, Instr.alu (AluOp.add 32) 5538 [Src.reg 5537, Src.reg 5534]),
  (none, Instr.shfl (ShflMode.up) 5539 5540 (Src.reg 5538) (Src.imm 2) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5541 [Src.reg 5539, Src.imm 0, Src.reg 5532]),
  (none, Instr.alu (AluOp.add 32) 5542 [Src.reg 5538, Src.reg 5541]),
  (none, Instr.shfl (ShflMode.up) 5543 5544 (Src.reg 5542) (Src.imm 4) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5545 [Src.reg 5543, Src.imm 0, Src.reg 5531]),
  (none, Instr.alu (AluOp.add 32) 5546 [Src.reg 5542, Src.reg 5545]),
  (none, Instr.shfl (ShflMode.up) 5547 5548 (Src.reg 5546) (Src.imm 8) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5549 [Src.reg 5547, Src.imm 0, Src.reg 5530]),
  (none, Instr.alu (AluOp.add 32) 5550 [Src.reg 5546, Src.reg 5549]),
  (none, Instr.shfl (ShflMode.up) 5551 5552 (Src.reg 5550) (Src.imm 16) (Src.imm 0) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5553 [Src.reg 5551, Src.imm 0, Src.reg 5529]),
  (none, Instr.alu (AluOp.add 32) 5554 [Src.reg 5550, Src.reg 5553])]

def sumC : List TS856.Op := [
  (none, Instr.shfl (ShflMode.idx) 5555 5556 (Src.reg 5554) (Src.reg 5313) (Src.imm 31) (Src.imm 4294967295)),
  (none, Instr.alu (AluOp.selp) 5557 [Src.imm 0, Src.reg 5555, Src.reg 5528]),
  (none, Instr.alu (AluOp.add 32) 5558 [Src.reg 5557, Src.reg 5525]),
  (none, Instr.shfl (ShflMode.idx) 5559 5560 (Src.reg 5554) (Src.imm 7) (Src.imm 31) (Src.imm 4294967295))]

def outC : List TS856.Op := [
  (none, Instr.alu (AluOp.setp (Cmp.gt) 32 false) 5561 [Src.reg 16, Src.imm 127]),
  (some (5561, true), Instr.bra 5887),
  (none, Instr.st (Strength.weak) (Win.sp (Space.shared)) 4 (Src.disp 42 32 36) [Src.reg 5558]),
  (none, Instr.bar (Src.imm 0) (Src.imm 0) (BarForm.sync))]

structure Pinned (d : KDecoded) : Prop where
  offset8_eq : window d 36 1 = offset8
  offset4_eq : window d 38 2 = offset4
  offset32_eq : window d 734 2 = offset32
  pack_eq : window d 5569 7 = pack
  lanes_eq : window d 5576 2 = lanes
  upA_eq : window d 5578 20 = upA
  sendA_eq : window d 5598 6 = sendA
  predB_eq : window d 5604 5 = predB
  exchangeA_eq : window d 5609 5 = exchangeA
  upB_eq : window d 5614 15 = upB
  sumA_eq : window d 5629 7 = sumA
  lead_eq : window d 5636 3 = lead
  outA_eq : window d 5639 13 = outA
  checkZ_eq : window d 5652 3 = checkZ
  drawWord_eq : window d 5791 6 = drawWord
  slotGate_eq : window d 5822 3 = slotGate
  predC_eq : window d 5831 6 = predC
  upC_eq : window d 5837 15 = upC
  sendC_eq : window d 5852 5 = sendC
  predD_eq : window d 5857 6 = predD
  exchangeC_eq : window d 5863 2 = exchangeC
  upD_eq : window d 5865 15 = upD
  sumC_eq : window d 5880 4 = sumC
  outC_eq : window d 5884 4 = outC

theorem pinned : Pinned raw.program := by
  constructor
  all_goals rw [windows_of raw.line raw.body _ _ (by decide)]
  all_goals rfl
#print axioms pinned
end TS856.Scan
