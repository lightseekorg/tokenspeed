"""Propose typed slices for the fixed specialization. Their equality to the
body decoded from the *entire* sample.ptx is checked by Lean, not Python."""
from inspect_scan import decode
from pathlib import Path
rows=decode('ptx/sample.ptx.scan')
# Intervals use an exclusive end. Names separate dataflow from scheduling.
ranges=[('offset8',36,37),('offset4',38,40),('offset32',734,736),
 ('pack',5569,5576),('lanes',5576,5578),('upA',5578,5598),('sendA',5598,5604),
 ('predB',5604,5609),('exchangeA',5609,5614),('upB',5614,5629),
 ('sumA',5629,5636),('lead',5636,5639),('outA',5639,5652),
 ('checkZ',5652,5655),('drawWord',5791,5797),
 ('slotGate',5822,5825),('predC',5831,5837),('upC',5837,5852),
 ('sendC',5852,5857),('predD',5857,5863),('exchangeC',5863,5865),
 ('upD',5865,5880),('sumC',5880,5884),('outC',5884,5888)]
def generate(name='ScanWindows',src='raw',module='Binding',selected=ranges):
 s=[f'import {module}','namespace TS856.Scan','open Lachesis Lachesis.Front','set_option maxRecDepth 80000','set_option maxHeartbeats 20000000','']
 for key,start,stop in selected:
  s.append(f'def {key} : List TS856.Op := [\n  '+',\n  '.join(rows[pc]for pc in range(start,stop))+']\n')
 s.append('structure Pinned (d : KDecoded) : Prop where')
 for key,start,stop in selected:
  s.append(f'  {key}_eq : window d {start} {stop-start} = {key}')
 s+=['','theorem pinned : Pinned raw.program := by','  constructor','  all_goals rw [windows_of raw.line raw.body _ _ (by decide)]','  all_goals rfl','#print axioms pinned','end TS856.Scan']
 Path('proof/'+name+'.lean').write_text('\n'.join(s)+'\n')
if __name__=='__main__':generate()
