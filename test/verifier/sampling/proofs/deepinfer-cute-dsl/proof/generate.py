"""Propose typed windows from Inspect.lean. Binding.lean checks them against the
frontend's kernel-certified body. This generator is not part of the proof."""
import re
from pathlib import Path
root=Path(__file__).resolve().parent
p=(root.parent/'ptx/sample.ptx.decode').read_text()
lines={int(i):' '.join(v.split()).replace('Lachesis.','') for i,v in re.findall(r'^(\d+) (\(.*?\))(?=\n\d+ |\n?$\Z)',p,re.M|re.S)}
windows=[('outer',5797,5816),('rest',5816,5820),('col',5820,5822),('inner',5890,5909),('joinID',5909,5911)]
code=['import Front.Prog','import Loop','namespace TS856','open Lachesis Lachesis.Front','abbrev Op := Guard Reg × Instr Reg','']
for name,i,j in windows:
 code.append(f'def {name}Code : List Op := [\n  '+',\n  '.join(lines[pc]for pc in range(i,j))+']\n')
code+=['end TS856']
(root/'Windows.lean').write_text('\n'.join(code)+'\n')
