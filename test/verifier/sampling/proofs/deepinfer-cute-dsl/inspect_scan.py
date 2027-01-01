import re
from pathlib import Path
def decode(p):
 rows={int(i):' '.join(v.split()).replace('Lachesis.','') for i,v in re.findall(r'^(\d+) (\(.*?\))(?=\n\d+ |\n?$\Z)',Path(p).read_text(),re.M|re.S)}
 return rows
if __name__=='__main__':
 lines=decode('ptx/sample.ptx.scan')
 Path('evidence/ops.txt').write_text(''.join(f'{i} {x}\n'for i,x in lines.items()))
 for i,x in lines.items():
  if (5564<=i<=5656 or 5820<=i<=5889 or (i<765 and (' 26 [' in x or ' 20 [' in x or ' 18 [' in x))) and (i<5581 or 'shfl' in x or 'Instr.st' in x or 'Instr.ld' in x or 'bar' in x or 'bra' in x or ' 8]' in x):print(i,x.replace('Instr.','').replace('AluOp.','').replace('Src.',''))
