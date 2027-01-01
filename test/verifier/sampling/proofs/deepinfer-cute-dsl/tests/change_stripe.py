"""Change one shfl.up operand in the captured ordinary PTX. No device launch."""
from pathlib import Path
import re
p=Path(__file__).resolve().parent.parent/'ptx'
s=(p/'sample.ptx').read_bytes()
t,n=re.subn(rb'(shfl\.sync\.up\.b32\s+%r3969, %r3968, )8(, 0, -1;)',rb'\g<1>4\g<2>',s)
assert n==1 and sum(x!=y for x,y in zip(s,t))==1
(p/'sample.bad-scan.ptx').write_bytes(t)
