import re,pathlib,hashlib
for role in ['sample','verify']:
 f=pathlib.Path(role+'.ptx')
 s=f.read_bytes()
 exp,n=re.subn(rb'(?m)^(\s*)(add|sub|mul)(\.f32)(?=\s)',rb'\1\2.rn\3',s)
 print(role,len(s),hashlib.sha256(s).hexdigest(),n,hashlib.sha256(exp).hexdigest())
 assert n=={'sample':550,'verify':588}[role]
 f.with_suffix('.rn.ptx').write_bytes(exp)
