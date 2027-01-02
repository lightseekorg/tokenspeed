import Front.Prog
open Lachesis Lachesis.Front

def main (args : List String) : IO Unit := do
  for f in args do
    let text ← IO.FS.readFile f
    match decodeKernelText text with
    | .error msg => throw (IO.userError s!"{f}: {msg}")
    | .ok d =>
      IO.println s!"{f} body={d.body.length} unfused={d.warned.unfused} guardedUni={d.warned.guardedUni} uni={d.warned.uni}"
      let mut lines := ""
      for h in d.body.zipIdx do
        let (inst,pc) := h
        if pc + 1320 ≥ d.body.length || pc < 765 then
          lines := lines ++ s!"{pc} {reprStr inst}\n"
      IO.FS.writeFile (f++".scan") lines
