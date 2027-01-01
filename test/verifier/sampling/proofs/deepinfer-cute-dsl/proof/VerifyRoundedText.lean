import Tools.Decode.Command
namespace TS856
open Lachesis Lachesis.Front
def verifyRounded : String := include_str "../ptx/verify.rn.ptx"
decode_kernel verifyRounded
#print axioms verifyRounded.decoded
#print axioms verifyRounded.body
end TS856
