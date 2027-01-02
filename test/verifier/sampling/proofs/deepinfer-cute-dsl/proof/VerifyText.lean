import Tools.Decode.Command
namespace TS856
open Lachesis Lachesis.Front
def verifyRaw : String := include_str "../ptx/verify.ptx"
decode_kernel verifyRaw
#print axioms verifyRaw.decoded
#print axioms verifyRaw.body
end TS856
