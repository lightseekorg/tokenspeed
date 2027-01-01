import Tools.Decode.Command
namespace TS856
open Lachesis Lachesis.Front
def rounded : String := include_str "../ptx/sample.rn.ptx"
decode_kernel rounded
#print axioms rounded.decoded
#print axioms rounded.body
end TS856
