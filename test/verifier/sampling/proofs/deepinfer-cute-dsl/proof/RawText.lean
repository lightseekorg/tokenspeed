import Tools.Decode.Command
namespace TS856
open Lachesis Lachesis.Front
def raw : String := include_str "../ptx/sample.ptx"
decode_kernel raw
#print axioms raw.decoded
#print axioms raw.body
end TS856
