import Tools.Decode.Command
namespace TS856
open Lachesis Lachesis.Front
def bad : String := include_str "../ptx/sample.bad.ptx"
decode_kernel bad
#print axioms bad.decoded
end TS856
