import Tools.Decode.Command
namespace TS856.Scan
open Lachesis Lachesis.Front
def altered : String := include_str "../ptx/sample.bad-scan.ptx"
decode_kernel altered
#print axioms altered.decoded
end TS856.Scan
