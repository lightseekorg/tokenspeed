import SplitVText.Kit

namespace SplitV
open Lachesis Lachesis.Front

set_option maxHeartbeats 60000000
set_option maxRecDepth 200000

def radixReduceD2 : String := include_str "../ptx/06_radix_reduce_d2.rn.ptx"
decode_kernel radixReduceD2

theorem radixReduceD2_certified : Certified radixReduceD2 radixReduceD2.program :=
  ⟨radixReduceD2.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem radixReduceD2_clean :
    radixReduceD2.program.body.all (isCleanNoAtomOp radixReduceD2.program.body.length) = true := by
  rw [radixReduceD2.body, List.length_map, List.length_range, List.all_map]
  decide +kernel

end SplitV
