import SplitVText.Kit

namespace SplitV
open Lachesis Lachesis.Front

set_option maxHeartbeats 60000000
set_option maxRecDepth 200000

def radixReduceD0 : String := include_str "../ptx/02_radix_reduce_d0.rn.ptx"
decode_kernel radixReduceD0

theorem radixReduceD0_certified : Certified radixReduceD0 radixReduceD0.program :=
  ⟨radixReduceD0.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem radixReduceD0_clean :
    radixReduceD0.program.body.all (isCleanNoAtomOp radixReduceD0.program.body.length) = true := by
  rw [radixReduceD0.body, List.length_map, List.length_range, List.all_map]
  decide +kernel

end SplitV
