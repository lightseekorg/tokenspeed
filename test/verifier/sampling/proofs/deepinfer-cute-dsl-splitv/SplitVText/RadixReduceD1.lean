import SplitVText.Kit

namespace SplitV
open Lachesis Lachesis.Front

set_option maxHeartbeats 60000000
set_option maxRecDepth 200000

def radixReduceD1 : String := include_str "../ptx/04_radix_reduce_d1.rn.ptx"
decode_kernel radixReduceD1

theorem radixReduceD1_certified : Certified radixReduceD1 radixReduceD1.program :=
  ⟨radixReduceD1.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem radixReduceD1_clean :
    radixReduceD1.program.body.all (isCleanNoAtomOp radixReduceD1.program.body.length) = true := by
  rw [radixReduceD1.body, List.length_map, List.length_range, List.all_map]
  decide +kernel

end SplitV
