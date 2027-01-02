import SplitVText.Kit

namespace SplitV
open Lachesis Lachesis.Front

set_option maxHeartbeats 60000000
set_option maxRecDepth 200000

def radixHistD0 : String := include_str "../ptx/01_radix_hist_chunk_d0.rn.ptx"
decode_kernel radixHistD0

theorem radixHistD0_certified : Certified radixHistD0 radixHistD0.program :=
  ⟨radixHistD0.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem radixHistD0_clean :
    radixHistD0.program.body.all (isCleanOp radixHistD0.program.body.length) = true := by
  rw [radixHistD0.body, List.length_map, List.length_range, List.all_map]
  decide +kernel

end SplitV
