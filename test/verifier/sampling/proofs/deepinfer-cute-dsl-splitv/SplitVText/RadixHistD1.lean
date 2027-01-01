import SplitVText.Kit

namespace SplitV
open Lachesis Lachesis.Front

set_option maxHeartbeats 60000000
set_option maxRecDepth 200000

def radixHistD1 : String := include_str "../ptx/03_radix_hist_chunk_d1.rn.ptx"
decode_kernel radixHistD1

theorem radixHistD1_certified : Certified radixHistD1 radixHistD1.program :=
  ⟨radixHistD1.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem radixHistD1_clean :
    radixHistD1.program.body.all (isCleanOp radixHistD1.program.body.length) = true := by
  rw [radixHistD1.body, List.length_map, List.length_range, List.all_map]
  decide +kernel

end SplitV
