import SplitVText.Kit

namespace SplitV
open Lachesis Lachesis.Front

set_option maxHeartbeats 60000000
set_option maxRecDepth 200000

def radixHistD2 : String := include_str "../ptx/05_radix_hist_chunk_d2.rn.ptx"
decode_kernel radixHistD2

theorem radixHistD2_certified : Certified radixHistD2 radixHistD2.program :=
  ⟨radixHistD2.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem radixHistD2_clean :
    radixHistD2.program.body.all (isCleanOp radixHistD2.program.body.length) = true := by
  rw [radixHistD2.body, List.length_map, List.length_range, List.all_map]
  decide +kernel

end SplitV
