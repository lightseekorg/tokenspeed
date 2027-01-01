import SplitVText.Kit

namespace SplitV
open Lachesis Lachesis.Front

set_option maxHeartbeats 60000000
set_option maxRecDepth 200000

def writeTotalsSample : String := include_str "../ptx/08s_write_totals_chunk_sample.rn.ptx"
decode_kernel writeTotalsSample

theorem writeTotalsSample_certified : Certified writeTotalsSample writeTotalsSample.program :=
  ⟨writeTotalsSample.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem writeTotalsSample_clean :
    writeTotalsSample.program.body.all (isCleanNoAtomOp writeTotalsSample.program.body.length) = true := by
  rw [writeTotalsSample.body, List.length_map, List.length_range, List.all_map]
  decide +kernel

end SplitV
