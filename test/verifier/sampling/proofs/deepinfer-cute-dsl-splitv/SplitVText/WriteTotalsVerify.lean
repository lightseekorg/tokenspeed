import SplitVText.Kit

namespace SplitV
open Lachesis Lachesis.Front

set_option maxHeartbeats 60000000
set_option maxRecDepth 200000

def writeTotalsVerify : String := include_str "../ptx/08v_write_totals_chunk_verify.rn.ptx"
decode_kernel writeTotalsVerify

theorem writeTotalsVerify_certified : Certified writeTotalsVerify writeTotalsVerify.program :=
  ⟨writeTotalsVerify.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem writeTotalsVerify_clean :
    writeTotalsVerify.program.body.all (isCleanNoAtomOp writeTotalsVerify.program.body.length) = true := by
  rw [writeTotalsVerify.body, List.length_map, List.length_range, List.all_map]
  decide +kernel

end SplitV
