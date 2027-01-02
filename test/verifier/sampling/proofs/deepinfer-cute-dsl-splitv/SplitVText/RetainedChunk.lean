import SplitVText.Kit

namespace SplitV
open Lachesis Lachesis.Front

set_option maxHeartbeats 60000000
set_option maxRecDepth 200000

def retainedChunk : String := include_str "../ptx/07_retained_chunk.rn.ptx"
decode_kernel retainedChunk

theorem retainedChunk_certified : Certified retainedChunk retainedChunk.program :=
  ⟨retainedChunk.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem retainedChunk_clean :
    retainedChunk.program.body.all (isCleanNoAtomOp retainedChunk.program.body.length) = true := by
  rw [retainedChunk.body, List.length_map, List.length_range, List.all_map]
  decide +kernel

end SplitV
