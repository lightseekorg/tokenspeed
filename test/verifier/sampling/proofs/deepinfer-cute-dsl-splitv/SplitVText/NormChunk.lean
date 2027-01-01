import SplitVText.Kit

namespace SplitV
open Lachesis Lachesis.Front

set_option maxHeartbeats 60000000
set_option maxRecDepth 200000

def normChunk : String := include_str "../ptx/00_norm_chunk.rn.ptx"
decode_kernel normChunk

theorem normChunk_certified : Certified normChunk normChunk.program :=
  ⟨normChunk.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem normChunk_clean :
    normChunk.program.body.all (isCleanNoAtomOp normChunk.program.body.length) = true := by
  rw [normChunk.body, List.length_map, List.length_range, List.all_map]
  decide +kernel

end SplitV
