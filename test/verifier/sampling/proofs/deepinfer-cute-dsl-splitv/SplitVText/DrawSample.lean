import SplitVText.Kit

namespace SplitV
open Lachesis Lachesis.Front

set_option maxHeartbeats 60000000
set_option maxRecDepth 200000

def drawSample : String := include_str "../ptx/09s_draw_or_verify_sample.rn.ptx"
decode_kernel drawSample

theorem drawSample_certified : Certified drawSample drawSample.program :=
  ⟨drawSample.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem drawSample_clean :
    drawSample.program.body.all (isCleanDrawOp drawSample.program.body.length) = true := by
  rw [drawSample.body, List.length_map, List.length_range, List.all_map]
  decide +kernel

end SplitV
