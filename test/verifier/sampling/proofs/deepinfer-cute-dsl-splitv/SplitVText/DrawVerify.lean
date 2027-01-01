import SplitVText.Kit

namespace SplitV
open Lachesis Lachesis.Front

set_option maxHeartbeats 60000000
set_option maxRecDepth 200000

def drawVerify : String := include_str "../ptx/09v_draw_or_verify_verify.rn.ptx"
decode_kernel drawVerify

theorem drawVerify_certified : Certified drawVerify drawVerify.program :=
  ⟨drawVerify.decoded, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩⟩

theorem drawVerify_clean :
    drawVerify.program.body.all (isCleanDrawOp drawVerify.program.body.length) = true := by
  rw [drawVerify.body, List.length_map, List.length_range, List.all_map]
  decide +kernel

end SplitV
