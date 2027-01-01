import SplitVText.DrawSample

namespace SplitV
open Lachesis Lachesis.Front

set_option maxHeartbeats 40000000
set_option maxRecDepth 200000

/-- Raw unmarked `09s_draw_or_verify_sample.ptx` fixture for the Lachesis rounding
obstruction negative control (`warned.unfused = 1`, `¬ KernelClaim`). -/
def drawSampleRaw : String := include_str "../ptx/09s_draw_or_verify_sample.ptx"
decode_kernel drawSampleRaw

theorem drawSampleRaw_rounding_control :
    drawSampleRaw.program.warned.unfused = 1 ∧
    (∀ C, ¬ KernelClaim drawSampleRaw C) ∧
    drawSampleRaw.program.body = drawSample.program.body := by
  refine ⟨rfl, fun C => no_claim drawSampleRaw.decoded (by decide) C, ?_⟩
  rw [drawSampleRaw.body, drawSample.body]
  rfl

end SplitV
