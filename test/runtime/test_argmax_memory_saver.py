# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""GPU release/resume check for the gfx950 argmax, which keeps no memory of its own."""

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.memory_saver_gpu import (
    CHECK_NOT_APPLICABLE,
    ordinary_bytes,
    run_in_saver_child,
)

import pytest
import torch

register_cuda_ci(est_time=30, suite="runtime-1gpu")


def _check_argmax_holds_nothing_across_release(
    vocab: int, phases: tuple[tuple[int, ...], ...]
) -> None:
    """Release and resume around eager argmax calls of each phase's row counts."""
    import sys

    from tokenspeed_kernel.ops.sampling import argmax
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    selected = select_kernel(
        "sampling",
        "argmax",
        format_signature(logits=dense_tensor_format(torch.bfloat16)),
        solution=None,
        override=None,
    )
    if selected.name != "gluon_argmax_gfx950":
        sys.exit(CHECK_NOT_APPLICABLE)

    global_server_args_dict["enable_memory_saver"] = True
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    max_rows = max(rows for phase in phases for rows in phase)
    # The logits and the sampler's index buffer are the caller's persistent
    # tensors; the argmax itself must add nothing that outlives a call.
    with saver.named_region("executor_inputs"):
        generator = torch.Generator(device="cuda").manual_seed(vocab)
        logits = torch.randn(
            max_rows, vocab, dtype=torch.bfloat16, device="cuda", generator=generator
        )
        out = torch.empty(max_rows, dtype=torch.int32, device="cuda")
    reference = torch.argmax(logits.float(), dim=-1).cpu()

    def run(rows: int) -> torch.Tensor:
        argmax(logits[:rows], out=out[:rows], solution=None, override=None)
        return out[:rows].cpu().long()

    seen: list[int] = []
    # Each phase adds row counts (split tiers) first run after the previous
    # release and resume.
    for phase in phases:
        for rows in phase:
            torch.testing.assert_close(run(rows), reference[:rows], rtol=0, atol=0)
            seen.append(rows)
        for _ in range(3):
            torch.cuda.synchronize()
            pointers = (logits.data_ptr(), out.data_ptr())
            torch.cuda.empty_cache()
            saver.pause()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            assert ordinary_bytes() == 0, ordinary_bytes()
            saver.resume()
            assert (logits.data_ptr(), out.data_ptr()) == pointers
            for rows in seen:
                torch.testing.assert_close(run(rows), reference[:rows], rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="requires the gfx950 argmax kernels",
)
@pytest.mark.parametrize(
    "case",
    [
        # One split a row, then the 16-, 8- and 4-split tiers of a wide
        # vocabulary, the last two only after the first release and resume.
        "8192, ((1, 40),)",
        "248320, ((1, 8), (33, 64), (65, 256))",
    ],
    ids=["one-split", "split-tiers"],
)
def test_gfx950_argmax_holds_nothing_across_release(case: str) -> None:
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("requires a gfx950 device")
    run_in_saver_child(
        "test.runtime.test_argmax_memory_saver:"
        f"_check_argmax_holds_nothing_across_release({case})"
    )
