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

"""The Kimi-K3 decode chain's split shared-expert down rows (``SharedDown``).

Split batches run the shared expert's down projection beside the routed experts,
on the SMs their grid leaves. CTA i takes the 64-row tiles i, i + CTAs, ... and
sums each tile's K blocks in one order, so the rows it pushes must be the same
bits at every CTA count. One TP8 rank's down shard runs on one GPU; its eight
reduce-scatter peers are slices of one buffer.
"""

from __future__ import annotations

import pytest
import torch


def _is_blackwell() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability(0)[0] == 10
    )


pytestmark = pytest.mark.skipif(not _is_blackwell(), reason="requires NVIDIA sm100+")

TP, HIDDEN = 8, 7168
SHARED_RANK = 6144 // TP
PARITY, RANK = 1, 5


def _randn(*shape: int, std: float, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, device="cuda", generator=g) * std).bfloat16()


def _push(h: torch.Tensor, maps: torch.Tensor, ctas: int) -> torch.Tensor:
    """Every peer's RS mailbox after ``SharedDown`` on ``ctas`` CTAs pushed ``h``'s
    down rows (unwritten slots stay NaN)."""
    from cutlass import Int32
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.common.host import (
        stream,
        to_cute,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.moe.shared import (
        compile_down,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.moe.tail_runtime import CAP

    shape = (TP, 3 * TP * CAP, HIDDEN // TP)
    mailboxes = torch.full(shape, float("nan"), dtype=torch.bfloat16, device="cuda")
    pointers = [mailbox.data_ptr() for mailbox in mailboxes]
    peers = torch.tensor(pointers, dtype=torch.int64, device="cuda")
    code = compile_down(TP, h.shape[0], torch.cuda.current_device(), ctas)
    box = (Int32(PARITY), Int32(RANK), Int32(CAP))
    code(to_cute(h), to_cute(maps, 64), to_cute(peers, 16), *box, stream(h.device))
    torch.cuda.synchronize()
    return mailboxes


@pytest.mark.parametrize("batch", (16, 32, 64))
def test_down_rows_are_the_same_bits_at_every_cta_count(batch: int) -> None:
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.moe.shared import (
        weight_maps,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.moe.tail_runtime import CAP

    gate_up = _randn(2 * SHARED_RANK, HIDDEN, std=0.02, seed=1)
    down = _randn(HIDDEN, SHARED_RANK, std=0.02, seed=2)
    h = _randn(batch, SHARED_RANK, std=1.0, seed=3 + batch)
    maps = weight_maps(gate_up, down)
    one = _push(h, maps, 1)
    slot = (PARITY * TP + RANK) * CAP
    rows = one[:, slot : slot + batch].transpose(0, 1).reshape(batch, HIDDEN)
    expected = (h.float() @ down.float().T).bfloat16()
    torch.testing.assert_close(rows, expected, rtol=2**-7, atol=1e-6)
    # A tuned count, the 8 SMs the experts' grid leaves, one 64-row tile per CTA.
    for ctas in (3, 8, 112):
        other = _push(h, maps, ctas)
        assert torch.equal(other.view(torch.int16), one.view(torch.int16)), ctas
