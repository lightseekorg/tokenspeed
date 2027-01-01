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

"""Directed draws shared by dense chain sampling tests."""

from dataclasses import dataclass

import torch
from tokenspeed_kernel.platform import current_platform


def crossing_tile_weights(device: str, *, increment: float) -> torch.Tensor:
    # The first five weights sum to exactly 0.5. The sixth crosses the
    # draw, and the final three weights keep the FP32 row normalized.
    return torch.tensor(
        [
            0.5 - 2.0**-25,
            2.0**-25 - 2.0**-49,
            2.0**-49 - 2.0**-54,
            2.0**-55,
            2.0**-55,
            increment,
            0.5 - 2.0**-25,
            2.0**-25 - 2.0**-49,
            2.0**-49 - increment,
        ],
        dtype=torch.float32,
        device=device,
    )


@dataclass(frozen=True)
class TailDraws:
    target: torch.Tensor
    draft: torch.Tensor
    candidates: torch.Tensor
    slots: torch.Tensor
    coins: torch.Tensor
    positions: torch.Tensor
    expected: torch.Tensor


def chain_tail_draws(
    device: str, *, fixed_coin: bool, crossing_ids: tuple[int, int, int]
) -> TailDraws:
    """Alternate immediate rejection and a bonus after all seven drafts."""
    tail_rows, width, vocab = 128, 8, 163840
    # All devices get a resolvable crossing. Hopper also reproduces the
    # scan miss where the tile sum rounds up but every prefix rounds down.
    # Below half an FP64 ULP, another reduction order can round both down.
    increments = [2.0**-50]
    if current_platform().is_hopper:
        increments.append(3 * 2.0**-56)
    bs = tail_rows + 2 + 2 * len(increments) + 3
    rows = torch.arange(bs, device=device)
    slots = (rows % 2).int()
    positions = slots.long() * (width - 1)
    slots[-3] = 3
    slots[-2:] = 2
    positions[-3:] = 0
    candidates = torch.full((bs, width), 6, dtype=torch.int32, device=device)
    draft = torch.zeros((4, width, vocab), dtype=torch.float32, device=device)
    draft[:, :, 6] = 1.0
    target = torch.zeros((bs, width, vocab), dtype=torch.float32, device=device)
    target[:, :, 6] = 1.0
    target[rows, positions, 6] = 0.0

    # Near 1, a single FP32 ULP spans about 1,016 tokens. Shift the head
    # instead of the coin when the backend draws its own uniform samples.
    start, size = 16384, 131072
    step = 2.0**-24
    mass = (tail_rows + 1) * step
    tail = rows[:tail_rows]
    inside = (tail + 1).float() * step
    coins = torch.full((bs,), 0.5, device=device)
    if not fixed_coin:
        coins[:tail_rows] = 1.0 - mass + inside
    head = coins[:tail_rows] - inside
    target[tail, positions[:tail_rows], 0] = head
    target[tail, positions[:tail_rows], start : start + size] = mass / size
    target[tail, positions[:tail_rows], -1] = 1.0 - head - mass
    # Strictly greater inverse CDF, computed in integer units of step / size.
    expected = start + torch.arange(1, tail_rows + 1) * size // (tail_rows + 1)

    # In FP32, 0.5 + 2^-26 rounds to 0.5, skipping token 1.
    pair = rows[tail_rows : tail_rows + 2]
    target[pair, positions[pair], :4] = torch.tensor(
        [0.5, 2.0**-26, 0.5 - 2.0**-25, 2.0**-26], device=device
    )
    ids = torch.tensor([0, 1, 2, *crossing_ids, 5000, 5001, 5002], device=device)
    for i, increment in enumerate(increments):
        begin = tail_rows + 2 + 2 * i
        pair = rows[begin : begin + 2, None]
        target[pair, positions[pair], ids] = crossing_tile_weights(
            device, increment=increment
        )

    # A nonempty Q62 row can still give the wrong result. For coin 0.5
    # the exact draw lands just after token 5000, but truncating the three
    # weights to [2^21, 0, 2^21 - 1] ticks would select token 5000.
    target[-3, 0, :2] = draft[3, 0, :2] = torch.tensor(
        [1.0 - 2.0**-24, 2.0**-24 - 2.0**-40], device=device
    )
    draft[3, 0, 6] = 2.0**-40
    target[-3, 0, [5000, 9000, vocab - 2]] = torch.tensor(
        [2.0**-41, 2.0**-64, 2.0**-41 - 2.0**-64], device=device
    )

    # Exact unit-mass laws share all but 2^-100. A fixed scale can erase
    # the residual, and clamping both weights to one unit loses the 3:1 ratio.
    cuts = [0, 24, 48, 72, 96, 100]
    common = torch.tensor(
        [2.0**-a - 2.0**-b for a, b in zip(cuts, cuts[1:])], device=device
    )
    target[-2:, 0, :5] = draft[2, 0, :5] = common
    draft[2, 0, 6] = 2.0**-100
    target[-2:, 0, [5000, vocab - 2]] = (
        torch.tensor([[3.0, 1.0], [1.0, 3.0]], device=device) * 2.0**-102
    )
    extra = (
        [1, 1] + [crossing_ids[-1]] * (2 * len(increments)) + [9000, 5000, vocab - 2]
    )
    expected = torch.cat((expected, torch.tensor(extra))).int()
    return TailDraws(
        target, draft, candidates, slots, coins, positions.int().cpu(), expected
    )
