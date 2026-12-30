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

"""What ``guarded_memory.py`` gives the kernel tests: whole copies of the
operands, and a fault at the first address outside of them."""

import multiprocessing
from dataclasses import dataclass

import pytest
import torch
from utils import is_amd

if not is_amd():
    pytest.skip("AMD GPU is required", allow_module_level=True)

from guarded_memory import GuardedMemory, tensor_at  # noqa: E402

DEVICE = torch.device("cuda", 0)
COUNT = 1000


@dataclass(frozen=True)
class _Operands:
    weights: dict[str, torch.Tensor]
    banks: tuple[torch.Tensor, ...]
    eps: float


@pytest.mark.parametrize("place", ["start", "end"])
def test_copies_hold_the_values_of_nested_operands(place):
    fp8 = torch.randn(3, 5, device=DEVICE).to(torch.float8_e4m3fn)
    # More than one page, so that a copy crosses the pages of its mapping.
    bank = torch.arange(3 << 20, device=DEVICE, dtype=torch.int32).view(3, -1)
    operands = _Operands({"fp8": fp8}, (bank,), 1e-5)
    copies = GuardedMemory(DEVICE, place=place).copy(operands)
    assert copies.eps == operands.eps
    for got, want in (
        (copies.weights["fp8"], fp8),
        (copies.banks[0], bank),
    ):
        assert got.data_ptr() != want.data_ptr()
        assert (got.dtype, got.shape) == (want.dtype, want.shape)
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))


def _read(place: str, first: int, log: str) -> None:
    """Sum ``COUNT`` words from word ``first`` of a guarded tensor on the GPU,
    after its own words, and log each sum that comes back."""
    values = torch.arange(COUNT, device=DEVICE, dtype=torch.int32)
    guarded = GuardedMemory(DEVICE, place=place).copy(values)
    for start in (0, first):
        address = guarded.data_ptr() + 4 * start
        words = tensor_at(address, (COUNT,), torch.int32, DEVICE)
        total = int(words.sum())
        with open(log, "a") as lines:
            lines.write(f"{start} {total}\n")


@pytest.mark.parametrize("place, first", [("end", 1), ("start", -1)])
def test_a_word_outside_of_a_copy_faults(tmp_path, place, first):
    log = tmp_path / "sums"
    # The fault stops the process that reads.
    reader = multiprocessing.get_context("spawn").Process(
        target=_read, args=(place, first, str(log))
    )
    reader.start()
    reader.join()
    assert log.read_text() == f"0 {COUNT * (COUNT - 1) // 2}\n"
    assert reader.exitcode != 0
