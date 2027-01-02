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


"""Run the audited nonpersistent FI replay body with page-indexed state TMA."""

import cutlass
from cutlass import cute
from cutlass.cute.nvgpu import cpasync
from flashinfer.gdn_kernels.gdn_replay_mtp_umma_rubin import GdnReplayMtpUmmaRubin
from tokenspeed_kernel.thirdparty.flashinfer.gdn_compat import _clone_function

# Both audited replay kernels have the same operands after removing self
# and the trailing TMA descriptors. Nonpersistent replay leaves row_order free.
_STATE_IDX = 7
_ROW_ORDER = 13


def _offset(info, delta):
    # Only the coordinate tensor changes. TMA applies the physical page
    # stride from the descriptor, including for offsets beyond 2 GiB.
    coords = cute.domain_offset((delta, 0, 0, (0, 0)), info.tma_tensor)
    return cpasync.TmaInfo(info.atom, coords, info.smem_layout)


class _GroupSlots:
    """Feed missing group pages into FI's existing negative-slot guard."""

    def __init__(self, slots, pages):
        self.slots = slots
        self.pages = pages

    def __getitem__(self, row):
        return self.slots[row] | -cutlass.Int32(self.pages[row] <= 0)


class _PackedSlot:
    """Extract the signed execution slot at FI's normal cursor load."""

    def __init__(self, slots, bits):
        self.slots = slots
        self.bits = bits

    def __getitem__(self, row):
        return self.slots[row] >> self.bits


class _PageCoordinates:
    """Substitute the packed physical page only on the TMA issue path."""

    def __init__(self, tensor, slots, row, bits):
        self.tensor = tensor
        self.slots = slots
        self.row = row
        self.bits = bits

    def __getitem__(self, index):
        page = self.slots[self.row] & ((1 << self.bits) - 1)
        return self.tensor[(page, *index[1:])]


def _page(info, slots, row, bits):
    return cpasync.TmaInfo(
        info.atom, _PageCoordinates(info.tma_tensor, slots, row, bits), info.smem_layout
    )


@cute.kernel
def _paged_kernel(
    owner: cutlass.Constexpr,
    body: cutlass.Constexpr,
    args,
    tma_ld: cpasync.TmaInfo,
    tma_st: cpasync.TmaInfo,
):
    # Nonpersistent grid, row scheduling disabled. FI uses state_idx for
    # both the ring and the TMA slice. Rebase only the latter so indexing
    # it by slot lands on the live page. Negative slots still skip in FI.
    row = cute.arch.block_idx()[1]
    slots, pages = args[_STATE_IDX], args[_ROW_ORDER]
    if cutlass.const_expr(owner.packed_page_bits is not None):
        # Keep the cursor load at FI's own issue point. Fetching the word
        # here moves it ahead of the descriptor prefetch and entry loads.
        bits = owner.packed_page_bits
        indices = _PackedSlot(slots, bits)
        load = _page(tma_ld, slots, row, bits)
        store = _page(tma_st, slots, row, bits)
    else:
        # Do not serialize FI's descriptor prefetch behind a page guard.
        delta = pages[row] - slots[row]
        indices = _GroupSlots(slots, pages)
        load = _offset(tma_ld, delta)
        store = _offset(tma_st, delta)
    inputs = (*args[:_STATE_IDX], indices, *args[_STATE_IDX + 1 :])
    body(owner, *inputs, load, store)


def _adapt(kernel):
    body = cute.jit(_clone_function(kernel))

    def launch(self, *args):
        return _paged_kernel(self, body, args[:-2], args[-2], args[-1])

    return launch


class PagedGdnReplay(GdnReplayMtpUmmaRubin):
    """Use the unused row_order operand to carry live pages by batch row."""

    def __init__(self, *args, packed_page_bits: int | None, **kwargs):
        super().__init__(*args, **kwargs)
        self.packed_page_bits = packed_page_bits

    kernel = _adapt(GdnReplayMtpUmmaRubin.kernel)
    kernel_early = _adapt(GdnReplayMtpUmmaRubin.kernel_early)
