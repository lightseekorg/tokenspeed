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


from __future__ import annotations

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.workspace import persistent_workspace_region


@triton.jit(do_not_specialize=["rows"])
def _gather_hidden(src, peers, rows, width, rank, BLOCK: tl.constexpr):
    peer = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    dst_row = rank * rows.to(tl.int64) + row
    value = tl.load(src + row * width + col, mask=col < width, other=0)
    dst = tl.load(peers + peer).to(tl.pointer_type(src.dtype.element_ty))
    tl.store(dst + dst_row * width + col, value, mask=col < width)


@triton.jit(do_not_specialize=["rows", "column"])
def _scatter_vocab(src, peers, rows, width, column, stride, BLOCK: tl.constexpr):
    peer = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    src_row = row + peer * rows.to(tl.int64)
    value = tl.load(src + src_row * width + col, mask=col < width, other=0)
    dst = tl.load(peers + peer).to(tl.pointer_type(src.dtype.element_ty))
    tl.store(dst + row * stride + column + col, value, mask=col < width)


class VocabProjection:
    """Return each column tile of a sharded BF16 head to its row owners."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        weight: torch.Tensor,
        max_rows: int,
    ) -> None:
        from tokenspeed_kernel.ops.communication._cuda.symmetric_memory import (
            empty_owned_symmetric,
        )

        self.handle = self.input_handle = None
        if weight.dtype != torch.bfloat16 or not weight.is_cuda or max_rows <= 0:
            raise ValueError("A BF16 CUDA shard and positive row capacity are required")
        self.world = group.size()
        self.rank = group.rank()
        self.shard, self.hidden = weight.shape
        self.vocab = self.shard * self.world
        device = weight.device
        with torch.inference_mode(False):
            self.gathered = empty_owned_symmetric(
                (self.world * max_rows, self.hidden), dtype=weight.dtype, device=device
            )
            self.output = empty_owned_symmetric(
                (max_rows, self.vocab), dtype=weight.dtype, device=device
            )
        with persistent_workspace_region():
            self.input_handle = symm.rendezvous(self.gathered, group=group)
            self.input_peers = torch.tensor(
                self.input_handle.buffer_ptrs, dtype=torch.int64, device=device
            )
            self.handle = symm.rendezvous(self.output, group=group)
            self.peers = torch.tensor(
                self.handle.buffer_ptrs, dtype=torch.int64, device=device
            )
        self.stream = torch.cuda.Stream(device=device)

    def __del__(self) -> None:
        # Release peer mappings before the owned allocation.
        self.handle = self.input_handle = None

    def try_project(
        self, local: torch.Tensor, weight: torch.Tensor, counts: list[int]
    ) -> torch.Tensor | None:
        """Gather uniform hidden rows and project each vocabulary shard in four tiles.

        Args:
            local: Local BF16 hidden rows.
            weight: Current local vocabulary shard.
            counts: Group-wide row counts in rank order.

        Returns:
            Full local logits borrowed until the next projection, or None for standard TP.
        """
        rows = counts[0]
        width, remainder = divmod(self.shard, 4)
        if (
            remainder
            or not 0 < rows <= self.output.shape[0]
            or any(count != rows for count in counts)
        ):
            return None
        if (
            local.shape != (rows, self.hidden)
            or local.dtype != self.gathered.dtype
            or local.device != self.gathered.device
            or weight.shape != (self.shard, self.hidden)
            or weight.dtype != local.dtype
            or weight.device != local.device
        ):
            raise ValueError("Invalid vocabulary projection layout")
        # The preceding projection's final barrier protects this input from early reuse.
        _gather_hidden[(self.world, rows, triton.cdiv(self.hidden, 1024))](
            local.contiguous(),
            self.input_peers,
            rows,
            self.hidden,
            self.rank,
            1024,
            num_warps=4,
        )
        # All peers have also consumed the previous output before publishing their inputs.
        self.input_handle.barrier(channel=0, timeout_ms=30000)
        gathered = self.gathered[: self.world * rows]
        main = torch.cuda.current_stream()
        # Keep GEMM storage live until all peer stores have joined the main stream.
        partials = []
        for col in range(0, self.shard, width):
            tile = torch.mm(gathered, weight[col : col + width].T)
            partials.append(tile)
            self.stream.wait_stream(main)
            with torch.cuda.stream(self.stream):
                _scatter_vocab[(self.world, rows, triton.cdiv(width, 1024))](
                    tile,
                    self.peers,
                    rows,
                    width,
                    self.rank * self.shard + col,
                    self.vocab,
                    1024,
                    num_warps=4,
                )
        main.wait_stream(self.stream)
        self.handle.barrier(channel=1, timeout_ms=30000)
        return self.output[:rows]
