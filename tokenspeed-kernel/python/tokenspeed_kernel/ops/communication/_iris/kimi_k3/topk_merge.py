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

"""K3.1's KVP decode top-k gather-merge: every rank's owned share of the
global top-2048 from every rank's local candidate scores, in one launch."""

import torch
from tokenspeed_kernel.ops.communication._iris import IrisGroup, allocation_bytes
from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
from tokenspeed_kernel.platform import current_platform


class IrisTopkGatherMerge:
    """Own one group's mailboxes of the gather-merge
    (``gluon_dsa_topk_gather_merge_gfx950``) for up to ``max_rows`` rows, each
    with up to ``rider_bytes`` of rider.

    Every rank makes the same calls with the same rows, in one stream order.
    """

    @staticmethod
    def supported(world_size: int) -> bool:
        """Whether the kernel serves a group of ``world_size`` ranks."""
        return current_platform().is_cdna4 and world_size in (2, 4, 8)

    @staticmethod
    def packets_cover_topk(world_size: int, topk: int) -> bool:
        """Whether ``world_size`` ranks' packets together hold ``topk`` keys.
        With fewer, long rows take the whole-row round, which costs more than
        the gathered selection, so neither :meth:`serves` nor a state's
        builder takes the merge."""
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.topk_gather_merge import (
            packets_cover_topk,
        )

        return packets_cover_topk(ranks=world_size, topk=topk)

    @staticmethod
    def max_rows_for(max_rows: int, topk: int) -> int:
        """The rows a state for calls of up to ``max_rows`` rows of top-``topk``
        candidates holds: the kernel's row cap at most, zero for another
        top-k. Rows past it keep the gathered selection."""
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.topk_gather_merge import (
            MAX_ROWS,
            TOPK,
        )

        return min(max_rows, MAX_ROWS) if topk == TOPK else 0

    @staticmethod
    def heap_bytes(max_rows: int, world_size: int, rider_bytes: int) -> int:
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.topk_gather_merge import (
            mailbox_words,
        )

        return allocation_bytes(
            (mailbox_words(max_rows, world_size, rider_bytes),), torch.int32
        )

    def __init__(self, peers: IrisGroup, max_rows: int, rider_bytes: int):
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.topk_gather_merge import (
            MAX_ROWS,
            mailbox_words,
        )

        if (
            not self.supported(peers.world_size)
            or not 1 <= max_rows <= MAX_ROWS
            or rider_bytes < 0
        ):
            raise ValueError(
                f"unsupported Iris top-k gather-merge: world={peers.world_size}, "
                f"max_rows={max_rows}, rider_bytes={rider_bytes}"
            )
        self.peers = peers
        self.max_rows = max_rows
        self.rider_bytes = rider_bytes
        self.mailbox = peers.ctx.zeros(
            (mailbox_words(max_rows, peers.world_size, rider_bytes),),
            dtype=torch.int32,
        )
        # The call count, then the current call's finished programs.
        self.calls = torch.zeros((2,), dtype=torch.int32, device=peers.device)
        self._policy = iris_arch_policy()

    def serves(self, rows: int, topk: int, rider_bytes: int) -> bool:
        """Whether :meth:`select` takes ``rows`` rows of top-``topk``
        candidates, each with ``rider_bytes`` of rider (a multiple of 4).
        Host values only, the same on every rank."""
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.topk_gather_merge import (
            topk_gather_merge_supported,
        )

        return (
            rows <= self.max_rows
            and rider_bytes <= self.rider_bytes
            and rider_bytes % 4 == 0
            and topk_gather_merge_supported(
                ranks=self.peers.world_size, rows=rows, topk=topk
            )
            # Else long rows take the whole-row round, costlier than the gather.
            and self.packets_cover_topk(self.peers.world_size, topk)
        )

    def select(
        self,
        scores: torch.Tensor,
        positions: torch.Tensor,
        local_page_table: torch.Tensor,
        query_requests: torch.Tensor,
        *,
        page_size: int,
        out: torch.Tensor,
        lens_out: torch.Tensor,
        rider: torch.Tensor | None = None,
        gathered_rider: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """This rank's share of the global top-k over every rank's
        ``scores``, as ``dsa_select_owned_candidates`` gives it from the
        gathered scores, into ``out`` and ``lens_out``; every rank's
        ``rider`` rows into ``gathered_rider``, as an all-gather lands them."""
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.topk_gather_merge import (
            launch_gluon_dsa_topk_gather_merge_gfx950,
        )

        return launch_gluon_dsa_topk_gather_merge_gfx950(
            scores,
            positions,
            local_page_table,
            query_requests,
            mailbox=self.mailbox,
            calls=self.calls,
            heaps=self.peers.addresses[: self.peers.world_size],
            rank=self.peers.rank,
            page_size=page_size,
            max_rows=self.max_rows,
            rider_bytes=self.rider_bytes,
            signal_store=self._policy.peer_signal_store,
            wait_stores=self._policy.wait_stores,
            out=out,
            lens_out=lens_out,
            rider=rider,
            gathered_rider=gathered_rider,
        )
