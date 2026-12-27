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

"""A DSpark greedy Markov walk over a vocabulary shard, every step in one launch."""

import torch
from tokenspeed_kernel.ops.communication._iris import IrisGroup
from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
from tokenspeed_kernel.platform import current_platform


class IrisMarkovWalk:
    """Own one group's board and this rank's slots of the one-launch walk.

    A walk launch takes every greedy step of a vocab-sharded DSpark Markov
    walk: its programs post their keys of a step to this rank's slots, and
    program 0 stores the rows' best on every rank's board, where every
    program reads the step's keys of every rank. Board pairs are tagged with
    the group's count of steps, which every launch advances, so no launch
    clears the board; the slots end each launch at zero. Every rank makes
    the same calls, with the same rows and steps, in one stream order.

    Waits are fail-stop: one that outlasts ``timeout_ns`` stops the launch
    with a memory fault, which fails the process, so a stalled peer never
    hangs the rank and no unfinished step hands out tokens.
    """

    @staticmethod
    def supported_rows(world_size: int, columns: int, markov_rank: int) -> int:
        """Most rows one launch takes over a ``columns``-wide shard of a
        Markov head of rank ``markov_rank``, exchanging keys over
        ``world_size`` ranks; 0 when no launch takes the walk on this
        device."""
        if not current_platform().is_cdna4:
            return 0
        from tokenspeed_kernel_amd.ops.gfx950.sampling.draft_markov import (
            WALK_MAX_ROWS,
            supports_gluon_draft_markov_walk_gfx950,
        )

        if not supports_gluon_draft_markov_walk_gfx950(
            WALK_MAX_ROWS, columns, markov_rank, world_size
        ):
            return 0
        return WALK_MAX_ROWS

    def __init__(
        self, peers: IrisGroup, columns: int, markov_rank: int, timeout_ns: int
    ):
        from tokenspeed_kernel_amd.ops.gfx950.sampling.draft_markov import (
            walk_board_shape,
            walk_slot_words,
        )

        self.max_rows = self.supported_rows(peers.world_size, columns, markov_rank)
        if self.max_rows == 0 or timeout_ns <= 0:
            raise ValueError(
                f"unsupported Iris Markov walk: world={peers.world_size}, "
                f"columns={columns}, markov_rank={markov_rank}, "
                f"timeout_ns={timeout_ns}"
            )
        self.peers = peers
        self.columns = columns
        self.timeout_ns = timeout_ns
        self.board = peers.ctx.zeros(
            walk_board_shape(peers.world_size), dtype=torch.int64
        )
        self.calls = peers.ctx.zeros((1,), dtype=torch.int32)
        # Rank-local, but in the heap with the board: the walk's state shares
        # the communication buffers' lifecycle.
        self.slots = peers.ctx.zeros((walk_slot_words(columns),), dtype=torch.int64)
        self._signal_store = iris_arch_policy().peer_signal_store

    def run(
        self,
        block_logits: torch.Tensor,
        anchors: torch.Tensor,
        embedding: torch.Tensor,
        projection: torch.Tensor,
        *,
        vocab_start: int,
        tokens_out: torch.Tensor,
    ) -> torch.Tensor:
        """Run every step of a walk; see ``iris_markov_walk``."""
        from tokenspeed_kernel_amd.ops.gfx950.sampling.draft_markov import (
            launch_gluon_draft_markov_walk_gfx950,
        )

        steps, rows, columns = block_logits.shape
        if not 0 < rows <= self.max_rows or columns > self.columns:
            raise ValueError(
                f"Iris Markov walk prepared for {self.max_rows} rows of "
                f"{self.columns} columns; got {rows} rows of {columns}"
            )
        world_size = self.peers.world_size
        return launch_gluon_draft_markov_walk_gfx950(
            block_logits,
            anchors,
            embedding,
            projection,
            vocab_start,
            self.slots.view(torch.uint64),
            tokens_out,
            board=self.board,
            calls=self.calls,
            heaps=self.peers.addresses[:world_size],
            rank=self.peers.rank,
            signal_store=self._signal_store,
            timeout_ns=self.timeout_ns,
        )
