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

"""The KVP8 decode query, projected, gathered and absorbed in one launch."""

from __future__ import annotations

import torch
from tokenspeed_kernel.platform import current_platform


class DcpQueryGather:
    """Project and gather a KVP8 query, then absorb every rank's heads.

    Every rank projects its normalized query through Q_B, pushes the projected
    blocks, and absorbs them through the group's replicated W_UK.

    Construction is collective over ``cpu_group`` (the KVP group's gloo
    process group), before graph capture. Every rank of the group then makes
    the same calls with the same row counts, in the same order on one stream;
    the epoch lives on the device, so captured graphs replay it.

    Attributes:
        buffers: Underlying peer-visible Gluon buffers and device epochs.
    """

    def __init__(
        self, cpu_group, rank: int, world_size: int, device: torch.device
    ) -> None:
        """Collectively construct the KVP query gather before graph capture.

        Args:
            cpu_group: CPU process group containing every KVP rank.
            rank: This rank's index in the group.
            world_size: Number of ranks; the fused implementation requires 8.
            device: Device on which this rank allocates its buffers.
        """
        if not current_platform().is_cdna4:
            raise ValueError("the DCP query gather runs on CDNA4")
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.query_gather_gluon import (
            GluonQueryGatherBuffers,
        )

        self.buffers = GluonQueryGatherBuffers(cpu_group, rank, world_size, device)

    @property
    def rank(self) -> int:
        """This rank's index in the KVP group."""
        return self.buffers.rank

    @property
    def world_size(self) -> int:
        """The number of ranks in the KVP group."""
        return self.buffers.world

    def serves_fused(self, q_norm: torch.Tensor) -> bool:
        """Whether :meth:`gather_fused` serves these normalized query rows.

        The host-only result is the same on every rank; supported rows use the
        fused path instead of projecting Q_B before the score-gather rider.
        """
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (
            query_gather_gluon as fused,
        )

        return (
            q_norm.device == self.buffers.state.device
            and q_norm.dim() == 2
            and 0 < q_norm.shape[0] <= fused.MAX_ROWS
            and q_norm.shape[1] == fused.Q_LORA
            and q_norm.dtype == torch.bfloat16
            and q_norm.stride(1) == 1
            and q_norm.stride(0) % 8 == 0
        )

    def gather_fused(
        self,
        q_a: torch.Tensor,
        packed_q_b: torch.Tensor,
        packed_w_uk: torch.Tensor,
        *,
        latent: torch.Tensor | None = None,
        kv_buffer: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
        write_mask: torch.Tensor | None = None,
        sanitize: bool,
    ) -> torch.Tensor:
        """Project, gather and absorb normalized query rows in one launch.

        Args:
            q_a: Normalized BF16 query rows, ``[rows, 1536]``.
            packed_q_b: This rank's ``[2304, 1536]`` Q_B weight in
                :meth:`pack_fused_weights`' producer order.
            packed_w_uk: Every rank's contiguous BF16 W_UK heads,
                ``[world_size * 12, 512, 128]``.
            latent: Optional BF16 ``[rows, 576]`` latent rows to write to the
                paged FP8 cache in the same launch.
            kv_buffer: With ``latent``, the FP8 ``[pages, page_size, 576]``
                cache receiving the rows.
            slots: With ``latent``, one flattened cache slot per row.
            write_mask: With ``latent``, optional row mask; false rows are not
                written.
            sanitize: Whether a latent write replaces NaNs with zero and
                clamps values to the cache dtype's finite range. It has no
                effect when ``latent`` is None.

        Returns:
            The rank-major FP8 E4M3 query,
            ``[world_size, rows, 12, 576]``, with each head holding its
            absorbed 512 NoPE columns followed by 64 RoPE columns.
        """
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (
            query_gather_gluon as fused,
        )

        out = torch.empty(
            (
                self.world_size,
                q_a.shape[0],
                fused.HEADS,
                fused.OUT_HEAD,
            ),
            dtype=torch.float8_e4m3fn,
            device=q_a.device,
        )
        latent_write = None
        if latent is not None:
            max_finite = min(
                torch.finfo(latent.dtype).max, torch.finfo(kv_buffer.dtype).max
            )
            latent_write = fused.LatentWrite(
                latent, kv_buffer, slots, write_mask, sanitize, max_finite
            )
        return fused.launch_gluon_dsa_query_gather_gfx950(
            self.buffers,
            q_a,
            packed_q_b,
            packed_w_uk,
            out,
            latent_write=latent_write,
        )

    @staticmethod
    def pack_fused_weights(
        q_b_weight: torch.Tensor, w_uk: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack the Q_B and replicated W_UK weights at load time.

        Args:
            q_b_weight: This rank's BF16 Q_B weight ``[2304, 1536]``.
            w_uk: Rank-major BF16 W_UK heads ``[96, 512, 128]``.

        Returns:
            The contiguous Q_B weight in the fused kernel's producer order,
            still ``[2304, 1536]``, and contiguous rank-major W_UK heads,
            still ``[96, 512, 128]``.
        """
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.query_gather_gluon import (
            pack_q_b,
        )

        return pack_q_b(q_b_weight.contiguous()), w_uk.contiguous()
