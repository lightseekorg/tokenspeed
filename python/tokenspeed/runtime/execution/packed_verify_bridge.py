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

"""Device CSR bridge around a fixed-width causal operator.

The inverse map avoids duplicate scatter destinations for graph tail padding.
Buffers belong to the caller's runtime memory region; methods never read device
scalars on the host. The fused operator and its state scratch remain unchanged.
"""

import torch


class PackedVerifyBridge:
    def __init__(self, batch_size, width, hidden_size, *, device, dtype):
        self.batch_size = batch_size
        self.width = width
        self.padded = torch.empty(
            (batch_size * width, hidden_size), device=device, dtype=dtype
        )
        self.residual = torch.empty_like(self.padded)
        self.columns = torch.arange(width, device=device)[None, :]

    def scatter(self, packed, layout, *, residual=False):
        batch = layout.query_start_loc.numel() - 1
        out = (self.residual if residual else self.padded)[: batch * self.width]
        indices = layout.scatter_rows
        if indices is None:
            indices = (
                (layout.query_start_loc[:-1, None] + self.columns)
                .flatten()
                .clamp_max(packed.shape[0] - 1)
            )
        # Padding is a causal suffix and cannot be committed beyond q_r.
        # It may contain arbitrary values; direct out avoids a mask/copy per layer.
        torch.index_select(packed, 0, indices, out=out)
        return out

    @staticmethod
    def gather(padded, layout):
        values = padded.index_select(0, layout.source_rows)
        return torch.where(layout.live_rows[:, None], values, 0)

    def scatter_pair(self, hidden, residual, layout):
        """Move both KDA inputs in one device task; causal padding is arbitrary."""
        if hidden.device.type != "npu":
            return self.scatter(hidden, layout), (
                None
                if residual is None
                else self.scatter(residual, layout, residual=True)
            )
        from tokenspeed.runtime.execution.packed_verify_kernels import map_pair

        rows = (layout.query_start_loc.numel() - 1) * self.width
        out = self.padded[:rows]
        out_residual = self.residual[:rows] if residual is not None else None
        map_pair(hidden, residual, out, out_residual, layout.scatter_rows)
        return out, out_residual

    @staticmethod
    def gather_pair(hidden, residual, layout):
        """Gather both outputs and apply the live mask in one device task."""
        if hidden.device.type != "npu":
            return PackedVerifyBridge.gather(hidden, layout), PackedVerifyBridge.gather(
                residual, layout
            )
        from tokenspeed.runtime.execution.packed_verify_kernels import map_pair

        out = hidden.new_empty((layout.query_capacity, hidden.shape[1]))
        out_residual = torch.empty_like(out)
        map_pair(
            hidden, residual, out, out_residual, layout.source_rows, layout.live_rows
        )
        return out, out_residual
