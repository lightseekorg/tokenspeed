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

"""Publish and fetch immutable HBM Engram shards with DeepEP-Ascend."""

import torch
import torch.distributed as dist
from deep_ep import EngramBuffer


def deep_ep_publish_engram_shard(
    group, device, weight, scale, *, rows, columns, capacity
):
    """Copy this rank's checkpoint shard into the peer-visible native buffer."""
    local_rows, width = weight.shape
    if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.uint8:
        raise TypeError("Engram shards require E4M3 weights and UE8M0 scale bytes")
    if width % 64 or scale.shape != (local_rows, width // 32):
        raise ValueError("Engram requires two group-32 scales per native int16 pack")
    if not 0 < rows <= torch.iinfo(torch.int32).max or columns < 1 or capacity < 1:
        raise ValueError("Invalid Engram fetch geometry")
    shape = ([local_rows], width, capacity, columns, weight.dtype, width // 64)
    recv_bytes, storage_bytes = EngramBuffer.get_storage_size_hint(group, *shape)
    qps, depth, restrict = EngramBuffer.get_theoretical_config(
        group, 1, capacity, columns
    )
    buffer = EngramBuffer(
        group,
        num_gpu_bytes=recv_bytes,
        num_rdma_storage_bytes=storage_bytes,
        num_allocated_qps=qps,
        qp_depth=depth,
        restrict_rd_atomic=restrict,
        use_cpu_rdma_storage=False,
        allow_hybrid_mode=False,
    )
    if buffer.num_scaleup_ranks != group.size():
        raise ValueError("Ascend Engram shards must share one scale-up domain")
    buffer.set_config(*shape)
    packed = scale.contiguous().view(torch.int16).to(device)
    all_scales = packed.new_empty((group.size() * local_rows, width // 64))
    dist.all_gather_into_tensor(all_scales, packed, group=group)
    buffer.write([weight.contiguous().to(device)], sfs=[all_scales])

    return _EngramShard(buffer, rows, columns, width, capacity)


class _EngramShard:
    def __init__(self, buffer, rows, columns, width, capacity):
        self.buffer = buffer
        self.rows = rows
        self.columns = columns
        self.width = width
        self.capacity = capacity

    def _chunk(self, ids):
        valid = (ids >= 0) & (ids < self.rows)
        native_ids = ids.masked_fill(~valid, 0).int().contiguous().unsqueeze(0)
        (hook,) = self.buffer.fetch(native_ids, use_tma_aligned_col_major_sf=False)
        codes, scales = hook()
        # The next fetch reuses native receive storage. Materialize each chunk
        # and zero invalid lanes before handing either tensor to the caller.
        mask = ~valid.unsqueeze(-1)
        codes = (
            codes.view(torch.int8).reshape(*ids.shape, self.width).masked_fill(mask, 0)
        )
        scales = scales.reshape(*ids.shape, self.width // 64).masked_fill(mask, 0x7F7F)
        return codes.view(torch.float8_e4m3fn), scales

    def fp8_rows(self, indices):
        if (
            indices.dtype not in (torch.int32, torch.int64)
            or indices.shape[-1] != self.columns
        ):
            raise ValueError("Expected integer Engram IDs with one row per token")
        flat = indices.reshape(-1, self.columns)
        if flat.size(0) == 0:
            return (
                torch.empty(
                    (*indices.shape, self.width),
                    device=indices.device,
                    dtype=torch.float8_e4m3fn,
                ),
                torch.empty(
                    (*indices.shape, self.width // 64),
                    device=indices.device,
                    dtype=torch.int16,
                ),
            )
        if flat.size(0) <= self.capacity:
            codes, scales = self._chunk(flat)
        else:
            chunks = [self._chunk(ids) for ids in flat.split(self.capacity)]
            codes = torch.cat([codes.view(torch.uint8) for codes, _ in chunks]).view(
                torch.float8_e4m3fn
            )
            scales = torch.cat([scales for _, scales in chunks])
        return codes.reshape(*indices.shape, self.width), scales.reshape(
            *indices.shape, self.width // 64
        )

    def __call__(self, indices):
        codes, scales = self.fp8_rows(indices)
        exp = scales.view(torch.uint8).int()
        bits = torch.where(exp == 0, 0x00400000, exp << 23)
        factors = bits.view(torch.float32).masked_fill(exp == 255, float("nan"))
        return (
            (codes.float().unflatten(-1, (-1, 32)) * factors.unsqueeze(-1))
            .flatten(-2)
            .bfloat16()
        )
