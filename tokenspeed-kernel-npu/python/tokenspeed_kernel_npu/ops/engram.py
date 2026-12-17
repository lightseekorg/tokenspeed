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
from tokenspeed_kernel_npu._triton import tl, triton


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


@triton.jit(do_not_specialize=["N", "S0", "S1", "ROWS"])
def _engram_fetch_ids(
    Ids, Native, N, S0, S1, ROWS, COLS: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(Ids + i // COLS * S0 + i % COLS * S1, i < N, 0)
    tl.store(Native + i, tl.where((v >= 0) & (v < ROWS), v, 0).to(tl.int32), i < N)


@triton.jit(
    do_not_specialize=["N", "ROWS", "S0", "S1", "C0", "C1", "C2", "F0", "F1", "F2"]
)
def _engram_fetch_output(
    Ids,
    Codes,
    Scales,
    Out,
    OutSF,
    N,
    ROWS,
    S0,
    S1,
    C0,
    C1,
    C2,
    F0,
    F1,
    F2,
    COLS: tl.constexpr,
    W: tl.constexpr,
    BR: tl.constexpr,
    BW: tl.constexpr,
    PACKED: tl.constexpr,
):
    # Fetch aliases DeepEP's receive storage. Copy valid rows and fill invalid
    # rows directly into their final chunk of caller-owned storage.
    h = tl.arange(0, BW)
    sf = tl.arange(0, BW // 64)
    for tile in range(
        tl.program_id(0).to(tl.int64), tl.cdiv(N.to(tl.int64), BR), tl.num_programs(0)
    ):
        r = tile * BR + tl.arange(0, BR)
        tok, col = r // COLS, r % COLS
        ids = tl.load(Ids + tok * S0 + col * S1, r < N, -1)
        live = (r < N) & (ids >= 0) & (ids < ROWS)
        for chunk in range(tl.cdiv(W, BW)):
            x = chunk * BW + h
            f = chunk * (BW // 64) + sf
            if PACKED:
                cp = r * W
                sp = r * (W // 64)
                channel, group = x, f
            else:
                cp = tok * C0 + col * C1
                sp = tok * F0 + col * F1
                channel, group = x.to(tl.int64) * C2, f.to(tl.int64) * F2
            # DeepEP fetched row zero even for invalid IDs, so all live receive
            # addresses are safe. Bulk-load first; apply validity in registers.
            cmask = (r < N)[:, None] & (x[None, :] < W)
            smask = (r < N)[:, None] & (f[None, :] < W // 64)
            codes = tl.load(Codes + cp[:, None] + channel[None, :], cmask, 0)
            scales = tl.load(Scales + sp[:, None] + group[None, :], smask, 0)
            tl.store(
                Out + (r * W)[:, None] + x[None, :],
                tl.where(live[:, None], codes, 0),
                cmask,
            )
            tl.store(
                OutSF + (r * (W // 64))[:, None] + f[None, :],
                tl.where(live[:, None], scales, 0x7F7F),
                smask,
            )


def _prepare_fetch_ids(ids, rows):
    native = torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    _engram_fetch_ids[(triton.cdiv(ids.numel(), 256),)](
        ids, native, ids.numel(), *ids.stride(), rows, ids.shape[1], 256
    )
    return native.unsqueeze(0)


def _store_fetch_output(ids, rows, codes, scales, out, out_sf):
    width = out.shape[-1]
    codes = codes.view(torch.uint8).view(*ids.shape, width)
    scales = scales.view(*ids.shape, width // 64)
    bw = min(1024, triton.next_power_of_2(width))
    packed = codes.is_contiguous() and scales.is_contiguous()
    br = min(128, (32768 if packed else 8192) // bw)
    cores = torch.npu.get_device_properties(ids.device).vector_core_num
    _engram_fetch_output[(min(cores, triton.cdiv(ids.numel(), br)),)](
        ids,
        codes,
        scales,
        out.view(torch.uint8),
        out_sf,
        ids.numel(),
        rows,
        *ids.stride(),
        *codes.stride(),
        *scales.stride(),
        ids.shape[1],
        width,
        br,
        bw,
        packed,
    )


@triton.jit(do_not_specialize=["N", "R0", "R1", "S0", "S1"])
def _engram_pair_ids(Ids, Out, N, R0, R1, S0, S1, COLS: tl.constexpr):
    # Two independent table domains. Never reinterpret a layer ID as a
    # pointer offset into the other layer, even for invalid padding rows.
    t = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1).to(tl.int64) * 256 + tl.arange(0, 256)
    x = tl.load(Ids + (i // COLS) * S0 + t * S1 + i % COLS, i < N, 0)
    rows = tl.where(t == 0, R0, R1)
    tl.store(Out + t * N + i, tl.where((x >= 0) & (x < rows), x, 0).to(tl.int32), i < N)


class _EngramShard:
    def __init__(self, buffer, rows, columns, width, capacity):
        self.buffer = buffer
        self.rows = rows
        self.columns = columns
        self.width = width
        self.capacity = capacity

    def fp8_rows(self, indices):
        if (
            indices.dtype not in (torch.int32, torch.int64)
            or indices.shape[-1] != self.columns
        ):
            raise ValueError("Expected integer Engram IDs with one row per token")
        flat = indices.reshape(-1, self.columns)
        codes = torch.empty(
            (*flat.shape, self.width), device=indices.device, dtype=torch.float8_e4m3fn
        )
        scales = torch.empty(
            (*flat.shape, self.width // 64), device=indices.device, dtype=torch.int16
        )
        for start in range(0, flat.shape[0], self.capacity):
            chunk = slice(start, start + self.capacity)
            ids = flat[chunk]
            (hook,) = self.buffer.fetch(
                _prepare_fetch_ids(ids, self.rows), use_tma_aligned_col_major_sf=False
            )
            data, sf = hook()
            _store_fetch_output(ids, self.rows, data, sf, codes[chunk], scales[chunk])
        return codes.view(*indices.shape, self.width), scales.view(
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


class _PairView(_EngramShard):
    """Read just one layer when the caller does not own the full hash batch."""

    def __init__(self, pair, index):
        super().__init__(
            pair.buffer, pair.rows[index], pair.columns, pair.width, pair.capacity
        )
        self.index = index

    def fp8_rows(self, indices):
        if (
            indices.dtype not in (torch.int32, torch.int64)
            or indices.shape[-1] != self.columns
        ):
            raise ValueError("Expected integer Engram IDs with one row per token")
        flat = indices.reshape(-1, self.columns)
        codes = flat.new_empty((*flat.shape, self.width), dtype=torch.float8_e4m3fn)
        scales = flat.new_empty((*flat.shape, self.width // 64), dtype=torch.int16)
        for begin in range(0, flat.shape[0], self.capacity):
            part = slice(begin, begin + self.capacity)
            ids = flat[part]
            native = ids.new_zeros((2, *ids.shape), dtype=torch.int32)
            native[self.index].copy_(_prepare_fetch_ids(ids, self.rows)[0])
            hooks = self.buffer.fetch(native, use_tma_aligned_col_major_sf=False)
            data, sf = hooks[self.index]()
            _store_fetch_output(ids, self.rows, data, sf, codes[part], scales[part])
        return codes.view(*indices.shape, self.width), scales.view(
            *indices.shape, self.width // 64
        )


class AscendEngramPair:
    """Publish two sharded Engram embeddings to a common DeepEP buffer."""

    def __init__(self, group, device, tables, *, columns, capacity):
        if len(tables) != 2:
            raise ValueError("Expected two Engram tables")
        self.rows = [t.num_embeddings for t in tables]
        self.width = width = tables[0].weight.shape[1]
        self.capacity = capacity
        self.columns = columns
        if width % 64 != 0 or min(self.rows) <= 0 or max(self.rows) > 2147483647:
            raise ValueError("Expected two integer-addressable packed Engram tables")
        sizes = [t.weight.shape[0] for t in tables]
        for t, count in zip(tables, sizes, strict=True):
            if (
                t.weight.dtype != torch.float8_e4m3fn
                or t.weight.shape != (count, width)
                or t.scale.dtype != torch.uint8
                or t.scale.shape != (count, width // 32)
            ):
                raise ValueError("Engram requires E4M3 rows with group-32 UE8M0 scales")
        shape = (sizes, width, capacity, columns, tables[0].weight.dtype, width // 64)
        recv, storage = EngramBuffer.get_storage_size_hint(group, *shape)
        qps, depth, restrict = EngramBuffer.get_theoretical_config(
            group, 2, capacity, columns
        )
        buffer = EngramBuffer(
            group,
            num_gpu_bytes=recv,
            num_rdma_storage_bytes=storage,
            num_allocated_qps=qps,
            qp_depth=depth,
            restrict_rd_atomic=restrict,
            use_cpu_rdma_storage=False,
            allow_hybrid_mode=False,
        )
        if buffer.num_scaleup_ranks != group.size():
            raise ValueError("Engram pair must share one scale-up domain")
        buffer.set_config(*shape)
        all_scales = []
        for t, count in zip(tables, sizes, strict=True):
            packed = t.scale.contiguous().view(torch.int16).to(device)
            scales = packed.new_empty((group.size() * count, width // 64))
            dist.all_gather_into_tensor(scales, packed, group=group)
            all_scales.append(scales)
        buffer.write([t.weight.contiguous().to(device) for t in tables], sfs=all_scales)
        self.buffer = buffer
        self.views = [_PairView(self, i) for i in range(2)]

    def fetch_rows(self, hashes):
        """Return two (FP8 rows, packed scales) tuples for [tokens,2,columns] IDs."""
        n = hashes.shape[0]
        if (
            hashes.shape != (n, 2, self.columns)
            or hashes.stride(-1) != 1
            or hashes.dtype not in (torch.int64, torch.int32)
            or not 0 < n <= self.capacity
        ):
            raise ValueError("Invalid Engram fetch batch")
        native = hashes.new_empty((2, n, self.columns), dtype=torch.int32)
        _engram_pair_ids[(2, triton.cdiv(n * self.columns, 256))](
            hashes,
            native,
            n * self.columns,
            *self.rows,
            *hashes.stride()[:2],
            self.columns,
        )
        hooks = self.buffer.fetch(native, use_tma_aligned_col_major_sf=False)
        # Hooks expose storage reused by the next fetch. Materialize both
        # outputs on the calling stream before a later batch can overwrite it.
        result = []
        for i, hook in enumerate(hooks):
            data, sf = hook()
            ids = hashes[:, i]
            out = ids.new_empty((*ids.shape, self.width), dtype=torch.float8_e4m3fn)
            scales = ids.new_empty((*ids.shape, self.width // 64), dtype=torch.int16)
            _store_fetch_output(ids, self.rows[i], data, sf, out, scales)
            result.append((out, scales))
        return result
