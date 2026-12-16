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

"""Invocation-owned index geometry, never persistent request or KV state."""

import os

import torch
from tokenspeed_kernel.platform import current_platform

# One prefill index_topk call's [query rows, history columns] BF16 logits stay
# within this many bytes; lowering it trades reserved memory for more calls.
# Every logits producer and consumer addresses rows in 64 bits, so rows *
# columns may exceed 2**31.
INDEX_LOGIT_BYTES = (
    int(os.environ.get("TOKENSPEED_PREFILL_INDEX_LOGITS_MB", "10240")) << 20
)


def index_logit_rows(columns: int, *, budget_bytes: int | None = None) -> int:
    """Rows per BF16 logits tile, using the prefill budget unless supplied."""
    budget = INDEX_LOGIT_BYTES if budget_bytes is None else budget_bytes
    return max(1, budget // (max(1, columns) * 2))


# Tiled scorers (AMD Gluon) bound each FP32 [query rows, columns] logits tile
# by this many bytes; one tile is live per call. TOKENSPEED_PREFILL_INDEX_LOGITS_MB
# sets it when given. The unset default scores a capacity-wide 1M-token
# ratio-2 decode batch (2 MiB per row) in 255-row tiles: 32 requests verifying
# six tokens each stay whole.
TILED_INDEX_LOGIT_BYTES = (
    int(os.environ.get("TOKENSPEED_PREFILL_INDEX_LOGITS_MB", "512")) << 20
)


def tiled_index_logit_rows(columns: int, budget: int | None = None) -> int:
    """Most query rows of one tiled scorer's [rows, columns] FP32 logits tile.

    ``budget`` defaults to TILED_INDEX_LOGIT_BYTES. The scorers address a tile
    row as int32 row * columns, so a tile also stays below 2**31 elements.
    """
    columns = max(1, columns)
    budget = TILED_INDEX_LOGIT_BYTES if budget is None else budget
    return max(1, min(budget // (columns * 4), (2**31 - 1) // columns))


def tiled_index_logit_bytes(rows: int, columns: int) -> int:
    """Peak scratch of one tiled index_topk call over [rows, columns] logits.

    One FP32 logits tile plus its FP32 8-row block maxima.
    """
    tile = min(max(0, rows), tiled_index_logit_rows(columns)) * max(1, columns) * 4
    return tile + tile // 8


class IndexGeometry:
    def __init__(self, tensors):
        self.tensors = tensors
        self.stream = None
        self.ready = None
        if tensors[0].is_cuda:
            self.stream = torch.cuda.current_stream(tensors[0].device)
            self.ready = torch.cuda.Event()
            self.ready.record(self.stream)

    def acquire(self):
        if self.stream is not None:
            stream = torch.cuda.current_stream(self.tensors[0].device)
            if stream != self.stream:
                stream.wait_event(self.ready)
                for tensor in self.tensors:
                    if tensor is not None:
                        tensor.record_stream(stream)
        return self.tensors


class IndexMetadata:
    def __init__(
        self,
        table,
        lengths,
        request_indices,
        history_rows,
        immutable_index_k,
        visible_total=None,
    ):
        if request_indices is not None and (
            request_indices.shape != lengths.shape
            or request_indices.dtype not in (torch.int32, torch.int64)
            or request_indices.device != table.device
            or not request_indices.is_contiguous()
            or request_indices.numel() >= 2**31
        ):
            raise ValueError(
                "request_indices must be contiguous int32 or int64 [queries] "
                "on the table device, with fewer than 2**31 rows"
            )
        # Ascend narrows IDs while writing the native schedule in
        # _prepare_paged_mqa_inputs. Other scorers share the int32 vector.
        if (
            request_indices is not None
            and request_indices.dtype == torch.int64
            and not (table.device.type == "npu" and current_platform().is_ascend_950)
        ):
            request_indices = request_indices.to(torch.int32)
        self.source = IndexGeometry((table, lengths, request_indices))
        self.immutable_index_keys: dict[int, torch.Tensor] = {}
        if immutable_index_k is not None:
            self.bind_immutable_index_k(immutable_index_k)
        # Query rows per run that shares one request history, in table order.
        # None means every row may address its own history (decode/verify).
        self.history_rows = history_rows
        # A host bound on the rows' summed visible counts (see new_index_metadata).
        self.visible_total = visible_total
        self.paged = {}
        self.sparse = {}
        self.dense = {}
        self.validated_candidates = {}

    def bind_immutable_index_k(self, cache: torch.Tensor) -> None:
        """Keep this owner’s cache alive for sparse-key reuse in this forward."""
        self.immutable_index_keys[id(cache)] = cache

    def validate(self, table, lengths):
        if self.source.tensors[0] is not table or self.source.tensors[1] is not lengths:
            raise ValueError("index metadata belongs to different table/length tensors")
        self.source.acquire()
