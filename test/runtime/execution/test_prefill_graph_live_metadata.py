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

"""Prepare ordinary graph metadata with live request counts through the owner."""

import gc
import os
import sys
import weakref
from dataclasses import dataclass

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.execution.breakable_cuda_graph import (
    active_forward,
    current_forward_ctx,
    current_valid_rows,
    run_eager,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.memory_delta import NULL_MEMORY_DELTA_OBSERVER
from tokenspeed.runtime.execution.prefill_graph import PrefillGraph
from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
    HybridLinearAttnBackend,
)


@dataclass
class _Batch:
    bs: int
    rows: int
    prefix: int
    pages: torch.Tensor
    forward_mode: ForwardMode


class _MetadataBackend(AttentionBackend):
    def __init__(self, device, bucket, multiplier):
        self.device = device
        self._init_pool_binding()
        self.multiplier = multiplier
        self.pages = torch.zeros(bucket, device=device)
        self.bias = torch.zeros((), device=device)
        self.live = torch.zeros((), dtype=torch.int32, device=device)

    def admits_prefill_graph(self, token_capacity, bs, forward_mode):
        return bs is None and forward_mode.is_extend()

    def prepare_prefill_metadata(self, token_capacity, bs, forward_mode, *, capture):
        if not self.admits_prefill_graph(token_capacity, bs, forward_mode):
            return False
        if capture:
            run_eager(self.refresh)
        return True

    def refresh(self):
        ctx = current_forward_ctx()
        self.pages.copy_(ctx.pages)
        self.bias.fill_(self.multiplier * (ctx.prefix + ctx.bs))
        valid = current_valid_rows()
        self.live.fill_(ctx.rows if valid is None else valid)

    def values(self):
        rows = torch.arange(self.pages.numel(), device=self.device)
        return torch.where(rows < self.live, self.pages + self.bias, 0)


class _Model(torch.nn.Module):
    def __init__(self, backend):
        super().__init__()
        self.backend = backend

    def forward(self, ids, positions, ctx, *, input_embeds):
        return input_embeds + self.backend.linear_attn_backend.values(), None


class _Graph(PrefillGraph):
    """Supply static inputs without model weights or process groups."""

    def __init__(self, backend, device, bucket, dp_size):
        self.attn_backend = backend
        self.inner_model = _Model(backend)
        self.dp_size = dp_size
        self._ctx = None
        self._pool = None
        self._handoff_storage = {}
        self._outputs = None
        self._narrowing = None
        self.capture_buckets = [bucket]
        self.num_warmup = 1
        self.ids = torch.zeros(bucket, dtype=torch.int32, device=device)
        self.positions = torch.arange(bucket, device=device)
        self.embeds = torch.arange(bucket, dtype=torch.float32, device=device)

    def _inner_inputs(self, num_tokens):
        return self.ids, self.positions, {"input_embeds": self.embeds}


def _graph(device, dp_size):
    backend = HybridLinearAttnBackend(
        _MetadataBackend(device, 8, 1), _MetadataBackend(device, 8, 3), [0]
    )
    return _Graph(backend, device, 8, dp_size)


def _expected(batch):
    rows = torch.arange(8)
    metadata = torch.where(
        rows < batch.rows, batch.pages + 3 * (batch.prefix + batch.bs), 0
    )
    return rows + metadata


@pytest.mark.parametrize("capture_bs", [None, 1])
def test_admitted_capture_that_refuses_preparation_is_an_error(capture_bs):
    class RefusingBackend(_MetadataBackend):
        def admits_prefill_graph(self, token_capacity, bs, forward_mode):
            return forward_mode.is_extend()

        def prepare_prefill_metadata(
            self, token_capacity, bs, forward_mode, *, capture
        ):
            return False

    graph = _graph("cpu", 4)
    graph.attn_backend = RefusingBackend("cpu", 8, 1)
    graph._ctx = _Batch(1, 8, 0, torch.arange(8).float(), ForwardMode.EXTEND)
    with pytest.raises(RuntimeError, match="refused to prepare"):
        graph._prepare_prefill_capture(8, capture_bs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dp_size", [1, 4])
def test_replay_refreshes_live_metadata_and_drops_request_tensors(dp_size):
    graph = _graph("cuda", dp_size)
    dummy = _Batch(1, 8, 0, torch.arange(8).float(), ForwardMode.EXTEND)
    graph._ctx = dummy
    with active_forward(dummy):
        capture, output = graph._capture_bucket(
            8, None, NULL_MEMORY_DELTA_OBSERVER.measure("prefill"), capture_bs=None
        )
    graph._ctx = None
    for bs, rows, prefix, pages in (
        (3, 7, 64, [9, 8, 7, 6, 5, 4, 3, 2]),
        (1, 2, 1024, [3, 1, 8, 9, 4, 2, 7, 6]),
        (2, 8, 0, [4, 3, 2, 1, 8, 7, 6, 5]),
    ):
        batch = _Batch(
            bs, rows, prefix, torch.tensor(pages).float(), ForwardMode.EXTEND
        )
        expected = _expected(batch)
        request_tensor = weakref.ref(batch.pages)
        with active_forward(batch):
            capture.replay(valid_rows=rows)
        torch.testing.assert_close(output.hidden_states.cpu(), expected)
        del batch
        gc.collect()
        assert request_tensor() is None
