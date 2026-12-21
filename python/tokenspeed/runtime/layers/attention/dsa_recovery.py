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

"""Diagnostic hooks for request-scoped sparse prefill recovery."""

import os
from contextlib import nullcontext
from contextvars import ContextVar
from functools import wraps

from tokenspeed_kernel.ops.attention.dsa import observe_dsa_request_recovery

from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)

_directory = os.environ.get("TOKENSPEED_THROWAWAY_TOPK_CAPTURE_DIR")
_requests = ContextVar("dsa_recovery_forward_requests", default=None)


def observe_forward_requests(run):
    """Expose scheduler request IDs only during an explicitly instrumented forward."""
    if not _directory:
        return run

    @wraps(run)
    def observed(self, forward_op, *args, **kwargs):
        extends = forward_op.num_extends()
        if not extends:
            return run(self, forward_op, *args, **kwargs)
        ids = forward_op.request_ids[:extends]
        prefixes = forward_op.extend_prefix_lens[:extends]
        lengths = forward_op.input_lengths[:extends]
        requests = {}
        start = 0
        for rid, prefix, length in zip(ids, prefixes, lengths, strict=True):
            requests[start] = rid
            start += prefix + length
        token = _requests.set(requests)
        try:
            return run(self, forward_op, *args, **kwargs)
        finally:
            _requests.reset(token)

    return observed


def observe_prefill_requests(attention, *, keys: slice, rows_sharded: bool, rows: int):
    """Join recovery counts on the group that owns the scoring rows, including idle ranks."""
    requests = _requests.get()
    if requests is None or not attention.enable_prefill_throwaway:
        return nullcontext()

    mapping = attention.mapping.attn
    if rows_sharded:
        ranks, rank = mapping.kvp_group, mapping.kvp_rank
        split = True
    else:
        ranks, rank = mapping.tp_group, mapping.tp_rank
        split = attention._split_prefill_index_queries(rows)
    local = {
        start - keys.start: rid
        for start, rid in requests.items()
        if keys.start <= start < keys.stop
    }
    return observe_dsa_request_recovery(
        _directory,
        local,
        attention.attn_mqa.layer_id,
        rank=rank,
        size=len(ranks),
        group=pg_manager.get_process_group("gloo", ranks) if len(ranks) > 1 else None,
        split=split,
    )
