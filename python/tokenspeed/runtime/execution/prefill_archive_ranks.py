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

"""Agree on rank-local prefill archives before collective graph replay."""

from contextlib import contextmanager

import torch
import torch.distributed as dist


@contextmanager
def check_archive_ranks(group: dist.ProcessGroup | None, site: str):
    """Report local validation errors before any peer starts a collective forward."""
    if group is None:
        yield
        return
    failed = torch.zeros(1, dtype=torch.int64, device="cpu")
    try:
        yield
    except Exception:
        failed.fill_(dist.get_rank(group) + 1)
        raise
    finally:
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
    if failed.item():
        raise ValueError(
            f"Prefill graph archive rejected on rank {failed.item() - 1} at {site}"
        )


@torch.inference_mode(False)
def agree_on_archive(group, run_id, plan, warmups, restore_start, *, loading):
    # Each shard is local to its rank. A common ID prevents mixing two SAVE runs
    # even when they have identical tensor layouts and bucket plans.
    request = (loading, plan, warmups)
    peers = [None] * dist.get_world_size(group)
    dist.all_gather_object(peers, (request, run_id, restore_start), group=group)
    if any(other != request or (loading and key != run_id) for other, key, _ in peers):
        raise ValueError(
            "Prefill graph ranks selected different archives or capture plans"
        )
    start = max(index for _, _, index in peers)
    if loading and start >= len(plan):
        raise ValueError(
            "No prefill graph variants have compatible communication workspaces"
        )
    return peers[0][1], start
