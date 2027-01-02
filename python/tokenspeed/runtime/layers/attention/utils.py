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

import logging

import torch

from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.utils import get_available_gpu_memory

logger = logging.getLogger(__name__)

# --- Page-based memory profiling ---


def profile_available_cache_memory_bytes(
    attn_config: AttnConfig,
    gpu_id: int,
    tp_size: int,
    gpu_memory_utilization: float,
    total_gpu_memory: float,
    post_profile_bytes: int,
    world_group=None,
    *,
    rank: int = 0,
    gpu_memory_reserve_gib: float = 0.0,
) -> int:
    """The cache budget before any CUDA-graph reserve, the same on every rank.

    Each rank leaves out its own EPD receive pool before the cross-rank
    minimum. The utilization headroom uses the minimum free GiB at distributed
    initialization. The fixed reserve covers growth after profiling.
    """
    cpu_group = (
        pg_manager.get_process_group("gloo", world_group)
        if world_group is not None
        else None
    )
    available_gpu_memory = get_available_gpu_memory(attn_config.device, gpu_id)
    available_gpu_memory -= post_profile_bytes / (1 << 30)
    if tp_size > 1:
        # Exact for any byte count, so the minimum never rounds above a rank's free memory.
        tensor = torch.tensor(available_gpu_memory, dtype=torch.float64)
        torch.distributed.all_reduce(
            tensor, op=torch.distributed.ReduceOp.MIN, group=cpu_group
        )
        available_gpu_memory = tensor.item()
    headroom_gib = total_gpu_memory * (1 - gpu_memory_utilization)
    cache_gib = available_gpu_memory - headroom_gib - gpu_memory_reserve_gib
    if gpu_memory_reserve_gib and cache_gib <= 0:
        raise ValueError(
            f"no cache budget left: {available_gpu_memory:.2f} GiB available, "
            f"{headroom_gib:.2f} GiB utilization headroom and "
            f"{gpu_memory_reserve_gib:g} GiB requested by --gpu-memory-reserve-gib"
        )
    if gpu_memory_reserve_gib and rank == 0:
        logger.info(
            f"GPU memory budget: {total_gpu_memory:.2f} GiB free at initialization, "
            f"{headroom_gib:.2f} GiB utilization headroom, "
            f"{gpu_memory_reserve_gib:g} GiB extra reserve, "
            f"{cache_gib:.2f} GiB left before graph reserve"
        )
    return int(cache_gib * (1 << 30))


def reserve_cache_budget(
    profiled_cache_bytes: int, graph_reserve_bytes: int, *, prefill_graphs: bool = False
) -> int:
    """The profiled cache budget less the CUDA-graph reserve.

    The utilization headroom was already left out of the profile; it funds
    activations and fragmentation, and the reserve for the graphs and, on
    CUDA, what startup kept resident comes on top of it. A boot the reserve
    leaves with no cache fails here; with ``prefill_graphs``, a boot that
    captures prefill graphs, the refusal also names their flags.
    """
    cache_memory = profiled_cache_bytes - graph_reserve_bytes
    if graph_reserve_bytes and cache_memory <= 0:
        fewer_graphs = (
            "capture fewer prefill graphs (a lower --prefill-graph-max-tokens, "
            "or --disable-prefill-graph), "
            if prefill_graphs
            else ""
        )
        raise ValueError(
            f"no cache budget left: the memory profile left "
            f"{profiled_cache_bytes / (1 << 30):.2f} GiB after utilization headroom "
            f"and any extra reserve. CUDA graphs and startup allocations require "
            f"{graph_reserve_bytes / (1 << 30):.2f} GiB. "
            f"Lower --gpu-memory-reserve-gib if set, {fewer_graphs}raise "
            "--gpu-memory-utilization, or re-run with "
            "--disable-cudagraph-memory-reserve"
        )
    return cache_memory


def check_probe_cache_fits(probe_cache_bytes: int, profiled_cache_bytes: int) -> None:
    """Refuse a probe arena the memory profile cannot hold.

    A probe sizes its arena by block count, not by budget, so nothing else
    stops it from asking the device for more than it has. It is the smallest
    arena the family runs on: a serving arena would not fit either.
    """
    if probe_cache_bytes <= profiled_cache_bytes:
        return
    remedies = (
        "lower --gpu-memory-reserve-gib if set, raise --gpu-memory-utilization, "
        "or add GPUs (a larger --tensor-parallel-size)"
    )
    if profiled_cache_bytes > 0:
        # The probe needs at least ceil(tokens / context length) rows.
        # A shorter context can therefore increase the arena size.
        remedies = (
            "try lowering --max-num-seqs; if the forward token budget exceeds "
            "the context length, reduce --chunked-prefill-size (or "
            "--max-prefill-tokens without chunking) and any higher explicit "
            "--prefill-graph-max-tokens; lower --max-model-len only if the "
            f"model's workspace grows with context length; otherwise {remedies}"
        )
    raise ValueError(
        f"the KV cache does not fit: its smallest arena needs "
        f"{probe_cache_bytes / (1 << 30):.2f} GiB but the memory profile left "
        f"{profiled_cache_bytes / (1 << 30):.2f} GiB after weights, utilization "
        f"headroom and any extra reserve; {remedies}"
    )
