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

"""``--allreduce-quantization`` on four real ranks: CommManager's fused
all-reduce + norm runs the quantized kernel exactly for the rows past
``--comm-fusion-max-num-tokens`` and keeps the exact reduction below; past
the limit a MoE layer's deferred routes are finalized inside the quantized
kernel, bitwise the separate finalize, without the finalize launch; and a
draft of another width fuses on the state prepared for its width."""

import socket
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the quantized all-reduce targets gfx950"
)

WORLD = 4
HIDDEN = 6144
DRAFT_HIDDEN = 4096
MAX_FUSED = 256
MAX_ROWS = 1024
EPS = 1e-5


def _port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _exact(partials, residual, weight):
    """The exact fused reduction: the FP32 sum in rank order, rounded once."""
    from tokenspeed_kernel.ops.layernorm import rmsnorm

    total = partials[0].float()
    for partial in partials[1:]:
        total += partial.float()
    return rmsnorm(total.bfloat16(), weight, EPS, residual=residual)


def _kernel_names(fn) -> list[str]:
    """The GPU kernels ``fn`` launches."""
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    # ROCm names kernels by their code object symbol (``<name>.kd``).
    return [
        event.name.removesuffix(".kd")
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]


def _check_deferred_moe_combine(manager, norm, process_group, rank, rows) -> None:
    """A deferred MoE output past the exact kernels' limit: the quantized
    kernel finalizes the routes itself, bitwise the separate finalize
    followed by the quantized reduction, in one launch."""
    from tokenspeed_kernel.ops.communication import (
        quantized_allreduce_residual_rmsnorm,
    )

    from tokenspeed.runtime.distributed.comm_ops import (
        QUANTIZED_ALL_REDUCE_GROUP_SIZE,
    )
    from tokenspeed.runtime.layers.deferred_moe_combine import DeferredMoECombine

    device = norm.weight.device
    g = torch.Generator(device=device).manual_seed(1000 + 10 * rows + rank)
    top_k = 8
    deferred = DeferredMoECombine(
        route_outputs=torch.randn(
            rows * top_k, HIDDEN, device=device, generator=g
        ).bfloat16(),
        route_weights=torch.rand(rows, top_k, device=device, generator=g),
        shared_outputs=torch.randn(rows, HIDDEN, device=device, generator=g).bfloat16(),
    )
    residual = torch.randn(rows, HIDDEN, device=device).bfloat16()
    dist.broadcast(residual, 0)
    want = quantized_allreduce_residual_rmsnorm(
        deferred.finalize(),
        residual,
        norm.weight,
        process_group,
        EPS,
        quantization="int8",
        group_size=QUANTIZED_ALL_REDUCE_GROUP_SIZE,
        fp8_out=None,
        fp8_scales_out=None,
    )
    got = manager.input_reduce_norm(deferred, residual.clone())
    for a, b in zip(got, want, strict=True):
        assert torch.equal(a, b), rows
    normed, residual_out, (codes, scales) = manager.input_reduce_norm_group_fp8(
        deferred, residual.clone()
    )
    assert torch.equal(normed, want[0]) and torch.equal(residual_out, want[1])
    assert codes.shape == (rows, HIDDEN) and scales.shape == (rows, HIDDEN // 128)
    # One launch: no separate finalize kernel.
    names = _kernel_names(lambda: manager.input_reduce_norm(deferred, residual))
    assert names == ["iris_quantized_residual_rmsnorm"], names


def _main(rank: int, port: int) -> None:
    from tokenspeed_kernel.ops.communication import (
        quantized_allreduce_residual_rmsnorm,
    )

    from tokenspeed.runtime.distributed.comm_manager import CommManager
    from tokenspeed.runtime.distributed.comm_ops import (
        QUANTIZED_ALL_REDUCE_GROUP_SIZE,
        prepare_quantized_allreduce,
        reserve_quantized_allreduce,
    )
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.layers.layernorm import RMSNorm
    from tokenspeed.runtime.utils.env import global_server_args_dict

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    mapping = Mapping(
        rank=rank, world_size=WORLD, attn_tp_size=WORLD, dense_tp_size=WORLD
    )
    pg_manager.init_distributed(
        mapping, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="nccl"
    )
    group = mapping.attn.tp_group
    pg_manager.init_process_group(group)
    global_server_args_dict.update(
        enable_allreduce_fusion=True,
        comm_fusion_max_num_tokens=MAX_FUSED,
        allreduce_quantization="int8",
        layer_boundary_norm="fused",
        moe_combine_order="rank",
        mapping=mapping,
    )
    # As the device build does for a target and a draft of another width:
    # reserve every width before the heap exists, prepare once the
    # communication preparation has created it.
    for hidden in (HIDDEN, DRAFT_HIDDEN):
        reserve_quantized_allreduce(group, hidden, MAX_ROWS)
    for hidden in (HIDDEN, DRAFT_HIDDEN):
        prepare_quantized_allreduce(group, hidden, MAX_ROWS, "int8")

    torch.manual_seed(0)
    norm = RMSNorm(HIDDEN, eps=EPS).to(device)
    norm.weight.data = torch.randn(HIDDEN, device=device).bfloat16()
    manager = CommManager(
        mapping=mapping,
        layer_id=1,
        is_moe=False,
        prev_is_moe=False,
        dense_batch_invariant=False,
        query_sharded=False,
        input_layernorm=norm,
        post_attn_layernorm=norm,
    )
    process_group = pg_manager.get_device_process_group(group)
    for rows in (MAX_ROWS, MAX_FUSED + 1, MAX_FUSED, 17):
        g = torch.Generator(device=device).manual_seed(rows)
        partials = [
            torch.randn(rows, HIDDEN, device=device, generator=g).bfloat16()
            for _ in range(WORLD)
        ]
        residual = torch.randn(rows, HIDDEN, device=device, generator=g).bfloat16()
        exact = _exact(partials, residual, norm.weight)
        got = manager.post_attn_reduce_norm(
            partials[rank].clone(), residual.clone(), ctx=None
        )
        if rows <= MAX_FUSED:
            # The exact row-owned kernel: its residual bitwise the exact sum's.
            assert torch.equal(got[1], exact[1]), rows
            continue
        want = quantized_allreduce_residual_rmsnorm(
            partials[rank],
            residual,
            norm.weight,
            process_group,
            EPS,
            quantization="int8",
            group_size=QUANTIZED_ALL_REDUCE_GROUP_SIZE,
            fp8_out=None,
            fp8_scales_out=None,
        )
        for a, b in zip(got, want, strict=True):
            assert torch.equal(a, b), rows
        assert not torch.equal(got[1], exact[1]), rows
        # The input norm of a layer whose projection takes FP8 rows gets
        # them from the same launch.
        normed, residual_out, (codes, scales) = manager.input_reduce_norm_group_fp8(
            partials[rank].clone(), residual.clone()
        )
        assert torch.equal(normed, want[0]) and torch.equal(residual_out, want[1])
        assert codes.shape == (rows, HIDDEN) and scales.shape == (rows, HIDDEN // 128)
        _check_deferred_moe_combine(manager, norm, process_group, rank, rows)

    # The draft's fused norm at its own width, past the exact kernels' rows.
    draft_norm = RMSNorm(DRAFT_HIDDEN, eps=EPS).to(device)
    draft_norm.weight.data = torch.randn(DRAFT_HIDDEN, device=device).bfloat16()
    rows = MAX_FUSED + 1
    g = torch.Generator(device=device).manual_seed(rows)
    partials = [
        torch.randn(rows, DRAFT_HIDDEN, device=device, generator=g).bfloat16()
        for _ in range(WORLD)
    ]
    residual = torch.randn(rows, DRAFT_HIDDEN, device=device, generator=g).bfloat16()
    normed, residual_out, _ = draft_norm.forward_with_allreduce_fusion(
        rank, group, partials[rank].clone(), residual.clone()
    )
    want = quantized_allreduce_residual_rmsnorm(
        partials[rank],
        residual,
        draft_norm.weight,
        process_group,
        EPS,
        quantization="int8",
        group_size=QUANTIZED_ALL_REDUCE_GROUP_SIZE,
        fp8_out=None,
        fp8_scales_out=None,
    )
    assert torch.equal(normed, want[0]) and torch.equal(residual_out, want[1])
    dist.barrier()


def _worker(rank, port, error_dict):
    try:
        _main(rank, port)
    except Exception:
        error_dict[rank] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_comm_manager_quantizes_only_rows_past_the_exact_kernels():
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"Need {WORLD} GPUs, have {torch.cuda.device_count()}")
    pytest.importorskip("iris")
    error_dict = mp.Manager().dict()
    mp.spawn(_worker, args=(_port(), error_dict), nprocs=WORLD, join=True)
    if error_dict:
        raise RuntimeError("\n".join(f"Rank {r}: {e}" for r, e in error_dict.items()))
