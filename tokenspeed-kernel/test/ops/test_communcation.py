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

import socket
import traceback
from typing import List

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.ops.activation.triton import add3
from tokenspeed_kernel.ops.communication import allreduce_residual_rmsnorm
from tokenspeed_kernel.ops.communication import triton as triton_communication
from tokenspeed_kernel.ops.communication.iris import (
    create_iris_state,
    iris_all_reduce,
    iris_lamport_residual_rmsnorm_supported,
)
from tokenspeed_kernel.ops.communication.triton import (
    MulticastRows,
    all_gather,
    create_state,
    reduce_scatter,
    row_reduce_scatter,
)
from tokenspeed_kernel.platform import current_platform, pdl_enabled


def get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def test_lamport_residual_rmsnorm_supported_only_on_cdna4():
    """The predicate answers on every platform, though only ROCm installs Iris."""
    supported = iris_lamport_residual_rmsnorm_supported(4, 8192, torch.bfloat16)
    assert supported == current_platform().is_cdna4


def test_alloc_symm_escapes_inference_mode(monkeypatch):
    process_group = object()
    handle = object()

    def fake_empty(shape, *, dtype, device):
        assert not torch.is_inference_mode_enabled()
        assert not torch.is_grad_enabled()
        return torch.empty(shape, dtype=dtype, device=device)

    def fake_rendezvous(tensor, *, group):
        assert tensor.shape == (2, 3)
        assert group is process_group
        return handle

    monkeypatch.setattr(triton_communication.symm_mem, "empty", fake_empty)
    monkeypatch.setattr(triton_communication.symm_mem, "rendezvous", fake_rendezvous)

    with torch.inference_mode():
        tensor, result_handle = triton_communication._alloc_symm(
            (2, 3), torch.float32, torch.device("cpu"), process_group
        )

    assert not tensor.is_inference()
    assert result_handle is handle
    tensor.copy_(torch.ones_like(tensor))


def token_cases(world_size: int) -> List[List[int]]:
    cases = [
        [8] * world_size,
        [8 + rank for rank in range(world_size)],
    ]
    if world_size >= 4:
        cases.append([1, 20, 3] + [0] * (world_size - 3))
        cases.append([64, 65, 63] + [0] * (world_size - 3))
        # Fills the workspace: eight slots of an eighth each, with owners crossing slot boundaries.
        cases.append([1500, 0, 1600, 9] + [0] * (world_size - 4))
        cases.append([0] * world_size)
    else:
        cases.append([3] + [0] * (world_size - 1))
    return cases


def new_token_splits(world_size: int) -> List[List[int]]:
    """Token splits outside ``token_cases``, as successive serving batches
    split their tokens across ranks."""
    return [
        [5 + 3 * rank for rank in range(world_size)],
        [0] * (world_size - 1) + [41],
        [17 if rank % 2 else 0 for rank in range(world_size)],
    ]


def worker_fn(rank, world_size, port, hidden_size, error_dict):
    try:
        worker_main(rank, world_size, port, hidden_size)
    except Exception:
        error_dict[rank] = traceback.format_exc()


def worker_main(rank: int, world_size: int, port: int, hidden_size: int) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=world_size,
    )

    try:
        cases = token_cases(world_size)
        max_tokens = max(sum(tokens) for tokens in cases)
        rsag = create_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            max_tokens=max_tokens,
            hidden_size=hidden_size,
            device=None,
        )

        for tokens in cases:
            check_all_gather(rsag, rank, world_size, tokens, hidden_size, device)
            check_reduce_scatter(rsag, rank, world_size, tokens, hidden_size, device)

        if current_platform().is_amd:
            from utils import assert_no_triton_compile

            # A new token split per batch reuses the kernels compiled for the
            # splits above: the counts and offsets are runtime arguments.
            with assert_no_triton_compile(
                triton_communication.amd_rsag_all_gather_kernel,
                triton_communication.amd_rsag_reduce_scatter_kernel,
            ):
                for tokens in new_token_splits(world_size):
                    check_all_gather(
                        rsag, rank, world_size, tokens, hidden_size, device
                    )
                    check_reduce_scatter(
                        rsag, rank, world_size, tokens, hidden_size, device
                    )
            check_all_reduce(rank, world_size, device)
            check_allreduce_residual_rmsnorm(rank, world_size, device)
        else:
            from utils import assert_no_triton_compile

            check_rsag_add3_replay(rsag, cases[1])
            check_fused_add3_gather(rsag, cases[2])
            with assert_no_triton_compile(
                triton_communication.nvidia_rsag_all_gather_kernel
            ):
                check_fused_add3_gather(rsag, cases[-2])
            check_row_reduce_scatter(rank, world_size, device)
            check_multicast_rows(rank, world_size, device)
            check_inner_all_gather_token_counts(rsag)
    finally:
        dist.destroy_process_group()


def check_inner_all_gather_token_counts(rsag) -> None:
    """The hidden-dim gather takes its token count at runtime: one binary for
    counts that are and are not multiples of 16."""
    from utils import assert_no_triton_compile

    world_size, rank = rsag.world_size, rsag.rank_in_group

    def gather(tokens: int) -> None:
        local = torch.full(
            (tokens, 8), rank + 1, dtype=torch.bfloat16, device=rsag.device
        )
        result = triton_communication.all_gather_inner(
            rsag, local, tp_hidden_dim=8 * world_size
        )
        expected = (
            torch.arange(1, world_size + 1, dtype=torch.bfloat16, device=rsag.device)
            .repeat_interleave(8)
            .expand(tokens, -1)
        )
        torch.testing.assert_close(result, expected, atol=0, rtol=0)

    gather(32)
    with assert_no_triton_compile(
        triton_communication.nvidia_rsag_all_gather_kernel_inner
    ):
        for tokens in (33, 16, 7):
            gather(tokens)


def check_rsag_add3_replay(rsag, tokens):
    rank = rsag.rank_in_group
    full = torch.ones_like(rsag.comm_buff[: sum(tokens)])
    local = full.new_full((tokens[rank], rsag.hidden_dim), rank)

    def run():
        reduced = reduce_scatter(rsag, full, token_list_in_group=tokens)
        return all_gather(rsag, add3(local, reduced, local), token_list_in_group=tokens)

    previous = pdl_enabled()
    try:
        for enabled in (False, True):
            pdl_enabled(enabled)
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = run()
            for value in (2, 5):
                full.fill_(value)
                graph.replay()
                for peer, part in enumerate(result.split(tokens)):
                    assert (part == value * len(tokens) + 2 * peer).all()
            graph.reset()
    finally:
        pdl_enabled(previous)


def check_fused_add3_gather(rsag, counts):
    rows = counts[rsag.rank_in_group]
    prefix, projected, shared = torch.randn(
        3, rows, rsag.hidden_dim, device=rsag.device, dtype=torch.bfloat16
    )

    def gather():
        return triton_communication.nvidia_rsag_all_gather(
            rsag,
            prefix,
            token_list_in_group=counts,
            addends=(projected, shared),
        )

    previous = pdl_enabled()
    try:
        for enabled in (False, True):
            pdl_enabled(enabled)
            gather()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = gather()
            for _ in range(2):
                projected.normal_()
                # Rounding prefix + projected to BF16 too early would lose the 1.
                prefix[:, 0], projected[:, 0], shared[:, 0] = 256, 1, -256
                prefix[:, 2:4].view(torch.int16).fill_(-1)
                expected = all_gather(
                    rsag, add3(prefix, projected, shared), token_list_in_group=counts
                )
                graph.replay()
                torch.testing.assert_close(
                    result, expected, atol=0, rtol=0, equal_nan=True
                )
            graph.reset()
    finally:
        pdl_enabled(previous)


def check_all_gather(
    rsag, rank: int, world_size: int, tokens: List[int], hidden_size: int, device
) -> None:
    local_tokens = tokens[rank]
    local = torch.full(
        (local_tokens, hidden_size),
        rank + 1,
        dtype=torch.bfloat16,
        device=device,
    )

    result = all_gather(rsag, local, token_list_in_group=tokens)

    expected = torch.empty(
        (sum(tokens), hidden_size), dtype=torch.bfloat16, device=device
    )
    offset = 0
    for peer, peer_tokens in enumerate(tokens):
        expected[offset : offset + peer_tokens].fill_(peer + 1)
        offset += peer_tokens

    assert result.shape == expected.shape
    torch.testing.assert_close(result, expected, atol=0, rtol=0)

    # The caller can retain the output past a full rotation of the mailboxes.
    for value in range(4):
        local.fill_(value + 10)
        local.view(torch.int16)[:, :2].fill_(-1)
        raw = all_gather(rsag, local, token_list_in_group=tokens)
        assert (raw.view(torch.int16)[:, :2] == -1).all()
    torch.testing.assert_close(result, expected, atol=0, rtol=0)

    # Reject non-contiguous and non-16B-aligned inputs explicitly (no silent copy).
    if local_tokens > 1:
        padded = torch.empty(
            (local_tokens, hidden_size + 16), dtype=torch.bfloat16, device=device
        )
        non_contig = padded[:, :hidden_size].copy_(local)
        assert not non_contig.is_contiguous()
        with pytest.raises(AssertionError):
            all_gather(rsag, non_contig, token_list_in_group=tokens)

    if current_platform().is_nvidia and local_tokens > 0:
        flat = torch.empty(
            local_tokens * hidden_size + 1, dtype=torch.bfloat16, device=device
        )
        misaligned = flat[1:].view(local_tokens, hidden_size)
        misaligned.copy_(local)
        assert misaligned.is_contiguous() and misaligned.data_ptr() % 16 != 0
        with pytest.raises(AssertionError):
            all_gather(rsag, misaligned, token_list_in_group=tokens)


def check_row_reduce_scatter(rank: int, world_size: int, device) -> None:
    # A state of its own: the op's barrier uses channel 0 of the buffer's signal pad.
    tokens, hidden = 37, 4608
    state = create_state(
        group=dist.group.WORLD,
        rank_in_group=rank,
        max_tokens=64,
        hidden_size=hidden,
        device=None,
    )
    generator = torch.Generator(device=device).manual_seed(rank)
    for _ in range(2):
        partial = (
            torch.randn((tokens, hidden), generator=generator, device=device) * 3
        ).bfloat16()
        # -0.0 partials sum to +0.0 from the +0.0 start.
        partial[5] = -0.0
        state.comm_buff[:tokens].copy_(partial)
        partials = [torch.empty_like(partial) for _ in range(world_size)]
        dist.all_gather(partials, partial)
        expected = torch.zeros((tokens, hidden), device=device)
        for peer in partials:
            expected += peer.float()
        rows = torch.tensor([30, 0, 5, 7, 36, 12, 13], device=device).int()
        out = torch.full(
            (tokens, hidden), float("nan"), device=device, dtype=torch.bfloat16
        )
        row_reduce_scatter(state, rows, out)
        torch.cuda.synchronize()
        # Every rank has read the buffers before any rank rewrites its own.
        dist.barrier()
        listed = rows.long()
        assert torch.equal(out[listed], expected.bfloat16()[listed])
        assert not torch.signbit(out[5]).any()
        others = torch.ones(tokens, dtype=torch.bool, device=device)
        others[listed] = False
        assert out[others].isnan().all()
    # Ranks with no rows still join the barrier.
    rows = torch.tensor([3], device=device).int()[: rank % 2]
    out = torch.full(
        (tokens, hidden), float("nan"), device=device, dtype=torch.bfloat16
    )
    row_reduce_scatter(state, rows, out)
    torch.cuda.synchronize()
    assert out[3].isnan().all() == (rank % 2 == 0)


def check_multicast_rows(rank: int, world_size: int, device) -> None:
    rows = MulticastRows(dist.group.WORLD, 3 * 40 * 64, device)
    for queries, tokens in ((3, 40), (1, 13)):
        shape = (queries, tokens, 64)
        share = -(-tokens // world_size)
        first = min(rank * share, tokens)
        mine = torch.full(
            (queries, min(share, tokens - first), 64), rank + 1.0, device=device
        )
        rows.multicast(shape)[:, first : first + mine.shape[1]] = mine.bfloat16()
        rows.barrier()
        expected = torch.empty(shape, device=device)
        for peer in range(world_size):
            expected[:, peer * share : (peer + 1) * share] = peer + 1
        assert torch.equal(rows.local(shape), expected.bfloat16())
        # Every rank has read its copy before any rank stores the next rows.
        rows.barrier()


def check_all_reduce(rank: int, world_size: int, device) -> None:
    max_numel = 512 * 1024 // torch.empty((), dtype=torch.bfloat16).element_size()
    state = create_iris_state(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=max_numel,
        producer_direct_max_numel=0,
        dtype=torch.bfloat16,
        device=device,
        heap_size=None,
    )

    for numel in [2880, 20160, 23040, 92160, 184320]:
        tensor = torch.full((numel,), rank + 1, dtype=torch.bfloat16, device=device)
        result = iris_all_reduce(state, tensor, safe=False)
        assert result is tensor
        expected = torch.full_like(result, world_size * (world_size + 1) // 2)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        torch.testing.assert_close(tensor, expected, atol=0, rtol=0)


def check_allreduce_residual_rmsnorm(rank: int, world_size: int, device) -> None:
    hidden = 2880
    eps = 1e-6
    weight = torch.linspace(0.5, 1.5, hidden, dtype=torch.float32, device=device)

    for tokens in [1, 8, 32]:
        x = torch.full((tokens, hidden), rank + 1, dtype=torch.bfloat16, device=device)
        residual = (
            torch.arange(tokens * hidden, dtype=torch.float32, device=device)
            .reshape(tokens, hidden)
            .mul_(0.001)
            .to(torch.bfloat16)
        )

        norm_out, residual_out, scale, partial = allreduce_residual_rmsnorm(
            input_tensor=x,
            residual=residual,
            weight=weight,
            rank=rank,
            group=dist.group.WORLD,
            eps=eps,
            max_token_num=64,
        )
        assert scale is None
        assert partial is None

        reduced = torch.full_like(residual.float(), world_size * (world_size + 1) // 2)
        ref_residual = reduced + residual.float()
        ref_norm = ref_residual * torch.rsqrt(
            ref_residual.pow(2).mean(dim=-1, keepdim=True) + eps
        )
        ref_norm = ref_norm * weight

        torch.testing.assert_close(
            residual_out.float(), ref_residual, atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(norm_out.float(), ref_norm, atol=2e-2, rtol=2e-2)


def check_reduce_scatter(
    rsag, rank: int, world_size: int, tokens: List[int], hidden_size: int, device
) -> None:
    full = torch.full(
        (sum(tokens), hidden_size),
        rank + 1,
        dtype=torch.bfloat16,
        device=device,
    )

    result = reduce_scatter(rsag, full, token_list_in_group=tokens)
    expected = torch.full(
        (tokens[rank], hidden_size),
        world_size * (world_size + 1) // 2,
        dtype=torch.bfloat16,
        device=device,
    )

    assert result.shape == expected.shape
    if current_platform().is_nvidia and tokens[rank] > 0:
        assert (
            result.untyped_storage().data_ptr()
            != rsag.comm_buff.untyped_storage().data_ptr()
        )
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


def run_rsag_test(world_size: int, hidden_size: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm is required for TritonRSAG tests")
    if world_size > torch.cuda.device_count():
        pytest.skip(f"Need {world_size} GPUs, have {torch.cuda.device_count()}")

    port = get_open_port()
    error_dict = mp.Manager().dict()
    mp.spawn(
        worker_fn,
        args=(world_size, port, hidden_size, error_dict),
        nprocs=world_size,
        join=True,
    )

    if error_dict:
        raise RuntimeError("\n".join(f"Rank {r}: {e}" for r, e in error_dict.items()))


def test_triton_communication_correctness_world4():
    run_rsag_test(world_size=4, hidden_size=2880)
