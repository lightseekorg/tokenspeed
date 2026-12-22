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

import re
import socket
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from iris_dist_utils import require_iris
from tokenspeed_kernel.platform import ArchVersion, current_platform
from utils import polling_cycles, votes_with_subgroup_mask

pytestmark = pytest.mark.skipif(
    not current_platform().is_amd, reason="Iris requires AMD ROCm"
)


@pytest.fixture(autouse=True)
def _require_iris():
    require_iris()


@pytest.fixture
def lamport_on_cpu():
    from tokenspeed_kernel.ops.communication._iris.all_reduce import ProducerLamport

    # A CPU allocator suffices to check validation before any kernel launch.
    peers = SimpleNamespace(
        ctx=torch, world_size=2, device=torch.device("cpu"), rank=0, addresses=(0, 0)
    )
    return ProducerLamport(peers, max_numel=512)


@pytest.mark.parametrize(
    ("numel", "input_offset", "output_offset", "message"),
    [
        (0, 0, 0, "whole 512-element tiles"),
        (516, 0, 0, "whole 512-element tiles"),
        (1024, 0, 0, "mailbox capacity"),
        (512, 1, 0, "16-byte aligned"),
        (512, 0, 1, "16-byte aligned"),
    ],
)
def test_lamport_rejects_invalid_payloads(
    lamport_on_cpu, numel, input_offset, output_offset, message
):
    inputs = torch.empty(numel + input_offset, dtype=torch.bfloat16)[input_offset:]
    out = torch.empty(numel + output_offset, dtype=torch.bfloat16)[output_offset:]
    with pytest.raises(ValueError, match=message):
        lamport_on_cpu.run(inputs, out)


def test_lamport_rejects_strided_views_and_short_input(lamport_on_cpu):
    storage = torch.empty((2, 1024), dtype=torch.bfloat16)
    inputs, out = storage.unbind()
    with pytest.raises(ValueError, match="must be contiguous"):
        lamport_on_cpu.run(inputs[::2], out[:512])
    with pytest.raises(ValueError, match="must be contiguous"):
        lamport_on_cpu.run(inputs[:512], out[::2])
    with pytest.raises(ValueError, match="at least as many elements"):
        lamport_on_cpu.run(inputs[:511], out[:512])


# Every rank's binary once, and both kernels on the first and last rank, whose
# peer offsets and local-term position in the sum differ the most.
@pytest.mark.parametrize(
    "fused_moe,rank",
    [
        pytest.param(fused_moe, rank, id=f"{fused_moe}-{rank}")
        for fused_moe, ranks in ((False, (0, 1, 3, 5, 7)), (True, (0, 2, 4, 6, 7)))
        for rank in ranks
    ],
)
def test_lamport_buffer_polling_codegen(rank, fused_moe, tmp_path):
    """Cache flags alone do not prevent a future compiler from hoisting loads.

    Compile without launching and require all seven 16-byte peer reads to
    remain on the retry backedge. This intentionally guards the tested machine
    behavior in addition to the distributed numerical tests.
    """
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
        iris_lamport_allreduce,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.moe_reduce import (
        iris_k3moe_lamport_allreduce_topk,
    )

    constants = {
        "RANK": rank,
        "WORLD_SIZE": 8,
        "MAX_ELEMENTS": 6 * 10752,
        "NUM_STAGES": 3,
        "PEER_SIGNAL_STORE_CACHE": iris_arch_policy(
            ArchVersion(9, 5)
        ).peer_signal_store,
    }
    if fused_moe:
        fn = iris_k3moe_lamport_allreduce_topk
        signature = {
            "partials_ptr": "*bf16",
            "input_sym_ptr": "*bf16",
            "region_sym_ptr": "*bf16",
            "output_ptr": "*bf16",
            "epochs": "*i32",
            "regions": ("i64",) * 8,
            "TOTAL_ELEMENTS": "i32",
            "ROUTED_ELEMENTS": "i32",
        }
        constants.update(ROUTED_WIDTH=3584, TOPK=8)
    else:
        fn = iris_lamport_allreduce
        signature = {
            name: "*i32" if name == "epochs" else "*bf16" for name in fn.arg_names[:4]
        }
        signature.update({name: "i64" for name in fn.arg_names[4:12]})
        signature["TOTAL_ELEMENTS"] = "i32"
    attrs = {}
    for index, name in enumerate(fn.arg_names):
        if name == "regions":
            attrs.update(
                {(index, peer): [["tt.divisibility", 16]] for peer in range(8)}
            )
        elif name in signature and name not in ("TOTAL_ELEMENTS", "ROUTED_ELEMENTS"):
            attrs[(index,)] = [["tt.divisibility", 16]]
    source = gluon._runtime.GluonASTSource(
        fn,
        signature,
        constexprs=constants,
        attrs=attrs,
    )
    kernel = triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
        options={"num_warps": 1},
    )
    assembly = kernel.asm["amdgcn"]
    (tmp_path / f"lamport-rank{rank}.amdgcn").write_text(assembly)
    (tmp_path / f"lamport-rank{rank}.llir").write_text(kernel.asm["llir"])
    lines = assembly.splitlines()
    cycles = polling_cycles(assembly)
    assert cycles, "polling loop was removed"
    polls = [
        cycle
        for cycle in cycles
        if sum("buffer_load_dwordx4" in line and "sc0 sc1" in line for line in cycle)
        == 7
    ]
    assert polls, "all seven system-cache reads must execute again on a retry"
    assert all(
        votes_with_subgroup_mask(cycle) for cycle in polls
    ), "a retry must branch on one subgroup lane mask, not a lane reduction"
    assert (
        sum("buffer_store_dwordx4" in line and "sc0 sc1" in line for line in lines)
        == 14
    ), "publication and reset must use 16-byte system-cache stores"
    assert kernel.metadata.num_warps == 1
    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)


@pytest.mark.parametrize(
    "fused",
    (None, (False, True), (True, False), (True, True)),
    ids=("plain", "mhc", "addend", "addend-mhc"),
)
@pytest.mark.parametrize("world_size", (4, 8))
def test_lamport_two_shot_polling_codegen(world_size, fused, tmp_path):
    """Both two-shot exchanges must reread every peer mailbox per retry.

    The fused variants keep their prefetched mHC operands live across the
    waits, so each compiled variant is checked.
    """
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
        iris_lamport_twoshot_bf16_allreduce,
        iris_lamport_twoshot_bf16_allreduce_fused,
    )

    fn = iris_lamport_twoshot_bf16_allreduce
    signature = {
        "input_ptr": "*bf16",
        "region_sym_ptr": "*bf16",
        "output_ptr": "*bf16",
        "epochs": "*i32",
        "regions": ("i64",) * world_size,
        "total_elements": "i32",
    }
    constexprs = {}
    if fused is not None:
        fn = iris_lamport_twoshot_bf16_allreduce_fused
        signature.update(
            addend_ptr="*bf16", residual_ptr="*bf16", post_ptr="*fp32", comb_ptr="*fp32"
        )
        has_addend, mhc_post = fused
        constexprs = {
            "HAS_ADDEND": has_addend,
            "MHC_POST": mhc_post,
            "HIDDEN": 5120 if mhc_post else 128,
        }
    attrs = {}
    for index, name in enumerate(fn.arg_names):
        if name == "regions":
            attrs.update(
                {(index, peer): [["tt.divisibility", 16]] for peer in range(world_size)}
            )
        elif name in signature:
            attrs[(index,)] = [["tt.divisibility", 16]]
    source = gluon._runtime.GluonASTSource(
        fn,
        signature,
        constexprs={
            "RANK": 3,
            "WORLD_SIZE": world_size,
            "MAX_SHARD_ELEMENTS": 131072,
            "NUM_STAGES": 3,
            "PEER_SIGNAL_STORE_CACHE": iris_arch_policy(
                ArchVersion(9, 5)
            ).peer_signal_store,
            **constexprs,
        },
        attrs=attrs,
    )
    options = {"num_warps": 1}
    if fused is not None:
        # The launcher's options for the fused kernel.
        options["llvm_cl_opts"] = iris_arch_policy(
            ArchVersion(9, 5)
        ).twoshot_fused_llvm_cl_opts
    kernel = triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
        options=options,
    )
    assembly = kernel.asm["amdgcn"]
    (tmp_path / f"two-shot-{world_size}.amdgcn").write_text(assembly)
    # Group system-scope peer loads by the loop that LLVM reports for them.
    loops = {}
    header = None
    for line in assembly.splitlines():
        if match := re.match(r"^\.L(BB\w+):", line):
            loop = re.search(r"Header=(BB\w+)|(=>This Inner Loop Header)", line)
            header = (loop[1] or match[1]) if loop else None
        elif header:
            loops.setdefault(header, []).append(line)
    polls = [
        body
        for body in loops.values()
        if any("buffer_load_dword " in line and "sc0 sc1" in line for line in body)
    ]
    assert (
        sorted(
            sum("buffer_load_dword " in line and "sc0 sc1" in line for line in body)
            for body in polls
        )
        == [world_size - 1] * 2
    ), "each exchange must poll every peer per retry"
    assert all(
        votes_with_subgroup_mask(body) for body in polls
    ), "each exchange must branch on one subgroup lane mask per retry"
    # Readiness watches only the odd half of each BF16 pair, so every mailbox
    # push and reset must store the whole pair in one dword.
    stores = re.findall(r"^\s*(buffer_store_\w+)[^\n]*\bsc0 sc1\b", assembly, re.M)
    assert stores and set(stores) == {"buffer_store_dword"}, sorted(set(stores))
    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)


@pytest.mark.parametrize("output_fp32", (False, True))
def test_lamport_unspecialized_mailbox_polling_codegen(output_fp32):
    """Readiness polls must read whole 32-bit words at any mailbox alignment.

    Compile the one-shot without the mailbox pointer's alignment
    specialization, as an ahead-of-time or do_not_specialize caller would.
    BF16 element reads may then split a word into two 16-bit loads, pairing a
    stale low half with an arrived high half.
    """
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
        iris_lamport_bf16_allreduce,
    )

    fn = iris_lamport_bf16_allreduce
    signature = {
        "input_sym_ptr": "*bf16",
        "region_sym_ptr": "*bf16",
        "output_ptr": "*fp32" if output_fp32 else "*bf16",
        "epochs": "*i32",
        "regions": ("i64",) * 8,
        "total_elements": "i32",
    }
    attrs = {}
    for index, name in enumerate(fn.arg_names):
        if name == "regions":
            attrs.update(
                {(index, peer): [["tt.divisibility", 16]] for peer in range(8)}
            )
        elif name in signature and name != "region_sym_ptr":
            attrs[(index,)] = [["tt.divisibility", 16]]
    source = gluon._runtime.GluonASTSource(
        fn,
        signature,
        constexprs={
            "RANK": 3,
            "WORLD_SIZE": 8,
            "MAX_ELEMENTS": 43 * 4096,
            "NUM_STAGES": 3,
            "PEER_SIGNAL_STORE_CACHE": iris_arch_policy(
                ArchVersion(9, 5)
            ).peer_signal_store,
            "OUTPUT_FP32": output_fp32,
        },
        attrs=attrs,
    )
    kernel = triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
        options={"num_warps": 1},
    )
    assembly = kernel.asm["amdgcn"]
    polls = [
        cycle
        for cycle in polling_cycles(assembly)
        if sum("buffer_load_dwordx4" in line and "sc0 sc1" in line for line in cycle)
        == 7
    ]
    assert polls, "all seven peers must be polled as 16-byte word groups"
    # Any sub-dword form (short, sshort, byte, the _d16 halves) splits a word.
    assert not re.search(
        r"\bbuffer_load_\w*(?:short|byte)\w*\b[^\n]*\bsc0 sc1\b", assembly
    ), "a system-scope mailbox read must not split a 32-bit word"


def _new_state(rank, device, capacity, dtype):
    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
        prepare_k3_communication,
    )

    return prepare_k3_communication(
        enable_lamport=True,
        sharded_max_rows=0,
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=0,
        producer_direct_max_numel=capacity,
        attnres_max_numel=0,
        attnres_max_rows=0,
        dtype=dtype,
        all_reduce=None,
        device=device,
    )


def _check_lamport_compiles_once(rank, device):
    """Every row count reuses the binary the first reduction compiled."""
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_lamport_allreduce,
    )
    from utils import assert_no_triton_compile

    state = _new_state(rank, device, 6 * 10752, torch.bfloat16)

    def reduce(rows):
        inputs = state.all_reduce.acquire_outputs(((rows, 7168), (rows, 3584)))
        for tensor in inputs:
            tensor.fill_(rank + 1)
        for output in state.reduce_moe(inputs):
            torch.testing.assert_close(
                output, torch.full_like(output, 36), atol=0, rtol=0
            )

    reduce(1)
    with assert_no_triton_compile(iris_lamport_allreduce):
        reduce(2)
        reduce(6)


def _check_lamport_state(rank, device):

    state = _new_state(rank, device, 10 * 10752, torch.bfloat16)
    region = state.lamport.mailbox
    epochs = state.lamport.epochs
    # Even rows from 8 take the two-shot through its own mailboxes.
    assert state.two_shot_region.shape == (3, 2, 8, 10 * 10752 // 1024 * 1024 // 8)
    torch.testing.assert_close(
        region.view(torch.int32),
        torch.full_like(region.view(torch.int32), -2147483648),
        atol=0,
        rtol=0,
    )
    # Peers may push into this mailbox as soon as they pass their own check.
    dist.barrier()
    expected_epochs = torch.zeros_like(epochs)
    for rows in range(1, 11):
        widths_cases = ((3584, 7168), (7168, 3584))
        if rows in (1, 6):
            widths_cases += ((5376, 5376),)
        for widths in widths_cases:
            shapes = tuple((rows, width) for width in widths)
            use_lamport = rows <= 7 and widths != (5376, 5376)
            inputs = state.all_reduce.acquire_outputs(shapes)
            # Distinct element/rank values, cancellation, and sentinel-valued
            # inputs. Reference uses the kernel's ascending-rank FP32 order.
            generator = torch.Generator().manual_seed(100 + rows)
            peers = torch.randn(8, rows * 10752, generator=generator).bfloat16()
            peers[:, ::31] = -0.0
            peers[1::2, 1::31] = -peers[::2, 1::31]
            peers[:, 2::31] = float("inf")
            peers[:, 3::31] = float("nan")
            expected = peers[0].float()
            for peer in range(1, 8):
                expected += peers[peer].float()
            offset = 0
            for tensor in inputs:
                tensor.copy_(
                    peers[rank, offset : offset + tensor.numel()].view(tensor.shape)
                )
                offset += tensor.numel()
            actual = state.reduce_moe(inputs)
            actual = torch.cat([tensor.flatten() for tensor in actual])
            torch.testing.assert_close(
                actual.cpu(), expected.bfloat16(), atol=0, rtol=0, equal_nan=True
            )
            if use_lamport:
                expected_epochs[: rows * 21] = (expected_epochs[: rows * 21] + 1) % 3
            torch.testing.assert_close(epochs, expected_epochs, atol=0, rtol=0)

    # Capture every row count, then alternate Lamport and pull without host
    # synchronization between replays. Skipped tiles retain independent epochs.
    captures = []
    for rows in (6, 1, 9, 7, 3, 10, 8, 2, 5, 4):
        inputs = state.all_reduce.acquire_outputs(((rows, 7168), (rows, 3584)))
        sources = tuple(torch.full_like(tensor, rank + 1) for tensor in inputs)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        dist.barrier()
        with torch.cuda.graph(graph):
            for tensor, source in zip(inputs, sources, strict=True):
                tensor.copy_(source)
            outputs = state.reduce_moe(inputs)
        captures.append((rows, graph, sources, outputs))
    snapshots = []
    before_epochs = epochs.clone()
    pointers = (
        region.data_ptr(),
        epochs.data_ptr(),
        state.all_reduce.producer.data.data_ptr(),
    )
    for iteration in range(12):
        for rows, graph, sources, outputs in captures:
            scale = iteration + 1
            for index, source in enumerate(sources, start=1):
                source.fill_(scale * index * (rank + 1))
            if rank == iteration % 8:
                torch.cuda._sleep(100_000)
            graph.replay()
            snapshots.append((scale, tuple(output.clone() for output in outputs)))
    torch.cuda.synchronize()
    assert pointers == (
        region.data_ptr(),
        epochs.data_ptr(),
        state.all_reduce.producer.data.data_ptr(),
    )
    torch.testing.assert_close(epochs, before_epochs, atol=0, rtol=0)
    for scale, outputs in snapshots:
        for index, output in enumerate(outputs, start=1):
            torch.testing.assert_close(
                output, torch.full_like(output, 36 * scale * index), atol=0, rtol=0
            )

    # Attention partials share the MoE mailboxes, from producer or plain tensors.
    for rows, owned in (
        (8, True),
        (15, True),
        (9, False),
        (12, True),
        (1, False),
        (4, False),
        (7, True),
        (2, False),
    ):
        generator = torch.Generator().manual_seed(500 + rows)
        peers = torch.randn(8, rows * 7168, generator=generator).bfloat16()
        peers[:, 3::29] = float("inf")
        expected = peers[0].float()
        for peer in range(1, 8):
            expected += peers[peer].float()
        if owned:
            (partial,) = state.all_reduce.acquire_outputs(((rows, 7168),))
        else:
            partial = torch.empty(
                (rows + 1, 7168), dtype=torch.bfloat16, device=device
            )[1:]
        partial.copy_(peers[rank].view(rows, 7168))
        actual = state.reduce_attention(partial)
        assert actual is not None and actual.data_ptr() != partial.data_ptr()
        torch.testing.assert_close(
            actual.flatten().cpu(), expected.bfloat16(), atol=0, rtol=0
        )
        moe_inputs = state.all_reduce.acquire_outputs(((8, 3584), (8, 7168)))
        for tensor in moe_inputs:
            tensor.fill_(rank + 1)
        for output in state.reduce_moe(moe_inputs):
            torch.testing.assert_close(
                output, torch.full_like(output, 36), atol=0, rtol=0
            )
    wide = torch.zeros((8, 2 * 7168), dtype=torch.bfloat16, device=device)
    assert state.reduce_attention(wide[:, :7168]) is None
    assert state.reduce_attention(wide[:, :7000].contiguous()) is None
    torch.cuda.synchronize()
    dist.barrier()

    for capacity, expected_capacity in (
        (0, 0),
        (10751, 0),
        (10752, 10752),
        (32257, 32256),
    ):
        smaller = _new_state(rank, device, capacity, torch.bfloat16)
        assert (
            smaller.lamport.max_numel if smaller.lamport else 0
        ) == expected_capacity
        if expected_capacity:
            inputs = smaller.all_reduce.acquire_outputs(((1, 3584), (1, 7168)))
            for tensor in inputs:
                tensor.fill_(rank + 1)
            for output in smaller.reduce_moe(inputs):
                torch.testing.assert_close(
                    output, torch.full_like(output, 36), atol=0, rtol=0
                )
        else:
            assert smaller.lamport is None
    for dtype in (torch.float16, torch.float32):
        other = _new_state(rank, device, 10752, dtype)
        assert other.lamport is None
        inputs = other.all_reduce.acquire_outputs(((1, 3584), (1, 7168)))
        for tensor in inputs:
            tensor.fill_(rank + 1)
        for output in other.reduce_moe(inputs):
            torch.testing.assert_close(
                output, torch.full_like(output, 36), atol=0, rtol=0
            )


def _lamport_worker(rank, port):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=8,
        timeout=timedelta(seconds=180),
    )
    try:
        _check_lamport_compiles_once(rank, torch.device(f"cuda:{rank}"))
        _check_lamport_state(rank, torch.device(f"cuda:{rank}"))
    finally:
        dist.destroy_process_group()


def test_lamport_world8():
    if not current_platform().is_cdna4 or torch.cuda.device_count() < 8:
        pytest.skip("requires eight CDNA4 GPUs")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(_lamport_worker, args=(port,), nprocs=8, join=True)


def test_lamport_two_shot_capacity_and_admission():
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        ProducerLamportTwoShot,
    )
    from tokenspeed_kernel.ops.communication.iris import IrisAllReduce

    # Whole 128-element tiles per rank.
    assert ProducerLamportTwoShot.capacity(1000, 4) == 512
    assert ProducerLamportTwoShot.capacity(511, 4) == 0
    assert ProducerLamportTwoShot.capacity(40 * 5120, 4) == 40 * 5120
    state = IrisAllReduce.__new__(IrisAllReduce)
    state.world_size, state.dtype = 2, torch.bfloat16
    with pytest.raises(RuntimeError, match="group of 4 ranks"):
        state.enable_lamport_two_shot(4096)
    if current_platform().is_cdna4:
        # Capacities are refused before any allocation.
        peers = SimpleNamespace(world_size=4)
        for max_numel in (511, 1 << 31):
            with pytest.raises(ValueError, match="capacity"):
                ProducerLamportTwoShot(peers, max_numel)


def _check_lamport_two_shot(rank, device):
    """The two-shot sums in FP32 as (r0 + r1) + (r2 + r3); fused = unfused."""
    from tokenspeed_kernel.ops.communication._iris import (
        HEAP_HEADROOM_BYTES,
        MIN_HEAP_BYTES,
        IrisGroup,
        get_or_create_context,
    )
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_lamport_twoshot_bf16_allreduce,
        iris_lamport_twoshot_bf16_allreduce_fused,
    )
    from tokenspeed_kernel.ops.communication.iris import IrisAllReduce
    from tokenspeed_kernel.ops.residual import mhc_post
    from utils import assert_no_triton_compile

    width = 5120
    capacity = 40 * width
    caps = (capacity, capacity, 4, torch.bfloat16)
    heap = (
        max(MIN_HEAP_BYTES, IrisAllReduce.heap_bytes(*caps) + HEAP_HEADROOM_BYTES)
        + IrisAllReduce.lamport_heap_bytes(*caps)
        + IrisAllReduce.lamport_two_shot_heap_bytes(capacity, 4)
    )
    peers = IrisGroup(
        get_or_create_context(heap_size=heap), dist.group.WORLD, rank, device
    )
    state = IrisAllReduce(peers, capacity, capacity, torch.bfloat16)
    peers.finish_prepare()
    state.enable_lamport_two_shot(capacity)
    two_shot = state.lamport_two_shot
    assert two_shot.max_numel == capacity
    # A second call keeps the prepared state, but cannot grow it.
    state.enable_lamport_two_shot(capacity)
    assert state.lamport_two_shot is two_shot
    with pytest.raises(RuntimeError, match="below this capacity"):
        state.enable_lamport_two_shot(capacity + 4 * two_shot.TILE)
    assert two_shot.can_run(4 * two_shot.TILE) and two_shot.can_run(capacity)
    assert not two_shot.can_run(0)
    assert not two_shot.can_run(capacity - 4 * two_shot.TILE + 1)
    assert not two_shot.can_run(capacity + 4 * two_shot.TILE)

    def check(rows):
        generator = torch.Generator().manual_seed(100 + rows)
        partials = torch.randn(4, 2, rows, width, generator=generator).bfloat16()
        residual = torch.randn(rows, 4, width, generator=generator).bfloat16()
        post = torch.rand(rows, 4, generator=generator)
        comb = torch.rand(rows, 4, 4, generator=generator)
        residual, post, comb = residual.to(device), post.to(device), comb.to(device)
        routed, shared = partials[rank].to(device).unbind()
        terms = partials[:, 0].float()
        expected = (terms[0] + terms[1]) + (terms[2] + terms[3])
        terms = (partials[:, 0] + partials[:, 1]).float()
        expected_add = (terms[0] + terms[1]) + (terms[2] + terms[3])
        (tensor,) = state.acquire_outputs(((rows, width),))
        assert state.lamport_mhc_post_serves((rows, width))

        def post_of(x):
            # The fused epilogue follows this kernel's arithmetic.
            return mhc_post(
                x, residual, post.unsqueeze(-1), comb, "gluon_mhc_post_gfx950"
            )

        tensor.copy_(routed)
        (reduced,) = state.all_reduce_symmetric((tensor,))
        torch.testing.assert_close(reduced.cpu(), expected.bfloat16(), atol=0, rtol=0)
        unfused = post_of(reduced)
        tensor.copy_(routed)
        fused = state.all_reduce_symmetric_mhc_post(tensor, residual, post, comb)
        torch.testing.assert_close(fused, unfused, atol=0, rtol=0)
        local = state.all_reduce_mhc_post_local(routed, None, residual, post, comb)
        torch.testing.assert_close(local, unfused, atol=0, rtol=0)

        # The MoE boundary adds the shared expert output inside the reduction.
        tensor.copy_(routed + shared)
        (reduced,) = state.all_reduce_symmetric((tensor,))
        torch.testing.assert_close(
            reduced.cpu(), expected_add.bfloat16(), atol=0, rtol=0
        )
        unfused = post_of(reduced)
        local = state.all_reduce_mhc_post_local(routed, shared, residual, post, comb)
        torch.testing.assert_close(local, unfused, atol=0, rtol=0)
        torch.cuda.synchronize()
        dist.barrier()

    check(1)
    # Payload sizes reuse the binaries the first rows compiled.
    with assert_no_triton_compile(
        iris_lamport_twoshot_bf16_allreduce, iris_lamport_twoshot_bf16_allreduce_fused
    ):
        for rows in (3, 12, 40, 7):
            check(rows)
    assert not state.lamport_mhc_post_serves((41, width))
    assert not state.lamport_mhc_post_serves((40, width + 64))
    # Operands outside the fused layout are refused before any launch.
    rows = 3
    partial = torch.zeros(rows, width, dtype=torch.bfloat16, device=device)
    residual = torch.zeros(rows, 4, width, dtype=torch.bfloat16, device=device)
    post = torch.zeros(rows, 4, device=device)
    comb = torch.zeros(rows, 4, 4, device=device)
    for operands in (
        (partial, None, residual, post.double(), comb),
        (partial, partial[:, :128], residual, post, comb),
        (partial, partial.float(), residual, post, comb),
        (partial, None, residual[:, :2], post, comb),
        (partial.float(), None, residual, post, comb),
    ):
        assert not state.can_reduce_mhc_post_local(*operands)
        with pytest.raises(RuntimeError, match="cannot fuse"):
            state.all_reduce_mhc_post_local(*operands)


def _lamport_two_shot_worker(rank, port):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=180),
    )
    try:
        _check_lamport_two_shot(rank, torch.device(f"cuda:{rank}"))
    finally:
        dist.destroy_process_group()


def test_lamport_two_shot_world4():
    if not current_platform().is_cdna4 or torch.cuda.device_count() < 4:
        pytest.skip("requires four CDNA4 GPUs")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(_lamport_two_shot_worker, args=(port,), nprocs=4, join=True)
