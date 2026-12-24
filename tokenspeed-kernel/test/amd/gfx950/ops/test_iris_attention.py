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

"""Attention producer ownership and reuse of the existing MoE communication state."""

import re
import socket
from contextlib import ExitStack
from datetime import timedelta
from itertools import product

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from iris_dist_utils import require_iris
from tokenspeed_kernel.platform import ArchVersion, current_platform
from utils import assert_no_triton_compile, is_amd

pytestmark = pytest.mark.skipif(not is_amd(), reason="Iris requires AMD ROCm")


@pytest.fixture(autouse=True)
def _require_iris():
    require_iris()


# Every residual case once, and each operation on the first and last rank,
# whose peer offsets and local-term position in the sum differ the most.
@pytest.mark.parametrize(
    "operation,has_residual,residual_is_sharded,rank",
    (
        pytest.param("reduce", False, False, 0, id="reduce-False-False-0"),
        pytest.param("reduce", True, False, 7, id="reduce-True-False-7"),
        pytest.param("reduce", True, True, 0, id="reduce-True-True-0"),
        pytest.param("published", False, False, 7, id="published-False-False-7"),
        pytest.param("published", True, True, 0, id="published-True-True-0"),
        pytest.param("gather", False, False, 0, id="gather-False-False-0"),
        pytest.param("gather", False, False, 7, id="gather-False-False-7"),
    ),
)
def test_attention_row_vector_codegen(
    rank, operation, has_residual, residual_is_sharded, tmp_path
):
    """Preserve vector payload traffic and completion signaling for runtime rows."""
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded import (
        iris_k3attn_pull_scatter,
        iris_k3attn_pull_scatter_published,
        iris_k3attn_push_gather,
    )

    fn = {
        "reduce": iris_k3attn_pull_scatter,
        "published": iris_k3attn_pull_scatter_published,
        "gather": iris_k3attn_push_gather,
    }[operation]
    constants = {
        "RANK": rank,
        "BLOCK_ELEMENTS": 2048,
        "NUM_PROGRAMS": 24 if operation == "reduce" else 32,
        "NUM_WARPS": 4,
    }
    policy = iris_arch_policy(ArchVersion(9, 5))
    if operation != "gather":
        constants["HAS_RESIDUAL"] = has_residual
        constants["RESIDUAL_IS_SHARDED"] = residual_is_sharded
        constants["PEER_PAYLOAD_LOAD_CACHE"] = policy.peer_payload_load
    else:
        constants["PEER_PAYLOAD_STORE_CACHE"] = policy.peer_payload_store
        constants["PUBLISH_WITH_RELEASE"] = policy.publish_with_release
        constants["WAIT_STORES"] = policy.wait_stores
    if operation == "published":
        constants["TILE_ROWS"] = 256
    signature = {}
    for name in fn.arg_names:
        if name in constants:
            continue
        if name.startswith("heap_base_"):
            signature[name] = "i64"
        elif name in ("LOCAL_ROWS", "PARTITION_ELEMENTS") or name.startswith("TARGET"):
            signature[name] = "i32"
        elif name in ("ready_flags", "counters"):
            signature[name] = "*i32"
        else:
            signature[name] = "*bf16"
    source = gluon._runtime.GluonASTSource(
        fn,
        signature,
        constexprs=constants,
        # Only pointers/bases are aligned; odd runtime row counts have no hint.
        attrs={
            (index,): [["tt.divisibility", 16]]
            for index, name in enumerate(fn.arg_names)
            if name in signature and signature[name] != "i32"
        },
    )
    kernel = triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
        options={"num_warps": 4},
    )
    assembly = kernel.asm["amdgcn"]
    (
        tmp_path / f"attention-{operation}-{residual_is_sharded}-rank{rank}.amdgcn"
    ).write_text(assembly)
    lines = assembly.splitlines()
    loads = 1 if operation == "gather" else 8 + int(has_residual)
    stores = 8 if operation == "gather" else 1
    assert sum("buffer_load_dwordx4" in line for line in lines) == loads
    assert sum("buffer_store_dwordx4" in line for line in lines) == stores
    if operation == "gather":
        assert (
            sum("buffer_store_dwordx4" in line and "sc0 sc1" in line for line in lines)
            == 8
        )
        # Complete every subgroup's stores and synchronize before setting flags.
        payload_end = assembly.rindex("\tbuffer_store_dwordx4")
        flag_store = assembly.index("\tglobal_store_dword", payload_end)
        completion = assembly[payload_end:flag_store]
        wait = completion.index("\ts_waitcnt vmcnt(0)")
        barrier = completion.index("\ts_barrier")
        assert wait < barrier
        assert "s_and_saveexec" not in completion[:barrier]
    assert not re.search(r"\bbuffer_(?:load_ushort|store_short)\b", assembly)


def _reference_mix(prefix, history, score, norm, valid_blocks):
    # An independent FP64 softmax avoids treating a different subgroup
    # reduction tree's rounding at the two BF16 boundaries as the oracle.
    output = torch.empty_like(prefix)
    for start in range(0, prefix.shape[0], 256):
        end = start + 256
        values = torch.cat(
            (history[:valid_blocks, start:end], prefix[None, start:end]), dim=0
        ).double()
        logits = (values * score.double() * norm.double()).sum(-1)
        logits *= torch.rsqrt(values.square().mean(-1) + 1e-6)
        mixed = (logits.softmax(0)[..., None] * values).sum(0)
        mixed = mixed.bfloat16().double()
        output[start:end] = (
            mixed
            * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + 1e-6)
            * norm.double()
        ).bfloat16()
    return output


def _attention_worker(rank: int, port: int) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=8,
        timeout=timedelta(seconds=180),
    )
    try:
        group = dist.new_group(backend="nccl", timeout=timedelta(seconds=180))
        _check_attention_mix(rank, device, group)
    finally:
        dist.destroy_process_group()


def _check_attention_mix(
    rank: int, device: torch.device, group: dist.ProcessGroup
) -> None:
    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
        prepare_k3_communication,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded import (
        iris_k3attn_mix_push_gather,
        iris_k3attn_pull_scatter,
        iris_k3attn_push_gather,
        k3_fuses_mix,
        k3_launch_config,
    )

    k3_state = prepare_k3_communication(
        group=group,
        rank_in_group=rank,
        staged_max_numel=0,
        producer_direct_max_numel=8192 * 10752,
        attnres_max_numel=0,
        attnres_max_rows=0,
        enable_lamport=True,
        sharded_max_rows=8192,
        dtype=torch.bfloat16,
        device=device,
        all_reduce=None,
    )
    state = k3_state.all_reduce
    sharded = k3_state.sharded
    buffers = (
        state.producer.data,
        state.producer_pull.scratch,
        state.producer_pull.ready_flags,
        sharded.output,
        sharded.gather_flags,
    )
    pointers = tuple(t.data_ptr() for t in buffers)
    gen = torch.Generator(device=device)
    held_mix = None
    warmed_variants = set()
    for m in (
        56,
        57,
        64,
        128,
        256,
        512,
        520,
        848,
        1024,
        2048,
        4096,
        6224,
        8144,
        8192,
    ):
        partial = state.acquire_outputs(((m, 7168),))[0]
        gen.manual_seed(31729 + rank)
        source = (
            torch.randn((m, 7168), device=device, dtype=torch.bfloat16, generator=gen)
            / 8
        )
        gen.manual_seed(84003)
        residual = torch.randn(
            (m, 7168), device=device, dtype=torch.bfloat16, generator=gen
        )
        if m == 520:
            # Also cover padding between tokens, beyond the model's ordinary
            # block-major storage used by the remaining cases.
            history = torch.randn(
                (m, 12, 7168), device=device, dtype=torch.bfloat16, generator=gen
            ).transpose(0, 1)
        else:
            history = torch.randn(
                (12, m, 7168), device=device, dtype=torch.bfloat16, generator=gen
            )
        score = (
            torch.randn((7168,), device=device, dtype=torch.bfloat16, generator=gen)
            / 128
        )
        norm = torch.ones_like(score)
        reduced = source.float()
        dist.all_reduce(reduced, group=group)
        reduced = reduced.to(torch.bfloat16)
        partial.copy_(source)
        ordinary = state.all_reduce_symmetric((partial,))[0].clone()
        # FP32 RCCL may add in another order at BF16 rounding ties. Require
        # agreement with that oracle within a BF16 ulp, and exact preservation
        # of the existing Iris tree below.
        torch.testing.assert_close(ordinary, reduced, atol=0.001953125, rtol=0.0078125)
        reduced = ordinary
        # Invalid row counts reject before history or residual specialization.
        histories = (0, 4, 7, 8, 11) if m % 8 == 0 else (0,)
        for prefix, valid_blocks in product((None, residual), histories):
            partial.copy_(source)
            if rank == m % 8:
                torch.cuda._sleep(100_000)
            expected = reduced if prefix is None else reduced + prefix
            if held_mix is not None:
                for tensor, reference in held_mix:
                    torch.testing.assert_close(tensor, reference, atol=0, rtol=0)
            if m % 8 == 0:
                reference_mixed = _reference_mix(
                    expected, history, score, norm, valid_blocks
                )
                partial.copy_(source)
                variant = (
                    k3_fuses_mix(m, valid_blocks),
                    valid_blocks,
                    prefix is not None,
                    history.stride(1),
                    k3_launch_config(m),
                )
                with ExitStack() as stack:
                    if variant in warmed_variants:
                        for kernel in (
                            iris_k3attn_pull_scatter,
                            iris_k3attn_push_gather,
                            iris_k3attn_mix_push_gather,
                        ):
                            stack.enter_context(assert_no_triton_compile(kernel))
                    mixed = k3_state.attention_mix(
                        partial,
                        prefix,
                        history,
                        score,
                        norm,
                        eps=1e-6,
                        out_norm_weight=norm,
                        out_norm_eps=1e-6,
                        num_valid_blocks=valid_blocks,
                        residual_is_sharded=False,
                        published=None,
                        defer_gather=False,
                    )
                warmed_variants.add(variant)
                assert mixed is not None
                shard, activation = mixed
                assert shard.shape == (m // 8, 7168)
                assert activation.data_ptr() == sharded.output.data_ptr()
                assert shard.data_ptr() != state.producer_pull.scratch.data_ptr()
                torch.testing.assert_close(
                    shard, expected[rank * m // 8 : (rank + 1) * m // 8], atol=0, rtol=0
                )
                # FP32 reductions can round on opposite sides of a BF16
                # midpoint in both the mix and the output normalization.
                torch.testing.assert_close(
                    activation,
                    reference_mixed,
                    atol=1 / 512,
                    rtol=1 / 64,
                    msg=lambda message: (
                        f"M={m}, history={valid_blocks}, residual={prefix is not None}: {message}"
                    ),
                )
                if m in (56, 64) and valid_blocks in (4, 11):
                    # Exercise both fusion choices at the new lower boundary.
                    torch.cuda.synchronize()
                    dist.barrier()
                    small_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(small_graph):
                        partial.copy_(source)
                        captured = k3_state.attention_mix(
                            partial,
                            prefix,
                            history,
                            score,
                            norm,
                            eps=1e-6,
                            out_norm_weight=norm,
                            out_norm_eps=1e-6,
                            num_valid_blocks=valid_blocks,
                            residual_is_sharded=False,
                            published=None,
                            defer_gather=False,
                        )
                    assert captured is not None
                    for sign in (-1, 1):
                        source.neg_()
                        small_graph.replay()
                        reference_prefix = reduced * sign
                        if prefix is not None:
                            reference_prefix += prefix
                        torch.testing.assert_close(
                            captured[0],
                            reference_prefix[rank * m // 8 : (rank + 1) * m // 8],
                            atol=0,
                            rtol=0,
                        )
                        torch.testing.assert_close(
                            captured[1],
                            _reference_mix(
                                reference_prefix, history, score, norm, valid_blocks
                            ),
                            atol=1 / 512,
                            rtol=1 / 64,
                        )
                held_mix = ((shard, shard.clone()), (activation, activation.clone()))
            else:
                # Peers must not enter the next valid collective while a
                # slower rank is asserting that rejection left flags intact.
                torch.cuda.synchronize()
                dist.barrier()
                flags_before = state.producer_pull.ready_flags.clone()
                assert (
                    k3_state.attention_mix(
                        partial,
                        prefix,
                        history,
                        score,
                        norm,
                        eps=1e-6,
                        out_norm_weight=norm,
                        out_norm_eps=1e-6,
                        num_valid_blocks=valid_blocks,
                        residual_is_sharded=False,
                        published=None,
                        defer_gather=False,
                    )
                    is None
                )
                torch.testing.assert_close(
                    flags_before, state.producer_pull.ready_flags
                )
                dist.barrier()
        # The ordinary reduction overwrites both scratch and its result buffer.
        partial.copy_(source)
        state.all_reduce_symmetric((partial,))
        if held_mix is not None:
            for tensor, reference in held_mix:
                torch.testing.assert_close(tensor, reference, atol=0, rtol=0)

    m = 512
    partial = state.acquire_outputs(((m, 7168),))[0]
    source = source[:m].contiguous()
    residual = residual[:m].contiguous()
    reduced = reduced[:m].contiguous()
    history = history[:, :m]
    partial.copy_(source)
    flags_before = state.producer_pull.ready_flags.clone()
    for operand, prefix in (
        (partial[:0], None),
        (partial.clone(), residual),
        (partial, residual.float()),
        (partial, partial),
        (partial, sharded.output[1 : m + 1]),
        (partial, residual.as_strided(residual.shape, (1, m))),
        (partial.as_strided(partial.shape, (1, m)), None),
    ):
        assert (
            k3_state.attention_mix(
                operand,
                prefix,
                history,
                score,
                norm,
                eps=1e-6,
                out_norm_weight=norm,
                out_norm_eps=1e-6,
                num_valid_blocks=8,
                residual_is_sharded=False,
                published=None,
                defer_gather=False,
            )
            is None
        )
    torch.testing.assert_close(flags_before, state.producer_pull.ready_flags)
    torch.testing.assert_close(partial, source)

    # The projection capacity is wider than the result capacity. Check both
    # before publishing an entry flag, even when there is no history to read.
    oversized = state.acquire_outputs(((8200, 7168),))[0]
    assert (
        k3_state.attention_mix(
            oversized,
            None,
            oversized.new_empty((0, 8200, 7168)),
            score,
            norm,
            eps=1e-6,
            out_norm_weight=norm,
            out_norm_eps=1e-6,
            num_valid_blocks=0,
            residual_is_sharded=False,
            published=None,
            defer_gather=False,
        )
        is None
    )
    torch.testing.assert_close(flags_before, state.producer_pull.ready_flags)
    torch.testing.assert_close(partial, source)
    for blocks, scorer, epsilon in (
        (history.float(), score, 1e-6),
        (history, score[:-1], 1e-6),
        (history, score.float(), 1e-6),
        (history, partial.view(-1)[:7168], 1e-6),
        (partial[None].expand(8, -1, -1), score, 1e-6),
        (history, score, 0.0),
        (history, score, float("nan")),
    ):
        assert (
            k3_state.attention_mix(
                partial,
                residual,
                blocks,
                scorer,
                norm,
                eps=epsilon,
                out_norm_weight=norm,
                out_norm_eps=1e-6,
                num_valid_blocks=8,
                residual_is_sharded=False,
                published=None,
                defer_gather=False,
            )
            is None
        )
    torch.testing.assert_close(flags_before, state.producer_pull.ready_flags)
    torch.testing.assert_close(partial, source)
    # Peers must not enter the MoE tail collective below while a slower rank
    # is still asserting that the rejections left its flags intact.
    dist.barrier()

    # A real MoE tail shares the input, scratch, and epochs with attention.
    gen.manual_seed(3004)
    weight = (
        torch.randn((7168, 3584), device=device, dtype=torch.bfloat16, generator=gen)
        / 64
    )
    moe_prefix = reduced + residual
    expected_activation = _reference_mix(moe_prefix, history, score, norm, 8)
    # The previous MoE result is the production residual. Each owner must finish
    # reading its rows before the attention gather overwrites those same rows.
    stored_residual = sharded.output[:m]
    stored_residual.copy_(residual)
    partial.copy_(source)
    alias_result = k3_state.attention_mix(
        partial,
        stored_residual,
        history,
        score,
        norm,
        eps=1e-6,
        out_norm_weight=norm,
        out_norm_eps=1e-6,
        num_valid_blocks=8,
        residual_is_sharded=False,
        published=None,
        defer_gather=False,
    )
    assert alias_result is not None
    torch.testing.assert_close(
        alias_result[0], moe_prefix[rank * m // 8 : (rank + 1) * m // 8], atol=0, rtol=0
    )
    torch.testing.assert_close(
        alias_result[1], expected_activation, atol=1 / 512, rtol=1 / 64
    )
    moe_sources = tuple(
        torch.full((m, width), (rank + 1) / 32, device=device, dtype=torch.bfloat16)
        for width in (3584, 7168)
    )
    inputs = state.acquire_outputs(((m, 3584), (m, 7168)))
    for out, value in zip(inputs, moe_sources, strict=True):
        out.copy_(value)
    expected_moe = k3_state.moe_tail(
        *inputs,
        moe_prefix,
        weight,
        prefix_is_sharded=False,
        norm_weight=None,
        eps=None,
        shared_reduced=None,
    )
    assert expected_moe is not None
    expected_moe = expected_moe.clone()
    results = []

    def sequence():
        partial.copy_(source)
        first = state.all_reduce_symmetric((partial,))[0].clone() + residual
        partial.copy_(source)
        mixed = k3_state.attention_mix(
            partial,
            residual,
            history,
            score,
            norm,
            eps=1e-6,
            out_norm_weight=norm,
            out_norm_eps=1e-6,
            num_valid_blocks=8,
            residual_is_sharded=False,
            published=None,
            defer_gather=False,
        )
        assert mixed is not None
        shard, activation = mixed
        activation = activation.clone()
        inputs = state.acquire_outputs(((m, 3584), (m, 7168)))
        for out, value in zip(inputs, moe_sources, strict=True):
            out.copy_(value)
        moe = k3_state.moe_tail(
            *inputs,
            shard,
            weight,
            prefix_is_sharded=True,
            norm_weight=None,
            eps=None,
            shared_reduced=None,
        )
        assert moe is not None
        partial.copy_(source)
        second = state.all_reduce_symmetric((partial,))[0].clone()
        results[:] = [first, second, shard, activation, moe]

    sequence()
    torch.cuda.synchronize()
    dist.barrier()
    capture_stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        sequence()
    for _ in range(8):
        graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(results[0], reduced + residual, atol=0, rtol=0)
    torch.testing.assert_close(results[1], reduced, atol=0, rtol=0)
    torch.testing.assert_close(
        results[2], moe_prefix[rank * m // 8 : (rank + 1) * m // 8], atol=0, rtol=0
    )
    torch.testing.assert_close(
        results[3], expected_activation, atol=1 / 512, rtol=1 / 64
    )
    torch.testing.assert_close(results[4], expected_moe, atol=0, rtol=0)
    for initial_epoch in (2**31 - 3, -3):
        torch.cuda.synchronize()
        dist.barrier()
        state.producer_pull.ready_flags.fill_(initial_epoch)
        sharded.gather_flags.fill_(initial_epoch)
        torch.cuda.synchronize()
        dist.barrier()
        for repeat in range(4):
            # Change producer data between replays, and cross both epoch wraps.
            source.fill_((rank + 1) * (repeat + 1) / 128)
            residual.fill_((repeat + 1) / 64)
            reduced = torch.full_like(source, 36 * (repeat + 1) / 128)
            moe_prefix = reduced + residual
            expected_activation = _reference_mix(moe_prefix, history, score, norm, 8)
            for out, value in zip(inputs, moe_sources, strict=True):
                out.copy_(value)
            reference_moe = k3_state.moe_tail(
                *inputs,
                moe_prefix,
                weight,
                prefix_is_sharded=False,
                norm_weight=None,
                eps=None,
                shared_reduced=None,
            )
            assert reference_moe is not None
            expected_moe = reference_moe.clone()
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(results[0], moe_prefix, atol=0, rtol=0)
            torch.testing.assert_close(results[1], reduced, atol=0, rtol=0)
            torch.testing.assert_close(
                results[2],
                moe_prefix[rank * m // 8 : (rank + 1) * m // 8],
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                results[3], expected_activation, atol=1 / 512, rtol=1 / 64
            )
            torch.testing.assert_close(results[4], expected_moe, atol=0, rtol=0)
    assert pointers == tuple(t.data_ptr() for t in buffers)


@pytest.mark.skipif(
    not current_platform().is_cdna4 or torch.cuda.device_count() < 8,
    reason="requires eight CDNA4 GPUs",
)
def test_attention_mix_reuses_moe_state():
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(_attention_worker, args=(port,), nprocs=8, join=True)
