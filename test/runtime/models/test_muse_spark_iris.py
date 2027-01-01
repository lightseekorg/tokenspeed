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

"""Muse Spark's communication runtime on the Iris collectives: QKVG and routed
weight ownership, ordinary all-reduce, expert-TP routes and the owned forward."""

import importlib.util
import os
import sys
import traceback
from contextlib import nullcontext
from functools import partial
from test.runtime.rank_workers_test_utils import file_rendezvous
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.platform import current_platform

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu", exclusive_group="process-groups")

pytestmark = pytest.mark.skipif(
    not current_platform().is_cdna4, reason="Muse Iris fusions require gfx950"
)


def _kernel_test_utils():
    kernel_test_dir = os.path.join(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        ),
        "tokenspeed-kernel",
        "test",
    )
    spec = importlib.util.spec_from_file_location(
        "muse_spark_iris_kernel_test_utils", os.path.join(kernel_test_dir, "utils.py")
    )
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


_utils = _kernel_test_utils()
assert_no_triton_compile = _utils.assert_no_triton_compile


def _skip_if_unsupported(world_size: int, reason_prefix: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip(f"CUDA/ROCm is required for {reason_prefix}")
    if world_size > torch.cuda.device_count():
        pytest.skip(f"Need {world_size} GPUs, have {torch.cuda.device_count()}")
    if not current_platform().is_amd:
        pytest.skip(f"{reason_prefix} only targets AMD ROCm")
    try:
        import iris  # noqa: F401
    except ImportError:
        pytest.skip("iris is not installed")


def _spawn_and_collect(worker_fn, args, world_size: int) -> None:
    error_dict = mp.Manager().dict()
    mp.spawn(
        worker_fn,
        args=args + (error_dict,),
        nprocs=world_size,
        join=True,
    )

    if error_dict:
        raise RuntimeError("\n".join(f"Rank {r}: {e}" for r, e in error_dict.items()))


def _communication_worker(rank, world_size, rendezvous, check, backend, error_dict):
    try:
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        dist.init_process_group(
            backend,
            init_method=rendezvous,
            rank=rank,
            world_size=world_size,
        )
        check(rank, world_size, device)
    except Exception:
        error_dict[rank] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _muse_boundary_norms(device):
    """A Muse layer's post-attention norm (no weight) and pre-feedforward norm,
    with the model's zero-centered gain, on device in BF16."""
    from tokenspeed.runtime.models.muse_spark import (
        ZERO_CENTERED_GAIN_OFFSET,
        MuseSparkRMSNorm,
    )

    post_norm = MuseSparkRMSNorm(
        hidden_size=8192,
        eps=1e-6,
        has_weight=False,
        weight_offset=ZERO_CENTERED_GAIN_OFFSET,
    )
    pre_norm = MuseSparkRMSNorm(
        hidden_size=8192,
        eps=1e-6,
        has_weight=True,
        weight_offset=ZERO_CENTERED_GAIN_OFFSET,
    ).to(device=device, dtype=torch.bfloat16)
    # Equal on every rank, without moving the caller's random stream.
    generator = torch.Generator(device=device).manual_seed(7)
    with torch.no_grad():
        pre_norm.weight.copy_(torch.randn(8192, device=device, generator=generator) / 8)
    return post_norm, pre_norm


def _muse_routed_norm(device):
    """A Muse layer's norm of the routed expert outputs, on device in BF16."""
    from tokenspeed.runtime.models.muse_spark import (
        ZERO_CENTERED_GAIN_OFFSET,
        MuseSparkRMSNorm,
    )

    norm = MuseSparkRMSNorm(
        hidden_size=4096,
        eps=1e-6,
        has_weight=True,
        weight_offset=ZERO_CENTERED_GAIN_OFFSET,
    ).to(device=device, dtype=torch.bfloat16)
    # Equal on every rank, without moving the caller's random stream.
    generator = torch.Generator(device=device).manual_seed(9)
    with torch.no_grad():
        norm.weight.normal_(std=0.1, generator=generator)
    return norm


def test_cached_fp8_exchange_warmup(monkeypatch):
    pytest.importorskip("iris")
    from tokenspeed_kernel.ops.communication._iris.muse_spark import MuseIrisState

    from tokenspeed.runtime.models import muse_spark

    # Exercise the real ownership limits without allocating a symmetric heap.
    state = MuseIrisState.__new__(MuseIrisState)
    state.world_size = 4
    state.row_boundary_supported = True
    state.owned_route_max_rows = 8192
    state.all_reduce = SimpleNamespace(
        producer_direct_max_numel=16384 * 8192,
        producer_pull=SimpleNamespace(scratch=torch.empty(4096, 8192, device="meta")),
    )
    layer = SimpleNamespace(self_attn=SimpleNamespace(owned_output_proj=object()))
    owner = SimpleNamespace(
        model=SimpleNamespace(iris_state=state, layers=[layer]),
        mapping=SimpleNamespace(moe=SimpleNamespace(tp_size=1)),
    )
    warm = muse_spark.MuseSparkForConditionalGeneration.extra_extend_warmup_rows
    args = muse_spark.global_server_args_dict
    monkeypatch.setitem(args, "prefill_collective_payload", "bf16")
    fp8 = torch.float8_e4m3fn
    assert warm(owner, 8192, fp8) == ()
    assert warm(owner, 8224, fp8) == (8192,)
    assert warm(owner, 16384, fp8) == ()
    assert warm(owner, 16448, fp8) == (8192,)
    assert warm(owner, 8224, torch.bfloat16) == ()

    owner.mapping.moe.tp_size = 4
    assert warm(owner, 16384, fp8) == (8192,)
    monkeypatch.setitem(args, "prefill_collective_payload", "int8-block16")
    assert warm(owner, 8224, fp8) == ()


def _prepare_muse_backend(
    world_size, projection, moe, *, expert_tp_size, max_num_tokens=8192
):
    from tokenspeed.runtime.distributed import process_group_manager as pgm
    from tokenspeed.runtime.distributed.comm_backend.registry import (
        initialize_comm_backend,
    )
    from tokenspeed.runtime.models.muse_spark import MuseSparkForConditionalGeneration

    group = tuple(range(world_size))
    pgm.process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
    backend = initialize_comm_backend()
    if projection is None:
        projection = SimpleNamespace(iris_state=None)
    device = torch.device("cuda", torch.cuda.current_device())
    if moe is None:
        moe = SimpleNamespace(
            iris_state=None,
            pre_expert_proj=None,
            post_expert_proj=None,
            down_columns=None,
            post_expert_norm=_muse_routed_norm(device),
        )
    # Preparation warms the attention boundary with the first layer's norms and
    # the MLP boundary with its post-feedforward norm and the next layer's input
    # norm. Both have a weight, like the pre-feedforward norm.
    post_norm, pre_norm = _muse_boundary_norms(device)
    layer = SimpleNamespace(
        iris_state=None,
        self_attn=SimpleNamespace(
            iris_state=None, qkv_proj=projection, owned_heads_to_owners=False
        ),
        mlp=moe,
        post_attention_layernorm=post_norm,
        pre_feedforward_layernorm=pre_norm,
        post_feedforward_layernorm=pre_norm,
        input_layernorm=pre_norm,
    )
    owner = SimpleNamespace(
        mapping=SimpleNamespace(
            pp_size=1,
            attn=SimpleNamespace(tp_size=world_size, tp_group=group),
            moe=SimpleNamespace(
                tp_ep_group=group,
                tp_size=expert_tp_size,
                ep_size=world_size // expert_tp_size,
            ),
        ),
        config=SimpleNamespace(
            hidden_size=8192, moe_hidden_size=4096, num_experts_per_tok=8
        ),
        # The model's config says whether its monokernels share the heap.
        model=SimpleNamespace(
            iris_state=None,
            layers=[layer, SimpleNamespace(**vars(layer))],
            config=SimpleNamespace(decode_monokernel=False),
            owned_projections=None,
        ),
    )
    prepare = MuseSparkForConditionalGeneration.prepare_communication_runtime
    assert prepare(owner, max_num_tokens)
    state = owner.model.iris_state
    assert prepare(owner, max_num_tokens)
    assert owner.model.iris_state is state
    assert projection.iris_state is state and moe.iris_state is state
    assert backend.get_prepared_all_gather(group, torch.bfloat16) is state.gather
    return group, state


def _muse_owned_qkvg_worker(rank, world_size, device):
    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.bfloat16)
    from tokenspeed_kernel.ops.attention.prologue import (
        HeadKVCache,
        HeadNorm,
        RopeStyle,
        Rotary,
        gqa_prologue,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.all_to_all import (
        iris_a2a_heads_to_owners,
        iris_a2a_transpose_qkvg,
        iris_fused_a2a_transpose_qkvg_norm_rope,
    )

    from tokenspeed.runtime.models.muse_spark import (
        MUSE_OWNED_QKVG_MIN_TOKENS,
        QKVOGateParallelLinear,
    )

    group = tuple(range(world_size))
    with torch.device(device):
        projection = QKVOGateParallelLinear(
            hidden_size=8192,
            head_size=64,
            total_num_heads=128,
            total_num_kv_heads=16,
            quant_config=None,
            prefix="model.layers.1.self_attn.qkv_proj",
            tp_rank=rank,
            tp_size=world_size,
            tp_group=group,
            replicate_for_owned_rows=True,
        )
    group, state = _prepare_muse_backend(world_size, projection, None, expert_tp_size=1)
    # The owners' gate buffer: sized once from the owned-row limit, and every
    # acquisition (every layer, every row count) reuses its storage.
    state.prepare_owned_gate()
    storage = state.owned_gate
    limit = state.all_reduce.producer_direct_max_numel // 8192
    assert storage.shape == ((limit + world_size - 1) // world_size, 8192)
    small, large = state.acquire_owned_gate(2048), state.acquire_owned_gate(8191)
    assert small.data_ptr() == large.data_ptr() == storage.data_ptr()
    assert small.shape[0] == 2048 // world_size
    assert large.shape[0] == (8191 + world_size - 1) // world_size
    state.prepare_owned_gate()
    assert state.owned_gate is storage
    full_weights = {}
    expected_columns = []
    for index, (name, width) in enumerate(
        (("q", 8192), ("k", 1024), ("v", 1024), ("g", 8192))
    ):
        weight = torch.zeros(width, 8192, device=device)
        columns = (torch.arange(width, device=device) * 13 + index * 17) % 8192
        weight[torch.arange(width, device=device), columns] = 1
        full_weights[name] = weight
        projection.weight_loader(projection.weight, weight, name)
        expected_columns.append(
            columns[rank * (width // world_size) : (rank + 1) * (width // world_size)]
        )
    expected_columns = torch.cat(expected_columns)
    parameter_pointer = projection.weight.data_ptr()
    local_pointer = projection._local_weight().data_ptr()

    angles = torch.arange(16384, device=device, dtype=torch.float32)[:, None] / (
        torch.arange(32, device=device, dtype=torch.float32)[None, :] + 1
    )
    rope = torch.cat((angles.cos(), angles.sin()), dim=1)
    nope = torch.empty((1, 0), device=device, dtype=torch.float32)
    eps, q_scale = 1e-5, 5.4730064863875
    norm = HeadNorm(
        torch.full((64,), q_scale, device=device, dtype=torch.float32),
        torch.ones((64,), device=device, dtype=torch.float32),
        0.0,
        eps,
        round_before_rope=False,
        batch_invariant=False,
    )

    def make_inputs(rows):
        local_rows = (rows + world_size - 1) // world_size
        first = rank * local_rows
        valid = min(local_rows, rows - first)
        full = (
            (
                torch.arange(rows, device=device)[:, None] % 13
                + torch.arange(8192, device=device)[None, :] % 7
            )
            / 16
        ).bfloat16()
        local = torch.full((local_rows, 8192), float("nan"), device=device)
        local[:valid].copy_(full[first : first + valid])
        poison = torch.full((rows, 8192), rank + 1, dtype=torch.bfloat16, device=device)
        positions = (
            torch.arange(rows, device=device, dtype=torch.int64) * 17 + 31
        ) % 16384
        k_cache = torch.empty(
            (rows, 16 // world_size, 64), dtype=torch.bfloat16, device=device
        )
        cache = HeadKVCache(
            k_cache,
            torch.empty_like(k_cache),
            None,
            torch.arange(rows, device=device, dtype=torch.int64),
        )
        # This rank's attention heads of every row, distinct per rank.
        heads = (
            (
                torch.arange(rows, device=device)[:, None] % 11
                + torch.arange(8192 // world_size, device=device)[None, :] % 5
                + rank * 3
            )
            / 8
        ).bfloat16()
        return full, local, poison, positions, cache, heads

    def check_owned_heads(heads, owned_heads):
        """The owner's rows of every rank's heads match an all-gather."""
        rows = heads.shape[0]
        everyone = [torch.empty_like(heads) for _ in range(world_size)]
        dist.all_gather(everyone, heads)
        first = rank * owned_heads.shape[0]
        valid = max(0, min(owned_heads.shape[0], rows - first))
        expected = torch.zeros_like(owned_heads)
        expected[:valid] = torch.cat(
            [peer[first : first + valid] for peer in everyone], dim=1
        )
        torch.testing.assert_close(
            owned_heads.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
        )

    def check_local_gate(output, fused, local_gate):
        """Without the gate the exchanges return the same Q/K/V bits, and the
        owner keeps its rows of every rank's gate, in the heads' column order."""
        qkv, owner_gate, fused_qkv = local_gate
        qkv_width = 10240 // world_size
        torch.testing.assert_close(
            qkv.view(torch.int16),
            output[:, :qkv_width].view(torch.int16),
            rtol=0,
            atol=0,
        )
        assert fused_qkv[3] is None
        for actual, expected in zip(fused_qkv[:3], fused[:3]):
            torch.testing.assert_close(
                actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
            )
        rows = output.shape[0]
        everyone = [torch.empty_like(output) for _ in range(world_size)]
        dist.all_gather(everyone, output.contiguous())
        first = rank * owner_gate.shape[0]
        valid = max(0, min(owner_gate.shape[0], rows - first))
        expected = torch.zeros_like(owner_gate)
        expected[:valid] = torch.cat(
            [peer[first : first + valid, qkv_width:] for peer in everyone], dim=1
        )
        torch.testing.assert_close(
            owner_gate.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
        )

    inputs = [make_inputs(rows) for rows in (2047, 2048, 8191)]

    def run(item):
        full, local, poison, positions, cache, heads = item
        generic = state.all_reduce.acquire_outputs(
            ((state.reduction.push_max_numel + 8192,),)
        )[0]
        generic.fill_(rank + 1)
        previous = state.reduce_outputs((generic,))[0]
        fused = reference = owned_heads = local_gate = None
        if full.shape[0] >= MUSE_OWNED_QKVG_MIN_TOKENS:
            projected = projection.project_owned_rows(local, full.shape[0])
            owner_gate = state.owned_gate_columns(projected, full.shape[0])
            # The next call reuses the gate buffer; keep these bits.
            assert owner_gate.data_ptr() == state.owned_gate.data_ptr()
            owner_gate = owner_gate.clone()
            output = state.all_to_all_transpose_qkvg(
                projected, full.shape[0], payload="bf16", gate=True
            )
            qkv = state.all_to_all_transpose_qkvg(
                projected, full.shape[0], payload="bf16", gate=False
            )
            table = rope if full.shape[0] < 4096 else nope
            q, k, v, gate = output.split(
                tuple(width // world_size for width in (8192, 1024, 1024, 8192)), dim=-1
            )
            prepared = gqa_prologue(
                q,
                k,
                v,
                norm=norm,
                rotary=(
                    Rotary(table, positions, RopeStyle.GPTJ, None)
                    if table.shape[1]
                    else None
                ),
                cache=cache,
                query_dtype=q.dtype,
                return_kv=True,
                solution="triton",
                override=None,
            )
            reference = (prepared.q, prepared.k, prepared.v, gate)
            projected = projection.project_owned_rows(local, full.shape[0])
            if rank == full.shape[0] % world_size:
                torch.cuda._sleep(20000)
            fused = state.all_to_all_transpose_qkvg_norm_rope(
                projected,
                full.shape[0],
                positions,
                table,
                eps,
                q_scale,
                payload="bf16",
                gate=True,
            )
            projected = projection.project_owned_rows(local, full.shape[0])
            fused_qkv = state.all_to_all_transpose_qkvg_norm_rope(
                projected,
                full.shape[0],
                positions,
                table,
                eps,
                q_scale,
                payload="bf16",
                gate=False,
            )
            local_gate = (qkv, owner_gate, fused_qkv)
            if rank == (full.shape[0] + 1) % world_size:
                torch.cuda._sleep(20000)
            owned_heads = state.all_to_all_heads_to_owners(heads, full.shape[0])
        else:
            normalized = state.all_gather_owned_rows(
                local, full.shape[0], True, exit_wait=True
            )
            output, _ = projection(normalized)
        # O's next producer can overwrite every old QKVG source address.
        reduced = state.reduce_scatter_owned_rows(
            poison, payload="bf16", exit_wait=True
        )
        gathered = state.all_gather_owned_rows(
            reduced, full.shape[0], True, exit_wait=True
        )
        return output, gathered, previous, fused, reference, owned_heads, local_gate

    def sequence():
        return [run(item) for item in inputs]

    sequence()
    state.row_gather_flags.fill_(2**32 - 2)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = sequence()
    for replay in range(4):
        gain = 2 ** (replay + 1)
        for name, weight in full_weights.items():
            weight.mul_(2)
            projection.weight_loader(projection.weight, weight, name)
        assert projection.weight.data_ptr() == parameter_pointer
        assert projection._local_weight().data_ptr() == local_pointer
        for full, local, _, positions, _, heads in inputs:
            heads.add_(1 / 8)
            positions.add_(97).remainder_(16384)
            full.add_(1 / 16)
            first = rank * local.shape[0]
            valid = min(local.shape[0], full.shape[0] - first)
            local[:valid].copy_(full[first : first + valid])
        if rank == replay:
            torch.cuda._sleep(10000)
        graph.replay()
        for (full, *_, heads), (
            output,
            gathered,
            previous,
            fused,
            reference,
            owned_heads,
            local_gate,
        ) in zip(inputs, outputs):
            if owned_heads is not None:
                check_owned_heads(heads, owned_heads)
            if local_gate is not None:
                check_local_gate(output, fused, local_gate)
            if fused is not None:
                for actual, expected in zip(fused, reference):
                    assert actual.is_contiguous() and bool(torch.isfinite(actual).all())
                    torch.testing.assert_close(
                        actual.view(torch.int16),
                        expected.view(torch.int16),
                        rtol=0,
                        atol=0,
                    )
            expected = full.index_select(1, expected_columns) * gain
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            torch.testing.assert_close(
                gathered,
                torch.full_like(gathered, world_size * (world_size + 1) // 2),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                previous,
                torch.full_like(previous, world_size * (world_size + 1) // 2),
                rtol=0,
                atol=0,
            )
        small = inputs[0][0][:4].contiguous()
        small_output, _ = projection(small)
        torch.testing.assert_close(
            small_output,
            small.index_select(1, expected_columns) * gain,
            rtol=0,
            atol=0,
        )
    # The largest owned-row round the producer holds: its last rows sit at
    # the far end of the heads all-to-all's source and output.
    capacity = state.all_reduce.producer_direct_max_numel // 8192
    while not state.can_use_owned_rows(capacity):
        capacity -= 1
    with assert_no_triton_compile(
        iris_a2a_heads_to_owners,
        iris_a2a_transpose_qkvg,
        iris_fused_a2a_transpose_qkvg_norm_rope,
    ):
        for rows in (2051, 8190):
            item = make_inputs(rows)
            output, _, _, fused, reference, owned_heads, local_gate = run(item)
            check_local_gate(output, fused, local_gate)
            for actual, expected in zip(fused, reference):
                torch.testing.assert_close(
                    actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
                )
            check_owned_heads(item[-1], owned_heads)
        heads = make_inputs(capacity)[-1]
        check_owned_heads(heads, state.all_to_all_heads_to_owners(heads, capacity))
        # Rows past the layout, or heads of the wrong width or dtype, are refused.
        with pytest.raises(ValueError, match="outside the owned-row layout"):
            state.all_to_all_heads_to_owners(
                make_inputs(capacity + 1)[-1], capacity + 1
            )
        with pytest.raises(ValueError, match="heads must be BF16"):
            state.all_to_all_heads_to_owners(heads.float(), capacity)
        with pytest.raises(ValueError, match="heads must be BF16"):
            state.all_to_all_heads_to_owners(heads[:, :-8], capacity)

    # The token owners' whole output projection equals the per-rank partials
    # reduce-scattered to them. Sparse +-1 weights over small integer heads
    # keep every sum exact, so the column order is checked bit for bit.
    from tokenspeed_kernel.ops.layernorm import weightless_rmsnorm_gated_sigmoid

    from tokenspeed.runtime.layers.linear import RowParallelLinear
    from tokenspeed.runtime.models.muse_spark import MuseSparkAttention

    attention = MuseSparkAttention.__new__(MuseSparkAttention)
    torch.nn.Module.__init__(attention)
    with torch.device(device):
        attention.o_proj = RowParallelLinear(
            input_size=8192,
            output_size=8192,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            params_dtype=None,
            reduce_results=False,
            quant_config=None,
            prefix="model.layers.1.self_attn.o_proj",
            tp_rank=rank,
            tp_size=world_size,
            tp_group=tuple(range(world_size)),
            use_presharded_weights=False,
            override_kernel_name=None,
        )
    attention.owned_heads_to_owners = True
    attention.owned_output_proj = None
    attention.iris_state = state
    attention.num_heads, attention.head_dim = 128 // world_size, 64
    attention.rms_norm_eps = 1e-6
    weight = torch.zeros(8192, 8192, device=device)
    outputs = torch.arange(8192, device=device)
    for term in range(4):
        weight[outputs, (outputs * 13 + term * 2053) % 8192] = (-1) ** term
    attention.o_proj.weight_loader(attention.o_proj.weight, weight)
    attention.prepare_owned_output_weight()
    for rows in (2047, 4100):
        heads = (
            (torch.arange(rows, device=device)[:, None] * 7 + rank)
            + torch.arange(8192 // world_size, device=device)[None, :]
        ) % 5 - 2
        heads = heads.bfloat16()
        partial = state.all_reduce.acquire_outputs(((rows, 8192),))[0]
        torch.mm(heads, attention.o_proj.weight.T, out=partial)
        expected = state.reduce_scatter_owned_rows(
            partial, payload="bf16", exit_wait=True
        ).clone()
        actual, _, _ = attention._project_owned_heads(heads, None, rows)
        valid = max(0, min(actual.shape[0], rows - rank * actual.shape[0]))
        torch.testing.assert_close(
            actual[:valid].view(torch.int16),
            expected[:valid].view(torch.int16),
            rtol=0,
            atol=0,
        )
        # Gating on the token owner, with its rows of every rank's gate,
        # gives the bits of gating on the head ranks before the exchange.
        gate = (
            torch.randn(
                rows,
                8192 // world_size,
                device=device,
                generator=torch.Generator(device=device).manual_seed(rows + rank),
            )
            .mul(4)
            .bfloat16()
        )
        ungated = heads.float().sin().mul(3).bfloat16()
        gated = weightless_rmsnorm_gated_sigmoid(
            ungated, gate, attention.num_heads, 64, attention.rms_norm_eps, False
        )
        expected, _, _ = attention._project_owned_heads(gated, None, rows)
        expected = expected.clone()
        everyone = [torch.empty_like(gate) for _ in range(world_size)]
        dist.all_gather(everyone, gate)
        local_rows = actual.shape[0]
        owner_gate = torch.zeros(local_rows, 8192, dtype=gate.dtype, device=device)
        owner_gate[:valid] = torch.cat(
            [peer[rank * local_rows : rank * local_rows + valid] for peer in everyone],
            dim=1,
        )
        actual, _, _ = attention._project_owned_heads(ungated, owner_gate, rows)
        torch.testing.assert_close(
            actual[:valid].view(torch.int16),
            expected[:valid].view(torch.int16),
            rtol=0,
            atol=0,
        )
    torch.cuda.synchronize()
    dist.barrier()


def _muse_tp_routes_worker(rank, world_size, device):
    """Expert TP sums aligned partial routes before nonlinear normalization."""

    from tokenspeed.runtime.models.muse_spark import MuseSparkMoE, MuseSparkRMSNorm

    torch.set_grad_enabled(False)
    width, topk = 4096, 8
    group = tuple(range(world_size))
    moe = MuseSparkMoE.__new__(MuseSparkMoE)
    torch.nn.Module.__init__(moe)
    moe.iris_state = None
    moe.pre_expert_proj = None
    moe.post_expert_proj = None
    moe.down_columns = None
    moe.tp_group, moe.tp_size, moe.topk = group, world_size, topk
    moe.ep_group, moe.ep_size = (rank,), 1
    moe.post_expert_norm = MuseSparkRMSNorm(width, 1e-8, True, 1.0)
    norm_weight = torch.linspace(-0.25, 0.25, width, device=device).bfloat16()
    moe.post_expert_norm.weight = torch.nn.Parameter(norm_weight)
    _, state = _prepare_muse_backend(world_size, None, moe, expert_tp_size=world_size)
    dims = torch.arange(width, device=device)[None, :]

    # Full-row inputs exceed generic staging; owned inputs keep complete token
    # route groups together, including an uneven last owner and mapped outputs.
    cases = [
        (n, c, False) for n, c in ((1, False), (3, False), (16, False), (2049, False))
    ]
    cases += [(n, True, False) for n in (3, 6, 33, 43, 44, 49, 64, 65, 128)]
    cases += [(64, False, False)]
    cases += [
        (192, True, True),
        (193, True, True),
        (193, False, True),
        (2049, True, True),
        (8191, False, True),
        (8192, True, True),
        (2051, True, True),
    ]
    for tokens, canonical, owned in cases:
        indices = torch.arange(tokens * topk, device=device)
        mapping = None if canonical else ((indices + rank) % indices.numel()).int()
        weights = (
            torch.linspace(0.01, 1, topk, device=device).expand(tokens, -1).contiguous()
        )
        # Both column and token owners read the expert's staged routes.
        staged = (
            not owned
            and canonical
            and state.can_reduce_scatter_routed_rmsnorm_sum_all_gather(tokens)
        )
        routes = (
            state.acquire_owned_route_input(tokens)
            if owned and canonical
            else (
                moe._acquire_route_destination(tokens, False)
                if staged
                else torch.empty(
                    (indices.numel(), width if canonical else width + 16),
                    device=device,
                    dtype=torch.bfloat16,
                )
            )
        )

        def update(step):
            partial = (
                (indices[:, None] * 3 + dims * 5 + rank * 7 + step) % 9 - 4
            ).bfloat16() / 32
            routes[:, :width].copy_(
                partial if canonical else partial.roll(rank, dims=0)
            )
            routes[:, width:].fill_(torch.nan)

        def reference(step):
            local_rows = (tokens + world_size - 1) // world_size
            first = rank * local_rows if owned else 0
            count = min(local_rows, tokens - first) if owned else tokens
            route_indices = indices[first * topk : (first + count) * topk]
            full = sum(
                (
                    (route_indices[:, None] * 3 + dims * 5 + peer * 7 + step) % 9 - 4
                ).float()
                / 32
                for peer in range(world_size)
            ).reshape(count, topk, width)
            scaled = full * (norm_weight + 1.0).float()
            normalized = scaled * torch.rsqrt(
                scaled.square().mean(-1, keepdim=True) + 1e-8
            )
            expected = (
                (normalized * weights[first : first + count, :, None]).sum(1).bfloat16()
            )
            if owned and count < local_rows:
                expected = torch.nn.functional.pad(
                    expected, (0, 0, 0, local_rows - count)
                )
            return expected

        def run():
            return moe._reduce_expert_routes(
                routes.view(tokens, topk, width) if canonical else routes,
                mapping,
                tokens,
                weights,
                owned_rows=owned,
                payload="bf16",
                exit_wait=True,
            )

        if staged:
            assert routes.data_ptr() == state.owned_route_input.data_ptr()
        # Expert TP8 completes smaller canonical decode batches column-owned.
        columned = (
            canonical
            and not owned
            and state.can_reduce_column_routed_rmsnorm_sum(tokens)
        )
        stages = (
            state.column_routes_epochs.clone()
            if state.column_routes_epochs is not None
            else None
        )
        update(0)
        flags = state.owned_route_scatter_flags.clone()
        actual = run()
        assert columned == (
            stages is not None and not torch.equal(stages, state.column_routes_epochs)
        )
        # Column completion takes precedence where both paths are available.
        scattered = staged and not columned
        assert scattered or owned or torch.equal(flags, state.owned_route_scatter_flags)
        assert not scattered or not torch.equal(flags, state.owned_route_scatter_flags)
        torch.testing.assert_close(actual, reference(0), rtol=0, atol=2**-8)
        if tokens == 192 and owned and canonical:
            before = routes.clone()
            rotated = ((indices + 1) % indices.numel()).int()
            with pytest.raises(ValueError, match="must not overlap"):
                state.reduce_scatter_owned_routes(
                    routes, rotated, tokens, exit_wait=True
                )
            shifted = state.owned_route_input.flatten()[
                width : width + routes.numel()
            ].view_as(routes)
            with pytest.raises(ValueError, match="must not overlap"):
                state.reduce_scatter_owned_routes(shifted, None, tokens, exit_wait=True)
            torch.testing.assert_close(routes, before, rtol=0, atol=0)
        if tokens <= 128 or owned:
            if owned:
                state.owned_route_scatter_flags.view(torch.int32).fill_(-2)
                state.all_reduce.peers.ctx.device_barrier()
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = run()
            for step in (1, 2):
                update(step)
                if rank == step % world_size:
                    torch.cuda._sleep(20000)
                graph.replay()
                if owned:
                    # A second reduction overwrites borrowed raw-route storage;
                    # the normalization result must retain its own contents.
                    state.reduce_scatter_owned_routes(
                        routes, mapping, tokens, exit_wait=True
                    )
                torch.testing.assert_close(
                    captured, reference(step), rtol=0, atol=2**-8
                )
        dist.barrier()


def _muse_tp_owned_forward_worker(
    rank,
    world_size,
    device,
    *,
    quantized: bool,
    down_columns: bool,
    expert_ep_size: int,
    chunk_size: int,
    sizes: tuple[int, ...] = (192, 193, 1029),
):
    """Exercise the real router/pool/gather/expert/unpool caller on uneven rows.

    MXFP4 experts at expert TP8 build the column-split down copy. With
    ``down_columns`` the owned rows take it (assembled from every rank's down
    shard) and must agree with the full-row path within BF16 rounding; without
    it the test drops the copy to check the full-row path.
    """
    from tokenspeed_kernel.selection import kernel_override

    from tokenspeed.runtime.configs.muse_spark_config import MuseSparkConfig
    from tokenspeed.runtime.distributed import process_group_manager as pgm
    from tokenspeed.runtime.distributed.comm_backend.registry import (
        initialize_comm_backend,
    )
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
    from tokenspeed.runtime.models.muse_spark import MuseSparkMoE
    from tokenspeed.runtime.utils.env import global_server_args_dict

    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.bfloat16)
    mapping = Mapping(
        rank=rank,
        world_size=world_size,
        attn_tp_size=world_size,
        dense_tp_size=world_size,
        moe_tp_size=world_size // expert_ep_size,
        moe_ep_size=expert_ep_size,
        vision_tp_size=world_size,
        linear_attn_tp_size=world_size,
        nprocs_per_node=world_size,
        nnodes=1,
    )
    group = mapping.attn.tp_group
    pgm.process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
    initialize_comm_backend()
    config = MuseSparkConfig(
        text_config=dict(
            vocab_size=256,
            hidden_size=8192,
            head_dim=64,
            num_attention_heads=128,
            num_key_value_heads=16,
            num_hidden_layers=1,
            max_position_embeddings=8192,
            rms_norm_eps=1e-5,
            post_norm_eps=1e-8,
            final_logit_softcapping=20.0,
            qk_scale_factor=5.47,
            output_multiplier=0.125,
            residual_gate_temperature=0.3,
            moe_hidden_size=4096,
            moe_intermediate_size=4096 if quantized else 256,
            num_local_experts=256 if quantized else 8,
            num_experts_per_tok=8,
            num_shared_experts=0,
            routed_scaling_factor=1.0,
            layer_types=["full_attention"],
            layer_rope_theta=[0.0],
            mlp_layer_types=["sparse"],
            sliding_window=128,
            rope_parameters=dict(rope_theta=500000.0, rope_type="default"),
        ),
        vision_config={},
        audio_config={},
        image_token_id=200,
        video_token_id=201,
        audio_token_id=202,
        out_hidden_size=32,
        projector_hidden_size=32,
        projector_hidden_act="gelu",
    )
    quant_config = (
        Mxfp4Config(
            is_checkpoint_mxfp4_serialized=True,
            use_dynamic_mxfp4_activations=True,
        )
        if quantized
        else None
    )
    with torch.device(device):
        moe = MuseSparkMoE(config, mapping, quant_config, 0, "model.layers.0.mlp", None)
    assert (moe.down_columns is not None) == (quantized and expert_ep_size == 1)
    if not down_columns:
        moe.down_columns = None
    torch.manual_seed(117)
    for parameter in moe.parameters():
        if parameter.is_floating_point():
            parameter.normal_(0, 0.02)
    # Sparse pool/unpool weights make the reference insensitive to GEMM tiling.
    for projection in (moe.pre_expert_proj, moe.post_expert_proj):
        projection.weight.zero_()
        index = torch.arange(projection.output_size, device=device)
        projection.weight[index, (index * 3) % projection.input_size] = 1
    torch.manual_seed(117 + rank)
    if quantized:
        moe.experts.w13_weight.random_(0, 256)
        moe.experts.w2_weight.random_(0, 256)
        moe.experts.w13_weight_scale.random_(118, 124)
        moe.experts.w2_weight_scale.random_(118, 124)
        if down_columns:
            # Assemble the full down projection from every rank's K shard.
            for local, scale in (
                (moe.experts.w2_weight, False),
                (moe.experts.w2_weight_scale, True),
            ):
                shards = [torch.empty_like(local) for _ in range(world_size)]
                dist.all_gather(shards, local.data.contiguous())
                moe.down_columns.load(
                    torch.cat(shards, dim=-1), scale=scale, expert=None
                )
            moe.down_columns.process_weights_after_loading(moe.down_columns)
    else:
        moe.experts.w13_weight.normal_(0, 0.02)
        moe.experts.w2_weight.normal_(0, 0.02)
    moe.experts.process_weights_after_loading(moe.experts)
    moe.gate.process_weights_after_loading(moe.gate)
    capacity = chunk_size
    split_return = expert_ep_size == 4 and chunk_size > 8192
    if split_return:
        global_server_args_dict["disable_prefill_graph"] = True
        pgm.process_group_manager.register_process_group(
            "gloo", group, dist.new_group(backend="gloo")
        )
    global_server_args_dict["chunked_prefill_size"] = capacity
    _, state = _prepare_muse_backend(
        world_size,
        None,
        moe,
        expert_tp_size=world_size // expert_ep_size,
        max_num_tokens=capacity,
    )
    if split_return:
        from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
            iris_routed_rmsnorm_weighted_sum_write_through,
        )
        from tokenspeed_kernel.ops.communication._iris.reduce_scatter import (
            iris_pull_reduce_scatter,
        )
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (
            _moe_sorting_stage1_kernel,
            _moe_sorting_stage4_kernel,
        )
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage2 import (
            gluon_mxfp4_moe_stage2_e2m1_wide_gfx950,
        )

        # Compare both halves through the post-expert projection. Reset the
        # counters only while all peers are idle to cross wrap in the split.
        assert moe.expert_return is not None
        rows, stream = moe.expert_return
        assert rows == capacity
        local = torch.randn(rows // 4, 8192, device=device)
        args = (local, local.float(), rows, rows // 4, rows)
        reference, _ = moe(
            *args, project=True, payload="bf16", exit_wait=True, decode=False
        )
        reference = reference.clone()
        torch.cuda.synchronize()
        dist.barrier()
        flags = state.row_scatter_flags.view(torch.int32)
        flags.fill_(-2)
        torch.cuda.synchronize()
        dist.barrier()
        with assert_no_triton_compile(
            _moe_sorting_stage1_kernel,
            _moe_sorting_stage4_kernel,
            gluon_mxfp4_moe_stage2_e2m1_wide_gfx950,
            iris_routed_rmsnorm_weighted_sum_write_through,
            iris_pull_reduce_scatter,
        ):
            combined, _ = moe(
                *args,
                project=True,
                payload="bf16",
                exit_wait=True,
                decode=False,
                return_stream=stream,
            )
        assert torch.equal(reference.view(torch.int16), combined.view(torch.int16))
        assert bool((flags == 2).all())
        dist.barrier()

        # One stale scale alias must disable the split on every rank.
        from tokenspeed.runtime.models.muse_spark import _prepare_expert_return

        weight = moe.experts.w2_weight_triton_tensor
        saved = weight.gluon_package_prefill_scale
        try:
            if rank == 0:
                weight.gluon_package_prefill_scale = saved.clone()
            _prepare_expert_return([SimpleNamespace(mlp=moe)], state, group, rows)
        finally:
            weight.gluon_package_prefill_scale = saved
        assert moe.expert_return is None
        fallback, _ = moe(
            *args, project=True, payload="bf16", exit_wait=True, decode=False
        )
        assert torch.equal(reference.view(torch.int16), fallback.view(torch.int16))
        assert bool((flags == 4).all())
        dist.barrier()

    if quantized:
        from tokenspeed_kernel.ops.communication._iris.muse_spark.all_gather import (
            gluon_rmsnorm_mxfp4_packet_gfx950,
            iris_fused_rmsnorm_mxfp4_topk_allgather_moe_inputs,
        )

        packet = gluon_rmsnorm_mxfp4_packet_gfx950
        fused = iris_fused_rmsnorm_mxfp4_topk_allgather_moe_inputs
    if down_columns:
        # Exercise the wider sort and a partial last shard beyond 8192 rows.
        sizes += (capacity - 1,)

        # BF16 layers share this state but reduce raw routes. Put a distinct
        # sum on each owner's last live row and check the final padding row.
        rows = capacity - 1
        local_rows = (rows + world_size - 1) // world_size
        routes = state.acquire_owned_route_input(rows)
        routes.zero_()
        for owner in range(world_size):
            last = min(rows, (owner + 1) * local_rows) - 1
            routes.view(rows, 8, 4096)[last].fill_(owner + rank + 1)
        reduced = state.reduce_scatter_owned_routes(routes, None, rows, exit_wait=True)
        expected = torch.zeros_like(reduced)
        valid = min(local_rows, rows - rank * local_rows)
        expected[valid - 1].fill_(sum(rank + peer + 1 for peer in range(world_size)))
        torch.testing.assert_close(reduced, expected, atol=0, rtol=0)

    for rows in sizes:
        local_rows = (rows + world_size - 1) // world_size
        first = rank * local_rows
        valid = min(local_rows, rows - first)
        for step in (0, 1):
            torch.manual_seed(rows + step)
            full = torch.randn(rows, 8192, device=device)
            local = torch.zeros(local_rows, 8192, device=device)
            local[:valid].copy_(full[first : first + valid])
            expected_rows, _ = moe(
                full,
                full.float(),
                rows,
                rows,
                None,
                project=True,
                payload="bf16",
                exit_wait=True,
                decode=True,
            )
            expected_rows = expected_rows.clone()
            expected = expected_rows[first : first + valid]

            def run_owned(*, exit_wait: bool):
                result, _ = moe(
                    local,
                    local.float(),
                    rows,
                    rows,
                    rows,
                    project=True,
                    payload="bf16",
                    exit_wait=exit_wait,
                    decode=True,
                )
                return result

            if rows > 8192:
                # Large prefills wait at exit and exchange sorted intermediates.
                flags = state.intermediate_gather_flags.clone()
                with assert_no_triton_compile(
                    packet
                ), _utils.recorded_triton_launches() as launches:
                    actual = run_owned(exit_wait=True)
                assert launches.count(packet.fn.__name__) == 1
                assert not torch.equal(flags, state.intermediate_gather_flags)
                torch.testing.assert_close(
                    actual[:valid], expected, atol=2**-7, rtol=2**-7
                )
                assert not actual[valid:].count_nonzero()
                break

            # Owned decode layers skip the exit waits: the MoE-input gather's
            # and the route reduce-scatter's (or, with down_columns, the MoE
            # input gather's ahead of the waiting column-split exchange).
            assert state.can_skip_owned_exit_waits(rows)
            if quantized:
                # EP4 folds top-k into the gather up to 128 rows per rank.
                producer = fused if world_size == 4 and rows <= 512 else packet
                with assert_no_triton_compile(
                    producer
                ), _utils.recorded_triton_launches() as launches:
                    exit_free = run_owned(exit_wait=False).clone()
                assert launches.count(producer.fn.__name__) == 1
            else:
                exit_free = run_owned(exit_wait=False).clone()
            # The waiting run's first collective also closes whatever source
            # the exit-free run left open.
            record = expert_ep_size == 4 and rows == 192 and step == 0
            with (
                _utils.recorded_triton_launches() if record else nullcontext()
            ) as launches:
                actual = run_owned(exit_wait=True)
            if launches is not None:
                for stage in (1, 2):
                    wide = f"gluon_mxfp4_moe_stage{stage}_e2m1_wide_gfx950"
                    direct = f"gluon_mxfp4_moe_stage{stage}_route_tiles_gfx950"
                    assert launches.count(wide) == 1, launches
                    assert direct not in launches, launches
            actual = actual.clone()
            repeat = run_owned(exit_wait=True)
            if expert_ep_size > 1 or torch.equal(
                repeat.view(torch.int16), actual.view(torch.int16)
            ):
                # Changing the exit wait must preserve every bit.
                assert torch.equal(
                    exit_free.view(torch.int16), actual.view(torch.int16)
                )
            else:
                # Experts that do not repeat their bits: within a repeat's spread.
                spread = (repeat.float() - actual.float()).abs().max().item()
                torch.testing.assert_close(exit_free, actual, atol=2 * spread, rtol=0)
            # Post projection borrows the generic producer; retain it before reuse.
            state.all_reduce.producer.data.fill_(torch.nan)
            torch.testing.assert_close(actual[:valid], expected, atol=2**-7, rtol=2**-7)
            torch.testing.assert_close(
                actual[valid:], torch.zeros_like(actual[valid:]), atol=0, rtol=0
            )
            if quantized and rows == 192:
                # Decode batches route and quantize in two launches; each row
                # matches the same row of the 192-row batch, too large for them.
                # At TP4, 33-96 rows also fold the router and this rank's
                # pre-expert columns into one launch, unless a GEMM override
                # keeps the separate launches.
                fold = "iris_router_and_projection_parts"
                for small, override in (
                    (8, None),
                    (16, None),
                    (48, None),
                    (48, "torch_mm"),
                ):
                    rows_in = full[:small].contiguous()
                    router_in = rows_in.float()
                    with (
                        kernel_override("gemm", "mm", override)
                        if override is not None
                        else nullcontext()
                    ):
                        assert moe.routes_in_parts() == (override is None)
                        with _utils.recorded_triton_launches() as launches:
                            assert (
                                moe._route_and_quantize_inputs(rows_in, router_in, True)
                                is not None
                            )
                        if override is not None or small < 33:
                            assert fold not in launches, launches
                        elif world_size == 4:
                            assert fold in launches, launches
                        decode, _ = moe(
                            rows_in,
                            router_in,
                            small,
                            small,
                            None,
                            True,
                            payload="bf16",
                            exit_wait=True,
                            decode=True,
                        )
                    torch.testing.assert_close(
                        decode, expected_rows[:small], atol=2**-7, rtol=2**-7
                    )
        dist.barrier()


def _int8_block16_round_trip(x):
    """decode(encode(x)) of the int8-block16 payload, by its definition."""
    blocks = x.float().reshape(-1, 16)
    amax = torch.clamp(blocks.abs().amax(1), min=1e-30)
    # The encoder divides by 127 correctly rounded. On the GPU torch divides
    # a tensor by a Python scalar as a multiply by its reciprocal, which
    # differs in the last bit for some blocks, so the scales divide on the
    # host (as the encoder test's reference does).
    scale = (amax.cpu() / 127.0).to(x.device)
    # INT8 codes have no negative zero.
    codes = torch.round(blocks / scale[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    return (codes.float() * scale[:, None]).to(torch.bfloat16).reshape(x.shape)


def _muse_owned_rows_default_cap_worker(rank, world_size, device):
    """At the default prefill chunk size the owned-row buffers hold 8192 rows
    whatever the largest forward, and 8192 rows take owned rows, 8193 not."""
    torch.set_grad_enabled(False)
    _, state = _prepare_muse_backend(
        world_size, None, None, expert_tp_size=1, max_num_tokens=24577
    )
    assert state.all_reduce.producer.data.numel() == 8192 * 8192
    assert (
        state.all_reduce.producer_pull.scratch.numel()
        == (8192 * 8192 + world_size - 1) // world_size
    )
    assert state.can_use_owned_rows(8192) and not state.can_use_owned_rows(8193)
    # Owned rows skip their exit waits only in decode (and verify) forwards
    # below the QKVG all-to-all's rows, where the attention source stays below
    # the producer midpoint: up to 4096 rows here.
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.models.muse_spark import (
        MUSE_OWNED_QKVG_MIN_TOKENS,
        _owned_exit_wait,
    )

    assert state.can_skip_owned_exit_waits(4096)
    assert not state.can_skip_owned_exit_waits(4097)
    for mode in ForwardMode:
        for rows in (192, 193, MUSE_OWNED_QKVG_MIN_TOKENS - 1):
            assert _owned_exit_wait(rows, state, mode) == (
                mode != ForwardMode.DECODE
            ), (mode, rows)
        assert _owned_exit_wait(MUSE_OWNED_QKVG_MIN_TOKENS, state, mode), mode
    torch.cuda.synchronize()
    dist.barrier()


def _muse_owned_far_rows_worker(rank, world_size, device):
    """Owned rows at a 24576-token prefill chunk use the last element of the
    producer buffer and of pull scratch bit for bit (reduce-scatter in BF16 and
    int8-block16, row gathers, both QKVG all-to-alls, the heads all-to-all and
    the MoE-input gather), and row counts up to the cap compile nothing new."""
    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.bfloat16)
    from tokenspeed_kernel.ops.communication._iris.all_gather import (
        iris_pull_allgather_rows,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark import (
        prepare_muse_communication,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.all_to_all import (
        iris_a2a_heads_to_owners,
        iris_a2a_transpose_qkvg,
        iris_fused_a2a_transpose_qkvg_norm_rope,
    )
    from tokenspeed_kernel.ops.communication._iris.reduce_scatter import (
        iris_pull_reduce_scatter,
    )

    from tokenspeed.runtime.models.muse_spark import QKVOGateParallelLinear
    from tokenspeed.runtime.utils.env import global_server_args_dict

    cap = 24576
    # A 24576-token prefill chunk, with int8-block16 payloads prepared too.
    # This worker runs in its own spawned process.
    global_server_args_dict["chunked_prefill_size"] = cap
    global_server_args_dict["prefill_collective_payload"] = "int8-block16"
    with torch.device(device):
        projection = QKVOGateParallelLinear(
            hidden_size=8192,
            head_size=64,
            total_num_heads=128,
            total_num_kv_heads=16,
            quant_config=None,
            prefix="model.layers.1.self_attn.qkv_proj",
            tp_rank=rank,
            tp_size=world_size,
            tp_group=tuple(range(world_size)),
            replicate_for_owned_rows=True,
        )
    # Forwards past the cap must not grow the buffers past it.
    _, state = _prepare_muse_backend(
        world_size, projection, None, expert_tp_size=1, max_num_tokens=cap + 1
    )
    producer = state.all_reduce.producer.data
    scratch = state.all_reduce.producer_pull.scratch
    assert producer.numel() == cap * 8192
    assert scratch.numel() == (cap * 8192 + world_size - 1) // world_size
    assert state.can_use_owned_rows(cap) and not state.can_use_owned_rows(cap + 1)
    for elements, route_rows in ((2**30, 0), (cap * 8192, 32768)):
        with pytest.raises(ValueError, match="32-bit buffer offsets"):
            prepare_muse_communication(
                group=dist.group.WORLD,
                rank_in_group=rank,
                staged_max_numel=0,
                producer_direct_max_numel=elements,
                enable_lamport=False,
                owned_route_max_rows=route_rows,
                intermediate_gather_max_rows=0,
                all_reduce=None,
                int8_payloads=False,
                device=device,
            )
    # One-hot rows make the owned QKVG projection exact.
    columns = []
    for index, (name, width) in enumerate(
        (("q", 8192), ("k", 1024), ("v", 1024), ("g", 8192))
    ):
        weight = torch.zeros(width, 8192, device=device)
        sources = (torch.arange(width, device=device) * 13 + index * 17) % 8192
        weight[torch.arange(width, device=device), sources] = 1
        projection.weight_loader(projection.weight, weight, name)
        shard = width // world_size
        columns.append(sources[rank * shard : (rank + 1) * shard])
    columns = torch.cat(columns)

    def bits(tensor):
        return tensor.view(torch.int16)

    def run(rows):
        local_rows = (rows + world_size - 1) // world_size
        first = rank * local_rows
        valid = max(0, min(local_rows, rows - first))
        contributions = [
            torch.randn(
                (rows, 8192),
                device=device,
                dtype=torch.float32,
                generator=torch.Generator(device=device).manual_seed(rows * 8 + peer),
            ).bfloat16()
            for peer in range(world_size)
        ]
        # The reduce-scatter adds rank 0's partial first, then ranks 1, 2, ...
        total = contributions[0].float()
        for contribution in contributions[1:]:
            total += contribution.float()
        reduced_rows = total.bfloat16()
        del total
        int8_parts = [_int8_block16_round_trip(c) for c in contributions]
        total8 = int8_parts[0].float()
        for part in int8_parts[1:]:
            total8 += part.float()
        int8_rows = total8.bfloat16()
        del total8, int8_parts
        own_contribution = contributions[rank].clone()
        stream = torch.randn(
            (world_size * local_rows, 8192),
            device=device,
            dtype=torch.float32,
            generator=torch.Generator(device=device).manual_seed(rows * 8 + 7),
        )
        hidden = (
            (
                torch.arange(rows, device=device)[:, None] % 13
                + torch.arange(8192, device=device)[None, :] % 7
            )
            / 16
        ).bfloat16()
        local_hidden = torch.full((local_rows, 8192), float("nan"), device=device)
        local_hidden[:valid].copy_(hidden[first : first + valid])

        scratch.fill_(float("nan"))
        branch = state.all_reduce.acquire_outputs(((rows, 8192),))[0]
        branch.copy_(contributions[rank])
        del contributions
        torch.cuda.synchronize()
        dist.barrier()
        reduced = state.reduce_scatter_owned_rows(
            branch, payload="bf16", exit_wait=True
        )
        reduced_copy = reduced.clone()
        gathered = state.all_gather_owned_rows(reduced, rows, True, exit_wait=True)
        tap = state.all_gather_owned_stream_bf16(
            stream[first : first + local_rows].contiguous(), rows
        )
        projected = projection.project_owned_rows(local_hidden, rows)
        qkvg = state.all_to_all_transpose_qkvg(
            projected, rows, payload="bf16", gate=True
        )
        # Without the gate: the same Q/K/V bits, up to the far rows.
        qkv = state.all_to_all_transpose_qkvg(
            projected, rows, payload="bf16", gate=False
        )
        torch.cuda.synchronize()
        if rows == cap:
            # The reduce-scatter reads every rank's producer buffer up to its
            # last element and, at an even split, fills pull scratch.
            end = producer.data_ptr() + producer.numel() * producer.element_size()
            assert branch.data_ptr() + branch.numel() * 2 == end
            if cap % world_size == 0:
                assert reduced.data_ptr() == scratch.data_ptr()
                assert reduced.numel() == scratch.numel()
        expected = torch.zeros_like(reduced_copy)
        expected[:valid] = reduced_rows[first : first + valid]
        torch.testing.assert_close(bits(reduced_copy), bits(expected), atol=0, rtol=0)
        # The far rows explicitly, for a readable failure.
        torch.testing.assert_close(
            bits(gathered[-8:]), bits(reduced_rows[-8:]), atol=0, rtol=0
        )
        torch.testing.assert_close(bits(gathered), bits(reduced_rows), atol=0, rtol=0)
        torch.testing.assert_close(
            bits(tap), bits(stream[:rows].bfloat16()), atol=0, rtol=0
        )
        torch.testing.assert_close(
            bits(qkvg), bits(hidden.index_select(1, columns)), atol=0, rtol=0
        )
        torch.testing.assert_close(
            bits(qkv), bits(qkvg[:, : 10240 // world_size]), atol=0, rtol=0
        )
        # The fused QKVG all-to-all copies V and the gate unchanged: they equal
        # the plain all-to-all's V and gate columns bit for bit.
        projected = projection.project_owned_rows(local_hidden, rows)
        empty_cache = torch.empty((1, 0), device=device, dtype=torch.float32)
        positions = torch.arange(rows, device=device, dtype=torch.int64)
        _, _, fused_v, fused_gate = state.all_to_all_transpose_qkvg_norm_rope(
            projected,
            rows,
            positions,
            empty_cache,
            1e-6,
            0.125,
            payload="bf16",
            gate=True,
        )
        _, _, plain_v, plain_gate = qkvg.split(
            tuple(width // world_size for width in (8192, 1024, 1024, 8192)), dim=-1
        )
        torch.testing.assert_close(bits(fused_v), bits(plain_v), atol=0, rtol=0)
        torch.testing.assert_close(bits(fused_gate), bits(plain_gate), atol=0, rtol=0)
        # int8-block16 reduce-scatter: the sum of each rank's round-tripped
        # contribution in rank order, rounded once.
        branch = state.all_reduce.acquire_outputs(((rows, 8192),))[0]
        branch.copy_(own_contribution)
        torch.cuda.synchronize()
        dist.barrier()
        reduced8 = state.reduce_scatter_owned_rows(
            branch, payload="int8-block16", exit_wait=True
        )
        expected8 = torch.zeros_like(reduced8)
        expected8[:valid] = int8_rows[first : first + valid]
        torch.testing.assert_close(bits(reduced8), bits(expected8), atol=0, rtol=0)
        # The heads all-to-all: the owner's rows of every rank's heads.
        heads = (
            (
                torch.arange(rows, device=device)[:, None] % 11
                + torch.arange(8192 // world_size, device=device)[None, :] % 5
                + rank * 3
            )
            / 8
        ).bfloat16()
        owned_heads = state.all_to_all_heads_to_owners(heads, rows)
        everyone = [torch.empty_like(heads) for _ in range(world_size)]
        dist.all_gather(everyone, heads)
        expected_heads = torch.zeros_like(owned_heads)
        expected_heads[:valid] = torch.cat(
            [peer[first : first + valid] for peer in everyone], dim=1
        )
        torch.testing.assert_close(
            bits(owned_heads), bits(expected_heads), atol=0, rtol=0
        )
        # The MoE-input gather: every rank receives all rows, ids and weights.
        moe_rows = hidden[first : first + local_rows, :4096].contiguous()
        if moe_rows.shape[0] < local_rows:
            moe_rows = torch.cat(
                [moe_rows, moe_rows.new_zeros(local_rows - moe_rows.shape[0], 4096)]
            )
        ids = (
            torch.arange(local_rows * 8, device=device, dtype=torch.int32).view(-1, 8)
            + first * 8
        ) % 256
        weights = ids.float() / 256
        packet, all_ids, all_weights = state.gather_owned_moe_inputs(
            moe_rows,
            ids,
            weights,
            rows,
            valid,
            exit_wait=True,
            packet_norm=None,
        )
        torch.testing.assert_close(
            bits(packet), bits(hidden[:, :4096].contiguous()), atol=0, rtol=0
        )
        expected_ids = (
            torch.arange(rows * 8, device=device, dtype=torch.int32).view(-1, 8) % 256
        )
        assert torch.equal(all_ids, expected_ids)
        assert torch.equal(all_weights, expected_ids.float() / 256)

    # Uneven (padded) and full splits at the cap check every element.
    for rows in (cap - 1, cap):
        run(rows)
    # Serving round sizes between 16384 rows and the cap reuse the kernels.
    with assert_no_triton_compile(
        iris_pull_reduce_scatter,
        iris_pull_allgather_rows,
        iris_a2a_transpose_qkvg,
        iris_fused_a2a_transpose_qkvg_norm_rope,
        iris_a2a_heads_to_owners,
    ):
        for rows in (16384, 16385, 20483, cap - 16):
            run(rows)
    torch.cuda.synchronize()
    dist.barrier()


def _muse_owned_routed_wt_worker(rank, world_size, device):
    torch.set_grad_enabled(False)
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_routed_rmsnorm_weighted_sum_write_through,
    )
    from tokenspeed_kernel.ops.communication._iris.reduce_scatter import (
        iris_pull_reduce_scatter,
    )
    from tokenspeed_kernel.ops.moe import (
        routed_input_scale_rmsnorm_sum,
        routed_input_scale_rmsnorm_sum_gathered,
    )
    from tokenspeed_kernel.platform import pdl_enabled

    from tokenspeed.runtime.models.muse_spark import MuseSparkMoE, MuseSparkRMSNorm

    group = tuple(range(world_size))
    torch.manual_seed(181)
    norm = torch.randn(4096, device=device, dtype=torch.bfloat16) / 8
    moe = MuseSparkMoE.__new__(MuseSparkMoE)
    torch.nn.Module.__init__(moe)
    moe.iris_state = None
    moe.pre_expert_proj = None
    moe.post_expert_proj = None
    moe.down_columns = None
    moe.ep_group, moe.ep_size, moe.topk = group, world_size, 8
    moe.tp_size = 1
    moe.post_expert_norm = MuseSparkRMSNorm(4096, 1e-8, True, 1.0)
    moe.post_expert_norm.weight = torch.nn.Parameter(norm)
    from tokenspeed.runtime.utils.env import global_server_args_dict

    # Prepare int8-block16 payloads too; each call names its payload. Restored
    # once the state is prepared (it reads the flag only there).
    global_server_args_dict["prefill_collective_payload"] = "int8-block16"
    try:
        group, state = _prepare_muse_backend(world_size, None, moe, expert_tp_size=1)
    finally:
        global_server_args_dict["prefill_collective_payload"] = "bf16"

    def inputs(rows):
        torch.manual_seed(rows + rank * 17)
        original = torch.randn(rows * 8, 4096, device=device, dtype=torch.bfloat16)
        local_rows = (rows + world_size - 1) // world_size
        return dict(
            rows=rows,
            original=original,
            routes=torch.empty_like(original),
            index=torch.arange(rows * 8, device=device, dtype=torch.int32),
            mapping=torch.empty(rows * 8, device=device, dtype=torch.int32),
            weights=torch.full((rows, 8), 0.125, device=device),
            packet=torch.empty(local_rows, 4096, device=device, dtype=torch.bfloat16),
            ids=torch.zeros(local_rows, 8, device=device, dtype=torch.int32),
            scores=torch.ones(local_rows, 8, device=device),
            attention=torch.empty(rows, 8192, device=device, dtype=torch.bfloat16),
        )

    def update(case, step):
        owner = (case["index"] + step) % (world_size - 1 if step == 2 else world_size)
        case["mapping"].copy_(torch.where(owner == rank, case["index"], -1))
        case["routes"].copy_(
            torch.where(
                (owner == rank)[:, None],
                case["original"] * (1 + step / 8),
                torch.nan,
            )
        )
        case["packet"].fill_((rank + 1) * (step + 1) / 8)
        case["attention"].fill_((rank + 1) * (step + 1) / 16)

    def reference(routes, mapping, rows, weights, payload):
        norm = moe.post_expert_norm
        if mapping is None:
            combined = routed_input_scale_rmsnorm_sum(
                routes,
                weights,
                norm.weight,
                norm.eps,
                norm.weight_offset,
                pdl_enabled(),
                None,
            )
            output = state.all_reduce.acquire_outputs((tuple(combined.shape),))[0]
            output.copy_(combined)
        else:
            output = state.all_reduce.acquire_outputs(((rows, 4096),))[0]
            routed_input_scale_rmsnorm_sum_gathered(
                routes,
                mapping,
                rows,
                8,
                weights,
                norm.weight,
                norm.eps,
                norm.weight_offset,
                pdl_enabled(),
                output,
                None,
            )
        return state.reduce_scatter_owned_rows(
            output, payload=payload, exit_wait=True
        ).clone()

    def run(case):
        rows = case["rows"]
        expected = reference(
            case["routes"], case["mapping"], rows, case["weights"], "bf16"
        )
        producer = state.all_reduce.acquire_outputs(((rows, 8192),))[0]
        producer.copy_(case["attention"])
        state.reduce_scatter_owned_rows(producer, payload="bf16", exit_wait=True)
        local_rows = (rows + world_size - 1) // world_size
        valid = max(0, min(local_rows, rows - rank * local_rows))
        packet, _, _ = state.gather_owned_moe_inputs(
            case["packet"],
            case["ids"],
            case["scores"],
            rows,
            valid,
            exit_wait=True,
            packet_norm=None,
        )
        if rank == rows % world_size:
            torch.cuda._sleep(20000)
        actual = moe._reduce_expert_routes(
            case["routes"],
            case["mapping"],
            rows,
            case["weights"],
            owned_rows=True,
            payload="bf16",
            exit_wait=True,
        ).clone()
        upper = state.acquire_owned_post_expert_output(rows, 8192)
        upper[:, :4096].copy_(actual)
        upper[:, 4096:].copy_(actual * 2)
        full = state.all_gather_owned_rows(upper, rows, False, exit_wait=True)
        return expected, actual, packet, full

    cases = [inputs(rows) for rows in (192, 193, 8191)]
    for case in cases:
        update(case, 0)
        run(case)
    for flags in (state.row_scatter_flags, state.row_gather_flags):
        flags.view(torch.int32).fill_(-2)
    state.all_reduce.peers.ctx.device_barrier()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        saved = [run(case) for case in cases]
    for step in range(4):
        for case in cases:
            update(case, step)
        graph.replay()
        for case, (expected, actual, packet, full) in zip(cases, saved):
            torch.testing.assert_close(
                actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
            )
            rows = case["rows"]
            local_rows = (rows + world_size - 1) // world_size
            valid = max(0, min(local_rows, rows - rank * local_rows))
            torch.testing.assert_close(
                actual[valid:], torch.zeros_like(actual[valid:]), rtol=0, atol=0
            )
            owner = torch.arange(rows, device=device) // local_rows
            torch.testing.assert_close(
                packet,
                ((owner + 1) * (step + 1) / 8)
                .to(torch.bfloat16)[:, None]
                .expand_as(packet),
                rtol=0,
                atol=0,
            )
            first = rank * local_rows
            torch.testing.assert_close(
                full[first : first + valid, :4096], actual[:valid], rtol=0, atol=0
            )
            torch.testing.assert_close(
                full[first : first + valid, 4096:],
                (actual * 2)[:valid],
                rtol=0,
                atol=0,
            )
    unseen = inputs(2051)
    update(unseen, 0)
    with assert_no_triton_compile(
        iris_routed_rmsnorm_weighted_sum_write_through, iris_pull_reduce_scatter
    ):
        expected, actual, _, _ = run(unseen)
        torch.testing.assert_close(
            actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
        )
    moe.post_expert_norm.weight_offset = 0.0
    expected, actual, _, _ = run(unseen)
    torch.testing.assert_close(
        actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
    )
    # The unmapped BF16 layer retains the portable producer and release path.
    dense = cases[1]["original"].view(193, 8, 4096)
    expected = reference(dense, None, 193, cases[1]["weights"], "bf16")
    actual = moe._reduce_expert_routes(
        dense,
        None,
        193,
        cases[1]["weights"],
        owned_rows=True,
        payload="bf16",
        exit_wait=True,
    )
    torch.testing.assert_close(
        actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
    )
    # int8-block16: the routed sum writes the payload codes and scales itself;
    # the owners' rows must equal the separate sum, encode and pull.
    for case in cases:
        for step in range(3):
            update(case, step)
            expected = reference(
                case["routes"],
                case["mapping"],
                case["rows"],
                case["weights"],
                "int8-block16",
            )
            actual = moe._reduce_expert_routes(
                case["routes"],
                case["mapping"],
                case["rows"],
                case["weights"],
                owned_rows=True,
                payload="int8-block16",
                exit_wait=True,
            )
            torch.testing.assert_close(
                actual.view(torch.int16),
                expected.view(torch.int16),
                rtol=0,
                atol=0,
                msg=lambda m: f"int8-block16 rows {case['rows']} step {step}: {m}",
            )
    torch.cuda.synchronize()
    dist.barrier()


def _muse_ordinary_all_reduce_worker(rank, world_size, device):
    """Ordinary all-reduces on Muse's group, such as a draft model's per-layer
    reductions, use its prepared reduction: they match RCCL bit for bit, stay
    in caller storage across later collectives and another stream's reads,
    replay from a graph interleaved with Muse's own reductions, and hand
    payloads past the limit, views of state storage and MAX to RCCL or
    staging. Muse's own ordinary reduce takes the same policy."""
    torch.set_grad_enabled(False)
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        ProducerAllReduce,
        iris_lamport_bf16_allreduce,
        iris_lamport_twoshot_bf16_allreduce,
        iris_pull_oneshot,
        iris_pull_twoshot,
        iris_push_twoshot_allreduce,
    )

    from tokenspeed.runtime.distributed.comm_backend.registry import (
        get_global_backend,
    )
    from tokenspeed.runtime.distributed.comm_ops import all_reduce

    group, state = _prepare_muse_backend(world_size, None, None, expert_tp_size=1)
    iris = get_global_backend().iris
    generator = torch.Generator(device=device).manual_seed(rank)

    def operands(rows, width=8192):
        # Small integers sum exactly in any order, so every protocol must
        # match RCCL bit for bit. Negative zeros look like the Lamport empty
        # marker and must still be reduced as zeros.
        values = torch.randint(
            -16, 17, (rows, width), generator=generator, device=device
        ).bfloat16()
        values[:, rank::7] = -0.0
        expected = values.clone()
        dist.all_reduce(expected)
        return values, expected

    # Lamport one-shot and (TP8) two-shot windows, the two-shot's largest
    # payload (172 rows) and one row past it, the TP4 push window, the
    # producer pull, a width outside the Lamport windows (the one-shot pull
    # at TP4, staging at TP8), and the largest payload served.
    limit_rows = ProducerAllReduce.ORDINARY_MAX_BYTES[world_size] // (8192 * 2)
    for rows, width in (
        (1, 8192),
        (8, 8192),
        (21, 8192),
        (22, 8192),
        (33, 8192),
        (64, 8192),
        (128, 8192),
        (129, 8192),
        (172, 8192),
        (173, 8192),
        (limit_rows, 8192),
        (5, 4096),
        (1, 768),
    ):
        values, expected = operands(rows, width)
        assert iris.can_run(values, group)
        result = all_reduce(values, group)
        assert result.data_ptr() == values.data_ptr()
        torch.testing.assert_close(result, expected, atol=0, rtol=0)

    values, expected = operands(limit_rows + 1)
    assert not state.reduction.can_reduce_ordinary(values, rccl_fallback=True)
    assert not iris.can_run(values, group)
    torch.testing.assert_close(all_reduce(values, group), expected, atol=0, rtol=0)
    # Muse's own reduce has no RCCL fallback and serves it through the policy.
    values, expected = operands(limit_rows + 1)
    torch.testing.assert_close(state.reduce(values), expected, atol=0, rtol=0)
    values, expected = operands(64)
    torch.testing.assert_close(state.reduce(values), expected, atol=0, rtol=0)

    values, _ = operands(8)
    maximum = values.clone()
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    assert not iris.can_run(values, group, op=dist.ReduceOp.MAX)
    torch.testing.assert_close(
        all_reduce(values, group, op=dist.ReduceOp.MAX), maximum, atol=0, rtol=0
    )

    # A reduce-scatter result lives in pull scratch; reducing it in place
    # through the pull would overwrite it, so the policy declines it.
    full, _ = operands(192)
    owned = state.reduce_scatter_owned_rows(full, payload="bf16", exit_wait=True)
    # Refill the view with small integers so the reduction stays exact.
    values, expected = operands(owned.shape[0])
    owned.copy_(values)
    assert not state.reduction.can_reduce_ordinary(owned, rccl_fallback=True)
    torch.testing.assert_close(all_reduce(owned, group), expected, atol=0, rtol=0)

    # Reduce Lamport-sized and pull-sized payloads, then keep the model's
    # own reduction and more ordinary ones running on the main stream while
    # another stream, delayed, copies the first two results. A result that
    # borrowed state storage would be overwritten by then.
    aux = torch.cuda.Stream(device)
    # The last two sizes take the Lamport one-shot over 48 tiles, while
    # Muse's 5-row reduction between them uses 80 tiles of the same mailbox.
    shapes = ((64, 8192), (172, 8192), (8, 8192), (3, 8192))
    sources = [
        torch.empty(shape, dtype=torch.bfloat16, device=device) for shape in shapes
    ]
    reduced = [torch.empty_like(source) for source in sources]
    copies = [torch.empty_like(source) for source in sources[:2]]
    target_source = torch.empty((26, 8192), dtype=torch.bfloat16, device=device)
    fork = torch.cuda.Event()
    join = torch.cuda.Event()

    def step():
        first = all_reduce(reduced[0], group)
        fork.record()
        with torch.cuda.stream(aux):
            aux.wait_event(fork)
            torch.cuda._sleep(50000)
            copies[0].copy_(first)
        second = all_reduce(reduced[1], group)
        branch = state.all_reduce.acquire_outputs(((26, 8192),))[0]
        branch.copy_(target_source)
        target = state.reduce_outputs((branch,))[0].clone()
        all_reduce(reduced[2], group)
        small = state.all_reduce.acquire_outputs(((5, 8192),))[0]
        small.copy_(target_source[:5])
        small_target = state.reduce_outputs((small,))[0].clone()
        all_reduce(reduced[3], group)
        fork.record()
        with torch.cuda.stream(aux):
            aux.wait_event(fork)
            copies[1].copy_(second)
            join.record()
        torch.cuda.current_stream().wait_event(join)
        return target, small_target

    def load(step_index):
        expected = []
        for source, destination in zip(sources, reduced):
            values, total = operands(source.shape[0])
            source.copy_(values)
            destination.copy_(values)
            expected.append(total)
        target_source.fill_((rank + 1) * (step_index + 1))
        return expected

    def check(expected, targets, step_index):
        for actual, total in zip(reduced, expected):
            torch.testing.assert_close(actual, total, atol=0, rtol=0)
        for actual, total in zip(copies, expected):
            torch.testing.assert_close(actual, total, atol=0, rtol=0)
        for target in targets:
            torch.testing.assert_close(
                target,
                torch.full_like(
                    target, world_size * (world_size + 1) // 2 * (step_index + 1)
                ),
                atol=0,
                rtol=0,
            )

    expected = load(0)
    check(expected, step(), 0)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        targets = step()
    for step_index in range(6):
        expected = load(step_index)
        torch.cuda.synchronize()
        if rank == step_index % world_size:
            torch.cuda._sleep(20000)
        graph.replay()
        check(expected, targets, step_index)

    # Sizes between and around the ones above reuse the compiled kernels: the
    # pulls take their workgroup and tile counts unspecialized.
    with assert_no_triton_compile(
        iris_lamport_bf16_allreduce,
        iris_lamport_twoshot_bf16_allreduce,
        iris_pull_oneshot,
        iris_pull_twoshot,
        iris_push_twoshot_allreduce,
    ):
        for rows, width in (
            (3, 8192),
            (17, 8192),
            (40, 8192),
            (80, 8192),
            (100, 8192),
            (136, 8192),
            (150, 8192),
            (200, 8192),
            (300, 8192),
            (3, 768),
        ):
            values, expected = operands(rows, width)
            torch.testing.assert_close(
                all_reduce(values, group), expected, atol=0, rtol=0
            )
    torch.cuda.synchronize()
    dist.barrier()


def _muse_boundary_warmup_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.muse_spark.attntail import (
        iris_fused_lamport_allreduce_muse_attntail,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.moetail import (
        iris_columns_lamport_allgather_muse_moetail,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_fused_lamport_allreduce_routed_rmsnorm_sum,
        iris_fused_lamport_twoshot_routed_rmsnorm_sum,
    )
    from tokenspeed_kernel.ops.residual._triton.gated_boundary import (
        triton_post_norm_residual_pre_norm,
    )

    # Startup preparation alone must compile the attention boundary's Lamport
    # push for every row count it serves: rows pick its peer order, staggered
    # from 5 rows, so batches on both sides of that bound reuse the warmup.
    _, state = _prepare_muse_backend(world_size, None, None, expert_tp_size=1)
    post_norm, pre_norm = _muse_boundary_norms(device)
    torch.manual_seed(11)
    beta = torch.sigmoid(torch.randn(8192, device=device))
    alpha = torch.sqrt(1 - beta.square())
    row_counts = (1, 4, 5, 8, state.boundary_max_rows)
    bases = [torch.randn(rows, 8192, device=device) for rows in row_counts]
    streams = [torch.randn_like(base) for base in bases]

    def contribution(base, peer):
        return (base + (peer + 1) / 8).bfloat16()

    torch.cuda.synchronize()
    dist.barrier()
    outputs = []
    with assert_no_triton_compile(iris_fused_lamport_allreduce_muse_attntail):
        for base, stream in zip(bases, streams):
            branch = state.all_reduce.acquire_outputs((tuple(base.shape),))[0]
            branch.copy_(contribution(base, rank))
            assert state.can_all_reduce_symmetric_boundary(
                branch, stream, post_norm.weight, alpha, beta, pre_norm.weight
            )
            outputs.append(
                state.all_reduce_symmetric_boundary(
                    branch,
                    stream,
                    post_norm.weight,
                    alpha,
                    beta,
                    pre_norm.weight,
                    post_norm.eps,
                    post_norm.weight_offset,
                    pre_norm.eps,
                    pre_norm.weight_offset,
                )
            )
    for base, stream, actual in zip(bases, streams, outputs):
        reduced = sum(contribution(base, peer).float() for peer in range(world_size))
        expected = triton_post_norm_residual_pre_norm(
            stream,
            reduced.bfloat16(),
            post_norm.weight,
            post_norm.eps,
            post_norm.weight_offset,
            alpha,
            beta,
            pre_norm.weight,
            pre_norm.eps,
            pre_norm.weight_offset,
            False,
            None,
            1,
        )
        for got, reference in zip(actual, expected):
            torch.testing.assert_close(
                got,
                reference,
                atol=1e-5 if got.dtype == torch.float32 else 0.015625,
                rtol=2e-5 if got.dtype == torch.float32 else 0.008,
            )
    if world_size == 8:
        # Preparation also compiles the column-sharded MLP boundary, with the
        # next layer's input norm and in the last layer's form without one.
        weight = torch.randn(8192, 4096, device=device).bfloat16()
        torch.cuda.synchronize()
        dist.barrier()
        with assert_no_triton_compile(iris_columns_lamport_allgather_muse_moetail):
            for rows in (9, 24, 33, 64):
                x = torch.randn(rows, 4096, device=device).bfloat16()
                stream = torch.randn(rows, 8192, device=device)
                for next_norm in (pre_norm, None):
                    args = (
                        pre_norm.weight,
                        alpha,
                        beta,
                        None if next_norm is None else next_norm.weight,
                    )
                    assert state.can_gemv_all_gather_boundary(
                        rows, weight, stream, *args
                    )
                    state.gemv_all_gather_boundary(
                        x,
                        weight,
                        stream,
                        *args,
                        pre_norm.eps,
                        pre_norm.weight_offset,
                        0.0 if next_norm is None else next_norm.eps,
                        0.0 if next_norm is None else next_norm.weight_offset,
                        write_fp8=False,
                    )
        torch.cuda.synchronize()
        dist.barrier()
    # And both routed sums past 16 rows: the one-shot kernel takes another form
    # there, up to 23 rows at TP8 and 43 at TP4, and the two-shot starts above.
    norm = _muse_routed_norm(device)
    with assert_no_triton_compile(
        iris_fused_lamport_allreduce_routed_rmsnorm_sum,
        iris_fused_lamport_twoshot_routed_rmsnorm_sum,
    ):
        for rows in (17, 23, 24, 64) if world_size == 8 else (17, 43, 44):
            args = (
                torch.randn(rows * 8, 4096, device=device).bfloat16(),
                torch.arange(rows * 8, dtype=torch.int32, device=device),
                rows,
                8,
                torch.rand(rows, 8, device=device),
                norm.weight,
            )
            assert state.can_all_reduce_routed_rmsnorm_sum(*args, norm.weight_offset)
            state.all_reduce_routed_rmsnorm_sum(*args, norm.eps, norm.weight_offset)
    torch.cuda.synchronize()
    dist.barrier()
    # Exit-free decode layers write their next input into the row gather's
    # source, a boundary variant no warm forward reaches; preparation compiles
    # it from each layer's norms, so owned decode rows compile nothing.
    from tokenspeed_kernel.ops.residual import post_norm_residual_pre_norm_bf16
    from tokenspeed_kernel.ops.residual._triton.gated_boundary import (
        _post_norm_residual_pre_norm_kernel,
    )
    from tokenspeed_kernel.platform import pdl_enabled

    from tokenspeed.runtime.models.muse_spark import _warm_exit_free_boundaries

    # The served post-feedforward norm carries a gain, as the pre-norm does.
    _warm_exit_free_boundaries([(pre_norm, pre_norm)], 8192, device)
    with assert_no_triton_compile(_post_norm_residual_pre_norm_kernel):
        for rows in (192, 193, 320):
            local_rows = (rows + world_size - 1) // world_size
            post_norm_residual_pre_norm_bf16(
                torch.randn(local_rows, 8192, device=device),
                state.acquire_owned_post_expert_output(rows, 8192),
                pre_norm.weight,
                pre_norm.eps,
                pre_norm.weight_offset,
                alpha,
                beta,
                pre_norm.weight,
                pre_norm.eps,
                pre_norm.weight_offset,
                pdl_enabled(),
                None,
                1,
                pre_bf16_out=state.acquire_owned_gather_source(rows),
            )
    torch.cuda.synchronize()
    dist.barrier()


def _column_routes_release_worker(rank, world_size, device):
    """Keep only Iris communication allocations across weights release."""
    from tokenspeed_kernel.ops.communication._iris.muse_spark import (
        prepare_muse_communication,
    )

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    def ordinary_bytes():
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        return sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == device.index
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )

    saver = TorchMemorySaverAdapter.create(enable=True, device=str(device))
    state = prepare_muse_communication(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=0,
        producer_direct_max_numel=256 * 8192,
        enable_lamport=True,
        owned_route_max_rows=256,
        intermediate_gather_max_rows=0,
        int8_payloads=False,
        all_reduce=None,
        device=device,
    )
    # As in test_iris_all_reduce_window, communication outlives a weights pause.
    communication_bytes = ordinary_bytes()
    rows = 64
    routes = state.acquire_owned_route_input(rows)
    with saver.named_region("runtime_states"):
        weights = torch.full((rows, 8), 0.125, device=device)
        gain = torch.zeros(4096, dtype=torch.bfloat16, device=device)

    def run():
        return state.reduce_column_routed_rmsnorm_sum(routes, weights, gain, 1e-6, 1.0)

    routes.fill_(rank + 1)
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run()
    retained = (
        routes,
        weights,
        gain,
        state.column_routes_region,
        state.column_routes_epochs,
    )
    addresses = [v.data_ptr() for v in retained]
    for step in range(3):
        dist.barrier()
        torch.cuda.synchronize(device)
        saver.pause(tag="weights")
        assert ordinary_bytes() == communication_bytes
        saver.resume(tag="weights")
        assert [v.data_ptr() for v in retained] == addresses
        sign = -1 if step % 2 else 1
        routes.fill_(sign * (rank + 1))
        graph.replay()
        assert bool((output == sign).all())


def test_muse_tp8_column_routes_release():
    _skip_if_unsupported(8, "column-owned route completion")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        _spawn_and_collect(
            _communication_worker,
            (8, file_rendezvous(), _column_routes_release_worker, "nccl"),
            8,
        )


@pytest.mark.parametrize(
    "check,backend",
    [
        pytest.param(_muse_boundary_warmup_worker, "nccl", id="boundary_warmup"),
        pytest.param(_muse_owned_qkvg_worker, "nccl", id="qkvg_reload_and_receiver"),
        pytest.param(_muse_owned_routed_wt_worker, "nccl", id="owned_routed_wt"),
        pytest.param(_muse_owned_far_rows_worker, "nccl", id="owned_far_rows"),
        pytest.param(
            _muse_owned_rows_default_cap_worker, "nccl", id="owned_rows_default_cap"
        ),
        pytest.param(
            _muse_ordinary_all_reduce_worker, "nccl", id="ordinary_all_reduce"
        ),
        pytest.param(_muse_tp_routes_worker, "nccl", id="tp_routes"),
        pytest.param(
            partial(
                _muse_tp_owned_forward_worker,
                quantized=False,
                down_columns=False,
                expert_ep_size=1,
                chunk_size=8192,
            ),
            "nccl",
            id="tp_owned_forward",
        ),
    ],
)
@pytest.mark.parametrize("world_size", [4, 8])
def test_muse_runtime_collective_replay(check, backend, world_size):
    _skip_if_unsupported(world_size, "Muse collective replay")
    _spawn_and_collect(
        _communication_worker,
        (world_size, file_rendezvous(), check, backend),
        world_size,
    )


@pytest.mark.parametrize("down_columns", [False, True])
def test_muse_tp8_owned_a4w4_forward(down_columns):
    _skip_if_unsupported(8, "Muse A4W4 owned forward")
    _spawn_and_collect(
        _communication_worker,
        (
            8,
            file_rendezvous(),
            partial(
                _muse_tp_owned_forward_worker,
                quantized=True,
                down_columns=down_columns,
                expert_ep_size=1,
                chunk_size=24576 if down_columns else 8192,
            ),
            "nccl",
        ),
        8,
    )


def test_muse_ep4_owned_a4w4_forward():
    _skip_if_unsupported(4, "Muse EP4 A4W4 owned forward")
    _spawn_and_collect(
        _communication_worker,
        (
            4,
            file_rendezvous(),
            partial(
                _muse_tp_owned_forward_worker,
                quantized=True,
                down_columns=False,
                expert_ep_size=4,
                chunk_size=8192,
                # The first row count above the wide range leaves three pad rows.
                sizes=(192, 193, 257, 1029),
            ),
            "nccl",
        ),
        4,
    )


def test_muse_ep8_owned_a4w4_forward():
    _skip_if_unsupported(8, "Muse EP8 A4W4 owned forward")
    _spawn_and_collect(
        _communication_worker,
        (
            8,
            file_rendezvous(),
            partial(
                _muse_tp_owned_forward_worker,
                quantized=True,
                down_columns=False,
                expert_ep_size=8,
                chunk_size=8192,
            ),
            "nccl",
        ),
        8,
    )


@pytest.mark.parametrize("chunk_size", [16384, 24576])
def test_muse_owned_expert_return(chunk_size):
    world_size = 4
    _skip_if_unsupported(world_size, "Muse A4W4 expert return")
    _spawn_and_collect(
        _communication_worker,
        (
            world_size,
            file_rendezvous(),
            partial(
                _muse_tp_owned_forward_worker,
                quantized=True,
                down_columns=False,
                expert_ep_size=world_size,
                chunk_size=chunk_size,
            ),
            "nccl",
        ),
        world_size,
    )
