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
"""Muse Spark's decode monokernels keep no ordinary GPU memory across release
and resume of the weights (``docs/design/event-loop.md``).

Four layers on eight gfx950 ranks: the front launch of a full first layer, the
launches of a sliding and a full layer, and the front launch of a sliding last
layer. A step runs them eagerly on random weights, with the hand-overs of
serving: the owned residual columns, the projection and a draft's tap. A ``weights`` release right after a step of each
shape leaves only the communication preparation's memory in ordinary Torch
allocator segments; after resume, every step gives its first outputs bit for
bit."""

import dataclasses
import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.models.muse_spark_monokernel import (
    MuseSparkMonokernelLayer,
    prepare_monokernel_state,
    reserve_monokernel_heap,
)

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=120, suite="runtime-8gpu", exclusive_group="process-groups")

WORLD, HIDDEN, EXPERTS, PAGE = 8, 8192, 256, 64
RANKS = tuple(range(WORLD))
LENGTH = 3000  # a request's tokens before a step
GROUP = "kv"
# (requests, rows of a request). A step of two requests has no front launches.
SHAPES = ((1, 1), (1, 8), (2, 8))


def _ordinary_bytes(device: torch.device) -> tuple[int, int]:
    """Bytes of the ordinary Torch allocator segments on ``device``, and of
    the live tensors in them: a small tensor can share a segment with the
    communication preparation's, which the segments' size does not show."""
    segments = [
        segment
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == device.index
        and tuple(segment["segment_pool_id"]) == (0, 0)
    ]
    return (
        sum(segment["total_size"] for segment in segments),
        sum(segment["allocated_size"] for segment in segments),
    )


@dataclasses.dataclass
class _DecodeInputs:
    """The attention backend and KV pool of a step, as far as a launch reads
    them: one cache group with the page table, the lengths after the step and
    the write location of each row."""

    page_table: torch.Tensor
    seq_lens: torch.Tensor
    slots: torch.Tensor
    caches: list[tuple[torch.Tensor, torch.Tensor]]
    kernel_page_size: int = PAGE

    @property
    def leaves(self) -> dict[str, "_DecodeInputs"]:
        return {GROUP: self}

    @property
    def forward_decode_metadata(self) -> "_DecodeInputs":
        return self

    def group_view(self, group_id: str, requests: int) -> "_DecodeInputs":
        return self

    def write_locations(self, attn: nn.Module, mode: ForwardMode) -> torch.Tensor:
        return self.slots

    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.caches[layer_id]


@dataclasses.dataclass
class _CommManager:
    layer_id: int


@dataclasses.dataclass
class _Rotary:
    cos_sin_cache: torch.Tensor


class _Attention(nn.Module):
    """Names the cache group (its own ``attn``) and holds the rotary table."""

    def __init__(self, cos_sin: torch.Tensor) -> None:
        super().__init__()
        self.group_id = GROUP
        self.rotary_emb = _Rotary(cos_sin)

    @property
    def attn(self) -> "_Attention":
        return self


class _RegularLayer(nn.Module):
    def __init__(self, layer_id: int, cos_sin: torch.Tensor) -> None:
        super().__init__()
        self.comm_manager = _CommManager(layer_id)
        self.self_attn = _Attention(cos_sin)


class _Layer(MuseSparkMonokernelLayer, _RegularLayer):
    pass


class _Model(nn.Module):
    def __init__(self, layers: list[_Layer]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        # A draft reads the residual entering layer 2; layer 1 stores it.
        self.layers_to_capture = [2]
        self.monokernel_state = None


def _pack(layers: list[_Layer], rank: int, device: torch.device, shared: dict) -> None:
    """Pack random weights into ``layers``: fronts for the first and last,
    whole launches between them."""
    from tokenspeed_kernel.benchmark.muse_spark_monokernel import layer_rank_weights
    from tokenspeed_kernel.benchmark.muse_spark_monokernel_gluon import (
        preprocessed_experts,
    )
    from tokenspeed_kernel.ops.model.muse_spark.monokernel import (
        prepare_muse_spark_front,
        prepare_muse_spark_layer,
    )

    from tokenspeed.runtime.models.muse_spark_monokernel import CHAIN_ROWS, MAX_ROWS

    shard = layer_rank_weights(rank, PAGE)

    def all_ranks(own: torch.Tensor) -> torch.Tensor:
        # The packer slices this rank's rows out of the replicated weight.
        whole = torch.zeros(WORLD * own.shape[0], own.shape[1], dtype=own.dtype)
        whole[rank * own.shape[0] : (rank + 1) * own.shape[0]] = own
        return whole.to(device)

    gates = {k: shared[k].to(device) for k in ("alpha1", "beta1", "pre_gain")}
    front = dict(
        rank=rank,
        qkvg=shard["w_qkvg"].to(device),
        o=shard["w_o"].to(device),
        **gates,
        router=shared["router"].t().to(device),
        router_bias=shared["bias"].to(device),
        pool=all_ranks(shard["w_pool"]),
        pre_exp_gain=shared["pre_exp_gain"].to(device),
    )
    whole = dict(
        **front,
        experts=preprocessed_experts(rank, EXPERTS, device),
        experts_kernel="gluon_mxfp4_precomputed_moe_apply",
        post=all_ranks(shard["w_post"]),
        **{
            k: shared[k].to(device)
            for k in ("pen_gain", "post_gain", "alpha2", "beta2", "in_gain")
        },
    )
    for index, layer in enumerate(layers):
        full = index % 2 == 0
        if index in (0, len(layers) - 1):
            layer.front = prepare_muse_spark_front(
                tensors=dict(front, full=full), max_rows=CHAIN_ROWS
            )
            assert layer.front is not None
        else:
            layer.fused = prepare_muse_spark_layer(
                tensors=dict(whole, full=full), max_rows=MAX_ROWS
            )
            assert layer.fused is not None


def _check_release(rank: int, device: torch.device) -> None:
    from tokenspeed_kernel.benchmark.muse_spark_monokernel import (
        layer_rank_weights,
        layer_shared,
        rope_table,
    )
    from tokenspeed_kernel.ops.communication._iris import (
        LEADING_BOUNDARY,
        TorchAllocator,
        allocation_bytes,
        existing_context,
    )

    from tokenspeed.runtime.distributed.comm_backend.registry import (
        initialize_comm_backend,
    )
    from tokenspeed.runtime.distributed.comm_ops import prepare_all_reduce_runtime
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict["enable_memory_saver"] = True
    saver = TorchMemorySaverAdapter.create(enable=True, device=str(device))
    most = max(requests * chain for requests, chain in SHAPES)
    shared = layer_shared(42, LENGTH, most)
    with saver.region(tag="weights", enable_cpu_backup=True):
        cos_sin = rope_table(LENGTH + most).to(device)
        layers = [_Layer(index, cos_sin) for index in range(4)]
        _pack(layers, rank, device, shared)
    model = _Model(layers)

    # Two requests of equal length, each with its own pages.
    kv = layer_rank_weights(rank, LENGTH + most)
    pages = kv["k_cache"].shape[0] // PAGE
    with saver.region(tag="kv_cache", enable_cpu_backup=False):
        caches = [
            tuple(torch.cat([kv[k]] * 2).to(device) for k in ("k_cache", "v_cache"))
            for _ in layers
        ]
    tables = torch.stack([shared["table"], shared["table"] + pages])
    with saver.named_region("executor_inputs"):
        hidden = shared["h"].to(device)
        normed = shared["a_in"].to(device)
        decode = {}
        for requests, chain in SHAPES:
            pos = torch.arange(LENGTH, LENGTH + chain)
            slots = tables[:requests, pos // PAGE].long() * PAGE + pos % PAGE
            decode[requests, chain] = _DecodeInputs(
                page_table=tables[:requests].to(device),
                seq_lens=torch.full(
                    (requests,), LENGTH + chain, dtype=torch.int32, device=device
                ),
                slots=slots.flatten().to(device),
                caches=caches,
            )

    # As at startup: reserve the launches' mailbox, then the communication
    # preparation makes the heap. The launches' own buffers, made after it,
    # must not stay in ordinary segments.
    reserve_monokernel_heap(model)
    initialize_comm_backend()
    assert prepare_all_reduce_runtime((RANKS,), torch.bfloat16, backend=None)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    communication_bytes = _ordinary_bytes(device)
    cpu_group = pg_manager.get_process_group("gloo", RANKS)
    prepare_monokernel_state(
        model, pg_manager.get_device_process_group(RANKS), cpu_group, rank
    )
    state = model.monokernel_state

    # Iris's own barrier flags, one int32 for each pair of ranks, come first.
    # Heaps that begin at different places leave no gap before the scratch.
    # Other allocators (IRIS_ALLOCATOR) promise no place for it.
    ctx = existing_context()
    start = int(ctx.get_heap_bases()[rank]) % LEADING_BOUNDARY
    starts = [None] * WORLD
    dist.all_gather_object(starts, start, group=cpu_group)
    if isinstance(ctx.heap.allocator, TorchAllocator):
        flags = allocation_bytes((WORLD, WORLD), torch.int32)
        place = (state.scratch.data_ptr() - flags) % LEADING_BOUNDARY
        assert place == (0 if len(set(starts)) == 1 else start)

    def step(requests: int, chain: int) -> list[torch.Tensor]:
        """An eager decode step; its outputs and cache rows on the CPU."""
        rows, inputs = requests * chain, decode[requests, chain]
        ctx = ForwardContext(
            attn_backend=inputs,
            token_to_kv_pool=inputs,
            bs=requests,
            num_extends=0,
            input_num_tokens=rows,
            forward_mode=ForwardMode.DECODE,
            output_layout=ForwardOutputLayout(0, 0, requests, chain),
        )
        outputs = []

        def front(layer: _Layer, stream: torch.Tensor, x: torch.Tensor):
            out = layer.decode_front(stream, ctx, x, None)
            assert (out is None) == (requests > 1)
            if out is None:
                return stream
            outputs.extend((out[0], *out[1]))
            return out[0]

        state.start_step()
        assert state.claim_taps(rows, ctx)
        stream, x = front(layers[0], hidden[:rows], normed[:rows]), normed[:rows]
        for layer in layers[1:3]:
            stream, x, _ = layer(
                positions=inputs.slots,
                hidden_states=stream,
                ctx=ctx,
                attention_input=x,
                attention_input_fp8=None,
                next_input_layernorm=None,
                owned_global_rows=None,
            )
            outputs.append(x)
            if state.owned is not None:
                outputs.append(state.owned)
        outputs.append(state.tap_rows(rows))
        outputs.append(front(layers[3], stream, x))
        state.finish_step()
        outputs += [cache[inputs.slots] for pair in caches for cache in pair]
        return [t.cpu() for t in outputs]

    expected = {shape: step(*shape) for shape in SHAPES}
    assert all(
        t.isfinite().all() for outputs in expected.values() for t in outputs
    ), "a launch gave a value that is not finite"

    for last in SHAPES:
        # The release must drop what this step leaves: no later step clears it.
        step(*last)
        torch.cuda.synchronize(device)
        dist.barrier()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        released = _ordinary_bytes(device)
        assert released == communication_bytes, (last, released, communication_bytes)
        saver.resume(tag="weights")
        for shape in SHAPES:
            for got, want in zip(step(*shape), expected[shape], strict=True):
                assert torch.equal(got, want), (last, shape)
    torch.cuda.synchronize(device)


def _worker(rank: int, rendezvous: str) -> None:
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    mapping = Mapping(
        rank=rank,
        world_size=WORLD,
        attn_tp_size=WORLD,
        moe_tp_size=WORLD,
        moe_ep_size=1,
    )
    pg_manager.init_distributed(
        mapping, distributed_init_method=rendezvous, backend="nccl", device_id=device
    )
    pg_manager.init_process_group(RANKS)
    global_server_args_dict["mapping"] = mapping
    try:
        _check_release(rank, device)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.version.hip is None, reason="the launches run on gfx950")
def test_eager_decode_keeps_no_ordinary_memory_across_release(tmp_path):
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("the Muse Spark monokernels run on gfx950")
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        mp.spawn(
            _worker,
            args=(f"file://{tmp_path / 'rendezvous'}",),
            nprocs=WORLD,
            join=True,
        )
