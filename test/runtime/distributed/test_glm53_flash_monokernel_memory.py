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

"""GLM-5.3-Flash's decode monokernel keeps nothing outside its lifecycles
across memory release and resume (``docs/design/event-loop.md``).

The launches' mailbox lives on the Iris heap (the communication lifecycle: a
``weights`` release keeps it mapped), and so do the mailboxes of the TP
group's Lamport two-shot (``glm53_flash_lamport_two_shot_capacities``), which
the regular path's decode all-reduces take. The step counter and both output
sets (a DSA front's outputs among them) live in the memory saver's CPU-backed
``runtime_states`` region, and the packed weights are the layers' own (the
``weights`` region). The checkpoints' first eight layers on four gfx950 ranks
-- three dense layers and five MoE layers, so every kind of launch: dense
and MoE launches ending with the next (KDA) layer's attention input, a dense
and a MoE launch that also run the next (DSA) layer's attention front into
that layer's caches, and the last launch -- run eagerly and from a CUDA
graph through the registered launch op, after a dense layer's attention
(producer-direct) and MLP (ordinary) outputs reduce with the mHC post through
the two-shot, as the regular path reduces them in a decode step past the
launches' rows; after each of repeated drain + ``weights`` release cycles,
ordinary Torch allocator segments hold only the communication preparation's
bytes, and after resume the step reproduces its first outputs bit for bit at
the same addresses."""

import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from tokenspeed.runtime.distributed.mapping import Mapping

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=600, suite="runtime-4gpu", exclusive_group="process-groups")

WORLD = 4
# The released checkpoints' MoE layers: MXFP4 (W4A4) routed and shared experts
# in AMD Quark's dynamic-MXFP4 export.
_E8M0_FP4 = {
    "dtype": "fp4",
    "qscheme": "per_group",
    "ch_axis": -1,
    "group_size": 32,
    "scale_format": "e8m0",
    "scale_calculation_mode": "even",
}
_QUARK_DYNAMIC_MXFP4 = {
    "quant_method": "quark",
    "global_quant_config": {
        "input_tensors": {**_E8M0_FP4, "is_dynamic": True},
        "weight": {**_E8M0_FP4, "is_dynamic": False},
    },
    "export": {"pack_method": "reorder", "weight_format": "real_quantized"},
}


def _ordinary_bytes(device: torch.device) -> int:
    """Bytes held by ordinary Torch allocator segments on ``device``."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == device.index
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _pools(tensors) -> set[tuple[int, int]]:
    """Allocator pool ids of the segments holding ``tensors``: a small tensor
    can share an ordinary segment with the communication preparation's, which
    the byte count alone does not see."""
    pointers = [t.data_ptr() for t in tensors]
    pools = set()
    for segment in torch.cuda.memory_snapshot():
        first = segment["address"]
        if any(first <= p < first + segment["total_size"] for p in pointers):
            pools.add(tuple(segment["segment_pool_id"]))
    return pools


class _Layer(nn.Module):
    """The parts of a GLM-5.3-Flash decoder layer that its launch packs: the
    MoE block (a dense layer's block-FP8 MLP), both norms and both
    sublayers' mHC mixes. (The attention modules need KV caches and
    attention backends this test does not set up, and the launch reads none
    of them.)"""

    def __init__(
        self,
        config,
        mapping: Mapping,
        quant,
        layer_id: int,
        generator,
        self_attn: nn.Module | None = None,
    ):
        from tokenspeed.runtime.layers.layernorm import RMSNorm
        from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
        from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
        from tokenspeed.runtime.models.glm53_flash import Glm53FlashMoE

        super().__init__()
        H = config.hidden_size
        self.is_kda_layer = config.is_kda_layer(layer_id)
        self.is_moe_layer = config.mlp_layer_types[layer_id] == "sparse"
        # A DSA layer's attention, as the previous launch's front reads it.
        self.self_attn = self_attn
        if self.is_moe_layer:
            self.mlp = Glm53FlashMoE(
                config=config,
                mapping=mapping,
                quant_config=quant,
                layer_index=layer_id,
                prefix=f"model.layers.{layer_id}.mlp",
            )
        else:
            # The checkpoints' dense MLPs: block-FP8 overrides of the MXFP4
            # export.
            self.mlp = GatedMLP.tensor_parallel(
                hidden_size=H,
                intermediate_size=config.intermediate_size,
                activation=gated_activation(config.hidden_act, config.swiglu_limit),
                tp_rank=mapping.dense.tp_rank,
                tp_size=mapping.dense.tp_size,
                tp_group=mapping.dense.tp_group,
                reduce_results=False,
                fusions=(),
                quant_config=Fp8Config(
                    is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
                ),
                prefix=f"model.layers.{layer_id}.mlp",
            )
        self.input_layernorm = RMSNorm(H, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(H, eps=config.rms_norm_eps)

        def mixes():
            # FP32, as the decoder layer declares them.
            f32 = {"generator": generator, "device": "cuda", "dtype": torch.float32}
            fn = torch.randn(24, 4 * H, **f32) / 128
            scale = torch.rand(3, **f32)
            base = torch.randn(24, **f32) / 4
            return (nn.Parameter(t, requires_grad=False) for t in (fn, scale, base))

        self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base = mixes()
        self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base = mixes()
        for norm in (self.input_layernorm, self.post_attention_layernorm):
            norm.weight.data.copy_(
                1 + torch.randn(H, generator=generator, device="cuda") / 8
            )


class _DsaAttention(nn.Module):
    """A DSA layer's attention as the previous launch's front reads it: its
    weights (``monokernel_front_tensors``) and, for a decode step, its caches
    (``decode_front_caches``). (The regular module needs a KV pool and an
    attention backend this test does not set up.)"""

    def __init__(self, generator, caches) -> None:
        super().__init__()
        H, q_lora, kv_lora, heads, nope = 4096, 1536, 512, 16, 256
        cuda = {"device": "cuda", "generator": generator}

        def fp8(n, k):
            w = (torch.randn(n, k, **cuda) * 64).clamp(-448, 448)
            return (
                w.to(torch.float8_e4m3fn),
                torch.rand(n // 128, k // 128, **cuda) / 4096,
            )

        w_qkv, s_qkv = fp8(q_lora + kv_lora, H)
        w_qb, s_qb = fp8(heads * nope, q_lora)
        bf = lambda *shape: (torch.randn(*shape, **cuda) / 64).bfloat16()  # noqa: E731
        self.front = {
            "w_qkv": w_qkv,
            "s_qkv": s_qkv,
            "w_qn": torch.ones(q_lora, device="cuda", dtype=torch.bfloat16),
            "w_kvn": torch.ones(kv_lora, device="cuda", dtype=torch.bfloat16),
            "w_qb": w_qb,
            "s_qb": s_qb,
            "w_ik": bf(160, H),
            "w_ig": bf(128, H),
            "w_iq": bf(4096, q_lora),
            "ln_w": torch.ones(128, device="cuda"),
            "ln_b": torch.zeros(128, device="cuda"),
            "ape": torch.zeros(4, 128, device="cuda"),
            "w_kc": bf(heads, kv_lora, nope),
            "constants": {
                "page": 64,
                "index_rows": 16,
                "norm_eps": 1e-6,
                "index_eps": 1e-6,
            },
        }
        self.caches = caches

    def monokernel_front_tensors(self, tokens: int) -> dict:
        return {
            **self.front,
            "constants": {**self.front["constants"], "tokens": tokens},
        }

    def decode_front_caches(self, ctx, rows: int):
        del ctx
        return self.caches(rows)


class _Model(nn.Module):
    """The model the seam packs: the config, the layers and the seam's
    field."""

    def __init__(self, config, layers: list[nn.Module]):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(layers)
        self.monokernel = None


def _load_dense(mlp, generator) -> None:
    """Random E4M3 codes and FP32 block scales of this rank's dense MLP
    shards, then the loader's post-load hooks."""
    from tokenspeed.runtime.model_loader.loader import run_post_load_hooks

    for proj in (mlp.gate_up_proj, mlp.down_proj):
        codes = torch.randn(proj.weight.shape, device="cuda", generator=generator)
        proj.weight.data.copy_((codes * 64).clamp(-448, 448).to(torch.float8_e4m3fn))
        scales = proj.weight_scale_inv
        scales.data.copy_(
            torch.rand(scales.shape, device="cuda", generator=generator) / 4096
        )
    run_post_load_hooks(mlp, torch.device("cuda"))


def _load(block, generator, replicated) -> None:
    """Random MXFP4 codes and scales of this rank's shards (``generator``), a
    BF16 gate and a correction bias alike on every rank (``replicated``), then
    the loader's post-load hooks (the routed launch takes the shared
    expert)."""
    from tokenspeed.runtime.model_loader.loader import run_post_load_hooks

    experts, shared = block.experts, block.shared_experts
    codes = (
        experts.w13_weight,
        experts.w2_weight,
        shared.gate_up_proj.weight,
        shared.down_proj.weight,
    )
    scales = (
        experts.w13_weight_scale,
        experts.w2_weight_scale,
        shared.gate_up_proj.weight_scale,
        shared.down_proj.weight_scale,
    )
    for param in codes:
        param.data.copy_(
            torch.randint(0, 256, param.shape, device="cuda", generator=generator)
        )
    for param in scales:
        param.data.copy_(
            torch.randint(117, 121, param.shape, device="cuda", generator=generator)
        )
    gate = block.gate
    gate.weight.data.copy_(
        torch.randn(gate.weight.shape, device="cuda", generator=replicated) / 32
    )
    gate.e_score_correction_bias.data.copy_(
        torch.randn(gate.weight.shape[0], device="cuda", generator=replicated) / 16
    )
    run_post_load_hooks(block, torch.device("cuda"))
    assert block.shared_expert_fused


def _check_release(rank: int, device: torch.device, release_cycles: int) -> None:
    from tokenspeed_kernel.ops.model.glm53_flash.monokernel import (
        Glm53FlashDsaCaches,
    )

    from tokenspeed.runtime.configs.glm53_flash_config import Glm53FlashTextConfig
    from tokenspeed.runtime.distributed.comm_backend.registry import (
        initialize_comm_backend,
    )
    from tokenspeed.runtime.distributed.comm_ops import (
        acquire_all_reduce_outputs,
        prepare_all_reduce_runtime,
        prepare_lamport_two_shot,
        reserve_lamport_two_shot,
    )
    from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.models.glm53_flash import (
        _reduce_mhc_post,
        glm53_flash_lamport_two_shot_capacities,
    )
    from tokenspeed.runtime.models.glm53_flash_monokernel import (
        MAX_ROWS,
        Glm53FlashMonokernel,
        served_rows,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    mapping = global_server_args_dict["mapping"]
    # Three dense layers, then five MoE layers; layers 3 and 7 are DSA
    # layers, the others KDA. 5 MTP draft tokens: launches of 6 and 12 rows.
    config = Glm53FlashTextConfig(
        num_hidden_layers=8, mlp_layer_types=["dense"] * 3 + ["sparse"] * 5
    )
    dsa_layers = (3, 7)
    assert [not config.is_kda_layer(i) for i in range(8)] == [
        i in dsa_layers for i in range(8)
    ]
    global_server_args_dict["enable_memory_saver"] = True
    saver = TorchMemorySaverAdapter.create(enable=True, device=str(device))
    quant = Mxfp4Config.from_config(_QUARK_DYNAMIC_MXFP4)
    # Each rank's expert shards differ; the replicated weights (mixes, norms,
    # router) agree on every rank, so the ranks route alike.
    shards = torch.Generator(device="cuda").manual_seed(100 + rank)
    replicated = torch.Generator(device="cuda").manual_seed(99)
    # The DSA layers' caches (one set both write), as the KV pool holds
    # them (its own region): an MLA cache of 64-token pages, the KPool tail rings, page table and index
    # plane, and a decode step's lengths, slots and write locations.
    requests = max(served_rows(6)) // 6
    with saver.region(tag="kv_cache", enable_cpu_backup=False):
        kv_cache = torch.zeros(8, 64, 1, 512, dtype=torch.float8_e4m3fn, device="cuda")
        tail_k = torch.zeros(requests + 1, 9, 128, dtype=torch.bfloat16, device="cuda")
        tail_g = torch.zeros_like(tail_k)
        table = torch.arange(1, 1 + requests * 4, dtype=torch.int32, device="cuda")
        table = table.view(requests, 4)
        index_k = torch.zeros(
            requests * 4 + 1, 16, 128, dtype=torch.float8_e4m3fn, device="cuda"
        )
        index_s = torch.zeros(requests * 4 + 1, 16, 1, device="cuda")
        seq_lens = torch.tensor(
            [100 + 7 * q for q in range(requests)], dtype=torch.int32, device="cuda"
        )
        slots = torch.arange(1, requests + 1, device="cuda")
        locs = torch.arange(64, 64 + 6 * requests, device="cuda")

    def caches(rows: int) -> Glm53FlashDsaCaches:
        return Glm53FlashDsaCaches(
            kv_cache=kv_cache,
            locs=locs[:rows],
            tail_k=tail_k,
            tail_g=tail_g,
            seq_lens=seq_lens[: rows // 6],
            slots=slots[: rows // 6],
            table=table[: rows // 6],
            index_k=index_k,
            index_s=index_s,
        )

    with saver.region(tag="weights", enable_cpu_backup=True):
        # The DSA fronts' weights in their own dtypes (FP32 scales and norms).
        fronts = {i: _DsaAttention(replicated, caches) for i in dsa_layers}
        with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
            layers = [
                _Layer(config, mapping, quant, i, replicated, fronts.get(i))
                for i in range(config.num_hidden_layers)
            ]
        for layer in layers:
            if layer.is_moe_layer:
                _load(layer.mlp, shards, replicated)
            else:
                _load_dense(layer.mlp, shards)
    model = _Model(config, layers)
    monokernel = Glm53FlashMonokernel(model, mapping, 6)
    monokernel.pack()
    # Startup's communication preparation: the two-shot's reservation before
    # the launches' mailbox creates the heap, then the TP group's ordinary
    # all-reduce state and its two-shot, for the served decode rows.
    backend = initialize_comm_backend()
    group = mapping.attn.tp_group
    capacities = glm53_flash_lamport_two_shot_capacities(
        mapping, config.hidden_size, max(monokernel.rows)
    )
    assert list(capacities) == [group]
    for declared, numel in capacities.items():
        reserve_lamport_two_shot(declared, numel, torch.bfloat16, backend=None)
    monokernel.prepare_communication(device)
    assert prepare_all_reduce_runtime(
        mapping.all_reduce_groups, torch.bfloat16, backend=None
    )
    for declared, numel in capacities.items():
        assert prepare_lamport_two_shot(declared, numel, torch.bfloat16, backend=None)
    two_shot = backend.iris.state(group, torch.bfloat16).lamport_two_shot
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    # What the communication preparation keeps in ordinary segments (the Iris
    # heap with the mailboxes, the two-shot's stage counters): the launches
    # and the two-shot's reductions must not add to it.
    communication_bytes = _ordinary_bytes(device)
    monokernel.prepare_launches(device)
    assert model.monokernel is monokernel
    # The step counter and every output live in the memory saver's regions.
    assert all(o.dsa is not None for o in monokernel.outputs)
    runtime = (
        monokernel.state.step,
        *(t for o in monokernel.outputs for t in (o.residual, o.post, o.comb)),
        *(t for o in monokernel.outputs for t in (o.x, o.codes, o.scales)),
        *(t for o in monokernel.outputs for t in o.workspace),
        *(
            t
            for o in monokernel.outputs
            for t in (o.dsa.query, o.dsa.index_query, o.dsa.index_kwg, *o.dsa.workspace)
        ),
    )
    assert (0, 0) not in _pools(runtime), _pools(runtime)

    H, rows = config.hidden_size, max(monokernel.rows)
    inputs = torch.Generator(device="cuda").manual_seed(7)
    with saver.named_region("executor_inputs"):
        # The streams, mixes and partials of a step's first launch; the
        # partials differ by rank (the all-reduce sums them).
        residual = torch.randn(rows, 4, H, device="cuda", generator=inputs).bfloat16()
        post = 2 * torch.rand(rows, 4, device="cuda", generator=inputs)
        comb = torch.softmax(
            torch.randn(rows, 4, 4, device="cuda", generator=inputs), -1
        )
        parts = torch.randn(len(layers), rows, H, device="cuda", generator=inputs)
        parts = (parts * (rank + 1) / 4).bfloat16()
        # A dense layer's attention and MLP output partials, which the
        # regular path reduces (dense_layer).
        dense_parts = torch.randn(2, rows, H, device="cuda", generator=inputs)
        dense_parts = (dense_parts * (rank + 1) / 4).bfloat16()

    def dense_layer(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """A dense layer's sublayer outputs reduced with the mHC post on the
        regular path (a decode step past the launches' rows), through the
        two-shot: the attention output from producer-direct memory, the MLP
        output from ordinary memory."""
        (attn_out,) = acquire_all_reduce_outputs(((rows, H),), dense_parts, group)
        attn_out.copy_(dense_parts[0, :rows])
        mixes = (post[:rows, :, None], comb[:rows])
        streams = _reduce_mhc_post(attn_out, residual[:rows], *mixes, group)
        return streams, _reduce_mhc_post(dense_parts[1, :rows], streams, *mixes, group)

    def step(rows: int) -> tuple[torch.Tensor, ...]:
        """A decode step: a dense layer's regular reductions
        (:func:`dense_layer`), then the launches: each but the last ends with
        the next layer's attention input, before a DSA layer with its
        attention front too (into the DSA caches); each next launch takes
        them. Returns the dense layer's streams, copies of every launch's
        outputs and the cache rows the step writes (the outputs alternate
        between two buffers)."""
        dense_streams = dense_layer(rows)
        monokernel.start_step()
        streams, post_, comb_ = residual[:rows], post[:rows], comb[:rows]
        outputs = []
        for i in range(len(layers)):
            streams = monokernel.run(i, parts[i, :rows], streams, post_, comb_, None)
            outputs.append(streams.clone())
            if i + 1 == len(layers):
                break
            x, post_, comb_, fp8, front = monokernel.take_attention_input(rows, None)
            assert fp8 is None and (front is not None) == (i + 1 in dsa_layers)
            outputs += [x.clone(), post_.clone(), comb_.clone()]
            if front is not None:
                outputs += [
                    t.clone() for t in (front.query, front.index_query, front.index_kwg)
                ]
        monokernel.finish_step()
        # The cache rows the step writes (its requests' rows only).
        return (
            *dense_streams,
            *outputs,
            kv_cache.view(-1, 512)[locs[:rows]],
            tail_k[slots[: rows // 6]],
            index_k[table[: rows // 6].flatten()],
            index_s[table[: rows // 6].flatten()],
        )

    def snapshot(outputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        return tuple(t.cpu() for t in outputs)

    epochs = two_shot.epochs.clone()
    expected = {r: snapshot(step(r)) for r in monokernel.rows}
    # The dense layer's reductions took the two-shot (its stage counters
    # moved).
    assert not torch.equal(epochs, two_shot.epochs)
    # Every rank ends a step (its last launch's streams), and the dense
    # layer, with the same streams (every all-reduce ends equal), which a
    # stale or partial mailbox would break.
    for streams in (expected[rows][-5], *expected[rows][:2]):
        mine = streams.to(device)
        gathered = [torch.empty_like(mine) for _ in range(WORLD)]
        dist.all_gather(gathered, mine)
        assert all(torch.equal(g, mine) for g in gathered)
        del mine, gathered

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step(rows)
        with torch.cuda.graph(graph, stream=stream):
            captured = step(rows)
    torch.cuda.current_stream().wait_stream(stream)

    def check() -> None:
        for r in monokernel.rows:
            for got, want in zip(snapshot(step(r)), expected[r]):
                assert torch.equal(got, want)
        graph.replay()
        for got, want in zip(snapshot(captured), expected[rows]):
            assert torch.equal(got, want)

    check()
    experts = [layer.mlp.experts for layer in layers if layer.is_moe_layer]
    dense = [layer.mlp for layer in layers if not layer.is_moe_layer]
    retained = (
        monokernel.scratch,
        monokernel.state.step,
        two_shot.region,
        two_shot.epochs,
        *(t for o in monokernel.outputs for t in (o.residual, o.post, o.x, o.codes)),
        *(e.w13_weight for e in experts),
        *(e._moe_backend_state.w2 for e in experts),
        *(mlp.gate_up_proj.weight for mlp in dense),
        *(mlp.down_proj.weight_scale_inv for mlp in dense),
        residual,
    )
    addresses = [t.data_ptr() for t in retained]

    for cycle in range(release_cycles):
        torch.cuda.synchronize(device)
        dist.barrier()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        released = _ordinary_bytes(device)
        assert released == communication_bytes, (cycle, released, communication_bytes)
        saver.resume(tag="weights")
        assert [t.data_ptr() for t in retained] == addresses
        check()
    torch.cuda.synchronize(device)

    # Plain decode packs the same layers for one-token requests: steps of up
    # to MAX_ROWS of them launch, but for one row the DSA front refuses (the
    # regular indexer query runs another GEMV tile there), so a one-request
    # step keeps the regular path.
    plain = Glm53FlashMonokernel(model, mapping, 1)
    plain.pack()
    assert plain.rows == tuple(range(2, MAX_ROWS + 1))


def _worker(rank: int, rendezvous: str, release_cycles: int) -> None:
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
    pg_manager.init_process_group(tuple(range(WORLD)))
    global_server_args_dict["mapping"] = mapping
    try:
        _check_release(rank, device, release_cycles)
    finally:
        dist.barrier()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.version.hip is None, reason="the launch runs on gfx950")
def test_launches_keep_no_ordinary_memory_across_release(tmp_path):
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("the GLM-5.3-Flash FFN monokernel runs on gfx950")
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        mp.spawn(
            _worker,
            args=(f"file://{tmp_path / 'rendezvous'}", 3),
            nprocs=WORLD,
            join=True,
        )
