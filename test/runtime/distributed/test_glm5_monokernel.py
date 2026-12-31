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

"""GLM-5.3 decode steps with and without the monokernel launches
(``docs/design/monokernel.md``), on the ranks of one TP group.

The model, its attention backend and its cache pool are the served ones, built
from a small checkpoint config with random weights: six layers whose order of
indexer, shared-selection, dense and MoE layers gives every hand-over between
a launched and a regular part. The pool has the size of a served one, over
2 GB a layer, so its last pages lie past the 2^31 bytes of a signed offset;
one request reads and writes the last pages, the others random ones. Verify
windows write two or more neighbouring rows, some across a page boundary, and
the row counts change between steps, with regular steps in between.

Each launch must match the regular kernels run from the same rows, including
the rows it writes into the latent cache, and must leave the rest of the cache
alone; the steps with launches must match the steps without. A row of NaN must
not stop a launch or change the other requests. After repeated ``weights``
release cycles, ordinary Torch allocator segments hold only what the
communication preparation holds, and the resumed steps, eager and from a CUDA
graph, repeat their first outputs bit for bit (``docs/design/event-loop.md``).
Last, the launches run from operands next to unmapped memory: an access outside
of an operand, which elsewhere only reads a neighbour, stops the process.

On four ranks the launches serve fewer row counts, and the regular kernels run
the other steps.
"""

import dataclasses
import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=900, suite="runtime-8gpu", exclusive_group="process-groups")

HIDDEN, EXPERTS, TOP_K, INDEX_TOPK = 6144, 256, 8, 2048
PAGE = 64
# Cache pages of the served deployment: 2.2 GB of latents a layer.
PAGES = 60_000
# The attention of a "shared" layer launches, here before a dense MLP and before a
# MoE. That of a "full" layer, which selects its slots, keeps the regular path.
INDEXER_TYPES = ("full", "shared", "shared", "shared", "full", "shared")
DENSE_LAYERS = 2
# Row counts of one test's steps, by the rows a request: launched ones, one
# that keeps the regular path (3, 10, 16 and 18), and changes between them, as
# when a request ends and another one starts.
STEPS = {
    1: (1, 2, 3, 12, 4, 6, 8, 2, 1),
    2: (2, 4, 6, 8, 12, 10, 4, 12, 6, 2),
    4: (4, 8, 12, 16, 4),
    6: (12, 6, 12, 18, 6),
}
# First written position of each request: more and fewer keys than the
# selection takes, and windows across a page boundary (64 k - 1).
STARTS = (
    *(20_479, 3_000, 700, 9_023, 5_002, 2_100),
    *(4_031, 640, 2_047, 8_100, 260, 3_333),
)

# The checkpoint's formats, in AMD Quark's export: MXFP4 (W4A4) experts and
# MLPs, block-FP8 attention projections.
_E8M0_FP4 = {
    "dtype": "fp4",
    "qscheme": "per_group",
    "ch_axis": -1,
    "group_size": 32,
    "scale_format": "e8m0",
    "scale_calculation_mode": "even",
}
_FP8 = {"dtype": "fp8_e4m3", "symmetric": True, "round_method": "half_even"}
_BLOCK_FP8 = {
    "input_tensors": {
        **_FP8,
        "qscheme": "per_group",
        "ch_axis": -1,
        "group_size": 128,
        "is_dynamic": True,
        "observer_cls": "PerGroupMinMaxObserver",
    },
    "weight": {
        **_FP8,
        "qscheme": "per_block",
        "block_size": [128, 128],
        "scale_type": "float32",
        "is_dynamic": False,
        "observer_cls": "PerBlock2DMinMaxObserver",
    },
}
_PROJECTIONS = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")


def _checkpoint_config() -> dict:
    layers = range(len(INDEXER_TYPES) + 1)
    names = [f"model.layers.{i}.self_attn.{p}" for i in layers for p in _PROJECTIONS]
    names += [
        f"model.layers.{i}.self_attn.indexer.{p}"
        for i in layers
        for p in ("wk", "wq_b")
    ]
    return {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "attention_bias": False,
        "dtype": "bfloat16",
        "eos_token_id": [1],
        "ep_size": 1,
        "first_k_dense_replace": DENSE_LAYERS,
        "head_dim": 192,
        "hidden_act": "silu",
        "hidden_size": HIDDEN,
        "index_head_dim": 128,
        "index_n_heads": 32,
        "index_share_for_mtp_iteration": True,
        "index_skip_topk_offset": 3,
        "index_topk": INDEX_TOPK,
        "index_topk_freq": 4,
        "index_topk_pattern": None,
        "indexer_rope_interleave": True,
        "indexer_types": [*INDEXER_TYPES, "full"],
        "intermediate_size": 12288,
        "kv_lora_rank": 512,
        "max_position_embeddings": 1 << 20,
        "moe_intermediate_size": 2048,
        "moe_layer_freq": 1,
        "n_group": 1,
        "n_routed_experts": EXPERTS,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 64,
        "num_experts_per_tok": TOP_K,
        "num_hidden_layers": len(INDEXER_TYPES),
        "num_key_value_heads": 64,
        "num_nextn_predict_layers": 1,
        "q_lora_rank": 2048,
        "qk_head_dim": 256,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "rms_norm_eps": 1e-5,
        "rope_interleave": True,
        "rope_parameters": {"rope_theta": 8_000_000, "rope_type": "default"},
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "tie_word_embeddings": False,
        "topk_group": 1,
        "topk_method": "noaux_tc",
        "v_head_dim": 256,
        "vocab_size": 1024,
        "quantization_config": {
            "quant_method": "quark",
            "global_quant_config": {
                "input_tensors": {**_E8M0_FP4, "is_dynamic": True},
                "weight": {**_E8M0_FP4, "is_dynamic": False},
            },
            "layer_quant_config": {name: _BLOCK_FP8 for name in names},
            "export": {"pack_method": "reorder", "weight_format": "real_quantized"},
        },
    }


def _ordinary_bytes(device: torch.device) -> int:
    """Bytes held by ordinary Torch allocator segments on ``device``."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == device.index
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _guarded_memory(device: torch.device, place: str):
    """The kernel tests' ``GuardedMemory``: copies of tensors with unmapped
    memory behind or in front of them."""
    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "guarded_memory", root / "tokenspeed-kernel/test/amd/guarded_memory.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GuardedMemory(device, place=place)


def _guard_launches(monokernel, memory) -> None:
    """Give the launches guarded weights, launch states and step inputs, all
    but the cache and the words on the symmetric heap."""
    from tokenspeed.runtime.models import glm5_monokernel

    for part in monokernel.launches():
        part.layers = {
            layer: dataclasses.replace(packed, weights=memory.copy(packed.weights))
            for layer, packed in part.layers.items()
        }
        part.state = dataclasses.replace(
            part.state,
            local_words=memory.copy(part.state.local_words),
            counts=memory.copy(part.state.counts),
        )

    unguarded = glm5_monokernel.attention_inputs

    def guarded(*args):
        inputs = unguarded(*args)
        # Without the cache in it while the other inputs are copied.
        empty = dataclasses.replace(inputs, kv_cache=None)
        return dataclasses.replace(memory.copy(empty), kv_cache=inputs.kv_cache)

    glm5_monokernel.attention_inputs = guarded


def _count_compiles() -> dict[str, Mock]:
    """From here on, the calls that compile each part's launch kernel."""
    from tokenspeed_kernel.ops.model.glm5.monokernel import gluon

    kernels = {"attention": gluon._attn.gluon_glm5_attn_gfx950}
    return {
        part: patch.object(kernel, "_do_compile", wraps=kernel._do_compile).start()
        for part, kernel in kernels.items()
    }


def _check_compiles(launches, compiles: dict[str, Mock]) -> None:
    """One binary a row count: a launch found the one that every rank had
    compiled when the ranks met, so none compiled while a peer waited."""
    for part in launches:
        rows = {rows for _, rows, _ in part.started}
        assert compiles[part.sample.part].call_count == len(rows), part.sample.part


def _server_args(
    path: str, rank: int, world: int, tokens_per_request: int, requests: int
):
    from tokenspeed.runtime.utils.server_args import ServerArgs

    speculation = {}
    if tokens_per_request > 1:
        speculation = {
            "speculative_algorithm": "MTP",
            "speculative_draft_model_path": path,
            "speculative_num_steps": tokens_per_request - 1,
            "speculative_num_draft_tokens": tokens_per_request,
        }
    args = ServerArgs(
        model=path,
        device="cuda",
        world_size=world,
        attn_tp_size=world,
        decode_monokernel=True,
        max_model_len=1 << 16,
        max_num_seqs=requests,
        chunked_prefill_size=8192,
        kv_cache_dtype="fp8",
        enable_prefix_caching=True,
        enable_memory_saver=True,
        weight_memory_policy="cpu_backup",
        enforce_eager=True,
        **speculation,
    )
    args.mapping.rank = rank
    return args


def _build_model(model_cls, model_config, mapping, rank: int, **kwargs):
    """The model with random weights: those that the TP group splits differ by
    rank, the replicated ones do not."""
    from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
    from tokenspeed.runtime.model_loader.loader import run_post_load_hooks
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.models.deepseek_v3 import absorb_mla_kv_b_proj
    from tokenspeed.runtime.models.glm5 import (
        GlmMoeDsaDecoderLayer,
        pad_fused_qkv_a_proj_weight_for_fp8_blockscale,
    )

    config = model_config.hf_text_config
    quant = Mxfp4Config.from_config(_checkpoint_config()["quantization_config"])
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        model = model_cls(config, mapping, quant, **kwargs)
    shards = torch.Generator(device="cuda").manual_seed(100 + rank)
    replicated = torch.Generator(device="cuda").manual_seed(99)
    split = ("q_b_proj", "kv_b_proj", "o_proj", "experts", "gate_up_proj", "down_proj")
    for name, param in model.named_parameters():
        generator = shards if any(part in name for part in split) else replicated
        noise = torch.randn(param.shape, device="cuda", generator=generator)
        if param.dtype == torch.float8_e4m3fn:
            data = (64 * noise).clamp(-448, 448).to(param.dtype)
        elif name.endswith("weight_scale_inv"):
            # Unit outputs from unit inputs: codes of 64 times a unit normal.
            fan_in = param.shape[1] * 128
            data = (1 + noise / 4) / (64 * fan_in**0.5)
        elif param.dtype == torch.uint8:
            # MXFP4 scales 2^-10 to 2^-7, and any two 4-bit codes.
            low, high = (117, 121) if name.endswith("weight_scale") else (0, 256)
            data = torch.randint(
                low, high, param.shape, device="cuda", generator=generator
            )
        elif name.endswith("e_score_correction_bias"):
            # The checkpoint's biases lie near 7, close to each other.
            data = 7 + noise / 4
        elif name.endswith("k_norm.bias"):
            data = noise / 8
        elif param.dim() == 1:
            data = 1 + noise / 8
        else:
            data = noise / param.shape[1] ** 0.5
            if name.endswith("gate.weight"):
                data *= 2
        param.data.copy_(data)
    for layer in model.modules():
        if not isinstance(layer, GlmMoeDsaDecoderLayer):
            continue
        pad_fused_qkv_a_proj_weight_for_fp8_blockscale(layer.self_attn)
        absorb_mla_kv_b_proj(layer.self_attn)
        if layer.self_attn.indexer is not None:
            layer.self_attn.indexer.set_wk_weights_proj_loaded()
    run_post_load_hooks(model, torch.device("cuda"))
    return model.eval()


def _attention(args, model_config, width: int, rank: int, device):
    """The served attention backend and cache pool."""
    from tokenspeed.runtime.layers.attention.registry import create_attn_components

    # Latents and index keys: the plan gives every layer both.
    row_bytes = (576 + 132) * len(INDEXER_TYPES)
    return create_attn_components(
        args,
        model_config,
        gpu_id=device.index,
        rank=rank,
        gpu_memory=0.0,
        enable_memory_saver=True,
        draft_model_config=None,
        decode_input_tokens=width,
        graph_reserve_bytes=0,
        post_profile_bytes=0,
        probe_batch_rows=None,
        profiled_cache_bytes=PAGES * PAGE * row_bytes,
        reuse_target_backend=None,
        reuse_draft_backend=None,
    )


class _Cache:
    """A served attention backend over a cache pool of the served size, with
    random keys on the pages of ``len(STARTS)`` requests. ``indexers`` tells
    for each layer whether its indexer selects slots."""

    def __init__(
        self, args, backend, pool, model, width: int, indexers: tuple[bool, ...], device
    ) -> None:
        from tokenspeed.runtime.layers.paged_attention import bind_cache_groups

        self.width = width
        self.backend, self.pool = backend, pool
        arena = self.pool.arena
        with arena.memory_saver_adapter.named_region("attention_state"):
            groups = tuple(arena.cache_group_specs)
            counts = arena.cache_group_page_counts
            self.backend.configure_runtime(
                request_slot_capacity=args.max_num_seqs + 1,
                cache_group_specs=groups,
                cache_group_page_counts=counts,
            )
            self.backend.init_cuda_graph_state(
                args.max_num_seqs,
                cache_group_specs=groups,
                cache_group_page_counts=counts,
                max_tokens_per_req=self.width,
                overlap_schedule_depth=0,
                max_extend_tokens=0,
                incremental_slot_count=0,
            )
        bind_cache_groups(model, self.pool)
        (self.group,) = self.backend.group_ids
        self.planes = [
            self.pool.get_key_buffer(i).view(-1, 576).view(torch.uint8)
            for i in range(len(indexers))
        ]
        slots = self.planes[0].shape[0]
        assert slots * 576 > 2**31
        self.tables = self._page_tables(slots // PAGE).to(device)
        self._fill(slots, indexers, device)

    def _page_tables(self, pages: int) -> torch.Tensor:
        """``[requests, pages]``: the first request holds the last pages of
        the pool, the others random ones; page 0 is the null page."""
        generator = torch.Generator().manual_seed(5)
        needs = [(start + self.width - 1) // PAGE + 1 for start in STARTS]
        tables = torch.zeros(len(STARTS), max(needs), dtype=torch.int32)
        last = pages - needs[0]
        tables[0, : needs[0]] = last + torch.randperm(needs[0], generator=generator)
        free = 1 + torch.randperm(last - 1, generator=generator)
        for request, need in enumerate(needs[1:], start=1):
            tables[request, :need], free = free[:need], free[need:]
        return tables

    def _fill(self, slots: int, indexers: tuple[bool, ...], device) -> None:
        """Unit normal latents in every slot, and index keys on the pages of
        the requests."""
        generator = torch.Generator(device=device).manual_seed(6)
        for plane in self.planes:
            for rows in plane.split(1 << 18):
                noise = torch.randn(rows.shape, device=device, generator=generator)
                rows.copy_(noise.to(torch.float8_e4m3fn).view(torch.uint8))
        used = self.tables[self.tables > 0].long()
        loc = (used[:, None] * PAGE + torch.arange(PAGE, device=device)).flatten()
        assert int(loc.max()) == slots - 1
        for layer, selects in enumerate(indexers):
            if selects:
                keys = torch.randn(len(loc), 128, device=device, generator=generator)
                self.pool.set_index_k_buffer(
                    layer, loc, keys.bfloat16(), write_mask=None
                )

    def context(self, rows: int, *, idle: bool):
        """The forward context and positions of a verify step of ``rows``; an
        idle one has no live request, as the step that captures a graph."""
        from tokenspeed.runtime.execution.context import ForwardContext
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

        requests, device = rows // self.width, self.tables.device
        tables = self.tables[:requests]
        starts = torch.tensor(STARTS[:requests], device=device)
        if idle:
            tables, starts = torch.zeros_like(tables), torch.zeros_like(starts)
        self.backend.refresh_decode_metadata(
            requests,
            0 if idle else requests,
            torch.arange(requests, device=device),
            (starts + self.width).to(torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables={self.group: tables},
        )
        ctx = ForwardContext(
            attn_backend=self.backend,
            token_to_kv_pool=self.pool,
            bs=requests,
            num_extends=0,
            input_num_tokens=rows,
            forward_mode=ForwardMode.DECODE,
            output_layout=ForwardOutputLayout(0, 0, requests, self.width),
        )
        return (
            ctx,
            (starts[:, None] + torch.arange(self.width, device=device)).flatten(),
        )

    def write_slots(self, positions: torch.Tensor) -> torch.Tensor:
        pages = self.tables[
            torch.arange(len(positions), device=positions.device) // self.width,
            positions // PAGE,
        ]
        return pages.long() * PAGE + positions % PAGE

    def rest(self, layer: int, slots: torch.Tensor) -> torch.Tensor:
        """A sum over the layer's latents outside of ``slots``."""
        plane = self.planes[layer].view(torch.int32)
        return plane.sum() - plane[slots].sum()


def _order_selections(layers) -> None:
    """Sort the slots that each indexer layer selects. The scorer returns the
    same set in an order that changes from run to run, and the order of a sum
    changes its rounding, which no bit-for-bit comparison would survive."""

    def ordered(attn):
        select = attn._compute_decode_topk_indices

        def run(*args, **kwargs):
            selection = select(*args, **kwargs)
            slots = selection.topk_indices
            last = torch.iinfo(torch.int32).max
            keys = torch.where(slots < 0, last, slots).sort(dim=1).values
            slots.copy_(torch.where(keys == last, -1, keys))
            return selection

        return run

    for layer in layers:
        if layer.self_attn.indexer is not None:
            layer.self_attn._compute_decode_topk_indices = ordered(layer.self_attn)


def _relative_error(got, want, base) -> torch.Tensor:
    """``[rows]``: the error of ``got`` over what ``want`` adds to
    ``base``."""
    want, base = want.float(), base.float()
    return ((got.float() - want).norm(dim=1) / (want - base).norm(dim=1)).cpu()


class _CheckedLaunches:
    """The launches of a model, each compared with the regular kernels from
    the rows it took."""

    def __init__(self, model, monokernel, cache: _Cache) -> None:
        self.model, self.cache, self.monokernel = model, cache, monokernel
        self.checks = {"attention": self.check_attention}
        # The unchecked launches, by part.
        self.run = {p.sample.part: p.run for p in monokernel.launches()}
        self.checked: list[tuple[str, int]] = []

    def __enter__(self) -> "_CheckedLaunches":
        for part in self.monokernel.launches():
            part.run = self.checks[part.sample.part]
        return self

    def __exit__(self, *error) -> None:
        for part in self.monokernel.launches():
            part.run = self.run[part.sample.part]

    def _regular_attention(self, layer, positions, x, ctx) -> torch.Tensor:
        """The complete rows after the layer's attention by the regular
        kernels, which write the caches."""
        with patch.object(layer, "attention_launches", None):
            rows, residual = layer.attend(positions, x, ctx, None, None)
        return layer.comm_manager.post_attn_reduce_norm(rows, residual, ctx)[1]

    def _same_on_all_ranks(self, out: torch.Tensor) -> None:
        gathered = [torch.empty_like(out) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, out)
        assert all(torch.equal(rows, out) for rows in gathered)

    def check_attention(self, layer_id, attn, x, positions, ctx) -> torch.Tensor:
        layer, cache = self.model.layers[layer_id], self.cache
        slots = cache.write_slots(positions)
        rest = cache.rest(layer_id, slots)
        before = cache.planes[layer_id][slots].clone()
        out = self.run["attention"](layer_id, attn, x, positions, ctx)
        got = cache.planes[layer_id][slots].clone()
        assert (got != before).any(dim=1).all()
        assert torch.equal(cache.rest(layer_id, slots), rest)
        # The regular kernels at the launch's boundary: complete rows in and out.
        want = self._regular_attention(layer, positions, x, ctx)
        error = _relative_error(out, want, x)
        fp8 = torch.float8_e4m3fn
        want_kv = cache.planes[layer_id][slots].view(fp8).float()
        kv_error = _relative_error(got.view(fp8), want_kv, torch.zeros_like(want_kv))
        assert (error < 0.1).all(), (len(x), layer_id, error)
        assert (kv_error < 0.1).all(), (len(x), layer_id, kv_error)
        self._same_on_all_ranks(out)
        self.checked.append(("attention", layer_id))
        return out


def _start_rank(
    path: str, rank: int, world: int, tokens_per_request: int, requests: int, device
):
    """Join the TP group. Returns the server arguments and the memory saver."""
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict_update
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    args = _server_args(path, rank, world, tokens_per_request, requests)
    global_server_args_dict_update(args)
    pg_manager.init_distributed(
        args.mapping,
        distributed_init_method=f"file://{path}/rendezvous",
        backend="nccl",
        device_id=device,
    )
    pg_manager.init_process_group(tuple(range(world)))
    return args, TorchMemorySaverAdapter.create(enable=True, device=str(device))


def _check(path: str, rank: int, world: int, tokens_per_request: int, device) -> None:
    from tokenspeed_kernel.ops.model.glm5.monokernel import gluon

    from tokenspeed.runtime.distributed.comm_backend.registry import (
        initialize_comm_backend,
    )
    from tokenspeed.runtime.distributed.comm_ops import prepare_all_reduce_runtime
    from tokenspeed.runtime.engine.rank_setup import load_model_config
    from tokenspeed.runtime.models.glm5 import GlmMoeDsaModel
    from tokenspeed.runtime.models.glm5_monokernel import (
        Glm5Monokernel,
        launched_attention_layers,
    )

    steps = STEPS[tokens_per_request]
    requests = max(steps) // tokens_per_request
    args, saver = _start_rank(path, rank, world, tokens_per_request, requests, device)
    mapping = args.mapping
    model_config = load_model_config(args, path, draft_of=None)
    with saver.region(tag="weights", enable_cpu_backup=True):
        model = _build_model(
            GlmMoeDsaModel, model_config, mapping, rank, prefix="model"
        )
    config = model_config.hf_text_config
    monokernel = Glm5Monokernel(
        config,
        dict(enumerate(model.layers)),
        attention_layers=launched_attention_layers(config),
        mapping=mapping,
        tokens_per_request=tokens_per_request,
    )
    monokernel.pack()
    # As at startup: the launches' words create the heap, then the ordinary
    # all-reduces join it.
    initialize_comm_backend()
    monokernel.prepare_communication(device)
    assert prepare_all_reduce_runtime(
        mapping.all_reduce_groups, torch.bfloat16, backend=None
    )
    with saver.named_region("runtime_states"):
        for layer in model.layers:
            layer.self_attn.reserve_decode_topk_workspace(max(steps), device)
    _order_selections(model.layers)
    built = _attention(args, model_config, tokens_per_request, rank, device)
    cache = _Cache(
        args,
        built.attn_backend,
        built.token_to_kv_pool,
        model,
        tokens_per_request,
        tuple(kind == "full" for kind in INDEXER_TYPES),
        device,
    )
    inputs = torch.Generator(device="cuda").manual_seed(7)
    with saver.named_region("executor_inputs"):
        embeds = torch.randn(max(steps), HIDDEN, device="cuda", generator=inputs)
        embeds = embeds.bfloat16()
        with_nan = embeds.clone()
        with_nan[1] = float("nan")
    launches = monokernel.launches()
    # Every step of these rows launches some part of a layer.
    served = tuple(sorted({rows for part in launches for rows in part.rows}))
    checks = _CheckedLaunches(model, monokernel, cache)

    @torch.no_grad()
    def step(rows: int, rows_in: torch.Tensor = embeds) -> torch.Tensor:
        ctx, positions = cache.context(rows, idle=False)
        return model(None, positions, ctx, input_embeds=rows_in[:rows])[0]

    # The regular steps first: they also make every lazy workspace, which the
    # regular kernels keep per stream.
    graph_rows = max(served)
    stream = torch.cuda.Stream()
    regular = {rows: step(rows).cpu() for rows in steps}
    for rows in steps:
        assert torch.equal(step(rows).cpu(), regular[rows]), rows
    with torch.cuda.stream(stream):
        step(graph_rows)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    communication_bytes = _ordinary_bytes(device)
    monokernel.prepare_launches(device)
    compiles = _count_compiles()
    # A server's first launches run in the idle steps that warm its graphs up.
    for rows in served:
        ctx, positions = cache.context(rows, idle=True)
        with torch.no_grad():
            model(None, positions, ctx, input_embeds=embeds[:rows])

    def launched_parts(rows: int) -> list[tuple[str, int]]:
        """The launches of a step, in order: all that the kernel has on so many
        ranks."""
        if rows not in gluon._ROWS["attention"].get(world, ()):
            return []
        shared = (i for i, kind in enumerate(INDEXER_TYPES) if kind == "shared")
        return [("attention", layer) for layer in shared]

    first = {}
    with checks:
        for rows in steps:
            checks.checked.clear()
            first[rows] = step(rows).cpu()
            if rows not in served:
                assert not checks.checked and torch.equal(first[rows], regular[rows])
                continue
            assert checks.checked == launched_parts(rows)
            # The parts hand each other complete rows in BF16, where the
            # regular code norms the FP32 sum of a reduction. MXFP4 inputs turn
            # that rounding into other 4-bit codes, so only a wrong hand-over
            # (a norm or a residual left out or applied twice), whose error is
            # near 1, exceeds this bound.
            error = _relative_error(
                first[rows], regular[rows], torch.zeros_like(regular[rows])
            )
            assert (error < 0.5).all(), (rows, error)

    for rows in served:
        # A NaN row's request loses its own later rows, which read its key.
        healthy = torch.arange(rows) // tokens_per_request != 1 // tokens_per_request
        got = step(rows, with_nan).cpu()
        assert torch.equal(got[healthy], first[rows][healthy]), rows
        assert torch.equal(step(rows).cpu(), first[rows]), rows

    graph = torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        step(graph_rows)
        ctx, positions = cache.context(graph_rows, idle=False)
        with torch.cuda.graph(graph, stream=stream):
            captured = model(None, positions, ctx, input_embeds=embeds[:graph_rows])[0]
    torch.cuda.current_stream().wait_stream(stream)

    def check() -> None:
        for rows in steps:
            assert torch.equal(step(rows).cpu(), first[rows]), rows
            cache.context(graph_rows, idle=False)
            graph.replay()
            assert torch.equal(captured.cpu(), first[graph_rows]), rows

    check()
    _check_compiles(launches, compiles)
    retained = (
        *(t for part in launches for t in (part.state.heap_words, part.state.counts)),
        *(part.state.local_words for part in launches),
        *(part.out for part in launches),
        *(layer.self_attn.w_kc for layer in model.layers),
    )
    addresses = [t.data_ptr() for t in retained]
    for cycle in range(3):
        torch.cuda.synchronize(device)
        dist.barrier()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        released = _ordinary_bytes(device)
        saver.resume(tag="weights")
        assert released == communication_bytes, (cycle, released, communication_bytes)
        assert [t.data_ptr() for t in retained] == addresses
        check()

    outputs = [part.out for part in launches]
    for place in ("end", "start"):
        memory = _guarded_memory(device, place)
        _guard_launches(monokernel, memory)
        for rows in served:
            # A step's own output rows, which the next launch reads.
            for part, out in zip(launches, outputs):
                part.out = memory.copy(out[:rows])
            assert torch.equal(step(rows).cpu(), first[rows]), (place, rows)
    torch.cuda.synchronize(device)


def _check_dummy_load(
    path: str, rank: int, world: int, tokens_per_request: int, device
) -> None:
    from tokenspeed.runtime.configs.device_config import DeviceConfig
    from tokenspeed.runtime.configs.load_config import LoadConfig
    from tokenspeed.runtime.engine.rank_setup import load_model_config
    from tokenspeed.runtime.model_loader import get_model

    args, _ = _start_rank(path, rank, world, tokens_per_request, 1, device)
    model = get_model(
        model_config=load_model_config(args, path, draft_of=None),
        load_config=LoadConfig(load_format="dummy"),
        device_config=DeviceConfig("cuda"),
    )
    parts = {part.sample.part for part in model.monokernel.launches()}
    assert parts == {"attention"}


def _worker(rank: int, path: str, world: int, tokens_per_request: int, check) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    try:
        check(path, rank, world, tokens_per_request, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _spawn(tmp_path, world: int, tokens_per_request: int, check) -> None:
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("the GLM-5.3 monokernels run on gfx950")
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    (tmp_path / "config.json").write_text(json.dumps(_checkpoint_config()))
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        mp.spawn(
            _worker,
            args=(str(tmp_path), world, tokens_per_request, check),
            nprocs=world,
            join=True,
        )


@pytest.mark.skipif(torch.version.hip is None, reason="the launches run on gfx950")
@pytest.mark.parametrize("tokens_per_request", sorted(STEPS))
@pytest.mark.parametrize("world", (8, 4))
def test_steps_with_launches_match_the_regular_steps(
    tmp_path, world, tokens_per_request
):
    _spawn(tmp_path, world, tokens_per_request, _check)


@pytest.mark.skipif(torch.version.hip is None, reason="the launches run on gfx950")
def test_dummy_weights_pack(tmp_path):
    """``--load-format dummy`` skips ``load_weights``, but packs the launches as
    a checkpoint does."""
    _spawn(tmp_path, 4, 6, _check_dummy_load)
