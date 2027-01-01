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
the rows it writes into the latent cache and the index keys, and must leave
the rest of them alone; an index front must also lead the selection to the
regular one's slots; the launch of a whole layer must equal the launches of its
two parts; the steps with launches must match the steps without. After repeated
``weights`` release cycles, ordinary Torch allocator segments hold only what
the communication preparation holds, and the resumed steps, eager and from a
CUDA graph, repeat their first outputs bit for bit
(``docs/design/event-loop.md``).

On four ranks the launches serve fewer row counts, and the regular kernels run
the other steps.

The MTP draft runs a round of the drafter on its own cache: the first step over
the verify's rows, narrowed to one a request, and the steps after it launch the
FFN, then the final norm and the LM head, whose tokens must be those of the
regular head for the launch's own normed rows. After a prompt, the second step
selects slots again. Last, the served drafter runs the rounds of prompts and
verifies in turn. Before all of that, the executor's warm-up rounds after dummy
prompts must have compiled everything that the first prompts' rounds run.
"""

import dataclasses
import json
import os
import sys
from contextlib import ExitStack
from functools import partial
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
# The launches of the layers below: a dense MLP after an attention launch and
# after an index front, whose attention ends with regular kernels, whole MoE
# layers, the second over its input rows, a MoE layer from its core on, and
# launches after regular parts and after launches.
INDEXER_TYPES = ("full", "shared", "shared", "shared", "full", "shared")
DENSE_LAYERS = 2
# Row counts of one test's steps, by the rows a request: launched ones, one
# that keeps the regular path (3, 16 and 18), and changes between them, as
# when a request ends and another one starts.
STEPS = {
    1: (1, 2, 3, 12, 4, 6, 8, 2, 1),
    4: (4, 8, 12, 16, 4),
    6: (12, 6, 12, 18, 6),
}
# First written position of each request: more and fewer keys than the
# selection takes, and windows across a page boundary (64 k - 1).
STARTS = (
    *(20_479, 3_000, 700, 9_023, 5_002, 2_100),
    *(4_031, 640, 2_047, 8_100, 260, 3_333),
)
# The draft's rounds, by the ranks: the requests, launched ones and a count that
# keeps the regular path (3), and whether the round's steps reuse the first
# one's selection.
DRAFT_ROUNDS = {
    8: ((1, True), (3, True), (2, False)),
    4: ((4, True), (3, True), (4, False)),
}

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


def _count_compiles() -> dict[str, Mock]:
    """From here on, the calls that compile each part's launch kernel."""
    from tokenspeed_kernel.ops.model.glm5.monokernel import gluon

    kernels = {
        "attention": gluon._attn.gluon_glm5_attn_gfx950,
        "index_front": gluon._front.gluon_glm5_index_front_gfx950,
        "index_select": gluon._index_select.gluon_glm5_index_select_gfx950,
        "ffn": gluon._ffn.gluon_glm5_ffn_gfx950,
        "layer": gluon._layer.gluon_glm5_layer_gfx950,
        "layer_back": gluon._layer.gluon_glm5_layer_back_gfx950,
        "head": gluon._head.gluon_glm5_head_gfx950,
    }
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
    split += ("lm_head",)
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


def _attention(args, model_config, draft_config, width: int, rank: int, device):
    """The served attention backends and cache pools of a target and its
    draft (None for a target alone)."""
    from tokenspeed.runtime.layers.attention.registry import create_attn_components

    layers = len(INDEXER_TYPES) + (draft_config is not None)
    # Latents and index keys: the plan gives every layer both.
    row_bytes = (576 + 132) * layers
    return create_attn_components(
        args,
        model_config,
        gpu_id=device.index,
        rank=rank,
        gpu_memory=0.0,
        enable_memory_saver=True,
        draft_model_config=draft_config,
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
        # An index page as int32 words: 64 keys of 32 words, then their scales.
        self.index_planes = {
            i: self.pool.get_index_k_buffer(i).view(-1, PAGE * 132).view(torch.int32)
            for i, selects in enumerate(indexers)
            if selects
        }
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

    def index_words(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Where the index keys of ``slots`` lie in an index plane: 32 words of
        codes and the scale."""
        page, place = slots[:, None] // PAGE, slots[:, None] % PAGE
        codes = place * 32 + torch.arange(32, device=slots.device)
        return page, torch.cat((codes, PAGE * 32 + place), dim=1)

    def index_rest(self, layer: int, slots: torch.Tensor) -> torch.Tensor:
        """A sum over the layer's index keys outside of ``slots``."""
        plane = self.index_planes[layer]
        return plane.sum() - plane[self.index_words(slots)].sum()

    def index_keys(self, layer: int, slots: torch.Tensor) -> torch.Tensor:
        """``[rows, 128]``: the values of the index keys in ``slots``."""
        words = self.index_planes[layer][self.index_words(slots)]
        codes = words[:, :32].contiguous().view(torch.float8_e4m3fn).float()
        return codes * words[:, 32:].contiguous().view(torch.float32)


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


def _routes_apart(layer, x: torch.Tensor) -> torch.Tensor:
    """``[rows]``: whether no rounding of the router decides the row's
    experts: the eighth and ninth keys are further apart than the roundings
    of two BF16 scores and logits near 1. On the CPU: a double product on the
    GPU keeps a BLAS workspace in an ordinary segment."""
    gate = layer.mlp.gate
    logits = x.double().cpu() @ gate.weight.double().cpu().T
    keys = torch.sigmoid(logits) + gate.e_score_correction_bias.double().cpu()
    top = keys.topk(TOP_K + 1, dim=1).values
    return top[:, -2] - top[:, -1] > 2**-7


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
        self.checks = {
            "attention": self.check_attention,
            "index_front": partial(self.check_front, "index_front"),
            "index_select": partial(self.check_front, "index_select"),
            "ffn": self.check_ffn,
            "layer": self.check_layer,
            "layer_back": self.check_layer_back,
        }
        # The unchecked launches, by part.
        self.run = {p.sample.part: p.run for p in monokernel.launches()}
        self.checked: list[tuple[str, int]] = []
        self.apart = 0
        # The context of the step that runs, set by the step.
        self.ctx = None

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
        names = "attention_launches", "front_launches", "select_launches"
        with ExitStack() as stack:
            for name in names:
                stack.enter_context(patch.object(layer, name, None))
            rows, residual = layer.attend(positions, x, ctx, None, None)
        return layer.comm_manager.post_attn_reduce_norm(rows, residual, ctx)[1]

    def _regular_ffn(self, layer, a, ctx) -> torch.Tensor:
        """The complete rows after the layer's MoE by the regular kernels."""
        x = layer.post_attention_layernorm(a)
        part = layer.mlp(x, *layer.comm_manager.get_num_tokens(ctx))
        return layer.comm_manager.post_mlp_comm(part, a, ctx)[0] + a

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

    def check_front(self, part, layer_id, attn, x, positions, ctx):
        """A launch of an index front, and the selection by the launch itself
        or by the regular kernels after it."""
        layer, cache = self.model.layers[layer_id], self.cache
        slots, shared = cache.write_slots(positions), ctx.attn_backend.sparse_topk
        plane, words = cache.index_planes[layer_id], cache.index_words(slots)
        rest = cache.rest(layer_id, slots), cache.index_rest(layer_id, slots)
        # NaN codes in the rows' own slots: a step writes the same keys into the
        # first layer as the step before it.
        cache.planes[layer_id][slots], plane[words] = 0x7F, 0x7F7F7F7F
        # Slots that no step selects, so what the launch leaves out shows.
        attn._decode_topk_indices_buffer.fill_(-2)
        out = self.run[part](layer_id, attn, x, positions, ctx)
        got = cache.planes[layer_id][slots].clone(), plane[words].clone()
        assert (got[0] != 0x7F).all() and (got[1] != 0x7F7F7F7F).all()
        after = cache.rest(layer_id, slots), cache.index_rest(layer_id, slots)
        assert after == rest
        keys = cache.index_keys(layer_id, slots)
        published = shared.decode
        chosen, counts = published.topk_indices, published.topk_lens
        assert torch.equal((chosen >= 0).sum(dim=1), counts)
        assert (chosen >= -1).all()
        rows = attn.core_from_front(out, ctx)
        complete = layer.comm_manager.post_attn_reduce_norm(rows, x, ctx)[1]
        # The regular selection writes the same buffers.
        selection = dataclasses.replace(
            published, topk_indices=chosen.clone(), topk_lens=counts.clone()
        )
        # The regular kernels from the same rows: they write both caches, select,
        # and run the same core, here over the launch's slots.
        select, regular_slots = attn._compute_decode_topk_indices, []

        def regular_select(*args, **kwargs):
            regular_slots.append(select(*args, **kwargs).topk_indices.clone())
            return selection

        attn._compute_decode_topk_indices = regular_select
        want = self._regular_attention(layer, positions, x, ctx)
        attn._compute_decode_topk_indices = select
        fp8 = torch.float8_e4m3fn
        want_kv = cache.planes[layer_id][slots].view(fp8).float()
        kv_error = _relative_error(got[0].view(fp8), want_kv, torch.zeros_like(want_kv))
        want_keys = cache.index_keys(layer_id, slots)
        key_error = _relative_error(keys, want_keys, torch.zeros_like(want_keys))
        # A row's share of slots that the regular kernels select as well. The two
        # paths scale the inputs of the block-FP8 projections differently, so
        # their index queries differ by the rounding of E4M3 codes, a few
        # percent: enough to swap the slots next to the last selected score.
        # With a wrong query it would be near the share of the keys that a row
        # selects, 0.1 for the first request.
        (regular,) = regular_slots
        same = torch.stack(
            [
                torch.isin(a[a >= 0], b).double().mean()
                for a, b in zip(selection.topk_indices, regular)
            ]
        )
        error = _relative_error(complete, want, x)
        where = len(x), layer_id
        assert (kv_error < 0.1).all(), (where, kv_error)
        assert (key_error < 0.1).all(), (where, key_error)
        assert (same > 0.9).all(), (where, same)
        assert (error < 0.1).all(), (where, error)
        # What follows reads the launch's own keys and slots.
        cache.planes[layer_id][slots], plane[words] = got
        chosen.copy_(selection.topk_indices)
        counts.copy_(selection.topk_lens)
        shared.decode = published
        self.checked.append((part, layer_id))
        return out

    def check_ffn(self, layer_id, a) -> torch.Tensor:
        layer = self.model.layers[layer_id]
        out = self.run["ffn"](layer_id, a)
        want = self._regular_ffn(layer, a, self.ctx)
        x = layer.post_attention_layernorm(a)
        error, apart = _relative_error(out, want, a), _routes_apart(layer, x)
        # Each path rounds the sum with the residual, here over three times the
        # MoE part, to BF16 once, and the regular router rounds its weights.
        assert (error[apart] < 0.015).all(), (len(a), layer_id, error)
        self._same_on_all_ranks(out)
        self.apart += int(apart.sum())
        self.checked.append(("ffn", layer_id))
        return out

    def _check_joined(self, part: str, layer_id: int, out, a, x) -> None:
        """``out`` of a launch that joins ``part``'s two halves, with ``a`` the
        complete rows between them by other kernels, from the rows ``x``."""
        want = self._regular_ffn(self.model.layers[layer_id], a, self.ctx)
        # MXFP4 inputs turn the rounding of ``a`` into other 4-bit codes, and near
        # ties into other experts: see the bound of the whole step.
        error = _relative_error(out, want, x)
        assert (error < 0.5).all(), (part, len(x), layer_id, error)
        self._same_on_all_ranks(out)
        self.checked.append((part, layer_id))

    def check_layer(self, layer_id, attn, x, positions, ctx) -> torch.Tensor:
        layer, plane = self.model.layers[layer_id], self.cache.planes[layer_id]
        slots, x = self.cache.write_slots(positions), x.clone()
        rest = self.cache.rest(layer_id, slots)
        plane[slots] = 0x7F  # NaN codes, as for an index front
        out = self.run["layer"](layer_id, attn, x, positions, ctx)
        got = plane[slots].clone()
        assert (got != 0x7F).all()
        assert torch.equal(self.cache.rest(layer_id, slots), rest)
        if "ffn" in self.run:
            a = self.run["attention"](layer_id, attn, x, positions, ctx)
            assert torch.equal(plane[slots], got), (len(x), layer_id)
            two = self.run["ffn"](layer_id, a)
            assert torch.equal(out, two), (len(x), layer_id)
        a = self._regular_attention(layer, positions, x, ctx)
        self._check_joined("layer", layer_id, out, a, x)
        return out

    def check_layer_back(self, layer_id, attn, front, x, ctx) -> torch.Tensor:
        layer, x = self.model.layers[layer_id], x.clone()
        cached = self.cache.planes[layer_id].view(torch.int32).sum()
        out = self.run["layer_back"](layer_id, attn, front, x, ctx)
        assert self.cache.planes[layer_id].view(torch.int32).sum() == cached
        # The regular core over the same query, keys and slots. The kernel's own test
        # (test_glm5_layer_gfx950.py) compares this launch bit for bit with the
        # launches of its two halves.
        rows = attn.core_from_front(front, ctx)
        a = layer.comm_manager.post_attn_reduce_norm(rows, x, ctx)[1]
        self._check_joined("layer_back", layer_id, out, a, x)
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
        launched_ffn_layers,
        launched_front_layers,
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
    layers = dict(enumerate(model.layers))
    monokernel = Glm5Monokernel(
        "GLM-5.3",
        config,
        layers,
        attention_layers=launched_attention_layers(config),
        front_layers=launched_front_layers(config),
        ffn_layers=launched_ffn_layers(layers),
        head=None,
        required=True,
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
    built = _attention(args, model_config, None, tokens_per_request, rank, device)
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
    launches = monokernel.launches()
    # Every step of these rows launches some part of a layer.
    served = tuple(sorted({rows for part in launches for rows in part.rows}))
    index_parts = [p for p in (monokernel.front, monokernel.select) if p is not None]
    checks = _CheckedLaunches(model, monokernel, cache)

    @torch.no_grad()
    def step(rows: int) -> torch.Tensor:
        checks.ctx, positions = cache.context(rows, idle=False)
        return model(None, positions, checks.ctx, input_embeds=embeds[:rows])[0]

    # The regular steps first: they also make every lazy workspace, which the
    # regular kernels keep per stream.
    graph_rows = max(served)
    stream = torch.cuda.Stream()
    regular = {rows: step(rows).cpu() for rows in steps}
    with torch.cuda.stream(stream):
        step(graph_rows)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    communication_bytes = _ordinary_bytes(device)
    monokernel.prepare_launches(device)
    compiles = _count_compiles()
    if monokernel.ffn is not None:
        # The checks also launch the FFN alone at the joined rows.
        with saver.named_region("runtime_states"):
            monokernel.ffn.out = monokernel.ffn.outputs(max(served), HIDDEN, device)
    # A server's first launches run in the idle steps that warm its graphs up.
    for rows in served:
        ctx, positions = cache.context(rows, idle=True)
        with torch.no_grad():
            model(None, positions, ctx, input_embeds=embeds[:rows])

    def launched_parts(rows: int) -> list[tuple[str, int]]:
        """The launches of a step, in order: all that the kernels have on so
        many ranks."""
        kinds = {
            part for part in gluon._ROWS if rows in gluon._ROWS[part].get(world, ())
        }
        selects = monokernel.select is not None and rows in monokernel.select.rows
        index = "index_select" if selects else "index_front"
        order = []
        for layer, kind in enumerate(INDEXER_TYPES):
            shares, moe = kind == "shared", layer >= DENSE_LAYERS
            joined = "layer" if shares else "layer_back"
            if not (moe and joined in kinds):
                parts = ("attention" if shares else index, *(("ffn",) if moe else ()))
            else:
                parts = (joined,) if shares else (index, joined)
            order += [(part, layer) for part in parts if part in kinds]
        return order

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
    assert checks.apart or monokernel.ffn is None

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
        *(part.out for part in launches if part not in index_parts),
        *(rows for part in index_parts for rows in vars(part.out).values()),
        *(layer.self_attn.w_kc for layer in model.layers),
        *(layer.mlp.experts.w13_weight for layer in model.layers[DENSE_LAYERS:]),
    )
    addresses = [t.data_ptr() for t in retained]
    for cycle in range(2):
        torch.cuda.synchronize(device)
        dist.barrier()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        released = _ordinary_bytes(device)
        saver.resume(tag="weights")
        assert released == communication_bytes, (cycle, released, communication_bytes)
        assert [t.data_ptr() for t in retained] == addresses
        check()


def _check_dummy_load(
    path: str, rank: int, world: int, tokens_per_request: int, device
) -> None:
    from tokenspeed.runtime.configs.device_config import DeviceConfig
    from tokenspeed.runtime.configs.load_config import LoadConfig
    from tokenspeed.runtime.engine.rank_setup import load_model_config
    from tokenspeed.runtime.model_loader import get_model
    from tokenspeed.runtime.utils.env import global_server_args_dict

    args, _ = _start_rank(path, rank, world, tokens_per_request, 1, device)
    model = get_model(
        model_config=load_model_config(args, path, draft_of=None),
        load_config=LoadConfig(load_format="dummy"),
        device_config=DeviceConfig("cuda"),
    )
    parts = {part.sample.part for part in model.monokernel.launches()}
    assert parts == {"attention", "index_select", "layer", "layer_back"}
    # The joined launch keeps the slots in the order that it selected them.
    global_server_args_dict["dsa_slot_order"] = "sorted"
    ordered = model.build_monokernel()
    ordered.pack()
    parts = {part.sample.part for part in ordered.launches()}
    assert parts == {"attention", "index_front", "layer", "layer_back"}


def _launched(launches, requests: int) -> list[str]:
    """The parts of a draft step that launch, in order."""
    return [part for part, launch in launches.items() if requests in launch.rows]


def _check_draft(
    path: str, rank: int, world: int, tokens_per_request: int, device
) -> None:
    from tokenspeed_kernel.ops.model.glm5.monokernel import gluon

    from tokenspeed.runtime.distributed.comm_backend.registry import (
        initialize_comm_backend,
    )
    from tokenspeed.runtime.distributed.comm_ops import prepare_all_reduce_runtime
    from tokenspeed.runtime.engine.rank_setup import load_model_config
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.eagle import AcceptedPrefixPublisher
    from tokenspeed.runtime.execution.forward_batch_info import (
        CaptureHiddenMode,
        ForwardMode,
    )
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.logits_processor import (
        LogitsMetadata,
        prepare_logits_communication,
    )
    from tokenspeed.runtime.models.glm_moe_dsa_nextn import GlmMoeDsaForCausalLMNextN

    rounds = DRAFT_ROUNDS[world]
    most_requests = max(requests for requests, _ in rounds)
    args, saver = _start_rank(
        path, rank, world, tokens_per_request, most_requests, device
    )
    target_config = load_model_config(args, path, draft_of=None)
    draft_config = load_model_config(args, path, draft_of=target_config)
    assert draft_config.hf_text_config.decode_monokernel
    with saver.region(tag="weights", enable_cpu_backup=True):
        draft = _build_model(
            GlmMoeDsaForCausalLMNextN, draft_config, args.mapping, rank
        )
    layer = draft.model.decoder
    draft.post_quant_warmup()
    initialize_comm_backend()
    assert draft.prepare_communication_runtime(0)
    assert prepare_all_reduce_runtime(
        args.mapping.all_reduce_groups, torch.bfloat16, backend=None
    )
    prepare_logits_communication(draft, max_tokens=most_requests)
    most = most_requests * tokens_per_request
    with saver.named_region("runtime_states"):
        layer.self_attn.reserve_decode_topk_workspace(most, device)
    _order_selections([layer])
    built = _attention(
        args, target_config, draft_config, tokens_per_request, rank, device
    )
    cache = _Cache(
        args,
        built.draft_attn_backend,
        built.draft_token_to_kv_pool,
        draft,
        tokens_per_request,
        (True,),
        device,
    )
    backend, share = cache.backend, cache.backend.sparse_topk
    accepted = torch.tensor((4, 1, tokens_per_request, 2), device=device)
    accepted = accepted[:most_requests]
    inputs = torch.Generator(device="cuda").manual_seed(7)
    with saver.named_region("executor_inputs"):
        tokens = torch.randint(0, 1024, (most,), device="cuda", generator=inputs)
        captured = torch.randn(most, HIDDEN, device="cuda", generator=inputs)
        captured = captured.bfloat16()
    assert layer.attention_launches is layer.layer_launches is None
    # All that the kernels have on so many ranks, in a step's order.
    launches = {"ffn": layer.ffn_launches, "head": draft.monokernel.head}
    assert {part for part, launch in launches.items() if launch is None} == {
        part for part in launches if world not in gluon._ROWS[part]
    }
    launches = {p: launch for p, launch in launches.items() if launch is not None}
    ran = []
    for part, launch in launches.items():
        run = launch.run
        launch.run = lambda *a, part=part, run=run: (ran.append(part), run(*a))[1]

    def outputs(ctx, output) -> tuple[torch.Tensor, torch.Tensor]:
        """A step's normed rows and tokens, which the next step overwrites."""
        rows, tokens = output.hidden_states, output.next_token_ids
        want = draft.logits_processor(
            None, rows, draft.lm_head, LogitsMetadata.from_forward_context(ctx)
        )
        assert torch.equal(tokens, want.next_token_ids)
        return rows.cpu(), tokens.cpu()

    @torch.no_grad()
    def drafts(requests: int, reuse: bool, *, idle: bool) -> list[torch.Tensor]:
        """The normed rows and the tokens of a round's steps, a pair a step,
        each step from the same input, so that a step's error is its own.
        Without ``reuse`` the second step starts without a selection, as after a
        prompt."""
        rows = requests * tokens_per_request
        ctx, positions = cache.context(rows, idle=idle)
        starts = positions[::tokens_per_request]
        frontier = (starts + accepted[:requests]).to(torch.int32)
        live = torch.arange(requests, device=device) * tokens_per_request
        live += accepted[:requests] - 1
        first = dataclasses.replace(
            ctx,
            gather_ids=live,
            output_layout=ForwardOutputLayout(0, 0, requests, 1),
            draft_narrowing=AcceptedPrefixPublisher(backend, frontier),
            capture_hidden_mode=CaptureHiddenMode.LAST,
        )
        out = [*outputs(first, draft(first, tokens[:rows], positions, captured[:rows]))]
        selection = draft.prepare_dsa_topk_for_mtp_decode(
            (share.prefill, share.decode), live
        )
        if not reuse:
            selection = (None, None)
        for step in (1, 2):
            backend.advance_draft_forward_metadata(frontier + step)
            backend.publish_draft_step_locations(
                cache_start=frontier + step - 1, num_tokens=1
            )
            share.prefill, share.decode = selection
            ctx = ForwardContext(
                attn_backend=backend,
                token_to_kv_pool=cache.pool,
                bs=requests,
                num_extends=0,
                input_num_tokens=requests,
                forward_mode=ForwardMode.DECODE,
                output_layout=ForwardOutputLayout(0, 0, requests, 1),
                capture_hidden_mode=CaptureHiddenMode.LAST,
            )
            positions = frontier + step - 1
            rows_in = captured[step : step + requests]
            out += outputs(ctx, draft(ctx, tokens[:requests], positions, rows_in))
            selection = share.prefill, share.decode
        return out

    startup, after_prompt, after_verify = _served_rounds(
        draft, cache, tokens, captured, accepted
    )
    compiles = _count_compiles()
    _check_first_prompts(startup, after_prompt)
    ran.clear()

    # The head launches after a launch of the FFN only.
    layer.ffn_launches = None
    regular = {case: drafts(*case, idle=False) for case in rounds}
    assert not ran
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    ordinary = _ordinary_bytes(device)
    layer.ffn_launches = launches["ffn"]
    # A server's first launches run in the idle rounds that warm its graphs up.
    for requests in (r for r in launches["ffn"].rows if r <= most_requests):
        drafts(requests, True, idle=True)
        assert ran.count("ffn") == 3
        ran.clear()
    first = {}
    for case in rounds:
        ran.clear()
        first[case] = drafts(*case, idle=False)
        requests, _ = case
        parts = _launched(launches, requests)
        assert ran == parts * 3, case
        if not parts:
            assert all(map(torch.equal, first[case], regular[case]))
            continue
        for step, (got, want) in enumerate(zip(first[case][::2], regular[case][::2])):
            # As in the target's steps: only a wrong hand-over exceeds this.
            error = _relative_error(got, want, torch.zeros_like(want))
            assert (error < 0.5).all(), (case, step, error)
    for _ in range(2):
        torch.cuda.synchronize(device)
        dist.barrier()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        released = _ordinary_bytes(device)
        saver.resume(tag="weights")
        assert released == ordinary, (released, ordinary)
        for case in rounds:
            again = drafts(*case, idle=False)
            assert all(map(torch.equal, again, first[case])), case
    _check_compiles(launches.values(), compiles)
    vocab = draft.config.vocab_size
    counts = [requests for requests, _ in rounds if _launched(launches, requests)]
    _check_drafter(
        launches, ran, counts, after_prompt, after_verify, cache.width, vocab
    )


class _Startup:
    """What the executor's rounds after dummy prompts read, around the served
    drafter: there is no target here, so ``hidden`` are its rows, and
    ``prepare`` lays out prompts for the draft."""

    def __init__(self, drafter, requests: list[int], hidden, prepare) -> None:
        self.drafter = drafter
        self.input_buffers = drafter.input_buffers
        self.draft_attn_backend = drafter.attn_backend
        self.device = hidden.device
        self.hidden = hidden
        self.prepare = prepare
        # The two parts of an executor that the rounds call.
        self.forward_step = self.prefill_graph = self
        self.capture_bs = requests

    def max_dummy_requests(self) -> int:
        return max(self.capture_bs)

    def make_dummy_draft_batch(self, num_tokens: int, bs: int, backend):
        from tokenspeed.runtime.execution.context import ForwardContext
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

        assert num_tokens == bs and backend is self.draft_attn_backend
        ones = [1] * bs
        self.prepare(ones, [0] * bs, torch.ones(bs, dtype=torch.int64))
        return ForwardContext(
            # Holds no token selection now, like a target that made none.
            attn_backend=backend,
            token_to_kv_pool=None,
            bs=bs,
            num_extends=bs,
            input_num_tokens=bs,
            forward_mode=ForwardMode.EXTEND,
            output_layout=ForwardOutputLayout(bs, bs, 0, 1),
        )

    def _forward_dummy_extend(self, ctx, num_tokens: int):
        from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput

        return LogitsProcessorOutput(
            next_token_logits=None, hidden_states=self.hidden[:num_tokens]
        )


def _served_rounds(draft, cache: _Cache, tokens, hidden, accepted):
    """The served drafter's rounds after a prompt and after a verify, as
    functions of the request count, and its startup. ``tokens``, ``hidden`` and
    ``accepted`` are the target's outputs of a round."""
    from test.runtime.drafter_prefill_graph_test_utils import (
        ToyRunner,
        extend_input,
        prepare_extend,
    )

    from tokenspeed.runtime.execution.drafter.eagle import Eagle, EagleDraftInput
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates

    width, most, device = cache.width, len(accepted), tokens.device
    vocab = draft.config.vocab_size
    buffers = InputBuffers(
        max_bs=most,
        max_num_tokens=most * width,
        state_write_padding_pool_index=most,
        device=device,
    )
    drafter = Eagle(
        spec_num_tokens=width,
        spec_num_steps=width - 1,
        draft_model_runner=ToyRunner(draft, device, world_size=dist.get_world_size()),
        attn_backend=cache.backend,
        token_to_kv_pool=cache.pool,
        runtime_states=RuntimeStates(
            req_pool_size=most + 1,
            input_vocab_size=vocab,
            vocab_size=vocab,
            device=device,
            output_length=width,
        ),
        input_buffers=buffers,
        vocab_size=vocab,
    )
    starts = torch.tensor(STARTS[:most], device=device)
    drafter.runtime_states.valid_cache_lengths[:most] = starts

    def prepare(lengths: list[int], prefixes: list[int], ids: torch.Tensor) -> None:
        requests = len(lengths)
        tables = {cache.group: cache.tables[:requests]}
        prepare_extend(
            drafter,
            cache.backend,
            lengths,
            prefixes,
            final=True,
            ids=ids,
            extend_with_prefix=any(prefixes),
            extend_seq_lens_cpu=torch.tensor(lengths),
            extend_prefix_lens_cpu=torch.tensor(prefixes),
            extend_replay_lens_cpu=torch.zeros(requests, dtype=torch.int64),
            extend_prompt_lens_cpu=torch.tensor(prefixes) + torch.tensor(lengths),
            query_shard=None,
            block_tables=tables,
            block_tables_cpu={name: table.cpu() for name, table in tables.items()},
        )

    def after_prompt(requests: int) -> torch.Tensor:
        lengths, prefixes = [width] * requests, list(STARTS[:requests])
        prepare(lengths, prefixes, tokens[: requests * width])
        sampled, rows = tokens[:requests].int(), hidden[: requests * width]
        return drafter.draft(
            extend_input(drafter, lengths, sampled=sampled, hidden=rows)
        )

    def after_verify(requests: int) -> torch.Tensor:
        rows = requests * width
        _, positions = cache.context(rows, idle=False)
        buffers.positions_buf[:rows].copy_(positions)
        buffers.seq_lens_buf[:requests].copy_(starts[:requests] + width)
        buffers.req_pool_indices_buf[:requests].copy_(
            torch.arange(requests, device=device)
        )
        return drafter.draft(
            EagleDraftInput(
                input_num_tokens=rows,
                num_extends=0,
                forward_mode=ForwardMode.DECODE,
                base_model_output=tokens[:rows].int(),
                accept_lengths=accepted[:requests].int(),
                base_out_hidden_states=hidden[:rows],
            )
        )

    startup = _Startup(drafter, list(range(1, most + 1)), hidden, prepare)
    return startup, after_prompt, after_verify


@torch.no_grad()
def _check_first_prompts(startup: _Startup, after_prompt) -> None:
    """After the startup's rounds the draft steps behind the first prompts
    compile nothing. The draft's pass over a prompt itself may: a server runs it
    in a prefill graph and with the target's selection, which this test has not."""
    from tokenspeed_kernel.compile_monitor import (
        compile_stats,
        install_compile_monitor,
        mark_serving,
        reopen_startup,
        uninstall_compile_monitor,
    )

    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    runner = startup.drafter.draft_model_runner
    run = runner.forward

    def forward(ctx, *args, **kwargs):
        if ctx.forward_mode.is_decode():
            return run(ctx, *args, **kwargs)
        reopen_startup(())
        output = run(ctx, *args, **kwargs)
        mark_serving()
        return output

    install_compile_monitor(on_violation="warn")
    try:
        assert startup.drafter.warms_prompt_rounds
        ModelExecutor._warm_prompt_rounds(startup)
        assert compile_stats().startup_compiles > 0
        mark_serving()
        with patch.object(runner, "forward", forward):
            for requests in startup.capture_bs:
                after_prompt(requests)
                assert compile_stats().serving_compiles == 0, requests
    finally:
        reopen_startup(())
        uninstall_compile_monitor()


@torch.no_grad()
def _check_drafter(
    launches, ran, counts: list[int], after_prompt, after_verify, width, vocab
) -> None:
    """Rounds of the served drafter for ``counts`` of requests: after a prompt no
    step has a selection to start from, and the round after it starts with a
    verify again. ``ran`` gets the parts that launch."""
    for requests in counts:
        step = _launched(launches, requests)
        # The prompt's own rows do not launch.
        for draw, want in (
            (after_prompt, step * (width - 2)),
            (after_verify, step * (width - 1)),
            (after_prompt, step * (width - 2)),
        ):
            ran.clear()
            window = draw(requests)
            assert ran == want, (requests, draw.__name__)
            assert ((window >= 0) & (window < vocab)).all()
            windows = [torch.empty_like(window) for _ in range(dist.get_world_size())]
            dist.all_gather(windows, window)
            assert all(torch.equal(other, window) for other in windows)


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
@pytest.mark.parametrize("world, tokens_per_request", ((8, 6), (8, 1), (4, 4)))
def test_steps_with_launches_match_the_regular_steps(
    tmp_path, world, tokens_per_request
):
    _spawn(tmp_path, world, tokens_per_request, _check)


@pytest.mark.skipif(torch.version.hip is None, reason="the launches run on gfx950")
def test_dummy_weights_pack(tmp_path):
    """``--load-format dummy`` skips ``load_weights``, but packs the launches as
    a checkpoint does."""
    _spawn(tmp_path, 4, 6, _check_dummy_load)


@pytest.mark.skipif(torch.version.hip is None, reason="the launches run on gfx950")
@pytest.mark.parametrize("world", sorted(DRAFT_ROUNDS, reverse=True))
def test_draft_rounds_with_launches_match_the_regular_rounds(tmp_path, world):
    _spawn(tmp_path, world, 6, _check_draft)
