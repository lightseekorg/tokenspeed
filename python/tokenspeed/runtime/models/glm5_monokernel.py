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

"""The decode monokernel seam of a GLM-5.3 target (``docs/design/monokernel.md``).

With ``--decode-monokernel``, a small decode step runs a layer's attention as one
persistent launch of a TP rank (``tokenspeed_kernel.ops.model.glm5.monokernel``)
in every layer that reads the slots an earlier layer selected: the input norm,
the latent projections, the KV write, the sparse core, the output projection,
the all-reduce and the residual add. The regular code runs the attention of the
layers that select their own slots, and every FFN.

A launch takes and returns complete rows without the next norm, which the layer
passes on as ``(rows, None)``. The regular code already meets that boundary: its
all-reduce also returns the complete rows (the residual), so a launch after a
regular part needs no kernel more, and a regular part after a launch starts with
one RMSNorm.

A part launches at the row counts that its kernel serves on this number of
ranks (``glm5_launch_rows``), and only in decode steps, so every layer and every
rank decides the same from the forward alone. The regular code runs a part that
has no launch there.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from collections.abc import Mapping as LayerMap
from functools import partial

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.attention.prologue.types import (
    KVCacheFormat,
    LatentKVCache,
    RopeStyle,
    Rotary,
)
from tokenspeed_kernel.ops.model.glm5.monokernel import (
    Glm5AttentionInputs,
    Glm5LaunchState,
    Glm5Part,
    glm5_attention_compile,
    glm5_attention_decode,
    glm5_launch_rows,
    prepare_glm5_attention,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import NoKernelFoundError

from tokenspeed.runtime.configs.glm_dsa import glm_dsa_skip_indexer_topk
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.forward_step import (
    DecodeLadderArgs,
    get_batch_sizes_to_capture,
)
from tokenspeed.runtime.models.base.decoder_layer import capture_layer_input
from tokenspeed.runtime.models.monokernel import unserved_error
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

# Iris uses Gluon dtypes unavailable on Ascend. Model discovery imports this
# module even when the serving model does not use decode monokernels.
if not current_platform().is_npu:
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_heap,
        iris_heap_bytes,
        iris_symmetric_heap,
        reserve_iris_heap,
    )

logger = logging.getLogger(__name__)


def graph_requests() -> tuple[int, ...] | None:
    """The request counts of the server's decode graphs, None without graphs."""
    args = global_server_args_dict
    if args["enforce_eager"]:
        return None
    ladder = DecodeLadderArgs(
        cudagraph_capture_sizes=args["cudagraph_capture_sizes"],
        max_num_seqs=args["max_num_seqs"],
        data_parallel_size=args["mapping"].attn.dp_size,
        disable_cuda_graph_padding=args["disable_cuda_graph_padding"],
        max_cudagraph_capture_size=args["max_cudagraph_capture_size"],
    )
    return tuple(get_batch_sizes_to_capture(ladder))


def whole_request_rows(
    kernel_rows: tuple[int, ...],
    tokens_per_request: int,
    requests: tuple[int, ...] | None,
) -> tuple[int, ...]:
    """The row counts of ``kernel_rows`` that are decode steps of whole
    requests, each of ``tokens_per_request`` rows (a decode token, or a
    verify's draft tokens plus one).

    ``requests`` are the request counts of the decode graphs
    (:func:`graph_requests`), whose warm-up steps compile the launches at the
    start; those of a step of any other count would compile while serving. None
    keeps every count."""
    return tuple(
        rows
        for rows in kernel_rows
        if rows % tokens_per_request == 0
        and (requests is None or rows // tokens_per_request in requests)
    )


def takes_launch(rows: int, ctx: ForwardContext, served: tuple[int, ...]) -> bool:
    """Whether a part that gets ``rows`` token rows of this forward runs as a
    launch: in a decode step (one token a request, or a target verify), at a
    ``served`` row count."""
    return ctx.forward_mode.is_decode() and rows in served


def launched_attention_layers(config) -> tuple[int, ...]:
    """The layers whose attention launches: those that read the slots an
    earlier layer selected."""
    return tuple(
        layer
        for layer in range(config.num_hidden_layers)
        if glm_dsa_skip_indexer_topk(config, layer)
    )


def cache_size(cache: torch.Tensor) -> tuple[int, int]:
    """What the binary of a launch depends on in a cache: its slots, as the
    offsets of a large cache need more than 32 bits, and the bytes of its
    storage, as Triton compiles other loads for a tensor of up to 2 GB."""
    return cache.shape[0], cache.untyped_storage().nbytes()


class Glm5PartLaunches:
    """The launches of one part in all of its layers, with the launch state
    and the outputs that they share. The number of a launch selects the
    words that it writes, so each part has an instance, and so a state, of its
    own.

    Args:
        layers: The packed part of each layer, by layer id.
        rows: The served row counts.
        cpu_group: The ranks that launch together, as a group whose barrier
            waits on the host.
    """

    def __init__(
        self,
        layers: dict[int, Glm5Part],
        rows: tuple[int, ...],
        cpu_group: dist.ProcessGroup,
    ) -> None:
        self.layers = layers
        self.rows = rows
        self.cpu_group = cpu_group
        self.sample = next(iter(layers.values()))
        # The layer id, the rows and the caches' sizes (:func:`cache_size`) of
        # each launch that has run.
        self.started: set[tuple[int, int, tuple[tuple[int, int], ...]]] = set()
        # Set by allocate().
        self.state: Glm5LaunchState | None = None
        self.out: torch.Tensor | None = None

    def serves(self, rows: int, ctx: ForwardContext) -> bool:
        return takes_launch(rows, ctx, self.rows)

    def before_first(
        self,
        layer_id: int,
        rows: int,
        caches: tuple[torch.Tensor, ...],
        compile_launch: Callable[[], object],
    ) -> None:
        """Before the first launch of layer ``layer_id`` at ``rows`` rows with
        ``caches`` of this size, compile it with ``compile_launch`` and wait
        until every rank has come this far. ``caches`` are the launch's tensors
        whose size selects the binary.

        A launch waits for its peers, but only for a bounded time. In the first
        step of a row count (one of the startup's warm-up steps, except with
        ``--enforce-eager``), a rank compiles its launches and the regular
        kernels between them. The ranks take different times for that, most of
        all when only some of them find the binaries in a cache, and no launch
        may wait for it. The startup warms up twice, on a small cache and on the
        served one, and the second one can need other binaries."""
        key = layer_id, rows, tuple(map(cache_size, caches))
        if key in self.started:
            return
        compile_launch()
        dist.barrier(group=self.cpu_group)
        self.started.add(key)

    def allocate(
        self,
        heap_words: torch.Tensor,
        bases: torch.Tensor,
        rank: int,
        hidden_size: int,
        device: torch.device,
    ) -> None:
        """Allocate the launch counters, the local words and the outputs (the
        caller picks the memory region). ``heap_words`` are the state's words
        on the heap, zeroed."""
        self.state = Glm5LaunchState(
            part=self.sample.part,
            heap_words=heap_words,
            local_words=torch.zeros(
                self.sample.sizes.local_words, dtype=torch.int64, device=device
            ),
            counts=torch.zeros(
                self.sample.sizes.counts, dtype=torch.int32, device=device
            ),
            bases=bases,
            rank=rank,
        )
        self.out = self.outputs(max(self.rows), hidden_size, device)

    def outputs(
        self, rows: int, hidden_size: int, device: torch.device
    ) -> torch.Tensor:
        """New outputs for launches of up to ``rows`` rows: complete rows."""
        return torch.zeros(rows, hidden_size, dtype=torch.bfloat16, device=device)


def latent_write_target(attn, ctx: ForwardContext, rows: int) -> LatentKVCache:
    """The latent cache of the layer of ``attn`` and the slots that a decode
    step of ``rows`` rows writes, as the regular decode writes them
    (``GlmDsaSparseAttentionMixin.forward_dsa_core``)."""
    backend = ctx.attn_backend
    window = attn._resolve_decode_window(
        ctx, backend.forward_decode_metadata, total_tokens=rows
    )
    if window.start != 0 or window.num_tokens != rows:
        raise RuntimeError("an attention launch serves decode steps of whole rows")
    cache = ctx.token_to_kv_pool.kv_write_target(
        attn.attn_mqa.layer_id,
        backend.write_locations(attn.attn_mqa, ForwardMode.DECODE)[:rows],
        None,
    )
    if (
        not isinstance(cache, LatentKVCache)
        or cache.format is not KVCacheFormat.FP8
        or cache.sanitize
        or cache.write_mask is not None
    ):
        raise RuntimeError("an attention launch writes an unmasked FP8 latent cache")
    return cache


def rotary_of(rotary_emb, positions: torch.Tensor) -> Rotary:
    """The rotary table of ``rotary_emb`` for a launch, and its positions."""
    rotary = rotary_emb.as_rotary(positions)
    if rotary.mrope is not None or rotary.style is not RopeStyle.GPTJ:
        raise RuntimeError("an attention launch rotates neighbouring channel pairs")
    return rotary


def selected_slots(
    attn, ctx: ForwardContext, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The slots that each row attends to, as the last layer with an indexer
    selected them, and their counts."""
    selection = ctx.attn_backend.sparse_topk.decode
    if selection is None:
        raise RuntimeError("GLM DSA sparse decode requires computed top-k indices.")
    return attn._slice_decode_topk(selection, 0, rows)


def attention_inputs(
    attn, positions: torch.Tensor, ctx: ForwardContext
) -> Glm5AttentionInputs:
    """The cache, slots and positions of a decode step's attention launch in
    the layer of ``attn``."""
    rows = positions.shape[0]
    cache = latent_write_target(attn, ctx, rows)
    selected, counts = selected_slots(attn, ctx, rows)
    rotary = rotary_of(attn.attn_mqa.rotary_emb, positions)
    return Glm5AttentionInputs(
        kv_cache=cache.kv_cache.view(-1, cache.kv_cache.shape[-1]),
        write_slots=cache.slots,
        selected=selected,
        selected_counts=counts,
        positions=rotary.positions,
        cos_sin=rotary.cos_sin_cache,
    )


class Glm5AttentionLaunches(Glm5PartLaunches):
    """The attention launches of the layers with a shared selection."""

    def run(
        self,
        layer_id: int,
        attn,
        x: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        """Launch layer ``layer_id``'s part from the complete rows ``x`` after
        the previous layer. The returned rows are valid until the next launch
        of the part."""
        part, out = self.layers[layer_id], self.out[: x.shape[0]]
        inputs = attention_inputs(attn, positions, ctx)
        operands = part, self.state, inputs, x, out
        self.before_first(
            layer_id,
            x.shape[0],
            (inputs.kv_cache,),
            partial(glm5_attention_compile, *operands),
        )
        glm5_attention_decode(*operands)
        return out


class Glm5Monokernel:
    """The packed launches of a GLM-5.3 target.

    Args:
        config: The model's text config.
        layers: The decoder layers by layer id, built from the monokernel
            layer class.
        attention_layers: The layers whose attention part launches.
        mapping: The parallel mapping: attention TP, MoE TP and dense TP must
            be one group of whole rows, with MoE EP 1, no attention DP, KV or
            query parallelism, and one pipeline stage.
        tokens_per_request: A decode step's rows a request: the config's
            ``decode_tokens_per_request`` (a speculative verify's draft tokens
            plus one, or 1).
    """

    def __init__(
        self,
        config,
        layers: LayerMap[int, torch.nn.Module],
        *,
        attention_layers: tuple[int, ...],
        mapping,
        tokens_per_request: int,
    ) -> None:
        if not (
            mapping.attn.tp_size == mapping.moe.tp_size > 1
            and mapping.moe.ep_size == 1
            and not mapping.attn.has_dp
            and not mapping.attn.has_kvp
            and not mapping.attn.has_qcp
            and mapping.attn.tp_group == mapping.moe.tp_ep_group
            and mapping.attn.tp_group == mapping.dense.tp_group
            and mapping.pp_size == 1
        ):
            raise ValueError(
                "--decode-monokernel needs attention TP, MoE TP and dense TP as "
                "one group with MoE EP 1, one pipeline stage, and no attention DP, "
                "KV or query parallelism"
            )
        for flag, want in (
            ("layer_boundary_norm", "fused"),
            ("moe_combine_order", "rank"),
        ):
            if global_server_args_dict[flag] != want:
                raise ValueError(
                    f"--decode-monokernel needs --{flag.replace('_', '-')} {want}: a "
                    "launch adds and rounds a layer boundary in one order"
                )
        if global_server_args_dict["batch_invariant_collectives"]:
            raise ValueError(
                "--decode-monokernel cannot serve GLM-5.3 with "
                "--batch-invariant-collectives: a step that launches sums the ranks "
                "in another way than a larger step"
            )
        if global_server_args_dict["monokernel_stuck_record_dir"] is not None:
            raise ValueError(
                "--monokernel-stuck-record-dir: the GLM-5.3 launches write no "
                "stuck-poll records; serve this checkpoint without it"
            )
        self.config = config
        self.layers = layers
        self.attention_layers = attention_layers
        self.mapping = mapping
        self.tokens_per_request = tokens_per_request
        # Set by pack().
        self.attention: Glm5AttentionLaunches | None = None
        # Set by prepare_communication(): each part's words, and the group's heap
        # bases.
        self.heap_words: dict[str, torch.Tensor] = {}
        self.bases: torch.Tensor | None = None

    def _pack_attention(self, layer) -> Glm5Part:
        """Raises ValueError or NoKernelFoundError when no launch serves it."""
        attn = layer.self_attn
        qkv, q_b, o = attn.fused_qkv_a_proj_with_mqa, attn.q_b_proj, attn.o_proj
        for name, projection in {"qkv_a": qkv, "q_b": q_b, "o": o}.items():
            if projection.weight.dtype != torch.float8_e4m3fn:
                raise ValueError(
                    f"the {name} projection is {projection.weight.dtype}, not block FP8"
                )
            if projection.bias is not None:
                raise ValueError(f"the {name} projection has a bias")
        latent_eps = attn.q_a_layernorm.variance_epsilon
        if attn.kv_a_layernorm.variance_epsilon != latent_eps:
            raise ValueError("the two latent norms have different epsilons")
        if attn.attn_mqa.rotary_emb is None:
            raise ValueError("the attention has no rotary embedding")
        return prepare_glm5_attention(
            weights={
                "input_norm": layer.input_layernorm.weight,
                "qkv": qkv.weight,
                "qkv_scales": qkv.weight_scale_inv,
                "q_norm": attn.q_a_layernorm.weight,
                "kv_norm": attn.kv_a_layernorm.weight,
                "q_b": q_b.weight,
                "q_b_scales": q_b.weight_scale_inv,
                "absorb": attn.w_kc.transpose(1, 2),
                "value": attn.w_vc.transpose(1, 2),
                "out": o.weight,
                "out_scales": o.weight_scale_inv,
            },
            constants={
                "input_eps": layer.input_layernorm.variance_epsilon,
                "latent_eps": latent_eps,
                "softmax_scale": attn.attn_mqa.scaling,
            },
            tokens_per_request=self.tokens_per_request,
            world=self.mapping.attn.tp_size,
        )

    def served_rows(
        self, part: str, requests: tuple[int, ...] | None
    ) -> tuple[int, ...]:
        """The rows of this deployment's decode steps at which ``part``
        launches, for decode graphs of ``requests`` requests. Empty when the
        kernel serves none on so many ranks, or :func:`whole_request_rows` has
        none."""
        rows = glm5_launch_rows(part, world=self.mapping.attn.tp_size)
        return whole_request_rows(rows, self.tokens_per_request, requests)

    def _pack_part(
        self, name: str, layer_ids: tuple[int, ...], pack_layer
    ) -> dict[int, Glm5Part]:
        """The packed part ``name`` of each of the layers."""
        unserved: dict[int, list[str]] = {}
        parts: dict[int, Glm5Part] = {}
        for layer_id in layer_ids:
            try:
                parts[layer_id] = pack_layer(self.layers[layer_id])
            except (NoKernelFoundError, ValueError) as error:
                unserved[layer_id] = [str(error)]
        if unserved:
            raise ValueError(unserved_error(f"GLM-5.3 {name}", unserved))
        return parts

    def pack(self) -> None:
        """Pack the launched parts from the loaded weights. Reserve the launches'
        words on the Iris heap, which does not grow once it exists.

        Raises:
            ValueError: A layer cannot be packed (the error names every such
                layer with its reasons), no part launches in a decode step of
                whole requests, no layer reuses a selection, or the latent cache
                is not FP8.
        """
        if global_server_args_dict["disaggregation_mode"] == "prefill":
            # The warm-up steps of the decode graphs compile the launches, and a
            # prefill worker records none.
            logger.info("Decode monokernel: no GLM-5.3 launch on a prefill worker")
            return
        if not self.attention_layers:
            raise ValueError(
                "--decode-monokernel launches the attention of the GLM-5.3 layers "
                "that reuse an earlier layer's token selection, and this "
                "checkpoint has none; serve it without --decode-monokernel"
            )
        # The loader resolved "auto" from the checkpoint before this.
        dtype = global_server_args_dict["kv_cache_dtype"]
        if dtype not in ("fp8", "fp8_e4m3"):
            raise ValueError(
                "--decode-monokernel needs --kv-cache-dtype fp8 for GLM-5.3: an "
                f"attention launch writes and reads an FP8 latent cache, got {dtype}"
            )
        requests = graph_requests()
        rows = self.served_rows("attention", requests)
        if not rows:
            steps = (
                f"on {self.mapping.attn.tp_size} ranks for decode steps of "
                f"{self.tokens_per_request} rows a request"
            )
            if requests is not None:
                steps += f" and graphs of {', '.join(map(str, requests))} requests"
            raise ValueError(f"--decode-monokernel has no GLM-5.3 launch {steps}")
        self.attention = Glm5AttentionLaunches(
            self._pack_part("attention", self.attention_layers, self._pack_attention),
            rows,
            pg_manager.get_process_group("gloo", self.mapping.attn.tp_group),
        )
        for part in self.launches():
            reserve_iris_heap(
                f"GLM-5.3 {part.sample.part} launches",
                iris_heap_bytes((part.sample.sizes.heap_words,), torch.int64),
            )

    def launches(self) -> tuple[Glm5PartLaunches, ...]:
        """The launches that some layer runs."""
        return () if self.attention is None else (self.attention,)

    def prepare_communication(self, device: torch.device) -> None:
        """Allocate the launches' words on the attention TP group's Iris heap,
        where :meth:`pack` reserved them. They follow the communication
        lifecycle: a ``weights`` release keeps them mapped."""
        words = {p.sample.part: p.sample.sizes.heap_words for p in self.launches()}
        create_iris_heap()
        group = pg_manager.get_process_group("nccl", self.mapping.attn.tp_group)
        context, iris_group = iris_symmetric_heap(
            group, self.mapping.attn.tp_rank, device
        )
        self.heap_words = {
            part: context.zeros((count,), dtype=torch.int64)
            for part, count in words.items()
        }
        iris_group.finish_prepare()
        self.bases = iris_group.bases

    def prepare_launches(self, device: torch.device) -> None:
        """Allocate the launch counters, local words and outputs in the
        memory saver's ``runtime_states`` region (a ``weights`` release unmaps
        them, and resume restores their contents, which must agree with the
        words on the heap, and their addresses), then hand the launches to the
        layers. Needs :meth:`prepare_communication` first."""
        saver = TorchMemorySaverAdapter.create(
            enable=device.type == "cuda"
            and global_server_args_dict["enable_memory_saver"],
            device=device.type,
        )
        with saver.named_region("runtime_states"):
            for part in self.launches():
                part.allocate(
                    self.heap_words[part.sample.part],
                    self.bases,
                    self.mapping.attn.tp_rank,
                    self.config.hidden_size,
                    device,
                )
        for layer_id in self.attention.layers:
            self.layers[layer_id].attention_launches = self.attention
        for part in self.launches():
            logger.info(
                f"Decode monokernel: GLM-5.3 {part.sample.part} launches for "
                f"{len(part.layers)} layers, steps of "
                f"{', '.join(map(str, part.rows))} rows "
                f"({self.tokens_per_request} a request)"
            )


class Glm5MonokernelLayer:
    """A GLM-5.3 decoder layer whose parts run as launches in the decode steps
    that they serve. Put it before the regular layer class in the bases."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Set when the seam prepared the launches; None where the layer has no
        # such launch.
        self.attention_launches: Glm5AttentionLaunches | None = None

    def attend(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        residual: torch.Tensor | None,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        launches = self.attention_launches
        # Decode positions: one a row of the step.
        if launches is None or not launches.serves(positions.shape[-1], ctx):
            return super().attend(
                positions, hidden_states, ctx, residual, aux_hidden_states
            )
        if residual is not None:
            # After a regular part. The launch norms the complete rows itself.
            _, hidden_states = self.comm_manager.input_reduce_norm(
                hidden_states, residual, ctx=ctx
            )
        capture_layer_input(self.comm_manager, hidden_states, ctx, aux_hidden_states)
        rows = launches.run(
            self.layer_id, self.self_attn, hidden_states, positions, ctx
        )
        return rows, None

    def norm_and_mlp(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        ctx: ForwardContext,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if residual is None:
            # After an attention launch: the rows only need their norm.
            normed = self.post_attention_layernorm(hidden_states)
            mlp = self.forward_mlp(
                normed, hidden_states, ctx, *self.comm_manager.get_num_tokens(ctx)
            )
            return mlp, hidden_states
        return super().norm_and_mlp(hidden_states, residual, ctx)


__all__ = [
    "Glm5AttentionLaunches",
    "Glm5Monokernel",
    "Glm5MonokernelLayer",
    "Glm5PartLaunches",
    "attention_inputs",
    "graph_requests",
    "launched_attention_layers",
    "takes_launch",
    "whole_request_rows",
]
