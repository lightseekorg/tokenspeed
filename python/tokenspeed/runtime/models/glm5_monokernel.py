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

"""The decode monokernel seam of a GLM-5.3 target and of its MTP draft
(``docs/design/monokernel.md``).

With ``--decode-monokernel``, a small decode step runs a layer's parts as
persistent launches of a TP rank
(``tokenspeed_kernel.ops.model.glm5.monokernel``), one a part:

* the attention of every layer that reads the slots an earlier layer selected:
  the input norm, the latent projections, the KV write, the sparse core, the
  output projection, the all-reduce and the residual add;
* the index front of every layer that selects its own slots: the attention's
  input norm, latent projections, KV write and query, the index query and the
  write of the index keys. At the row counts and requests that a launch with
  the selection serves, it selects the slots too; otherwise the regular code
  selects from there (``GlmMoeDsaAttention.select_from_front``);
* the FFN of every MoE layer: the norm, the router, the routed and shared
  MXFP4 experts, the all-reduce and the residual add.

A MoE layer joins two parts in one launch at the row counts that the joined
launch serves: the attention and the FFN, or, after an index front and the
selection, the attention from the sparse core on and the FFN. At its other row
counts it launches the parts one by one, and the attention of a front ends with
the regular code. So does the attention of the dense layers' fronts, and the
dense MLPs keep the regular code.

A launch takes complete rows without the next norm, and all but the index
front and the head return them, which the parts pass on as ``(rows, None)``. An
attention that the regular code ends returns this rank's rows and the residual.
The regular code already meets that boundary: its all-reduce also returns the
complete rows (the residual), so a launch after a regular part needs no kernel
more, and a regular part after a launch starts with one RMSNorm.

A part launches at the row counts that its kernel serves on this number of
ranks (``glm5_launch_rows``), and only in decode steps, so every layer and every
rank decides the same from the forward alone. The regular code runs a part that
has no launch there.

The draft is one MoE layer with launches and launch states of its own: its
FFN, which runs one row a request in every draft step, and the head behind it,
up to the greedy tokens. Its attention keeps the regular code.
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
    Glm5CoreInputs,
    Glm5IndexFrontInputs,
    Glm5IndexFrontOutputs,
    Glm5IndexSelectInputs,
    Glm5LaunchState,
    Glm5Part,
    glm5_attention_compile,
    glm5_attention_decode,
    glm5_ffn_compile,
    glm5_ffn_decode,
    glm5_head_compile,
    glm5_head_decode,
    glm5_index_front_compile,
    glm5_index_front_decode,
    glm5_index_front_outputs,
    glm5_index_select_compile,
    glm5_index_select_decode,
    glm5_launch_rows,
    glm5_layer_back_compile,
    glm5_layer_back_decode,
    glm5_layer_compile,
    glm5_layer_decode,
    prepare_glm5_attention,
    prepare_glm5_ffn,
    prepare_glm5_head,
    prepare_glm5_index_front,
    prepare_glm5_index_select,
    prepare_glm5_layer,
    prepare_glm5_layer_back,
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
    start. A draft round after a prompt can have any other count, one request
    for each prompt that ended, and its launches would compile while serving.
    None keeps every count."""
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


def rows_by_launch(
    layers: dict[str, tuple[int, ...]], served: dict[str, tuple[int, ...]]
) -> dict[str, tuple[int, ...]]:
    """The rows at which each kind of launch runs in some layer, by
    ``Glm5Part.part``. A joined launch runs instead of its parts wherever it
    serves the layer.

    Args:
        layers: The layers that each kind of launch can serve.
        served: The rows at which it serves them.
    """
    index = {*served["index_front"], *served["index_select"]}
    # The launch from the core on takes a front's rows.
    back = tuple(rows for rows in served["layer_back"] if rows in index)
    joined = dict.fromkeys(layers["layer"], served["layer"])
    joined |= dict.fromkeys(layers["layer_back"], back)
    selected = dict.fromkeys(layers["index_select"], served["index_select"])

    def alone(part: str, instead: dict[int, tuple[int, ...]]) -> tuple[int, ...]:
        return tuple(
            rows
            for rows in served[part]
            if any(rows not in instead.get(layer, ()) for layer in layers[part])
        )

    return {
        "attention": alone("attention", joined),
        "index_front": alone("index_front", selected),
        "index_select": served["index_select"],
        "ffn": alone("ffn", joined),
        "layer": served["layer"],
        "layer_back": back,
        "head": served["head"],
    }


def launched_attention_layers(config) -> tuple[int, ...]:
    """The layers whose attention launches: those that read the slots an
    earlier layer selected."""
    return tuple(
        layer
        for layer in range(config.num_hidden_layers)
        if glm_dsa_skip_indexer_topk(config, layer)
    )


def cache_size(cache: torch.Tensor) -> tuple[int, int]:
    """What the binary of a launch depends on in a cache: its slots or pages, as
    the offsets of a large cache need more than 32 bits, and the bytes of its
    storage, as Triton compiles other loads for a tensor of up to 2 GB."""
    return cache.shape[0], cache.untyped_storage().nbytes()


def launched_front_layers(config) -> tuple[int, ...]:
    """The layers whose index front launches: those that select their own
    slots."""
    return tuple(
        layer
        for layer in range(config.num_hidden_layers)
        if not glm_dsa_skip_indexer_topk(config, layer)
    )


def launched_ffn_layers(layers: LayerMap[int, torch.nn.Module]) -> tuple[int, ...]:
    """The ids of the decoder ``layers`` whose FFN part launches: the MoE
    layers."""
    return tuple(layer_id for layer_id, layer in layers.items() if layer.is_moe_layer)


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
        self.out: torch.Tensor | Glm5IndexFrontOutputs | None = None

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
        on the heap, zeroed, or empty."""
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
    ) -> torch.Tensor | Glm5IndexFrontOutputs:
        """New outputs for launches of up to ``rows`` rows: complete rows."""
        return torch.zeros(rows, hidden_size, dtype=torch.bfloat16, device=device)


class Glm5FfnLaunches(Glm5PartLaunches):
    """The FFN launches of the MoE layers."""

    def run(self, layer_id: int, a: torch.Tensor) -> torch.Tensor:
        """Launch layer ``layer_id``'s FFN part from the complete rows ``a``
        after its attention. The returned rows are valid until the next FFN
        launch."""
        part, rows = self.layers[layer_id], a.shape[0]
        out = self.out[:rows]
        self.before_first(
            layer_id, rows, (), partial(glm5_ffn_compile, part, self.state, rows)
        )
        glm5_ffn_decode(part, self.state, a, out)
        return out


class Glm5HeadLaunches(Glm5PartLaunches):
    """The launch from the last layer's rows to a model's greedy tokens: the
    final norm, the LM head, and each row's best token over the ranks.

    Args:
        layer_id: The last layer.
        part: The planned part.
        rows, cpu_group: As for :class:`Glm5PartLaunches`.
        norm: The final norm.
        lm_head: The LM head. A launch reads its weight when it runs, so a
            draft may get its target's head after this.
    """

    def __init__(
        self,
        layer_id: int,
        part: Glm5Part,
        rows: tuple[int, ...],
        cpu_group: dist.ProcessGroup,
        norm: torch.nn.Module,
        lm_head: torch.nn.Module,
    ) -> None:
        super().__init__({layer_id: part}, rows, cpu_group)
        self.layer_id = layer_id
        self.norm = norm
        self.lm_head = lm_head
        # Set by allocate().
        self.tokens: torch.Tensor | None = None

    def allocate(
        self,
        heap_words: torch.Tensor,
        bases: torch.Tensor,
        rank: int,
        hidden_size: int,
        device: torch.device,
    ) -> None:
        super().allocate(heap_words, bases, rank, hidden_size, device)
        self.tokens = torch.zeros(max(self.rows), dtype=torch.int64, device=device)

    def run(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Launch from the last layer's complete rows ``a``. Returns the normed
        rows and the tokens, valid until the next head launch."""
        rows = a.shape[0]
        out, tokens = self.out[:rows], self.tokens[:rows]
        weights = self.norm.weight, self.lm_head.weight
        operands = self.sample, self.state, *weights, a, out, tokens
        self.before_first(
            self.layer_id, rows, (), partial(glm5_head_compile, *operands)
        )
        glm5_head_decode(*operands)
        return out, tokens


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
    """The slots that each row attends to, as the last layer with an index
    front selected them, and their counts."""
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


def core_inputs(
    attn, front: Glm5IndexFrontOutputs, ctx: ForwardContext
) -> Glm5CoreInputs:
    """The query, cache and slots of a decode step's launch from the sparse
    core on in the layer of ``attn``, after its index front and selection."""
    rows = front.query.shape[0]
    cache = latent_write_target(attn, ctx, rows)
    selected, counts = selected_slots(attn, ctx, rows)
    return Glm5CoreInputs(
        query=front.query,
        kv_cache=cache.kv_cache.view(-1, cache.kv_cache.shape[-1]),
        write_slots=cache.slots,
        selected=selected,
        selected_counts=counts,
    )


def index_front_inputs(
    attn, positions: torch.Tensor, ctx: ForwardContext
) -> Glm5IndexFrontInputs:
    """The caches, slots and positions of a decode step's index front launch
    in the layer of ``attn``. Both caches of a layer keep a token in the same
    slot."""
    cache = latent_write_target(attn, ctx, positions.shape[0])
    pool = ctx.token_to_kv_pool
    if pool.index_k_format != "fp8_scaled":
        raise RuntimeError(
            f"an index front writes fp8_scaled index keys, not {pool.index_k_format}"
        )
    plane = pool.get_index_k_buffer(attn.attn_mqa.layer_id)
    rotary = rotary_of(attn.attn_mqa.rotary_emb, positions)
    index_rotary = rotary_of(attn.indexer.rotary_emb, positions)
    return Glm5IndexFrontInputs(
        kv_cache=cache.kv_cache.view(-1, cache.kv_cache.shape[-1]),
        index_plane=plane.view(-1, pool.index_k_page_size * plane.shape[-1]),
        write_slots=cache.slots,
        positions=rotary.positions,
        cos_sin=rotary.cos_sin_cache,
        index_cos_sin=index_rotary.cos_sin_cache,
    )


def index_select_inputs(
    attn, positions: torch.Tensor, ctx: ForwardContext
) -> Glm5IndexSelectInputs:
    """The caches, the step's slots, positions and requests, and the layer's
    published selection, which the launch writes."""
    front = index_front_inputs(attn, positions, ctx)
    seq_lens, pages, selection = attn.selection_of_launch(positions.shape[-1], ctx)
    return Glm5IndexSelectInputs(
        front=front,
        seq_lens=seq_lens,
        block_table=pages,
        selected=selection.topk_indices,
        selected_counts=selection.topk_lens,
    )


class Glm5IndexFrontLaunches(Glm5PartLaunches):
    """The index front launches of the layers that select their own slots.

    Args:
        layers, rows, cpu_group: As for :class:`Glm5PartLaunches`.
        heads: The attention heads of this rank.
    """

    def __init__(
        self,
        layers: dict[int, Glm5Part],
        rows: tuple[int, ...],
        cpu_group: dist.ProcessGroup,
        heads: int,
    ) -> None:
        super().__init__(layers, rows, cpu_group)
        self.heads = heads

    def outputs(
        self, rows: int, hidden_size: int, device: torch.device
    ) -> Glm5IndexFrontOutputs:
        return glm5_index_front_outputs(rows, self.heads, device)

    def run(
        self,
        layer_id: int,
        attn,
        x: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
    ) -> Glm5IndexFrontOutputs:
        """Launch layer ``layer_id``'s index front from the complete rows
        ``x`` after the previous layer, then select the layer's slots and
        publish them. The returned rows are valid until the next index front
        launch."""
        part, out = self.layers[layer_id], self.out.head(x.shape[0])
        inputs = index_front_inputs(attn, positions, ctx)
        operands = part, self.state, inputs, x, out
        self.before_first(
            layer_id,
            x.shape[0],
            (inputs.kv_cache, inputs.index_plane),
            partial(glm5_index_front_compile, *operands),
        )
        glm5_index_front_decode(*operands)
        attn.select_from_front(out, ctx)
        return out


class Glm5IndexSelectLaunches(Glm5IndexFrontLaunches):
    """The launches of index fronts that select the layer's slots as well."""

    def run(
        self,
        layer_id: int,
        attn,
        x: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
    ) -> Glm5IndexFrontOutputs:
        part, out = self.layers[layer_id], self.out.head(x.shape[0])
        inputs = index_select_inputs(attn, positions, ctx)
        operands = part, self.state, inputs, x, out
        self.before_first(
            layer_id,
            x.shape[0],
            (inputs.front.kv_cache, inputs.front.index_plane),
            partial(glm5_index_select_compile, *operands),
        )
        glm5_index_select_decode(*operands)
        return out


class Glm5AttentionLaunches(Glm5PartLaunches):
    """The attention launches of the layers with a shared selection."""

    decode, compile_only = glm5_attention_decode, glm5_attention_compile

    def serves(self, rows: int, ctx: ForwardContext) -> bool:
        # A draft's first step narrows its rows inside the regular attention.
        return ctx.draft_narrowing is None and super().serves(rows, ctx)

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
            partial(type(self).compile_only, *operands),
        )
        type(self).decode(*operands)
        return out


class Glm5LayerLaunches(Glm5AttentionLaunches):
    """The launches of whole MoE layers with a shared selection."""

    decode, compile_only = glm5_layer_decode, glm5_layer_compile


class Glm5LayerBackLaunches(Glm5PartLaunches):
    """The launches from the sparse core on of the MoE layers that select their
    own slots."""

    def run(
        self,
        layer_id: int,
        attn,
        front: Glm5IndexFrontOutputs,
        x: torch.Tensor,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        """Launch the rest of layer ``layer_id`` after its index front and the
        selection. ``x``: the complete rows that the front took. The returned
        rows are valid until the next of these launches."""
        part, out = self.layers[layer_id], self.out[: x.shape[0]]
        inputs = core_inputs(attn, front, ctx)
        operands = part, self.state, inputs, x, out
        self.before_first(
            layer_id,
            x.shape[0],
            (inputs.kv_cache,),
            partial(glm5_layer_back_compile, *operands),
        )
        glm5_layer_back_decode(*operands)
        return out


class Glm5Monokernel:
    """The packed launches of a GLM-5.3 target, or of its draft.

    Args:
        name: Names the model in errors and logs, and its words on the heap.
        config: The model's text config.
        layers: The decoder layers by layer id, built from the monokernel
            layer class.
        attention_layers: The layers whose attention part launches.
        front_layers: The layers whose index front launches.
        ffn_layers: The layers whose FFN part launches.
        head: The final norm and the LM head of a model that launches from its
            last layer to its greedy tokens, None for the regular code.
        required: Whether a deployment in which nothing launches is an error.
            Otherwise the regular kernels run the model, as a draft whose
            target launches.
        mapping: The parallel mapping: attention TP, MoE TP and dense TP must
            be one group of whole rows, with MoE EP 1, no attention DP, KV or
            query parallelism, and one pipeline stage.
        tokens_per_request: A decode step's rows a request: the config's
            ``decode_tokens_per_request`` (a speculative verify's draft tokens
            plus one, or 1).
    """

    def __init__(
        self,
        name: str,
        config,
        layers: LayerMap[int, torch.nn.Module],
        *,
        attention_layers: tuple[int, ...],
        front_layers: tuple[int, ...],
        ffn_layers: tuple[int, ...],
        head: tuple[torch.nn.Module, torch.nn.Module] | None,
        required: bool,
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
        self.name = name
        self.config = config
        self.layers = layers
        self.attention_layers = attention_layers
        self.front_layers = front_layers
        self.ffn_layers = ffn_layers
        self.head_modules = head
        self.required = required
        self.mapping = mapping
        self.tokens_per_request = tokens_per_request
        # Set by pack(); None for launches that no layer runs.
        self.attention: Glm5AttentionLaunches | None = None
        self.front: Glm5IndexFrontLaunches | None = None
        # The index front and the selection in one launch.
        self.select: Glm5IndexSelectLaunches | None = None
        self.ffn: Glm5FfnLaunches | None = None
        # Of two parts at once.
        self.layer: Glm5LayerLaunches | None = None
        self.layer_back: Glm5LayerBackLaunches | None = None
        # After the last layer; None without a head.
        self.head: Glm5HeadLaunches | None = None
        # Set by prepare_communication(): each part's words, if it has any, and
        # the group's heap bases.
        self.heap_words: dict[str, torch.Tensor] = {}
        self.bases: torch.Tensor | None = None

    def _pack_query_side(
        self, layer, **others
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        """The weights and constants of a layer's attention up to the sparse
        core's query. ``others`` are the block-FP8 projections that the launch
        has besides, by name. Raises ValueError when no launch serves them."""
        attn = layer.self_attn
        qkv, q_b = attn.fused_qkv_a_proj_with_mqa, attn.q_b_proj
        for name, projection in {"qkv_a": qkv, "q_b": q_b, **others}.items():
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
        weights = {
            "input_norm": layer.input_layernorm.weight,
            "qkv": qkv.weight,
            "qkv_scales": qkv.weight_scale_inv,
            "q_norm": attn.q_a_layernorm.weight,
            "kv_norm": attn.kv_a_layernorm.weight,
            "q_b": q_b.weight,
            "q_b_scales": q_b.weight_scale_inv,
            "absorb": attn.w_kc.transpose(1, 2),
        }
        return weights, {
            "input_eps": layer.input_layernorm.variance_epsilon,
            "latent_eps": latent_eps,
        }

    def _pack_attention(self, layer) -> Glm5Part:
        """Raises ValueError or NoKernelFoundError when no launch serves it."""
        attn = layer.self_attn
        weights, constants = self._pack_query_side(layer, o=attn.o_proj)
        return prepare_glm5_attention(
            weights=weights
            | {
                "value": attn.w_vc.transpose(1, 2),
                "out": attn.o_proj.weight,
                "out_scales": attn.o_proj.weight_scale_inv,
            },
            constants=constants | {"softmax_scale": attn.attn_mqa.scaling},
            tokens_per_request=self.tokens_per_request,
            world=self.mapping.attn.tp_size,
        )

    def _pack_index_front(self, layer) -> Glm5Part:
        """Raises ValueError or NoKernelFoundError when no launch serves it."""
        indexer = layer.self_attn.indexer
        if indexer.rotary_emb.is_neox_style:
            raise ValueError("the index keys rotate channel halves, not channel pairs")
        # Loading a checkpoint did this already, dummy weights did not.
        indexer.merge_wk_weights_proj()
        weights, constants = self._pack_query_side(layer, wq_b=indexer.wq_b)
        return prepare_glm5_index_front(
            weights=weights
            | {
                "index_q": indexer.wq_b.weight,
                "index_q_scales": indexer.wq_b.weight_scale_inv,
                "index_key": indexer.wk_weights_proj.weight,
                "key_norm": indexer.k_norm.weight,
                "key_bias": indexer.k_norm.bias,
            },
            constants=constants | {"key_eps": indexer.k_norm.variance_epsilon},
            tokens_per_request=self.tokens_per_request,
            world=self.mapping.attn.tp_size,
        )

    def _pack_index_select(self, layer_id: int, front: Glm5Part) -> Glm5Part:
        indexer = self.layers[layer_id].self_attn.indexer
        return prepare_glm5_index_select(
            front=front, softmax_scale=indexer.weights_softmax_scale
        )

    def _pack_ffn(self, layer) -> Glm5Part:
        """Raises ValueError or NoKernelFoundError when no launch serves it."""
        config = self.config
        mlp = layer.mlp
        if not mlp.shared_expert_fused:
            raise ValueError("the shared expert does not run in the routed launch")
        if mlp.gate.float32_logits:
            raise ValueError("the router keeps FP32 logits")
        if mlp.topk.simulate_routing:
            raise ValueError("the router simulates its routing")
        swiglu = mlp.experts.swiglu_arg
        return prepare_glm5_ffn(
            norm=layer.post_attention_layernorm.weight,
            gate=mlp.gate.weight,
            bias=mlp.gate.e_score_correction_bias,
            experts=mlp.experts,
            constants={
                "norm_eps": layer.post_attention_layernorm.variance_epsilon,
                "routed_scale": config.routed_scaling_factor,
                "top_k": config.num_experts_per_tok,
                "n_group": config.n_group,
                "topk_group": config.topk_group,
                "norm_topk_prob": config.norm_topk_prob,
                "scoring_func": config.scoring_func,
                "swiglu_limit": None if swiglu is None else swiglu.limit,
            },
            world=self.mapping.attn.tp_size,
        )

    def served_rows(
        self, part: str, requests: tuple[int, ...] | None
    ) -> tuple[int, ...]:
        """The rows of this deployment's decode steps at which ``part``
        launches, for decode graphs of ``requests`` requests. Empty when the
        kernel serves none on so many ranks, or :func:`whole_request_rows` has
        none."""
        rows = glm5_launch_rows(
            part,
            world=self.mapping.attn.tp_size,
            tokens_per_request=self.tokens_per_request,
        )
        return whole_request_rows(rows, self.tokens_per_request, requests)

    def _pack_head(self, norm: torch.nn.Module, lm_head: torch.nn.Module) -> Glm5Part:
        """Raises ValueError or NoKernelFoundError when no launch serves it."""
        world, shard = self.mapping.attn.tp_size, lm_head.num_embeddings_per_partition
        if shard * world != self.config.vocab_size:
            raise ValueError(
                f"the {self.name} head has {shard * world} rows for "
                f"{self.config.vocab_size} tokens: a launch cannot leave out padding"
            )
        return prepare_glm5_head(
            vocab_rows=shard,
            hidden=self.config.hidden_size,
            norm_eps=norm.variance_epsilon,
            world=world,
        )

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
            raise ValueError(unserved_error(f"{self.name} {name}", unserved))
        return parts

    def pack(self) -> None:
        """Pack the launched parts from the loaded weights, and join two parts
        of a layer where a launch serves both. The kernels' row counts for this
        number of ranks decide which parts launch; the regular kernels run the
        others. Reserve the launches' words on the Iris heap: the heap does not
        grow once it exists, and a target prepares its launches, which creates
        the heap, before its draft.

        Raises:
            ValueError: A layer cannot be packed (the error names every such
                layer with its reasons), launches are required and no part
                launches in a decode step of whole requests, or the latent cache
                of an attention or index launch is not FP8.
        """
        if global_server_args_dict["disaggregation_mode"] == "prefill":
            # The warm-up steps of the decode graphs compile the launches, and a
            # prefill worker records none. Its draft's steps after a prompt would
            # compile them while serving.
            logger.info(f"Decode monokernel: no {self.name} launch on a prefill worker")
            return
        requests = graph_requests()
        shared, selecting = self.attention_layers, self.front_layers
        # The loader resolved "auto" from the checkpoint before this.
        dtype = global_server_args_dict["kv_cache_dtype"]
        if (shared or selecting) and dtype not in ("fp8", "fp8_e4m3"):
            raise ValueError(
                f"--decode-monokernel needs --kv-cache-dtype fp8 for {self.name}: "
                f"its launches write and read an FP8 latent cache, got {dtype}"
            )
        moe = self.ffn_layers
        whole = tuple(layer for layer in shared if layer in moe)
        back = tuple(layer for layer in selecting if layer in moe)
        last = max(self.layers)
        # The layers that each kind of launch can serve. The head follows the
        # last layer. The joined index launch keeps the slots in its own order,
        # so with --dsa-slot-order sorted the front launches alone and the
        # regular top-k follows it.
        ordered = global_server_args_dict["dsa_slot_order"] == "sorted"
        layers = {
            "attention": shared,
            "index_front": selecting,
            "index_select": () if ordered else selecting,
            "ffn": moe,
            "layer": whole,
            "layer_back": back,
            "head": () if self.head_modules is None else (last,),
        }
        rows = {
            part: self.served_rows(part, requests) if layers[part] else ()
            for part in layers
        }
        none = [part for part in layers if layers[part] and not rows[part]]
        launched = any(rows.values())
        steps = (
            f"on {self.mapping.attn.tp_size} ranks for decode steps of "
            f"{self.tokens_per_request} rows a request"
        )
        if requests is not None:
            steps += f" and graphs of {', '.join(map(str, requests))} requests"
        if self.required and not launched:
            raise ValueError(f"--decode-monokernel has no {self.name} launch {steps}")
        if none:
            logger.info(
                f"Decode monokernel: no {self.name} {', '.join(none)} launch {steps}"
            )
        if not launched:
            return
        rows = rows_by_launch(layers, rows)

        def needed(*kinds: str) -> tuple[int, ...]:
            """The layers that some launch of ``kinds`` serves."""
            return tuple(
                sorted({i for kind in kinds if rows[kind] for i in layers[kind]})
            )

        attention = self._pack_part(
            "attention",
            needed("attention", "layer", "layer_back"),
            self._pack_attention,
        )
        front = self._pack_part(
            "index front",
            needed("index_front", "index_select"),
            self._pack_index_front,
        )
        ffn = self._pack_part(
            "FFN", needed("ffn", "layer", "layer_back"), self._pack_ffn
        )
        cpu_group = pg_manager.get_process_group("gloo", self.mapping.attn.tp_group)
        if rows["attention"]:
            self.attention = Glm5AttentionLaunches(
                {i: attention[i] for i in shared}, rows["attention"], cpu_group
            )
        if front:
            heads = self.layers[selecting[0]].self_attn.num_local_heads
        if rows["index_front"]:
            self.front = Glm5IndexFrontLaunches(
                front, rows["index_front"], cpu_group, heads
            )
        if rows["index_select"]:
            self.select = Glm5IndexSelectLaunches(
                {i: self._pack_index_select(i, part) for i, part in front.items()},
                rows["index_select"],
                cpu_group,
                heads,
            )
        if rows["ffn"]:
            self.ffn = Glm5FfnLaunches(ffn, rows["ffn"], cpu_group)
        if rows["layer"]:
            self.layer = Glm5LayerLaunches(
                {
                    i: prepare_glm5_layer(attention=attention[i], ffn=ffn[i])
                    for i in whole
                },
                rows["layer"],
                cpu_group,
            )
        if rows["layer_back"]:
            self.layer_back = Glm5LayerBackLaunches(
                {
                    i: prepare_glm5_layer_back(attention=attention[i], ffn=ffn[i])
                    for i in back
                },
                rows["layer_back"],
                cpu_group,
            )
        if rows["head"]:
            self.head = Glm5HeadLaunches(
                last,
                self._pack_head(*self.head_modules),
                rows["head"],
                cpu_group,
                *self.head_modules,
            )
        for part in self.launches():
            words = part.sample.sizes.heap_words
            if words:
                reserve_iris_heap(
                    f"{self.name} {part.sample.part} launches",
                    iris_heap_bytes((words,), torch.int64),
                )

    def launches(self) -> tuple[Glm5PartLaunches, ...]:
        """The launches that some layer runs, and the head's."""
        parts = (
            self.attention,
            self.front,
            self.select,
            self.ffn,
            self.layer,
            self.layer_back,
            self.head,
        )
        return tuple(part for part in parts if part is not None)

    def prepare_communication(self, device: torch.device) -> None:
        """Allocate the launches' words on the attention TP group's Iris heap,
        where :meth:`pack` reserved them. They follow the communication
        lifecycle: a ``weights`` release keeps them mapped."""
        words = {
            p.sample.part: p.sample.sizes.heap_words
            for p in self.launches()
            if p.sample.sizes.heap_words
        }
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
        no_words = torch.empty(0, dtype=torch.int64, device=device)
        with saver.named_region("runtime_states"):
            for part in self.launches():
                part.allocate(
                    self.heap_words.get(part.sample.part, no_words),
                    self.bases,
                    self.mapping.attn.tp_rank,
                    self.config.hidden_size,
                    device,
                )
        if self.ffn is not None:
            for layer_id in self.ffn.layers:
                self.layers[layer_id].ffn_launches = self.ffn
        if self.attention is not None:
            for layer_id in self.attention.layers:
                self.layers[layer_id].attention_launches = self.attention
        if self.front is not None:
            for layer_id in self.front.layers:
                self.layers[layer_id].front_launches = self.front
        if self.select is not None:
            for layer_id in self.select.layers:
                self.layers[layer_id].select_launches = self.select
        if self.layer is not None:
            for layer_id in self.layer.layers:
                self.layers[layer_id].layer_launches = self.layer
        if self.layer_back is not None:
            for layer_id in self.layer_back.layers:
                self.layers[layer_id].back_launches = self.layer_back
        for part in self.launches():
            logger.info(
                f"Decode monokernel: {self.name} {part.sample.part} launches for "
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
        self.front_launches: Glm5IndexFrontLaunches | None = None
        self.select_launches: Glm5IndexSelectLaunches | None = None
        self.ffn_launches: Glm5FfnLaunches | None = None
        self.layer_launches: Glm5LayerLaunches | None = None
        self.back_launches: Glm5LayerBackLaunches | None = None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        residual: torch.Tensor | None,
        aux_hidden_states: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # A layer has at most one of the two joined launches.
        joined = self.layer_launches or self.back_launches
        if joined is None or not joined.serves(positions.shape[-1], ctx):
            return super().forward(
                positions, hidden_states, ctx, residual, aux_hidden_states
            )
        x = self._layer_input(hidden_states, residual, ctx, aux_hidden_states)
        attn = self.self_attn
        if self.back_launches is None:
            return joined.run(self.layer_id, attn, x, positions, ctx), None
        launches = self._index_launches(positions.shape[-1], ctx)
        front = launches.run(self.layer_id, attn, x, positions, ctx)
        return joined.run(self.layer_id, attn, front, x, ctx), None

    def _index_launches(
        self, rows: int, ctx: ForwardContext
    ) -> Glm5IndexFrontLaunches | None:
        """The launches of the layer's index front that serve the forward."""
        for launches in (self.select_launches, self.front_launches):
            if launches is not None and launches.serves(rows, ctx):
                return launches
        return None

    def _layer_input(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        ctx: ForwardContext,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> torch.Tensor:
        """The complete rows that a launch takes at the start of the layer."""
        if residual is not None:
            # After a regular part. The launch norms the complete rows itself.
            _, hidden_states = self.comm_manager.input_reduce_norm(
                hidden_states, residual, ctx=ctx
            )
        capture_layer_input(self.comm_manager, hidden_states, ctx, aux_hidden_states)
        return hidden_states

    def attend(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        residual: torch.Tensor | None,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # A layer has one of the two: an attention launch when it reads the
        # slots of an earlier layer, or an index front when it selects its own.
        # Decode positions: one a row of the step.
        rows, attn = positions.shape[-1], self.self_attn
        launches, index = self.attention_launches, self._index_launches(rows, ctx)
        launched = launches is not None and launches.serves(rows, ctx)
        if not launched and index is None:
            return super().attend(
                positions, hidden_states, ctx, residual, aux_hidden_states
            )
        x = self._layer_input(hidden_states, residual, ctx, aux_hidden_states)
        if launched:
            return launches.run(self.layer_id, attn, x, positions, ctx), None
        front = index.run(self.layer_id, attn, x, positions, ctx)
        return attn.core_from_front(front, ctx), x

    def norm_and_mlp(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        ctx: ForwardContext,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        launches = self.ffn_launches
        if launches is not None and launches.serves(hidden_states.shape[0], ctx):
            if residual is not None:
                # After a regular attention, as in attend().
                _, hidden_states = self.comm_manager.post_attn_reduce_norm(
                    hidden_states, residual, ctx
                )
            return launches.run(self.layer_id, hidden_states), None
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
    "Glm5FfnLaunches",
    "Glm5HeadLaunches",
    "Glm5IndexFrontLaunches",
    "Glm5IndexSelectLaunches",
    "Glm5LayerBackLaunches",
    "Glm5LayerLaunches",
    "Glm5Monokernel",
    "Glm5MonokernelLayer",
    "Glm5PartLaunches",
    "attention_inputs",
    "core_inputs",
    "graph_requests",
    "index_front_inputs",
    "index_select_inputs",
    "launched_attention_layers",
    "launched_ffn_layers",
    "launched_front_layers",
    "rows_by_launch",
    "takes_launch",
    "whole_request_rows",
]
